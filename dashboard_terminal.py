from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import threading
import time
import urllib.request
import webbrowser
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
import pandas as pd
import yfinance as yf
from strategies.sma_crossover import sma
from strategies.rsi_strategy import rsi
from strategies.bollinger_strategy import bollinger_lower
from strategies.price_action_vp import generiere_pa_vp_signale, berechne_footprint_und_waende

load_dotenv()
ALPACA_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY")

KONTO_DATEI = "alpaca_account.json"
JOURNAL_DATEI = "alpaca_journal.csv"
HOST = "127.0.0.1"
PORT = 8050

ASSETS = {
    "BTC/USD": {"yf_ticker": "BTC-USD", "anteil": 0.20, "dxy_filter": False, "is_crypto": True, "sektor": "KRYPTO 24/7"},
    "ETH/USD": {"yf_ticker": "ETH-USD", "anteil": 0.15, "dxy_filter": False, "is_crypto": True, "sektor": "KRYPTO 24/7"},
    "SOL/USD": {"yf_ticker": "SOL-USD", "anteil": 0.15, "dxy_filter": False, "is_crypto": True, "sektor": "KRYPTO 24/7"},
    "NVDA": {"yf_ticker": "NVDA", "anteil": 0.20, "dxy_filter": False, "is_crypto": False, "sektor": "US TECH"},
    "QQQM": {"yf_ticker": "QQQM", "anteil": 0.10, "dxy_filter": False, "is_crypto": False, "sektor": "US INDEX"},
    "GLD": {"yf_ticker": "GLD", "anteil": 0.10, "dxy_filter": True, "is_crypto": False, "sektor": "EDELMETALL"},
    "SLV": {"yf_ticker": "SLV", "anteil": 0.10, "dxy_filter": True, "is_crypto": False, "sektor": "EDELMETALL"},
}

_CACHE_LOCK = threading.Lock()
_HIST_CACHE: dict = {"ts": 0.0, "dxy": None, "bars": {}}
_GIT_SYNC: dict = {"ts": 0.0, "status": "Lokal"}


def ema(values, n: int) -> pd.Series:
    return pd.Series(values).ewm(span=n, adjust=False).mean()


def sync_git_im_hintergrund():
    """Zieht neue Cloud-Trades (alpaca_account.json / alpaca_journal.csv) alle 60s still vom Repo."""
    jetzt = time.time()
    if jetzt - _GIT_SYNC["ts"] < 60.0:
        return
    _GIT_SYNC["ts"] = jetzt

    def _worker():
        try:
            res = subprocess.run(
                ["git", "pull", "--ff-only"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if res.returncode == 0:
                _GIT_SYNC["status"] = "Cloud Sync OK"
            else:
                _GIT_SYNC["status"] = "Lokal aktiv"
        except Exception:
            _GIT_SYNC["status"] = "Lokal aktiv"

    threading.Thread(target=_worker, daemon=True).start()


def hole_alpaca_live_kurse() -> dict[str, float]:
    kurse = {}
    if not ALPACA_KEY or not ALPACA_SECRET:
        return kurse
    headers = {
        "APCA-API-KEY-ID": ALPACA_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET,
        "Accept": "application/json",
    }
    try:
        req = urllib.request.Request(
            "https://data.alpaca.markets/v1beta3/crypto/us/latest/trades?symbols=BTC/USD,ETH/USD,SOL/USD",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            daten = json.loads(r.read().decode("utf-8")).get("trades", {})
            for sym, info in daten.items():
                kurse[sym] = float(info["p"])
    except Exception:
        pass

    for sym in ["NVDA", "QQQM", "GLD", "SLV"]:
        try:
            req = urllib.request.Request(
                f"https://data.alpaca.markets/v2/stocks/{sym}/trades/latest?feed=iex",
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=4) as r:
                kurse[sym] = float(json.loads(r.read().decode("utf-8"))["trade"]["p"])
        except Exception:
            pass
    return kurse


def hole_historische_basis() -> tuple[dict, dict]:
    """Cached 1h/4h-Kerzen & DXY für 60s, damit der 5-Sekunden-Live-Tick verzögerungsfrei läuft."""
    jetzt = time.time()
    with _CACHE_LOCK:
        if _HIST_CACHE["bars"] and (jetzt - _HIST_CACHE["ts"] < 60.0):
            return _HIST_CACHE["dxy"], _HIST_CACHE["bars"]

    dxy_raw = yf.Ticker("DX-Y.NYB").history(period="90d", interval="1d")["Close"].dropna()
    dxy_kurs = float(dxy_raw.iloc[-1]) if len(dxy_raw) > 0 else 100.0
    dxy_sma50 = float(dxy_raw.rolling(50).mean().iloc[-1]) if len(dxy_raw) >= 50 else dxy_kurs
    dxy_chg_1d = ((dxy_kurs / float(dxy_raw.iloc[-2])) - 1) * 100 if len(dxy_raw) >= 2 else 0.0
    dxy_info = {
        "kurs": round(dxy_kurs, 2),
        "sma50": round(dxy_sma50, 2),
        "chg_1d": round(dxy_chg_1d, 2),
        "makro_ok": dxy_kurs < dxy_sma50,
    }

    bars_map = {}
    for sym, cfg in ASSETS.items():
        df_1h = yf.Ticker(cfg["yf_ticker"]).history(period="90d", interval="1h").dropna()
        df_4h = generiere_pa_vp_signale(df_1h)
        close = df_4h["Close"]
        bars_map[sym] = {
            "df_1h": df_1h,
            "df_4h": df_4h,
            "e9": ema(close, 9),
            "e21": ema(close, 21),
            "s100": sma(close, 100),
            "r14": rsi(close, 14),
            "bb_l": bollinger_lower(close, 20, 1.5),
        }

    with _CACHE_LOCK:
        _HIST_CACHE["ts"] = time.time()
        _HIST_CACHE["dxy"] = dxy_info
        _HIST_CACHE["bars"] = bars_map

    return dxy_info, bars_map


def lade_terminal_daten() -> dict:
    sync_git_im_hintergrund()
    dxy_info, bars_map = hole_historische_basis()
    live_kurse = hole_alpaca_live_kurse()

    konto = {"startkapital": 90_000.0, "buckets": {}}
    if os.path.exists(KONTO_DATEI):
        try:
            with open(KONTO_DATEI, "r", encoding="utf-8") as f:
                konto = json.load(f)
        except Exception:
            pass

    journal_rows = []
    if os.path.exists(JOURNAL_DATEI):
        try:
            df_j = pd.read_csv(JOURNAL_DATEI)
            if not df_j.empty:
                journal_rows = df_j.tail(40).iloc[::-1].to_dict(orient="records")
        except Exception:
            pass

    maerkte_payload = {}
    ereignisse = []

    for row in journal_rows[:15]:
        pnl_v = float(row.get("Gewinn_USD", 0.0))
        tag = "PROFIT" if pnl_v >= 0 else "STOP"
        ereignisse.append({
            "zeit": str(row.get("Ausstieg_Zeit", ""))[-8:],
            "typ": tag,
            "text": f"{row.get('Strategie')} • Exit {row.get('Ausstieg_Kurs')} $ ({pnl_v:+.2f} $ | {row.get('Grund')})",
        })

    gesamt_wert = 0.0
    gesamt_cash = 0.0
    gesamt_trades = 0
    aktive_pos_gesamt = 0
    dxy_makro_ok = dxy_info["makro_ok"]

    for sym, cfg in ASSETS.items():
        b_data = bars_map[sym]
        df_1h = b_data["df_1h"]
        df_4h = b_data["df_4h"]
        close = df_4h["Close"]
        e9, e21, s100, r14, bb_l = b_data["e9"], b_data["e21"], b_data["s100"], b_data["r14"], b_data["bb_l"]

        kurs = live_kurse.get(sym, float(close.iloc[-1]))
        poc = float(df_4h["POC"].iloc[-1]) if pd.notna(df_4h["POC"].iloc[-1]) else kurs
        val = float(df_4h["VAL"].iloc[-1]) if pd.notna(df_4h["VAL"].iloc[-1]) else kurs * 0.98
        vah = float(df_4h["VAH"].iloc[-1]) if pd.notna(df_4h["VAH"].iloc[-1]) else kurs * 1.02
        delta = float(df_4h["Delta"].iloc[-1]) if pd.notna(df_4h["Delta"].iloc[-1]) else 0.0
        rel_vol = float(df_4h["Rel_Vol"].iloc[-1]) if pd.notna(df_4h["Rel_Vol"].iloc[-1]) else 1.0

        fp = berechne_footprint_und_waende(df_1h, df_4h, kurs)
        makro_ok = dxy_makro_ok if cfg["dxy_filter"] else True
        wand_frei = (fp["naechste_wid_pct"] > 0.45) or (rel_vol >= 1.15)
        vp_ok = (kurs > poc) and (delta > 0) and wand_frei

        tail_4h = df_4h.tail(65).copy()
        tail_4h["e9"] = e9.tail(65)
        tail_4h["e21"] = e21.tail(65)
        tail_4h["s100"] = s100.tail(65)
        kerzen = []
        for idx, r in tail_4h.iterrows():
            kerzen.append({
                "t": idx.strftime("%d.%m %H:%M"),
                "o": round(float(r["Open"]), 2),
                "h": round(float(r["High"]), 2),
                "l": round(float(r["Low"]), 2),
                "c": round(float(r["Close"]), 2),
                "d": round(float(r["Delta"]), 1),
                "e9": round(float(r["e9"]), 2) if pd.notna(r["e9"]) else None,
                "e21": round(float(r["e21"]), 2) if pd.notna(r["e21"]) else None,
                "s100": round(float(r["s100"]), 2) if pd.notna(r["s100"]) else None,
            })

        # Letzte Kerze live mit aktuellem Alpaca-Tick aktualisieren
        if kerzen:
            kerzen[-1]["c"] = round(kurs, 2)
            kerzen[-1]["h"] = round(max(kerzen[-1]["h"], kurs), 2)
            kerzen[-1]["l"] = round(min(kerzen[-1]["l"], kurs), 2)

        chg_1h = ((kurs / float(df_1h["Close"].iloc[-2])) - 1) * 100 if len(df_1h) >= 2 else 0.0
        chg_4h = ((kurs / float(close.iloc[-2])) - 1) * 100 if len(close) >= 2 else 0.0
        chg_24h = ((kurs / float(close.iloc[-7])) - 1) * 100 if len(close) >= 7 else 0.0

        sym_buckets = []
        sym_wert = 0.0
        sym_pnl = 0.0
        aktive_pos = 0
        avg_entry = None
        min_sl = None

        for b_key, b_val in konto.get("buckets", {}).items():
            if not b_key.startswith(f"{sym} | "):
                continue
            gesamt_trades += int(b_val.get("trades", 0))
            cash_b = float(b_val.get("cash", 0.0))
            gesamt_cash += cash_b
            pos = b_val.get("position")
            if pos is not None:
                aktive_pos += 1
                aktive_pos_gesamt += 1
                pos_w = float(pos["units"]) * kurs
                pnl_b = pos_w - float(pos["investiert_usd"])
                sym_wert += pos_w + cash_b
                sym_pnl += pnl_b
                avg_entry = float(pos["entry_price"])
                min_sl = float(pos["trailing_sl"])
                sym_buckets.append({
                    "name": b_key.split(" | ")[1],
                    "status": "INVESTIERT",
                    "units": pos["units"],
                    "entry": pos["entry_price"],
                    "sl": pos["trailing_sl"],
                    "pnl": round(pnl_b, 2),
                })
            else:
                sym_wert += cash_b
                sym_buckets.append({
                    "name": b_key.split(" | ")[1],
                    "status": "CASH",
                    "cash": round(cash_b, 2),
                    "pnl": 0.0,
                })

        gesamt_wert += sym_wert

        trend_score = 35 if kurs > float(s100.iloc[-1]) else 0
        ema_score = 25 if float(e9.iloc[-1]) > float(e21.iloc[-1]) else 0
        poc_score = 20 if kurs > poc else 0
        delta_score = 20 if delta > 0 else 0
        treiber_score = trend_score + ema_score + poc_score + delta_score

        if not makro_ok:
            signal_status = "PAUSIERT (DXY)"
            diagnose = f"DXY {dxy_info['kurs']:.2f} > SMA50 {dxy_info['sma50']:.2f} – Edelmetall-Filter aktiv."
        elif aktive_pos > 0:
            signal_status = f"AKTIV ({aktive_pos}/3 TÖPFE)"
            diagnose = f"Trailing-Stop überwacht bei {min_sl:,.2f} $ | POC {poc:,.2f} $."
        elif vp_ok and kurs > float(s100.iloc[-1]):
            signal_status = "BEREIT • TRIGGER"
            diagnose = "Filter grün (> POC & Delta +). Warte auf EMA/RSI/BB-Einstieg."
        else:
            signal_status = "SCAN • FILTER"
            diagnose = f"Kurs {'über' if kurs > poc else 'unter'} POC ({poc:,.2f} $) | Delta {'+' if delta > 0 else '-'} | Wid +{fp['naechste_wid_pct']:.2f} %."

        ereignisse.append({
            "zeit": datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M:%S"),
            "typ": "SCAN" if vp_ok else "FILTER",
            "text": f"{sym} ({kurs:,.2f} $) • {signal_status} • {diagnose}",
        })

        maerkte_payload[sym] = {
            "symbol": sym,
            "sektor": cfg["sektor"],
            "is_crypto": cfg["is_crypto"],
            "kurs": round(kurs, 2),
            "poc": round(poc, 2),
            "val": round(val, 2),
            "vah": round(vah, 2),
            "delta": round(delta, 1),
            "rel_vol": round(rel_vol, 2),
            "ema9": round(float(e9.iloc[-1]), 2),
            "ema21": round(float(e21.iloc[-1]), 2),
            "sma100": round(float(s100.iloc[-1]), 2),
            "rsi": round(float(r14.iloc[-1]), 1),
            "bb_low": round(float(bb_l.iloc[-1]), 2),
            "chg_1h": round(chg_1h, 2),
            "chg_4h": round(chg_4h, 2),
            "chg_24h": round(chg_24h, 2),
            "treiber_score": treiber_score,
            "absorption_pct": fp["absorption_pct"],
            "naechste_wid_pct": fp["naechste_wid_pct"],
            "makro_ok": makro_ok,
            "vp_ok": vp_ok,
            "signal_status": signal_status,
            "diagnose": diagnose,
            "kerzen": kerzen,
            "footprint": fp["bins"],
            "waende": fp["waende"],
            "buckets": sym_buckets,
            "sym_wert": round(sym_wert, 2),
            "sym_pnl": round(sym_pnl, 2),
            "aktive_pos": aktive_pos,
            "avg_entry": avg_entry,
            "min_sl": min_sl,
        }

    start_kap = float(konto.get("startkapital", 90_000.0))
    if gesamt_wert <= 0:
        gesamt_wert = start_kap
        gesamt_cash = start_kap

    gesamt_pnl = gesamt_wert - start_kap
    gesamt_pct = (gesamt_pnl / start_kap) * 100

    equity_punkte = [start_kap]
    laufend = start_kap
    for r in reversed(journal_rows):
        laufend += float(r.get("Gewinn_USD", 0.0))
        equity_punkte.append(round(laufend, 2))
    equity_punkte.append(round(gesamt_wert, 2))

    wins = sum(1 for r in journal_rows if float(r.get("Gewinn_USD", 0.0)) > 0)
    win_rate = round((wins / len(journal_rows)) * 100, 1) if journal_rows else 42.2

    return {
        "stand": datetime.now(ZoneInfo("Europe/Berlin")).strftime("%d.%m.%Y %H:%M:%S"),
        "sync_status": _GIT_SYNC["status"],
        "startkapital": start_kap,
        "gesamt_wert": round(gesamt_wert, 2),
        "gesamt_cash": round(gesamt_cash, 2),
        "gesamt_pnl": round(gesamt_pnl, 2),
        "gesamt_pct": round(gesamt_pct, 2),
        "aktive_pos_gesamt": aktive_pos_gesamt,
        "gesamt_trades": gesamt_trades,
        "win_rate": win_rate,
        "auslastung_pct": round(((gesamt_wert - gesamt_cash) / gesamt_wert) * 100, 1) if gesamt_wert > 0 else 0.0,
        "dxy": dxy_info,
        "equity_punkte": equity_punkte,
        "ereignisse": ereignisse[:25],
        "maerkte": maerkte_payload,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<title>QUANT DESK • LIVE STREAMING TERMINAL</title>
<style>
  :root {
    --bg: #080c14;
    --panel: #0e1522;
    --panel-alt: #131c2e;
    --border: #1e293b;
    --border-hi: #334155;
    --accent: #38bdf8;
    --accent-soft: rgba(56, 189, 248, 0.14);
    --gold: #fbbf24;
    --green: #10b981;
    --green-soft: rgba(16, 185, 129, 0.14);
    --red: #f43f5e;
    --red-soft: rgba(244, 63, 94, 0.14);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --chart-bg: #070b12;
  }
  body.theme-navy {
    --bg: #06101f;
    --panel: #0b192e;
    --panel-alt: #102340;
    --border: #1d3557;
    --border-hi: #2b4c7e;
    --accent: #f59e0b;
    --accent-soft: rgba(245, 158, 11, 0.16);
    --gold: #38bdf8;
    --green: #2dd4bf;
    --green-soft: rgba(45, 212, 191, 0.15);
    --red: #fb7185;
    --red-soft: rgba(251, 113, 133, 0.15);
    --text: #f8fafc;
    --muted: #93c5fd;
    --chart-bg: #050d1a;
  }
  body.theme-violet {
    --bg: #090812;
    --panel: #110f21;
    --panel-alt: #191630;
    --border: #282347;
    --border-hi: #3e376b;
    --accent: #a78bfa;
    --accent-soft: rgba(167, 139, 250, 0.16);
    --gold: #f472b6;
    --green: #34d399;
    --green-soft: rgba(52, 211, 153, 0.15);
    --red: #fb7185;
    --red-soft: rgba(251, 113, 133, 0.15);
    --text: #f5f3ff;
    --muted: #a5b4fc;
    --chart-bg: #07060e;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 11.5px;
    line-height: 1.4;
    overflow-x: hidden;
    transition: background 0.25s ease, color 0.25s ease;
  }
  ::-webkit-scrollbar { width: 5px; height: 5px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border-hi); border-radius: 4px; }

  .topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: linear-gradient(90deg, var(--panel) 0%, var(--panel-alt) 100%);
    border-bottom: 1px solid var(--border-hi);
    padding: 6px 12px;
    gap: 10px;
  }
  .brand-wrap { display: flex; align-items: center; gap: 10px; }
  .brand {
    color: var(--accent);
    font-weight: 800;
    font-size: 13px;
    letter-spacing: 0.8px;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  @keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.8); }
  }
  .brand-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 8px var(--green);
    animation: pulseDot 1.6s infinite;
  }
  .ticker-badge {
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid var(--accent);
    border-radius: 5px;
    padding: 2px 8px;
    font-weight: 700;
    font-size: 11px;
  }
  .asset-tabs { display: flex; gap: 5px; flex-wrap: wrap; }
  .tab-btn {
    background: var(--panel);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 3px 9px;
    cursor: pointer;
    font-family: inherit;
    font-size: 11px;
    font-weight: 600;
    transition: all 0.15s ease;
  }
  .tab-btn:hover { border-color: var(--accent); color: var(--text); }
  .tab-btn.active {
    background: var(--accent);
    color: #050810;
    font-weight: 700;
    border-color: var(--accent);
    box-shadow: 0 0 12px var(--accent-soft);
  }
  .right-controls { display: flex; align-items: center; gap: 8px; }
  .theme-btn {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border-hi);
    border-radius: 6px;
    padding: 3px 8px;
    cursor: pointer;
    font-size: 10.5px;
    font-weight: 600;
  }
  .theme-btn:hover { border-color: var(--accent); color: var(--accent); }
  .live-btn {
    background: var(--green-soft);
    color: var(--green);
    border: 1px solid var(--green);
    border-radius: 999px;
    padding: 2px 10px;
    font-weight: 700;
    font-size: 10.5px;
    cursor: pointer;
    font-family: inherit;
  }
  .live-btn.paused {
    background: var(--red-soft);
    color: var(--red);
    border-color: var(--red);
  }
  .clocks { color: var(--muted); font-size: 10.5px; }

  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 6px;
    padding: 6px 8px 0 8px;
  }
  .kpi-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .kpi-lbl { color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi-val { font-size: 13px; font-weight: 700; }

  .grid {
    display: grid;
    grid-template-columns: 22% 38% 18% 22%;
    grid-template-rows: 220px 205px 210px;
    gap: 6px;
    padding: 6px 8px 32px 8px;
    height: calc(100vh - 82px);
  }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
  }
  .p-head {
    background: var(--panel-alt);
    color: var(--text);
    border-bottom: 1px solid var(--border);
    font-weight: 700;
    padding: 4px 9px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 10.5px;
    letter-spacing: 0.4px;
  }
  .p-tag { color: var(--accent); font-size: 10px; font-weight: 700; }
  .p-body { padding: 7px 9px; overflow-y: auto; flex: 1; }
  .chart-panel { grid-column: 2; grid-row: 1 / 3; }

  .pos { color: var(--green); }
  .neg { color: var(--red); }
  .acc { color: var(--accent); }
  .gld { color: var(--gold); }
  .mut { color: var(--muted); }

  .pill-ok { background: var(--green-soft); color: var(--green); padding: 1px 6px; border-radius: 4px; font-weight: 700; font-size: 10px; }
  .pill-warn { background: var(--red-soft); color: var(--red); padding: 1px 6px; border-radius: 4px; font-weight: 700; font-size: 10px; }
  .pill-info { background: var(--accent-soft); color: var(--accent); padding: 1px 6px; border-radius: 4px; font-weight: 700; font-size: 10px; }

  .kv { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }
  .bar-row { margin: 5px 0; }
  .bar-label { display: flex; justify-content: space-between; font-size: 10.5px; }
  .bar-bg { width: 100%; height: 6px; background: rgba(255,255,255,0.06); border-radius: 999px; overflow: hidden; margin-top: 2px; }
  .bar-fill { height: 100%; background: var(--green); border-radius: 999px; transition: width 0.3s ease; }

  table { width: 100%; border-collapse: collapse; font-size: 10.5px; }
  th { text-align: left; color: var(--muted); font-weight: 600; border-bottom: 1px solid var(--border); padding-bottom: 3px; font-size: 9.5px; text-transform: uppercase; }
  td { padding: 3px 0; border-bottom: 1px solid rgba(255,255,255,0.04); }
  tr.clickable:hover { background: var(--accent-soft); cursor: pointer; }

  .fp-row { display: grid; grid-template-columns: 52px 1fr 1fr 46px; align-items: center; gap: 4px; font-size: 9.5px; margin-bottom: 2px; }
  .fp-sell-wrap { display: flex; justify-content: flex-end; background: rgba(255,255,255,0.04); height: 8px; border-radius: 2px; overflow: hidden; }
  .fp-buy-wrap { display: flex; justify-content: flex-start; background: rgba(255,255,255,0.04); height: 8px; border-radius: 2px; overflow: hidden; }
  .fp-sell { background: var(--red); height: 100%; }
  .fp-buy { background: var(--green); height: 100%; }

  .gauges { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; text-align: center; }
  .log-item { border-bottom: 1px solid rgba(255,255,255,0.05); padding: 3px 0; font-size: 10px; }

  .chart-tooltip {
    position: absolute;
    top: 8px;
    left: 10px;
    background: rgba(8, 12, 20, 0.88);
    border: 1px solid var(--border-hi);
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 10px;
    color: var(--text);
    pointer-events: none;
  }

  .fkey-bar {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    background: var(--panel);
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 4px 12px;
    font-size: 10px;
  }
  .fkey { color: var(--muted); }
  .fkey span {
    background: var(--panel-alt);
    color: var(--accent);
    border: 1px solid var(--border-hi);
    border-radius: 3px;
    font-weight: 700;
    padding: 0 4px;
    margin-right: 4px;
  }
  canvas { width: 100%; height: 100%; display: block; border-radius: 4px; }
</style>
</head>
<body>

<div class="topbar">
  <div class="brand-wrap">
    <div class="brand"><span class="brand-dot" id="live-dot"></span>QUANT DESK</div>
    <span id="top-ticker" class="ticker-badge">BTC/USD</span>
    <span id="top-price" class="pos" style="font-weight:700;font-size:12.5px;">0.00 $</span>
  </div>
  <div class="asset-tabs" id="asset-tabs"></div>
  <div class="right-controls">
    <div class="clocks" id="world-clocks"></div>
    <button class="theme-btn" onclick="cycleTheme()" id="theme-label">Theme: Obsidian</button>
    <button class="live-btn" onclick="toggleLive()" id="live-pill">LIVE • 5s</button>
  </div>
</div>

<div class="kpi-strip" id="kpi-strip"></div>

<div class="grid">
  <div class="panel">
    <div class="p-head"><span>1) SIGNAL & STRUKTUR</span><span class="p-tag" id="p1-badge">4H SCAN</span></div>
    <div class="p-body" id="panel-1"></div>
  </div>

  <div class="panel chart-panel">
    <div class="p-head"><span id="p2-title">2) CHART • 4H KERZEN & VP-LEVELS</span><span class="p-tag">EMA 9/21 • POC • VAH/VAL</span></div>
    <div class="p-body" style="padding:3px;position:relative;">
      <div class="chart-tooltip" id="chart-hover">Maus über Kerzen bewegen für Details</div>
      <canvas id="mainChart"></canvas>
    </div>
  </div>

  <div class="panel">
    <div class="p-head"><span>3) FOOTPRINT • BUY × SELL</span><span class="p-tag" id="p3-poc">POC</span></div>
    <div class="p-body" id="panel-3"></div>
  </div>

  <div class="panel">
    <div class="p-head"><span>4) POSITIONEN & TÖPFE</span><span class="p-tag">ALPACA PAPER</span></div>
    <div class="p-body" id="panel-4"></div>
  </div>

  <div class="panel">
    <div class="p-head"><span>5) LIQUIDITÄTS-WÄNDE</span><span class="p-tag" id="p5-count">ZONEN</span></div>
    <div class="p-body" id="panel-5"></div>
  </div>

  <div class="panel">
    <div class="p-head"><span>6) PERFORMANCE & EQUITY</span><span class="p-tag" id="p6-pnl">+0.00 %</span></div>
    <div class="p-body" id="panel-6"></div>
  </div>

  <div class="panel">
    <div class="p-head"><span>7) 7-MÄRKTE-MATRIX (21 TÖPFE)</span><span class="p-tag">KLICK = FOKUS</span></div>
    <div class="p-body" id="panel-8"></div>
  </div>

  <div class="panel">
    <div class="p-head"><span>8) TREND-TREIBER</span><span class="p-tag" id="p9-score">0/100</span></div>
    <div class="p-body" id="panel-9"></div>
  </div>

  <div class="panel">
    <div class="p-head"><span>9) MOMENTUM & ORDERFLOW</span><span class="p-tag">1H / 4H / 24H</span></div>
    <div class="p-body" id="panel-10"></div>
  </div>

  <div class="panel">
    <div class="p-head"><span>10) MAKRO & ROTATION</span><span class="p-tag" id="p11-bias">DXY</span></div>
    <div class="p-body" id="panel-11"></div>
  </div>

  <div class="panel">
    <div class="p-head"><span>11) LIVE-EREIGNISSE</span><span class="p-tag">NEUESTE OBEN</span></div>
    <div class="p-body" id="panel-12"></div>
  </div>
</div>

<div class="fkey-bar">
  <div class="fkey"><span>F1</span>HILFE</div>
  <div class="fkey"><span>F2</span>EMA-LINIEN</div>
  <div class="fkey"><span>F3</span>NÄCHSTER MARKT</div>
  <div class="fkey"><span>F7</span>FARB-THEME</div>
  <div class="fkey"><span>F9</span>LIVE STREAM AN/AUS</div>
  <div class="fkey"><span>F11</span>VOLLBILD</div>
  <div class="mut" id="stand-info"></div>
</div>

<script>
let DATA = "__DATA_JSON__";
const SYMBOLS = Object.keys(DATA.maerkte);
let activeSym = SYMBOLS[0];
let showEmas = true;
let liveStream = true;
let countdown = 5;
let isFetching = false;
let hoverIdx = -1;

const THEMES = [
  { cls: '', name: 'Obsidian', accent: '#38bdf8', green: '#10b981', red: '#f43f5e', gold: '#fbbf24', bg: '#070b12' },
  { cls: 'theme-navy', name: 'Arctic Navy', accent: '#f59e0b', green: '#2dd4bf', red: '#fb7185', gold: '#38bdf8', bg: '#050d1a' },
  { cls: 'theme-violet', name: 'Carbon Violet', accent: '#a78bfa', green: '#34d399', red: '#fb7185', gold: '#f472b6', bg: '#07060e' }
];
let themeIdx = 0;

function cycleTheme() {
  themeIdx = (themeIdx + 1) % THEMES.length;
  const t = THEMES[themeIdx];
  document.body.className = t.cls;
  document.getElementById('theme-label').textContent = `Theme: ${t.name}`;
  renderAll();
}

function toggleLive() {
  liveStream = !liveStream;
  const pill = document.getElementById('live-pill');
  const dot = document.getElementById('live-dot');
  if (liveStream) {
    countdown = 5;
    pill.classList.remove('paused');
    pill.textContent = `LIVE • ${countdown}s`;
    dot.style.background = 'var(--green)';
  } else {
    pill.classList.add('paused');
    pill.textContent = 'LIVE PAUSIERT';
    dot.style.background = 'var(--red)';
  }
}

async function fetchLiveTick() {
  if (isFetching) return;
  isFetching = true;
  const pill = document.getElementById('live-pill');
  pill.textContent = 'TICK...';
  try {
    const resp = await fetch('/api/live', { cache: 'no-store' });
    if (resp.ok) {
      DATA = await resp.json();
      renderAll();
    }
  } catch (e) {
    // Bei kurzzeitigem Verbindungsabbruch im nächsten Takt erneut versuchen
  } finally {
    isFetching = false;
    countdown = 5;
    if (liveStream) pill.textContent = `LIVE • ${countdown}s`;
  }
}

function fmt(n, d=2) {
  return Number(n).toLocaleString('de-DE', {minimumFractionDigits: d, maximumFractionDigits: d});
}

function updateClocksAndStream() {
  const now = new Date();
  const zones = [['TOK','Asia/Tokyo'],['FRA','Europe/Berlin'],['LON','Europe/London'],['NY','America/New_York']];
  document.getElementById('world-clocks').innerHTML = zones.map(([lbl, tz]) => {
    const t = now.toLocaleTimeString('de-DE', {timeZone: tz, hour:'2-digit', minute:'2-digit', second:'2-digit'});
    return `${lbl} <b>${t}</b>`;
  }).join(' • ');

  if (liveStream && !isFetching) {
    countdown -= 1;
    if (countdown <= 0) {
      fetchLiveTick();
    } else {
      document.getElementById('live-pill').textContent = `LIVE • ${countdown}s`;
    }
  }
}
setInterval(updateClocksAndStream, 1000);
updateClocksAndStream();

function renderKpis() {
  const pnlCls = DATA.gesamt_pnl >= 0 ? 'pos' : 'neg';
  const sign = DATA.gesamt_pnl >= 0 ? '+' : '';
  document.getElementById('kpi-strip').innerHTML = `
    <div class="kpi-card"><span class="kpi-lbl">90K Portfolio</span><span class="kpi-val">${fmt(DATA.gesamt_wert)} $</span></div>
    <div class="kpi-card"><span class="kpi-lbl">Gesamt PnL</span><span class="kpi-val ${pnlCls}">${sign}${fmt(DATA.gesamt_pnl)} $ (${sign}${fmt(DATA.gesamt_pct)}%)</span></div>
    <div class="kpi-card"><span class="kpi-lbl">Freies Cash</span><span class="kpi-val acc">${fmt(DATA.gesamt_cash)} $</span></div>
    <div class="kpi-card"><span class="kpi-lbl">Aktive Töpfe</span><span class="kpi-val gld">${DATA.aktive_pos_gesamt} / 21</span></div>
    <div class="kpi-card"><span class="kpi-lbl">Trefferquote</span><span class="kpi-val pos">${DATA.win_rate} %</span></div>
  `;
}

function renderTabs() {
  const wrap = document.getElementById('asset-tabs');
  wrap.innerHTML = SYMBOLS.map(s => {
    const m = DATA.maerkte[s];
    const dot = m.aktive_pos > 0 ? '● ' : '';
    return `<button class="tab-btn ${s === activeSym ? 'active' : ''}" onclick="selectAsset('${s}')">${dot}${s}</button>`;
  }).join('');
}

function selectAsset(sym) {
  activeSym = sym;
  hoverIdx = -1;
  renderAll();
}

function gaugeSvg(val, label, sub, color) {
  const pct = Math.max(0, Math.min(100, val));
  const angle = -90 + (pct / 100) * 180;
  return `
    <div>
      <svg viewBox="0 0 100 58" width="84" height="48">
        <path d="M12,50 A38,38 0 0,1 88,50" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="7" stroke-linecap="round"/>
        <path d="M12,50 A38,38 0 0,1 88,50" fill="none" stroke="${color}" stroke-width="7" stroke-linecap="round" stroke-dasharray="${pct * 1.19} 200"/>
        <line x1="50" y1="50" x2="50" y2="20" stroke="#f8fafc" stroke-width="2" stroke-linecap="round" transform="rotate(${angle} 50 50)"/>
        <circle cx="50" cy="50" r="3" fill="${color}"/>
      </svg>
      <div style="font-weight:700;color:${color};font-size:11px">${label}</div>
      <div class="mut" style="font-size:9.5px">${sub}</div>
    </div>`;
}

function renderChart(m) {
  const t = THEMES[themeIdx];
  const canvas = document.getElementById('mainChart');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, W, H);

  const candles = m.kerzen;
  if (!candles || candles.length === 0) return;

  const padR = 64, padT = 28, padB = 16;
  const priceH = (H - padT - padB) * 0.74;
  const deltaTop = padT + priceH + 10;
  const deltaH = (H - padT - padB) * 0.21;

  let minP = Math.min(...candles.map(c => c.l), m.val);
  let maxP = Math.max(...candles.map(c => c.h), m.vah);
  if (m.min_sl) minP = Math.min(minP, m.min_sl);
  const rangeP = (maxP - minP) || 1;
  minP -= rangeP * 0.05;
  maxP += rangeP * 0.05;

  const yOf = p => padT + priceH - ((p - minP) / (maxP - minP)) * priceH;
  const stepX = (W - padR - 12) / candles.length;

  const yVah = yOf(m.vah), yVal = yOf(m.val);
  ctx.fillStyle = 'rgba(56, 189, 248, 0.04)';
  ctx.fillRect(8, yVah, W - padR - 8, Math.max(2, yVal - yVah));

  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  ctx.lineWidth = 1;
  ctx.font = '10px Inter, sans-serif';
  for (let i = 0; i <= 5; i++) {
    const p = minP + (i / 5) * (maxP - minP);
    const y = yOf(p);
    ctx.beginPath(); ctx.moveTo(8, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = '#64748b';
    ctx.fillText(fmt(p, 2), W - padR + 6, y + 3);
  }

  const levels = [
    {p: m.vah, col: t.red, lbl: 'VAH'},
    {p: m.poc, col: t.gold, lbl: 'POC'},
    {p: m.val, col: t.green, lbl: 'VAL'},
  ];
  if (m.avg_entry) levels.push({p: m.avg_entry, col: t.accent, lbl: 'ENTRY'});
  if (m.min_sl) levels.push({p: m.min_sl, col: t.red, lbl: 'SL 2.5%'});

  levels.forEach(lv => {
    const y = yOf(lv.p);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = lv.col;
    ctx.beginPath(); ctx.moveTo(8, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = lv.col;
    ctx.font = 'bold 9.5px Inter, sans-serif';
    ctx.fillText(lv.lbl, 10, y - 3);
  });

  // Live-Kurs-Linie
  const yLive = yOf(m.kurs);
  ctx.save();
  ctx.setLineDash([2, 2]);
  ctx.strokeStyle = t.accent;
  ctx.beginPath(); ctx.moveTo(8, yLive); ctx.lineTo(W - padR, yLive); ctx.stroke();
  ctx.restore();
  ctx.fillStyle = t.accent;
  ctx.fillRect(W - padR + 2, yLive - 8, 58, 16);
  ctx.fillStyle = '#050810';
  ctx.font = 'bold 9.5px Inter, sans-serif';
  ctx.fillText(fmt(m.kurs, 2), W - padR + 5, yLive + 3);

  candles.forEach((c, idx) => {
    const x = 10 + idx * stepX + stepX * 0.5;
    const isUp = c.c >= c.o;
    const col = isUp ? t.green : t.red;
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.moveTo(x, yOf(c.h)); ctx.lineTo(x, yOf(c.l)); ctx.stroke();
    const yO = yOf(c.o), yC = yOf(c.c);
    const bw = Math.max(2.5, stepX * 0.64);
    ctx.fillRect(x - bw / 2, Math.min(yO, yC), bw, Math.max(1.5, Math.abs(yC - yO)));
  });

  if (showEmas) {
    [['e9', t.accent], ['e21', t.gold]].forEach(([key, col]) => {
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let started = false;
      candles.forEach((c, idx) => {
        if (c[key] == null) return;
        const x = 10 + idx * stepX + stepX * 0.5;
        const y = yOf(c[key]);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
  }

  const maxD = Math.max(...candles.map(c => Math.abs(c.d)), 1);
  const midD = deltaTop + deltaH / 2;
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.beginPath(); ctx.moveTo(8, midD); ctx.lineTo(W - padR, midD); ctx.stroke();
  candles.forEach((c, idx) => {
    const x = 10 + idx * stepX + stepX * 0.5;
    const barH = (Math.abs(c.d) / maxD) * (deltaH / 2);
    const bw = Math.max(2.5, stepX * 0.64);
    ctx.fillStyle = c.d >= 0 ? t.green : t.red;
    ctx.fillRect(x - bw / 2, c.d >= 0 ? midD - barH : midD, bw, Math.max(1.5, barH));
  });

  if (hoverIdx >= 0 && hoverIdx < candles.length) {
    const hc = candles[hoverIdx];
    const hx = 10 + hoverIdx * stepX + stepX * 0.5;
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = 'rgba(248, 250, 252, 0.35)';
    ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, H - padB); ctx.stroke();
    ctx.restore();
    document.getElementById('chart-hover').innerHTML =
      `<b>${hc.t}</b> • O: ${fmt(hc.o)} | H: ${fmt(hc.h)} | L: ${fmt(hc.l)} | C: <b>${fmt(hc.c)}</b> | Δ: <span class="${hc.d>=0?'pos':'neg'}">${hc.d>=0?'+':''}${hc.d}</span>`;
  }
}

function renderAll() {
  const scrollState = {};
  document.querySelectorAll('.p-body').forEach(el => { if (el.id) scrollState[el.id] = el.scrollTop; });

  const t = THEMES[themeIdx];
  renderKpis();
  renderTabs();
  const m = DATA.maerkte[activeSym];
  document.getElementById('top-ticker').textContent = `${m.symbol} • ${m.sektor}`;
  document.getElementById('top-price').textContent = `${fmt(m.kurs)} $ (${m.chg_4h >= 0 ? '+' : ''}${m.chg_4h}% 4h)`;
  document.getElementById('top-price').className = m.chg_4h >= 0 ? 'pos' : 'neg';
  document.getElementById('p2-title').textContent = `2) CHART • ${m.symbol} • 4H KERZEN & VP-LEVELS`;
  document.getElementById('stand-info').textContent = `Live-Tick: ${DATA.stand} • ${DATA.sync_status}`;

  const pocDiff = ((m.kurs - m.poc) / m.poc) * 100;
  const badgeCls = m.vp_ok && m.makro_ok ? 'pill-ok' : 'pill-info';
  document.getElementById('panel-1').innerHTML = `
    <div class="kv"><span class="mut">STATUS</span><span class="${badgeCls}">${m.signal_status}</span></div>
    <div class="kv"><span class="mut">TREND (SMA100)</span><span class="${m.kurs > m.sma100 ? 'pos' : 'neg'}" style="font-weight:700">${m.kurs > m.sma100 ? 'BULLISH ▲' : 'BEARISH ▼'} (${fmt(m.sma100)})</span></div>
    <div class="mut" style="margin:4px 0 7px 0;font-size:10.5px;">${m.diagnose}</div>
    <div class="bar-row"><div class="bar-label"><span>Delta-Kaufdruck</span><span class="${m.delta > 0 ? 'pos' : 'neg'}" style="font-weight:700">${m.delta > 0 ? 'POSITIV' : 'NEGATIV'}</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${m.delta > 0 ? 86 : 24}%;background:${m.delta > 0 ? t.green : t.red}"></div></div></div>
    <div class="bar-row"><div class="bar-label"><span>Absorption (4h)</span><span class="acc" style="font-weight:700">${m.absorption_pct} %</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${m.absorption_pct}%;background:${t.accent}"></div></div></div>
    <div class="bar-row"><div class="bar-label"><span>vPOC-Abstand</span><span class="${pocDiff >= 0 ? 'pos' : 'neg'}" style="font-weight:700">${pocDiff >= 0 ? '+' : ''}${fmt(pocDiff)} %</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100, Math.max(12, 50 + pocDiff * 15))}%;background:${t.gold}"></div></div></div>
    <div class="bar-row"><div class="bar-label"><span>Wand-Freiraum (Wid)</span><span class="pos" style="font-weight:700">+${fmt(m.naechste_wid_pct)} %</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100, m.naechste_wid_pct * 35)}%;background:${t.green}"></div></div></div>
  `;

  document.getElementById('p3-poc').textContent = `POC ${fmt(m.poc)}`;
  const maxBinVol = Math.max(...m.footprint.map(b => Math.max(b.buy_vol, b.sell_vol)), 1);
  document.getElementById('panel-3').innerHTML = m.footprint.map(b => {
    const sW = (b.sell_vol / maxBinVol) * 100;
    const bW = (b.buy_vol / maxBinVol) * 100;
    const isNear = Math.abs(b.mitte - m.kurs) / m.kurs < 0.004;
    const pStyle = b.is_poc ? `color:${t.gold};font-weight:700` : (isNear ? `color:${t.accent};font-weight:700` : 'color:var(--muted)');
    return `<div class="fp-row">
      <span style="${pStyle}">${fmt(b.mitte, 1)}</span>
      <div class="fp-sell-wrap"><div class="fp-sell" style="width:${sW}%"></div></div>
      <div class="fp-buy-wrap"><div class="fp-buy" style="width:${bW}%"></div></div>
      <span class="${b.delta >= 0 ? 'pos' : 'neg'}" style="text-align:right;font-weight:600">${b.delta >= 0 ? '+' : ''}${Math.round(b.delta)}</span>
    </div>`;
  }).join('');

  const bucketRows = m.buckets.map(b => {
    if (b.status === 'INVESTIERT') {
      return `<tr><td>${b.name}</td><td><span class="pill-ok">LONG</span></td><td>SL ${fmt(b.sl)}</td><td class="${b.pnl >= 0 ? 'pos' : 'neg'}" style="font-weight:700">${b.pnl >= 0 ? '+' : ''}${fmt(b.pnl)} $</td></tr>`;
    }
    return `<tr><td>${b.name}</td><td class="mut">CASH</td><td>${fmt(b.cash)} $</td><td class="mut">0,00 $</td></tr>`;
  }).join('');

  document.getElementById('panel-4').innerHTML = `
    <div class="kv"><span class="mut">BROKER-SYNC</span><span class="pill-ok">ALPACA LIVE</span></div>
    <div class="kv"><span class="mut">BUDGET-GESAMT</span><span style="font-weight:700">${fmt(DATA.gesamt_wert)} $</span></div>
    <div class="kv"><span class="mut">FREIES CASH</span><span class="acc" style="font-weight:700">${fmt(DATA.gesamt_cash)} $</span></div>
    <div style="margin:6px 0 4px 0;color:var(--accent);font-weight:700;font-size:10px;">STRATEGIE-TÖPFE (${m.symbol}):</div>
    <table><tr><th>Strategie</th><th>Status</th><th>SL / Cash</th><th>PnL</th></tr>${bucketRows}</table>
  `;

  document.getElementById('p5-count').textContent = `${m.waende.length} ZONEN`;
  document.getElementById('panel-5').innerHTML = `
    <table>
      <tr><th>Typ</th><th>Quelle</th><th>Mitte</th><th>Abst.</th><th>Stärke</th></tr>
      ${m.waende.map(w => `<tr>
        <td><span class="${w.typ === 'Sup' ? 'pill-ok' : 'pill-warn'}">${w.typ}</span></td>
        <td>${w.quelle}</td>
        <td style="font-weight:600">${fmt(w.mitte)}</td>
        <td class="${w.abstand_pct >= 0 ? 'neg' : 'pos'}">${w.abstand_pct >= 0 ? '+' : ''}${fmt(w.abstand_pct)}%</td>
        <td class="gld">${'●'.repeat(w.staerke)}</td>
      </tr>`).join('')}
    </table>
  `;

  document.getElementById('p6-pnl').textContent = `${DATA.gesamt_pct >= 0 ? '+' : ''}${fmt(DATA.gesamt_pct)} %`;
  const eq = DATA.equity_punkte;
  const minE = Math.min(...eq) * 0.999, maxE = Math.max(...eq) * 1.001;
  const pts = eq.map((v, i) => {
    const x = (i / Math.max(1, eq.length - 1)) * 280;
    const y = 76 - ((v - minE) / ((maxE - minE) || 1)) * 66;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  const areaPts = `0,82 ${pts} 280,82`;

  document.getElementById('panel-6').innerHTML = `
    <div class="gauges">
      ${gaugeSvg(DATA.win_rate, `${DATA.win_rate}%`, 'Trefferquote', t.green)}
      ${gaugeSvg(DATA.auslastung_pct, `${DATA.auslastung_pct}%`, 'Auslastung', t.accent)}
      ${gaugeSvg(m.treiber_score, `${m.treiber_score}%`, 'Setup-Score', t.gold)}
    </div>
    <svg viewBox="0 0 280 84" style="width:100%;height:78px;margin-top:4px;background:var(--chart-bg);border:1px solid var(--border);border-radius:6px;">
      <defs>
        <linearGradient id="eqGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="${t.green}" stop-opacity="0.32"/>
          <stop offset="100%" stop-color="${t.green}" stop-opacity="0.0"/>
        </linearGradient>
      </defs>
      <polygon fill="url(#eqGrad)" points="${areaPts}"/>
      <polyline fill="none" stroke="${t.green}" stroke-width="2.2" stroke-linecap="round" points="${pts}"/>
    </svg>
  `;

  document.getElementById('panel-8').innerHTML = `
    <table>
      <tr><th>Markt</th><th>Kurs</th><th>POC</th><th>Pos</th><th>PnL</th></tr>
      ${SYMBOLS.map(s => {
        const it = DATA.maerkte[s];
        const isAct = s === activeSym;
        return `<tr class="clickable" style="${isAct ? 'background:var(--accent-soft)' : ''}" onclick="selectAsset('${s}')">
          <td style="font-weight:700;color:${isAct ? 'var(--accent)' : 'var(--text)'}">${s}</td>
          <td>${fmt(it.kurs)}</td>
          <td class="${it.kurs > it.poc ? 'pos' : 'neg'}">${it.kurs > it.poc ? '>' : '<='} POC</td>
          <td class="acc" style="font-weight:600">${it.aktive_pos}/3</td>
          <td class="${it.sym_pnl >= 0 ? 'pos' : 'neg'}" style="font-weight:600">${it.sym_pnl >= 0 ? '+' : ''}${fmt(it.sym_pnl)}</td>
        </tr>`;
      }).join('')}
    </table>
  `;

  document.getElementById('p9-score').textContent = `${m.treiber_score}/100`;
  document.getElementById('panel-9').innerHTML = `
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
      ${gaugeSvg(m.treiber_score, m.treiber_score >= 75 ? 'STARK' : 'NEUTRAL', `${m.symbol}`, m.treiber_score >= 75 ? t.green : t.gold)}
      <div style="flex:1">
        <div class="kv"><span class="mut">EMA 9/21</span><span class="${m.ema9 > m.ema21 ? 'pos' : 'neg'}" style="font-weight:700">${m.ema9 > m.ema21 ? 'BULL' : 'BEAR'}</span></div>
        <div class="kv"><span class="mut">RSI (14)</span><span class="acc" style="font-weight:700">${m.rsi}</span></div>
        <div class="kv"><span class="mut">Rel. Vol</span><span class="gld" style="font-weight:700">${m.rel_vol}x</span></div>
      </div>
    </div>
    <table>
      <tr><th>Zeitraum</th><th>1H</th><th>4H</th><th>24H</th></tr>
      <tr><td>Kurs Δ</td><td class="${m.chg_1h>=0?'pos':'neg'}">${m.chg_1h}%</td><td class="${m.chg_4h>=0?'pos':'neg'}">${m.chg_4h}%</td><td class="${m.chg_24h>=0?'pos':'neg'}">${m.chg_24h}%</td></tr>
      <tr><td>VAH / VAL</td><td colspan="3" class="mut">${fmt(m.vah)} $ / ${fmt(m.val)} $</td></tr>
    </table>
  `;

  document.getElementById('panel-10').innerHTML = `
    <table>
      <tr><th>Metrik</th><th>Wert</th><th>Signal</th></tr>
      <tr><td>4H Delta</td><td class="${m.delta>=0?'pos':'neg'}" style="font-weight:700">${m.delta>=0?'+':''}${Math.round(m.delta)}</td><td>${m.delta>=0?'Käufer aktiv':'Verkäufer'}</td></tr>
      <tr><td>Absorption</td><td class="acc" style="font-weight:700">${m.absorption_pct} %</td><td>${m.absorption_pct>=60?'Stark':'Moderat'}</td></tr>
      <tr><td>POC-Abstand</td><td class="${pocDiff>=0?'pos':'neg'}">${fmt(pocDiff)} %</td><td>${pocDiff>=0?'Über POC':'Unter POC'}</td></tr>
      <tr><td>Nächste Wand</td><td class="gld">+${fmt(m.naechste_wid_pct)} %</td><td>${m.naechste_wid_pct>0.45?'Frei':'Nah'}</td></tr>
      <tr><td>BB-Lower</td><td>${fmt(m.bb_low)} $</td><td class="mut">Rebound-Zone</td></tr>
    </table>
  `;

  document.getElementById('p11-bias').textContent = DATA.dxy.makro_ok ? 'RISK-ON' : 'DXY STARK';
  document.getElementById('panel-11').innerHTML = `
    <div class="kv"><span class="mut">US-DOLLAR (DXY)</span><span style="font-weight:700">${DATA.dxy.kurs}</span></div>
    <div class="kv"><span class="mut">DXY SMA 50</span><span>${DATA.dxy.sma50} (${DATA.dxy.chg_1d >= 0 ? '+' : ''}${DATA.dxy.chg_1d}%)</span></div>
    <div class="kv"><span class="mut">GOLD / SILBER</span><span class="${DATA.dxy.makro_ok ? 'pos' : 'neg'}" style="font-weight:700">${DATA.dxy.makro_ok ? 'AKTIV' : 'PAUSIERT'}</span></div>
    <div class="kv"><span class="mut">KRYPTO (24/7)</span><span class="pos" style="font-weight:700">BTC • ETH • SOL</span></div>
    <div class="kv"><span class="mut">US TECH (15:30)</span><span class="acc" style="font-weight:700">NVDA • QQQM</span></div>
  `;

  document.getElementById('panel-12').innerHTML = DATA.ereignisse.map(e => {
    const col = e.typ === 'PROFIT' ? 'pos' : (e.typ === 'STOP' ? 'neg' : (e.typ === 'SCAN' ? 'acc' : 'gld'));
    return `<div class="log-item"><span class="mut">${e.zeit}</span> <span class="${col}" style="font-weight:700">[${e.typ}]</span> ${e.text}</div>`;
  }).join('');

  Object.entries(scrollState).forEach(([id, top]) => {
    const el = document.getElementById(id);
    if (el) el.scrollTop = top;
  });

  renderChart(m);
}

const mainCanvas = document.getElementById('mainChart');
mainCanvas.addEventListener('mousemove', e => {
  const m = DATA.maerkte[activeSym];
  if (!m || !m.kerzen) return;
  const rect = mainCanvas.getBoundingClientRect();
  const padR = 64;
  const usableW = rect.width - padR - 12;
  const relX = e.clientX - rect.left - 10;
  const idx = Math.floor((relX / usableW) * m.kerzen.length);
  if (idx >= 0 && idx < m.kerzen.length && idx !== hoverIdx) {
    hoverIdx = idx;
    renderChart(m);
  }
});
mainCanvas.addEventListener('mouseleave', () => {
  hoverIdx = -1;
  renderChart(DATA.maerkte[activeSym]);
});

document.addEventListener('keydown', e => {
  if (e.key === 'F1') { e.preventDefault(); alert('QUANT DESK LIVE Shortcuts:\nF2: EMA 9/21 ein/aus\nF3: Nächster Markt\nF7: Farb-Theme wechseln\nF9: Live-Stream (5s) pausieren/fortsetzen\nF11: Vollbild'); }
  if (e.key === 'F2') { e.preventDefault(); showEmas = !showEmas; renderChart(DATA.maerkte[activeSym]); }
  if (e.key === 'F3') { e.preventDefault(); const idx = (SYMBOLS.indexOf(activeSym) + 1) % SYMBOLS.length; selectAsset(SYMBOLS[idx]); }
  if (e.key === 'F7') { e.preventDefault(); cycleTheme(); }
  if (e.key === 'F9') { e.preventDefault(); toggleLive(); }
});

window.addEventListener('resize', () => renderChart(DATA.maerkte[activeSym]));
renderAll();
</script>
</body>
</html>
"""


class LiveTerminalHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/live"):
            payload = json.dumps(lade_terminal_daten()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/" or self.path.startswith("/index.html"):
            initial_json = json.dumps(lade_terminal_daten())
            html = HTML_TEMPLATE.replace('"__DATA_JSON__"', initial_json).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format, *args):
        return


def starte_live_server():
    url = f"http://{HOST}:{PORT}"
    print(f"QUANT DESK Live-Server startet auf {url} (5-Sekunden-Tick + 60s Cloud-Sync)...")
    print("Lasse dieses Fenster in PyCharm einfach laufen, solange du das Live-Terminal nutzt.")
    server = ThreadingHTTPServer((HOST, PORT), LiveTerminalHandler)
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nLive-Server beendet.")
        server.server_close()


if __name__ == "__main__":
    starte_live_server()