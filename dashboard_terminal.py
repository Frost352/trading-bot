from datetime import datetime, time as dt_time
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
import numpy as np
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
TELEMETRIE_DATEI = "bot_telemetry.json"
HOST = "127.0.0.1"
PORT = 8050
MAX_OVERNIGHT_SPREAD_PCT = 0.20
MAX_OFFENE_POS = 8
MAX_OVERNIGHT_HEBEL = 1.0
KILL_SWITCH_DD = -21.5
ASSETS = {
    "BTC/USD": {"yf_ticker": "BTC-USD", "anteil": 0.20, "dxy_filter": False, "is_crypto": True, "sektor": "KRYPTO 24/7"},
    "ETH/USD": {"yf_ticker": "ETH-USD", "anteil": 0.15, "dxy_filter": False, "is_crypto": True, "sektor": "KRYPTO 24/7"},
    "SOL/USD": {"yf_ticker": "SOL-USD", "anteil": 0.15, "dxy_filter": False, "is_crypto": True, "sektor": "KRYPTO 24/7"},
    "NVDA": {"yf_ticker": "NVDA", "anteil": 0.20, "dxy_filter": False, "is_crypto": False, "sektor": "US TECH 24/5"},
    "QQQM": {"yf_ticker": "QQQM", "anteil": 0.10, "dxy_filter": False, "is_crypto": False, "sektor": "US INDEX 24/5"},
    "GLD": {"yf_ticker": "GLD", "anteil": 0.10, "dxy_filter": True, "is_crypto": False, "sektor": "GOLD 24/5"},
    "SLV": {"yf_ticker": "SLV", "anteil": 0.10, "dxy_filter": True, "is_crypto": False, "sektor": "SILBER 24/5"},
}

_CACHE_LOCK = threading.Lock()
_HIST_CACHE: dict = {"ts": 0.0, "dxy": None, "bars": {}}
_GIT_SYNC: dict = {"ts": 0.0, "status": "Lokal"}


def ema(values, n: int) -> pd.Series:
    return pd.Series(values).ewm(span=n, adjust=False).mean()


def berechne_atr_pct(df: pd.DataFrame, n: int = 14) -> float:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_serie = (tr.rolling(n).mean() / df["Close"]).fillna(0.015)
    return float(atr_serie.iloc[-1])


def berechne_dynamischen_stop_pct(atr_pct: float) -> float:
    if atr_pct <= 0:
        return 0.025
    return round(min(0.045, max(0.015, atr_pct * 2.0)), 4)


def berechne_wilder_rsi(close: pd.Series, n: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def berechne_quant_daily_basis(yf_ticker: str, fallback_kurs: float) -> dict:
    """Berechnet gecachte Daily-Kennzahlen (RSI2, SMA200, Donchian-20d & Cat-Stop)."""
    try:
        df_d = yf.Ticker(yf_ticker).history(period="18mo", interval="1d", auto_adjust=True)
        df_d = df_d[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if df_d.empty:
            raise ValueError("Keine Daily-Daten")

        close_d = df_d["Close"]
        high_d = df_d["High"]
        ret_d = close_d.pct_change().fillna(0.0)

        vol20 = max(0.004, float(ret_d.rolling(20).std().iloc[-1])) if len(ret_d) >= 20 else 0.015
        cat_sl_pct = round(min(12.0, max(5.0, vol20 * 3.5 * 100.0)), 1)

        sma200_d = float(close_d.rolling(200).mean().iloc[-1]) if len(close_d) >= 200 else float(close_d.iloc[-1])
        sma50_d = float(close_d.rolling(50).mean().iloc[-1]) if len(close_d) >= 50 else float(close_d.iloc[-1])
        rsi2_d = round(float(berechne_wilder_rsi(close_d, 2).iloc[-1]), 1)
        high20_prev = float(high_d.rolling(20).max().iloc[-2]) if len(high_d) >= 21 else float(high_d.max())

        return {
            "rsi2": rsi2_d,
            "sma200_d": round(sma200_d, 2),
            "sma50_d": round(sma50_d, 2),
            "high20_prev": round(high20_prev, 2),
            "cat_sl_pct": cat_sl_pct,
        }
    except Exception:
        return {
            "rsi2": 50.0,
            "sma200_d": round(fallback_kurs, 2),
            "sma50_d": round(fallback_kurs, 2),
            "high20_prev": round(fallback_kurs * 1.02, 2),
            "cat_sl_pct": 6.0,
        }


def aktuelle_us_session() -> tuple[bool, bool, str]:
    jetzt_ny = datetime.now(ZoneInfo("America/New_York"))
    wd = jetzt_ny.weekday()
    t = jetzt_ny.time()

    if wd == 5:
        return False, False, "Wochenende (Sa)"
    if wd == 6:
        if t >= dt_time(20, 0):
            return True, False, "Asien Overnight (24/5)"
        return False, False, "Wochenende (bis 02:00)"
    if wd == 4 and t >= dt_time(20, 0):
        return False, False, "Wochenende (ab Sa 02:00)"

    if dt_time(9, 30) <= t < dt_time(16, 0):
        return True, True, "US-Hauptbörse (15:30–22:00)"
    if dt_time(4, 0) <= t < dt_time(9, 30):
        return True, False, "Europa / Pre-Market"
    if dt_time(16, 0) <= t < dt_time(20, 0):
        return True, False, "US After-Hours"
    return True, False, "Asien Overnight (02:00–10:00)"


def sync_git_im_hintergrund():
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
            _GIT_SYNC["status"] = "Cloud Sync OK" if res.returncode == 0 else "Lokal aktiv"
        except Exception:
            _GIT_SYNC["status"] = "Lokal aktiv"

    threading.Thread(target=_worker, daemon=True).start()


def hole_live_kurse_und_spreads(us_hauptboerse: bool) -> tuple[dict[str, float], dict[str, float]]:
    kurse: dict[str, float] = {}
    spreads: dict[str, float] = {}

    if ALPACA_KEY and ALPACA_SECRET:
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
            with urllib.request.urlopen(req, timeout=4) as r:
                daten = json.loads(r.read().decode("utf-8")).get("trades", {})
                for sym, info in daten.items():
                    kurse[sym] = float(info["p"])
                    spreads[sym] = 0.02
        except Exception:
            pass

        for sym in ["NVDA", "QQQM", "GLD", "SLV"]:
            bid, ask = 0.0, 0.0
            for q_url in (
                f"https://data.alpaca.markets/v2/stocks/{sym}/quotes/latest",
                f"https://data.alpaca.markets/v2/stocks/{sym}/quotes/latest?feed=iex",
            ):
                try:
                    req = urllib.request.Request(q_url, headers=headers)
                    with urllib.request.urlopen(req, timeout=3) as r:
                        q = json.loads(r.read().decode("utf-8")).get("quote", {})
                        bid = float(q.get("bp", 0.0) or 0.0)
                        ask = float(q.get("ap", 0.0) or 0.0)
                        if bid > 0 and ask > 0:
                            break
                except Exception:
                    continue

            if bid > 0 and ask > 0:
                sp = ((ask - bid) / bid) * 100.0
                spreads[sym] = round(sp, 3)
                if not us_hauptboerse and sp < 2.0:
                    kurse[sym] = round((bid + ask) / 2.0, 2)

            if sym not in kurse:
                for t_url in (
                    f"https://data.alpaca.markets/v2/stocks/{sym}/trades/latest",
                    f"https://data.alpaca.markets/v2/stocks/{sym}/trades/latest?feed=iex",
                ):
                    try:
                        req = urllib.request.Request(t_url, headers=headers)
                        with urllib.request.urlopen(req, timeout=3) as r:
                            preis = float(json.loads(r.read().decode("utf-8"))["trade"]["p"])
                            if preis > 0:
                                kurse[sym] = preis
                                break
                    except Exception:
                        continue

    if not all(k in kurse for k in ("BTC/USD", "ETH/USD", "SOL/USD")):
        try:
            req = urllib.request.Request(
                "https://api.kraken.com/0/public/Ticker?pair=XBTUSD,ETHUSD,SOLUSD",
                headers={"User-Agent": "QuantDesk/1.0"},
            )
            with urllib.request.urlopen(req, timeout=4) as r:
                res = json.loads(r.read().decode("utf-8")).get("result", {})
                mapping = {"XXBTZUSD": "BTC/USD", "XETHZUSD": "ETH/USD", "SOLUSD": "SOL/USD"}
                for k_pair, sym in mapping.items():
                    if sym not in kurse and k_pair in res:
                        kurse[sym] = float(res[k_pair]["c"][0])
                        spreads[sym] = 0.02
        except Exception:
            pass

    return kurse, spreads


def hole_alpaca_live_positionen(telemetrie: dict) -> tuple[list[dict], str]:
    """Lädt alle offenen Positionen live von Alpaca (inkl. aller 17 Quant-v3-Märkte), mit Fallback auf Telemetrie."""
    if ALPACA_KEY and ALPACA_SECRET:
        try:
            req = urllib.request.Request(
                "https://paper-api.alpaca.markets/v2/positions",
                headers={
                    "APCA-API-KEY-ID": ALPACA_KEY,
                    "APCA-API-SECRET-KEY": ALPACA_SECRET,
                    "Accept": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=4) as r:
                raw = json.loads(r.read().decode("utf-8"))
            positionen = [
                {
                    "symbol": p.get("symbol", ""),
                    "side": p.get("side", "long"),
                    "qty": float(p.get("qty", 0.0)),
                    "avg_entry": round(float(p.get("avg_entry_price", 0.0)), 2),
                    "current_price": round(float(p.get("current_price", 0.0)), 2),
                    "market_value": round(float(p.get("market_value", 0.0)), 2),
                    "unrealized_pl": round(float(p.get("unrealized_pl", 0.0)), 2),
                    "unrealized_plpc": round(float(p.get("unrealized_plpc", 0.0)) * 100.0, 2),
                }
                for p in (raw if isinstance(raw, list) else [])
            ]
            return positionen, "Alpaca Live"
        except Exception:
            pass

    fallback = telemetrie.get("broker_positionen", [])
    return fallback, "Cloud-Telemetrie"


def _konvertiere_zu_berlin_naiv(index: pd.DatetimeIndex, is_crypto: bool) -> pd.DatetimeIndex:
    if index.tz is None:
        src_tz = "UTC" if is_crypto else "America/New_York"
        index = index.tz_localize(src_tz)
    return index.tz_convert("Europe/Berlin").tz_localize(None)


def _parse_trade_ts_berlin(ts_str: str, is_crypto: bool) -> pd.Timestamp | None:
    if not ts_str or str(ts_str) == "nan":
        return None
    ts = pd.to_datetime(str(ts_str), errors="coerce")
    if pd.isna(ts):
        return None
    if ts.tzinfo is None:
        src_tz = "UTC" if is_crypto else "America/New_York"
        ts = ts.tz_localize(src_tz)
    return ts.tz_convert("Europe/Berlin").tz_localize(None)


def _baue_kerzen_liste(df_bars: pd.DataFrame, count: int = 60) -> list[dict]:
    sub = df_bars.tail(count).copy()
    close = df_bars["Close"]
    sub["e9"] = ema(close, 9).tail(count)
    sub["e21"] = ema(close, 21).tail(count)
    span = (sub["High"] - sub["Low"]).replace(0, np.nan)
    close_pos = ((sub["Close"] - sub["Low"]) / span).fillna(0.5)
    if "Delta" not in sub.columns:
        sub["Delta"] = (2.0 * close_pos - 1.0) * sub["Volume"]

    liste = []
    for idx, r in sub.iterrows():
        liste.append({
            "ts_iso": idx.strftime("%Y-%m-%d %H:%M:%S"),
            "t": idx.strftime("%d.%m %H:%M"),
            "o": round(float(r["Open"]), 2),
            "h": round(float(r["High"]), 2),
            "l": round(float(r["Low"]), 2),
            "c": round(float(r["Close"]), 2),
            "d": round(float(r["Delta"]), 1),
            "e9": round(float(r["e9"]), 2) if pd.notna(r["e9"]) else None,
            "e21": round(float(r["e21"]), 2) if pd.notna(r["e21"]) else None,
            "markers": [],
        })
    return liste


def _hefte_trade_marker_an(kerzen: list[dict], marker_events: list[dict], max_diff_minuten: int):
    if not kerzen or not marker_events:
        return
    bar_times = [pd.Timestamp(k["ts_iso"]) for k in kerzen]
    for ev in marker_events:
        ev_ts = ev["ts"]
        if ev_ts is None:
            continue
        best_idx = -1
        best_diff = pd.Timedelta(minutes=max_diff_minuten + 1)
        for i, bt in enumerate(bar_times):
            diff = abs(bt - ev_ts)
            if diff <= best_diff:
                best_diff = diff
                best_idx = i
        if best_idx >= 0:
            kerzen[best_idx]["markers"].append({
                "typ": ev["typ"],
                "preis": ev["preis"],
                "label": ev["label"],
            })


def hole_historische_basis() -> tuple[dict, dict]:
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
        ticker = yf.Ticker(cfg["yf_ticker"])
        use_prepost = not cfg["is_crypto"]
        df_1h = ticker.history(period="90d", interval="1h", prepost=use_prepost).dropna()
        df_1h.index = _konvertiere_zu_berlin_naiv(df_1h.index, cfg["is_crypto"])

        df_15m = ticker.history(period="5d", interval="15m", prepost=use_prepost).dropna()
        if df_15m.empty:
            df_15m = df_1h.copy()
        else:
            df_15m.index = _konvertiere_zu_berlin_naiv(df_15m.index, cfg["is_crypto"])

        df_4h = generiere_pa_vp_signale(df_1h)
        close = df_4h["Close"]

        daily_close = df_1h["Close"].resample("1D").last().dropna()
        daily_ema21 = float(ema(daily_close, 21).iloc[-1]) if len(daily_close) >= 21 else float(ema(close, 21).iloc[-1])
        atr_pct = berechne_atr_pct(df_4h)
        dyn_sl_pct = berechne_dynamischen_stop_pct(atr_pct)
        q_daily = berechne_quant_daily_basis(cfg["yf_ticker"], float(close.iloc[-1]))

        bars_map[sym] = {
            "df_1h": df_1h,
            "df_4h": df_4h,
            "e9": ema(close, 9),
            "e21": ema(close, 21),
            "s100": sma(close, 100),
            "r14": rsi(close, 14),
            "bb_l": bollinger_lower(close, 20, 1.5),
            "daily_ema21": round(daily_ema21, 2),
            "dyn_sl_pct": dyn_sl_pct,
            "q_daily": q_daily,
            "kerzen_15m": _baue_kerzen_liste(df_15m, 60),
            "kerzen_1h": _baue_kerzen_liste(df_1h, 60),
            "kerzen_4h": _baue_kerzen_liste(df_4h, 60),
        }

    with _CACHE_LOCK:
        _HIST_CACHE["ts"] = time.time()
        _HIST_CACHE["dxy"] = dxy_info
        _HIST_CACHE["bars"] = bars_map

    return dxy_info, bars_map


def lade_terminal_daten() -> dict:
    sync_git_im_hintergrund()
    jetzt_de = datetime.now(ZoneInfo("Europe/Berlin"))
    tage_bis_26 = (26 - jetzt_de.day) if jetzt_de.day <= 26 else (26 + (30 - jetzt_de.day))

    session_24_5_aktiv, us_hauptboerse, session_name = aktuelle_us_session()
    dxy_info, bars_map = hole_historische_basis()
    live_kurse, live_spreads = hole_live_kurse_und_spreads(us_hauptboerse)

    konto = {"startkapital": 100_000.0, "cash_pool": 100_000.0, "buckets": {}}
    if os.path.exists(KONTO_DATEI):
        try:
            with open(KONTO_DATEI, "r", encoding="utf-8") as f:
                konto = json.load(f)
        except Exception:
            pass

    telemetrie = {}
    if os.path.exists(TELEMETRIE_DATEI):
        try:
            with open(TELEMETRIE_DATEI, "r", encoding="utf-8") as f:
                telemetrie = json.load(f)
        except Exception:
            pass

    broker_positionen, broker_pos_quelle = hole_alpaca_live_positionen(telemetrie)
    broker_price_map: dict[str, float] = {}
    for p in broker_positionen:
        s_raw = str(p.get("symbol", ""))
        cp = float(p.get("current_price", 0.0))
        if s_raw and cp > 0:
            broker_price_map[s_raw] = cp
            if s_raw.endswith("USD") and "/" not in s_raw and len(s_raw) > 3:
                broker_price_map[f"{s_raw[:-3]}/USD"] = cp

    journal_rows = []
    if os.path.exists(JOURNAL_DATEI):
        try:
            df_j = pd.read_csv(JOURNAL_DATEI)
            if not df_j.empty:
                journal_rows = df_j.tail(50).iloc[::-1].to_dict(orient="records")
        except Exception:
            pass

    ereignisse = []
    journal_tabelle = []

    for row in journal_rows[:25]:
        pnl_v = float(row.get("Gewinn_USD", 0.0))
        pnl_p = float(row.get("Gewinn_Pct", 0.0))
        grund_txt = str(row.get("Grund", ""))
        tag = "TP" if "Teilgewinn" in grund_txt else ("PROFIT" if pnl_v >= 0 else "STOP")
        strat_full = str(row.get("Strategie", ""))
        strat_short = strat_full.split(" | ")[1] if " | " in strat_full else strat_full
        sym_row = str(row.get("Symbol", ""))
        exit_t = str(row.get("Ausstieg_Zeit", ""))

        journal_tabelle.append({
            "zeit": exit_t[5:16] if len(exit_t) >= 16 else exit_t,
            "symbol": sym_row,
            "strategie": strat_short,
            "einstieg": round(float(row.get("Einstieg_Kurs", 0.0)), 2),
            "ausstieg": round(float(row.get("Ausstieg_Kurs", 0.0)), 2),
            "grund": grund_txt,
            "pnl_usd": round(pnl_v, 2),
            "pnl_pct": round(pnl_p, 2),
            "tag": tag,
        })

        ereignisse.append({
            "zeit": exit_t[-8:] if len(exit_t) >= 8 else exit_t,
            "typ": tag,
            "text": f"{strat_full} • Exit {row.get('Ausstieg_Kurs')} $ ({pnl_v:+.2f} $ | {grund_txt})",
        })

    # Globale Quant-v3-Bilanz über ALLE 17 Märkte (inkl. MSFT, AAPL, AMZN, SPY, XLE usw.)
    buckets = konto.get("buckets", {})
    aktive_bot_positionen = []
    investiert_wert_gesamt = 0.0
    gesamt_trades = 0
    aktive_pos_gesamt = 0
    offene_slot_keys = set()

    for b_key, b_val in buckets.items():
        gesamt_trades += int(b_val.get("trades", 0))
        pos = b_val.get("position")
        if pos is None:
            continue
        offene_slot_keys.add(b_key)
        aktive_pos_gesamt += 1
        sym_b = b_key.split(" | ")[0]
        strat_b = b_key.split(" | ")[1] if " | " in b_key else "V3"
        kurs_b = (
            broker_price_map.get(sym_b)
            or broker_price_map.get(sym_b.replace("/", ""))
            or live_kurse.get(sym_b)
            or float(pos.get("entry_price", 0.0))
        )
        units_b = float(pos.get("units", 0.0))
        inv_b = float(pos.get("investiert_usd", 0.0))
        pos_w = units_b * kurs_b
        pnl_b = pos_w - inv_b
        pnl_pct_b = (pnl_b / inv_b * 100.0) if inv_b > 0 else 0.0
        investiert_wert_gesamt += pos_w

        aktive_bot_positionen.append({
            "slot": b_key,
            "symbol": sym_b,
            "strategie": strat_b,
            "units": units_b,
            "entry": round(float(pos.get("entry_price", 0.0)), 2),
            "live": round(kurs_b, 2),
            "sl": round(float(pos.get("cat_stop", pos.get("trailing_sl", 0.0))), 2),
            "tage": int(pos.get("tage_gehalten", 0)),
            "pnl": round(pnl_b, 2),
            "pnl_pct": round(pnl_pct_b, 2),
            "in_charts": sym_b in ASSETS,
        })

    start_kap = float(konto.get("startkapital", 100_000.0))
    if "cash_pool" in konto:
        gesamt_cash = round(float(konto.get("cash_pool", start_kap)), 2)
    else:
        gesamt_cash = round(sum(float(b.get("cash", 0.0)) for b in buckets.values()), 2)

    gesamt_wert = round(gesamt_cash + investiert_wert_gesamt, 2)
    if gesamt_wert <= 0 and aktive_pos_gesamt == 0 and gesamt_cash == 0:
        gesamt_wert = start_kap
        gesamt_cash = start_kap

    gesamt_pnl = round(gesamt_wert - start_kap, 2)
    gesamt_pct = (gesamt_pnl / start_kap) * 100.0 if start_kap > 0 else 0.0
    max_hebel = float(telemetrie.get("max_overnight_hebel", MAX_OVERNIGHT_HEBEL))
    aktueller_hebel = round(investiert_wert_gesamt / max(1.0, gesamt_wert), 2)
    margin_genutzt = round(max(0.0, -gesamt_cash), 2)
    hebel_auslastung_pct = round(min(100.0, (aktueller_hebel / max(0.1, max_hebel)) * 100.0), 1)

    # 17-Märkte Quant-v3 Signal-Radar aus Telemetrie aufbauen & priorisieren
    tel_signale = telemetrie.get("signale", {})
    v3_radar = []
    for slot_key, s_info in tel_signale.items():
        sym_r = str(s_info.get("symbol", slot_key.split(" | ")[0]))
        strat_r = slot_key.split(" | ")[1] if " | " in slot_key else "V3"
        info_txt = str(s_info.get("info", ""))
        ist_offen = slot_key in offene_slot_keys
        ist_kauf = bool(s_info.get("kauf", False))
        im_trend = ("Trend OK" in info_txt) or ("AKTIV" in info_txt) or ("26.)!" in info_txt)

        if ist_offen:
            prio, badge, cls = 0, "LONG", "pill-ok"
        elif ist_kauf:
            prio, badge, cls = 1, "SIGNAL!", "pill-gold"
        elif im_trend:
            prio, badge, cls = 2, "TREND", "pill-info"
        else:
            prio, badge, cls = 3, "FILTER", "mut"

        kurz_info = info_txt.replace("SIGNAL AKTIV! ", "").replace("Trend OK (>SMA200) | ", "").replace("Trend OK | ", "")
        v3_radar.append({
            "slot": slot_key,
            "symbol": sym_r,
            "strategie": strat_r,
            "badge": badge,
            "cls": cls,
            "info": kurz_info,
            "full_info": info_txt,
            "in_charts": sym_r in ASSETS,
            "prio": prio,
        })
    v3_radar.sort(key=lambda x: (x["prio"], x["symbol"], x["strategie"]))

    # 7 Cockpit-Märkte mit Chart, Footprint & Liquiditätswänden
    maerkte_payload = {}
    dxy_makro_ok = dxy_info["makro_ok"]
    tel_maerkte = telemetrie.get("maerkte", {})

    for sym, cfg in ASSETS.items():
        b_data = bars_map[sym]
        df_1h = b_data["df_1h"]
        df_4h = b_data["df_4h"]
        close = df_4h["Close"]
        e9, e21, s100, r14, bb_l = b_data["e9"], b_data["e21"], b_data["s100"], b_data["r14"], b_data["bb_l"]

        kurs = live_kurse.get(sym, float(close.iloc[-1]))
        spread_pct = live_spreads.get(sym, 0.05)
        spread_ok = True if (cfg["is_crypto"] or us_hauptboerse) else (spread_pct <= MAX_OVERNIGHT_SPREAD_PCT)

        tel_sym = tel_maerkte.get(sym, {})
        daily_ema21 = float(tel_sym.get("daily_ema21", b_data["daily_ema21"]))
        daily_trend_ok = kurs > daily_ema21
        dyn_sl_pct = float(tel_sym.get("dyn_sl_pct", b_data["dyn_sl_pct"]))

        qd = b_data["q_daily"]
        high20_prev = float(qd["high20_prev"])
        dist_high20_pct = round(((kurs - high20_prev) / max(1e-9, high20_prev)) * 100.0, 2)
        trend_d_ok = bool((kurs > qd["sma200_d"]) and (qd["sma50_d"] > qd["sma200_d"]))

        poc = float(df_4h["POC"].iloc[-1]) if pd.notna(df_4h["POC"].iloc[-1]) else kurs
        val = float(df_4h["VAL"].iloc[-1]) if pd.notna(df_4h["VAL"].iloc[-1]) else kurs * 0.98
        vah = float(df_4h["VAH"].iloc[-1]) if pd.notna(df_4h["VAH"].iloc[-1]) else kurs * 1.02
        delta = float(df_4h["Delta"].iloc[-1]) if pd.notna(df_4h["Delta"].iloc[-1]) else 0.0
        rel_vol = float(df_4h["Rel_Vol"].iloc[-1]) if pd.notna(df_4h["Rel_Vol"].iloc[-1]) else 1.0

        fp = berechne_footprint_und_waende(df_1h, df_4h, kurs)
        makro_ok = dxy_makro_ok if cfg["dxy_filter"] else True
        wand_frei = (fp["naechste_wid_pct"] > 0.45) or (rel_vol >= 1.15)
        vp_ok = (kurs > poc) and (delta > 0) and wand_frei and daily_trend_ok

        marker_events = []
        for row in journal_rows:
            if str(row.get("Symbol", "")) != sym:
                continue
            e_ts = _parse_trade_ts_berlin(str(row.get("Einstieg_Zeit", "")), cfg["is_crypto"])
            a_ts = _parse_trade_ts_berlin(str(row.get("Ausstieg_Zeit", "")), cfg["is_crypto"])
            grund_s = str(row.get("Grund", ""))
            if e_ts is not None:
                marker_events.append({
                    "ts": e_ts,
                    "typ": "BUY",
                    "preis": round(float(row.get("Einstieg_Kurs", 0.0)), 2),
                    "label": f"BUY {float(row.get('Einstieg_Kurs', 0.0)):.2f}",
                })
            if a_ts is not None:
                m_typ = "TP" if "Teilgewinn" in grund_s else "SELL"
                marker_events.append({
                    "ts": a_ts,
                    "typ": m_typ,
                    "preis": round(float(row.get("Ausstieg_Kurs", 0.0)), 2),
                    "label": f"{m_typ} {float(row.get('Ausstieg_Kurs', 0.0)):.2f}",
                })

        aktive_pos = 0
        avg_entry = None
        min_sl = None
        be_safe = False

        for b_key, b_val in buckets.items():
            if not b_key.startswith(f"{sym} | "):
                continue
            pos = b_val.get("position")
            if pos is not None:
                aktive_pos += 1
                avg_entry = float(pos["entry_price"])
                min_sl = float(pos.get("cat_stop", pos.get("trailing_sl", avg_entry * 0.94)))
                be_safe = bool(pos.get("teilgewinn_genommen", False))
                open_ts = _parse_trade_ts_berlin(str(pos.get("entry_time", "")), cfg["is_crypto"])
                if open_ts is not None:
                    marker_events.append({
                        "ts": open_ts,
                        "typ": "BUY",
                        "preis": round(avg_entry, 2),
                        "label": f"LONG {avg_entry:.2f}",
                    })

        tf_kerzen = {}
        for tf_key, src_list, max_min in [
            ("15m", b_data["kerzen_15m"], 15),
            ("1h", b_data["kerzen_1h"], 60),
            ("4h", b_data["kerzen_4h"], 240),
        ]:
            klon = [dict(item, markers=[]) for item in src_list]
            if klon:
                klon[-1]["c"] = round(kurs, 2)
                klon[-1]["h"] = round(max(klon[-1]["h"], kurs), 2)
                klon[-1]["l"] = round(min(klon[-1]["l"], kurs), 2)
            _hefte_trade_marker_an(klon, marker_events, max_min)
            tf_kerzen[tf_key] = klon

        chg_1h = ((kurs / float(df_1h["Close"].iloc[-2])) - 1) * 100 if len(df_1h) >= 2 else 0.0
        chg_4h = ((kurs / float(close.iloc[-2])) - 1) * 100 if len(close) >= 2 else 0.0
        chg_24h = ((kurs / float(close.iloc[-7])) - 1) * 100 if len(close) >= 7 else 0.0

        trend_score = 30 if kurs > float(s100.iloc[-1]) else 0
        d1_score = 20 if daily_trend_ok else 0
        ema_score = 20 if float(e9.iloc[-1]) > float(e21.iloc[-1]) else 0
        poc_score = 15 if kurs > poc else 0
        delta_score = 15 if delta > 0 else 0
        treiber_score = trend_score + d1_score + ema_score + poc_score + delta_score

        if aktive_pos > 0:
            signal_status = f"QUANT v3 LONG"
            diagnose = f"Cat-Stop bei {min_sl:,.2f} $ | Einstieg: {avg_entry:,.2f} $."
        elif kurs <= qd["sma200_d"]:
            signal_status = "UNTER SMA200"
            diagnose = f"Tageskurs ({kurs:,.2f} $) unter SMA200 ({qd['sma200_d']:,.2f} $) – v3-Filter aktiv."
        elif qd["rsi2"] < 15.0:
            signal_status = "RSI(2) < 15!"
            diagnose = f"Quant-v3 RSI2_LONG scharf ({qd['rsi2']}) über SMA200."
        elif dist_high20_pct >= 0 and trend_d_ok:
            signal_status = "20D-AUSBRUCH!"
            diagnose = f"Quant-v3 TREND_LONG Ausbruch (+{dist_high20_pct:.1f}% über 20d-High)."
        else:
            signal_status = "V3 SCAN • TREND"
            diagnose = f"Über SMA200 ({qd['sma200_d']:,.2f} $) | RSI2 {qd['rsi2']} | Cat-SL -{qd['cat_sl_pct']:.1f}%."

        ereignisse.append({
            "zeit": jetzt_de.strftime("%H:%M:%S"),
            "typ": "SCAN" if kurs > qd["sma200_d"] else "FILTER",
            "text": f"{sym} ({kurs:,.2f} $) • {signal_status} • {diagnose}",
        })

        maerkte_payload[sym] = {
            "symbol": sym,
            "sektor": cfg["sektor"],
            "is_crypto": cfg["is_crypto"],
            "kurs": round(kurs, 2),
            "spread_pct": spread_pct,
            "spread_ok": spread_ok,
            "poc": round(poc, 2),
            "val": round(val, 2),
            "vah": round(vah, 2),
            "delta": round(delta, 1),
            "rel_vol": round(rel_vol, 2),
            "ema9": round(float(e9.iloc[-1]), 2),
            "ema21": round(float(e21.iloc[-1]), 2),
            "sma100": round(float(s100.iloc[-1]), 2),
            "daily_ema21": daily_ema21,
            "daily_trend_ok": daily_trend_ok,
            "dyn_sl_pct": round(dyn_sl_pct * 100, 1),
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
            "kerzen_tf": tf_kerzen,
            "footprint": fp["bins"],
            "waende": fp["waende"],
            "aktive_pos": aktive_pos,
            "avg_entry": avg_entry,
            "tp_target": None,
            "min_sl": min_sl,
            "be_safe": be_safe,
            "q2_rsi2": qd["rsi2"],
            "q2_sma200_d": qd["sma200_d"],
            "q2_trend_d_ok": trend_d_ok,
            "q2_high20_prev": high20_prev,
            "q2_dist_high20_pct": dist_high20_pct,
            "q2_tage_bis_26": tage_bis_26,
            "q2_cat_sl_pct": qd["cat_sl_pct"],
        }

    equity_punkte = [start_kap]
    laufend = start_kap
    for r in reversed(journal_rows):
        laufend += float(r.get("Gewinn_USD", 0.0))
        equity_punkte.append(round(laufend, 2))
    equity_punkte.append(round(gesamt_wert, 2))

    wins = sum(1 for r in journal_rows if float(r.get("Gewinn_USD", 0.0)) > 0)
    win_rate = round((wins / len(journal_rows)) * 100, 1) if journal_rows else 64.5

    return {
        "stand": jetzt_de.strftime("%d.%m.%Y %H:%M:%S"),
        "engine": telemetrie.get("engine", f"Quant v8 ETF/FX/Crypto (19 Märkte | {max_hebel:.1f}x)"),
        "kill_switch": bool(telemetrie.get("kill_switch", False)),
        "cloud_stand": telemetrie.get("aktualisiert", "Warte auf Cloud-Run"),
        "sync_status": _GIT_SYNC["status"],
        "session_24_5_aktiv": session_24_5_aktiv,
        "us_hauptboerse": us_hauptboerse,
        "session_name": session_name,
        "startkapital": start_kap,
        "gesamt_wert": gesamt_wert,
        "gesamt_cash": gesamt_cash,
        "margin_genutzt": margin_genutzt,
        "aktueller_hebel": aktueller_hebel,
        "max_overnight_hebel": max_hebel,
        "hebel_auslastung_pct": hebel_auslastung_pct,
        "gesamt_pnl": gesamt_pnl,
        "gesamt_pct": round(gesamt_pct, 2),
        "aktive_pos_gesamt": aktive_pos_gesamt,
        "max_offene_pos": MAX_OFFENE_POS,
        "aktive_bot_positionen": aktive_bot_positionen,
        "broker_positionen": broker_positionen,
        "broker_pos_quelle": broker_pos_quelle,
        "broker_regt_bp": round(float(telemetrie.get("broker_regt_bp", 0.0)), 2),
        "v3_radar": v3_radar,
        "gesamt_trades": gesamt_trades,
        "win_rate": win_rate,
        "dxy": dxy_info,
        "equity_punkte": equity_punkte,
        "journal": journal_tabelle,
        "ereignisse": ereignisse[:25],
        "maerkte": maerkte_payload,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<title>QUANT DESK v3 • 17-MÄRKTE LIVE TERMINAL</title>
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
    font-size: 11px;
    line-height: 1.35;
    overflow: hidden;
    transition: background 0.25s ease, color 0.25s ease;
  }
  ::-webkit-scrollbar { width: 4px; height: 4px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border-hi); border-radius: 4px; }

  .topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: linear-gradient(90deg, var(--panel) 0%, var(--panel-alt) 100%);
    border-bottom: 1px solid var(--border-hi);
    padding: 5px 12px;
    gap: 8px;
  }
  .brand-wrap { display: flex; align-items: center; gap: 8px; }
  .brand {
    color: var(--accent);
    font-weight: 800;
    font-size: 12.5px;
    letter-spacing: 0.8px;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  @keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.75); }
  }
  .brand-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 8px var(--green);
    animation: pulseDot 1.2s infinite;
  }
  .ticker-badge {
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid var(--accent);
    border-radius: 5px;
    padding: 2px 7px;
    font-weight: 700;
    font-size: 10.5px;
  }
  .price-box {
    padding: 2px 7px;
    border-radius: 5px;
    font-weight: 700;
    font-size: 12px;
    transition: background 0.35s ease;
  }
  .flash-up { background: rgba(16, 185, 129, 0.32) !important; }
  .flash-dn { background: rgba(244, 63, 94, 0.32) !important; }

  .asset-tabs { display: flex; gap: 4px; flex-wrap: wrap; }
  .tab-btn {
    background: var(--panel);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 2px 8px;
    cursor: pointer;
    font-family: inherit;
    font-size: 10.5px;
    font-weight: 600;
    transition: all 0.15s ease;
  }
  .tab-btn:hover { border-color: var(--accent); color: var(--text); }
  .tab-btn.active {
    background: var(--accent);
    color: #050810;
    font-weight: 700;
    border-color: var(--accent);
    box-shadow: 0 0 10px var(--accent-soft);
  }
  .tf-btn {
    background: var(--panel);
    color: var(--muted);
    border: 1px solid var(--border-hi);
    border-radius: 4px;
    padding: 1px 6px;
    cursor: pointer;
    font-size: 9.5px;
    font-weight: 700;
    margin-left: 3px;
  }
  .tf-btn.active { background: var(--accent); color: #050810; border-color: var(--accent); }

  .right-controls { display: flex; align-items: center; gap: 7px; }
  .theme-btn {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border-hi);
    border-radius: 5px;
    padding: 2px 7px;
    cursor: pointer;
    font-size: 10px;
    font-weight: 600;
  }
  .theme-btn:hover { border-color: var(--accent); color: var(--accent); }
  .live-btn {
    background: var(--green-soft);
    color: var(--green);
    border: 1px solid var(--green);
    border-radius: 999px;
    padding: 2px 9px;
    font-weight: 700;
    font-size: 10px;
    cursor: pointer;
    font-family: inherit;
  }
  .live-btn.paused { background: var(--red-soft); color: var(--red); border-color: var(--red); }
  .clocks { color: var(--muted); font-size: 10px; }

  .session-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 10px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    font-size: 10px;
  }
  .timeline-track {
    position: relative;
    flex: 1;
    height: 16px;
    background: var(--chart-bg);
    border: 1px solid var(--border-hi);
    border-radius: 4px;
    display: flex;
    overflow: hidden;
  }
  .sess-seg {
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 9px;
    font-weight: 700;
    color: var(--muted);
    border-right: 1px solid rgba(255,255,255,0.08);
    letter-spacing: 0.3px;
  }
  .sess-seg.active {
    background: var(--accent-soft);
    color: var(--accent);
  }
  .sess-needle {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: var(--gold);
    box-shadow: 0 0 6px var(--gold);
  }

  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 6px;
    padding: 5px 8px 0 8px;
  }
  .kpi-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .kpi-lbl { color: var(--muted); font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi-val { font-size: 12px; font-weight: 700; }

  .workspace {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 6px 8px 28px 8px;
    height: calc(100vh - 96px);
  }
  .main-area {
    display: grid;
    grid-template-columns: 22% 38% 18% 22%;
    grid-template-rows: 1fr 1fr;
    gap: 6px;
    flex: 1.95;
    min-height: 0;
  }
  .bottom-area {
    display: grid;
    grid-template-columns: 1.45fr 0.9fr 0.9fr 0.9fr 1.05fr;
    gap: 6px;
    flex: 1;
    min-height: 0;
  }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 7px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    min-height: 0;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.22);
  }
  .p-head {
    background: var(--panel-alt);
    color: var(--text);
    border-bottom: 1px solid var(--border);
    font-weight: 700;
    padding: 3px 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 10px;
    letter-spacing: 0.3px;
    flex-shrink: 0;
  }
  .p-tag { color: var(--accent); font-size: 9.5px; font-weight: 700; }
  .p-body { padding: 6px 8px; overflow-y: auto; flex: 1; min-height: 0; }
  .chart-panel { grid-column: 2; grid-row: 1 / 3; }

  .pos { color: var(--green); }
  .neg { color: var(--red); }
  .acc { color: var(--accent); }
  .gld { color: var(--gold); }
  .mut { color: var(--muted); }

  .pill-ok { background: var(--green-soft); color: var(--green); padding: 1px 5px; border-radius: 4px; font-weight: 700; font-size: 9px; }
  .pill-warn { background: var(--red-soft); color: var(--red); padding: 1px 5px; border-radius: 4px; font-weight: 700; font-size: 9px; }
  .pill-info { background: var(--accent-soft); color: var(--accent); padding: 1px 5px; border-radius: 4px; font-weight: 700; font-size: 9px; }
  .pill-gold { background: rgba(251, 191, 36, 0.16); color: var(--gold); padding: 1px 5px; border-radius: 4px; font-weight: 700; font-size: 9px; }

  .kv { display: flex; justify-content: space-between; align-items: center; margin-bottom: 3px; }
  .bar-row { margin: 4px 0; }
  .bar-label { display: flex; justify-content: space-between; font-size: 10px; }
  .bar-bg { width: 100%; height: 5px; background: rgba(255,255,255,0.06); border-radius: 999px; overflow: hidden; margin-top: 2px; }
  .bar-fill { height: 100%; background: var(--green); border-radius: 999px; transition: width 0.3s ease; }

  table { width: 100%; border-collapse: collapse; font-size: 9.8px; }
  th { text-align: left; color: var(--muted); font-weight: 600; border-bottom: 1px solid var(--border); padding-bottom: 2px; font-size: 8.8px; text-transform: uppercase; }
  td { padding: 2.5px 2px 2.5px 0; border-bottom: 1px solid rgba(255,255,255,0.04); }
  tr.clickable:hover { background: var(--accent-soft); cursor: pointer; }

  .fp-row { display: grid; grid-template-columns: 48px 1fr 1fr 42px; align-items: center; gap: 4px; font-size: 9px; margin-bottom: 2px; }
  .fp-sell-wrap { display: flex; justify-content: flex-end; background: rgba(255,255,255,0.04); height: 7px; border-radius: 2px; overflow: hidden; }
  .fp-buy-wrap { display: flex; justify-content: flex-start; background: rgba(255,255,255,0.04); height: 7px; border-radius: 2px; overflow: hidden; }
  .fp-sell { background: var(--red); height: 100%; }
  .fp-buy { background: var(--green); height: 100%; }

  .gauges { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; text-align: center; }
  .log-item { border-bottom: 1px solid rgba(255,255,255,0.05); padding: 2.5px 0; font-size: 9.5px; }

  .chart-tooltip {
    position: absolute;
    top: 6px;
    left: 8px;
    background: rgba(8, 12, 20, 0.88);
    border: 1px solid var(--border-hi);
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 9.5px;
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
    padding: 3px 12px;
    font-size: 9.5px;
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
    <div class="brand"><span class="brand-dot" id="live-dot"></span>QUANT DESK v3</div>
    <span id="top-ticker" class="ticker-badge">BTC/USD</span>
    <span id="top-price" class="price-box pos">0.00 $</span>
  </div>
  <div class="asset-tabs" id="asset-tabs"></div>
  <div class="right-controls">
    <div class="clocks" id="world-clocks"></div>
    <button class="theme-btn" onclick="cycleTheme()" id="theme-label">Theme: Obsidian</button>
    <button class="live-btn" onclick="toggleLive()" id="live-pill">LIVE • 3s</button>
  </div>
</div>

<div class="session-bar">
  <span style="font-weight:700;color:var(--accent);">QUANT v3 • 24/5 TIMELINE (MEZ):</span>
  <div class="timeline-track" id="session-track">
    <div class="sess-seg" id="seg-asia" style="width:33.33%">02:00 ASIEN OVERNIGHT</div>
    <div class="sess-seg" id="seg-eu" style="width:22.92%">10:00 EUROPA / PRE</div>
    <div class="sess-seg" id="seg-us" style="width:27.08%">15:30 US-OPEN (V3 EXEC)</div>
    <div class="sess-seg" id="seg-after" style="width:16.67%">22:00 AFTER-HOURS</div>
    <div class="sess-needle" id="sess-needle" style="left:0%"></div>
  </div>
  <span id="session-countdown" class="gld" style="font-weight:700;white-space:nowrap;">Berechne...</span>
</div>

<div class="kpi-strip" id="kpi-strip"></div>

<div class="workspace">
  <div class="main-area">
    <div class="panel">
      <div class="p-head"><span>1) QUANT v3 SIGNAL & STRUKTUR</span><span class="p-tag" id="p1-badge">V3 SCAN</span></div>
      <div class="p-body" id="panel-1"></div>
    </div>

    <div class="panel chart-panel">
      <div class="p-head">
        <span id="p2-title">2) CHART • LIVE KERZEN & SIGNALE</span>
        <div>
          <button class="tf-btn active" id="tf-15m" onclick="setTf('15m')">15M</button>
          <button class="tf-btn" id="tf-1h" onclick="setTf('1h')">1H</button>
          <button class="tf-btn" id="tf-4h" onclick="setTf('4h')">4H</button>
        </div>
      </div>
      <div class="p-body" style="padding:3px;position:relative;">
        <div class="chart-tooltip" id="chart-hover">Live-Kerze aktiv • Maus über Kerzen bewegen</div>
        <canvas id="mainChart"></canvas>
      </div>
    </div>

    <div class="panel">
      <div class="p-head"><span>3) FOOTPRINT • BUY × SELL</span><span class="p-tag" id="p3-poc">POC</span></div>
      <div class="p-body" id="panel-3"></div>
    </div>

    <div class="panel">
      <div class="p-head"><span>4) POSITIONEN & HEBEL</span><span class="p-tag" id="p4-sl">1.5x MAX</span></div>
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
      <div class="p-head"><span>7) TRADE-JOURNAL & HISTORIE</span><span class="p-tag" id="p7-cnt">0 TRADES</span></div>
      <div class="p-body" id="panel-7"></div>
    </div>
  </div>

  <div class="bottom-area">
    <div class="panel">
      <div class="p-head"><span>8) 17-MÄRKTE QUANT-v3 RADAR</span><span class="p-tag" id="p8-cnt">21 SLOTS</span></div>
      <div class="p-body" id="panel-8"></div>
    </div>

    <div class="panel">
      <div class="p-head"><span>9) TREND & D1-FILTER</span><span class="p-tag" id="p9-score">0/100</span></div>
      <div class="p-body" id="panel-9"></div>
    </div>

    <div class="panel">
      <div class="p-head"><span>10) ORDERFLOW & SPREAD</span><span class="p-tag">1H / 4H / 24H</span></div>
      <div class="p-body" id="panel-10"></div>
    </div>

    <div class="panel">
      <div class="p-head"><span>11) MAKRO & MARGIN</span><span class="p-tag" id="p11-bias">AKTIV</span></div>
      <div class="p-body" id="panel-11"></div>
    </div>

    <div class="panel">
      <div class="p-head"><span>12) LIVE-EREIGNISSE</span><span class="p-tag">NEUESTE OBEN</span></div>
      <div class="p-body" id="panel-12"></div>
    </div>
  </div>
</div>

<div class="fkey-bar">
  <div class="fkey"><span>F1</span>HILFE</div>
  <div class="fkey"><span>F2</span>EMA-LINIEN</div>
  <div class="fkey"><span>F3</span>NÄCHSTER MARKT</div>
  <div class="fkey"><span>F4</span>ZEITRAHMEN (15M/1H/4H)</div>
  <div class="fkey"><span>F7</span>FARB-THEME</div>
  <div class="fkey"><span>F9</span>LIVE STREAM AN/AUS</div>
  <div class="mut" id="stand-info"></div>
</div>

<script>
let DATA = "__DATA_JSON__";
const SYMBOLS = Object.keys(DATA.maerkte);
let activeSym = SYMBOLS[0];
let activeTf = '15m';
let showEmas = true;
let liveStream = true;
let countdown = 3;
let tickCount = 0;
let isFetching = false;
let hoverIdx = -1;
let lastPriceMap = {};

const THEMES = [
  { cls: '', name: 'Obsidian', accent: '#38bdf8', green: '#10b981', red: '#f43f5e', gold: '#fbbf24', bg: '#070b12' },
  { cls: 'theme-navy', name: 'Arctic Navy', accent: '#f59e0b', green: '#2dd4bf', red: '#fb7185', gold: '#38bdf8', bg: '#050d1a' },
  { cls: 'theme-violet', name: 'Carbon Violet', accent: '#a78bfa', green: '#34d399', red: '#fb7185', gold: '#f472b6', bg: '#07060e' }
];
let themeIdx = 0;

function setTf(tf) {
  activeTf = tf;
  ['15m', '1h', '4h'].forEach(k => {
    document.getElementById('tf-' + k).classList.toggle('active', k === tf);
  });
  hoverIdx = -1;
  renderChart(DATA.maerkte[activeSym]);
}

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
    countdown = 3;
    pill.classList.remove('paused');
    pill.textContent = `LIVE • ${countdown}s (#${tickCount})`;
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
  try {
    const resp = await fetch('/api/live', { cache: 'no-store' });
    if (resp.ok) {
      DATA = await resp.json();
      tickCount += 1;
      renderAll();
    } else {
      pill.textContent = 'SERVER FEHLER';
    }
  } catch (e) {
    pill.classList.add('paused');
    pill.textContent = 'OFFLINE (PyCharm starten)';
  } finally {
    isFetching = false;
    countdown = 3;
    if (liveStream && !pill.textContent.startsWith('OFFLINE')) {
      pill.classList.remove('paused');
      pill.textContent = `LIVE • ${countdown}s (#${tickCount})`;
    }
  }
}

function fmt(n, d=2) {
  return Number(n || 0).toLocaleString('de-DE', {minimumFractionDigits: d, maximumFractionDigits: d});
}

function fmtQty(q) {
  return Number(q || 0).toFixed(5).replace(/\.?0+$/, '');
}

function updateSessionTimeline() {
  const now = new Date();
  const deStr = now.toLocaleTimeString('en-GB', {timeZone: 'Europe/Berlin', hour12: false});
  const [hh, mm] = deStr.split(':').map(Number);
  const minsSince02 = ((hh * 60 + mm) - 120 + 1440) % 1440;
  const pct = (minsSince02 / 1440) * 100;
  document.getElementById('sess-needle').style.left = `${pct.toFixed(2)}%`;

  ['seg-asia', 'seg-eu', 'seg-us', 'seg-after'].forEach(id => document.getElementById(id).classList.remove('active'));
  let nextTargetMins = 480;
  let nextLabel = '10:00 Europa / Pre';
  if (minsSince02 < 480) {
    document.getElementById('seg-asia').classList.add('active');
    nextTargetMins = 480;
    nextLabel = '10:00 Europa / Pre';
  } else if (minsSince02 < 810) {
    document.getElementById('seg-eu').classList.add('active');
    nextTargetMins = 810;
    nextLabel = '15:30 US-Open';
  } else if (minsSince02 < 1200) {
    document.getElementById('seg-us').classList.add('active');
    nextTargetMins = 1200;
    nextLabel = '22:00 After-Hours';
  } else {
    document.getElementById('seg-after').classList.add('active');
    nextTargetMins = 1440;
    nextLabel = '02:00 Asien Overnight';
  }
  const rem = nextTargetMins - minsSince02;
  const rH = Math.floor(rem / 60);
  const rM = rem % 60;
  document.getElementById('session-countdown').textContent = `Nächster Wechsel: ${nextLabel} (in ${rH}h ${String(rM).padStart(2, '0')}m)`;
}

function updateClocksAndStream() {
  const now = new Date();
  const zones = [['TOK','Asia/Tokyo'],['FRA','Europe/Berlin'],['LON','Europe/London'],['NY','America/New_York']];
  document.getElementById('world-clocks').innerHTML = zones.map(([lbl, tz]) => {
    const t = now.toLocaleTimeString('de-DE', {timeZone: tz, hour:'2-digit', minute:'2-digit', second:'2-digit'});
    return `${lbl} <b>${t}</b>`;
  }).join(' • ');

  updateSessionTimeline();

  if (liveStream && !isFetching) {
    countdown -= 1;
    if (countdown <= 0) {
      fetchLiveTick();
    } else {
      document.getElementById('live-pill').textContent = `LIVE • ${countdown}s (#${tickCount})`;
    }
  }
}
setInterval(updateClocksAndStream, 1000);
updateClocksAndStream();

function renderKpis() {
  const pnlCls = DATA.gesamt_pnl >= 0 ? 'pos' : 'neg';
  const sign = DATA.gesamt_pnl >= 0 ? '+' : '';
  const brokerCnt = (DATA.broker_positionen || []).length;
  const marginGen = Number(DATA.margin_genutzt || 0);
  const cashLbl = marginGen > 0 ? 'Margin genutzt' : 'Freies Cash';
  const cashVal = marginGen > 0 ? `-${fmt(marginGen)} $` : `${fmt(DATA.gesamt_cash)} $`;
  const cashCls = marginGen > 0 ? 'gld' : 'acc';
  const aktHebel = Number(DATA.aktueller_hebel || 0).toFixed(2);
  const maxHebel = Number(DATA.max_overnight_hebel || 1.5).toFixed(1);

  document.getElementById('kpi-strip').innerHTML = `
    <div class="kpi-card"><span class="kpi-lbl">Quant v3 Equity</span><span class="kpi-val">${fmt(DATA.gesamt_wert)} $</span></div>
    <div class="kpi-card"><span class="kpi-lbl">Gesamt PnL</span><span class="kpi-val ${pnlCls}">${sign}${fmt(DATA.gesamt_pnl)} $ (${sign}${fmt(DATA.gesamt_pct)}%)</span></div>
    <div class="kpi-card"><span class="kpi-lbl">${cashLbl}</span><span class="kpi-val ${cashCls}">${cashVal}</span></div>
    <div class="kpi-card"><span class="kpi-lbl">Hebel / Pos (17M)</span><span class="kpi-val gld">${aktHebel}x/${maxHebel}x • ${DATA.aktive_pos_gesamt}/${DATA.max_offene_pos || 8} (Live: ${brokerCnt})</span></div>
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
  if (!DATA.maerkte[sym]) return;
  activeSym = sym;
  hoverIdx = -1;
  renderAll();
}

function gaugeSvg(val, label, sub, color) {
  const pct = Math.max(0, Math.min(100, val));
  const angle = -90 + (pct / 100) * 180;
  return `
    <div>
      <svg viewBox="0 0 100 58" width="76" height="44">
        <path d="M12,50 A38,38 0 0,1 88,50" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="7" stroke-linecap="round"/>
        <path d="M12,50 A38,38 0 0,1 88,50" fill="none" stroke="${color}" stroke-width="7" stroke-linecap="round" stroke-dasharray="${pct * 1.19} 200"/>
        <line x1="50" y1="50" x2="50" y2="20" stroke="#f8fafc" stroke-width="2" stroke-linecap="round" transform="rotate(${angle} 50 50)"/>
        <circle cx="50" cy="50" r="3" fill="${color}"/>
      </svg>
      <div style="font-weight:700;color:${color};font-size:10.5px">${label}</div>
      <div class="mut" style="font-size:9px">${sub}</div>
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

  const candles = (m.kerzen_tf && m.kerzen_tf[activeTf]) ? m.kerzen_tf[activeTf] : [];
  if (!candles || candles.length === 0) return;

  const padR = 66, padT = 26, padB = 14;
  const priceH = (H - padT - padB) * 0.74;
  const deltaTop = padT + priceH + 8;
  const deltaH = (H - padT - padB) * 0.21;

  let minP = Math.min(...candles.map(c => c.l), m.kurs);
  let maxP = Math.max(...candles.map(c => c.h), m.kurs);
  if (m.min_sl && m.min_sl >= minP * 0.90) minP = Math.min(minP, m.min_sl);
  const rangeP = (maxP - minP) || (m.kurs * 0.002);
  minP -= rangeP * 0.07;
  maxP += rangeP * 0.07;

  const yOf = p => padT + priceH - ((p - minP) / (maxP - minP)) * priceH;
  const stepX = (W - padR - 14) / candles.length;

  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  ctx.lineWidth = 1;
  ctx.font = '9.5px Inter, sans-serif';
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
  if (m.avg_entry) levels.push({p: m.avg_entry, col: t.accent, lbl: 'V3 ENTRY'});
  if (m.min_sl) levels.push({p: m.min_sl, col: t.red, lbl: `CAT-SL -${m.q2_cat_sl_pct ?? 6}%`});

  levels.forEach(lv => {
    if (lv.p < minP || lv.p > maxP) return;
    const y = yOf(lv.p);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = lv.col;
    ctx.beginPath(); ctx.moveTo(8, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = lv.col;
    ctx.font = 'bold 9px Inter, sans-serif';
    ctx.fillText(lv.lbl, 10, y - 3);
  });

  const yLive = yOf(m.kurs);
  ctx.save();
  ctx.setLineDash([2, 2]);
  ctx.strokeStyle = t.accent;
  ctx.beginPath(); ctx.moveTo(8, yLive); ctx.lineTo(W - padR, yLive); ctx.stroke();
  ctx.restore();
  ctx.fillStyle = t.accent;
  ctx.fillRect(W - padR + 2, yLive - 8, 62, 16);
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
    ctx.fillRect(x - bw / 2, Math.min(yO, yC), bw, Math.max(2, Math.abs(yC - yO)));

    if (c.markers && c.markers.length > 0) {
      c.markers.forEach((mk, mIdx) => {
        const isBuy = mk.typ === 'BUY';
        const mCol = isBuy ? t.green : (mk.typ === 'TP' ? t.gold : t.red);
        const yBase = isBuy ? yOf(c.l) + 10 + mIdx * 13 : yOf(c.h) - 10 - mIdx * 13;
        ctx.fillStyle = mCol;
        ctx.beginPath();
        if (isBuy) {
          ctx.moveTo(x, yBase - 6);
          ctx.lineTo(x - 4.5, yBase + 2);
          ctx.lineTo(x + 4.5, yBase + 2);
        } else {
          ctx.moveTo(x, yBase + 6);
          ctx.lineTo(x - 4.5, yBase - 2);
          ctx.lineTo(x + 4.5, yBase - 2);
        }
        ctx.closePath();
        ctx.fill();
        ctx.font = 'bold 8.5px Inter, sans-serif';
        ctx.fillText(mk.typ, x - 9, isBuy ? yBase + 10 : yBase - 5);
      });
    }

    if (idx === candles.length - 1) {
      ctx.beginPath();
      ctx.arc(x, yLive, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(56, 189, 248, 0.35)';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(x, yLive, 2.3, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
    }
  });

  if (showEmas) {
    [['e9', t.accent], ['e21', t.gold]].forEach(([key, col]) => {
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let started = false;
      candles.forEach((c, idx) => {
        if (c[key] == null || c[key] < minP || c[key] > maxP) return;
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
    const mkTxt = (hc.markers && hc.markers.length) ? ` • ${hc.markers.map(x => x.label).join(', ')}` : '';
    document.getElementById('chart-hover').innerHTML =
      `<b>${hc.t}</b> • O: ${fmt(hc.o)} | H: ${fmt(hc.h)} | L: ${fmt(hc.l)} | C: <b>${fmt(hc.c)}</b>${mkTxt}`;
  } else {
    const lastC = candles[candles.length - 1];
    document.getElementById('chart-hover').innerHTML =
      `<b>LIVE (${activeTf.toUpperCase()})</b> • O: ${fmt(lastC.o)} | H: ${fmt(lastC.h)} | L: ${fmt(lastC.l)} | Kurs: <b>${fmt(m.kurs)} $</b>`;
  }
}

function renderAll() {
  const scrollState = {};
  document.querySelectorAll('.p-body').forEach(el => { if (el.id) scrollState[el.id] = el.scrollTop; });

  const t = THEMES[themeIdx];
  renderKpis();
  renderTabs();
  const m = DATA.maerkte[activeSym];
  const prevP = lastPriceMap[activeSym];
  const priceEl = document.getElementById('top-price');

  document.getElementById('top-ticker').textContent = `${m.symbol} • ${m.sektor}`;
  priceEl.textContent = `${fmt(m.kurs)} $ (${m.chg_4h >= 0 ? '+' : ''}${m.chg_4h}% 4h)`;
  priceEl.className = `price-box ${m.chg_4h >= 0 ? 'pos' : 'neg'}`;

  if (prevP !== undefined && prevP !== m.kurs) {
    const flashCls = m.kurs > prevP ? 'flash-up' : 'flash-dn';
    priceEl.classList.add(flashCls);
    setTimeout(() => priceEl.classList.remove(flashCls), 450);
  }
  lastPriceMap[activeSym] = m.kurs;

  document.getElementById('p2-title').textContent = `2) CHART • ${m.symbol} • LIVE KERZEN & SIGNALE`;
  document.getElementById('stand-info').textContent = `${DATA.engine || 'Quant v3'} • Tick #${tickCount}: ${DATA.stand} • Cloud: ${DATA.cloud_stand}`;

  const pocDiff = ((m.kurs - m.poc) / m.poc) * 100;
  const rsi2Val = m.q2_rsi2 ?? 50;
  const sma200d = m.q2_sma200_d ?? m.kurs;
  const over200 = m.kurs > sma200d;
  const dist20dVal = m.q2_dist_high20_pct ?? 0;
  const tage26Val = m.q2_tage_bis_26 ?? 0;
  const catSlVal = m.q2_cat_sl_pct ?? 6;
  const badgeCls = m.aktive_pos > 0 ? 'pill-ok' : (over200 ? 'pill-info' : 'pill-warn');
  const rsi2Cls = rsi2Val < 15 ? 'pos' : (rsi2Val < 30 ? 'gld' : 'acc');
  const brkCls = dist20dVal >= 0 ? 'pos' : 'mut';

  document.getElementById('p1-badge').textContent = over200 ? '> SMA200' : '< SMA200';
  document.getElementById('panel-1').innerHTML = `
    <div class="kv"><span class="mut">V3-STATUS</span><span class="${badgeCls}">${m.signal_status}</span></div>
    <div class="kv"><span class="mut">D1 SMA200 FILTER</span><span class="${over200 ? 'pos' : 'neg'}" style="font-weight:700">${over200 ? 'BULL ▲' : 'BEAR ▼'} (${fmt(sma200d)})</span></div>
    <div class="kv"><span class="mut">RSI(2) / 20D-HIGH</span><span class="${rsi2Cls}" style="font-weight:700">RSI2 ${rsi2Val} | <span class="${brkCls}">${dist20dVal >= 0 ? '+' : ''}${fmt(dist20dVal, 1)}%</span></span></div>
    <div class="kv"><span class="mut">TOM_26 / CAT-STOP</span><span class="acc" style="font-weight:700">in ${tage26Val}d | SL -${fmt(catSlVal, 1)}%</span></div>
    <div class="mut" style="margin:3px 0 5px 0;font-size:10px;">${m.diagnose}</div>
    <div class="bar-row"><div class="bar-label"><span>Delta & Absorption</span><span class="acc" style="font-weight:700">${m.delta > 0 ? '+' : ''}${Math.round(m.delta)} | ${m.absorption_pct}%</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${m.absorption_pct}%;background:${m.delta > 0 ? t.green : t.red}"></div></div></div>
    <div class="bar-row"><div class="bar-label"><span>vPOC-Abstand</span><span class="${pocDiff >= 0 ? 'pos' : 'neg'}" style="font-weight:700">${pocDiff >= 0 ? '+' : ''}${fmt(pocDiff)} %</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100, Math.max(12, 50 + pocDiff * 15))}%;background:${t.gold}"></div></div></div>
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

  const aktHebel = Number(DATA.aktueller_hebel || 0).toFixed(2);
  const maxHebel = Number(DATA.max_overnight_hebel || 1.5).toFixed(1);
  document.getElementById('p4-sl').textContent = `HEBEL ${aktHebel}x / ${maxHebel}x`;

  const botPos = DATA.aktive_bot_positionen || [];
  let botPosHtml = '';
  if (botPos.length === 0) {
    botPosHtml = `<div class="mut" style="font-size:9.5px;padding:3px 0;">0/${DATA.max_offene_pos || 8} Slots aktiv – bereit für 15:30 MEZ US-Open.</div>`;
  } else {
    botPosHtml = `<table>
      <tr><th>Slot</th><th>Einst.</th><th>Cat-SL</th><th>G/V</th></tr>
      ${botPos.map(p => {
        const plCls = p.pnl >= 0 ? 'pos' : 'neg';
        const plSign = p.pnl >= 0 ? '+' : '';
        const clk = p.in_charts ? `class="clickable" onclick="selectAsset('${p.symbol}')"` : '';
        return `<tr ${clk}>
          <td style="font-weight:700;color:var(--text)">${p.symbol} <span class="mut" style="font-size:8.5px">${p.strategie.replace('_LONG','')}</span></td>
          <td class="mut">${fmt(p.entry)}</td>
          <td class="neg">${fmt(p.sl)}</td>
          <td class="${plCls}" style="font-weight:700">${plSign}${fmt(p.pnl)} $ (${p.tage}d)</td>
        </tr>`;
      }).join('')}
    </table>`;
  }

  const brokerPos = DATA.broker_positionen || [];
  let brokerHtml = '';
  if (brokerPos.length === 0) {
    brokerHtml = `<div class="mut" style="font-size:9.5px;padding:3px 0;">Keine offenen Positionen im Alpaca-Konto.</div>`;
  } else {
    brokerHtml = `<table>
      <tr><th>Symbol</th><th>Menge</th><th>Einst.</th><th>G/V offen</th></tr>
      ${brokerPos.map(p => {
        const plCls = p.unrealized_pl >= 0 ? 'pos' : 'neg';
        const plSign = p.unrealized_pl >= 0 ? '+' : '';
        return `<tr>
          <td style="font-weight:700;color:var(--text)">${p.symbol}</td>
          <td>${fmtQty(p.qty)}</td>
          <td class="mut">${fmt(p.avg_entry)}</td>
          <td class="${plCls}" style="font-weight:700">${plSign}${fmt(p.unrealized_pl)} $ (${plSign}${fmt(p.unrealized_plpc, 1)}%)</td>
        </tr>`;
      }).join('')}
    </table>`;
  }

  const marginGen = Number(DATA.margin_genutzt || 0);
  document.getElementById('panel-4').innerHTML = `
    <div class="kv"><span class="mut">ENGINE</span><span class="pill-ok">QUANT v3 • 17M • ${maxHebel}x</span></div>
    <div class="kv"><span class="mut">${marginGen > 0 ? 'MARGIN-KREDIT' : 'CASH-POOL'}</span><span class="${marginGen > 0 ? 'gld' : 'acc'}" style="font-weight:700">${marginGen > 0 ? fmt(marginGen) : fmt(DATA.gesamt_cash)} $</span></div>
    <div style="margin:5px 0 3px 0;color:var(--accent);font-weight:700;font-size:9.5px;">AKTIVE V3-SLOTS (${botPos.length}/${DATA.max_offene_pos || 8}):</div>
    ${botPosHtml}
    <div style="margin:8px 0 3px 0;display:flex;justify-content:space-between;align-items:center;">
      <span style="color:var(--gold);font-weight:700;font-size:9.5px;">ALPACA LIVE-POSITIONEN (${brokerPos.length})</span>
      <span class="mut" style="font-size:8.5px;">${DATA.broker_pos_quelle || 'Live'}</span>
    </div>
    ${brokerHtml}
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
    const y = 70 - ((v - minE) / ((maxE - minE) || 1)) * 60;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  const areaPts = `0,76 ${pts} 280,76`;

  document.getElementById('panel-6').innerHTML = `
    <div class="gauges">
      ${gaugeSvg(DATA.win_rate, `${DATA.win_rate}%`, 'Trefferquote', t.green)}
      ${gaugeSvg(DATA.hebel_auslastung_pct ?? 0, `${aktHebel}x`, `Hebel / ${maxHebel}x`, t.accent)}
      ${gaugeSvg(m.treiber_score, `${m.treiber_score}%`, 'Chart-Score', t.gold)}
    </div>
    <svg viewBox="0 0 280 78" style="width:100%;height:66px;margin-top:3px;background:var(--chart-bg);border:1px solid var(--border);border-radius:5px;">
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

  document.getElementById('p7-cnt').textContent = `${DATA.journal.length} TRADES`;
  if (DATA.journal.length === 0) {
    document.getElementById('panel-7').innerHTML = `
      <div class="mut" style="padding:6px 0;">Noch keine abgeschlossenen Trades im Journal. Sobald Quant v3 eine Position per Signal-Exit, Zeitlimit oder Cat-Stop schließt, erscheint sie hier live.</div>
    `;
  } else {
    document.getElementById('panel-7').innerHTML = `
      <table>
        <tr><th>Zeit</th><th>Markt</th><th>Exit</th><th>Grund</th><th>PnL</th></tr>
        ${DATA.journal.map(j => {
          const pCls = j.pnl_usd >= 0 ? 'pos' : 'neg';
          const tagHtml = j.tag === 'TP' ? `<span class="pill-gold">TP</span>` : `<span class="${j.pnl_usd>=0?'pill-ok':'pill-warn'}">${j.symbol}</span>`;
          return `<tr>
            <td class="mut">${j.zeit}</td>
            <td>${tagHtml}</td>
            <td>${fmt(j.ausstieg)}</td>
            <td class="mut" title="${j.grund}">${j.grund.slice(0, 14)}</td>
            <td class="${pCls}" style="font-weight:700">${j.pnl_usd >= 0 ? '+' : ''}${fmt(j.pnl_usd)}</td>
          </tr>`;
        }).join('')}
      </table>
    `;
  }

  const radar = DATA.v3_radar || [];
  const sigCnt = radar.filter(r => r.badge === 'SIGNAL!').length;
  document.getElementById('p8-cnt').textContent = `${sigCnt} SIGNALE • ${radar.length} SLOTS`;
  if (radar.length > 0) {
    document.getElementById('panel-8').innerHTML = `
      <table>
        <tr><th>Markt / Engine</th><th>Status</th><th>Abgeschlossene D1-Diagnose</th></tr>
        ${radar.map(r => {
          const isAct = r.symbol === activeSym;
          const clk = r.in_charts ? `class="clickable" onclick="selectAsset('${r.symbol}')"` : '';
          const bg = isAct ? 'background:var(--accent-soft)' : (r.badge === 'SIGNAL!' ? 'background:rgba(251,191,36,0.08)' : '');
          const stratShort = r.strategie.replace('_LONG', '');
          return `<tr ${clk} style="${bg}" title="${r.full_info}">
            <td style="font-weight:700;color:${r.in_charts ? 'var(--accent)' : 'var(--text)'};white-space:nowrap">${r.symbol} <span class="mut" style="font-size:8.5px">${stratShort}</span></td>
            <td><span class="${r.cls}">${r.badge}</span></td>
            <td class="mut" style="font-size:9px">${r.info}</td>
          </tr>`;
        }).join('')}
      </table>
    `;
  } else {
    document.getElementById('panel-8').innerHTML = `
      <div class="mut" style="padding:6px 0;">Starte einmal <b>python alpaca_trader.py</b>, um den 17-Märkte-Radar in <code>bot_telemetry.json</code> zu füllen.</div>
    `;
  }

  document.getElementById('p9-score').textContent = `${m.treiber_score}/100`;
  document.getElementById('panel-9').innerHTML = `
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">
      ${gaugeSvg(m.treiber_score, m.treiber_score >= 70 ? 'STARK' : 'NEUTRAL', `${m.symbol}`, m.treiber_score >= 70 ? t.green : t.gold)}
      <div style="flex:1">
        <div class="kv"><span class="mut">D1 EMA21</span><span class="${m.daily_trend_ok ? 'pos' : 'neg'}" style="font-weight:700">${m.daily_trend_ok ? 'ÜBER' : 'UNTER'}</span></div>
        <div class="kv"><span class="mut">EMA 9/21</span><span class="${m.ema9 > m.ema21 ? 'pos' : 'neg'}" style="font-weight:700">${m.ema9 > m.ema21 ? 'BULL' : 'BEAR'}</span></div>
        <div class="kv"><span class="mut">RSI (14)</span><span class="acc" style="font-weight:700">${m.rsi}</span></div>
      </div>
    </div>
    <table>
      <tr><th>1H</th><th>4H</th><th>24H</th><th>Cat-SL</th></tr>
      <tr>
        <td class="${m.chg_1h>=0?'pos':'neg'}">${m.chg_1h}%</td>
        <td class="${m.chg_4h>=0?'pos':'neg'}">${m.chg_4h}%</td>
        <td class="${m.chg_24h>=0?'pos':'neg'}">${m.chg_24h}%</td>
        <td class="gld" style="font-weight:700">-${m.q2_cat_sl_pct ?? 6}%</td>
      </tr>
    </table>
  `;

  document.getElementById('panel-10').innerHTML = `
    <table>
      <tr><th>Metrik</th><th>Wert</th><th>Status</th></tr>
      <tr><td>4H Delta</td><td class="${m.delta>=0?'pos':'neg'}" style="font-weight:700">${m.delta>=0?'+':''}${Math.round(m.delta)}</td><td>${m.delta>=0?'Käufer':'Verkäufer'}</td></tr>
      <tr><td>Absorption</td><td class="acc" style="font-weight:700">${m.absorption_pct} %</td><td>${m.absorption_pct>=60?'Stark':'Moderat'}</td></tr>
      <tr><td>Spread Live</td><td class="${m.spread_ok?'pos':'neg'}" style="font-weight:700">${fmt(m.spread_pct, 2)} %</td><td>${m.spread_ok?'Frei':'Breit'}</td></tr>
      <tr><td>Wand-Abst.</td><td class="gld">+${fmt(m.naechste_wid_pct)} %</td><td>${m.naechste_wid_pct>0.45?'Frei':'Nah'}</td></tr>
    </table>
  `;

  document.getElementById('p11-bias').textContent = DATA.us_hauptboerse ? 'US OPEN' : (DATA.session_24_5_aktiv ? 'WARTET 15:30' : 'WOCHENENDE');
  document.getElementById('panel-11').innerHTML = `
    <div class="kv"><span class="mut">SESSION</span><span class="acc" style="font-weight:700">${DATA.session_name}</span></div>
    <div class="kv"><span class="mut">DXY / SMA50</span><span style="font-weight:700">${DATA.dxy.kurs} / ${DATA.dxy.sma50}</span></div>
    <div class="kv"><span class="mut">REG-T BP</span><span class="pos" style="font-weight:700">${fmt(DATA.broker_regt_bp || 0, 0)} $</span></div>
    <div class="kv"><span class="mut">HEBEL-LIMIT</span><span class="gld" style="font-weight:700">${aktHebel}x / ${maxHebel}x (Krypto 1x)</span></div>
  `;

  document.getElementById('panel-12').innerHTML = DATA.ereignisse.map(e => {
    const col = (e.typ === 'PROFIT' || e.typ === 'TP') ? 'pos' : (e.typ === 'STOP' ? 'neg' : (e.typ === 'SCAN' ? 'acc' : 'gld'));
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
  const candles = (m && m.kerzen_tf) ? m.kerzen_tf[activeTf] : [];
  if (!candles || candles.length === 0) return;
  const rect = mainCanvas.getBoundingClientRect();
  const padR = 66;
  const usableW = rect.width - padR - 14;
  const relX = e.clientX - rect.left - 10;
  const idx = Math.floor((relX / usableW) * candles.length);
  if (idx >= 0 && idx < candles.length && idx !== hoverIdx) {
    hoverIdx = idx;
    renderChart(m);
  }
});
mainCanvas.addEventListener('mouseleave', () => {
  hoverIdx = -1;
  renderChart(DATA.maerkte[activeSym]);
});

document.addEventListener('keydown', e => {
  if (e.key === 'F1') { e.preventDefault(); alert('QUANT DESK v3 Shortcuts:\nF2: EMA 9/21 ein/aus\nF3: Nächster Chart-Markt\nF4: Zeitrahmen (15M / 1H / 4H)\nF7: Farb-Theme wechseln\nF9: Live-Stream (3s) pausieren/fortsetzen'); }
  if (e.key === 'F2') { e.preventDefault(); showEmas = !showEmas; renderChart(DATA.maerkte[activeSym]); }
  if (e.key === 'F3') { e.preventDefault(); const idx = (SYMBOLS.indexOf(activeSym) + 1) % SYMBOLS.length; selectAsset(SYMBOLS[idx]); }
  if (e.key === 'F4') { e.preventDefault(); const order = ['15m', '1h', '4h']; setTf(order[(order.indexOf(activeTf) + 1) % order.length]); }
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
    print(f"QUANT DESK v3 Live-Server startet auf {url} (17-Märkte-Radar + 1,5x Hebel + Alpaca Live-Positionen)...")
    server = ThreadingHTTPServer((HOST, PORT), LiveTerminalHandler)
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nLive-Server beendet.")
        server.server_close()


if __name__ == "__main__":
    starte_live_server()