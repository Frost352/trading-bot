from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dt_time, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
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

try:
    from live_signals import LIVE_CLUSTER_CAPS, LIVE_MARKETS
except Exception:
    LIVE_CLUSTER_CAPS = {
        "CRYPTO": 0.25,
        "TECH_IDX": 0.35,
        "METALS": 0.25,
        "DEFENSIVE": 0.25,
        "BROAD_IDX": 0.40,
    }
    LIVE_MARKETS = {}

load_dotenv()
ALPACA_KEY = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID")
ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY")
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")

KONTO_DATEI = "alpaca_account.json"
JOURNAL_DATEI = "alpaca_journal.csv"
TELEMETRIE_DATEI = "bot_telemetry.json"
ORB_STATE_DATEI = "orb_state.json"
ALERTS_DATEI = "terminal_alerts.json"

HOST = "127.0.0.1"
PORT = 8050
MAX_OVERNIGHT_SPREAD_PCT = 0.20
MAX_OVERNIGHT_HEBEL = 1.0

ASSETS = {
    "BTC/USD": {"yf_ticker": "BTC-USD", "dxy_filter": False, "is_crypto": True,  "sektor": "KRYPTO 24/7"},
    "ETH/USD": {"yf_ticker": "ETH-USD", "dxy_filter": False, "is_crypto": True,  "sektor": "KRYPTO 24/7"},
    "QQQ":     {"yf_ticker": "QQQ",     "dxy_filter": False, "is_crypto": False, "sektor": "NASDAQ • ORB15"},
    "DIA":     {"yf_ticker": "DIA",     "dxy_filter": False, "is_crypto": False, "sektor": "DOW 30 • ORB15"},
    "IBIT":    {"yf_ticker": "IBIT",    "dxy_filter": False, "is_crypto": False, "sektor": "BTC-ETF • ORB15"},
    "GLD":     {"yf_ticker": "GLD",     "dxy_filter": True,  "is_crypto": False, "sektor": "GOLD • ORB15"},
    "NVDA":    {"yf_ticker": "NVDA",    "dxy_filter": False, "is_crypto": False, "sektor": "US TECH 24/5"},
    "SLV":     {"yf_ticker": "SLV",     "dxy_filter": True,  "is_crypto": False, "sektor": "SILBER 24/5"},
}

ORB_23_UNIVERSUM = [
    "QQQ", "DIA", "IBIT", "GLD",
    "SMH", "NVDA", "AMD", "AVGO",
    "TSLA", "META", "MSFT", "AMZN", "AAPL",
    "GOOGL", "NFLX", "COIN", "PLTR", "MSTR",
    "SHOP", "UBER", "CRWD", "PANW", "JPM",
]

_DYN_LOCK = threading.Lock()
_DYNAMIC_ASSETS: dict[str, dict] = {}
_CACHE_LOCK = threading.Lock()
_HIST_CACHE: dict = {"ts": 0.0, "makro": None, "bars": {}}
_SLOW_CACHE: dict = {"ts": 0.0, "news": [], "equity_hist": [], "equity_quelle": "Journal", "crypto_derivs": {}}
_ORB_SCAN_LOCK = threading.Lock()
_ORB_SCAN_CACHE: dict = {"ts": 0.0, "date": "-", "status": "Lädt 23 Ticker...", "rows": []}
_ALERTS_LOCK = threading.Lock()
_ALERT_SEQ: int = 0
_CUSTOM_EVENTS: list[dict] = []
_SEEN_BLOCKS: set[str] = set()
_LAST_WHALE_DISCORD_TS: float = 0.0
_API_LATENCY_MS: int = 0
_BOT_LOCK = threading.Lock()
_BOT_RUNNER: dict = {"running": False, "cmd": "", "started": "", "exit_code": None, "lines": []}
_LIVE_SNAPSHOT_LOCK = threading.Lock()
_LIVE_SNAPSHOT_JSON: bytes = b"{}"
_GIT_SYNC: dict = {"ts": 0.0, "status": "Lokal"}


def _alle_assets() -> dict[str, dict]:
    with _DYN_LOCK:
        merged = dict(ASSETS)
        merged.update(_DYNAMIC_ASSETS)
        return merged


def _sanitize_for_json(obj):
    if isinstance(obj, float):
        return 0.0 if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (np.floating, np.integer)):
        v = obj.item()
        return 0.0 if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _http_json(url: str, headers: dict | None = None, method: str = "GET", payload: dict | None = None, timeout: float = 4.5):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = dict(headers or {"User-Agent": "QuantTerminal/5.0"})
    if data is not None and "Content-Type" not in hdrs:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _alpaca_headers() -> dict:
    return {
        "APCA-API-KEY-ID": ALPACA_KEY or "",
        "APCA-API-SECRET-KEY": ALPACA_SECRET or "",
        "Accept": "application/json",
        "User-Agent": "QuantTerminal/5.0",
    }


def _sende_discord(nachricht: str):
    if not DISCORD_WEBHOOK_URL:
        return
    try:
        _http_json(
            DISCORD_WEBHOOK_URL,
            headers={"Content-Type": "application/json", "User-Agent": "QuantTerminal/5.0"},
            method="POST",
            payload={"content": nachricht},
            timeout=6.0,
        )
    except Exception:
        pass


def _push_custom_event(typ: str, text: str, sym: str = "", price: float | None = None):
    jetzt = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M:%S")
    ev: dict = {"zeit": jetzt, "typ": typ, "text": text}
    if sym:
        ev["sym"] = sym
    if price is not None:
        ev["price"] = round(float(price), 2)
    with _ALERTS_LOCK:
        _CUSTOM_EVENTS.insert(0, ev)
        del _CUSTOM_EVENTS[25:]


def lade_alerts() -> list[dict]:
    with _ALERTS_LOCK:
        if os.path.exists(ALERTS_DATEI):
            try:
                with open(ALERTS_DATEI, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
            except Exception:
                pass
        return []


def speichere_alerts(alerts: list[dict]):
    with _ALERTS_LOCK:
        with open(ALERTS_DATEI, "w", encoding="utf-8") as f:
            json.dump(alerts, f, indent=2)


def pruefe_preis_alarme(live_kurse: dict[str, float]):
    global _ALERT_SEQ
    alerts = lade_alerts()
    if not alerts:
        return
    geaendert = False
    for al in alerts:
        if al.get("triggered"):
            continue
        sym, ziel, richtung = al.get("symbol", ""), float(al.get("price", 0.0)), al.get("dir", "ABOVE")
        kurs = live_kurse.get(sym)
        if kurs is None or ziel <= 0:
            continue
        if (richtung == "ABOVE" and kurs >= ziel) or (richtung == "BELOW" and kurs <= ziel):
            al["triggered"] = True
            al["triggered_at"] = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M:%S")
            geaendert = True
            _ALERT_SEQ += 1
            msg = f"PREIS-ALARM {sym}: {kurs:,.2f} $ hat Ziel {ziel:,.2f} $ ({'▲' if richtung == 'ABOVE' else '▼'}) erreicht!"
            _push_custom_event("ALERT", msg, sym=sym, price=ziel)
            threading.Thread(target=_sende_discord, args=(f"**[TERMINAL ALARM]** {msg}",), daemon=True).start()
    if geaendert:
        speichere_alerts(alerts)


def starte_bot_aktion(aktion: str) -> tuple[bool, str]:
    cmd_map = {
        "v8": ([sys.executable, "alpaca_trader.py"], "python alpaca_trader.py"),
        "orb_diag": ([sys.executable, "satellite_orb.py", "--diagnose"], "python satellite_orb.py --diagnose"),
        "orb_test": ([sys.executable, "satellite_orb.py", "--test-scan"], "python satellite_orb.py --test-scan"),
    }
    if aktion not in cmd_map:
        return False, f"Unbekannte Bot-Aktion: {aktion}"

    with _BOT_LOCK:
        if _BOT_RUNNER["running"]:
            return False, f"Läuft bereits: {_BOT_RUNNER['cmd']}"
        cmd_list, cmd_label = cmd_map[aktion]
        _BOT_RUNNER.update({
            "running": True,
            "cmd": cmd_label,
            "started": datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M:%S"),
            "exit_code": None,
            "lines": [f">>> Starte {cmd_label} ..."],
        })

    def _worker():
        try:
            proc = subprocess.Popen(
                cmd_list,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                txt = line.rstrip("\r\n")
                if txt:
                    with _BOT_LOCK:
                        _BOT_RUNNER["lines"].append(txt)
                        if len(_BOT_RUNNER["lines"]) > 120:
                            _BOT_RUNNER["lines"] = _BOT_RUNNER["lines"][-120:]
            rc = proc.wait()
            with _BOT_LOCK:
                _BOT_RUNNER["exit_code"] = rc
                _BOT_RUNNER["lines"].append(f">>> Beendet (Exit-Code {rc}).")
                _BOT_RUNNER["running"] = False
            _push_custom_event("BOT", f"{cmd_label} beendet (Code {rc})")
            _aktualisiere_live_snapshot()
        except Exception as e:
            with _BOT_LOCK:
                _BOT_RUNNER["exit_code"] = -1
                _BOT_RUNNER["lines"].append(f">>> FEHLER: {e}")
                _BOT_RUNNER["running"] = False

    threading.Thread(target=_worker, daemon=True).start()
    return True, f"Gestartet: {cmd_label}"


def _berechne_vp_va_fast(highs: np.ndarray, lows: np.ndarray, vws: np.ndarray, vols: np.ndarray, bins: int = 20):
    lo, hi, tot = float(np.min(lows)), float(np.max(highs)), float(np.sum(vols))
    if hi <= lo or tot <= 0:
        return np.nan, np.nan
    hist, edges = np.histogram(vws, bins=bins, range=(lo, hi), weights=vols)
    poc_idx = int(np.argmax(hist))
    left, right, acc, ziel = poc_idx, poc_idx, float(hist[poc_idx]), 0.70 * tot
    while acc < ziel and (left > 0 or right < bins - 1):
        vl = float(hist[left - 1]) if left > 0 else -1.0
        vr = float(hist[right + 1]) if right < bins - 1 else -1.0
        if vl >= vr:
            left -= 1
            acc += max(0.0, vl)
        else:
            right += 1
            acc += max(0.0, vr)
    return float(edges[left]), float(edges[right + 1])


def _aktualisiere_orb15_23_scanner():
    if not (ALPACA_KEY and ALPACA_SECRET):
        with _ORB_SCAN_LOCK:
            _ORB_SCAN_CACHE["status"] = "Alpaca Keys fehlen"
        return

    start_iso = (datetime.now(timezone.utc) - timedelta(days=28)).strftime("%Y-%m-%dT00:00:00Z")
    bars_by_sym: dict[str, list] = {s: [] for s in ORB_23_UNIVERSUM}
    page_token, headers = None, _alpaca_headers()

    try:
        for _ in range(10):
            params = {
                "symbols": ",".join(ORB_23_UNIVERSUM),
                "timeframe": "5Min",
                "start": start_iso,
                "limit": "10000",
                "adjustment": "all",
                "feed": "sip",
            }
            if page_token:
                params["page_token"] = page_token
            res = _http_json(
                f"https://data.alpaca.markets/v2/stocks/bars?{urllib.parse.urlencode(params)}",
                headers=headers,
                timeout=12.0,
            )
            for sym, b_list in (res.get("bars") or {}).items():
                if sym in bars_by_sym and b_list:
                    bars_by_sym[sym].extend(b_list)
            page_token = res.get("next_page_token")
            if not page_token:
                break
    except Exception as e:
        with _ORB_SCAN_LOCK:
            _ORB_SCAN_CACHE["status"] = f"SIP-Fehler: {str(e)[:28]}"
        return

    rows, ref_date_str = [], "-"
    for sym in ORB_23_UNIVERSUM:
        b_list = bars_by_sym.get(sym) or []
        if len(b_list) < 30:
            continue
        df = pd.DataFrame(b_list)
        df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
        df = df.set_index("t").sort_index().rename(columns={
            "o": "Open", "h": "High", "l": "Low", "c": "Close",
            "v": "Volume", "n": "Trades", "vw": "BarVWAP",
        })
        df = df[["Open", "High", "Low", "Close", "Volume", "Trades", "BarVWAP"]].dropna()
        df = df[~df.index.duplicated(keep="last")].between_time("09:30", "15:55")
        if df.empty:
            continue
        dates = df.index.date
        all_days = sorted(set(dates))
        if len(all_days) < 10:
            continue
        today_d = all_days[-1]
        if sym == "QQQ":
            ref_date_str = str(today_d)

        heute = df[dates == today_d]
        b15 = heute[(heute.index.time >= dt_time(9, 30)) & (heute.index.time <= dt_time(9, 40))]
        if len(b15) < 1:
            continue

        hist_v, hist_s = [], []
        for d in all_days[-16:-1]:
            g = df[dates == d]
            gb = g[(g.index.time >= dt_time(9, 30)) & (g.index.time <= dt_time(9, 40))]
            if len(gb) == 3:
                hist_v.append(float(gb["Volume"].sum()))
                hist_s.append(float(gb["Trades"].sum()))
        if len(hist_v) < 5 or np.mean(hist_v) <= 0 or np.mean(hist_s) <= 0:
            continue

        scale = 3.0 / len(b15)
        o15, h15, l15, c15 = float(b15["Open"].iloc[0]), float(b15["High"].max()), float(b15["Low"].min()), float(b15["Close"].iloc[-1])
        v15, s15 = float(b15["Volume"].sum()) * scale, float(b15["Trades"].sum()) * scale
        vw15 = float((b15["BarVWAP"] * b15["Volume"]).sum() / max(1.0, float(b15["Volume"].sum())))
        rng_pct = ((h15 - l15) / max(1e-6, c15)) * 100.0
        bp15 = abs(c15 - o15) / max(1e-6, h15 - l15)
        rvol, sot = v15 / float(np.mean(hist_v)), s15 / float(np.mean(hist_s))
        side = "LONG" if c15 >= o15 else "SHORT"
        trig = h15 if side == "LONG" else l15

        gestern = df[dates == all_days[-2]]
        pd_val, pd_vah = _berechne_vp_va_fast(
            gestern["High"].to_numpy(), gestern["Low"].to_numpy(),
            gestern["BarVWAP"].to_numpy(), gestern["Volume"].to_numpy(),
        )
        in_va = bool(np.isfinite(pd_val) and np.isfinite(pd_vah) and (pd_val <= trig <= pd_vah))
        vwap_ok = (c15 >= vw15) if side == "LONG" else (c15 <= vw15)

        if not (0.20 <= rng_pct <= 3.50):
            status = "RANGE"
        elif bp15 < 0.40:
            status = "BODY"
        elif max(rvol, sot) < 1.40:
            status = "VOL"
        elif not vwap_ok:
            status = "VWAP"
        elif in_va:
            status = "IN VA"
        else:
            status = "QUAL!"

        rows.append({
            "sym": sym, "side": side, "trig": round(trig, 2), "rvol": round(rvol, 2), "sot": round(sot, 2),
            "bp": round(bp15 * 100, 0), "rng": round(rng_pct, 2), "score": round(0.5 * rvol + 0.5 * sot, 2), "status": status,
        })

    rows.sort(key=lambda r: (0 if r["status"] == "QUAL!" else 1, -r["score"]))
    with _ORB_SCAN_LOCK:
        _ORB_SCAN_CACHE.update({
            "ts": time.time(),
            "date": ref_date_str,
            "status": f"{sum(1 for r in rows if r['status'] == 'QUAL!')} QUAL / {len(rows)} OK",
            "rows": rows,
        })


def _orb_scanner_loop():
    while True:
        try:
            _aktualisiere_orb15_23_scanner()
        except Exception:
            pass
        _, us_open, _ = aktuelle_us_session()
        time.sleep(60.0 if us_open else 240.0)


def ema(values, n: int) -> pd.Series:
    return pd.Series(values).ewm(span=n, adjust=False).mean()


def berechne_atr_pct(df: pd.DataFrame, n: int = 14) -> float:
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return float((tr.rolling(n).mean() / df["Close"]).fillna(0.015).iloc[-1])


def berechne_wilder_rsi(close: pd.Series, n: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    return (100.0 - (100.0 / (1.0 + gain / loss.replace(0.0, np.nan)))).fillna(50.0)


def berechne_quant_daily_basis(yf_ticker: str, fallback_kurs: float) -> dict:
    try:
        df_d = yf.Ticker(yf_ticker).history(period="18mo", interval="1d", auto_adjust=True)[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if df_d.empty:
            raise ValueError("leer")
        c, h, l = df_d["Close"], df_d["High"], df_d["Low"]
        ret = c.pct_change().fillna(0.0)
        vol20 = max(0.004, float(ret.rolling(20).std().iloc[-1])) if len(ret) >= 20 else 0.015
        return {
            "rsi2": round(float(berechne_wilder_rsi(c, 2).iloc[-1]), 1),
            "sma200_d": round(float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else float(c.iloc[-1]), 2),
            "sma50_d": round(float(c.rolling(50).mean().iloc[-1]) if len(c) >= 50 else float(c.iloc[-1]), 2),
            "high20_prev": round(float(h.rolling(20).max().iloc[-2]) if len(h) >= 21 else float(h.max()), 2),
            "pdh": round(float(h.iloc[-2]) if len(h) >= 2 else float(h.iloc[-1]), 2),
            "pdl": round(float(l.iloc[-2]) if len(l) >= 2 else float(l.iloc[-1]), 2),
            "cat_sl_pct": round(min(12.0, max(5.0, vol20 * 3.5 * 100.0)), 1),
        }
    except Exception:
        return {
            "rsi2": 50.0,
            "sma200_d": round(fallback_kurs, 2),
            "sma50_d": round(fallback_kurs, 2),
            "high20_prev": round(fallback_kurs * 1.02, 2),
            "pdh": round(fallback_kurs * 1.01, 2),
            "pdl": round(fallback_kurs * 0.99, 2),
            "cat_sl_pct": 6.0,
        }


def berechne_cluster_risiko(aktive_bot_positionen: list[dict], gesamt_wert: float, orb15_allocation: float, max_hebel: float) -> list[dict]:
    v8_basis = max(1.0, gesamt_wert * (1.0 - orb15_allocation))
    cmap: dict[str, dict] = {}
    for cl, cap_ratio in LIVE_CLUSTER_CAPS.items():
        cap_eff = float(cap_ratio) * (1.0 if "CRYPTO" in cl.upper() else max_hebel)
        cmap[cl] = {
            "cluster": cl, "cap_pct": round(cap_eff * 100.0, 1), "cap_usd": round(v8_basis * cap_eff, 2),
            "used_usd": 0.0, "used_pct": 0.0, "fill_pct": 0.0, "symbols": [],
        }
    for pos in aktive_bot_positionen:
        sym = pos["symbol"]
        val = float(pos["units"]) * float(pos["live"])
        cl = (LIVE_MARKETS.get(sym) or {}).get("cluster") or (
            "CRYPTO" if sym in ("BTC/USD", "ETH/USD", "SOL/USD") else ("METALS" if sym in ("GLD", "SLV") else "SONST")
        )
        if cl not in cmap:
            cmap[cl] = {
                "cluster": cl, "cap_pct": 30.0, "cap_usd": round(v8_basis * 0.30, 2),
                "used_usd": 0.0, "used_pct": 0.0, "fill_pct": 0.0, "symbols": [],
            }
        cmap[cl]["used_usd"] = round(cmap[cl]["used_usd"] + val, 2)
        if sym not in cmap[cl]["symbols"]:
            cmap[cl]["symbols"].append(sym)
    out = []
    for item in cmap.values():
        item["used_pct"] = round((item["used_usd"] / v8_basis) * 100.0, 1)
        item["fill_pct"] = round(min(100.0, (item["used_usd"] / max(1.0, item["cap_usd"])) * 100.0), 1)
        out.append(item)
    out.sort(key=lambda x: (-x["fill_pct"], x["cluster"]))
    return out


def aktuelle_us_session() -> tuple[bool, bool, str]:
    jetzt_ny = datetime.now(ZoneInfo("America/New_York"))
    wd, t = jetzt_ny.weekday(), jetzt_ny.time()
    if wd == 5:
        return False, False, "Wochenende (Sa)"
    if wd == 6:
        return (True, False, "Asien Overnight (24/5)") if t >= dt_time(20, 0) else (False, False, "Wochenende (bis 02:00)")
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
    if time.time() - _GIT_SYNC["ts"] < 60.0:
        return
    _GIT_SYNC["ts"] = time.time()

    def _w():
        try:
            res = subprocess.run(["git", "pull", "--ff-only"], capture_output=True, text=True, timeout=8, check=False)
            _GIT_SYNC["status"] = "Cloud Sync OK" if res.returncode == 0 else "Lokal aktiv"
        except Exception:
            _GIT_SYNC["status"] = "Lokal aktiv"

    threading.Thread(target=_w, daemon=True).start()


def hole_alpaca_5m_bars(sym: str) -> pd.DataFrame:
    if not (ALPACA_KEY and ALPACA_SECRET):
        return pd.DataFrame()
    start_iso = (datetime.now(timezone.utc) - timedelta(days=5)).strftime("%Y-%m-%dT00:00:00Z")
    params = urllib.parse.urlencode({
        "timeframe": "5Min", "start": start_iso, "limit": "1000", "adjustment": "all", "feed": "sip"
    })
    try:
        bars = (_http_json(f"https://data.alpaca.markets/v2/stocks/{sym}/bars?{params}", headers=_alpaca_headers(), timeout=5.0)).get("bars") or []
        if not bars:
            return pd.DataFrame()
        df = pd.DataFrame(bars)
        df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
        df = df.set_index("t").sort_index().rename(columns={
            "o": "Open", "h": "High", "l": "Low", "c": "Close",
            "v": "Volume", "vw": "BarVWAP", "n": "Trades",
        })
        return df[[c for c in ["Open", "High", "Low", "Close", "Volume", "BarVWAP", "Trades"] if c in df.columns]].dropna()
    except Exception:
        return pd.DataFrame()


def berechne_orb_box_und_vwap(df_5m: pd.DataFrame, is_crypto: bool) -> tuple[dict | None, float | None]:
    if df_5m.empty:
        return None, None
    letztes_datum = df_5m.index[-1].date()
    heute_df = df_5m[df_5m.index.date == letztes_datum]
    if heute_df.empty:
        return None, None
    vwap_val, vol_sum = None, float(heute_df["Volume"].sum())
    if vol_sum > 0:
        tp = heute_df["BarVWAP"] if "BarVWAP" in heute_df.columns else (heute_df["High"] + heute_df["Low"] + heute_df["Close"]) / 3.0
        vwap_val = round(float((tp * heute_df["Volume"]).sum() / vol_sum), 2)
    if is_crypto:
        return None, vwap_val
    try:
        idx_ny = pd.DatetimeIndex(heute_df.index).tz_localize("Europe/Berlin", ambiguous="NaT", nonexistent="shift_forward").tz_convert("America/New_York")
        b15 = heute_df[(idx_ny.time >= dt_time(9, 30)) & (idx_ny.time <= dt_time(9, 40))]
        if len(b15) >= 1:
            return {"hi": round(float(b15["High"].max()), 2), "lo": round(float(b15["Low"].min()), 2), "date": str(letztes_datum)}, vwap_val
    except Exception:
        pass
    return None, vwap_val


def erkenne_us_block_prints(sym: str, df_5m: pd.DataFrame):
    if df_5m.empty or len(df_5m) < 25:
        return
    last = df_5m.iloc[-1]
    prev_vols = df_5m["Volume"].iloc[-21:-1]
    med = float(prev_vols.median())
    vol = float(last["Volume"])
    if med > 0 and vol >= 3.0 * med:
        ts_key = f"{sym}_{df_5m.index[-1].strftime('%Y-%m-%d %H:%M')}"
        if ts_key not in _SEEN_BLOCKS:
            _SEEN_BLOCKS.add(ts_key)
            side = "BUY" if float(last["Close"]) >= float(last["Open"]) else "SELL"
            mult = vol / med
            px = round(float(last["Close"]), 2)
            _push_custom_event("BLOCK", f"{sym} 5m BLOCK-{side} ({mult:.1f}x Vol | {int(vol):,} Stk) @ {px:,.2f} $", sym=sym, price=px)


def hole_live_kurse_und_spreads(us_hauptboerse: bool) -> tuple[dict[str, float], dict[str, float]]:
    global _API_LATENCY_MS
    kurse, spreads = {}, {}
    assets = _alle_assets()
    crypto_syms = [s for s, c in assets.items() if c["is_crypto"]]
    stock_syms = [s for s, c in assets.items() if not c["is_crypto"]]

    if ALPACA_KEY and ALPACA_SECRET:
        headers = _alpaca_headers()
        t0 = time.perf_counter()
        if crypto_syms:
            try:
                daten = _http_json(
                    f"https://data.alpaca.markets/v1beta3/crypto/us/latest/trades?symbols={','.join(crypto_syms)}",
                    headers=headers, timeout=3.5
                ).get("trades", {})
                for sym, info in daten.items():
                    kurse[sym], spreads[sym] = float(info["p"]), 0.02
            except Exception:
                pass
        if stock_syms:
            try:
                snap = _http_json(
                    f"https://data.alpaca.markets/v2/stocks/snapshots?symbols={','.join(stock_syms)}&feed=sip",
                    headers=headers, timeout=4.0
                )
                _API_LATENCY_MS = int((time.perf_counter() - t0) * 1000)
                for sym in stock_syms:
                    item = snap.get(sym) or {}
                    q, tr = item.get("latestQuote") or {}, item.get("latestTrade") or {}
                    bid, ask, last_p = float(q.get("bp", 0.0) or 0.0), float(q.get("ap", 0.0) or 0.0), float(tr.get("p", 0.0) or 0.0)
                    if bid > 0 and ask > 0:
                        sp = ((ask - bid) / bid) * 100.0
                        spreads[sym] = round(sp, 3)
                        if not us_hauptboerse and sp < 2.0:
                            kurse[sym] = round((bid + ask) / 2.0, 2)
                    if sym not in kurse and last_p > 0:
                        kurse[sym] = last_p
            except Exception:
                pass

    if not all(k in kurse for k in crypto_syms):
        try:
            res = _http_json("https://api.kraken.com/0/public/Ticker?pair=XBTUSD,ETHUSD", timeout=3.5).get("result", {})
            for kp, sym in [("XXBTZUSD", "BTC/USD"), ("XETHZUSD", "ETH/USD")]:
                if sym not in kurse and kp in res:
                    kurse[sym], spreads[sym] = float(res[kp]["c"][0]), 0.02
        except Exception:
            pass
    return kurse, spreads


def hole_alpaca_live_positionen_und_orders(telemetrie: dict) -> tuple[list[dict], list[dict], str]:
    positionen, open_orders, quelle = telemetrie.get("broker_positionen", []), [], "Cloud-Telemetrie"
    if ALPACA_KEY and ALPACA_SECRET:
        headers = _alpaca_headers()
        try:
            raw_pos = _http_json("https://paper-api.alpaca.markets/v2/positions", headers=headers, timeout=4.0)
            if isinstance(raw_pos, list):
                positionen = [{
                    "symbol": p.get("symbol", ""), "side": p.get("side", "long"), "qty": float(p.get("qty", 0.0)),
                    "avg_entry": round(float(p.get("avg_entry_price", 0.0)), 2), "current_price": round(float(p.get("current_price", 0.0)), 2),
                    "market_value": round(float(p.get("market_value", 0.0)), 2), "unrealized_pl": round(float(p.get("unrealized_pl", 0.0)), 2),
                    "unrealized_plpc": round(float(p.get("unrealized_plpc", 0.0)) * 100.0, 2),
                } for p in raw_pos]
                quelle = "Alpaca Live"
        except Exception:
            pass
        try:
            raw_ord = _http_json("https://paper-api.alpaca.markets/v2/orders?status=open&nested=true&limit=100", headers=headers, timeout=4.0)
            if isinstance(raw_ord, list):
                for o in raw_ord:
                    legs = [{
                        "id": lg.get("id", ""), "type": lg.get("type", ""), "side": lg.get("side", ""),
                        "stop_price": float(lg["stop_price"]) if lg.get("stop_price") else None,
                        "limit_price": float(lg["limit_price"]) if lg.get("limit_price") else None,
                    } for lg in (o.get("legs") or [])]
                    open_orders.append({
                        "id": o.get("id", ""), "symbol": o.get("symbol", ""), "side": o.get("side", ""),
                        "qty": float(o.get("qty", 0.0) or 0.0), "type": o.get("type", ""),
                        "stop_price": float(o["stop_price"]) if o.get("stop_price") else None,
                        "limit_price": float(o["limit_price"]) if o.get("limit_price") else None,
                        "client_order_id": o.get("client_order_id", ""), "legs": legs,
                    })
        except Exception:
            pass
    return positionen, open_orders, quelle


def hole_slow_feeds() -> dict:
    if _SLOW_CACHE["ts"] > 0 and (time.time() - _SLOW_CACHE["ts"] < 45.0):
        return _SLOW_CACHE
    news_liste, eq_hist, eq_quelle, derivs = list(_SLOW_CACHE["news"]), list(_SLOW_CACHE["equity_hist"]), _SLOW_CACHE["equity_quelle"], dict(_SLOW_CACHE["crypto_derivs"])

    if ALPACA_KEY and ALPACA_SECRET:
        headers = _alpaca_headers()
        try:
            items = (_http_json("https://data.alpaca.markets/v1beta1/news?symbols=QQQ,DIA,IBIT,GLD,NVDA,BTCUSD&limit=15", headers=headers, timeout=4.5)).get("news") or []
            news_liste = []
            for it in items:
                try:
                    t_de = pd.to_datetime(str(it.get("created_at", "")), utc=True).tz_convert("Europe/Berlin").strftime("%d.%m %H:%M")
                except Exception:
                    t_de = str(it.get("created_at", ""))[:16]
                news_liste.append({
                    "zeit": t_de,
                    "syms": ", ".join((it.get("symbols") or [])[:3]),
                    "headline": str(it.get("headline", "")),
                    "url": str(it.get("url", "")),
                })
        except Exception:
            pass
        try:
            ph = _http_json("https://paper-api.alpaca.markets/v2/account/portfolio/history?period=1M&timeframe=1D", headers=headers, timeout=4.5)
            eqs = [round(float(v), 2) for v in (ph.get("equity") or []) if v is not None and float(v) > 0]
            if len(eqs) >= 2:
                eq_hist, eq_quelle = eqs, "Alpaca 1M Live"
        except Exception:
            pass

    for sym, pair in [("BTC/USD", "BTCUSDT"), ("ETH/USD", "ETHUSDT")]:
        info = derivs.get(sym, {"funding_pct": 0.0, "oi_usd": 0.0, "basis_pct": 0.0, "l2_imb_pct": 50.0, "bids": [], "asks": [], "quelle": "Offline"})
        try:
            prem = _http_json(f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={pair}", timeout=3.0)
            oi_res = _http_json(f"https://fapi.binance.com/fapi/v1/openInterest?symbol={pair}", timeout=3.0)
            depth = _http_json(f"https://api.binance.com/api/v3/depth?symbol={pair}&limit=20", timeout=3.0)
            mark_p, index_p = float(prem.get("markPrice", 0.0) or 0.0), float(prem.get("indexPrice", 0.0) or 0.0)
            bids = [(float(p), float(q)) for p, q in (depth.get("bids") or [])]
            asks = [(float(p), float(q)) for p, q in (depth.get("asks") or [])]
            b_vol, a_vol = sum(q for _, q in bids), sum(q for _, q in asks)
            info = {
                "funding_pct": round(float(prem.get("lastFundingRate", 0.0) or 0.0) * 100.0, 4),
                "oi_usd": round(float(oi_res.get("openInterest", 0.0) or 0.0) * mark_p, 0),
                "basis_pct": round(((mark_p - index_p) / index_p) * 100.0, 3) if index_p > 0 else 0.0,
                "l2_imb_pct": round((b_vol / max(1e-9, b_vol + a_vol)) * 100.0, 1),
                "bids": [[round(p, 2), round(q, 3)] for p, q in bids[:5]],
                "asks": [[round(p, 2), round(q, 3)] for p, q in asks[:5]],
                "quelle": "Binance L2+Perp",
            }
        except Exception:
            pass
        derivs[sym] = info

    _SLOW_CACHE.update({"ts": time.time(), "news": news_liste, "equity_hist": eq_hist, "equity_quelle": eq_quelle, "crypto_derivs": derivs})
    return _SLOW_CACHE


def _konvertiere_zu_berlin_naiv(index: pd.DatetimeIndex, is_crypto: bool) -> pd.DatetimeIndex:
    if index.tz is None:
        index = index.tz_localize("UTC" if is_crypto else "America/New_York")
    return index.tz_convert("Europe/Berlin").tz_localize(None)


def _parse_trade_ts_berlin(ts_str: str, is_crypto: bool) -> pd.Timestamp | None:
    if not ts_str or str(ts_str) == "nan":
        return None
    ts = pd.to_datetime(str(ts_str), errors="coerce")
    if pd.isna(ts):
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC" if is_crypto else "America/New_York")
    return ts.tz_convert("Europe/Berlin").tz_localize(None)


def _baue_kerzen_liste(df_bars: pd.DataFrame, count: int = 160) -> list[dict]:
    sub = df_bars.tail(count).copy()
    close = df_bars["Close"]
    sub["e9"] = ema(close, 9).tail(count)
    sub["e21"] = ema(close, 21).tail(count)
    span = (sub["High"] - sub["Low"]).replace(0, np.nan)
    if "Delta" not in sub.columns:
        sub["Delta"] = (2.0 * ((sub["Close"] - sub["Low"]) / span).fillna(0.5) - 1.0) * sub["Volume"]
    cvd, liste = 0.0, []
    for idx, r in sub.iterrows():
        dv = float(r["Delta"])
        cvd += dv
        ts_ms = int(idx.tz_localize("Europe/Berlin", ambiguous="NaT", nonexistent="shift_forward").timestamp() * 1000) if pd.notna(idx) else 0
        liste.append({
            "ts_iso": idx.strftime("%Y-%m-%d %H:%M:%S"),
            "ts_ms": ts_ms,
            "t": idx.strftime("%d.%m %H:%M"),
            "o": round(float(r["Open"]), 2),
            "h": round(float(r["High"]), 2),
            "l": round(float(r["Low"]), 2),
            "c": round(float(r["Close"]), 2),
            "d": round(dv, 1),
            "cvd": round(cvd, 1),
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
        best_idx, best_diff = -1, pd.Timedelta(minutes=max_diff_minuten + 1)
        for i, bt in enumerate(bar_times):
            diff = abs(bt - ev_ts)
            if diff <= best_diff:
                best_diff, best_idx = diff, i
        if best_idx >= 0:
            kerzen[best_idx]["markers"].append({"typ": ev["typ"], "preis": ev["preis"], "label": ev["label"]})


def _lade_makro_regime() -> dict:
    def _last_sma(sym: str, n: int = 50):
        try:
            s = yf.Ticker(sym).history(period="90d", interval="1d")["Close"].dropna()
            if len(s) == 0:
                return 0.0, 0.0, 0.0
            last = float(s.iloc[-1])
            ma = float(s.rolling(n).mean().iloc[-1]) if len(s) >= n else last
            chg = ((last / float(s.iloc[-2])) - 1) * 100.0 if len(s) >= 2 else 0.0
            return round(last, 2), round(ma, 2), round(chg, 2)
        except Exception:
            return 0.0, 0.0, 0.0

    dxy_k, dxy_ma, dxy_chg = _last_sma("DX-Y.NYB", 50)
    vix_k, vix_ma, vix_chg = _last_sma("^VIX", 20)
    tnx_k, _, tnx_chg = _last_sma("^TNX", 20)
    us10y = round(tnx_k / 10.0, 2) if tnx_k > 15.0 else tnx_k
    fng_val, fng_lbl = 50, "Neutral"
    try:
        d0 = (_http_json("https://api.alternative.me/fng/?limit=1", timeout=3.0).get("data") or [{}])[0]
        fng_val, fng_lbl = int(d0.get("value", 50)), str(d0.get("value_classification", "Neutral"))
    except Exception:
        pass
    return {
        "dxy": {"kurs": dxy_k or 100.0, "sma50": dxy_ma or 100.0, "chg_1d": dxy_chg, "makro_ok": dxy_k < dxy_ma},
        "vix": {"kurs": vix_k, "sma20": vix_ma, "chg_1d": vix_chg, "regime": "RUHIG" if vix_k < 18 else ("ERHÖHT" if vix_k < 25 else "PANIK")},
        "us10y": {"kurs": us10y, "chg_1d": tnx_chg},
        "fng": {"value": fng_val, "label": fng_lbl},
    }


def _lade_asset_historie(sym: str, cfg: dict) -> tuple[str, dict | None]:
    try:
        ticker = yf.Ticker(cfg["yf_ticker"])
        use_prepost = not cfg["is_crypto"]
        df_1h = ticker.history(period="90d", interval="1h", prepost=use_prepost).dropna()
        if df_1h.empty:
            return sym, None
        df_1h.index = _konvertiere_zu_berlin_naiv(df_1h.index, cfg["is_crypto"])

        df_5m = hole_alpaca_5m_bars(sym) if not cfg["is_crypto"] else pd.DataFrame()
        if df_5m.empty:
            df_5m = ticker.history(period="5d", interval="5m", prepost=use_prepost).dropna()
            if not df_5m.empty:
                df_5m.index = _konvertiere_zu_berlin_naiv(df_5m.index, cfg["is_crypto"])

        df_15m = ticker.history(period="5d", interval="15m", prepost=use_prepost).dropna()
        if df_15m.empty:
            df_15m = df_1h.copy()
        else:
            df_15m.index = _konvertiere_zu_berlin_naiv(df_15m.index, cfg["is_crypto"])
        if df_5m.empty:
            df_5m = df_15m.copy()

        if not cfg["is_crypto"]:
            erkenne_us_block_prints(sym, df_5m)

        orb_box, session_vwap = berechne_orb_box_und_vwap(df_5m, cfg["is_crypto"])
        df_4h = generiere_pa_vp_signale(df_1h)
        close = df_4h["Close"]
        daily_close = df_1h["Close"].resample("1D").last().dropna()
        daily_ema21 = float(ema(daily_close, 21).iloc[-1]) if len(daily_close) >= 21 else float(ema(close, 21).iloc[-1])
        q_daily = berechne_quant_daily_basis(cfg["yf_ticker"], float(close.iloc[-1]))

        return sym, {
            "df_1h": df_1h, "df_4h": df_4h, "e9": ema(close, 9), "e21": ema(close, 21), "s100": sma(close, 100),
            "r14": rsi(close, 14), "bb_l": bollinger_lower(close, 20, 1.5), "daily_ema21": round(daily_ema21, 2),
            "q_daily": q_daily, "orb_box": orb_box, "vwap": session_vwap,
            "kerzen_5m": _baue_kerzen_liste(df_5m, 160), "kerzen_15m": _baue_kerzen_liste(df_15m, 160),
            "kerzen_1h": _baue_kerzen_liste(df_1h, 160), "kerzen_4h": _baue_kerzen_liste(df_4h, 160),
        }
    except Exception:
        return sym, None


def hole_historische_basis() -> tuple[dict, dict]:
    with _CACHE_LOCK:
        if _HIST_CACHE["bars"] and (time.time() - _HIST_CACHE["ts"] < 60.0):
            return _HIST_CACHE["makro"], _HIST_CACHE["bars"]

    makro = _lade_makro_regime()
    assets = _alle_assets()
    bars_map = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for fut in [ex.submit(_lade_asset_historie, sym, cfg) for sym, cfg in assets.items()]:
            sym, res = fut.result()
            if res is not None:
                bars_map[sym] = res

    with _CACHE_LOCK:
        if bars_map:
            _HIST_CACHE.update({"ts": time.time(), "makro": makro, "bars": bars_map})
        return _HIST_CACHE["makro"] or makro, _HIST_CACHE["bars"]


def lade_symbol_dynamisch(sym: str) -> tuple[bool, str]:
    sym = sym.strip().upper()
    if not re.match(r"^[A-Z0-9./-]{1,10}$", sym):
        return False, "Ungültiges Ticker-Format"
    if sym in _alle_assets():
        return True, f"{sym} bereits geladen"
    cfg = {"yf_ticker": sym, "dxy_filter": False, "is_crypto": False, "sektor": "ORB15 • ON-DEMAND"}
    _, res = _lade_asset_historie(sym, cfg)
    if res is None:
        return False, f"Konnte keine Daten für {sym} laden"
    with _DYN_LOCK:
        _DYNAMIC_ASSETS[sym] = cfg
    with _CACHE_LOCK:
        _HIST_CACHE["bars"][sym] = res
    _aktualisiere_live_snapshot()
    return True, f"{sym} live geladen"


def lade_orb15_state(telemetrie: dict) -> dict:
    if isinstance(telemetrie.get("orb15_state"), dict) and telemetrie["orb15_state"]:
        return telemetrie["orb15_state"]
    if os.path.exists(ORB_STATE_DATEI):
        try:
            with open(ORB_STATE_DATEI, "r", encoding="utf-8") as f:
                d = json.load(f)
                if isinstance(d, dict):
                    return d
        except Exception:
            pass
    return {}


def berechne_journal_stats(rows_all: list[dict], broker_pos: list[dict], orb_gesch: set[str]) -> dict:
    def _agg(rows):
        pnls = [float(r.get("Gewinn_USD", 0.0)) for r in rows]
        wins, losses = [x for x in pnls if x > 0], [x for x in pnls if x < 0]
        gp, gl = sum(wins), abs(sum(losses))
        return {
            "n": len(pnls),
            "pf": round(gp / gl, 2) if gl > 0 else (9.99 if gp > 0 else 0.0),
            "wr": round((len(wins) / len(pnls)) * 100.0, 1) if pnls else 0.0,
            "exp": round(sum(pnls) / len(pnls), 2) if pnls else 0.0,
            "avg_w": round(sum(wins) / len(wins), 2) if wins else 0.0,
            "avg_l": round(sum(losses) / len(losses), 2) if losses else 0.0,
            "sum": round(sum(pnls), 2),
        }

    ges = _agg(rows_all)
    gruppen: dict[str, list] = {}
    v8_real, orb_real = 0.0, 0.0
    for r in rows_all:
        sf = str(r.get("Strategie", "V8"))
        k = sf.split(" | ")[1] if " | " in sf else sf
        gruppen.setdefault(k, []).append(r)
        if "ORB" in sf.upper():
            orb_real += float(r.get("Gewinn_USD", 0.0))
        else:
            v8_real += float(r.get("Gewinn_USD", 0.0))

    v8_open = sum(float(p.get("unrealized_pl", 0.0)) for p in broker_pos if p.get("symbol") not in orb_gesch)
    orb_open = sum(float(p.get("unrealized_pl", 0.0)) for p in broker_pos if p.get("symbol") in orb_gesch)
    by_strat = [dict(_agg(lst), name=k) for k, lst in sorted(gruppen.items())]

    return {
        "total": ges["n"], "pf": ges["pf"], "wr": ges["wr"], "exp": ges["exp"],
        "avg_w": ges["avg_w"], "avg_l": ges["avg_l"], "sum": ges["sum"],
        "v8_pnl": round(v8_real + v8_open, 2), "orb_pnl": round(orb_real + orb_open, 2),
        "by_strat": by_strat,
    }


def lade_terminal_daten() -> dict:
    sync_git_im_hintergrund()
    jetzt_de = datetime.now(ZoneInfo("Europe/Berlin"))
    _, us_hauptboerse, session_name = aktuelle_us_session()
    makro_info, bars_map = hole_historische_basis()
    dxy_info = makro_info["dxy"]
    slow_feeds = hole_slow_feeds()
    live_kurse, live_spreads = hole_live_kurse_und_spreads(us_hauptboerse)

    pruefe_preis_alarme(live_kurse)
    alerts_all = lade_alerts()

    konto = {"startkapital": 100_000.0, "cash_pool": 100_000.0, "peak_equity": 100_000.0, "buckets": {}}
    if os.path.exists(KONTO_DATEI):
        try:
            with open(KONTO_DATEI, "r", encoding="utf-8") as f:
                konto = json.load(f)
        except Exception:
            pass

    telemetrie, tel_age_min = {}, 999
    if os.path.exists(TELEMETRIE_DATEI):
        try:
            tel_age_min = int((time.time() - os.path.getmtime(TELEMETRIE_DATEI)) / 60.0)
            with open(TELEMETRIE_DATEI, "r", encoding="utf-8") as f:
                telemetrie = json.load(f)
        except Exception:
            pass

    orb15_allocation = float(telemetrie.get("orb15_allocation", 0.20))
    orb15_state = lade_orb15_state(telemetrie)
    orb_geschuetzt = set(telemetrie.get("orb_geschuetzte_symbole", []))
    orb_orders_by_sym = {
        str(o.get("symbol", "")): o
        for o in (orb15_state.get("orders") or [])
        if isinstance(o, dict) and o.get("symbol")
    }

    broker_positionen, broker_open_orders, _ = hole_alpaca_live_positionen_und_orders(telemetrie)
    broker_price_map = {}
    for p in broker_positionen:
        s_raw, cp = str(p.get("symbol", "")), float(p.get("current_price", 0.0))
        if s_raw and cp > 0:
            broker_price_map[s_raw] = cp
            if s_raw.endswith("USD") and "/" not in s_raw and len(s_raw) > 3:
                broker_price_map[f"{s_raw[:-3]}/USD"] = cp

    open_orders_by_sym: dict[str, list[dict]] = {}
    for o in broker_open_orders:
        open_orders_by_sym.setdefault(o["symbol"], []).append(o)

    journal_rows_all, journal_rows = [], []
    if os.path.exists(JOURNAL_DATEI):
        try:
            df_j = pd.read_csv(JOURNAL_DATEI)
            if not df_j.empty:
                journal_rows_all = df_j.to_dict(orient="records")
                journal_rows = df_j.tail(50).iloc[::-1].to_dict(orient="records")
        except Exception:
            pass

    journal_stats = berechne_journal_stats(journal_rows_all, broker_positionen, orb_geschuetzt)

    ereignisse = []
    with _ALERTS_LOCK:
        ereignisse.extend(_CUSTOM_EVENTS[:12])

    if orb15_state.get("last_scan_date"):
        ereignisse.append({
            "zeit": str(orb15_state.get("last_scan_ny", ""))[-8:] or "09:45:00",
            "typ": "ORB15",
            "text": f"ORB15 Scan ({orb15_state.get('last_scan_date')}): {orb15_state.get('last_placed', 0)}/{orb15_state.get('qualified_count', 0)} Orders",
        })
    if orb15_state.get("last_cancel_date") and orb15_state.get("cancelled_symbols"):
        ereignisse.append({"zeit": "18:00:00", "typ": "ORB15", "text": f"ORB15 12:00 Storno: {', '.join(orb15_state['cancelled_symbols'])}"})
    if orb15_state.get("last_eod_date") and orb15_state.get("eod_closed"):
        ereignisse.append({"zeit": "21:50:00", "typ": "ORB15", "text": f"ORB15 EOD: {', '.join(orb15_state['eod_closed'])}"})

    journal_tabelle = []
    for row in journal_rows[:25]:
        pnl_v, grund_txt = float(row.get("Gewinn_USD", 0.0)), str(row.get("Grund", ""))
        tag = "TP" if "Teilgewinn" in grund_txt else ("PROFIT" if pnl_v >= 0 else "STOP")
        strat_full, sym_row, exit_t = str(row.get("Strategie", "")), str(row.get("Symbol", "")), str(row.get("Ausstieg_Zeit", ""))
        journal_tabelle.append({
            "zeit": exit_t[5:16] if len(exit_t) >= 16 else exit_t,
            "symbol": sym_row,
            "ausstieg": round(float(row.get("Ausstieg_Kurs", 0.0)), 2),
            "grund": grund_txt,
            "pnl_usd": round(pnl_v, 2),
            "tag": tag,
        })
        ereignisse.append({
            "zeit": exit_t[-8:] if len(exit_t) >= 8 else exit_t,
            "typ": tag,
            "text": f"{strat_full} • Exit {row.get('Ausstieg_Kurs')} $ ({pnl_v:+.2f} $)",
        })

    buckets = konto.get("buckets", {})
    aktive_bot_positionen, investiert_wert_gesamt, offene_slot_keys = [], 0.0, set()
    for b_key, b_val in buckets.items():
        pos = b_val.get("position")
        if pos is None:
            continue
        offene_slot_keys.add(b_key)
        sym_b = b_key.split(" | ")[0]
        kurs_b = broker_price_map.get(sym_b) or broker_price_map.get(sym_b.replace("/", "")) or live_kurse.get(sym_b) or float(pos.get("entry_price", 0.0))
        units_b, inv_b = float(pos.get("units", 0.0)), float(pos.get("investiert_usd", 0.0))
        pos_w = units_b * kurs_b
        investiert_wert_gesamt += pos_w
        aktive_bot_positionen.append({
            "slot": b_key, "symbol": sym_b, "strategie": b_key.split(" | ")[1] if " | " in b_key else "V8",
            "units": units_b, "entry": round(float(pos.get("entry_price", 0.0)), 2), "live": round(kurs_b, 2),
            "sl": round(float(pos.get("cat_stop", pos.get("trailing_sl", 0.0))), 2), "tage": int(pos.get("tage_gehalten", 0)),
            "pnl": round(pos_w - inv_b, 2), "in_charts": sym_b in bars_map, "orb_geschuetzt": sym_b in orb_geschuetzt,
        })

    start_kap = float(konto.get("startkapital", 100_000.0))
    gesamt_cash = round(float(konto.get("cash_pool", start_kap)), 2) if "cash_pool" in konto else round(sum(float(b.get("cash", 0.0)) for b in buckets.values()), 2)
    broker_eq_tel = float(telemetrie.get("broker_equity", 0.0))
    gesamt_wert = round(broker_eq_tel if broker_eq_tel > 0 else (gesamt_cash + investiert_wert_gesamt), 2) or start_kap
    peak_eq = max(float(konto.get("peak_equity", start_kap)), gesamt_wert, start_kap)
    drawdown_pct = round(((gesamt_wert - peak_eq) / max(1.0, peak_eq)) * 100.0, 2)
    gesamt_pnl = round(gesamt_wert - start_kap, 2)
    gesamt_pct = round((gesamt_pnl / start_kap) * 100.0, 2) if start_kap > 0 else 0.0
    max_hebel = float(telemetrie.get("max_overnight_hebel", MAX_OVERNIGHT_HEBEL))
    aktueller_hebel = round(investiert_wert_gesamt / max(1.0, gesamt_wert), 2)
    margin_genutzt = round(max(0.0, -float(telemetrie.get("broker_cash", gesamt_cash))), 2)
    hebel_auslastung_pct = round(min(100.0, (aktueller_hebel / max(0.1, max_hebel)) * 100.0), 1)
    orb15_topf_usd = round(gesamt_wert * orb15_allocation, 2)
    cluster_risiko = berechne_cluster_risiko(aktive_bot_positionen, gesamt_wert, orb15_allocation, max_hebel)

    v3_radar = []
    for slot_key, s_info in telemetrie.get("signale", {}).items():
        sym_r = str(s_info.get("symbol", slot_key.split(" | ")[0]))
        strat_r = slot_key.split(" | ")[1] if " | " in slot_key else "V8"
        info_txt = str(s_info.get("info", ""))
        if slot_key in offene_slot_keys:
            prio, badge, cls = 0, "LONG", "pill-ok"
        elif bool(s_info.get("kauf", False)):
            prio, badge, cls = 1, "SIGNAL!", "pill-gold"
        elif ("Trend OK" in info_txt) or ("AKTIV" in info_txt):
            prio, badge, cls = 2, "TREND", "pill-info"
        else:
            prio, badge, cls = 3, "FILTER", "mut"
        v3_radar.append({
            "slot": slot_key, "symbol": sym_r, "strategie": strat_r, "badge": badge, "cls": cls,
            "info": info_txt.replace("SIGNAL AKTIV! ", "").replace("Trend OK (>SMA200) | ", "").replace("Trend OK | ", ""),
            "full_info": info_txt, "in_charts": sym_r in bars_map, "prio": prio,
        })
    v3_radar.sort(key=lambda x: (x["prio"], x["symbol"], x["strategie"]))

    maerkte_payload = {}
    for sym, cfg in _alle_assets().items():
        if sym not in bars_map:
            continue
        b_data = bars_map[sym]
        df_1h, df_4h = b_data["df_1h"], b_data["df_4h"]
        close = df_4h["Close"]
        kurs = live_kurse.get(sym, float(close.iloc[-1]))
        spread_pct = live_spreads.get(sym, 0.05)
        spread_ok = True if (cfg["is_crypto"] or us_hauptboerse) else (spread_pct <= MAX_OVERNIGHT_SPREAD_PCT)
        daily_ema21 = float((telemetrie.get("maerkte", {}).get(sym, {})).get("daily_ema21", b_data["daily_ema21"]))
        daily_trend_ok = kurs > daily_ema21
        qd = b_data["q_daily"]
        dist_high20_pct = round(((kurs - float(qd["high20_prev"])) / max(1e-9, float(qd["high20_prev"]))) * 100.0, 2)
        trend_d_ok = bool((kurs > qd["sma200_d"]) and (qd["sma50_d"] > qd["sma200_d"]))

        poc = float(df_4h["POC"].iloc[-1]) if pd.notna(df_4h["POC"].iloc[-1]) else kurs
        val = float(df_4h["VAL"].iloc[-1]) if pd.notna(df_4h["VAL"].iloc[-1]) else kurs * 0.98
        vah = float(df_4h["VAH"].iloc[-1]) if pd.notna(df_4h["VAH"].iloc[-1]) else kurs * 1.02
        delta = float(df_4h["Delta"].iloc[-1]) if pd.notna(df_4h["Delta"].iloc[-1]) else 0.0
        rel_vol = float(df_4h["Rel_Vol"].iloc[-1]) if pd.notna(df_4h["Rel_Vol"].iloc[-1]) else 1.0
        fp = berechne_footprint_und_waende(df_1h, df_4h, kurs)

        marker_events = []
        for row in journal_rows:
            if str(row.get("Symbol", "")) != sym:
                continue
            e_ts = _parse_trade_ts_berlin(str(row.get("Einstieg_Zeit", "")), cfg["is_crypto"])
            a_ts = _parse_trade_ts_berlin(str(row.get("Ausstieg_Zeit", "")), cfg["is_crypto"])
            if e_ts is not None:
                marker_events.append({"ts": e_ts, "typ": "BUY", "preis": round(float(row.get("Einstieg_Kurs", 0.0)), 2), "label": f"BUY {float(row.get('Einstieg_Kurs', 0.0)):.2f}"})
            if a_ts is not None:
                mt = "TP" if "Teilgewinn" in str(row.get("Grund", "")) else "SELL"
                marker_events.append({"ts": a_ts, "typ": mt, "preis": round(float(row.get("Ausstieg_Kurs", 0.0)), 2), "label": f"{mt} {float(row.get('Ausstieg_Kurs', 0.0)):.2f}"})

        aktive_pos, avg_entry, min_sl = 0, None, None
        for b_key, b_val in buckets.items():
            if b_key.startswith(f"{sym} | ") and b_val.get("position") is not None:
                pos = b_val["position"]
                aktive_pos += 1
                avg_entry = float(pos["entry_price"])
                min_sl = float(pos.get("cat_stop", pos.get("trailing_sl", avg_entry * 0.94)))
                ots = _parse_trade_ts_berlin(str(pos.get("entry_time", "")), cfg["is_crypto"])
                if ots is not None:
                    marker_events.append({"ts": ots, "typ": "BUY", "preis": round(avg_entry, 2), "label": f"LONG {avg_entry:.2f}"})

        tf_kerzen = {}
        for tf_k, src_l, mm in [("5m", b_data["kerzen_5m"], 5), ("15m", b_data["kerzen_15m"], 15), ("1h", b_data["kerzen_1h"], 60), ("4h", b_data["kerzen_4h"], 240)]:
            klon = [dict(it, markers=[]) for it in src_l]
            if klon:
                klon[-1]["c"] = round(kurs, 2)
                klon[-1]["h"] = round(max(klon[-1]["h"], kurs), 2)
                klon[-1]["l"] = round(min(klon[-1]["l"], kurs), 2)
            _hefte_trade_marker_an(klon, marker_events, mm)
            tf_kerzen[tf_k] = klon

        chg_1h = ((kurs / float(df_1h["Close"].iloc[-2])) - 1) * 100 if len(df_1h) >= 2 else 0.0
        chg_4h = ((kurs / float(close.iloc[-2])) - 1) * 100 if len(close) >= 2 else 0.0
        chg_24h = ((kurs / float(close.iloc[-7])) - 1) * 100 if len(close) >= 7 else 0.0
        treiber_score = (
            (30 if kurs > float(b_data["s100"].iloc[-1]) else 0)
            + (20 if daily_trend_ok else 0)
            + (20 if float(b_data["e9"].iloc[-1]) > float(b_data["e21"].iloc[-1]) else 0)
            + (15 if kurs > poc else 0)
            + (15 if delta > 0 else 0)
        )

        orb_ord = orb_orders_by_sym.get(sym)
        if aktive_pos > 0:
            signal_status, diagnose = "QUANT v8 LONG", f"Verwaltet (Cat-SL {min_sl:,.2f} $ | Einstieg {avg_entry:,.2f} $)."
        elif orb_ord is not None or sym in orb_geschuetzt:
            signal_status = "ORB15 AKTIV"
            diagnose = f"ORB15 {orb_ord['side']} Entry {orb_ord['entry']} | SL {orb_ord['sl']} | TP {orb_ord['tp']}" if orb_ord else "Durch ORB15-Satellit geschützt."
        elif kurs <= qd["sma200_d"]:
            signal_status, diagnose = "UNTER SMA200", f"Kurs unter SMA200 ({qd['sma200_d']:,.2f} $) – Filter aktiv."
        elif qd["rsi2"] < 15.0:
            signal_status, diagnose = "RSI(2) < 15!", f"RSI2_LONG scharf ({qd['rsi2']}) über SMA200."
        elif dist_high20_pct >= 0 and trend_d_ok:
            signal_status, diagnose = "20D-AUSBRUCH!", f"TREND_LONG Ausbruch (+{dist_high20_pct:.1f}% über 20d-High)."
        else:
            signal_status, diagnose = "BEREIT • SCAN", f"Über SMA200 ({qd['sma200_d']:,.2f} $) | RSI2 {qd['rsi2']} | Cat-SL -{qd['cat_sl_pct']:.1f}%."

        broker_key = sym.replace("/", "")
        maerkte_payload[sym] = {
            "symbol": sym, "sektor": cfg["sektor"], "is_crypto": cfg["is_crypto"], "kurs": round(kurs, 2),
            "spread_pct": spread_pct, "spread_ok": spread_ok, "poc": round(poc, 2), "val": round(val, 2), "vah": round(vah, 2),
            "vwap": b_data.get("vwap"), "orb_box": b_data.get("orb_box"), "pdh": qd.get("pdh"), "pdl": qd.get("pdl"),
            "delta": round(delta, 1), "rel_vol": round(rel_vol, 2), "ema9": round(float(b_data["e9"].iloc[-1]), 2), "ema21": round(float(b_data["e21"].iloc[-1]), 2),
            "daily_trend_ok": daily_trend_ok, "rsi": round(float(b_data["r14"].iloc[-1]), 1),
            "chg_1h": round(chg_1h, 2), "chg_4h": round(chg_4h, 2), "chg_24h": round(chg_24h, 2),
            "treiber_score": treiber_score, "absorption_pct": fp["absorption_pct"], "naechste_wid_pct": fp["naechste_wid_pct"],
            "signal_status": signal_status, "diagnose": diagnose, "kerzen_tf": tf_kerzen, "footprint": fp["bins"], "waende": fp["waende"],
            "aktive_pos": aktive_pos, "avg_entry": avg_entry, "min_sl": min_sl, "orb_order": orb_ord,
            "broker_orders": open_orders_by_sym.get(sym, []) + open_orders_by_sym.get(broker_key, []),
            "alerts": [a for a in alerts_all if a.get("symbol") == sym and not a.get("triggered")],
            "q2_rsi2": qd["rsi2"], "q2_sma200_d": qd["sma200_d"], "q2_dist_high20_pct": dist_high20_pct, "q2_cat_sl_pct": qd["cat_sl_pct"],
        }

    if len(slow_feeds["equity_hist"]) >= 2:
        equity_punkte, equity_quelle = slow_feeds["equity_hist"] + [round(gesamt_wert, 2)], slow_feeds["equity_quelle"]
    else:
        equity_punkte, laufend, equity_quelle = [start_kap], start_kap, "Journal"
        for r in reversed(journal_rows):
            laufend += float(r.get("Gewinn_USD", 0.0))
            equity_punkte.append(round(laufend, 2))
        equity_punkte.append(round(gesamt_wert, 2))

    with _ORB_SCAN_LOCK:
        orb_scan_copy = {"date": _ORB_SCAN_CACHE["date"], "status": _ORB_SCAN_CACHE["status"], "rows": list(_ORB_SCAN_CACHE["rows"])}
    with _BOT_LOCK:
        bot_console_copy = {"running": _BOT_RUNNER["running"], "cmd": _BOT_RUNNER["cmd"], "exit_code": _BOT_RUNNER["exit_code"], "lines": list(_BOT_RUNNER["lines"][-60:])}

    return _sanitize_for_json({
        "stand": jetzt_de.strftime("%d.%m.%Y %H:%M:%S"),
        "engine": telemetrie.get("engine", f"Quant v8 (80%) + ORB15 ({int(orb15_allocation * 100)}%)"),
        "kill_switch": bool(telemetrie.get("kill_switch", False)),
        "sync_status": _GIT_SYNC["status"],
        "api_latency_ms": _API_LATENCY_MS,
        "telemetry_age_min": tel_age_min,
        "cloud_stale": bool(us_hauptboerse and tel_age_min > 15),
        "us_hauptboerse": us_hauptboerse,
        "session_name": session_name,
        "drawdown_pct": drawdown_pct,
        "gesamt_wert": gesamt_wert,
        "gesamt_cash": gesamt_cash,
        "margin_genutzt": margin_genutzt,
        "aktueller_hebel": aktueller_hebel,
        "max_overnight_hebel": max_hebel,
        "hebel_auslastung_pct": hebel_auslastung_pct,
        "orb15_allocation": orb15_allocation,
        "orb15_topf_usd": orb15_topf_usd,
        "orb15_state": orb15_state,
        "orb15_scanner": orb_scan_copy,
        "orb_geschuetzte_symbole": sorted(orb_geschuetzt),
        "cluster_risiko": cluster_risiko,
        "gesamt_pnl": gesamt_pnl,
        "gesamt_pct": gesamt_pct,
        "broker_positionen": broker_positionen,
        "broker_open_orders": broker_open_orders,
        "broker_regt_bp": round(float(telemetrie.get("broker_regt_bp", 0.0)), 2),
        "v3_radar": v3_radar,
        "win_rate": journal_stats["wr"] if journal_stats["total"] > 0 else 64.5,
        "journal_stats": journal_stats,
        "dxy": dxy_info,
        "makro": makro_info,
        "crypto_derivs": slow_feeds["crypto_derivs"],
        "equity_punkte": equity_punkte,
        "equity_quelle": equity_quelle,
        "journal": journal_tabelle,
        "ereignisse": ereignisse[:35],
        "news": slow_feeds["news"],
        "alerts": [a for a in alerts_all if not a.get("triggered")],
        "alert_seq": _ALERT_SEQ,
        "bot_console": bot_console_copy,
        "maerkte": maerkte_payload,
    })


def _aktualisiere_live_snapshot():
    global _LIVE_SNAPSHOT_JSON
    raw = json.dumps(lade_terminal_daten(), allow_nan=False).encode("utf-8")
    with _LIVE_SNAPSHOT_LOCK:
        _LIVE_SNAPSHOT_JSON = raw


def _background_refresh_loop():
    while True:
        time.sleep(3.0)
        try:
            _aktualisiere_live_snapshot()
        except Exception as e:
            print(f"[Worker Hinweis] {e}")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<title>QUANT TERMINAL v8 ULTIMATE</title>
<style>
  :root { --bg:#040507; --panel:#0a0c10; --panel-alt:#f59e0b; --head-text:#060709; --head-tag:#181002; --border:#1e232d; --border-hi:#3b4252; --accent:#f59e0b; --accent-soft:rgba(245,158,11,0.16); --cyan:#38bdf8; --magenta:#e879f9; --gold:#fbbf24; --green:#10b981; --green-soft:rgba(16,185,129,0.16); --red:#f43f5e; --red-soft:rgba(244,63,94,0.16); --text:#e2e8f0; --muted:#8b95a5; --chart-bg:#030406; }
  body.theme-obsidian { --bg:#080c14; --panel:#0e1522; --panel-alt:#142034; --head-text:#f1f5f9; --head-tag:#38bdf8; --border:#1e293b; --border-hi:#334155; --accent:#38bdf8; --accent-soft:rgba(56,189,248,0.14); --chart-bg:#060a11; }
  body.theme-navy { --bg:#06101f; --panel:#0b192e; --panel-alt:#13294b; --head-text:#f8fafc; --head-tag:#f59e0b; --border:#1d3557; --border-hi:#2b4c7e; --accent:#f59e0b; --accent-soft:rgba(245,158,11,0.16); --green:#2dd4bf; --red:#fb7185; --chart-bg:#050d1a; }
  body.theme-violet { --bg:#090812; --panel:#110f21; --panel-alt:#1d1938; --head-text:#f5f3ff; --head-tag:#a78bfa; --border:#282347; --border-hi:#3e376b; --accent:#a78bfa; --accent-soft:rgba(167,139,250,0.16); --gold:#f472b6; --green:#34d399; --red:#fb7185; --chart-bg:#07060e; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font-family:'JetBrains Mono','Cascadia Code','Consolas',monospace; font-variant-numeric:tabular-nums; font-size:10.3px; line-height:1.3; overflow:hidden; }
  ::-webkit-scrollbar { width:4px; height:4px; }
  ::-webkit-scrollbar-thumb { background:var(--border-hi); border-radius:3px; }
  .topbar { display:flex; justify-content:space-between; align-items:center; background:var(--panel-alt); color:var(--head-text); border-bottom:1px solid var(--border-hi); padding:3px 10px; gap:8px; }
  .brand-wrap { display:flex; align-items:center; gap:7px; }
  .brand { font-weight:900; font-size:11.8px; letter-spacing:0.8px; display:flex; align-items:center; gap:5px; }
  @keyframes pulseDot { 0%,100%{opacity:1;transform:scale(1);} 50%{opacity:0.35;transform:scale(0.7);} }
  .brand-dot { width:7px; height:7px; border-radius:50%; background:#10b981; box-shadow:0 0 6px #10b981; animation:pulseDot 1.2s infinite; }
  .ticker-badge { background:rgba(0,0,0,0.28); color:var(--head-text); border:1px solid rgba(0,0,0,0.35); border-radius:3px; padding:1px 6px; font-weight:800; font-size:9.8px; }
  .price-box { background:rgba(0,0,0,0.78); padding:1px 7px; border-radius:3px; font-weight:800; font-size:10.8px; transition:background 0.25s; }
  .flash-up { background:rgba(16,185,129,0.58)!important; color:#fff!important; }
  .flash-dn { background:rgba(244,63,94,0.58)!important; color:#fff!important; }
  .clocks { font-size:9.2px; font-weight:700; opacity:0.92; }
  .right-controls { display:flex; align-items:center; gap:4px; }
  .ws-badge { background:#141a24; color:#94a3b8; border:1px solid var(--border-hi); border-radius:3px; padding:2px 5px; font-size:8.8px; font-weight:800; }
  .ws-badge.on { background:#05261b; color:#34d399; border-color:#10b981; }
  .theme-btn { background:rgba(0,0,0,0.78); color:var(--text); border:1px solid var(--border-hi); border-radius:3px; padding:2px 6px; cursor:pointer; font-family:inherit; font-size:9px; font-weight:700; }
  .theme-btn:hover { border-color:var(--accent); color:var(--accent); }
  .live-btn { background:#06281c; color:#34d399; border:1px solid #10b981; border-radius:3px; padding:2px 7px; font-weight:800; font-size:9px; cursor:pointer; font-family:inherit; }
  .live-btn.paused { background:#2c0912; color:#fb7185; border-color:#f43f5e; }
  .cmd-bar { display:flex; align-items:center; justify-content:space-between; gap:6px; background:#07090d; border-bottom:1px solid var(--border); padding:3px 10px; }
  .cmd-left { display:flex; align-items:center; gap:4px; }
  .cmd-input-wrap { display:flex; align-items:center; gap:5px; background:#0d1118; border:1px solid var(--border-hi); border-radius:3px; padding:1px 6px; width:260px; }
  .cmd-input-wrap:focus-within { border-color:var(--accent); }
  .cmd-prompt { color:var(--accent); font-weight:900; }
  .cmd-input { background:transparent; border:none; outline:none; color:var(--text); font-family:inherit; font-size:9.5px; width:100%; text-transform:uppercase; }
  .cmd-input::placeholder { color:#566070; text-transform:none; }
  .act-btn { background:#141a24; color:var(--gold); border:1px solid var(--border-hi); border-radius:3px; padding:2px 6px; cursor:pointer; font-family:inherit; font-size:8.8px; font-weight:800; }
  .act-btn:hover { border-color:var(--accent); background:var(--accent-soft); }
  .act-btn.primary { background:var(--accent); color:#050608; border-color:var(--accent); }
  .asset-tabs { display:flex; gap:3px; flex-wrap:wrap; align-items:center; }
  .tab-btn { background:#0f131b; color:var(--muted); border:1px solid var(--border); border-radius:3px; padding:2px 6px; cursor:pointer; font-family:inherit; font-size:9.5px; font-weight:700; }
  .tab-btn:hover { border-color:var(--accent); color:var(--text); }
  .tab-btn.active { background:var(--accent); color:#050608; border-color:var(--accent); }
  .tf-btn { background:rgba(0,0,0,0.45); color:var(--head-text); border:1px solid rgba(0,0,0,0.35); border-radius:3px; padding:1px 5px; cursor:pointer; font-family:inherit; font-size:8.8px; font-weight:800; margin-left:2px; }
  .tf-btn.active { background:#050608; color:var(--accent); border-color:#050608; }
  .session-bar { display:flex; align-items:center; gap:8px; padding:3px 10px; background:var(--panel); border-bottom:1px solid var(--border); font-size:9.2px; }
  .timeline-track { position:relative; flex:1; height:14px; background:var(--chart-bg); border:1px solid var(--border-hi); border-radius:3px; display:flex; overflow:hidden; }
  .sess-seg { display:flex; align-items:center; justify-content:center; font-size:8.3px; font-weight:700; color:var(--muted); border-right:1px solid rgba(255,255,255,0.08); }
  .sess-seg.active { background:var(--accent-soft); color:var(--accent); }
  .sess-needle { position:absolute; top:0; bottom:0; width:2px; background:var(--cyan); box-shadow:0 0 6px var(--cyan); }
  .kpi-strip { display:grid; grid-template-columns:repeat(5,1fr); gap:5px; padding:4px 8px 0 8px; }
  .kpi-card { background:var(--panel); border:1px solid var(--border); border-left:2px solid var(--accent); border-radius:4px; padding:3px 8px; display:flex; justify-content:space-between; align-items:center; }
  .kpi-lbl { color:var(--muted); font-size:8.5px; text-transform:uppercase; }
  .kpi-val { font-size:10.8px; font-weight:800; }
  .workspace { display:flex; flex-direction:column; gap:5px; padding:5px 8px 25px 8px; height:calc(100vh - 114px); }
  .main-area { display:grid; grid-template-columns:21.5% 38.5% 18.5% 21.5%; grid-template-rows:1fr 1fr; gap:5px; flex:1.98; min-height:0; }
  .bottom-area { display:grid; grid-template-columns:1.45fr 0.88fr 0.88fr 0.88fr 1.16fr; gap:5px; flex:1; min-height:0; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:4px; display:flex; flex-direction:column; overflow:hidden; min-height:0; }
  .p-head { background:var(--panel-alt); color:var(--head-text); border-bottom:1px solid rgba(0,0,0,0.3); font-weight:900; padding:2px 7px; display:flex; justify-content:space-between; align-items:center; font-size:9.2px; letter-spacing:0.3px; flex-shrink:0; }
  .p-tag { color:var(--head-tag); font-size:8.8px; font-weight:800; }
  .p-body { padding:5px 7px; overflow-y:auto; flex:1; min-height:0; }
  .chart-panel { grid-column:2; grid-row:1 / 3; }
  .quad-grid { display:none; grid-template-columns:1fr 1fr; grid-template-rows:1fr 1fr; gap:3px; width:100%; height:100%; }
  .quad-cell { position:relative; border:1px solid var(--border); border-radius:3px; overflow:hidden; cursor:pointer; background:var(--chart-bg); }
  .quad-cell:hover { border-color:var(--accent); }
  .pos { color:var(--green); } .neg { color:var(--red); } .acc { color:var(--cyan); } .gld { color:var(--gold); } .mag { color:var(--magenta); } .mut { color:var(--muted); }
  .pill-ok { background:var(--green-soft); color:var(--green); padding:1px 4px; border-radius:3px; font-weight:800; font-size:8.2px; }
  .pill-warn { background:var(--red-soft); color:var(--red); padding:1px 4px; border-radius:3px; font-weight:800; font-size:8.2px; }
  .pill-info { background:rgba(56,189,248,0.16); color:var(--cyan); padding:1px 4px; border-radius:3px; font-weight:800; font-size:8.2px; }
  .pill-gold { background:rgba(251,191,36,0.18); color:var(--gold); padding:1px 4px; border-radius:3px; font-weight:800; font-size:8.2px; }
  .pill-whale { background:rgba(232,121,249,0.22); color:var(--magenta); padding:1px 4px; border-radius:3px; font-weight:800; font-size:8.2px; }
  .x-btn { background:rgba(244,63,94,0.18); color:#fb7185; border:1px solid rgba(244,63,94,0.45); border-radius:2px; padding:0 4px; cursor:pointer; font-family:inherit; font-size:8.2px; font-weight:900; }
  .x-btn:hover { background:#f43f5e; color:#fff; }
  .bell-btn { background:rgba(56,189,248,0.15); color:var(--cyan); border:1px solid rgba(56,189,248,0.4); border-radius:2px; padding:0 3px; cursor:pointer; font-size:8px; margin-left:3px; }
  .bell-btn:hover { background:var(--cyan); color:#050608; }
  .sec-title { color:var(--accent); font-weight:800; font-size:8.5px; letter-spacing:0.4px; border-bottom:1px solid var(--border); padding-bottom:1px; margin:5px 0 3px 0; text-transform:uppercase; }
  .kv { display:flex; justify-content:space-between; align-items:center; margin-bottom:2px; }
  .bar-row { margin:3px 0; }
  .bar-label { display:flex; justify-content:space-between; font-size:8.8px; }
  .bar-bg { width:100%; height:5px; background:rgba(255,255,255,0.06); border-radius:2px; overflow:hidden; margin-top:1.5px; }
  .bar-fill { height:100%; border-radius:2px; transition:width 0.25s; }
  table { width:100%; border-collapse:collapse; font-size:9px; }
  th { text-align:left; color:var(--muted); font-weight:700; border-bottom:1px solid var(--border); padding-bottom:2px; font-size:8px; text-transform:uppercase; }
  td { padding:2px 2px 2px 0; border-bottom:1px solid rgba(255,255,255,0.04); }
  tr.clickable:hover { background:var(--accent-soft); cursor:pointer; }
  .fp-summary { display:flex; justify-content:space-between; background:#06080c; border:1px solid var(--border); border-radius:3px; padding:2px 5px; margin-bottom:3px; font-size:8.4px; font-weight:800; }
  .fp-balance { display:flex; width:100%; height:4px; border-radius:2px; overflow:hidden; margin-bottom:4px; background:var(--border); }
  .fp-row { display:grid; grid-template-columns:52px 1fr 1fr 44px; align-items:center; gap:3px; font-size:8.6px; margin-bottom:1.5px; padding:1px 3px; border-radius:2px; }
  .fp-row.poc-row { background:rgba(251,191,36,0.14); border:1px solid rgba(251,191,36,0.5); }
  .fp-row.live-row { background:rgba(56,189,248,0.12); border-left:2px solid var(--cyan); }
  .fp-sell-wrap { display:flex; justify-content:flex-end; background:rgba(244,63,94,0.08); height:9px; border-right:1px solid rgba(255,255,255,0.12); }
  .fp-buy-wrap { display:flex; justify-content:flex-start; background:rgba(16,185,129,0.08); height:9px; }
  .fp-sell { background:linear-gradient(90deg,rgba(244,63,94,0.45),#f43f5e); height:100%; }
  .fp-buy { background:linear-gradient(90deg,#10b981,rgba(16,185,129,0.45)); height:100%; }
  .fp-imb { color:#fde047!important; text-shadow:0 0 6px rgba(253,224,71,0.45); }
  .l2-grid { display:grid; grid-template-columns:1fr 1fr; gap:5px; margin-top:4px; }
  .l2-row { display:flex; justify-content:space-between; font-size:8.4px; padding:1px 3px; margin-bottom:1.5px; position:relative; overflow:hidden; }
  .l2-bar { position:absolute; top:0; bottom:0; opacity:0.22; pointer-events:none; }
  .whale-bar-box { background:#06080c; border:1px solid var(--border); border-radius:3px; padding:3px 5px; margin-bottom:4px; }
  .whale-controls { display:flex; justify-content:space-between; align-items:center; gap:3px; margin-bottom:3px; font-size:8px; }
  .w-btn { background:#141a24; color:var(--muted); border:1px solid var(--border); border-radius:2px; padding:0 4px; cursor:pointer; font-family:inherit; font-size:7.8px; font-weight:800; }
  .w-btn.active { background:var(--magenta); color:#050608; border-color:var(--magenta); }
  .focus-grid { display:grid; grid-template-columns:repeat(2,1fr); gap:4px; margin-bottom:5px; }
  .focus-card { background:#06080c; border:1px solid var(--border); border-radius:3px; padding:3px 5px; cursor:pointer; display:flex; justify-content:space-between; align-items:center; }
  .focus-card:hover { border-color:var(--accent); }
  .radar-filters { display:flex; gap:3px; }
  .rf-btn { background:rgba(0,0,0,0.35); color:var(--head-text); border:1px solid rgba(0,0,0,0.3); border-radius:2px; padding:0 4px; font-size:7.8px; font-weight:800; cursor:pointer; font-family:inherit; }
  .rf-btn.active { background:#050608; color:var(--accent); }
  .gauges { display:grid; grid-template-columns:repeat(3,1fr); gap:3px; text-align:center; }
  .log-item { border-bottom:1px solid rgba(255,255,255,0.05); padding:2px 0; font-size:8.7px; display:flex; justify-content:space-between; align-items:center; gap:4px; }
  .log-item.clickable:hover { background:rgba(232,121,249,0.10); cursor:pointer; }
  .bot-line { font-size:8.5px; color:#cbd5e1; white-space:pre-wrap; word-break:break-word; padding:1px 0; border-bottom:1px solid rgba(255,255,255,0.03); }
  .news-link { color:var(--text); text-decoration:none; } .news-link:hover { color:var(--accent); text-decoration:underline; }
  .chart-tooltip { position:absolute; top:5px; left:7px; background:rgba(5,7,10,0.92); border:1px solid var(--border-hi); border-radius:3px; padding:2px 7px; font-size:8.9px; color:var(--text); pointer-events:none; z-index:5; }
  .fkey-bar { position:fixed; bottom:0; left:0; right:0; background:#07090d; border-top:1px solid var(--border-hi); display:flex; justify-content:space-between; align-items:center; padding:2.5px 10px; font-size:8.8px; }
  .fkey { color:var(--muted); } .fkey span { background:var(--accent); color:#050608; border-radius:2px; font-weight:900; padding:0 4px; margin-right:3px; }
  .health-bad { color:#fb7185; font-weight:900; animation:pulseDot 1s infinite; }
  canvas { width:100%; height:100%; display:block; border-radius:2px; cursor:crosshair; }

  .modal-bg { display:none; position:fixed; inset:0; background:rgba(0,0,0,0.72); z-index:99; align-items:center; justify-content:center; }
  .modal-bg.open { display:flex; }
  .modal-box { background:var(--panel); border:1px solid var(--accent); border-radius:5px; width:360px; box-shadow:0 10px 30px rgba(0,0,0,0.65); overflow:hidden; }
  .modal-body { padding:10px 12px; display:flex; flex-direction:column; gap:7px; }
  .form-row { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
  .fld label { display:block; font-size:8.5px; color:var(--muted); margin-bottom:2px; text-transform:uppercase; }
  .fld input, .fld select { width:100%; background:#06080c; color:var(--text); border:1px solid var(--border-hi); border-radius:3px; padding:4px 6px; font-family:inherit; font-size:10px; font-weight:700; }
  .calc-box { background:#06080c; border:1px solid var(--border); border-radius:3px; padding:6px 8px; font-size:9.3px; }
  #err-banner { display:none; background:#7f1d1d; color:#fecaca; padding:4px 10px; font-weight:800; font-size:10px; border-bottom:1px solid #f43f5e; }
</style>
</head>
<body>

<div id="err-banner"></div>

<div class="topbar">
  <div class="brand-wrap">
    <div class="brand"><span class="brand-dot" id="live-dot"></span>QUANT TERMINAL v8 ULTIMATE</div>
    <span id="top-ticker" class="ticker-badge">BTC/USD</span>
    <span id="top-price" class="price-box pos">0.00 $</span>
  </div>
  <div class="clocks" id="world-clocks"></div>
  <div class="right-controls">
    <span id="ws-badge" class="ws-badge">WS: INIT</span>
    <button class="theme-btn" onclick="toggleSound()" id="sound-label">Ping: AUS</button>
    <button class="theme-btn" onclick="cycleTheme()" id="theme-label">Theme: Amber</button>
    <button class="live-btn" onclick="toggleLive()" id="live-pill">LIVE • 3s</button>
  </div>
</div>

<div class="cmd-bar">
  <div class="cmd-left">
    <div class="cmd-input-wrap">
      <span class="cmd-prompt">&gt;</span>
      <input id="cmd-input" class="cmd-input" type="text" placeholder="TSLA, ALERT QQQ 515, WHALE 250K, QUAD, UNPIN" autocomplete="off"/>
    </div>
    <button class="act-btn primary" onclick="openOrderModal()">F10 ORDER</button>
    <button class="act-btn" id="btn-run-v8" onclick="runBotAction('v8')">RUN v8</button>
    <button class="act-btn" id="btn-orb-diag" onclick="runBotAction('orb_diag')">ORB DIAG</button>
  </div>
  <div class="asset-tabs" id="asset-tabs"></div>
</div>

<div class="session-bar">
  <span style="font-weight:800;color:var(--accent);">80% V8 / 20% ORB15 (MEZ):</span>
  <div class="timeline-track">
    <div class="sess-seg" id="seg-asia" style="width:33.33%">02:00 ASIEN</div>
    <div class="sess-seg" id="seg-eu" style="width:22.92%">10:00 EUROPA / PRE</div>
    <div class="sess-seg" id="seg-us" style="width:27.08%">15:30 US-OPEN • 15:45 ORB15</div>
    <div class="sess-seg" id="seg-after" style="width:16.67%">22:00 AFTER</div>
    <div class="sess-needle" id="sess-needle" style="left:0%"></div>
  </div>
  <span id="session-countdown" class="gld" style="font-weight:800;white-space:nowrap;">Berechne...</span>
</div>

<div class="kpi-strip" id="kpi-strip"></div>

<div class="workspace">
  <div class="main-area">
    <div class="panel">
      <div class="p-head"><span>1) SIGNAL • WAND LIVE</span><span class="p-tag" id="p1-badge">SCAN</span></div>
      <div class="p-body" id="panel-1"></div>
    </div>

    <div class="panel chart-panel">
      <div class="p-head">
        <span id="p2-title">2) CHART • ORB15-BOX • VWAP • WHALE-BUBBLES</span>
        <div>
          <button class="tf-btn" id="tf-quad" onclick="toggleQuad()">2×2</button>
          <button class="tf-btn active" id="tf-5m" onclick="setTf('5m')">5M</button>
          <button class="tf-btn" id="tf-15m" onclick="setTf('15m')">15M</button>
          <button class="tf-btn" id="tf-1h" onclick="setTf('1h')">1H</button>
          <button class="tf-btn" id="tf-4h" onclick="setTf('4h')">4H</button>
        </div>
      </div>
      <div class="p-body" style="padding:2px;position:relative;overflow:hidden;">
        <div class="chart-tooltip" id="chart-hover">Live • Mausrad=Zoom • Ziehen=Pan • Doppelklick=Reset</div>
        <canvas id="mainChart"></canvas>
        <div class="quad-grid" id="quadGrid">
          <div class="quad-cell" onclick="quadSelect('QQQ')"><canvas id="qChart0"></canvas></div>
          <div class="quad-cell" onclick="quadSelect('DIA')"><canvas id="qChart1"></canvas></div>
          <div class="quad-cell" onclick="quadSelect('IBIT')"><canvas id="qChart2"></canvas></div>
          <div class="quad-cell" onclick="quadSelect('GLD')"><canvas id="qChart3"></canvas></div>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="p-head"><span>3) FOOTPRINT • BID × ASK</span><span class="p-tag" id="p3-poc">POC</span></div>
      <div class="p-body" id="panel-3"></div>
    </div>

    <div class="panel">
      <div class="p-head"><span>4) POSITION • ORDERS • ALARME</span><span class="p-tag" id="p4-sl">80/20</span></div>
      <div class="p-body" id="panel-4"></div>
    </div>

    <div class="panel">
      <div class="p-head"><span>5) WAND-STATUS • LIQUIDITÄT</span><span class="p-tag" id="p5-count">ZONEN</span></div>
      <div class="p-body" id="panel-5"></div>
    </div>

    <div class="panel">
      <div class="p-head">
        <span>6) SPARKLINES &amp; <span id="p6-mode-lbl">EQUITY</span></span>
        <div class="radar-filters">
          <button class="rf-btn active" id="p6-eq" onclick="setPanel6Mode('EQ')">EQ</button>
          <button class="rf-btn" id="p6-dd" onclick="setPanel6Mode('DD')">DD</button>
        </div>
      </div>
      <div class="p-body" id="panel-6"></div>
    </div>

    <div class="panel">
      <div class="p-head">
        <span>7) FOKUS • JOURNAL • 80/20 STATS</span>
        <div class="radar-filters">
          <button class="rf-btn active" id="p7-jrn" onclick="setPanel7Tab('JRN')">FOKUS</button>
          <button class="rf-btn" id="p7-st" onclick="setPanel7Tab('STATS')">STATS</button>
        </div>
      </div>
      <div class="p-body" id="panel-7"></div>
    </div>
  </div>

  <div class="bottom-area">
    <div class="panel">
      <div class="p-head">
        <span>8) QUANT-v8 &amp; 23-TICKER ORB15</span>
        <div class="radar-filters">
          <button class="rf-btn active" id="rf-all" onclick="setRadarFilter('ALL')">ALLE</button>
          <button class="rf-btn" id="rf-sig" onclick="setRadarFilter('SIG')">SIG</button>
          <button class="rf-btn" id="rf-lng" onclick="setRadarFilter('LONG')">LONG</button>
          <button class="rf-btn" id="rf-orb" onclick="setRadarFilter('ORB15')">ORB15 (23)</button>
        </div>
      </div>
      <div class="p-body" id="panel-8"></div>
    </div>

    <div class="panel">
      <div class="p-head"><span>9) TREIBER • MOMENTUM</span><span class="p-tag" id="p9-score">0/100</span></div>
      <div class="p-body" id="panel-9"></div>
    </div>

    <div class="panel">
      <div class="p-head"><span>10) L2-ORDERBUCH • DERIVATE</span><span class="p-tag" id="p10-tag">LIVE</span></div>
      <div class="p-body" id="panel-10"></div>
    </div>

    <div class="panel">
      <div class="p-head">
        <span>11) MAKRO • CLUSTER</span>
        <div class="radar-filters">
          <button class="rf-btn active" id="p11-mk" onclick="setPanel11Tab('MAKRO')">MAKRO</button>
          <button class="rf-btn" id="p11-cl" onclick="setPanel11Tab('CLUSTER')">CLUSTER</button>
        </div>
      </div>
      <div class="p-body" id="panel-11"></div>
    </div>

    <div class="panel">
      <div class="p-head">
        <span>12) WHALE-RADAR • NEWS • BOT</span>
        <div class="radar-filters">
          <button class="rf-btn active" id="ev-log" onclick="setEventTab('LOG')">WHALE/EV</button>
          <button class="rf-btn" id="ev-news" onclick="setEventTab('NEWS')">NEWS</button>
          <button class="rf-btn" id="ev-bot" onclick="setEventTab('BOT')">BOT</button>
        </div>
      </div>
      <div class="p-body" id="panel-12"></div>
    </div>
  </div>
</div>

<div class="modal-bg" id="orderModal">
  <div class="modal-box">
    <div class="p-head"><span>F10 • QUICK-BRACKET-TICKET (ALPACA PAPER)</span><button class="x-btn" onclick="closeOrderModal()">×</button></div>
    <div class="modal-body">
      <div class="form-row">
        <div class="fld"><label>Symbol (US-Aktie / ETF)</label><input id="ord-sym" type="text" value="QQQ" oninput="recalcBracket()"/></div>
        <div class="fld"><label>Richtung</label><select id="ord-side" onchange="recalcBracket()"><option value="LONG">LONG (BUY)</option><option value="SHORT">SHORT (SELL)</option></select></div>
      </div>
      <div class="form-row">
        <div class="fld"><label>Order-Typ</label><select id="ord-type" onchange="recalcBracket()"><option value="market">MARKET</option><option value="stop">STOP-ENTRY</option></select></div>
        <div class="fld"><label>Risiko (% vom ORB15-Topf)</label><input id="ord-risk" type="number" step="0.25" value="1.0" oninput="recalcBracket()"/></div>
      </div>
      <div class="form-row">
        <div class="fld"><label>Entry-Referenz ($)</label><input id="ord-entry" type="number" step="0.01" oninput="recalcBracket()"/></div>
        <div class="fld"><label>Stop-Loss ($)</label><input id="ord-sl" type="number" step="0.01" oninput="recalcBracket()"/></div>
      </div>
      <div class="form-row">
        <div class="fld"><label>Take-Profit (R-Faktor)</label><input id="ord-rmult" type="number" step="0.5" value="3.0" oninput="recalcBracket()"/></div>
        <div class="fld"><label>Ziel-TP ($)</label><input id="ord-tp" type="number" step="0.01" readonly/></div>
      </div>
      <div class="calc-box" id="ord-preview">Berechne Stückzahl...</div>
      <div style="display:flex;gap:6px;justify-content:flex-end;">
        <button class="act-btn" onclick="closeOrderModal()">Abbrechen</button>
        <button class="act-btn primary" onclick="submitBracketOrder()">BRACKET SENDEN</button>
      </div>
    </div>
  </div>
</div>

<div class="fkey-bar">
  <div style="display:flex;gap:7px;">
    <div class="fkey"><span>F1</span>HILFE</div>
    <div class="fkey"><span>F2</span>EMA</div>
    <div class="fkey"><span>F3</span>MARKT</div>
    <div class="fkey"><span>F4</span>TF</div>
    <div class="fkey"><span>F5</span>CMD</div>
    <div class="fkey"><span>F6</span>2×2</div>
    <div class="fkey"><span>F7</span>THEME</div>
    <div class="fkey"><span>F8</span>PING</div>
    <div class="fkey"><span>F10</span>ORDER</div>
    <div class="fkey"><span>F11</span>FULL</div>
  </div>
  <div class="mut" id="stand-info"></div>
</div>

<script>
window.onerror = function(msg, src, line) {
  const b = document.getElementById('err-banner');
  if (b) { b.style.display = 'block'; b.textContent = 'JS-FEHLER (Zeile ' + line + '): ' + msg; }
};

let DATA = "__DATA_JSON__";
if (!DATA || typeof DATA !== 'object') DATA = {};
if (!DATA.maerkte || typeof DATA.maerkte !== 'object') DATA.maerkte = {};
let SYMBOLS = Object.keys(DATA.maerkte);
const QUAD_SYMS = ['QQQ', 'DIA', 'IBIT', 'GLD'];

const LS_KEY = 'quant_terminal_v8_prefs';
function loadPrefs() { try { return JSON.parse(localStorage.getItem(LS_KEY) || '{}'); } catch { return {}; } }
const PREFS = loadPrefs();
function savePrefs() {
  try {
    localStorage.setItem(LS_KEY, JSON.stringify({
      themeIdx, activeTf, visibleCandles, soundEnabled, whaleThreshold, whaleDiscord,
      radarFilter, eventTab, panel7Tab, panel11Tab, panel6Mode
    }));
  } catch {}
}

let activeSym = SYMBOLS[0] || '';
let activeTf = PREFS.activeTf || '5m';
let quadMode = false;
let visibleCandles = PREFS.visibleCandles || 65;
let panOffset = 0, isDragging = false, dragStartX = 0, dragStartOffset = 0;
let radarFilter = PREFS.radarFilter || 'ALL';
let eventTab = PREFS.eventTab || 'LOG';
let panel7Tab = PREFS.panel7Tab || 'JRN';
let panel11Tab = PREFS.panel11Tab || 'MAKRO';
let panel6Mode = PREFS.panel6Mode || 'EQ';
let showEmas = true, liveStream = true;
let soundEnabled = !!PREFS.soundEnabled;
let whaleThreshold = PREFS.whaleThreshold || 100000;
let whaleDiscord = !!PREFS.whaleDiscord;
let pinnedWhale = null;
let lastSignalFingerprint = '', lastAlertSeq = DATA.alert_seq || 0;
let countdown = 3, tickCount = 0, isFetching = false, hoverIdx = -1, hoverY = -1;
let lastPriceMap = {};

const wsLivePrices = {};
const wsL2Book = {};
const wsWhales = [];
let wsTickCounter = 0, wsLastPaintTs = 0, cryptoWs = null, sipWs = null;
const sipSubscribed = new Set();
let chartWhaleBubbles = [];

const THEMES = [
  { cls:'', name:'Amber', accent:'#f59e0b', cyan:'#38bdf8', mag:'#e879f9', green:'#10b981', red:'#f43f5e', gold:'#fbbf24', bg:'#030406' },
  { cls:'theme-obsidian', name:'Obsidian', accent:'#38bdf8', cyan:'#38bdf8', mag:'#c084fc', green:'#10b981', red:'#f43f5e', gold:'#fbbf24', bg:'#060a11' },
  { cls:'theme-navy', name:'Navy', accent:'#f59e0b', cyan:'#38bdf8', mag:'#f472b6', green:'#2dd4bf', red:'#fb7185', gold:'#38bdf8', bg:'#050d1a' },
  { cls:'theme-violet', name:'Violet', accent:'#a78bfa', cyan:'#38bdf8', mag:'#f472b6', green:'#34d399', red:'#fb7185', gold:'#f472b6', bg:'#07060e' }
];
let themeIdx = Number(PREFS.themeIdx || 0) % THEMES.length;

function playTone(freq, dur=0.18, delay=0) {
  if (!soundEnabled) return;
  try {
    const ac = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ac.createOscillator(), g = ac.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, ac.currentTime + delay);
    g.gain.setValueAtTime(0.08, ac.currentTime + delay);
    g.gain.exponentialRampToValueAtTime(0.001, ac.currentTime + delay + dur);
    osc.connect(g); g.connect(ac.destination);
    osc.start(ac.currentTime + delay); osc.stop(ac.currentTime + delay + dur + 0.02);
  } catch {}
}
function playWhalePing(side) {
  if (side === 'BUY') { playTone(920, 0.12, 0); playTone(1240, 0.16, 0.11); }
  else { playTone(310, 0.24, 0); }
}

function toggleSound() { soundEnabled = !soundEnabled; document.getElementById('sound-label').textContent = `Ping: ${soundEnabled ? 'AN' : 'AUS'}`; savePrefs(); if (soundEnabled) playTone(880); }
function setWhaleThreshold(val) { whaleThreshold = val; savePrefs(); renderAll(); }
function toggleWhaleDiscord() { whaleDiscord = !whaleDiscord; savePrefs(); renderAll(); }
function pinWhaleLevel(sym, price, side, usd) {
  pinnedWhale = { sym, price: Number(price), side, usd: Number(usd || 0) };
  if (DATA.maerkte[sym]) { activeSym = sym; panOffset = 0; if (quadMode) toggleQuad(); }
  renderAll();
}
async function quickAlert(sym, price, ev) {
  if (ev) ev.stopPropagation();
  await apiPost('/api/alert', { action: 'add', symbol: sym, price: Number(price) });
}

function setTf(tf) { activeTf = tf; panOffset = 0; ['5m','15m','1h','4h'].forEach(k => document.getElementById('tf-'+k).classList.toggle('active', k===tf)); savePrefs(); hoverIdx = -1; renderActiveChartView(); }
function toggleQuad() { quadMode = !quadMode; document.getElementById('tf-quad').classList.toggle('active', quadMode); document.getElementById('mainChart').style.display = quadMode?'none':'block'; document.getElementById('chart-hover').style.display = quadMode?'none':'block'; document.getElementById('quadGrid').style.display = quadMode?'grid':'none'; renderActiveChartView(); }
function quadSelect(sym) { if (DATA.maerkte[sym]) { activeSym = sym; panOffset = 0; if (quadMode) toggleQuad(); renderAll(); } }
function setRadarFilter(f) { radarFilter = f; ['all','sig','lng','orb'].forEach(id => document.getElementById('rf-'+id).classList.remove('active')); document.getElementById({ALL:'rf-all',SIG:'rf-sig',LONG:'rf-lng',ORB15:'rf-orb'}[f]).classList.add('active'); savePrefs(); renderAll(); }
function setEventTab(tab) { eventTab = tab; ['log','news','bot'].forEach(id => document.getElementById('ev-'+id).classList.toggle('active', id===tab.toLowerCase())); savePrefs(); renderAll(); }
function setPanel7Tab(tab) { panel7Tab = tab; document.getElementById('p7-jrn').classList.toggle('active', tab==='JRN'); document.getElementById('p7-st').classList.toggle('active', tab==='STATS'); savePrefs(); renderAll(); }
function setPanel11Tab(tab) { panel11Tab = tab; document.getElementById('p11-mk').classList.toggle('active', tab==='MAKRO'); document.getElementById('p11-cl').classList.toggle('active', tab==='CLUSTER'); savePrefs(); renderAll(); }
function setPanel6Mode(mode) { panel6Mode = mode; document.getElementById('p6-eq').classList.toggle('active', mode==='EQ'); document.getElementById('p6-dd').classList.toggle('active', mode==='DD'); document.getElementById('p6-mode-lbl').textContent = mode==='EQ'?'EQUITY':'DRAWDOWN'; savePrefs(); renderAll(); }
function cycleTheme() { themeIdx = (themeIdx + 1) % THEMES.length; applyThemeUi(); savePrefs(); renderAll(); }
function applyThemeUi() { const t = THEMES[themeIdx]; document.body.className = t.cls; document.getElementById('theme-label').textContent = `Theme: ${t.name}`; }
function toggleLive() {
  liveStream = !liveStream;
  const pill = document.getElementById('live-pill'), dot = document.getElementById('live-dot');
  if (liveStream) { countdown = 3; pill.classList.remove('paused'); pill.textContent = `LIVE • ${countdown}s (#${tickCount})`; dot.style.background = '#10b981'; }
  else { pill.classList.add('paused'); pill.textContent = 'PAUSIERT'; dot.style.background = '#f43f5e'; }
}

function openOrderModal(symOverride) {
  const sym = symOverride || (activeSym.includes('/') ? 'QQQ' : (activeSym || 'QQQ'));
  const m = DATA.maerkte[sym];
  const px = m ? m.kurs : 100;
  document.getElementById('ord-sym').value = sym;
  document.getElementById('ord-entry').value = px.toFixed(2);
  document.getElementById('ord-sl').value = (px * 0.99).toFixed(2);
  document.getElementById('orderModal').classList.add('open');
  recalcBracket();
}
function closeOrderModal() { document.getElementById('orderModal').classList.remove('open'); }
function recalcBracket() {
  const side = document.getElementById('ord-side').value;
  const riskPct = parseFloat(document.getElementById('ord-risk').value) || 1.0;
  const entry = parseFloat(document.getElementById('ord-entry').value) || 0;
  const sl = parseFloat(document.getElementById('ord-sl').value) || 0;
  const rMult = parseFloat(document.getElementById('ord-rmult').value) || 3.0;
  const satPot = Number(DATA.orb15_topf_usd || 20000);
  const riskUsd = satPot * (riskPct / 100.0);
  const dist = Math.abs(entry - sl);
  const tp = side === 'LONG' ? entry + dist * rMult : entry - dist * rMult;
  document.getElementById('ord-tp').value = (entry > 0 && dist > 0) ? tp.toFixed(2) : '';
  const qty = (dist > 0 && entry > 0) ? Math.floor(Math.min(riskUsd / dist, (satPot * 0.5) / entry)) : 0;
  const valid = (side === 'LONG' && sl < entry && tp > entry) || (side === 'SHORT' && sl > entry && tp < entry);
  document.getElementById('ord-preview').innerHTML = valid && qty >= 1
    ? `Topf: <b>${fmt(satPot,0)} $</b> | Risiko: <b class="gld">${fmt(riskUsd)} $</b><br>Menge: <b class="pos">${qty} Stk</b> (${fmt(qty * entry, 0)} $) | TP (${rMult}R): <b class="pos">${fmt(tp)} $</b>`
    : `<span class="neg">Ungültige Stop-/Entry-Werte für ${side} (oder Menge &lt; 1).</span>`;
  return { qty, tp: Number(tp.toFixed(2)), valid };
}
async function submitBracketOrder() {
  const sym = document.getElementById('ord-sym').value.trim().toUpperCase();
  const side = document.getElementById('ord-side').value;
  const otype = document.getElementById('ord-type').value;
  const entry = parseFloat(document.getElementById('ord-entry').value);
  const sl = parseFloat(document.getElementById('ord-sl').value);
  const calc = recalcBracket();
  if (!calc.valid || calc.qty < 1) { alert('Bitte gültige Entry/SL-Werte prüfen.'); return; }
  if (!confirm(`Alpaca Paper Bracket senden?\n${side} ${calc.qty}x ${sym} (${otype.toUpperCase()}) | Entry ${fmt(entry)} | SL ${fmt(sl)} | TP ${fmt(calc.tp)}`)) return;
  const res = await apiPost('/api/bracket_order', { symbol: sym, side, order_type: otype, entry, sl, tp: calc.tp, qty: calc.qty });
  if (res.ok) closeOrderModal();
}

async function loadAndSelectSymbol(sym) {
  const s = sym.trim().toUpperCase();
  if (DATA.maerkte[s]) { selectAsset(s); return; }
  const pill = document.getElementById('live-pill');
  pill.textContent = `LADE ${s}...`;
  const res = await apiPost('/api/load_symbol', { symbol: s });
  if (res.ok && DATA.maerkte[s]) {
    SYMBOLS = Object.keys(DATA.maerkte);
    activeSym = s;
    setTf('5m');
    renderAll();
  }
}

function applyWsPricesToData() {
  Object.entries(wsLivePrices).forEach(([sym, px]) => {
    const m = DATA && DATA.maerkte ? DATA.maerkte[sym] : null;
    if (!m || !px) return;
    m.kurs = px;
    if (m.kerzen_tf) {
      ['5m','15m','1h','4h'].forEach(tf => {
        const arr = m.kerzen_tf[tf];
        if (arr && arr.length > 0) {
          const last = arr[arr.length - 1];
          last.c = px; if (px > last.h) last.h = px; if (px < last.l) last.l = px;
        }
      });
    }
  });
}

function updateTopPriceBadge(m) {
  const prevP = lastPriceMap[m.symbol];
  const priceEl = document.getElementById('top-price');
  priceEl.textContent = `${fmt(m.kurs)} $ (${m.chg_4h >= 0 ? '+' : ''}${m.chg_4h}% 4h)`;
  priceEl.className = `price-box ${m.chg_4h >= 0 ? 'pos' : 'neg'}`;
  if (prevP !== undefined && prevP !== m.kurs) {
    const cls = m.kurs > prevP ? 'flash-up' : 'flash-dn';
    priceEl.classList.add(cls); setTimeout(() => priceEl.classList.remove(cls), 260);
  }
  lastPriceMap[m.symbol] = m.kurs;
}

function connectCryptoWebSocket() {
  const badge = document.getElementById('ws-badge');
  try {
    cryptoWs = new WebSocket('wss://stream.binance.com:9443/stream?streams=btcusdt@aggTrade/ethusdt@aggTrade/btcusdt@depth20@1000ms/ethusdt@depth20@1000ms');
    badge.textContent = 'WS: CONN'; badge.classList.remove('on');
    cryptoWs.onopen = () => { badge.textContent = 'WS: LIVE'; badge.classList.add('on'); };
    cryptoWs.onmessage = (ev) => {
      if (!liveStream) return;
      try {
        const msg = JSON.parse(ev.data), stream = msg.stream || '', d = msg.data || {};
        const sym = stream.startsWith('btcusdt') ? 'BTC/USD' : (stream.startsWith('ethusdt') ? 'ETH/USD' : null);
        if (!sym) return;

        if (stream.endsWith('@aggTrade')) {
          const px = Math.round(parseFloat(d.p) * 100) / 100;
          const qty = parseFloat(d.q || '0');
          const side = d.m ? 'SELL' : 'BUY';
          if (!px || isNaN(px)) return;
          wsLivePrices[sym] = px; wsTickCounter += 1;

          const usdVal = px * qty;
          if (usdVal >= 50000) {
            const nowMs = Date.now();
            const nowStr = new Date().toLocaleTimeString('de-DE', { timeZone: 'Europe/Berlin' });
            wsWhales.unshift({ tsMs: nowMs, zeit: nowStr, sym, price: px, qty, usd: usdVal, side });
            if (wsWhales.length > 80) wsWhales.pop();

            if (usdVal >= whaleThreshold) {
              playWhalePing(side);
              if (whaleDiscord && usdVal >= 500000) {
                fetch('/api/whale_discord', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ text: `**[MEGA-WAL]** ${sym} Taker-${side} ${qty.toFixed(2)} (${fmtUsdCompact(usdVal)}) @ ${fmt(px)} $` })
                }).catch(() => {});
              }
              if (eventTab === 'LOG') renderPanel12();
            }
          }

          if (sym === activeSym && (Date.now() - wsLastPaintTs) >= 220) {
            wsLastPaintTs = Date.now();
            applyWsPricesToData();
            const m = DATA.maerkte[activeSym];
            if (m) { updateTopPriceBadge(m); if (!quadMode) renderChart(m); }
          }
        } else if (stream.includes('@depth20')) {
          const bids = (d.bids || []).map(([p, q]) => [parseFloat(p), parseFloat(q)]);
          const asks = (d.asks || []).map(([p, q]) => [parseFloat(p), parseFloat(q)]);
          const bVol = bids.reduce((s, x) => s + x[1], 0), aVol = asks.reduce((s, x) => s + x[1], 0);
          wsL2Book[sym] = { bids: bids.slice(0, 5), asks: asks.slice(0, 5), imb_pct: Math.round((bVol / Math.max(1e-9, bVol + aVol)) * 1000) / 10 };
          if (sym === activeSym) renderPanel10(DATA.maerkte[activeSym]);
        }
      } catch {}
    };
    cryptoWs.onclose = () => { badge.textContent = 'WS: RETRY'; badge.classList.remove('on'); setTimeout(connectCryptoWebSocket, 4000); };
    cryptoWs.onerror = () => { try { cryptoWs.close(); } catch {} };
  } catch { badge.textContent = 'WS: OFF'; }
}

function syncSipSubscriptions() {
  if (!sipWs || sipWs.readyState !== WebSocket.OPEN) return;
  const stockSyms = Object.keys(DATA.maerkte || {}).filter(s => !(DATA.maerkte[s] && DATA.maerkte[s].is_crypto));
  const missing = stockSyms.filter(s => !sipSubscribed.has(s));
  if (!missing.length) return;
  missing.forEach(s => sipSubscribed.add(s));
  sipWs.send(JSON.stringify({ action: 'subscribe', trades: missing, quotes: missing }));
}

function connectAlpacaSipWebSocket() {
  const badge = document.getElementById('ws-badge');
  const aKey = "__ALPACA_KEY__";
  const aSec = "__ALPACA_SECRET__";
  if (!aKey || !aSec) return;
  try {
    sipWs = new WebSocket('wss://stream.data.alpaca.markets/v2/sip');
    sipWs.onopen = () => {
      sipSubscribed.clear();
      sipWs.send(JSON.stringify({ action: 'auth', key: aKey, secret: aSec }));
    };
    sipWs.onmessage = (ev) => {
      if (!liveStream) return;
      try {
        const arr = JSON.parse(ev.data);
        if (!Array.isArray(arr)) return;
        for (const msg of arr) {
          if (msg.T === 'success' && msg.msg === 'authenticated') {
            badge.textContent = 'WS: CRYPTO+SIP';
            badge.classList.add('on');
            syncSipSubscriptions();
          } else if (msg.T === 't' && msg.S && msg.p) {
            const sym = String(msg.S).toUpperCase();
            const px = Math.round(parseFloat(msg.p) * 100) / 100;
            const qty = parseFloat(msg.s || '0');
            if (!px || isNaN(px)) continue;
            wsLivePrices[sym] = px;
            wsTickCounter += 1;

            const usdVal = px * qty;
            if (usdVal >= 100000) {
              const nowMs = Date.now();
              const nowStr = new Date().toLocaleTimeString('de-DE', { timeZone: 'Europe/Berlin' });
              const side = (msg.c || []).includes('1') ? 'SELL' : 'BUY';
              wsWhales.unshift({ tsMs: nowMs, zeit: nowStr, sym, price: px, qty, usd: usdVal, side });
              if (wsWhales.length > 80) wsWhales.pop();
              if (usdVal >= whaleThreshold) {
                playWhalePing(side);
                if (eventTab === 'LOG') renderPanel12();
              }
            }

            if (sym === activeSym && (Date.now() - wsLastPaintTs) >= 220) {
              wsLastPaintTs = Date.now();
              applyWsPricesToData();
              const m = DATA.maerkte[activeSym];
              if (m) { updateTopPriceBadge(m); if (!quadMode) renderChart(m); }
            }
          }
        }
      } catch {}
    };
    sipWs.onclose = () => { setTimeout(connectAlpacaSipWebSocket, 5000); };
    sipWs.onerror = () => { try { sipWs.close(); } catch {} };
  } catch {}
}

async function apiPost(path, body) {
  try {
    const resp = await fetch(path, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body || {}) });
    const res = await resp.json();
    if (!res.ok) alert('Hinweis: ' + (res.msg || 'Fehler'));
    await fetchLiveTick();
    return res;
  } catch (e) { alert('Netzwerkfehler: ' + e); return { ok: false }; }
}
async function cancelAlpacaOrder(id, sym) { if (confirm(`Alpaca-Order für ${sym} stornieren?`)) await apiPost('/api/cancel_order', { id, symbol: sym }); }
async function closeAlpacaPosition(sym) { if (confirm(`Position ${sym} per Market-Order glattstellen?`)) await apiPost('/api/close_position', { symbol: sym }); }
async function deletePriceAlert(id) { await apiPost('/api/alert', { action:'delete', id }); }
async function runBotAction(a) { if (a==='v8' && !confirm('alpaca_trader.py jetzt ausführen?')) return; setEventTab('BOT'); await apiPost('/api/run_bot', { action: a }); }

async function fetchLiveTick() {
  if (isFetching) return;
  isFetching = true;
  const pill = document.getElementById('live-pill');
  try {
    const resp = await fetch('/api/live', { cache:'no-store' });
    if (resp.ok) {
      DATA = await resp.json();
      if (!DATA.maerkte || typeof DATA.maerkte !== 'object') DATA.maerkte = {};
      SYMBOLS = Object.keys(DATA.maerkte);
      applyWsPricesToData();
      tickCount += 1;
      const sigFp = JSON.stringify((DATA.v3_radar||[]).filter(r=>r.badge==='SIGNAL!').map(r=>r.slot)) + String((DATA.orb15_state&&DATA.orb15_state.orders)?DATA.orb15_state.orders.length:0);
      if (lastSignalFingerprint && sigFp !== lastSignalFingerprint) playTone(880);
      lastSignalFingerprint = sigFp;
      if ((DATA.alert_seq || 0) > lastAlertSeq) { lastAlertSeq = DATA.alert_seq; playTone(1180); }
      renderAll();
    }
  } catch { pill.classList.add('paused'); pill.textContent = 'OFFLINE'; }
  finally {
    isFetching = false; countdown = 3;
    if (liveStream && !pill.textContent.startsWith('OFFLINE')) { pill.classList.remove('paused'); pill.textContent = `LIVE • ${countdown}s (#${tickCount})`; }
  }
}

function fmt(n, d=2) { return Number(n || 0).toLocaleString('de-DE', {minimumFractionDigits:d, maximumFractionDigits:d}); }
function fmtQty(q) { return Number(q || 0).toFixed(5).replace(/\.?0+$/, ''); }
function fmtUsdCompact(v) { const n = Number(v || 0); return n>=1e9?(n/1e9).toFixed(2)+' Mrd $':(n>=1e6?(n/1e6).toFixed(1)+' Mio $':(n>=1e3?(n/1e3).toFixed(0)+'k $':fmt(n,0)+' $')); }

function nextOrb15Label() {
  const [hh, mm] = new Date().toLocaleTimeString('en-GB', {timeZone:'Europe/Berlin', hour12:false}).split(':').map(Number);
  const mins = hh * 60 + mm;
  for (const s of [{m:945,l:'15:45 Scan'},{m:1080,l:'18:00 Storno'},{m:1310,l:'21:50 EOD'}]) {
    if (mins < s.m) return `${s.l} (${Math.floor((s.m-mins)/60)}h ${String((s.m-mins)%60).padStart(2,'0')}m)`;
  }
  return 'Morgen 15:45';
}

function updateClocksAndStream() {
  const now = new Date();
  const zones = [['SYD','Australia/Sydney'],['TOK','Asia/Tokyo'],['HKG','Asia/Hong_Kong'],['FRA','Europe/Berlin'],['LON','Europe/London'],['NY','America/New_York'],['CME','America/Chicago']];
  document.getElementById('world-clocks').innerHTML = zones.map(([l, tz]) => `${l} ${now.toLocaleTimeString('de-DE',{timeZone:tz,hour:'2-digit',minute:'2-digit'})}`).join(' • ');
  const [hh, mm] = now.toLocaleTimeString('en-GB', {timeZone:'Europe/Berlin', hour12:false}).split(':').map(Number);
  const m02 = ((hh * 60 + mm) - 120 + 1440) % 1440;
  document.getElementById('sess-needle').style.left = `${((m02/1440)*100).toFixed(2)}%`;
  ['seg-asia','seg-eu','seg-us','seg-after'].forEach(id => document.getElementById(id).classList.remove('active'));
  let nt = 480, nl = '10:00 EU';
  if (m02 < 480) document.getElementById('seg-asia').classList.add('active');
  else if (m02 < 810) { document.getElementById('seg-eu').classList.add('active'); nt = 810; nl = '15:30 US'; }
  else if (m02 < 1200) { document.getElementById('seg-us').classList.add('active'); nt = 1200; nl = '22:00 After'; }
  else { document.getElementById('seg-after').classList.add('active'); nt = 1440; nl = '02:00 Asien'; }
  document.getElementById('session-countdown').textContent = `Wechsel: ${nl} (${Math.floor((nt-m02)/60)}h ${String((nt-m02)%60).padStart(2,'0')}m) | ORB15: ${nextOrb15Label()}`;

  if (liveStream && !isFetching) {
    countdown -= 1;
    if (countdown <= 0) fetchLiveTick();
    else document.getElementById('live-pill').textContent = `LIVE • ${countdown}s (#${tickCount})`;
  }
}
setInterval(updateClocksAndStream, 1000);
updateClocksAndStream();

async function handleCommand(raw) {
  const cmd = raw.trim().toUpperCase();
  if (!cmd) return;
  const p = cmd.split(/\s+/);
  if (p[0] === 'ALERT' && p.length >= 3) {
    const px = parseFloat(p[2].replace(',', '.'));
    const match = SYMBOLS.find(s => s === p[1] || s.replace('/USD','') === p[1]);
    if (!match || isNaN(px) || px <= 0) { alert('Format: ALERT QQQ 515.5'); return; }
    await apiPost('/api/alert', { action:'add', symbol:match, price:px }); selectAsset(match); return;
  }
  if (p[0] === 'WHALE' && p.length >= 2) {
    const val = parseFloat(p[1].replace('K','')) * (p[1].includes('K') ? 1000 : 1);
    if (val >= 10000) setWhaleThreshold(val); return;
  }
  if (p[0] === 'DELALERT' && p.length >= 2) { await apiPost('/api/alert', { action:'clear_symbol', symbol:p[1] }); return; }
  if (cmd === 'ALERTS CLEAR') { await apiPost('/api/alert', { action:'clear_all' }); return; }
  if (cmd === 'UNPIN') { pinnedWhale = null; renderActiveChartView(); return; }
  if (cmd === 'ORDER' || cmd === 'F10') { openOrderModal(); return; }
  if (cmd === 'RUN V8') { await runBotAction('v8'); return; }
  if (cmd === 'ORB DIAG') { await runBotAction('orb_diag'); return; }
  if (cmd === 'ORB TEST') { await runBotAction('orb_test'); return; }
  if (cmd === 'QUAD' || cmd === 'F6') { toggleQuad(); return; }
  if (['5M','15M','1H','4H'].includes(cmd)) { setTf(cmd.toLowerCase()); return; }
  if (cmd === 'THEME' || cmd === 'F7') { cycleTheme(); return; }
  if (cmd === 'EMA' || cmd === 'F2') { showEmas = !showEmas; renderActiveChartView(); return; }
  if (cmd === 'PING' || cmd === 'F8') { toggleSound(); return; }
  if (cmd === 'LIVE' || cmd === 'F9') { toggleLive(); return; }
  if (cmd === 'DD') { setPanel6Mode('DD'); return; }
  if (cmd === 'EQ') { setPanel6Mode('EQ'); return; }
  if (cmd === 'NEWS') { setEventTab('NEWS'); return; }
  if (cmd === 'BOT') { setEventTab('BOT'); return; }
  if (cmd === 'STATS') { setPanel7Tab('STATS'); return; }
  if (cmd === 'CLUSTER') { setPanel11Tab('CLUSTER'); return; }
  if (cmd === 'ORB15') { setRadarFilter('ORB15'); return; }
  if (cmd === 'HELP' || cmd === 'F1') {
    alert('Befehle:\n• Jeder US-Ticker (on-the-fly): TSLA, PLTR, AMD, MSTR, QQQ, DIA, IBIT, GLD, BTC\n• Wal-Filter: WHALE 50K / 100K / 250K / 500K | UNPIN\n• Alarm: ALERT QQQ 515.5 | DELALERT QQQ | ALERTS CLEAR\n• Order: ORDER (oder F10)\n• Ansicht: 5M/15M/1H/4H, QUAD, EQ, DD, CLUSTER, STATS, ORB15, NEWS, BOT');
    return;
  }
  const match = SYMBOLS.find(s => s === cmd || s.replace('/USD','') === cmd);
  if (match) selectAsset(match);
  else if (/^[A-Z]{1,6}$/.test(cmd)) await loadAndSelectSymbol(cmd);
}

const cmdInput = document.getElementById('cmd-input');
cmdInput.addEventListener('keydown', e => {
  if (e.key === 'Enter') { handleCommand(cmdInput.value); cmdInput.value = ''; cmdInput.blur(); }
  else if (e.key === 'Escape') { cmdInput.value = ''; cmdInput.blur(); }
});

function selectAsset(sym) { if (!DATA.maerkte[sym]) return; activeSym = sym; panOffset = 0; hoverIdx = -1; renderAll(); }

function gaugeSvg(val, label, sub, color) {
  const pct = Math.max(0, Math.min(100, val)), angle = -90 + (pct / 100) * 180;
  return `<div><svg viewBox="0 0 100 58" width="70" height="40">
    <path d="M12,50 A38,38 0 0,1 88,50" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="7" stroke-linecap="round"/>
    <path d="M12,50 A38,38 0 0,1 88,50" fill="none" stroke="${color}" stroke-width="7" stroke-linecap="round" stroke-dasharray="${pct*1.19} 200"/>
    <line x1="50" y1="50" x2="50" y2="20" stroke="#f8fafc" stroke-width="2" stroke-linecap="round" transform="rotate(${angle} 50 50)"/>
    <circle cx="50" cy="50" r="3" fill="${color}"/></svg>
    <div style="font-weight:800;color:${color};font-size:9.8px">${label}</div><div class="mut" style="font-size:8.2px">${sub}</div></div>`;
}

function miniSparkSvg(sym, gCol, rCol) {
  const m = DATA.maerkte[sym];
  const c = m && m.kerzen_tf ? (m.kerzen_tf[activeTf] || m.kerzen_tf['15m'] || []) : [];
  if (c.length < 2) return '';
  const sl = c.slice(-20).map(x => Number(x.c)), mn = Math.min(...sl), mx = Math.max(...sl), sp = (mx - mn) || 1;
  const pts = sl.map((v, i) => `${((i/(sl.length-1))*58).toFixed(1)},${(16-((v-mn)/sp)*12).toFixed(1)}`).join(' ');
  const chg = m.chg_4h ?? 0;
  return `<div onclick="selectAsset('${sym}')" style="cursor:pointer;background:#06080c;border:1px solid ${sym===activeSym?'var(--accent)':'var(--border)'};border-radius:3px;padding:2px 3px;">
    <div style="display:flex;justify-content:space-between;font-size:8px;font-weight:800;">
      <span style="color:${sym===activeSym?'var(--accent)':'var(--text)'}">${sym.replace('/USD','')}</span>
      <span class="${chg>=0?'pos':'neg'}">${chg>=0?'+':''}${chg.toFixed(1)}%</span>
    </div><svg viewBox="0 0 58 20" width="100%" height="14"><polyline fill="none" stroke="${sl[sl.length-1]>=sl[0]?gCol:rCol}" stroke-width="1.6" points="${pts}"/></svg></div>`;
}

function renderActiveChartView() { if (quadMode) renderQuadCharts(); else renderChart(DATA.maerkte[activeSym]); }

function renderQuadCharts() {
  const t = THEMES[themeIdx];
  QUAD_SYMS.forEach((sym, i) => {
    const m = DATA.maerkte[sym], canvas = document.getElementById('qChart' + i);
    if (!m || !canvas) return;
    const dpr = window.devicePixelRatio || 1, rect = canvas.parentElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    canvas.width = rect.width * dpr; canvas.height = rect.height * dpr;
    const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
    const W = rect.width, H = rect.height;
    ctx.fillStyle = t.bg; ctx.fillRect(0, 0, W, H);
    const candles = ((m.kerzen_tf && m.kerzen_tf[activeTf]) || []).slice(-40);
    if (!candles.length) return;
    const padR = 46, padT = 17, padB = 8, priceH = H - padT - padB;
    let minP = Math.min(...candles.map(c=>c.l), m.kurs), maxP = Math.max(...candles.map(c=>c.h), m.kurs);
    if (m.orb_box && (activeTf==='5m'||activeTf==='15m')) { minP = Math.min(minP, m.orb_box.lo); maxP = Math.max(maxP, m.orb_box.hi); }
    const rng = (maxP - minP) || (m.kurs * 0.002); minP -= rng*0.08; maxP += rng*0.08;
    const yOf = p => padT + priceH - ((p - minP) / (maxP - minP)) * priceH;
    const stepX = (W - padR - 8) / candles.length;
    if (m.orb_box && (activeTf==='5m'||activeTf==='15m')) { ctx.fillStyle='rgba(245,158,11,0.10)'; ctx.fillRect(4, yOf(m.orb_box.hi), W-padR-4, Math.max(2, yOf(m.orb_box.lo)-yOf(m.orb_box.hi))); }
    candles.forEach((c, idx) => {
      const x = 6 + idx * stepX + stepX * 0.5, col = c.c >= c.o ? t.green : t.red;
      ctx.strokeStyle = col; ctx.fillStyle = col;
      ctx.beginPath(); ctx.moveTo(x, yOf(c.h)); ctx.lineTo(x, yOf(c.l)); ctx.stroke();
      const yO = yOf(c.o), yC = yOf(c.c), bw = Math.max(1.8, stepX * 0.62);
      ctx.fillRect(x - bw/2, Math.min(yO, yC), bw, Math.max(1.5, Math.abs(yC - yO)));
    });
    const yL = yOf(m.kurs);
    ctx.fillStyle = t.accent; ctx.fillRect(W-padR+1, yL-7, 44, 14);
    ctx.fillStyle = '#050608'; ctx.font = 'bold 8.5px monospace'; ctx.fillText(fmt(m.kurs, 1), W-padR+3, yL+3);
    ctx.fillStyle = t.accent; ctx.font = 'bold 9.2px monospace'; ctx.fillText(`${sym} (${activeTf.toUpperCase()})`, 6, 12);
    ctx.fillStyle = (m.chg_24h??0)>=0 ? t.green : t.red; ctx.fillText(`${(m.chg_24h??0)>=0?'+':''}${(m.chg_24h??0).toFixed(2)}%`, 82, 12);
  });
}

function renderChart(m) {
  if (!m) return;
  const t = THEMES[themeIdx], canvas = document.getElementById('mainChart');
  const dpr = window.devicePixelRatio || 1, rect = canvas.parentElement.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  canvas.width = rect.width * dpr; canvas.height = rect.height * dpr;
  const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  ctx.fillStyle = t.bg; ctx.fillRect(0, 0, W, H);

  const allC = (m.kerzen_tf && m.kerzen_tf[activeTf]) || [];
  if (!allC.length) return;
  panOffset = Math.max(0, Math.min(Math.max(0, allC.length - visibleCandles), panOffset));
  const endIdx = allC.length - panOffset, startIdx = Math.max(0, endIdx - visibleCandles);
  const candles = allC.slice(startIdx, endIdx);

  const padR = 66, padT = 24, padB = 14, priceH = (H - padT - padB) * 0.72, deltaTop = padT + priceH + 10, deltaH = (H - padT - padB) * 0.23;
  let minP = Math.min(...candles.map(c=>c.l), panOffset===0 ? m.kurs : candles[0].l);
  let maxP = Math.max(...candles.map(c=>c.h), panOffset===0 ? m.kurs : candles[0].h);
  if (panOffset===0 && m.orb_box && (activeTf==='5m'||activeTf==='15m')) { minP = Math.min(minP, m.orb_box.lo); maxP = Math.max(maxP, m.orb_box.hi); }
  if (m.min_sl && m.min_sl >= minP * 0.90) minP = Math.min(minP, m.min_sl);
  const rng = (maxP - minP) || (m.kurs * 0.002); minP -= rng * 0.07; maxP += rng * 0.07;
  const yOf = p => padT + priceH - ((p - minP) / (maxP - minP)) * priceH;
  const pOf = y => minP + ((padT + priceH - y) / priceH) * (maxP - minP);
  const stepX = (W - padR - 14) / candles.length;

  ctx.strokeStyle = 'rgba(255,255,255,0.05)'; ctx.font = '9px monospace';
  for (let i = 0; i <= 5; i++) {
    const p = minP + (i/5)*(maxP - minP), y = yOf(p);
    ctx.beginPath(); ctx.moveTo(6, y); ctx.lineTo(W-padR, y); ctx.stroke();
    ctx.fillStyle = '#64748b'; ctx.fillText(fmt(p, 2), W-padR+5, y+3);
  }

  if (m.orb_box && (activeTf==='5m'||activeTf==='15m')) {
    const yHi = yOf(m.orb_box.hi), yLo = yOf(m.orb_box.lo);
    ctx.fillStyle = 'rgba(245,158,11,0.09)'; ctx.fillRect(6, yHi, W-padR-6, Math.max(2, yLo-yHi));
    ctx.save(); ctx.setLineDash([2,3]); ctx.strokeStyle='rgba(245,158,11,0.7)';
    ctx.beginPath(); ctx.moveTo(6,yHi); ctx.lineTo(W-padR,yHi); ctx.moveTo(6,yLo); ctx.lineTo(W-padR,yLo); ctx.stroke(); ctx.restore();
    ctx.fillStyle = t.accent; ctx.font = 'bold 8px monospace';
    ctx.fillText(`ORB15 HI ${fmt(m.orb_box.hi)}`, W-padR-106, yHi-2);
    ctx.fillText(`ORB15 LO ${fmt(m.orb_box.lo)}`, W-padR-106, yLo+9);
  }

  const levels = [{p:m.vah,col:t.red,lbl:'VAH'},{p:m.poc,col:t.gold,lbl:'POC'},{p:m.val,col:t.green,lbl:'VAL'}];
  if (m.vwap) levels.push({p:m.vwap, col:t.mag, lbl:`VWAP ${fmt(m.vwap)}`});
  if (m.pdh) levels.push({p:m.pdh, col:'rgba(148,163,184,0.45)', lbl:'PDH'});
  if (m.pdl) levels.push({p:m.pdl, col:'rgba(148,163,184,0.45)', lbl:'PDL'});
  if (m.avg_entry) levels.push({p:m.avg_entry, col:t.cyan, lbl:'V8 ENTRY'});
  if (m.min_sl) levels.push({p:m.min_sl, col:t.red, lbl:`CAT-SL -${m.q2_cat_sl_pct??6}%`});
  if (m.orb_order) {
    levels.push({p:m.orb_order.entry, col:t.accent, lbl:`ORB15 ${m.orb_order.side}`});
    levels.push({p:m.orb_order.sl, col:t.red, lbl:'ORB15 SL'});
    levels.push({p:m.orb_order.tp, col:t.green, lbl:'ORB15 TP'});
  }
  (m.broker_orders||[]).forEach(bo => {
    if (bo.stop_price) levels.push({p:bo.stop_price, col:t.accent, lbl:`ALPACA ${bo.side.toUpperCase()} STP`});
    if (bo.limit_price) levels.push({p:bo.limit_price, col:t.cyan, lbl:`ALPACA ${bo.side.toUpperCase()} LMT`});
    (bo.legs||[]).forEach(lg => {
      if (lg.stop_price) levels.push({p:lg.stop_price, col:t.red, lbl:'ALPACA SL'});
      if (lg.limit_price) levels.push({p:lg.limit_price, col:t.green, lbl:'ALPACA TP'});
    });
  });
  (m.alerts||[]).forEach(al => levels.push({p:al.price, col:'#22d3ee', lbl:`ALARM ${fmt(al.price)}`}));
  if (pinnedWhale && pinnedWhale.sym === m.symbol) {
    levels.push({p:pinnedWhale.price, col:t.mag, lbl:`WHALE-LEVEL ${pinnedWhale.side} ${fmtUsdCompact(pinnedWhale.usd)}`});
  }

  levels.forEach(lv => {
    if (!lv.p || lv.p < minP || lv.p > maxP) return;
    const y = yOf(lv.p);
    ctx.save(); ctx.setLineDash([4,4]); ctx.strokeStyle = lv.col;
    ctx.beginPath(); ctx.moveTo(6, y); ctx.lineTo(W-padR, y); ctx.stroke(); ctx.restore();
    ctx.fillStyle = lv.col; ctx.font = 'bold 8px monospace'; ctx.fillText(lv.lbl, 8, y-2);
  });

  if (m.kurs >= minP && m.kurs <= maxP) {
    const yL = yOf(m.kurs);
    ctx.save(); ctx.setLineDash([2,2]); ctx.strokeStyle = t.accent;
    ctx.beginPath(); ctx.moveTo(6, yL); ctx.lineTo(W-padR, yL); ctx.stroke(); ctx.restore();
    ctx.fillStyle = t.accent; ctx.fillRect(W-padR+2, yL-8, 62, 16);
    ctx.fillStyle = '#050608'; ctx.font = 'bold 9.3px monospace'; ctx.fillText(fmt(m.kurs, 2), W-padR+5, yL+3);
  }

  candles.forEach((c, idx) => {
    const x = 10 + idx * stepX + stepX * 0.5, col = c.c >= c.o ? t.green : t.red;
    ctx.strokeStyle = col; ctx.fillStyle = col;
    ctx.beginPath(); ctx.moveTo(x, yOf(c.h)); ctx.lineTo(x, yOf(c.l)); ctx.stroke();
    const yO = yOf(c.o), yC = yOf(c.c), bw = Math.max(2, stepX * 0.64);
    ctx.fillRect(x - bw/2, Math.min(yO, yC), bw, Math.max(1.8, Math.abs(yC - yO)));
    if (c.markers && c.markers.length) {
      c.markers.forEach((mk, mi) => {
        const isB = mk.typ === 'BUY', yB = isB ? yOf(c.l)+10+mi*13 : yOf(c.h)-10-mi*13;
        ctx.fillStyle = isB ? t.green : (mk.typ==='TP' ? t.gold : t.red);
        ctx.beginPath();
        if (isB) { ctx.moveTo(x,yB-6); ctx.lineTo(x-4.5,yB+2); ctx.lineTo(x+4.5,yB+2); }
        else { ctx.moveTo(x,yB+6); ctx.lineTo(x-4.5,yB-2); ctx.lineTo(x+4.5,yB-2); }
        ctx.closePath(); ctx.fill(); ctx.font='bold 8px monospace'; ctx.fillText(mk.typ, x-9, isB?yB+10:yB-5);
      });
    }
  });

  if (showEmas) {
    [['e9', t.cyan], ['e21', t.gold]].forEach(([k, col]) => {
      ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.beginPath();
      let st = false;
      candles.forEach((c, idx) => {
        if (c[k] == null || c[k] < minP || c[k] > maxP) return;
        const x = 10 + idx * stepX + stepX * 0.5, y = yOf(c[k]);
        if (!st) { ctx.moveTo(x, y); st = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
  }

  chartWhaleBubbles = [];
  const symWhales = wsWhales.filter(w => w.sym === m.symbol && w.usd >= whaleThreshold && w.price >= minP && w.price <= maxP);
  symWhales.forEach(w => {
    let bestIdx = candles.length - 1, bestDiff = Infinity;
    for (let i = 0; i < candles.length; i++) {
      const df = Math.abs((candles[i].ts_ms || 0) - w.tsMs);
      if (df < bestDiff) { bestDiff = df; bestIdx = i; }
    }
    const bx = 10 + bestIdx * stepX + stepX * 0.5;
    const by = yOf(w.price);
    const r = Math.min(14, 4.5 + Math.sqrt(w.usd / 50000) * 2.6);
    ctx.beginPath(); ctx.arc(bx, by, r, 0, Math.PI * 2);
    ctx.fillStyle = w.side === 'BUY' ? 'rgba(16, 185, 129, 0.36)' : 'rgba(244, 63, 94, 0.36)';
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = w.side === 'BUY' ? '#34d399' : '#fb7185';
    ctx.stroke();
    chartWhaleBubbles.push({ x: bx, y: by, r, w });
  });

  const maxD = Math.max(...candles.map(c=>Math.abs(c.d)), 1), midD = deltaTop + deltaH / 2;
  ctx.strokeStyle = 'rgba(255,255,255,0.12)'; ctx.beginPath(); ctx.moveTo(6, deltaTop-4); ctx.lineTo(W-padR, deltaTop-4); ctx.stroke();
  ctx.fillStyle = '#64748b'; ctx.font = 'bold 8px monospace'; ctx.fillText(`DELTA / CVD (${candles.length} Bars${panOffset>0?' • PAN -'+panOffset:''})`, 8, deltaTop+7);
  candles.forEach((c, idx) => {
    const x = 10 + idx * stepX + stepX * 0.5, bh = (Math.abs(c.d)/maxD)*(deltaH/2), bw = Math.max(2, stepX*0.64);
    ctx.fillStyle = c.d >= 0 ? 'rgba(16,185,129,0.72)' : 'rgba(244,63,94,0.72)';
    ctx.fillRect(x-bw/2, c.d>=0?midD-bh:midD, bw, Math.max(1.5, bh));
  });
  const cvds = candles.map(c=>Number(c.cvd||0)), mnC = Math.min(...cvds), mxC = Math.max(...cvds), spC = (mxC-mnC)||1;
  ctx.strokeStyle = t.accent; ctx.lineWidth = 1.4; ctx.beginPath();
  candles.forEach((c, idx) => {
    const x = 10 + idx * stepX + stepX * 0.5, y = deltaTop + deltaH - ((Number(c.cvd||0)-mnC)/spC)*(deltaH-6) - 3;
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  if (hoverIdx >= 0 && hoverIdx < candles.length) {
    const hc = candles[hoverIdx], hx = 10 + hoverIdx * stepX + stepX * 0.5;
    ctx.save(); ctx.setLineDash([3,3]); ctx.strokeStyle = 'rgba(248,250,252,0.35)';
    ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, H-padB); ctx.stroke();
    let whaleHover = null;
    if (hoverY >= padT && hoverY <= padT + priceH) {
      ctx.beginPath(); ctx.moveTo(6, hoverY); ctx.lineTo(W-padR, hoverY); ctx.stroke();
      ctx.fillStyle = '#334155'; ctx.fillRect(W-padR+2, hoverY-7, 62, 14);
      ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 8.5px monospace'; ctx.fillText(fmt(pOf(hoverY), 2), W-padR+5, hoverY+3);
      for (const b of chartWhaleBubbles) {
        if (Math.hypot(hx - b.x, hoverY - b.y) <= b.r + 6) { whaleHover = b.w; break; }
      }
    }
    ctx.restore();
    document.getElementById('chart-hover').innerHTML = whaleHover
      ? `<b class="mag">WAL ${whaleHover.side}</b> • ${whaleHover.qty.toFixed(2)} (${fmtUsdCompact(whaleHover.usd)}) @ <b>${fmt(whaleHover.price)} $</b> • ${whaleHover.zeit}`
      : `<b>${hc.t}</b> • O:${fmt(hc.o)} H:${fmt(hc.h)} L:${fmt(hc.l)} C:<b>${fmt(hc.c)}</b> • Δ:${Math.round(hc.d)}`;
  } else {
    document.getElementById('chart-hover').innerHTML = `<b>LIVE (${activeTf.toUpperCase()})</b> • C:<b>${fmt(m.kurs)} $</b>${m.vwap?' • VWAP:'+fmt(m.vwap):''} • Wal-Bubbles: ${symWhales.length}`;
  }
}

function renderPanel10(m) {
  if (!m) return;
  const drv = (DATA.crypto_derivs && DATA.crypto_derivs[m.symbol]) || null;
  const wsBook = wsL2Book[m.symbol] || null;
  if (drv && drv.quelle !== 'Offline') {
    const bids = (wsBook && wsBook.bids) || drv.bids || [], asks = (wsBook && wsBook.asks) || drv.asks || [];
    const imb = wsBook ? wsBook.imb_pct : drv.l2_imb_pct;
    const maxQ = Math.max(...bids.map(x=>x[1]), ...asks.map(x=>x[1]), 0.001);
    document.getElementById('p10-tag').textContent = wsBook ? 'WS L2 LIVE (1s)' : drv.quelle;
    document.getElementById('panel-10').innerHTML = `
      <div class="kv"><span class="mut">FUND / BASIS</span><span><b class="${drv.funding_pct>=0?'gld':'pos'}">${drv.funding_pct>=0?'+':''}${drv.funding_pct}%</b> | <b class="${drv.basis_pct>=0?'pos':'neg'}">${drv.basis_pct>=0?'+':''}${drv.basis_pct}%</b></span></div>
      <div class="kv"><span class="mut">OI / L2 BID%</span><span><b class="acc">${fmtUsdCompact(drv.oi_usd)}</b> | <b class="${imb>=50?'pos':'neg'}">${imb}%</b></span></div>
      <div class="l2-grid">
        <div><div style="font-size:7.8px;color:var(--green);font-weight:800;margin-bottom:2px;">TOP 5 BIDS</div>
          ${bids.map(([p,q])=>`<div class="l2-row"><div class="l2-bar" style="right:0;width:${(q/maxQ)*100}%;background:var(--green)"></div><span class="pos" style="font-weight:700">${fmt(p,1)}</span><span>${q.toFixed(2)}</span></div>`).join('')}</div>
        <div><div style="font-size:7.8px;color:var(--red);font-weight:800;margin-bottom:2px;">TOP 5 ASKS</div>
          ${asks.map(([p,q])=>`<div class="l2-row"><div class="l2-bar" style="left:0;width:${(q/maxQ)*100}%;background:var(--red)"></div><span class="neg" style="font-weight:700">${fmt(p,1)}</span><span>${q.toFixed(2)}</span></div>`).join('')}</div>
      </div>`;
  } else {
    document.getElementById('p10-tag').textContent = '4H ORDERFLOW';
    document.getElementById('panel-10').innerHTML = `<table><tr><th>Metrik</th><th>Wert</th><th>Status</th></tr>
      <tr><td>4H Delta</td><td class="${m.delta>=0?'pos':'neg'}" style="font-weight:800">${m.delta>=0?'+':''}${Math.round(m.delta)}</td><td>${m.delta>=0?'Käufer':'Verkäufer'}</td></tr>
      <tr><td>Absorption</td><td class="acc" style="font-weight:800">${m.absorption_pct}%</td><td>${m.absorption_pct>=60?'Stark':'Moderat'}</td></tr>
      <tr><td>Rel. Vol</td><td class="gld" style="font-weight:800">${fmt(m.rel_vol,2)}x</td><td>${m.rel_vol>=1.2?'Aktiv':'Normal'}</td></tr>
      <tr><td>Spread</td><td class="${m.spread_ok?'pos':'neg'}" style="font-weight:800">${fmt(m.spread_pct,2)}%</td><td>${m.spread_ok?'Frei':'Breit'}</td></tr>
      <tr><td>PDH / PDL</td><td class="neg">${fmt(m.pdh)}</td><td class="pos">${fmt(m.pdl)}</td></tr></table>`;
  }
}

function renderPanel12() {
  if (eventTab === 'NEWS') {
    const news = DATA.news || [];
    document.getElementById('panel-12').innerHTML = news.length === 0 ? `<div class="mut">Keine Live-News geladen.</div>`
      : news.map(n => `<div class="log-item"><div><span class="mut">${n.zeit}</span> <span class="pill-info">${n.syms||'MKT'}</span> <a class="news-link" href="${n.url||'#'}" target="_blank">${n.headline}</a></div></div>`).join('');
    return;
  }
  if (eventTab === 'BOT') {
    const bc = DATA.bot_console || { running:false, cmd:'', lines:[] };
    document.getElementById('panel-12').innerHTML = `<div class="kv" style="margin-bottom:3px;"><span class="${bc.running?'gld':'acc'}" style="font-weight:800">${bc.running?'● LÄUFT: '+bc.cmd:(bc.cmd||'Bereit')}</span></div>` +
      ((bc.lines||[]).length ? bc.lines.map(l => `<div class="bot-line">${l.replace(/</g,'&lt;')}</div>`).join('') : `<div class="mut">Klicke oben auf <b>RUN v8</b> oder <b>ORB DIAG</b>.</div>`);
    return;
  }

  const cutoff = Date.now() - 15 * 60 * 1000;
  const recentW = wsWhales.filter(w => w.tsMs >= cutoff && w.usd >= whaleThreshold);
  const buy15 = recentW.filter(w => w.side === 'BUY').reduce((s, w) => s + w.usd, 0);
  const sell15 = recentW.filter(w => w.side === 'SELL').reduce((s, w) => s + w.usd, 0);
  const tot15 = Math.max(1, buy15 + sell15);
  const net15 = buy15 - sell15;

  const ctrlHtml = `<div class="whale-bar-box">
    <div class="whale-controls">
      <span class="mag" style="font-weight:800">WAL ≥</span>
      <div>${[50000,100000,250000,500000].map(v => `<button class="w-btn ${whaleThreshold===v?'active':''}" onclick="setWhaleThreshold(${v})">${v/1000}k</button>`).join(' ')}
      <button class="w-btn ${whaleDiscord?'active':''}" title="Mega-Wal >500k an Discord senden" onclick="toggleWhaleDiscord()">DC</button></div>
    </div>
    <div class="bar-label" style="font-size:8.2px;">
      <span class="pos">BUY ${fmtUsdCompact(buy15)}</span>
      <span class="${net15>=0?'pos':'neg'}" style="font-weight:800">15m: ${net15>=0?'+':''}${fmtUsdCompact(Math.abs(net15))}</span>
      <span class="neg">SELL ${fmtUsdCompact(sell15)}</span>
    </div>
    <div class="fp-balance" style="margin:2px 0 0 0;">
      <div style="width:${((buy15/tot15)*100).toFixed(1)}%;background:var(--green)"></div>
      <div style="width:${((sell15/tot15)*100).toFixed(1)}%;background:var(--red)"></div>
    </div>
  </div>`;

  const wItems = wsWhales.filter(w => w.usd >= whaleThreshold).slice(0, 14).map(w => ({
    zeit: w.zeit, typ: 'WHALE', sym: w.sym, price: w.price, side: w.side, usd: w.usd,
    text: `${w.sym.replace('/USD','')} ${w.side} ${w.qty.toFixed(2)} (${fmtUsdCompact(w.usd)}) @ ${fmt(w.price)}`
  }));
  const allEvs = [...wItems, ...(DATA.ereignisse || [])].slice(0, 32);

  document.getElementById('panel-12').innerHTML = ctrlHtml + allEvs.map(e => {
    const isW = e.typ === 'WHALE' || e.typ === 'BLOCK';
    const col = e.typ==='WHALE' ? (e.side==='BUY'?'pos':'neg') : (e.typ==='BLOCK'?'gld':((e.typ==='PROFIT'||e.typ==='TP')?'pos':(e.typ==='STOP'?'neg':(e.typ==='ALERT'?'acc':'mut'))));
    const pill = e.typ==='WHALE' ? 'pill-whale' : (e.typ==='BLOCK'||e.typ==='ORB15'||e.typ==='ALERT'?'pill-gold':((e.typ==='PROFIT'||e.typ==='TP')?'pill-ok':(e.typ==='STOP'?'pill-warn':'pill-info')));
    const clk = (isW && e.sym && e.price) ? `class="log-item clickable" onclick="pinWhaleLevel('${e.sym}',${e.price},'${e.side||'BLOCK'}',${e.usd||0})"` : 'class="log-item"';
    const bell = (e.sym && e.price) ? `<button class="bell-btn" title="Alarm auf ${fmt(e.price)} $ setzen" onclick="quickAlert('${e.sym}',${e.price},event)">🔔</button>` : '';
    return `<div ${clk}><div><span class="mut">${e.zeit}</span> <span class="${pill}">${e.typ}</span> <span class="${col}">${e.text}</span></div>${bell}</div>`;
  }).join('');
}

function renderAll() {
  const scrollState = {};
  document.querySelectorAll('.p-body').forEach(el => { if (el.id) scrollState[el.id] = el.scrollTop; });

  const t = THEMES[themeIdx];
  const m = DATA.maerkte[activeSym] || DATA.maerkte[SYMBOLS[0]];
  if (!m) {
    document.getElementById('stand-info').textContent = `Warte auf Marktdaten ... • ${DATA.stand || ''}`;
    return;
  }
  activeSym = m.symbol;

  const pnlCls = (DATA.gesamt_pnl || 0) >= 0 ? 'pos' : 'neg', sign = (DATA.gesamt_pnl || 0) >= 0 ? '+' : '';
  const mGen = Number(DATA.margin_genutzt || 0), orbPct = Math.round((Number(DATA.orb15_allocation ?? 0.20))*100);
  document.getElementById('kpi-strip').innerHTML = `
    <div class="kpi-card"><span class="kpi-lbl">Konto-Equity</span><span class="kpi-val">${fmt(DATA.gesamt_wert)} $</span></div>
    <div class="kpi-card"><span class="kpi-lbl">Gesamt PnL</span><span class="kpi-val ${pnlCls}">${sign}${fmt(DATA.gesamt_pnl)} $ (${sign}${fmt(DATA.gesamt_pct)}%)</span></div>
    <div class="kpi-card"><span class="kpi-lbl">${mGen>0?'Margin':'Cash-Pool'}</span><span class="kpi-val ${mGen>0?'gld':'acc'}">${mGen>0?'-'+fmt(mGen):fmt(DATA.gesamt_cash)} $</span></div>
    <div class="kpi-card"><span class="kpi-lbl">Split / Broker</span><span class="kpi-val gld">${100-orbPct}/${orbPct}% • ${Number(DATA.aktueller_hebel||0).toFixed(2)}x • ${(DATA.broker_positionen||[]).length}P/${(DATA.broker_open_orders||[]).length}O</span></div>
    <div class="kpi-card"><span class="kpi-lbl">DD / Alarme</span><span class="kpi-val ${DATA.kill_switch?'neg':((DATA.drawdown_pct||0)<=-8?'gld':'pos')}">${fmt(DATA.drawdown_pct,2)}% • ${(DATA.alerts||[]).length} AL</span></div>`;

  const orbSet = new Set(DATA.orb_geschuetzte_symbole || []);
  document.getElementById('asset-tabs').innerHTML = SYMBOLS.map(s => {
    const dot = orbSet.has(s) ? '◈ ' : (DATA.maerkte[s].aktive_pos > 0 ? '● ' : '');
    return `<button class="tab-btn ${s===activeSym?'active':''}" onclick="selectAsset('${s}')">${dot}${s}</button>`;
  }).join('');

  const botRun = DATA.bot_console && DATA.bot_console.running;
  document.getElementById('btn-run-v8').disabled = !!botRun;
  document.getElementById('btn-orb-diag').disabled = !!botRun;
  document.getElementById('ev-bot').textContent = botRun ? 'BOT ●' : 'BOT';
  document.getElementById('top-ticker').textContent = `${m.symbol} • ${m.sektor}`;
  updateTopPriceBadge(m);

  const ageMin = Number(DATA.telemetry_age_min ?? 0);
  const ageTxt = ageMin > 500 ? 'lokal' : `${ageMin}m`;
  const healthHtml = DATA.cloud_stale
    ? `<span class="health-bad">⚠ CLOUD-CRON FEHLT (${ageTxt})</span>`
    : `<span class="pos">API:${DATA.api_latency_ms||0}ms</span> • Cloud:${ageTxt}`;
  document.getElementById('stand-info').innerHTML = `${healthHtml} • WS:${wsTickCounter} • ${DATA.stand || ''}`;

  const pocDiff = m.poc ? ((m.kurs - m.poc) / m.poc) * 100 : 0, over200 = m.kurs > (m.q2_sma200_d ?? m.kurs);
  const verwaltungTxt = m.aktive_pos > 0 ? 'VERWALTET (v8)' : (orbSet.has(m.symbol) ? 'GESCHÜTZT (ORB15)' : 'BEOBACHTET');
  document.getElementById('p1-badge').textContent = over200 ? '> SMA200' : '< SMA200';
  document.getElementById('panel-1').innerHTML = `
    <div class="sec-title" style="margin-top:0">QUANT v8 / ORB15 STATUS</div>
    <div class="kv"><span class="mut">STATUS</span><span class="${m.aktive_pos>0?'pill-ok':(m.orb_order?'pill-gold':(over200?'pill-info':'pill-warn'))}">${m.signal_status}</span></div>
    <div class="kv"><span class="mut">VERWALTUNG</span><span class="${m.aktive_pos>0?'pos':'acc'}" style="font-weight:800">${verwaltungTxt}</span></div>
    <div class="kv"><span class="mut">D1 SMA200</span><span class="${over200?'pos':'neg'}" style="font-weight:800">${over200?'BULL ▲':'BEAR ▼'} (${fmt(m.q2_sma200_d)})</span></div>
    ${m.vwap?`<div class="kv"><span class="mut">SESSION VWAP</span><span class="mag" style="font-weight:800">${fmt(m.vwap)} (${m.kurs>=m.vwap?'ÜBER':'UNTER'})</span></div>`:''}
    <div class="mut" style="margin:2px 0 4px 0;font-size:8.9px;">${m.diagnose}</div>
    <div class="sec-title">WAND • LAUFENDE KERZE</div>
    <div class="bar-row"><div class="bar-label"><span>Delta</span><span class="${m.delta>=0?'pos':'neg'}" style="font-weight:800">${m.delta>=0?'+':''}${Math.round(m.delta)}</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100,Math.max(15,m.absorption_pct))}%;background:${m.delta>=0?t.green:t.red}"></div></div></div>
    <div class="bar-row"><div class="bar-label"><span>Absorption / Rel.Vol</span><span class="acc" style="font-weight:800">${m.absorption_pct}% | ${fmt(m.rel_vol,2)}x</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${m.absorption_pct}%;background:${t.cyan}"></div></div></div>
    <div class="bar-row"><div class="bar-label"><span>RSI(2) / 20d-High</span><span class="gld" style="font-weight:800">${m.q2_rsi2} | ${m.q2_dist_high20_pct>=0?'+':''}${fmt(m.q2_dist_high20_pct,1)}%</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100,Math.max(6,m.q2_rsi2))}%;background:${m.q2_rsi2<15?t.green:t.gold}"></div></div></div>
    <div class="bar-row"><div class="bar-label"><span>vPOC-Abst. / Cat-SL</span><span class="${pocDiff>=0?'pos':'neg'}" style="font-weight:800">${pocDiff>=0?'+':''}${fmt(pocDiff)}% | -${fmt(m.q2_cat_sl_pct,1)}%</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100,Math.max(10,50+pocDiff*15))}%;background:${t.accent}"></div></div></div>`;

  document.getElementById('p3-poc').textContent = `POC ${fmt(m.poc)}`;
  const fp = m.footprint || [], tBuy = fp.reduce((s,b)=>s+Number(b.buy_vol||0),0), tSell = fp.reduce((s,b)=>s+Number(b.sell_vol||0),0);
  const tVol = Math.max(1, tBuy+tSell), maxB = Math.max(...fp.map(b=>Math.max(b.buy_vol,b.sell_vol)), 1);
  document.getElementById('panel-3').innerHTML = `
    <div class="fp-summary"><span class="neg">SELL ${Math.round(tSell)}</span><span class="${tBuy-tSell>=0?'pos':'neg'}">Δ ${tBuy-tSell>=0?'+':''}${Math.round(tBuy-tSell)}</span><span class="pos">BUY ${Math.round(tBuy)}</span></div>
    <div class="fp-balance"><div style="width:${((tSell/tVol)*100).toFixed(1)}%;background:var(--red)"></div><div style="width:${((tBuy/tVol)*100).toFixed(1)}%;background:var(--green)"></div></div>
    ${fp.map(b => {
      const sv = Number(b.sell_vol||0), bv = Number(b.buy_vol||0), isN = Math.abs(b.mitte-m.kurs)/m.kurs < 0.0035;
      const isI = (bv>sv*2.5&&bv>maxB*0.25)||(sv>bv*2.5&&sv>maxB*0.25);
      return `<div class="fp-row ${b.is_poc?'poc-row':(isN?'live-row':'')}">
        <span style="color:${b.is_poc?t.gold:(isN?t.cyan:'var(--muted)')};font-weight:${b.is_poc||isN?800:500}">${fmt(b.mitte,1)}${b.is_poc?'★':(isN?'◀':'')}</span>
        <div class="fp-sell-wrap"><div class="fp-sell" style="width:${(sv/maxB)*100}%"></div></div>
        <div class="fp-buy-wrap"><div class="fp-buy" style="width:${(bv/maxB)*100}%"></div></div>
        <span class="${isI?'fp-imb':(b.delta>=0?'pos':'neg')}" style="text-align:right;font-weight:800">${b.delta>=0?'+':''}${Math.round(b.delta)}</span></div>`;
    }).join('')}`;

  const bPos = DATA.broker_positionen || [], bOrd = DATA.broker_open_orders || [], alList = DATA.alerts || [];
  document.getElementById('panel-4').innerHTML = `
    <div class="kv"><span class="mut">ORB15-TOPF (${orbPct}%)</span><span class="gld" style="font-weight:800">${fmt(DATA.orb15_topf_usd,0)} $</span></div>
    <div class="sec-title">ALPACA POSITIONEN (${bPos.length})</div>
    ${bPos.length===0?'<div class="mut" style="font-size:8.8px">Keine offenen Positionen.</div>':`<table><tr><th>Sym</th><th>Qty</th><th>G/V</th><th></th></tr>${bPos.map(p=>`<tr><td style="font-weight:800">${p.symbol}${orbSet.has(p.symbol)?' <span class="pill-gold">ORB</span>':''}</td><td>${fmtQty(p.qty)}</td><td class="${p.unrealized_pl>=0?'pos':'neg'}" style="font-weight:800">${p.unrealized_pl>=0?'+':''}${fmt(p.unrealized_pl)}$</td><td style="text-align:right"><button class="x-btn" onclick="closeAlpacaPosition('${p.symbol}')">×</button></td></tr>`).join('')}</table>`}
    <div class="sec-title">OFFENE ORDERS (${bOrd.length})</div>
    ${bOrd.length===0?'<div class="mut" style="font-size:8.8px">Keine offenen Orders.</div>':`<table><tr><th>Order</th><th>Typ</th><th>Px</th><th></th></tr>${bOrd.map(o=>`<tr><td style="font-weight:800;color:${o.side==='buy'?'var(--green)':'var(--red)'}">${o.side.toUpperCase()} ${fmtQty(o.qty)} ${o.symbol}</td><td class="mut">${o.type}</td><td>${(o.stop_price||o.limit_price)?fmt(o.stop_price||o.limit_price):'MKT'}</td><td style="text-align:right"><button class="x-btn" onclick="cancelAlpacaOrder('${o.id}','${o.symbol}')">×</button></td></tr>`).join('')}</table>`}
    <div class="sec-title">PREIS-ALARME (${alList.length})</div>
    ${alList.length===0?'<div class="mut" style="font-size:8.5px">Befehl: <code>ALERT QQQ 515</code> oder 🔔 bei Wal.</div>':alList.map(a=>`<div class="kv" style="font-size:8.8px"><span class="acc" style="cursor:pointer" onclick="selectAsset('${a.symbol}')">🔔 <b>${a.symbol}</b> ${a.dir==='ABOVE'?'▲':'▼'} ${fmt(a.price)}$</span><button class="x-btn" onclick="deletePriceAlert('${a.id}')">×</button></div>`).join('')}`;

  const nahC = (m.waende||[]).filter(w=>Math.abs(Number(w.abstand_pct||0))<=0.5).length;
  document.getElementById('p5-count').textContent = `${(m.waende||[]).length} AKTIV • ${nahC} NAH`;
  document.getElementById('panel-5').innerHTML = `<table><tr><th>Typ</th><th>Quelle</th><th>Mitte</th><th>Abst.</th><th>Str</th></tr>${(m.waende||[]).map(w=>{const n=Math.abs(Number(w.abstand_pct||0))<=0.5;return `<tr style="${n?'background:rgba(56,189,248,0.10)':''}"><td><span class="${w.typ==='Sup'?'pill-ok':'pill-warn'}">${w.typ}</span></td><td>${w.quelle}${n?' <span class="pill-info">NAH</span>':''}</td><td style="font-weight:700">${fmt(w.mitte)}</td><td class="${w.abstand_pct>=0?'neg':'pos'}">${w.abstand_pct>=0?'+':''}${fmt(w.abstand_pct)}%</td><td class="gld">${'●'.repeat(w.staerke)}</td></tr>`;}).join('')}</table>`;

  const eq = DATA.equity_punkte || [100000];
  let chartSvgHtml = '';
  if (panel6Mode === 'DD') {
    let pk = eq[0];
    const dds = eq.map(v => { pk = Math.max(pk, v); return ((v - pk) / Math.max(1, pk)) * 100.0; });
    const minDd = Math.min(-2.0, ...dds) * 1.15;
    const pts = dds.map((v, i) => `${((i/Math.max(1,dds.length-1))*280).toFixed(1)},${(6 + (v / minDd) * 60).toFixed(1)}`).join(' ');
    chartSvgHtml = `<svg viewBox="0 0 280 74" style="width:100%;height:50px;margin-top:2px;background:var(--chart-bg);border:1px solid var(--border);border-radius:3px;">
      <polygon fill="rgba(244,63,94,0.28)" points="0,6 ${pts} 280,6"/>
      <polyline fill="none" stroke="${t.red}" stroke-width="1.8" points="${pts}"/>
      <text x="6" y="68" fill="#fb7185" font-size="9" font-family="monospace">Max DD: ${Math.min(...dds).toFixed(2)}% | Aktuell: ${dds[dds.length-1].toFixed(2)}%</text></svg>`;
  } else {
    const mnE = Math.min(...eq)*0.999, mxE = Math.max(...eq)*1.001;
    const pts = eq.map((v,i)=>`${((i/Math.max(1,eq.length-1))*280).toFixed(1)},${(66-((v-mnE)/((mxE-mnE)||1))*56).toFixed(1)}`).join(' ');
    chartSvgHtml = `<svg viewBox="0 0 280 74" style="width:100%;height:50px;margin-top:2px;background:var(--chart-bg);border:1px solid var(--border);border-radius:3px;">
      <polygon fill="rgba(16,185,129,0.22)" points="0,72 ${pts} 280,72"/>
      <polyline fill="none" stroke="${t.green}" stroke-width="2" points="${pts}"/></svg>`;
  }
  const spSyms = ['BTC/USD','QQQ','DIA','IBIT','GLD','NVDA'].filter(s=>DATA.maerkte[s]);
  document.getElementById('panel-6').innerHTML = `
    <div class="gauges">${gaugeSvg(DATA.win_rate||0,`${DATA.win_rate||0}%`,'Win-Rate',t.green)}${gaugeSvg(DATA.hebel_auslastung_pct??0,`${Number(DATA.aktueller_hebel||0).toFixed(2)}x`,`Hebel/${Number(DATA.max_overnight_hebel||1).toFixed(1)}x`,t.cyan)}${gaugeSvg(m.treiber_score||0,`${m.treiber_score||0}%`,'Score',t.gold)}</div>
    ${chartSvgHtml}
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:3px;margin-top:4px;">${spSyms.map(s=>miniSparkSvg(s,t.green,t.red)).join('')}</div>`;

  if (panel7Tab === 'STATS') {
    const st = DATA.journal_stats || {total:0,pf:0,wr:0,exp:0,avg_w:0,avg_l:0,v8_pnl:0,orb_pnl:0,by_strat:[]};
    document.getElementById('panel-7').innerHTML = `
      <div class="sec-title" style="margin-top:0">80/20 PNL-AUFTEILUNG</div>
      <div class="kv"><span class="mut">80% QUANT v8 KERN</span><span class="${st.v8_pnl>=0?'pos':'neg'}" style="font-weight:800">${st.v8_pnl>=0?'+':''}${fmt(st.v8_pnl)} $</span></div>
      <div class="kv"><span class="mut">20% ORB15 SATELLIT</span><span class="${st.orb_pnl>=0?'pos':'neg'}" style="font-weight:800">${st.orb_pnl>=0?'+':''}${fmt(st.orb_pnl)} $</span></div>
      <div class="sec-title">JOURNAL-KENNZAHLEN (${st.total})</div>
      <div class="kv"><span class="mut">PROFIT FACTOR / WR</span><span class="acc" style="font-weight:800">${fmt(st.pf)} | ${st.wr}%</span></div>
      <div class="kv"><span class="mut">Ø WIN / Ø LOSS</span><span><b class="pos">+${fmt(st.avg_w)}$</b> / <b class="neg">${fmt(st.avg_l)}$</b></span></div>
      <table><tr><th>Engine</th><th>N</th><th>WR</th><th>PF</th><th>Summe</th></tr>
        ${(st.by_strat||[]).map(b=>`<tr><td style="font-weight:700">${b.name.replace('_LONG','')}</td><td>${b.n}</td><td>${b.wr}%</td><td class="${b.pf>=1.2?'pos':'gld'}">${fmt(b.pf)}</td><td class="${b.sum>=0?'pos':'neg'}" style="font-weight:800">${b.sum>=0?'+':''}${fmt(b.sum,0)}$</td></tr>`).join('')}</table>`;
  } else {
    const fl = ['QQQ','DIA','IBIT','GLD'].filter(s=>DATA.maerkte[s]);
    document.getElementById('panel-7').innerHTML = `
      <div class="sec-title" style="margin-top:0">ORB15 FOKUS-UPDATE</div>
      <div class="focus-grid">${fl.map(s=>{const fm=DATA.maerkte[s],c=fm.chg_24h??0;return `<div class="focus-card" onclick="selectAsset('${s}')"><div><div style="font-weight:800;color:var(--accent);font-size:8.8px">${s}</div><div style="font-weight:800;font-size:9.8px">${fmt(fm.kurs)}</div></div><div class="${c>=0?'pos':'neg'}" style="font-weight:800;font-size:8.8px">${c>=0?'▲':'▼'} ${Math.abs(c).toFixed(2)}%</div></div>`;}).join('')}</div>
      <div class="sec-title">TRADE-JOURNAL (${(DATA.journal||[]).length})</div>
      ${!(DATA.journal||[]).length?'<div class="mut" style="font-size:8.8px">Noch keine abgeschlossenen Trades.</div>':`<table><tr><th>Zeit</th><th>Markt</th><th>Exit</th><th>PnL</th></tr>${(DATA.journal||[]).slice(0,10).map(j=>`<tr title="${j.grund}"><td class="mut">${j.zeit}</td><td><span class="${j.tag==='TP'?'pill-gold':(j.pnl_usd>=0?'pill-ok':'pill-warn')}">${j.symbol}</span></td><td>${fmt(j.ausstieg)}</td><td class="${j.pnl_usd>=0?'pos':'neg'}" style="font-weight:800">${j.pnl_usd>=0?'+':''}${fmt(j.pnl_usd)}</td></tr>`).join('')}</table>`}`;
  }

  if (radarFilter === 'ORB15') {
    const sc = DATA.orb15_scanner || {date:'-',status:'Lädt...',rows:[]};
    document.getElementById('panel-8').innerHTML = `
      <div class="kv" style="margin-bottom:3px;"><span class="mut">23-TICKER SIP (${sc.date}) • Klick=Chart</span><span class="gld" style="font-weight:800">${sc.status}</span></div>
      <table><tr><th>Sym</th><th>Side</th><th>Stat</th><th>RVOL</th><th>SOT</th><th>Body</th><th>Trig</th></tr>
        ${(sc.rows||[]).map(r=>`<tr class="clickable" style="${r.status==='QUAL!'?'background:rgba(251,191,36,0.10)':''}" onclick="loadAndSelectSymbol('${r.sym}')">
          <td style="font-weight:800;color:${DATA.maerkte[r.sym]?'var(--cyan)':'var(--text)'}">${r.sym}</td>
          <td class="${r.side==='LONG'?'pos':'neg'}" style="font-weight:700">${r.side}</td>
          <td><span class="${r.status==='QUAL!'?'pill-gold':'mut'}">${r.status}</span></td>
          <td class="${r.rvol>=1.4?'pos':'mut'}">${r.rvol}</td><td class="${r.sot>=1.4?'pos':'mut'}">${r.sot}</td>
          <td>${r.bp}%</td><td style="font-weight:700">${fmt(r.trig)}</td></tr>`).join('')}</table>`;
  } else {
    let rad = DATA.v3_radar || [];
    if (radarFilter === 'SIG') rad = rad.filter(r=>r.badge==='SIGNAL!');
    if (radarFilter === 'LONG') rad = rad.filter(r=>r.badge==='LONG');
    document.getElementById('panel-8').innerHTML = rad.length===0 ? '<div class="mut">Keine Treffer.</div>'
      : `<table><tr><th>Markt / Engine</th><th>Status</th><th>D1-Diagnose</th></tr>${rad.map(r=>`<tr class="clickable" style="${r.symbol===activeSym?'background:var(--accent-soft)':(r.badge==='SIGNAL!'?'background:rgba(251,191,36,0.09)':'')}" onclick="loadAndSelectSymbol('${r.symbol}')" title="${r.full_info}"><td style="font-weight:800;color:${DATA.maerkte[r.symbol]?'var(--cyan)':'var(--text)'};white-space:nowrap">${r.symbol} <span class="mut" style="font-size:7.8px">${r.strategie.replace('_LONG','')}</span></td><td><span class="${r.cls}">${r.badge}</span></td><td class="mut" style="font-size:8.6px">${r.info}</td></tr>`).join('')}</table>`;
  }

  document.getElementById('p9-score').textContent = `${m.treiber_score||0}/100`;
  document.getElementById('panel-9').innerHTML = `
    <div style="display:flex;align-items:center;gap:6px;margin-bottom:4px;">
      ${gaugeSvg(m.treiber_score||0, (m.treiber_score||0)>=70?'BULL':((m.treiber_score||0)<=35?'BEAR':'NEUTRAL'), m.symbol, (m.treiber_score||0)>=70?t.green:((m.treiber_score||0)<=35?t.red:t.gold))}
      <div style="flex:1">
        <div class="kv"><span class="mut">D1 EMA21</span><span class="${m.daily_trend_ok?'pos':'neg'}" style="font-weight:800">${m.daily_trend_ok?'ÜBER ▲':'UNTER ▼'}</span></div>
        <div class="kv"><span class="mut">EMA 9/21</span><span class="${m.ema9>m.ema21?'pos':'neg'}" style="font-weight:800">${m.ema9>m.ema21?'BULL':'BEAR'}</span></div>
        <div class="kv"><span class="mut">RSI (14)</span><span class="acc" style="font-weight:800">${m.rsi}</span></div>
      </div></div>
    <table><tr><th>1H</th><th>4H</th><th>24H</th><th>Cat-SL</th></tr><tr><td class="${m.chg_1h>=0?'pos':'neg'}" style="font-weight:700">${m.chg_1h}%</td><td class="${m.chg_4h>=0?'pos':'neg'}" style="font-weight:700">${m.chg_4h}%</td><td class="${m.chg_24h>=0?'pos':'neg'}" style="font-weight:700">${m.chg_24h}%</td><td class="gld" style="font-weight:800">-${m.q2_cat_sl_pct??6}%</td></tr></table>`;

  renderPanel10(m);

  if (panel11Tab === 'CLUSTER') {
    const cl = DATA.cluster_risiko || [];
    document.getElementById('panel-11').innerHTML = `<div class="kv" style="margin-bottom:3px;"><span class="mut">v8-BASIS (80%)</span><span class="acc" style="font-weight:800">${fmt((DATA.gesamt_wert||0)*(1-(DATA.orb15_allocation??0.2)),0)} $</span></div>` +
      cl.map(c => { const col = c.fill_pct>=80?t.red:(c.fill_pct>=50?t.gold:t.green);
        return `<div class="bar-row"><div class="bar-label"><span style="font-weight:700">${c.cluster}<span class="mut" style="font-size:7.8px">${c.symbols.length?' ('+c.symbols.join(',')+')':''}</span></span><span style="color:${col};font-weight:800">${c.used_pct}%/${c.cap_pct}%</span></div><div class="bar-bg"><div class="bar-fill" style="width:${Math.max(2,c.fill_pct)}%;background:${col}"></div></div></div>`;
      }).join('');
  } else {
    const mk = DATA.makro || {dxy:DATA.dxy||{kurs:100,sma50:100,makro_ok:true},vix:{kurs:0,regime:'-'},us10y:{kurs:0},fng:{value:50,label:'-'}};
    const ddA = Math.abs(Math.min(0, Number(DATA.drawdown_pct||0)));
    document.getElementById('panel-11').innerHTML = `
      <div class="kv"><span class="mut">DXY / SMA50</span><span class="${mk.dxy.makro_ok?'pos':'neg'}" style="font-weight:800">${mk.dxy.kurs} / ${mk.dxy.sma50}</span></div>
      <div class="kv"><span class="mut">VIX / US 10Y</span><span class="${mk.vix.regime==='RUHIG'?'pos':(mk.vix.regime==='ERHÖHT'?'gld':'neg')}" style="font-weight:800">${mk.vix.kurs} (${mk.vix.regime}) | ${mk.us10y.kurs}%</span></div>
      <div class="kv"><span class="mut">FEAR &amp; GREED</span><span class="${mk.fng.value>=55?'pos':(mk.fng.value<=35?'neg':'gld')}" style="font-weight:800">${mk.fng.value}/100 (${mk.fng.label})</span></div>
      <div class="kv"><span class="mut">REG-T BP</span><span class="pos" style="font-weight:800">${fmt(DATA.broker_regt_bp||0,0)} $</span></div>
      <div class="bar-row" style="margin-top:3px"><div class="bar-label"><span>DD zu Kill-Switch (-21,5%)</span><span class="${ddA>=10?'neg':'acc'}" style="font-weight:800">-${fmt(ddA,2)}%</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:${Math.max(3,Math.min(100,(ddA/21.5)*100))}%;background:${ddA>=10?t.red:(ddA>=5?t.gold:t.green)}"></div></div></div>`;
  }

  renderPanel12();
  syncSipSubscriptions();

  Object.entries(scrollState).forEach(([id, top]) => { const el = document.getElementById(id); if (el) el.scrollTop = top; });
  renderActiveChartView();
}

const mainCanvas = document.getElementById('mainChart');
mainCanvas.addEventListener('mousedown', e => { isDragging = true; dragStartX = e.clientX; dragStartOffset = panOffset; mainCanvas.style.cursor = 'grabbing'; });
window.addEventListener('mouseup', () => { if (isDragging) { isDragging = false; mainCanvas.style.cursor = 'crosshair'; } });
mainCanvas.addEventListener('mousemove', e => {
  const m = DATA.maerkte[activeSym], allC = (m && m.kerzen_tf) ? m.kerzen_tf[activeTf] : [];
  if (!allC || !allC.length) return;
  const rect = mainCanvas.getBoundingClientRect(), usableW = rect.width - 80;
  if (isDragging) { panOffset = Math.round(dragStartOffset + (e.clientX - dragStartX) * (visibleCandles / Math.max(100, usableW))); renderChart(m); return; }
  const count = Math.min(allC.length, visibleCandles), idx = Math.floor(((e.clientX - rect.left - 10) / usableW) * count);
  hoverY = e.clientY - rect.top;
  if (idx >= 0 && idx < count) { hoverIdx = idx; renderChart(m); }
});
mainCanvas.addEventListener('mouseleave', () => { if (!isDragging) { hoverIdx = -1; hoverY = -1; renderChart(DATA.maerkte[activeSym]); } });
mainCanvas.addEventListener('dblclick', () => { panOffset = 0; visibleCandles = 65; savePrefs(); renderChart(DATA.maerkte[activeSym]); });
mainCanvas.addEventListener('wheel', e => { e.preventDefault(); visibleCandles = Math.max(20, Math.min(160, visibleCandles + (e.deltaY > 0 ? 10 : -10))); savePrefs(); hoverIdx = -1; renderChart(DATA.maerkte[activeSym]); }, { passive:false });

document.addEventListener('keydown', e => {
  if (document.activeElement === cmdInput || document.getElementById('orderModal').classList.contains('open')) {
    if (e.key === 'Escape') closeOrderModal();
    return;
  }
  if (e.key === 'F1') { e.preventDefault(); handleCommand('HELP'); }
  if (e.key === 'F2') { e.preventDefault(); showEmas = !showEmas; renderActiveChartView(); }
  if (e.key === 'F3') { e.preventDefault(); if (SYMBOLS.length) selectAsset(SYMBOLS[(SYMBOLS.indexOf(activeSym)+1)%SYMBOLS.length]); }
  if (e.key === 'F4') { e.preventDefault(); const o=['5m','15m','1h','4h']; setTf(o[(o.indexOf(activeTf)+1)%o.length]); }
  if (e.key === 'F5') { e.preventDefault(); cmdInput.focus(); }
  if (e.key === 'F6') { e.preventDefault(); toggleQuad(); }
  if (e.key === 'F7') { e.preventDefault(); cycleTheme(); }
  if (e.key === 'F8') { e.preventDefault(); toggleSound(); }
  if (e.key === 'F9') { e.preventDefault(); toggleLive(); }
  if (e.key === 'F10') { e.preventDefault(); openOrderModal(); }
  if (e.key === 'F11') { e.preventDefault(); if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(()=>{}); else document.exitFullscreen().catch(()=>{}); }
});

window.addEventListener('resize', () => renderActiveChartView());

applyThemeUi();
document.getElementById('sound-label').textContent = `Ping: ${soundEnabled ? 'AN' : 'AUS'}`;
['5m','15m','1h','4h'].forEach(k => document.getElementById('tf-'+k).classList.toggle('active', k===activeTf));
setPanel6Mode(panel6Mode); setPanel7Tab(panel7Tab); setPanel11Tab(panel11Tab); setEventTab(eventTab); setRadarFilter(radarFilter);
renderAll();
connectCryptoWebSocket();
connectAlpacaSipWebSocket();
fetchLiveTick();
</script>
</body>
</html>
"""


class LiveTerminalHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, obj: dict):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith("/api/live"):
            with _LIVE_SNAPSHOT_LOCK:
                payload = _LIVE_SNAPSHOT_JSON
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/" or self.path.startswith("/index.html"):
            with _LIVE_SNAPSHOT_LOCK:
                initial_json = (_LIVE_SNAPSHOT_JSON.decode("utf-8") or "{}").replace("</", "<\\/")
            html = (
                HTML_TEMPLATE
                .replace('"__DATA_JSON__"', initial_json)
                .replace('"__ALPACA_KEY__"', json.dumps(ALPACA_KEY or ""))
                .replace('"__ALPACA_SECRET__"', json.dumps(ALPACA_SECRET or ""))
                .encode("utf-8")
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        global _LAST_WHALE_DISCORD_TS
        length = int(self.headers.get("Content-Length", "0") or "0")
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        except Exception:
            self._send_json(400, {"ok": False, "msg": "Ungültiges JSON"})
            return

        if self.path == "/api/load_symbol":
            ok, msg = lade_symbol_dynamisch(str(body.get("symbol", "")))
            self._send_json(200 if ok else 400, {"ok": ok, "msg": msg})
            return

        if self.path == "/api/whale_discord":
            txt = str(body.get("text", "")).strip()
            if txt and (time.time() - _LAST_WHALE_DISCORD_TS) >= 30.0:
                _LAST_WHALE_DISCORD_TS = time.time()
                threading.Thread(target=_sende_discord, args=(txt,), daemon=True).start()
            self._send_json(200, {"ok": True})
            return

        if self.path == "/api/bracket_order":
            if not (ALPACA_KEY and ALPACA_SECRET):
                self._send_json(400, {"ok": False, "msg": "Alpaca Keys fehlen"})
                return
            try:
                sym = str(body["symbol"]).upper()
                side = str(body["side"]).upper()
                otype = str(body.get("order_type", "market")).lower()
                qty = int(body["qty"])
                entry, sl, tp = float(body["entry"]), float(body["sl"]), float(body["tp"])
                if qty < 1 or sl <= 0 or tp <= 0:
                    raise ValueError("Ungültige Menge / SL / TP")
                payload = {
                    "symbol": sym, "qty": str(qty), "side": "buy" if side == "LONG" else "sell",
                    "type": otype, "time_in_force": "day", "order_class": "bracket",
                    "take_profit": {"limit_price": f"{tp:.2f}"}, "stop_loss": {"stop_price": f"{sl:.2f}"},
                    "client_order_id": f"TERM_{sym}_{int(time.time())}",
                }
                if otype == "stop":
                    payload["stop_price"] = f"{entry:.2f}"
                _http_json("https://paper-api.alpaca.markets/v2/orders", headers=_alpaca_headers(), method="POST", payload=payload, timeout=8.0)
                _push_custom_event("ORB15", f"Manuelle Bracket: {side} {qty}x {sym} | SL {sl:.2f} | TP {tp:.2f}", sym=sym, price=entry)
                _aktualisiere_live_snapshot()
                self._send_json(200, {"ok": True, "msg": f"Bracket {side} {qty}x {sym} gesendet"})
            except Exception as e:
                self._send_json(500, {"ok": False, "msg": str(e)})
            return

        if self.path == "/api/alert":
            action, alerts = body.get("action"), lade_alerts()
            if action == "add":
                sym, px = str(body.get("symbol", "")), float(body.get("price", 0.0))
                if sym not in _alle_assets() or px <= 0:
                    self._send_json(400, {"ok": False, "msg": "Ungültiges Symbol oder Preis"})
                    return
                with _LIVE_SNAPSHOT_LOCK:
                    snap = json.loads(_LIVE_SNAPSHOT_JSON.decode("utf-8") or "{}")
                curr = float(((snap.get("maerkte") or {}).get(sym) or {}).get("kurs", px))
                direction = "ABOVE" if px >= curr else "BELOW"
                alerts.append({"id": f"al_{int(time.time()*1000)}", "symbol": sym, "price": round(px, 2), "dir": direction, "triggered": False})
                speichere_alerts(alerts)
                _push_custom_event("ALERT", f"Alarm gesetzt: {sym} {'▲' if direction=='ABOVE' else '▼'} {px:,.2f} $", sym=sym, price=px)
                _aktualisiere_live_snapshot()
                self._send_json(200, {"ok": True})
                return
            if action == "delete":
                speichere_alerts([a for a in alerts if a.get("id") != str(body.get("id", ""))])
            elif action == "clear_symbol":
                speichere_alerts([a for a in alerts if a.get("symbol") != str(body.get("symbol", ""))])
            elif action == "clear_all":
                speichere_alerts([])
            _aktualisiere_live_snapshot()
            self._send_json(200, {"ok": True})
            return

        if self.path == "/api/cancel_order":
            oid, sym = str(body.get("id", "")), str(body.get("symbol", ""))
            try:
                _http_json(f"https://paper-api.alpaca.markets/v2/orders/{urllib.parse.quote(oid, safe='')}", headers=_alpaca_headers(), method="DELETE", timeout=6.0)
                _push_custom_event("BOT", f"Order storniert: {sym}")
                _aktualisiere_live_snapshot()
                self._send_json(200, {"ok": True})
            except Exception as e:
                self._send_json(500, {"ok": False, "msg": str(e)})
            return

        if self.path == "/api/close_position":
            sym = str(body.get("symbol", ""))
            try:
                _http_json(f"https://paper-api.alpaca.markets/v2/positions/{urllib.parse.quote(sym, safe='')}", headers=_alpaca_headers(), method="DELETE", timeout=6.0)
                _push_custom_event("BOT", f"Position geschlossen: {sym}")
                _aktualisiere_live_snapshot()
                self._send_json(200, {"ok": True})
            except Exception as e:
                self._send_json(500, {"ok": False, "msg": str(e)})
            return

        if self.path == "/api/run_bot":
            ok, msg = starte_bot_aktion(str(body.get("action", "")))
            self._send_json(200 if ok else 409, {"ok": ok, "msg": msg})
            return

        self._send_json(404, {"ok": False, "msg": "Unbekannter Endpunkt"})

    def log_message(self, format, *args):
        return


def starte_live_server():
    url = f"http://{HOST}:{PORT}"
    print("Lade initiale Live-Daten (Alpaca SIP, Makro, L2-Orderbuch, Cluster-Caps, News)...")
    _aktualisiere_live_snapshot()
    threading.Thread(target=_background_refresh_loop, daemon=True).start()
    threading.Thread(target=_orb_scanner_loop, daemon=True).start()

    print(f"QUANT TERMINAL v8 ULTIMATE läuft auf {url} ...")
    server = ThreadingHTTPServer((HOST, PORT), LiveTerminalHandler)
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nLive-Server beendet.")
        server.server_close()


if __name__ == "__main__":
    starte_live_server()