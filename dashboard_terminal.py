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
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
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
_PREMKT_LOCK = threading.Lock()
_PREMKT_CACHE: dict = {"ts": 0.0, "stand": "-", "status": "Lädt Pre-Market...", "rows": [], "by_sym": {}}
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
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="ignore")
            msg = json.loads(err_body).get("message") or err_body
        except Exception:
            msg = err_body or str(e)
        raise RuntimeError(f"HTTP {e.code}: {msg}") from e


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

_EARN_KW = ("EARNINGS", "EPS", "QUARTERLY RESULTS", "REVENUE BEAT", "REVENUE MISS", "GUIDANCE", "Q1 ", "Q2 ", "Q3 ", "Q4 ")
_RATE_KW = ("UPGRADE", "DOWNGRADE", "PRICE TARGET", "INITIATES", "OVERWEIGHT", "UNDERWEIGHT", "OUTPERFORM")


def _aktualisiere_premarket_radar():
    if not (ALPACA_KEY and ALPACA_SECRET):
        with _PREMKT_LOCK:
            _PREMKT_CACHE["status"] = "Alpaca Keys fehlen"
        return

    headers = _alpaca_headers()
    syms_csv = ",".join(ORB_23_UNIVERSUM)
    jetzt_ny = datetime.now(ZoneInfo("America/New_York"))
    heute_ny = jetzt_ny.date()

    try:
        snap = _http_json(
            f"https://data.alpaca.markets/v2/stocks/snapshots?symbols={syms_csv}&feed=sip",
            headers=headers,
            timeout=8.0,
        )
    except Exception as e:
        with _PREMKT_LOCK:
            _PREMKT_CACHE["status"] = f"Snap-Fehler: {str(e)[:26]}"
        return

    # Pre-Market 5m-Bars ab 04:00 NY-Zeit für PM-Volumen, PMH und PML
    pm_stats: dict[str, dict] = {}
    try:
        pm_start_utc = datetime(heute_ny.year, heute_ny.month, heute_ny.day, 4, 0, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
        pm_end_utc = datetime(heute_ny.year, heute_ny.month, heute_ny.day, 9, 30, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
        params = urllib.parse.urlencode({
            "symbols": syms_csv,
            "timeframe": "5Min",
            "start": pm_start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": pm_end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": "10000",
            "adjustment": "all",
            "feed": "sip",
        })
        bars_res = _http_json(f"https://data.alpaca.markets/v2/stocks/bars?{params}", headers=headers, timeout=8.0)
        for sym, b_list in (bars_res.get("bars") or {}).items():
            if not b_list:
                continue
            pm_vol = sum(float(b.get("v", 0.0) or 0.0) for b in b_list)
            pmh = max(float(b.get("h", 0.0) or 0.0) for b in b_list)
            pml = min(float(b.get("l", 0.0) or 0.0) for b in b_list if float(b.get("l", 0.0) or 0.0) > 0)
            pm_stats[sym] = {"pm_vol": int(pm_vol), "pmh": round(pmh, 2), "pml": round(pml, 2)}
    except Exception:
        pass

    # Frische News / Earnings der letzten 18 Stunden für alle 23 Ticker
    news_by_sym: dict[str, dict] = {}
    try:
        since_iso = (datetime.now(timezone.utc) - timedelta(hours=18)).strftime("%Y-%m-%dT%H:%M:%SZ")
        n_params = urllib.parse.urlencode({"symbols": syms_csv, "start": since_iso, "limit": "50"})
        n_items = (_http_json(f"https://data.alpaca.markets/v1beta1/news?{n_params}", headers=headers, timeout=6.0)).get("news") or []
        for it in n_items:
            hl = str(it.get("headline", "")).strip()
            hl_up = hl.upper()
            tag = "EARN" if any(k in hl_up for k in _EARN_KW) else ("RATE" if any(k in hl_up for k in _RATE_KW) else "NEWS")
            prio = 3 if tag == "EARN" else (2 if tag == "RATE" else 1)
            for s in (it.get("symbols") or []):
                s_up = str(s).upper()
                if s_up not in ORB_23_UNIVERSUM:
                    continue
                cur = news_by_sym.get(s_up)
                if cur is None:
                    news_by_sym[s_up] = {"count": 1, "tag": tag, "prio": prio, "headline": hl}
                else:
                    cur["count"] += 1
                    if prio > cur["prio"]:
                        cur["tag"], cur["prio"], cur["headline"] = tag, prio, hl
    except Exception:
        pass

    rows, by_sym = [], {}
    for sym in ORB_23_UNIVERSUM:
        item = snap.get(sym) or {}
        prev_b = item.get("prevDailyBar") or {}
        day_b = item.get("dailyBar") or {}
        tr = item.get("latestTrade") or {}
        q = item.get("latestQuote") or {}

        prev_c = float(prev_b.get("c", 0.0) or 0.0)
        bid, ask = float(q.get("bp", 0.0) or 0.0), float(q.get("ap", 0.0) or 0.0)
        last_p = float(tr.get("p", 0.0) or 0.0) or float(day_b.get("c", 0.0) or 0.0)
        px = round((bid + ask) / 2.0, 2) if (bid > 0 and ask > 0 and ((ask - bid) / bid) < 0.015 and jetzt_ny.time() < dt_time(9, 30)) else round(last_p, 2)
        if prev_c <= 0 or px <= 0:
            continue

        gap_pct = round(((px - prev_c) / prev_c) * 100.0, 2)
        spread_pct = round(((ask - bid) / bid) * 100.0, 2) if (bid > 0 and ask > 0) else 0.0
        pm = pm_stats.get(sym) or {}
        pm_vol = int(pm.get("pm_vol", 0))
        pmh = pm.get("pmh")
        pml = pm.get("pml")

        ninfo = news_by_sym.get(sym) or {"count": 0, "tag": "-", "prio": 0, "headline": ""}
        cat_tag = ninfo["tag"]
        abs_gap = abs(gap_pct)

        if cat_tag == "EARN":
            status, rank = "EARN ⚠", 0
        elif abs_gap >= 1.50 or (abs_gap >= 0.80 and ninfo["count"] > 0) or (abs_gap >= 0.80 and pm_vol >= 250_000):
            status, rank = "IN PLAY!", 1
        elif abs_gap >= 1.00:
            status, rank = "GAP", 2
        elif ninfo["count"] > 0:
            status, rank = "NEWS", 3
        else:
            status, rank = "RUHIG", 4

        row = {
            "sym": sym,
            "px": px,
            "prev_c": round(prev_c, 2),
            "gap_pct": gap_pct,
            "spread_pct": spread_pct,
            "pm_vol": pm_vol,
            "pmh": pmh,
            "pml": pml,
            "cat": cat_tag,
            "news_n": ninfo["count"],
            "headline": ninfo["headline"],
            "status": status,
            "rank": rank,
        }
        rows.append(row)
        by_sym[sym] = row

    rows.sort(key=lambda r: (r["rank"], -abs(r["gap_pct"])))
    in_play_n = sum(1 for r in rows if r["status"] in ("IN PLAY!", "EARN ⚠"))
    stand_de = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M")

    with _PREMKT_LOCK:
        _PREMKT_CACHE.update({
            "ts": time.time(),
            "stand": stand_de,
            "status": f"{in_play_n} IN PLAY / {len(rows)} OK",
            "rows": rows,
            "by_sym": by_sym,
        })


def _premarket_radar_loop():
    while True:
        try:
            _aktualisiere_premarket_radar()
        except Exception:
            pass
        aktiv, _, _ = aktuelle_us_session()
        time.sleep(60.0 if aktiv else 240.0)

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


STATE_DATEIEN = ("alpaca_account.json", "alpaca_journal.csv", "bot_telemetry.json", "orb_state.json")


def sync_git_im_hintergrund():
    if time.time() - _GIT_SYNC["ts"] < 60.0:
        return
    _GIT_SYNC["ts"] = time.time()

    def _w():
        try:
            res = subprocess.run(
                ["git", "fetch", "origin", "+refs/heads/bot-state:refs/remotes/origin/bot-state"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if res.returncode != 0:
                _GIT_SYNC["status"] = "Lokal aktiv"
                return
            for fname in STATE_DATEIEN:
                show = subprocess.run(
                    ["git", "show", f"origin/bot-state:{fname}"],
                    capture_output=True, timeout=6, check=False,
                )
                if show.returncode == 0 and show.stdout:
                    alt = b""
                    if os.path.exists(fname):
                        try:
                            with open(fname, "rb") as f:
                                alt = f.read()
                        except Exception:
                            alt = b""
                    if show.stdout != alt:
                        tmp_path = f"{fname}.sync.tmp"
                        with open(tmp_path, "wb") as f:
                            f.write(show.stdout)
                        os.replace(tmp_path, fname)
            _GIT_SYNC["status"] = "State Sync OK"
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

def berechne_state_sync_audit(
    aktive_bot_positionen: list[dict],
    broker_positionen: list[dict],
    broker_quelle: str,
    orb_geschuetzt: set[str],
) -> dict:
    if broker_quelle != "Alpaca Live":
        return {"checked": False, "ok": True, "diffs": []}

    def _norm(s: str) -> str:
        return s.replace("/", "").upper()

    orb_norm = {_norm(s) for s in orb_geschuetzt}
    loc_map: dict[str, float] = {}
    for p in aktive_bot_positionen:
        k = _norm(str(p.get("symbol", "")))
        if k and k not in orb_norm:
            loc_map[k] = loc_map.get(k, 0.0) + abs(float(p.get("units", 0.0)))

    brk_map: dict[str, float] = {}
    for p in broker_positionen:
        k = _norm(str(p.get("symbol", "")))
        if k and k not in orb_norm:
            brk_map[k] = brk_map.get(k, 0.0) + abs(float(p.get("qty", 0.0)))

    diffs = []
    for k in sorted(set(loc_map) | set(brk_map)):
        lq, bq = loc_map.get(k, 0.0), brk_map.get(k, 0.0)
        if lq == 0.0 and bq > 0.0:
            diffs.append(f"{k}: auf Alpaca ({bq:.4g}), fehlt in v8-JSON")
        elif bq == 0.0 and lq > 0.0:
            diffs.append(f"{k}: in v8-JSON ({lq:.4g}), auf Alpaca = 0")
        elif max(lq, bq) > 0 and abs(lq - bq) / max(lq, bq) > 0.02:
            diffs.append(f"{k}: v8={lq:.4g} vs Alpaca={bq:.4g}")

    return {"checked": True, "ok": len(diffs) == 0, "diffs": diffs}


def bewege_sl_auf_breakeven(sym: str) -> tuple[bool, str]:
    if not (ALPACA_KEY and ALPACA_SECRET):
        return False, "Alpaca Keys fehlen"
    hdrs = _alpaca_headers()
    pos = _http_json(
        f"https://paper-api.alpaca.markets/v2/positions/{urllib.parse.quote(sym, safe='')}",
        headers=hdrs,
        timeout=6.0,
    )
    if str(pos.get("asset_class", "")).lower() == "crypto":
        return False, "Alpaca erlaubt für Krypto keine nativen Stop-Orders (Cat-SL läuft über v8)."

    entry = round(float(pos.get("avg_entry_price", 0.0)), 2)
    curr = float(pos.get("current_price", 0.0))
    side = str(pos.get("side", "long")).lower()
    qty = abs(float(pos.get("qty", 0.0)))
    exit_side = "sell" if side == "long" else "buy"

    if side == "long" and curr <= entry:
        return False, f"{sym} noch nicht im Plus (Live {curr:.2f} $ ≤ Entry {entry:.2f} $)."
    if side == "short" and curr >= entry:
        return False, f"{sym} noch nicht im Plus (Live {curr:.2f} $ ≥ Entry {entry:.2f} $)."

    raw_ord = _http_json("https://paper-api.alpaca.markets/v2/orders?status=open&nested=true&limit=100", headers=hdrs, timeout=6.0)
    stop_order = None
    for o in (raw_ord if isinstance(raw_ord, list) else []):
        if str(o.get("symbol", "")).upper() != sym.upper():
            continue
        kandidaten = [o] + list(o.get("legs") or [])
        for cand in kandidaten:
            if str(cand.get("side", "")).lower() == exit_side and str(cand.get("type", "")).lower() in ("stop", "stop_limit"):
                stop_order = cand
                break
        if stop_order:
            break

    if stop_order:
        patch_body = {"stop_price": f"{entry:.2f}"}
        if str(stop_order.get("type", "")).lower() == "stop_limit":
            lmt = round(entry * (0.999 if exit_side == "sell" else 1.001), 2)
            patch_body["limit_price"] = f"{lmt:.2f}"
        _http_json(
            f"https://paper-api.alpaca.markets/v2/orders/{urllib.parse.quote(str(stop_order['id']), safe='')}",
            headers=hdrs,
            method="PATCH",
            payload=patch_body,
            timeout=6.0,
        )
        _push_custom_event("BOT", f"SL auf Breakeven: {sym} @ {entry:.2f} $", sym=sym, price=entry)
        return True, f"Stop-Loss für {sym} auf Breakeven ({entry:.2f} $) gezogen."

    ganze_stk = int(math.floor(qty + 1e-9))
    if ganze_stk < 1:
        return False, f"{sym} hat nur Bruchteilsaktien ({qty}) — Alpaca braucht ≥ 1 Aktie für Stop-Orders."

    _http_json(
        "https://paper-api.alpaca.markets/v2/orders",
        headers=hdrs,
        method="POST",
        payload={
            "symbol": sym.upper(),
            "qty": str(ganze_stk),
            "side": exit_side,
            "type": "stop",
            "stop_price": f"{entry:.2f}",
            "time_in_force": "gtc",
            "client_order_id": f"BE_{sym.upper()}_{int(time.time())}",
        },
        timeout=6.0,
    )
    _push_custom_event("BOT", f"Breakeven-Stop erstellt: {ganze_stk}x {sym} @ {entry:.2f} $", sym=sym, price=entry)
    return True, f"Neuer Breakeven-Stop für {ganze_stk}x {sym} @ {entry:.2f} $ gesetzt."


def teilverkauf_position(sym: str, pct: int = 50) -> tuple[bool, str]:
    if not (ALPACA_KEY and ALPACA_SECRET):
        return False, "Alpaca Keys fehlen"
    pct = max(10, min(95, int(pct)))
    try:
        _http_json(
            f"https://paper-api.alpaca.markets/v2/positions/{urllib.parse.quote(sym, safe='')}?percentage={pct}",
            headers=_alpaca_headers(),
            method="DELETE",
            timeout=6.0,
        )
    except Exception as e:
        return False, f"{e} (Hinweis: Falls eine offene SL/TP-Order die Stücke blockiert, diese erst stornieren.)"
    _push_custom_event("TP", f"{pct}% Teilverkauf ausgelöst: {sym}", sym=sym)
    return True, f"{pct}% Teilgewinn für {sym} per Market-Order gesendet."
def lade_terminal_daten() -> dict:
    sync_git_im_hintergrund()
    jetzt_de = datetime.now(ZoneInfo("Europe/Berlin"))
    _, us_hauptboerse, session_name = aktuelle_us_session()
    makro_info, bars_map = hole_historische_basis()
    dxy_info = makro_info["dxy"]
    slow_feeds = hole_slow_feeds()
    with _PREMKT_LOCK:
        premkt_copy = {
            "stand": _PREMKT_CACHE["stand"],
            "status": _PREMKT_CACHE["status"],
            "rows": list(_PREMKT_CACHE["rows"]),
        }
        premkt_by_sym = dict(_PREMKT_CACHE["by_sym"])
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

    broker_positionen, broker_open_orders, broker_quelle = hole_alpaca_live_positionen_und_orders(telemetrie)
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
    sync_audit = berechne_state_sync_audit(aktive_bot_positionen, broker_positionen, broker_quelle, orb_geschuetzt)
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
            "vwap": b_data.get("vwap"), "orb_box": b_data.get("orb_box"), "pdh": qd.get("pdh"), "pdl": qd.get("pdl"),"pmh": (premkt_by_sym.get(sym) or {}).get("pmh"),
"pml": (premkt_by_sym.get(sym) or {}).get("pml")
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
        "premarket_radar": premkt_copy,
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
        "sync_audit": sync_audit,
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


class LiveTerminalHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, obj: dict):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_static_file(self, filename: str, content_type: str):
        pfad = os.path.join(STATIC_DIR, filename)
        if not os.path.isfile(pfad):
            self.send_response(404)
            self.end_headers()
            return
        with open(pfad, "rb") as f:
            raw = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/live":
            with _LIVE_SNAPSHOT_LOCK:
                payload = _LIVE_SNAPSHOT_JSON
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if path == "/static/terminal.css":
            self._send_static_file("terminal.css", "text/css; charset=utf-8")
            return
        if path == "/static/terminal.js":
            self._send_static_file("terminal.js", "application/javascript; charset=utf-8")
            return
        if path == "/" or path == "/index.html":
            index_pfad = os.path.join(STATIC_DIR, "index.html")
            if not os.path.isfile(index_pfad):
                msg = b"static/index.html fehlt im Projektordner."
                self.send_response(500)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            with open(index_pfad, "r", encoding="utf-8") as f:
                tpl = f.read()
            with _LIVE_SNAPSHOT_LOCK:
                initial_json = (_LIVE_SNAPSHOT_JSON.decode("utf-8") or "{}").replace("</", r"<\/")
            html = (
                tpl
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
        if self.path == "/api/move_sl_be":
            sym = str(body.get("symbol", "")).upper()
            try:
                ok, msg = bewege_sl_auf_breakeven(sym)
                if ok:
                    _aktualisiere_live_snapshot()
                self._send_json(200 if ok else 400, {"ok": ok, "msg": msg})
            except Exception as e:
                self._send_json(500, {"ok": False, "msg": str(e)})
            return

        if self.path == "/api/partial_close":
            sym = str(body.get("symbol", "")).upper()
            pct = int(body.get("pct", 50) or 50)
            try:
                ok, msg = teilverkauf_position(sym, pct)
                if ok:
                    _aktualisiere_live_snapshot()
                self._send_json(200 if ok else 400, {"ok": ok, "msg": msg})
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
    threading.Thread(target=_premarket_radar_loop, daemon=True).start()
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