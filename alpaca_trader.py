import csv
from datetime import datetime, time as dt_time
import json
import math
import os
import time
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
import numpy as np
import pandas as pd
import yfinance as yf
from live_signals import (
    LIVE_CLUSTER_CAPS,
    LIVE_LEVERAGE,
    LIVE_MARKETS,
    berechne_v3_signal,
    pruefe_kill_switch,
)
from strategies.price_action_vp import berechne_footprint_und_waende, generiere_pa_vp_signale
from strategies.sma_crossover import sma

try:
    from satellite_orb import run_orb_satellite
except Exception as e:
    run_orb_satellite = None
    print(f"Hinweis: satellite_orb.py konnte nicht geladen werden ({e})")

load_dotenv()
WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")
ALPACA_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY")

TRADING_URL = "https://paper-api.alpaca.markets/v2"
STOCK_DATA_URL = "https://data.alpaca.markets/v2"
CRYPTO_DATA_URL = "https://data.alpaca.markets/v1beta3/crypto/us"

KONTO_DATEI = "alpaca_account.json"
JOURNAL_DATEI = "alpaca_journal.csv"
TELEMETRIE_DATEI = "bot_telemetry.json"

STARTKAPITAL = 100_000.0
V8_KAPITAL_ANTEIL = 0.80
MAX_OVERNIGHT_LEVERAGE = LIVE_LEVERAGE# 80 % Quant-v8-Kern | 20 % ORB15-Intraday-SatellitMAX_OVERNIGHT_LEVERAGE = LIVE_LEVERAGE   # 1.0x (aus live_signals.py / quant_core.py)
BASIS_TAGES_VOLA = 0.006
BASIS_MAX_POS = 0.20
MAX_OFFENE_POS = 8
CATASTROPHE_VOLA_MULT = 3.5
MAX_OVERNIGHT_SPREAD_PCT = 0.20

BASIS_CLUSTER_CAPS = LIVE_CLUSTER_CAPS
QUANT_V3_MARKETS = LIVE_MARKETS

COCKPIT_ASSETS = {
    "BTC/USD": {"yf": "BTC-USD", "cluster": "CRYPTO",   "is_crypto": True},
    "ETH/USD": {"yf": "ETH-USD", "cluster": "CRYPTO",   "is_crypto": True},
    "SOL/USD": {"yf": "SOL-USD", "cluster": "CRYPTO",   "is_crypto": True},
    "NVDA":    {"yf": "NVDA",    "cluster": "TECH_IDX", "is_crypto": False},
    "QQQM":    {"yf": "QQQ",     "cluster": "TECH_IDX", "is_crypto": False},
    "GLD":     {"yf": "GLD",     "cluster": "METALS",   "is_crypto": False},
    "SLV":     {"yf": "SLV",     "cluster": "METALS",   "is_crypto": False},
}

STRAT_MAX_TAGE = {
    "RSI2_LONG": 8,
    "TREND_LONG": 120,
}

ALLE_SLOT_KEYS = [
    f"{sym} | {st}"
    for sym, cfg in QUANT_V3_MARKETS.items()
    for st in cfg["strats"]
]


def aktuelle_us_session() -> tuple[bool, str]:
    jetzt_ny = datetime.now(ZoneInfo("America/New_York"))
    wd = jetzt_ny.weekday()
    t = jetzt_ny.time()

    if wd == 5:
        return False, "Wochenend-Pause (Samstag)"
    if wd == 6:
        if t >= dt_time(20, 0):
            return True, "Asien Overnight (24/5)"
        return False, "Wochenend-Pause (Sonntag bis 02:00 MEZ)"
    if wd == 4 and t >= dt_time(20, 0):
        return False, "Wochenend-Pause (Freitag ab 02:00 MEZ)"

    if dt_time(9, 30) <= t < dt_time(16, 0):
        return True, "US-Hauptbörse (15:30–22:00 MEZ)"
    if dt_time(4, 0) <= t < dt_time(9, 30):
        return True, "Europa / Pre-Market (10:00–15:30 MEZ)"
    if dt_time(16, 0) <= t < dt_time(20, 0):
        return True, "US After-Hours (22:00–02:00 MEZ)"
    return True, "Asien Overnight (02:00–10:00 MEZ)"


def alpaca_request(url: str, method: str = "GET", payload: dict | None = None) -> dict | list:
    if not ALPACA_KEY or not ALPACA_SECRET:
        raise RuntimeError("ALPACA_API_KEY oder ALPACA_SECRET_KEY fehlt in den Umgebungsvariablen!")

    headers = {
        "APCA-API-KEY-ID": ALPACA_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET,
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "QuantBotV8/1.0x",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        fehler_text = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Alpaca API Fehler ({e.code}): {fehler_text}") from e


def hole_aktive_orb_symbole(ny_date) -> set[str]:
    """Liest alle Symbole mit heutigen ORB15-Satelliten-Orders/Positionen direkt von Alpaca."""
    prefix = f"ORB15_{ny_date.strftime('%Y%m%d')}"
    after_iso = f"{ny_date.strftime('%Y-%m-%d')}T00:00:00Z"
    try:
        orders = alpaca_request(f"{TRADING_URL}/orders?status=all&after={after_iso}&limit=200")
        if not isinstance(orders, list):
            return set()
        aktiv = set()
        for o in orders:
            cid = o.get("client_order_id") or ""
            if not cid.startswith(prefix):
                continue
            status = o.get("status") or ""
            filled = float(o.get("filled_qty") or 0.0)
            if status in ("new", "accepted", "held", "pending_new", "partially_filled") or filled > 0:
                sym = o.get("symbol", "")
                if sym:
                    aktiv.add(sym)
        return aktiv
    except Exception as e:
        print(f"Hinweis ORB15-Schutz: {e}")
        return set()


def hole_bid_ask(symbol: str) -> tuple[float, float]:
    for url in (
        f"{STOCK_DATA_URL}/stocks/{symbol}/quotes/latest",
        f"{STOCK_DATA_URL}/stocks/{symbol}/quotes/latest?feed=iex",
    ):
        try:
            daten = alpaca_request(url)
            q = daten.get("quote", {})
            bid = float(q.get("bp", 0.0) or 0.0)
            ask = float(q.get("ap", 0.0) or 0.0)
            if bid > 0 and ask > 0:
                return bid, ask
        except Exception:
            continue
    return 0.0, 0.0


def hole_live_kurs(symbol: str, is_crypto: bool, fallback_kurs: float, us_hauptboerse: bool) -> tuple[float, str]:
    try:
        if is_crypto:
            daten = alpaca_request(f"{CRYPTO_DATA_URL}/latest/trades?symbols={symbol}")
            preis = float(daten["trades"][symbol]["p"])
            return preis, "Alpaca Crypto 24/7"

        if not us_hauptboerse:
            bid, ask = hole_bid_ask(symbol)
            if bid > 0 and ask > 0 and ((ask - bid) / bid) < 0.02:
                return round((bid + ask) / 2.0, 2), "Alpaca Overnight Mid"

        for url in (
            f"{STOCK_DATA_URL}/stocks/{symbol}/trades/latest",
            f"{STOCK_DATA_URL}/stocks/{symbol}/trades/latest?feed=iex",
        ):
            try:
                daten = alpaca_request(url)
                preis = float(daten["trade"]["p"])
                if preis > 0:
                    return preis, "Alpaca Live"
            except Exception:
                continue
    except Exception:
        pass
    return fallback_kurs, "Yahoo Close"


def hole_verfuegbare_crypto_menge(symbol: str) -> float:
    try:
        asset_code = symbol.replace("/", "")
        pos_info = alpaca_request(f"{TRADING_URL}/positions/{asset_code}")
        return float(pos_info.get("qty_available", pos_info.get("qty", 0.0)))
    except Exception:
        return 0.0


def platziere_etf_order(
    symbol: str,
    side: str,
    anzahl: int,
    us_hauptboerse: bool,
    fallback_kurs: float,
    client_order_id: str | None = None,
) -> tuple[float, int, str]:
    if us_hauptboerse:
        order_daten: dict = {
            "symbol": symbol,
            "qty": str(anzahl),
            "side": side,
            "type": "market",
            "time_in_force": "day",
        }
    else:
        bid, ask = hole_bid_ask(symbol)
        if side == "buy":
            if bid <= 0 or ask <= 0:
                return 0.0, 0, "Kein aktiver Overnight-Quote"
            spread_pct = ((ask - bid) / bid) * 100.0
            if spread_pct > MAX_OVERNIGHT_SPREAD_PCT:
                return 0.0, 0, f"Spread zu breit ({spread_pct:.2f} %)"
            limit_preis = round(ask * 1.0015, 2)
        else:
            basis_bid = bid if bid > 0 else fallback_kurs
            limit_preis = round(basis_bid * 0.9975, 2)

        order_daten = {
            "symbol": symbol,
            "qty": str(anzahl),
            "side": side,
            "type": "limit",
            "limit_price": f"{limit_preis:.2f}",
            "time_in_force": "day",
            "extended_hours": True,
        }

    if client_order_id:
        order_daten["client_order_id"] = client_order_id

    order = alpaca_request(f"{TRADING_URL}/orders", method="POST", payload=order_daten)
    order_id = order["id"]

    for _ in range(8):
        time.sleep(0.5)
        status_info = alpaca_request(f"{TRADING_URL}/orders/{order_id}")
        if status_info.get("status") == "filled":
            return float(status_info["filled_avg_price"]), int(float(status_info["filled_qty"])), "OK"

    if not us_hauptboerse:
        try:
            alpaca_request(f"{TRADING_URL}/orders/{order_id}", method="DELETE")
            time.sleep(0.3)
            final_info = alpaca_request(f"{TRADING_URL}/orders/{order_id}")
            if float(final_info.get("filled_qty", 0) or 0) > 0:
                return float(final_info["filled_avg_price"]), int(float(final_info["filled_qty"])), "OK"
        except Exception:
            pass
        return 0.0, 0, "Extended-Hours Limit nicht gefüllt (storniert)"

    return 0.0, 0, "Order-Timeout"


def platziere_crypto_market_order(
    symbol: str,
    side: str,
    betrag_usd: float | None = None,
    qty: float | None = None,
    client_order_id: str | None = None,
) -> tuple[float, float]:
    order_daten: dict = {
        "symbol": symbol,
        "side": side,
        "type": "market",
        "time_in_force": "gtc",
    }
    if client_order_id:
        order_daten["client_order_id"] = client_order_id

    if side == "buy" and betrag_usd is not None:
        order_daten["notional"] = f"{betrag_usd:.2f}"
    elif side == "sell" and qty is not None:
        saubere_qty = math.floor(qty * 1_000_000) / 1_000_000
        order_daten["qty"] = f"{saubere_qty:.6f}"
    else:
        raise ValueError("Ungültige Crypto-Order-Parameter.")

    order = alpaca_request(f"{TRADING_URL}/orders", method="POST", payload=order_daten)
    order_id = order["id"]

    for _ in range(8):
        time.sleep(0.5)
        status_info = alpaca_request(f"{TRADING_URL}/orders/{order_id}")
        if status_info.get("status") == "filled":
            return float(status_info["filled_avg_price"]), float(status_info["filled_qty"])

    return 0.0, 0.0


def sende_discord(nachricht: str):
    if not WEBHOOK_URL:
        return
    daten = json.dumps({"content": nachricht}).encode("utf-8")
    anfrage = urllib.request.Request(
        WEBHOOK_URL,
        data=daten,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "QuantBotV8/1.0x",
        },
    )
    try:
        with urllib.request.urlopen(anfrage, timeout=10):
            pass
    except Exception as e:
        print(f"Discord-Hinweis: {e}")


def synchronisiere_bucket_cash(konto: dict):
    cash_saldo = round(float(konto.get("cash_pool", 0.0)), 2)
    cockpit_keys = [k for k in konto["buckets"] if k.split(" | ")[0] in COCKPIT_ASSETS]
    ziel_keys = cockpit_keys if cockpit_keys else list(konto["buckets"].keys())
    for k in konto["buckets"]:
        konto["buckets"][k]["cash"] = 0.0
    if ziel_keys:
        anteil = round(cash_saldo / len(ziel_keys), 2)
        rest = round(cash_saldo - anteil * len(ziel_keys), 2)
        for i, k in enumerate(ziel_keys):
            konto["buckets"][k]["cash"] = round(anteil + (rest if i == 0 else 0.0), 2)


def neues_v8_portfolio(alte_daten: dict | None = None) -> dict:
    buckets = {}
    investiert_summe = 0.0
    alte_buckets = alte_daten.get("buckets", {}) if alte_daten else {}

    for k in ALLE_SLOT_KEYS:
        old_b = alte_buckets.get(k, {})
        pos = old_b.get("position")
        if pos is not None:
            investiert_summe += float(pos.get("investiert_usd", 0.0))
        buckets[k] = {
            "cash": 0.0,
            "position": pos,
            "trades": int(old_b.get("trades", 0)),
        }

    konto = {
        "engine_version": "quant_v8_etf_live",
        "startkapital": STARTKAPITAL,
        "cash_pool": round(STARTKAPITAL - investiert_summe, 2),
        "peak_equity": float(alte_daten.get("peak_equity", STARTKAPITAL)) if alte_daten else STARTKAPITAL,
        "kill_switch": bool(alte_daten.get("kill_switch", False)) if alte_daten else False,
        "letzter_check_us": alte_daten.get("letzter_check_us") if alte_daten else None,
        "letzter_check_crypto": alte_daten.get("letzter_check_crypto") if alte_daten else None,
        "letzter_abendreport": alte_daten.get("letzter_abendreport") if alte_daten else None,
        "buckets": buckets,
    }
    synchronisiere_bucket_cash(konto)
    return konto


def lade_konto() -> dict:
    if os.path.exists(KONTO_DATEI):
        with open(KONTO_DATEI, "r", encoding="utf-8") as f:
            daten = json.load(f)
        if (
            daten.get("engine_version") == "quant_v8_etf_live"
            and set(daten.get("buckets", {}).keys()) == set(ALLE_SLOT_KEYS)
            and float(daten.get("startkapital", 0.0)) == STARTKAPITAL
        ):
            daten.setdefault("cash_pool", STARTKAPITAL)
            daten.setdefault("peak_equity", STARTKAPITAL)
            daten.setdefault("kill_switch", False)
            daten.setdefault("letzter_check_us", None)
            daten.setdefault("letzter_check_crypto", None)
            daten.setdefault("letzter_abendreport", None)
            return daten
        return neues_v8_portfolio(daten)
    return neues_v8_portfolio()


def speichere_konto(konto: dict):
    synchronisiere_bucket_cash(konto)
    with open(KONTO_DATEI, "w", encoding="utf-8") as f:
        json.dump(konto, f, indent=2)


def logge_trade(eintrag: dict):
    datei_existiert = os.path.exists(JOURNAL_DATEI)
    with open(JOURNAL_DATEI, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(eintrag.keys()))
        if not datei_existiert:
            writer.writeheader()
        writer.writerow(eintrag)


# 1. Alpaca-Account, offene Positionen & offene Orders laden (harter Schutz gegen Doppelkäufe!)
broker_account = alpaca_request(f"{TRADING_URL}/account")
clock = alpaca_request(f"{TRADING_URL}/clock")
us_hauptboerse = bool(clock.get("is_open", False))
session_24_5_aktiv, session_name = aktuelle_us_session()

jetzt_de = datetime.now(ZoneInfo("Europe/Berlin"))
jetzt_ny = datetime.now(ZoneInfo("America/New_York"))
heute_de_str = jetzt_de.strftime("%Y-%m-%d")
heute_ny_date = jetzt_ny.date()
heute_ny_str = heute_ny_date.strftime("%Y-%m-%d")
heute_utc_date = datetime.now(ZoneInfo("UTC")).date()
heute_utc_str = heute_utc_date.strftime("%Y-%m-%d")
dom_heute = jetzt_de.day

# Heute vom ORB15-Satelliten verwaltete Symbole auslesen (werden von v8 strikt in Ruhe gelassen)
orb_geschuetzt = hole_aktive_orb_symbole(heute_ny_date)

broker_cash = float(broker_account.get("cash", 0.0))
broker_equity = float(broker_account.get("equity", 0.0))
broker_regt_bp = float(broker_account.get("regt_buying_power", broker_account.get("buying_power", broker_cash)))
broker_non_margin_bp = float(broker_account.get("non_marginable_buying_power", max(0.0, broker_cash)))

broker_positionen_raw = alpaca_request(f"{TRADING_URL}/positions")
broker_pos_liste = broker_positionen_raw if isinstance(broker_positionen_raw, list) else []
broker_positionen = {
    p["symbol"]: float(p.get("qty", 0.0))
    for p in broker_pos_liste
    if float(p.get("qty", 0.0)) > 1e-6
}
alle_broker_symbole = {
    p["symbol"]
    for p in broker_pos_liste
    if abs(float(p.get("qty", 0.0))) > 1e-6
}
broker_positionen_by_sym = {
    p["symbol"]: p
    for p in broker_pos_liste
    if float(p.get("qty", 0.0)) > 1e-6
}

offene_orders_raw = alpaca_request(f"{TRADING_URL}/orders?status=open")
offene_orders_liste = offene_orders_raw if isinstance(offene_orders_raw, list) else []
offene_buy_symbole = {
    o.get("symbol", "")
    for o in offene_orders_liste
    if o.get("side") == "buy"
}

broker_positionen_details = [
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
    for p in broker_pos_liste
]

# 2. DXY laden
dxy_raw = yf.Ticker("DX-Y.NYB").history(period="120d", interval="1d")["Close"].dropna()
dxy_makro_ok = True
dxy_kurs = 0.0
dxy_sma50 = 0.0
dxy_info = "Neutral"
if len(dxy_raw) > 50:
    dxy_raw.index = dxy_raw.index.tz_localize(None)
    dxy_abg = dxy_raw[dxy_raw.index.date < heute_ny_date]
    if len(dxy_abg) < 50:
        dxy_abg = dxy_raw
    dxy_kurs = float(dxy_abg.iloc[-1])
    dxy_sma50 = float(dxy_abg.rolling(50).mean().iloc[-1])
    dxy_makro_ok = dxy_kurs < dxy_sma50
    dxy_info = f"DXY {dxy_kurs:.2f} vs. SMA50 {dxy_sma50:.2f}"

# 3. Daily-Daten & Live-Kurse für alle validierten v8-Märkte laden
daily_closed_map: dict[str, pd.DataFrame] = {}
live_kurse: dict[str, float] = {}
live_quellen: dict[str, str] = {}

for sym, cfg in QUANT_V3_MARKETS.items():
    df_d = yf.Ticker(cfg["yf"]).history(period="18mo", interval="1d", auto_adjust=True)
    df_d = df_d[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
    if df_d.index.tz is not None:
        df_d.index = df_d.index.tz_localize(None)
    df_d = df_d[~df_d.index.duplicated(keep="last")].sort_index()

    cutoff_date = heute_utc_date if cfg["is_crypto"] else heute_ny_date
    df_closed = df_d[df_d.index.date < cutoff_date]
    if len(df_closed) < 200:
        df_closed = df_d
    daily_closed_map[sym] = df_closed

    fallback_c = float(df_d["Close"].iloc[-1])
    lk, quelle = hole_live_kurs(sym, cfg["is_crypto"], fallback_c, us_hauptboerse)
    live_kurse[sym] = lk
    live_quellen[sym] = quelle

# 4. Cockpit-Telemetrie für die 7 Dashboard-Märkte
markt_daten = {}
neuester_zeitstempel = jetzt_de.strftime("%Y-%m-%d %H:%M:%S MEZ")

for sym, cfg in COCKPIT_ASSETS.items():
    df_1h = yf.Ticker(cfg["yf"]).history(
        period="90d", interval="1h", prepost=not cfg["is_crypto"]
    ).dropna()
    df_4h = generiere_pa_vp_signale(df_1h)
    close_4h = df_4h["Close"]
    sma_100 = sma(close_4h, 100)

    if sym in live_kurse:
        lk, quelle = live_kurse[sym], live_quellen[sym]
    else:
        lk, quelle = hole_live_kurs(sym, cfg["is_crypto"], float(close_4h.iloc[-1]), us_hauptboerse)

    df_d_ref = daily_closed_map.get(sym)
    if df_d_ref is None:
        df_d_ref = yf.Ticker(cfg["yf"]).history(period="6mo", interval="1d", auto_adjust=True)[["Close"]].dropna()
    d_close = df_d_ref["Close"]
    daily_ema21 = float(d_close.ewm(span=21, adjust=False).mean().iloc[-1]) if len(d_close) >= 21 else lk
    vol20_d = max(0.004, float(d_close.pct_change().rolling(20).std().iloc[-1])) if len(d_close) >= 20 else 0.015
    cat_sl_pct = round(min(0.12, max(0.05, vol20_d * CATASTROPHE_VOLA_MULT)), 4)

    poc = float(df_4h["POC"].iloc[-1]) if pd.notna(df_4h["POC"].iloc[-1]) else lk
    val = float(df_4h["VAL"].iloc[-1]) if pd.notna(df_4h["VAL"].iloc[-1]) else lk * 0.98
    vah = float(df_4h["VAH"].iloc[-1]) if pd.notna(df_4h["VAH"].iloc[-1]) else lk * 1.02
    delta = float(df_4h["Delta"].iloc[-1]) if pd.notna(df_4h["Delta"].iloc[-1]) else 0.0
    rel_vol = float(df_4h["Rel_Vol"].iloc[-1]) if pd.notna(df_4h["Rel_Vol"].iloc[-1]) else 1.0
    fp = berechne_footprint_und_waende(df_1h, df_4h, lk)

    markt_daten[sym] = {
        "kurs": lk,
        "quelle": quelle,
        "zeit": str(df_4h.index[-1]),
        "is_crypto": cfg["is_crypto"],
        "cluster": cfg["cluster"],
        "poc": poc,
        "val": val,
        "vah": vah,
        "delta": delta,
        "rel_vol": rel_vol,
        "sma100": float(sma_100.iloc[-1]) if len(sma_100) > 0 else lk,
        "daily_ema21": round(daily_ema21, 2),
        "daily_trend_ok": lk > daily_ema21,
        "vol20_pct": round(vol20_d * 100.0, 2),
        "dyn_sl_pct": cat_sl_pct,
        "vp_delta_ok": (lk > poc) and (delta > 0) and (lk > daily_ema21),
        "vp_status": f"Quant v8 ({MAX_OVERNIGHT_LEVERAGE:.1f}x) | Vol20 {vol20_d * 100:.2f}% | Cat-SL {cat_sl_pct * 100:.1f}%",
        "absorption_pct": fp["absorption_pct"],
        "naechste_wid_pct": fp["naechste_wid_pct"],
        "waende": fp["waende"],
    }

konto = lade_konto()
meldungen = []

# 5A. Alle Signale zuerst berechnen (aus quant_core.py via live_signals.py)
signale_map: dict[str, dict] = {}
for key in ALLE_SLOT_KEYS:
    sym, strat_typ = key.split(" | ")
    signale_map[key] = berechne_v3_signal(daily_closed_map[sym], strat_typ, dom_heute)

# 5B. Broker-Positionen direkt mit Alpaca abgleichen (ORB15-Symbole strikt aussparen!)
for sym, cfg in QUANT_V3_MARKETS.items():
    broker_key = sym.replace("/", "")
    if sym in orb_geschuetzt or broker_key in orb_geschuetzt:
        continue
    b_pos = broker_positionen_by_sym.get(broker_key)
    sym_slots = [f"{sym} | {st}" for st in cfg["strats"]]
    offene_slots_sym = [k for k in sym_slots if konto["buckets"][k].get("position") is not None]

    if b_pos is not None:
        qty_b = float(b_pos.get("qty", 0.0))
        entry_b = float(b_pos.get("avg_entry_price", live_kurse[sym]))
        inv_b = round(qty_b * entry_b, 2)

        if not offene_slots_sym:
            ziel_slot = sym_slots[0]
            for k in sym_slots:
                if signale_map[k]["ent"]:
                    ziel_slot = k
                    break
            cat_pct = signale_map[ziel_slot]["cat_stop_pct"]
            cat_sl_b = round(entry_b * (1.0 - cat_pct), 2)
            konto["buckets"][ziel_slot]["position"] = {
                "entry_time": neuester_zeitstempel,
                "entry_price": round(entry_b, 2),
                "units": qty_b,
                "investiert_usd": inv_b,
                "trailing_sl": cat_sl_b,
                "cat_stop": cat_sl_b,
                "tage_gehalten": 0,
                "teilgewinn_genommen": False,
            }
            print(f"Broker-Sync: Bestehende Alpaca-Position {broker_key} ({qty_b} @ {entry_b:.2f} $) in [{ziel_slot}] übernommen.")
        else:
            akt_slot = offene_slots_sym[0]
            pos_lokal = konto["buckets"][akt_slot]["position"]
            if abs(float(pos_lokal["units"]) - qty_b) > 1e-5:
                pos_lokal["units"] = qty_b
                pos_lokal["entry_price"] = round(entry_b, 2)
                pos_lokal["investiert_usd"] = inv_b

# 5C. Externe Schließungen auf Alpaca synchronisieren
for key, bucket in konto["buckets"].items():
    if bucket.get("position") is None:
        continue
    sym = key.split(" | ")[0]
    broker_key = sym.replace("/", "")
    if sym in orb_geschuetzt or broker_key in orb_geschuetzt:
        continue
    broker_qty = broker_positionen.get(broker_key, 0.0)
    pos = bucket["position"]
    if float(pos["units"]) > 1e-6 and broker_qty <= 1e-6:
        exit_kurs = live_kurse[sym]
        erloes = float(pos["units"]) * exit_kurs
        gewinn_usd = erloes - float(pos["investiert_usd"])
        gewinn_pct = (gewinn_usd / float(pos["investiert_usd"]) * 100.0) if float(pos["investiert_usd"]) > 0 else 0.0
        konto["cash_pool"] = round(float(konto["cash_pool"]) + erloes, 2)
        bucket["position"] = None
        bucket["trades"] = int(bucket.get("trades", 0)) + 1
        logge_trade({
            "Strategie": key,
            "Symbol": sym,
            "Einstieg_Zeit": pos["entry_time"],
            "Ausstieg_Zeit": neuester_zeitstempel,
            "Einstieg_Kurs": round(float(pos["entry_price"]), 2),
            "Ausstieg_Kurs": round(exit_kurs, 2),
            "Anteile": pos["units"],
            "Grund": "Alpaca Sync-Ausstieg",
            "Gewinn_USD": round(gewinn_usd, 2),
            "Gewinn_Pct": round(gewinn_pct, 2),
            "Topf_Neu": konto["cash_pool"],
        })
        meldungen.append(
            f"**[ALPACA SYNC | {key}]**\n"
            f"• Extern geschlossen erkannt ({exit_kurs:.2f} $) | Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)**"
        )

# 5D. Cash-Pool über reale Alpaca-Equity abgleichen (verhindert falschen DD/Kill-Switch bei aktiven ORB15-Trades!)
gross_exp_sync = sum(
    float(b["position"]["units"]) * live_kurse[k.split(" | ")[0]]
    for k, b in konto["buckets"].items()
    if b.get("position") is not None
)
if broker_equity > 0:
    soll_cash_pool = round(broker_equity - gross_exp_sync, 2)
    if abs(float(konto.get("cash_pool", 0.0)) - soll_cash_pool) > 1.0:
        konto["cash_pool"] = soll_cash_pool

# 6. Tages-Check-Flags (US nach NY-Datum, Krypto strikt nach UTC-Datum)
us_daily_check_faellig = us_hauptboerse and (konto.get("letzter_check_us") != heute_ny_str)
crypto_daily_check_faellig = (konto.get("letzter_check_crypto") != heute_utc_str)

# 7. Ausstiege zuerst
for key, bucket in konto["buckets"].items():
    if bucket.get("position") is None:
        continue
    sym, strat_typ = key.split(" | ")
    cfg = QUANT_V3_MARKETS[sym]
    is_crypto = cfg["is_crypto"]
    handel_erlaubt = True if is_crypto else session_24_5_aktiv
    daily_faellig = crypto_daily_check_faellig if is_crypto else us_daily_check_faellig

    pos = bucket["position"]
    if daily_faellig:
        pos["tage_gehalten"] = int(pos.get("tage_gehalten", 0)) + 1

    kurs = live_kurse[sym]
    sig = signale_map[key]
    max_tage = STRAT_MAX_TAGE[strat_typ]
    cat_stop_kurs = float(pos.get("cat_stop", float(pos["entry_price"]) * (1.0 - sig["cat_stop_pct"])))

    cat_hit = kurs <= cat_stop_kurs
    signal_exit_hit = daily_faellig and (sig["ex"] or pos["tage_gehalten"] >= max_tage)

    if (cat_hit or signal_exit_hit) and handel_erlaubt:
        grund = (
            f"Katastrophen-Stop ({cat_stop_kurs:.2f} $)"
            if cat_hit
            else (f"Max. Haltedauer ({max_tage}d)" if pos["tage_gehalten"] >= max_tage else f"{strat_typ} Signal-Exit")
        )
        if is_crypto:
            verfuegbar = hole_verfuegbare_crypto_menge(sym)
            verk_qty = min(float(pos["units"]), verfuegbar) if verfuegbar > 0 else float(pos["units"])
            fill_kurs, fill_qty = platziere_crypto_market_order(sym, "sell", qty=verk_qty)
            exit_kurs = fill_kurs if fill_kurs > 0 else kurs
            anteile = fill_qty if fill_qty > 0 else verk_qty
        else:
            broker_qty_akt = int(broker_positionen.get(sym, pos["units"]))
            verk_anzahl = max(1, broker_qty_akt)
            fill_kurs, fill_qty, order_msg = platziere_etf_order(
                sym, "sell", anzahl=verk_anzahl, us_hauptboerse=us_hauptboerse, fallback_kurs=kurs
            )
            if fill_qty <= 0:
                print(f"Hinweis [{key}]: Verkauf pausiert ({order_msg}).")
                continue
            exit_kurs = fill_kurs if fill_kurs > 0 else kurs
            anteile = fill_qty

        erloes = anteile * exit_kurs
        gewinn_usd = erloes - float(pos["investiert_usd"])
        gewinn_pct = (gewinn_usd / float(pos["investiert_usd"]) * 100.0) if float(pos["investiert_usd"]) > 0 else 0.0

        konto["cash_pool"] = round(float(konto["cash_pool"]) + erloes, 2)
        broker_positionen.pop(sym.replace("/", ""), None)
        alle_broker_symbole.discard(sym.replace("/", ""))
        broker_regt_bp += erloes
        broker_non_margin_bp += erloes
        bucket["position"] = None
        bucket["trades"] = int(bucket.get("trades", 0)) + 1

        logge_trade({
            "Strategie": key,
            "Symbol": sym,
            "Einstieg_Zeit": pos["entry_time"],
            "Ausstieg_Zeit": neuester_zeitstempel,
            "Einstieg_Kurs": round(float(pos["entry_price"]), 2),
            "Ausstieg_Kurs": round(exit_kurs, 2),
            "Anteile": anteile,
            "Grund": grund,
            "Gewinn_USD": round(gewinn_usd, 2),
            "Gewinn_Pct": round(gewinn_pct, 2),
            "Topf_Neu": konto["cash_pool"],
        })
        meldungen.append(
            f"**[QUANT v8 VERKAUF | {key}]**\n"
            f"• Grund: **{grund}** | Kurs: **{exit_kurs:.2f} $** | Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)**"
        )

# 8. Equity, Drawdown-Bremse & Kill-Switch (-21,5 %)
gross_exp = sum(
    float(b["position"]["units"]) * live_kurse[k.split(" | ")[0]]
    for k, b in konto["buckets"].items()
    if b.get("position") is not None
)
portfolio_equity = broker_equity if broker_equity > 0 else (float(konto["cash_pool"]) + gross_exp)
v8_basis_equity = portfolio_equity * V8_KAPITAL_ANTEIL
konto["peak_equity"] = max(float(konto.get("peak_equity", STARTKAPITAL)), portfolio_equity)
curr_dd = (portfolio_equity - konto["peak_equity"]) / max(1.0, konto["peak_equity"])
dd_faktor = 0.5 if curr_dd <= -0.10 else 1.0
kill = pruefe_kill_switch(konto, curr_dd, meldungen)

# 9. Neue Einstiege (mit doppelter Idempotenz + ORB15-Schutz + 80 %-Kern-Reserve)
offene_keys = [k for k, b in konto["buckets"].items() if b.get("position") is not None]
offene_symbole = {k.split(" | ")[0] for k in offene_keys}

kandidaten = []
for key in ALLE_SLOT_KEYS:
    sym, strat_typ = key.split(" | ")
    if key in offene_keys or sym in offene_symbole or sym in orb_geschuetzt:
        continue
    cfg = QUANT_V3_MARKETS[sym]
    daily_faellig = crypto_daily_check_faellig if cfg["is_crypto"] else us_daily_check_faellig
    sig = signale_map[key]
    if daily_faellig and sig["ent"]:
        kandidaten.append((sig["score"], key, sig))

kandidaten.sort(key=lambda x: x[0], reverse=True)
if kill:
    kandidaten = []

for _, key, sig in kandidaten:
    if len(offene_keys) >= MAX_OFFENE_POS:
        break
    sym, strat_typ = key.split(" | ")
    broker_key = sym.replace("/", "")

    # HARTE DOPPELKAUF- & ORB15-SPERRE (inkl. aktiver Short-Positionen!)
    if (
        sym in offene_symbole
        or sym in orb_geschuetzt
        or broker_key in orb_geschuetzt
        or broker_key in alle_broker_symbole
        or broker_key in offene_buy_symbole
    ):
        print(f"Schutz-Sperre [{key}]: {broker_key} bereits bei Alpaca/ORB15 aktiv – Einstieg übersprungen.")
        continue

    cfg = QUANT_V3_MARKETS[sym]
    is_crypto = cfg["is_crypto"]
    cluster = cfg["cluster"]
    kurs = live_kurse[sym]

    lev_mult = 1.0 if is_crypto else MAX_OVERNIGHT_LEVERAGE
    ziel_vola = BASIS_TAGES_VOLA * lev_mult
    max_pos = BASIS_MAX_POS * lev_mult
    cluster_cap = BASIS_CLUSTER_CAPS[cluster] * lev_mult

    poe_gewicht = min(max_pos, max(0.04, ziel_vola / sig["vol20"])) * dd_faktor
    ziel_budget = v8_basis_equity * poe_gewicht

    cluster_belegt = sum(
        float(b["position"]["units"]) * live_kurse[k.split(" | ")[0]]
        for k, b in konto["buckets"].items()
        if b.get("position") is not None and QUANT_V3_MARKETS[k.split(" | ")[0]]["cluster"] == cluster
    )
    cluster_frei = max(0.0, (v8_basis_equity * cluster_cap) - cluster_belegt)

    max_gross_erlaubt = v8_basis_equity * MAX_OVERNIGHT_LEVERAGE * 0.99
    hebel_frei = max(0.0, max_gross_erlaubt - gross_exp)
    if is_crypto:
        kaufkraft_frei = max(0.0, min(hebel_frei, broker_non_margin_bp * 0.99))
    else:
        kaufkraft_frei = min(hebel_frei, max(0.0, broker_regt_bp * 0.95))

    budget = min(ziel_budget, cluster_frei, kaufkraft_frei)
    if budget < 250.0:
        continue

    datum_tag = heute_utc_str if is_crypto else heute_ny_str
    cid = f"qv8-{broker_key}-{strat_typ[:4]}-{datum_tag}"[:48]

    if is_crypto:
        investiert = round(budget, 2)
        fill_kurs, fill_qty = platziere_crypto_market_order(
            sym, "buy", betrag_usd=investiert, client_order_id=cid
        )
        entry_kurs = fill_kurs if fill_kurs > 0 else kurs
        anteile = fill_qty if fill_qty > 0 else round(investiert / entry_kurs, 6)
    else:
        anzahl = int(budget // kurs)
        if anzahl < 1:
            continue
        fill_kurs, fill_qty, order_msg = platziere_etf_order(
            sym, "buy", anzahl=anzahl, us_hauptboerse=us_hauptboerse, fallback_kurs=kurs, client_order_id=cid
        )
        if fill_qty < 1:
            print(f"Hinweis [{key}]: Einstieg pausiert ({order_msg}).")
            continue
        entry_kurs = fill_kurs if fill_kurs > 0 else kurs
        anteile = fill_qty
        investiert = round(anteile * entry_kurs, 2)

    konto["cash_pool"] = round(float(konto["cash_pool"]) - investiert, 2)
    gross_exp += investiert
    broker_positionen[broker_key] = float(anteile)
    alle_broker_symbole.add(broker_key)
    broker_regt_bp = max(0.0, broker_regt_bp - investiert)
    broker_non_margin_bp = max(0.0, broker_non_margin_bp - investiert)

    cat_stop_kurs = round(entry_kurs * (1.0 - sig["cat_stop_pct"]), 2)
    konto["buckets"][key]["position"] = {
        "entry_time": neuester_zeitstempel,
        "entry_price": round(entry_kurs, 2),
        "units": anteile,
        "investiert_usd": investiert,
        "trailing_sl": cat_stop_kurs,
        "cat_stop": cat_stop_kurs,
        "tage_gehalten": 0,
        "teilgewinn_genommen": False,
    }
    offene_keys.append(key)
    offene_symbole.add(sym)

    meldungen.append(
        f"**[QUANT v8 KAUF | {key}]**\n"
        f"• Einstieg: **{entry_kurs:.2f} $** | Einsatz: **{investiert:,.2f} $** ({poe_gewicht * 100:.1f} % PoE | Cluster {cluster})\n"
        f"• Katastrophen-Stop ({sig['cat_stop_pct'] * 100:.1f} %): **{cat_stop_kurs:.2f} $** | Max. Haltedauer: **{STRAT_MAX_TAGE[strat_typ]}d**"
    )

if us_daily_check_faellig:
    konto["letzter_check_us"] = heute_ny_str
if crypto_daily_check_faellig:
    konto["letzter_check_crypto"] = heute_utc_str

# 10. Endstand, Abendreport & Telemetrie
investiert_wert = 0.0
offene_pos_anzahl = 0

for key, bucket in konto["buckets"].items():
    sym = key.split(" | ")[0]
    if bucket.get("position") is not None:
        offene_pos_anzahl += 1
        investiert_wert += float(bucket["position"]["units"]) * live_kurse[sym]

gesamt_cash = round(float(konto["cash_pool"]), 2)
gesamt_wert = round(broker_equity if broker_equity > 0 else (gesamt_cash + investiert_wert), 2)
start_kap = float(konto.get("startkapital", STARTKAPITAL))
gesamt_pnl = round(gesamt_wert - start_kap, 2)
gesamt_pct = (gesamt_pnl / start_kap) * 100.0 if start_kap > 0 else 0.0
akt_hebel = investiert_wert / max(1.0, gesamt_wert)
margin_genutzt = round(max(0.0, -broker_cash), 2)

abend_zeitfenster = (jetzt_de.hour == 22 and jetzt_de.minute >= 5) or (jetzt_de.hour == 23)
if abend_zeitfenster and konto.get("letzter_abendreport") != heute_de_str:
    konto["letzter_abendreport"] = heute_de_str
    meldungen.append(
        f"**[QUANT v8 TAGESREPORT {heute_de_str}]**\n"
        f"• Portfolio: **{gesamt_wert:,.2f} $** (**{gesamt_pnl:+,.2f} $ / {gesamt_pct:+.2f} %**) | v8-Hebel: **{akt_hebel:.2f}x / {V8_KAPITAL_ANTEIL:.1f}x**\n"
        f"• Positionen: **{offene_pos_anzahl} / {MAX_OFFENE_POS}** | Kill-Switch: **{'AKTIV' if kill else 'OK'}**"
    )

speichere_konto(konto)

signale_export = {
    key: {
        "symbol": key.split(" | ")[0],
        "is_crypto": QUANT_V3_MARKETS[key.split(" | ")[0]]["is_crypto"],
        "makro_ok": True,
        "kauf": bool(sig["ent"]),
        "verkauf": bool(sig["ex"]),
        "info": sig["diag"],
    }
    for key, sig in signale_map.items()
}

with open(TELEMETRIE_DATEI, "w", encoding="utf-8") as f:
    json.dump({
        "aktualisiert": neuester_zeitstempel,
        "engine": f"Quant v8 ({int(V8_KAPITAL_ANTEIL * 100)}%) + ORB15 Intraday ({int((1.0 - V8_KAPITAL_ANTEIL) * 100)}%)",        "us_markt_offen": us_hauptboerse,
        "session_24_5_aktiv": session_24_5_aktiv,
        "session_name": session_name,
        "broker_equity": broker_equity,
        "broker_cash": broker_cash,
        "broker_regt_bp": broker_regt_bp,
        "broker_positionen": broker_positionen_details,
        "orb_geschuetzte_symbole": sorted(orb_geschuetzt),
        "portfolio_wert": gesamt_wert,
        "portfolio_pnl": gesamt_pnl,
        "portfolio_pct": round(gesamt_pct, 2),
        "aktueller_hebel": round(akt_hebel, 2),
        "max_overnight_hebel": MAX_OVERNIGHT_LEVERAGE,
        "margin_genutzt": margin_genutzt,
        "kill_switch": kill,
        "dxy_kurs": round(dxy_kurs, 2),
        "dxy_sma50": round(dxy_sma50, 2),
        "dxy_makro_ok": dxy_makro_ok,
        "dxy_info": dxy_info,
        "maerkte": markt_daten,
        "signale": signale_export,
    }, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# 11. Terminal-Ausgabe
print(f"\n=== QUANT v8 LIVE ({len(QUANT_V3_MARKETS)} Märkte | 80% Kern / 20% ORB15 | Max {MAX_OFFENE_POS} Pos) | {neuester_zeitstempel} ===")
print(f"Alpaca Demokonto: Equity {broker_equity:,.2f} $ | Cash {broker_cash:,.2f} $ | Reg-T BP {broker_regt_bp:,.2f} $")
print(f"Session:          {session_name} | US-Check: {'HEUTE OK' if konto['letzter_check_us'] == heute_ny_str else 'WARTET AUF US-OPEN (15:30 MEZ)'}")
print(f"Risiko & Schutz:  v8-Hebel {akt_hebel:.2f}x / {V8_KAPITAL_ANTEIL:.2f}x | DD: {curr_dd * 100:+.2f} % | Kill-Switch: {'AKTIV' if kill else 'OK'}")
if orb_geschuetzt:
    print(f"ORB15-Schutz:     {', '.join(sorted(orb_geschuetzt))} (vom v8-Kern ausgespart)")
print()

print(f"AKTIVE POSITIONEN ({offene_pos_anzahl}/{MAX_OFFENE_POS}):")
if offene_pos_anzahl == 0:
    print("  • Keine offenen Positionen – Cash bereit.")
else:
    for key, bucket in konto["buckets"].items():
        if bucket.get("position") is None:
            continue
        sym = key.split(" | ")[0]
        pos = bucket["position"]
        kurs = live_kurse[sym]
        pnl = float(pos["units"]) * kurs - float(pos["investiert_usd"])
        print(
            f"  • {key:<22} | Menge: {pos['units']} | Einst: {pos['entry_price']:.2f} $ | "
            f"Live: {kurs:.2f} $ | Cat-SL: {pos['cat_stop']:.2f} $ | G/V: {pnl:+.2f} $ ({pos['tage_gehalten']}d)"
        )

print(f"\n{len(QUANT_V3_MARKETS)}-MÄRKTE-RADAR (ABGESCHLOSSENE TAGESKERZE):")
over_200_cnt = 0
for key in ALLE_SLOT_KEYS:
    sym, _ = key.split(" | ")
    sig = signale_map[key]
    if sig["over_sma200"]:
        over_200_cnt += 1
    mark = ">>> " if sig["ent"] else "    "
    print(f"{mark}{key:<22} | Live: {live_kurse[sym]:9,.2f} $ | {sig['diag']}")

print("-" * 108)
print(
    f"QUANT v8 PORTFOLIO: {gesamt_wert:,.2f} $ ({gesamt_pnl:+,.2f} $ | {gesamt_pct:+.2f} %) | "
    f"Cash: {gesamt_cash:,.2f} $ | v8-Hebel: {akt_hebel:.2f}x | Trend (>SMA200): {over_200_cnt}/{len(ALLE_SLOT_KEYS)}"
)

if meldungen:
    text = "\n\n".join(meldungen)
    print("\n" + text.replace("**", ""))
    sende_discord(text)

# 12. Aktiver ORB15-Intraday-Satellit (20 %-Topf, isoliert vom v8-Kern)
if run_orb_satellite is not None:
    try:
        run_orb_satellite(dry_run=False)
    except Exception as e:
        print(f"[ORB15 SATELLIT FEHLER] {e}")