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
from strategies.sma_crossover import sma
from strategies.price_action_vp import generiere_pa_vp_signale, berechne_footprint_und_waende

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

STARTKAPITAL = 90_000.0
GEBUEHR_PCT = 0.0005
ZIEL_TAGES_VOLA = 0.008
MAX_STRAT_EQUITY = 0.35
CATASTROPHE_VOLA_MULT = 3.5
MAX_OVERNIGHT_SPREAD_PCT = 0.20

CLUSTER_CAPS = {
    "TECH": 0.55,
    "CRYPTO": 0.45,
    "METALS": 0.50,
}

# Märkte für Cockpit & Kurs-Telemetrie
ASSETS = {
    "BTC/USD": {"yf_ticker": "BTC-USD", "cluster": "CRYPTO", "is_crypto": True},
    "ETH/USD": {"yf_ticker": "ETH-USD", "cluster": "CRYPTO", "is_crypto": True},
    "SOL/USD": {"yf_ticker": "SOL-USD", "cluster": "CRYPTO", "is_crypto": True},
    "NVDA":    {"yf_ticker": "NVDA",    "cluster": "TECH",   "is_crypto": False},
    "QQQM":    {"yf_ticker": "QQQM",    "cluster": "TECH",   "is_crypto": False},
    "GLD":     {"yf_ticker": "GLD",     "cluster": "METALS", "is_crypto": False},
    "SLV":     {"yf_ticker": "SLV",     "cluster": "METALS", "is_crypto": False},
}

# Die 6 im 10-Jahres-Quant-Backtest v2 validierten Bausteine
QUANT_STRATEGIEN: list[tuple[str, str, int]] = [
    ("BTC/USD", "TOM_26",         9),
    ("ETH/USD", "TOM_26",         9),
    ("QQQM",    "RSI2_MR",        8),
    ("NVDA",    "RSI2_MR",        8),
    ("GLD",     "TREND_DONCHIAN", 120),
    ("SLV",     "TREND_DONCHIAN", 120),
]


def berechne_wilder_rsi(close: pd.Series, n: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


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
        "User-Agent": "QuantBotV2/1.0",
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
                return 0.0, 0, f"Spread zu breit ({spread_pct:.2f} % > {MAX_OVERNIGHT_SPREAD_PCT:.2f} %)"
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
    symbol: str, side: str, betrag_usd: float | None = None, qty: float | None = None
) -> tuple[float, float]:
    order_daten: dict = {
        "symbol": symbol,
        "side": side,
        "type": "market",
        "time_in_force": "gtc",
    }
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
            "User-Agent": "QuantBotV2/1.0",
        },
    )
    try:
        with urllib.request.urlopen(anfrage, timeout=10):
            pass
    except Exception as e:
        print(f"Discord-Hinweis: {e}")


def neues_portfolio(bestehende_buckets: dict | None = None, bestehender_tag: str | None = None) -> dict:
    keys = [f"{sym} | {strat}" for sym, strat, _ in QUANT_STRATEGIEN]
    buckets = {}
    offene_positionen = {}
    investiert_summe = 0.0

    if bestehende_buckets:
        for k, old_b in bestehende_buckets.items():
            if k in keys and old_b.get("position") is not None:
                offene_positionen[k] = old_b["position"]
                investiert_summe += float(old_b["position"].get("investiert_usd", 0.0))

    freies_cash = max(0.0, STARTKAPITAL - investiert_summe)
    freie_keys = [k for k in keys if k not in offene_positionen]
    cash_pro_freiem_topf = round(freies_cash / max(1, len(freie_keys)), 2)

    for k in keys:
        alte_trades = bestehende_buckets.get(k, {}).get("trades", 0) if bestehende_buckets else 0
        if k in offene_positionen:
            buckets[k] = {
                "cash": 0.0,
                "position": offene_positionen[k],
                "trades": alte_trades,
            }
        else:
            buckets[k] = {
                "cash": cash_pro_freiem_topf,
                "position": None,
                "trades": alte_trades,
            }

    return {
        "startkapital": STARTKAPITAL,
        "peak_equity": STARTKAPITAL,
        "letzter_handelstag": bestehender_tag,
        "letzter_abendreport": None,
        "buckets": buckets,
    }


def lade_konto() -> dict:
    erwartete_keys = {f"{sym} | {strat}" for sym, strat, _ in QUANT_STRATEGIEN}
    if os.path.exists(KONTO_DATEI):
        with open(KONTO_DATEI, "r", encoding="utf-8") as f:
            daten = json.load(f)
        if (
            "buckets" in daten
            and set(daten["buckets"].keys()) == erwartete_keys
            and float(daten.get("startkapital", 0.0)) == STARTKAPITAL
        ):
            daten.setdefault("peak_equity", STARTKAPITAL)
            daten.setdefault("letzter_handelstag", None)
            daten.setdefault("letzter_abendreport", None)
            return daten
        return neues_portfolio(daten.get("buckets"), daten.get("letzter_handelstag"))
    return neues_portfolio()


def speichere_konto(konto: dict):
    with open(KONTO_DATEI, "w", encoding="utf-8") as f:
        json.dump(konto, f, indent=2)


def logge_trade(eintrag: dict):
    datei_existiert = os.path.exists(JOURNAL_DATEI)
    with open(JOURNAL_DATEI, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(eintrag.keys()))
        if not datei_existiert:
            writer.writeheader()
        writer.writerow(eintrag)


def berechne_tages_signale(df_daily: pd.DataFrame, strat_typ: str, dom_heute: int) -> tuple[bool, bool, float, float]:
    """
    Liefert (entry_ok, exit_ok, vol20, cat_stop_pct) basierend auf abgeschlossenen Tagesdaten.
    """
    ret = df_daily["Close"].pct_change().fillna(0.0)
    vol20 = float(ret.rolling(20).std().iloc[-1]) if len(ret) >= 20 else 0.015
    vol20 = max(0.004, vol20)
    vol_med60 = float(ret.rolling(20).std().rolling(60).median().iloc[-1]) if len(ret) >= 80 else vol20
    vola_ok = vol20 <= (vol_med60 * 2.4)

    close = df_daily["Close"]
    low = df_daily["Low"]
    high = df_daily["High"]

    sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else float(close.iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else float(close.iloc[-1])
    sma5 = float(close.rolling(5).mean().iloc[-1]) if len(close) >= 5 else float(close.iloc[-1])
    rsi2 = float(berechne_wilder_rsi(close, 2).iloc[-1])

    high20_prev = float(high.rolling(20).max().iloc[-2]) if len(high) >= 21 else float(high.max())
    low10_prev = float(low.rolling(10).min().iloc[-2]) if len(low) >= 11 else float(low.min())

    kurs_aktuell = float(close.iloc[-1])
    cat_stop_pct = round(min(0.12, max(0.05, vol20 * CATASTROPHE_VOLA_MULT)), 4)

    if strat_typ == "TOM_26":
        return (dom_heute == 26), (dom_heute == 2), vol20, cat_stop_pct

    if strat_typ == "RSI2_MR":
        entry_ok = (kurs_aktuell > sma200) and (rsi2 < 20.0) and vola_ok
        exit_ok = (kurs_aktuell > sma5) or (rsi2 > 70.0)
        return entry_ok, exit_ok, vol20, cat_stop_pct

    if strat_typ == "TREND_DONCHIAN":
        entry_ok = (kurs_aktuell > sma200) and (sma50 > sma200) and (kurs_aktuell > high20_prev)
        exit_ok = (kurs_aktuell < low10_prev) or (kurs_aktuell < sma50)
        return entry_ok, exit_ok, vol20, cat_stop_pct

    return False, False, vol20, cat_stop_pct
def beschreibe_signal_diagnose(
    df_daily: pd.DataFrame,
    strat_typ: str,
    dom_heute: int,
    entry_ok: bool,
    exit_ok: bool,
    neuer_handelstag: bool,
    handel_erlaubt: bool,
) -> str:
    """Gibt für jeden Quant-v2-Baustein eine kompakte Begründung aus, warum ein Einstieg greift oder wartet."""
    close = df_daily["Close"]
    high = df_daily["High"]
    kurs = float(close.iloc[-1])

    if not handel_erlaubt:
        return "Session geschlossen"

    if strat_typ == "TOM_26":
        if entry_ok and neuer_handelstag:
            return "TOM_26 Einstieg aktiv (26.)"
        if dom_heute == 26 and not neuer_handelstag:
            return "TOM_26 heute bereits geprüft"
        return f"Warte auf 26. (heute Tag {dom_heute})"

    if strat_typ == "RSI2_MR":
        sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else kurs
        rsi2 = float(berechne_wilder_rsi(close, 2).iloc[-1])
        ret = close.pct_change().fillna(0.0)
        vol20 = max(0.004, float(ret.rolling(20).std().iloc[-1])) if len(ret) >= 20 else 0.015
        vol_med60 = float(ret.rolling(20).std().rolling(60).median().iloc[-1]) if len(ret) >= 80 else vol20
        vola_ok = vol20 <= (vol_med60 * 2.4)

        if entry_ok and neuer_handelstag:
            return f"RSI2_MR Einstieg aktiv (RSI2 {rsi2:.1f} < 20)"
        if kurs <= sma200:
            return f"Unter SMA200 ({kurs:.2f} <= {sma200:.2f})"
        if not vola_ok:
            return f"Vola-Schutz aktiv (Vol20 {vol20*100:.2f}%)"
        if rsi2 >= 20.0:
            return f"RSI(2) {rsi2:.1f} noch >= 20.0"
        return "RSI2_MR bereits heute geprüft"

    if strat_typ == "TREND_DONCHIAN":
        sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else kurs
        sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else kurs
        high20_prev = float(high.rolling(20).max().iloc[-2]) if len(high) >= 21 else float(high.max())
        abstand_pct = ((kurs / max(1e-9, high20_prev)) - 1.0) * 100.0

        if entry_ok and neuer_handelstag:
            return f"Donchian-20d Ausbruch aktiv (+{abstand_pct:.2f}%)"
        if kurs <= sma200:
            return f"Unter SMA200 ({kurs:.2f} <= {sma200:.2f})"
        if sma50 <= sma200:
            return f"SMA50 <= SMA200 ({sma50:.2f} <= {sma200:.2f})"
        if kurs <= high20_prev:
            return f"20d-High {high20_prev:.2f} ({abstand_pct:+.2f}%)"
        return "Donchian bereits heute geprüft"

    return "Kein Signal"

# 1. Alpaca-Account & Session laden
broker_account = alpaca_request(f"{TRADING_URL}/account")
clock = alpaca_request(f"{TRADING_URL}/clock")
us_hauptboerse = bool(clock.get("is_open", False))
session_24_5_aktiv, session_name = aktuelle_us_session()

broker_cash = float(broker_account.get("cash", 0.0))
broker_equity = float(broker_account.get("equity", 0.0))

broker_positionen_raw = alpaca_request(f"{TRADING_URL}/positions")
broker_positionen = {
    p["symbol"]: float(p.get("qty", 0.0))
    for p in (broker_positionen_raw if isinstance(broker_positionen_raw, list) else [])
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
    for p in (broker_positionen_raw if isinstance(broker_positionen_raw, list) else [])
]

# 2. DXY & Marktdaten laden
dxy_raw = yf.Ticker("DX-Y.NYB").history(period="120d", interval="1d")["Close"].dropna()
dxy_makro_ok = True
dxy_kurs = 0.0
dxy_sma50 = 0.0
dxy_info = "Neutral"
heute_ny = pd.Timestamp.now(tz="America/New_York").date()

if len(dxy_raw) > 50:
    dxy_raw.index = dxy_raw.index.tz_localize(None)
    dxy_abgeschlossen = dxy_raw[dxy_raw.index.date < heute_ny]
    if len(dxy_abgeschlossen) < 50:
        dxy_abgeschlossen = dxy_raw
    dxy_kurs = float(dxy_abgeschlossen.iloc[-1])
    dxy_sma50 = float(dxy_abgeschlossen.rolling(50).mean().iloc[-1])
    dxy_makro_ok = dxy_kurs < dxy_sma50
    dxy_info = f"DXY {dxy_kurs:.2f} vs. SMA50 {dxy_sma50:.2f}"

markt_daten = {}
daily_dfs = {}
neuester_zeitstempel = str(pd.Timestamp.now())

for symbol, cfg in ASSETS.items():
    df_1h = yf.Ticker(cfg["yf_ticker"]).history(
        period="120d",
        interval="1h",
        prepost=not cfg["is_crypto"],
    ).dropna()
    df_4h = generiere_pa_vp_signale(df_1h)

    df_d = yf.Ticker(cfg["yf_ticker"]).history(
        period="18mo",
        interval="1d",
        auto_adjust=True,
    )[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if df_d.index.tz is not None:
        df_d.index = df_d.index.tz_localize(None)
    daily_dfs[symbol] = df_d

    close_4h = df_4h["Close"]
    sma_100 = sma(close_4h, 100)
    live_kurs, quelle = hole_live_kurs(symbol, cfg["is_crypto"], float(close_4h.iloc[-1]), us_hauptboerse)
    kerzen_zeit = str(df_4h.index[-1])
    neuester_zeitstempel = kerzen_zeit

    daily_close = df_d["Close"].dropna()
    daily_ema21 = float(daily_close.ewm(span=21, adjust=False).mean().iloc[-1]) if len(daily_close) >= 21 else live_kurs
    daily_trend_ok = live_kurs > daily_ema21

    poc_aktuell = float(df_4h["POC"].iloc[-1]) if pd.notna(df_4h["POC"].iloc[-1]) else live_kurs
    val_aktuell = float(df_4h["VAL"].iloc[-1]) if pd.notna(df_4h["VAL"].iloc[-1]) else live_kurs * 0.98
    vah_aktuell = float(df_4h["VAH"].iloc[-1]) if pd.notna(df_4h["VAH"].iloc[-1]) else live_kurs * 1.02
    delta_aktuell = float(df_4h["Delta"].iloc[-1]) if pd.notna(df_4h["Delta"].iloc[-1]) else 0.0
    rel_vol_aktuell = float(df_4h["Rel_Vol"].iloc[-1]) if pd.notna(df_4h["Rel_Vol"].iloc[-1]) else 1.0

    fp_info = berechne_footprint_und_waende(df_1h, df_4h, live_kurs)
    naechste_wid_pct = fp_info["naechste_wid_pct"]
    wand_frei = (naechste_wid_pct > 0.45) or (rel_vol_aktuell >= 1.15)
    vp_delta_ok = (live_kurs > poc_aktuell) and (delta_aktuell > 0) and wand_frei and daily_trend_ok

    ret_d = df_d["Close"].pct_change().fillna(0.0)
    vol20_d = float(ret_d.rolling(20).std().iloc[-1]) if len(ret_d) >= 20 else 0.015
    cat_stop_pct = round(min(0.12, max(0.05, vol20_d * CATASTROPHE_VOLA_MULT)), 4)

    markt_daten[symbol] = {
        "kurs": live_kurs,
        "quelle": quelle,
        "zeit": kerzen_zeit,
        "is_crypto": cfg["is_crypto"],
        "cluster": cfg["cluster"],
        "poc": poc_aktuell,
        "val": val_aktuell,
        "vah": vah_aktuell,
        "delta": delta_aktuell,
        "rel_vol": rel_vol_aktuell,
        "sma100": float(sma_100.iloc[-1]) if len(sma_100) > 0 else live_kurs,
        "daily_ema21": round(daily_ema21, 2),
        "daily_trend_ok": daily_trend_ok,
        "vol20_pct": round(vol20_d * 100.0, 2),
        "dyn_sl_pct": cat_stop_pct,
        "vp_delta_ok": vp_delta_ok,
        "vp_status": f"Quant v2 | Vol20 {vol20_d * 100:.2f}% | Cat-Stop {cat_stop_pct * 100:.1f}%",
        "absorption_pct": fp_info["absorption_pct"],
        "naechste_wid_pct": naechste_wid_pct,
        "waende": fp_info["waende"],
    }

konto = lade_konto()
meldungen = []
jetzt_de = datetime.now(ZoneInfo("Europe/Berlin"))
heute_de_str = jetzt_de.strftime("%Y-%m-%d")
dom_heute = jetzt_de.day

# Aktuelle Portfolio-Equity & Drawdown-Bremse berechnen
letzte_kurse = {sym: info["kurs"] for sym, info in markt_daten.items()}
pos_wert_jetzt = sum(
    float(b["position"]["units"]) * letzte_kurse[k.split(" | ")[0]]
    for k, b in konto["buckets"].items()
    if b.get("position") is not None
)
cash_summe_jetzt = sum(float(b.get("cash", 0.0)) for b in konto["buckets"].values())
portfolio_equity = cash_summe_jetzt + pos_wert_jetzt
konto["peak_equity"] = max(float(konto.get("peak_equity", STARTKAPITAL)), portfolio_equity)
curr_dd = (portfolio_equity - konto["peak_equity"]) / max(1.0, konto["peak_equity"])
dd_faktor = 0.5 if curr_dd <= -0.10 else 1.0

# 3. Katastrophen-Stops & Externe Schließungen jederzeit prüfen
for sym, cfg in ASSETS.items():
    broker_key = symbol_clean = sym.replace("/", "")
    broker_qty = broker_positionen.get(broker_key, 0.0)
    for strat_key, b in konto["buckets"].items():
        if not strat_key.startswith(f"{sym} | ") or b.get("position") is None:
            continue
        pos = b["position"]
        if float(pos["units"]) > 1e-6 and broker_qty <= 1e-6:
            exit_kurs = markt_daten[sym]["kurs"]
            erloes = float(pos["units"]) * exit_kurs
            gewinn_usd = erloes - float(pos["investiert_usd"])
            gewinn_pct = (gewinn_usd / float(pos["investiert_usd"]) * 100.0) if float(pos["investiert_usd"]) > 0 else 0.0
            b["cash"] = round(float(b["cash"]) + erloes, 2)
            b["position"] = None
            b["trades"] = int(b.get("trades", 0)) + 1
            logge_trade({
                "Strategie": strat_key,
                "Symbol": sym,
                "Einstieg_Zeit": pos["entry_time"],
                "Ausstieg_Zeit": markt_daten[sym]["zeit"],
                "Einstieg_Kurs": round(float(pos["entry_price"]), 2),
                "Ausstieg_Kurs": round(exit_kurs, 2),
                "Anteile": pos["units"],
                "Grund": "Alpaca Sync-Ausstieg",
                "Gewinn_USD": round(gewinn_usd, 2),
                "Gewinn_Pct": round(gewinn_pct, 2),
                "Topf_Neu": b["cash"],
            })
            meldungen.append(
                f"**[ALPACA SYNC | {strat_key}]**\n"
                f"• Position auf Alpaca geschlossen erkannt ({exit_kurs:.2f} $) | Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)**"
            )

# 4. Tages-Signale (Ein-/Ausstieg 1x pro Handelstag) + Katastrophen-Stop (jederzeit)
neuer_handelstag = konto.get("letzter_handelstag") != heute_de_str

for sym, strat_typ, max_tage in QUANT_STRATEGIEN:
    key = f"{sym} | {strat_typ}"
    bucket = konto["buckets"][key]
    cfg = ASSETS[sym]
    is_crypto = cfg["is_crypto"]
    handel_erlaubt = True if is_crypto else session_24_5_aktiv
    kurs = markt_daten[sym]["kurs"]
    zeitstempel = markt_daten[sym]["zeit"]

    entry_ok, exit_ok, vol20, cat_stop_pct = berechne_tages_signale(daily_dfs[sym], strat_typ, dom_heute)

    if bucket.get("position") is not None:
        pos = bucket["position"]
        pos["tage_gehalten"] = int(pos.get("tage_gehalten", 0)) + (1 if neuer_handelstag else 0)
        cat_stop_kurs = float(pos.get("cat_stop", float(pos["entry_price"]) * (1.0 - cat_stop_pct)))
        cat_hit = kurs <= cat_stop_kurs
        signal_exit_hit = neuer_handelstag and (exit_ok or pos["tage_gehalten"] >= max_tage)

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
                fill_kurs, fill_qty, order_msg = platziere_etf_order(
                    sym, "sell", anzahl=int(pos["units"]), us_hauptboerse=us_hauptboerse, fallback_kurs=kurs
                )
                if fill_qty <= 0:
                    print(f"Hinweis [{key}]: Verkauf pausiert ({order_msg}).")
                    continue
                exit_kurs = fill_kurs if fill_kurs > 0 else kurs
                anteile = fill_qty

            erloes = anteile * exit_kurs
            gewinn_usd = erloes - float(pos["investiert_usd"])
            gewinn_pct = (gewinn_usd / float(pos["investiert_usd"]) * 100.0) if float(pos["investiert_usd"]) > 0 else 0.0

            bucket["cash"] = round(float(bucket["cash"]) + erloes, 2)
            bucket["position"] = None
            bucket["trades"] = int(bucket.get("trades", 0)) + 1

            logge_trade({
                "Strategie": key,
                "Symbol": sym,
                "Einstieg_Zeit": pos["entry_time"],
                "Ausstieg_Zeit": zeitstempel,
                "Einstieg_Kurs": round(float(pos["entry_price"]), 2),
                "Ausstieg_Kurs": round(exit_kurs, 2),
                "Anteile": anteile,
                "Grund": grund,
                "Gewinn_USD": round(gewinn_usd, 2),
                "Gewinn_Pct": round(gewinn_pct, 2),
                "Topf_Neu": bucket["cash"],
            })
            meldungen.append(
                f"**[QUANT v2 VERKAUF | {key}]**\n"
                f"• Grund: **{grund}** | Kurs: **{exit_kurs:.2f} $** | Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)**"
            )

    elif neuer_handelstag and entry_ok and handel_erlaubt:
        cluster = cfg["cluster"]
        poe_gewicht = min(MAX_STRAT_EQUITY, max(0.05, ZIEL_TAGES_VOLA / vol20)) * dd_faktor
        ziel_budget = portfolio_equity * poe_gewicht

        cluster_belegt = sum(
            float(b["position"]["units"]) * letzte_kurse[k.split(" | ")[0]]
            for k, b in konto["buckets"].items()
            if b.get("position") is not None and ASSETS[k.split(" | ")[0]]["cluster"] == cluster
        )
        cluster_frei = max(0.0, (portfolio_equity * CLUSTER_CAPS[cluster]) - cluster_belegt)
        verfuegbarer_cash = sum(float(b.get("cash", 0.0)) for b in konto["buckets"].values())

        budget = min(ziel_budget, cluster_frei, verfuegbarer_cash * 0.995)
        if budget < 250.0:
            continue

        if is_crypto:
            investiert = round(budget, 2)
            fill_kurs, fill_qty = platziere_crypto_market_order(sym, "buy", betrag_usd=investiert)
            entry_kurs = fill_kurs if fill_kurs > 0 else kurs
            anteile = fill_qty if fill_qty > 0 else round(investiert / entry_kurs, 6)
        else:
            anzahl = int(budget // kurs)
            if anzahl < 1:
                continue
            fill_kurs, fill_qty, order_msg = platziere_etf_order(
                sym, "buy", anzahl=anzahl, us_hauptboerse=us_hauptboerse, fallback_kurs=kurs
            )
            if fill_qty < 1:
                print(f"Hinweis [{key}]: Einstieg pausiert ({order_msg}).")
                continue
            entry_kurs = fill_kurs if fill_kurs > 0 else kurs
            anteile = fill_qty
            investiert = round(anteile * entry_kurs, 2)

        # Cash aus freien Töpfen proportional entnehmen
        rest_bedarf = investiert
        for k_topf, b_topf in konto["buckets"].items():
            if b_topf.get("position") is None and rest_bedarf > 0:
                entnahme = min(float(b_topf.get("cash", 0.0)), rest_bedarf)
                b_topf["cash"] = round(float(b_topf.get("cash", 0.0)) - entnahme, 2)
                rest_bedarf = round(rest_bedarf - entnahme, 2)

        bucket["position"] = {
            "entry_time": zeitstempel,
            "entry_price": round(entry_kurs, 2),
            "units": anteile,
            "investiert_usd": investiert,
            "trailing_sl": round(entry_kurs * (1.0 - cat_stop_pct), 2),
            "cat_stop": round(entry_kurs * (1.0 - cat_stop_pct), 2),
            "tage_gehalten": 0,
            "teilgewinn_genommen": False,
        }
        meldungen.append(
            f"**[QUANT v2 KAUF | {key}]**\n"
            f"• Einstieg: **{entry_kurs:.2f} $** | Einsatz: **{investiert:,.2f} $** ({poe_gewicht * 100:.1f} % PoE)\n"
            f"• Katastrophen-Stop ({cat_stop_pct * 100:.1f} %): **{bucket['position']['cat_stop']:.2f} $** | Max. Haltedauer: **{max_tage}d**"
        )

if neuer_handelstag:
    konto["letzter_handelstag"] = heute_de_str

# 5. Gesamtwert, Telemetrie & Abendreport (22:05 MEZ)
gesamt_wert = 0.0
gesamt_cash = 0.0
offene_pos_anzahl = 0
gesamt_trades = 0

for key, bucket in konto["buckets"].items():
    sym = key.split(" | ")[0]
    kurs = float(markt_daten[sym]["kurs"])
    gesamt_trades += int(bucket.get("trades", 0))
    cash_b = float(bucket.get("cash", 0.0))
    gesamt_cash += cash_b
    if bucket.get("position") is not None:
        offene_pos_anzahl += 1
        gesamt_wert += float(bucket["position"]["units"]) * kurs + cash_b
    else:
        gesamt_wert += cash_b

start_kap = float(konto.get("startkapital", STARTKAPITAL))
gesamt_pnl = gesamt_wert - start_kap
gesamt_pct = (gesamt_pnl / start_kap) * 100.0 if start_kap > 0 else 0.0

abend_zeitfenster = (jetzt_de.hour == 22 and jetzt_de.minute >= 5) or (jetzt_de.hour == 23)
if abend_zeitfenster and konto.get("letzter_abendreport") != heute_de_str:
    konto["letzter_abendreport"] = heute_de_str
    meldungen.append(
        f"**[QUANT v2 TAGESREPORT {heute_de_str}]**\n"
        f"• Portfolio: **{gesamt_wert:,.2f} $** (**{gesamt_pnl:+,.2f} $ / {gesamt_pct:+.2f} %**)\n"
        f"• Aktive Bausteine: **{offene_pos_anzahl} / {len(QUANT_STRATEGIEN)}** | Trades: **{gesamt_trades}** | DD-Faktor: **{dd_faktor:.1f}x**"
    )

speichere_konto(konto)

signale_export = {}
for sym, strat_typ, _ in QUANT_STRATEGIEN:
    entry_ok, exit_ok, _, _ = berechne_tages_signale(daily_dfs[sym], strat_typ, dom_heute)
    signale_export[f"{sym} | {strat_typ}"] = {
        "symbol": sym,
        "is_crypto": ASSETS[sym]["is_crypto"],
        "makro_ok": True,
        "kauf": bool(entry_ok),
        "verkauf": bool(exit_ok),
        "info": f"Quant v2 ({strat_typ})",
    }

with open(TELEMETRIE_DATEI, "w", encoding="utf-8") as f:
    json.dump({
        "aktualisiert": jetzt_de.strftime("%Y-%m-%d %H:%M:%S MEZ"),
        "us_markt_offen": us_hauptboerse,
        "session_24_5_aktiv": session_24_5_aktiv,
        "session_name": session_name,
        "broker_equity": broker_equity,
        "broker_cash": broker_cash,
        "broker_positionen": broker_positionen_details,
        "portfolio_wert": round(gesamt_wert, 2),
        "portfolio_pnl": round(gesamt_pnl, 2),
        "portfolio_pct": round(gesamt_pct, 2),
        "dxy_kurs": round(dxy_kurs, 2),
        "dxy_sma50": round(dxy_sma50, 2),
        "dxy_makro_ok": dxy_makro_ok,
        "dxy_info": dxy_info,
        "maerkte": markt_daten,
        "signale": signale_export,
    }, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

print(f"\n=== QUANT v2 ENGINE (6 Kern-Bausteine | PoE + Cluster-Caps + Cat-Stop) | Stand: {neuester_zeitstempel} ===")
print(f"Alpaca Demokonto: Equity {broker_equity:,.2f} $ | Cash {broker_cash:,.2f} $")
print(f"Session:          {session_name} | DD-Faktor: {dd_faktor:.1f}x (DD: {curr_dd * 100:+.2f} %)")
print(f"Makro (DXY):      {dxy_info}\n")

for key, bucket in konto["buckets"].items():
    sym, strat_typ = key.split(" | ")
    kurs = float(markt_daten[sym]["kurs"])
    cfg = ASSETS[sym]
    handel_erlaubt = True if cfg["is_crypto"] else session_24_5_aktiv
    entry_ok, exit_ok, _, _ = berechne_tages_signale(daily_dfs[sym], strat_typ, dom_heute)
    diag = beschreibe_signal_diagnose(
        daily_dfs[sym], strat_typ, dom_heute, entry_ok, exit_ok, neuer_handelstag, handel_erlaubt
    )
    if bucket.get("position") is not None:
        pos = bucket["position"]
        wert = float(pos["units"]) * kurs + float(bucket.get("cash", 0.0))
        pnl = float(pos["units"]) * kurs - float(pos["investiert_usd"])
        status = f"INVESTIERT ({pos['units']} | Cat-SL: {pos['cat_stop']:.2f} $ | {pnl:+.2f} $)"
    else:
        wert = float(bucket.get("cash", 0.0))
        status = f"CASH ({diag})"
    print(f"• {key:<26} | Wert: {wert:9,.2f} $ | Trades: {bucket.get('trades', 0)} | {status}")

print("-" * 105)
print(f"QUANT v2 PORTFOLIO: {gesamt_wert:,.2f} $ ({gesamt_pnl:+,.2f} $ | {gesamt_pct:+.2f} %)")

if meldungen:
    text = "\n\n".join(meldungen)
    print("\n" + text.replace("**", ""))
    sende_discord(text)