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
import pandas as pd
import yfinance as yf
from strategies.sma_crossover import sma
from strategies.rsi_strategy import rsi
from strategies.bollinger_strategy import bollinger_lower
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

STARTKAPITAL = 90_000.0          # 90.000 $ aktives Bot-Budget (10.000 $ Puffer im 100k Demokonto)
ATR_STOP_MULTIPLIKATOR = 2.0     # Dynamischer Stop = 2,0x ATR(14)
MIN_TRAILING_SL = 0.015          # Mindestens 1,5 % Stop-Abstand (ruhige ETFs/Gold)
MAX_TRAILING_SL = 0.045          # Maximal 4,5 % Stop-Abstand (volatile Coins wie SOL)
TEILGEWINN_TRIGGER = 0.020       # Ab +2,0 % Gewinn: 50 % Teilgewinn sichern + Break-Even
TEILGEWINN_ANTEIL = 0.50         # 50 % der Position glattstellen
ZIEL_ATR_PCT = 0.015             # 1,5 % Ziel-Volatilität für Positionsgrößen-Sizing
MAX_OVERNIGHT_SPREAD_PCT = 0.20  # Max. erlaubter Bid/Ask-Spread in Asien/Pre/After-Hours

ASSETS = {
    "BTC/USD": {"yf_ticker": "BTC-USD", "anteil": 0.20, "dxy_filter": False, "is_crypto": True},
    "ETH/USD": {"yf_ticker": "ETH-USD", "anteil": 0.15, "dxy_filter": False, "is_crypto": True},
    "SOL/USD": {"yf_ticker": "SOL-USD", "anteil": 0.15, "dxy_filter": False, "is_crypto": True},
    "NVDA": {"yf_ticker": "NVDA", "anteil": 0.20, "dxy_filter": False, "is_crypto": False},
    "QQQM": {"yf_ticker": "QQQM", "anteil": 0.10, "dxy_filter": False, "is_crypto": False},
    "GLD": {"yf_ticker": "GLD", "anteil": 0.10, "dxy_filter": True, "is_crypto": False},
    "SLV": {"yf_ticker": "SLV", "anteil": 0.10, "dxy_filter": True, "is_crypto": False},
}

STRATEGIE_GEWICHTUNG = {
    "Fast EMA (9/21)": 0.50,
    "RSI Momentum": 0.30,
    "Bollinger Rebound": 0.20,
}


def ema(values, n: int) -> pd.Series:
    return pd.Series(values).ewm(span=n, adjust=False).mean()


def berechne_atr_pct(df: pd.DataFrame, n: int = 14) -> float:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_serie = (tr.rolling(n).mean() / df["Close"]).fillna(ZIEL_ATR_PCT)
    return float(atr_serie.iloc[-1])


def berechne_dynamischen_stop_pct(atr_pct: float) -> float:
    """Berechnet den volatilitätsabhängigen Trailing-Stop zwischen 1,5 % und 4,5 %."""
    if atr_pct <= 0:
        return 0.025
    roh_stop = atr_pct * ATR_STOP_MULTIPLIKATOR
    return round(min(MAX_TRAILING_SL, max(MIN_TRAILING_SL, roh_stop)), 4)


def ziel_gewichtung() -> dict[str, float]:
    gewichte = {}
    for symbol, asset_cfg in ASSETS.items():
        for strat_name, strat_anteil in STRATEGIE_GEWICHTUNG.items():
            gewichte[f"{symbol} | {strat_name}"] = asset_cfg["anteil"] * strat_anteil
    return gewichte


def aktuelle_us_session() -> tuple[bool, str]:
    """
    Prüft, ob der 24/5-Handel (Asien Overnight, Europa Pre-Market, US Regular, After-Hours)
    aktiv ist und liefert den Namen der aktuellen Session zurück.
    """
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
        "User-Agent": "SwingTerminalBot245/11.0",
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
    """Holt aktuellen Bid- und Ask-Kurs für Spread-Prüfung & Extended-Hours-Limits."""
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
    return fallback_kurs, "Yahoo 1h-Close"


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
    """
    Sendet Market-Orders während der US-Hauptbörse (15:30–22:00 MEZ) und
    spread-geschützte Limit-Orders (extended_hours=True) in Asien, Pre-Market & After-Hours.
    """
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


def platziere_server_trailing_stop(symbol: str, anzahl: int, trail_anteil: float) -> tuple[str, float]:
    order_daten = {
        "symbol": symbol,
        "qty": str(anzahl),
        "side": "sell",
        "type": "trailing_stop",
        "trail_percent": f"{trail_anteil * 100:.1f}",
        "time_in_force": "gtc",
    }
    order = alpaca_request(f"{TRADING_URL}/orders", method="POST", payload=order_daten)
    order_id = order["id"]
    stop_preis = float(order["stop_price"]) if order.get("stop_price") else 0.0
    return order_id, stop_preis


def storniere_server_stop(order_id: str) -> dict:
    try:
        alpaca_request(f"{TRADING_URL}/orders/{order_id}", method="DELETE")
        time.sleep(0.4)
    except RuntimeError:
        pass
    return alpaca_request(f"{TRADING_URL}/orders/{order_id}")


def sende_discord(nachricht: str):
    if not WEBHOOK_URL:
        return
    daten = json.dumps({"content": nachricht}).encode("utf-8")
    anfrage = urllib.request.Request(
        WEBHOOK_URL,
        data=daten,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "SwingTerminalBot245/11.0",
        },
    )
    try:
        with urllib.request.urlopen(anfrage, timeout=10):
            pass
    except Exception as e:
        print(f"Discord-Hinweis: {e}")


def neues_portfolio(bestehende_buckets: dict | None = None) -> dict:
    gewichte = ziel_gewichtung()
    buckets = {}
    bereits_investiert = 0.0
    offene_positionen = {}

    if bestehende_buckets:
        for key, old_b in bestehende_buckets.items():
            if key in gewichte and old_b.get("position") is not None:
                offene_positionen[key] = old_b["position"]
                bereits_investiert += float(old_b["position"].get("investiert_usd", 0.0))

    freies_start_cash = max(0.0, STARTKAPITAL - bereits_investiert)
    freie_keys = [k for k in gewichte if k not in offene_positionen]
    freie_gewichte_summe = sum(gewichte[k] for k in freie_keys) or 1.0

    for key in gewichte:
        if key in offene_positionen:
            buckets[key] = {
                "cash": 0.0,
                "position": offene_positionen[key],
                "trades": bestehende_buckets[key].get("trades", 0) if bestehende_buckets else 0,
            }
        else:
            anteil_norm = gewichte[key] / freie_gewichte_summe
            buckets[key] = {
                "cash": round(freies_start_cash * anteil_norm, 2),
                "position": None,
                "trades": bestehende_buckets.get(key, {}).get("trades", 0) if bestehende_buckets else 0,
            }

    return {
        "startkapital": STARTKAPITAL,
        "letzter_abendreport": None,
        "buckets": buckets,
    }


def lade_konto() -> dict:
    erwartete_keys = set(ziel_gewichtung().keys())
    if os.path.exists(KONTO_DATEI):
        with open(KONTO_DATEI, "r", encoding="utf-8") as f:
            daten = json.load(f)
        if (
            "buckets" in daten
            and set(daten["buckets"].keys()) == erwartete_keys
            and float(daten.get("startkapital", 0.0)) == STARTKAPITAL
        ):
            daten.setdefault("letzter_abendreport", None)
            return daten
        return neues_portfolio(daten.get("buckets"))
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


# 1. Alpaca-Verbindung, Session-Status, Kontostand, offene Orders & Positionen laden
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
offene_orders_raw = alpaca_request(f"{TRADING_URL}/orders?status=open")
offene_orders = {
    o["id"]: o
    for o in (offene_orders_raw if isinstance(offene_orders_raw, list) else [])
}

# 2. Makro-Daten: US-Dollar-Index (DXY < 50-Tage-SMA) für Edelmetalle (GLD & SLV)
dxy_raw = yf.Ticker("DX-Y.NYB").history(period="120d", interval="1d")["Close"].dropna()
dxy_makro_ok = True
dxy_kurs = 0.0
dxy_sma50 = 0.0
dxy_info = "Neutral"
heute_datum = pd.Timestamp.now(tz="America/New_York").date()

if len(dxy_raw) > 50:
    dxy_raw.index = dxy_raw.index.tz_localize(None)
    dxy_raw = dxy_raw.sort_index()
    dxy_abgeschlossen = dxy_raw[dxy_raw.index.date < heute_datum]
    if len(dxy_abgeschlossen) < 50:
        dxy_abgeschlossen = dxy_raw

    dxy_kurs = float(dxy_abgeschlossen.iloc[-1])
    dxy_sma50 = float(dxy_abgeschlossen.rolling(50).mean().iloc[-1])
    dxy_makro_ok = dxy_kurs < dxy_sma50
    dxy_info = (
        f"{dxy_kurs:.2f} < SMA50 {dxy_sma50:.2f} (Rückenwind – Gold/Silber aktiv)"
        if dxy_makro_ok
        else f"{dxy_kurs:.2f} > SMA50 {dxy_sma50:.2f} (Gegenwind – Gold/Silber pausiert, Krypto & Tech aktiv)"
    )

# 3. Marktdaten (inkl. Pre/After-Market), Multi-Timeframe-Trend, ATR-Stop & Signale berechnen
markt_daten = {}
signale = {}
neuester_zeitstempel = str(pd.Timestamp.now())

for symbol, asset_cfg in ASSETS.items():
    daten_1h = yf.Ticker(asset_cfg["yf_ticker"]).history(
        period="120d",
        interval="1h",
        prepost=not asset_cfg["is_crypto"],
    ).dropna()
    daten = generiere_pa_vp_signale(daten_1h)

    close = daten["Close"]
    ema_9 = ema(close, 9)
    ema_21 = ema(close, 21)
    sma_100 = sma(close, 100)
    rsi_14 = rsi(close, 14)
    bb_low = bollinger_lower(close, 20, 1.5)

    atr_pct = berechne_atr_pct(daten)
    dyn_sl_pct = berechne_dynamischen_stop_pct(atr_pct)
    size_faktor = min(1.0, max(0.45, ZIEL_ATR_PCT / atr_pct)) if atr_pct > 0 else 1.0

    live_kurs, quelle = hole_live_kurs(
        symbol, asset_cfg["is_crypto"], float(close.iloc[-1]), us_hauptboerse
    )
    kerzen_zeit = str(daten.index[-1])
    neuester_zeitstempel = kerzen_zeit

    # Übergeordneter Tages-Trend (Daily Close > Daily EMA 21) als Multi-Timeframe-Filter
    daily_close = daten_1h["Close"].resample("1D").last().dropna()
    if len(daily_close) >= 21:
        daily_ema21 = float(ema(daily_close, 21).iloc[-1])
        daily_trend_ok = live_kurs > daily_ema21
    else:
        daily_ema21 = float(ema_21.iloc[-1])
        daily_trend_ok = True

    poc_val = daten["POC"].iloc[-1]
    poc_aktuell = float(poc_val) if pd.notna(poc_val) else 0.0
    val_aktuell = float(daten["VAL"].iloc[-1]) if pd.notna(daten["VAL"].iloc[-1]) else 0.0
    vah_aktuell = float(daten["VAH"].iloc[-1]) if pd.notna(daten["VAH"].iloc[-1]) else 0.0
    delta_val = daten["Delta"].iloc[-1]
    delta_aktuell = float(delta_val) if pd.notna(delta_val) else 0.0
    rel_vol_aktuell = float(daten["Rel_Vol"].iloc[-1]) if pd.notna(daten["Rel_Vol"].iloc[-1]) else 1.0

    fp_info = berechne_footprint_und_waende(daten_1h, daten, live_kurs)
    naechste_wid_pct = fp_info["naechste_wid_pct"]
    wand_frei = (naechste_wid_pct > 0.45) or (rel_vol_aktuell >= 1.15)
    vp_delta_ok = (live_kurs > poc_aktuell) and (delta_aktuell > 0) and wand_frei and daily_trend_ok

    if not daily_trend_ok:
        vp_status = f"D1-Trend blockiert (< Daily EMA21 {daily_ema21:.2f} $)"
    elif live_kurs <= poc_aktuell and delta_aktuell <= 0:
        vp_status = f"VP/Delta blockiert (<= POC {poc_aktuell:.2f} $ & Delta -)"
    elif live_kurs <= poc_aktuell:
        vp_status = f"VP blockiert (<= POC {poc_aktuell:.2f} $)"
    elif delta_aktuell <= 0:
        vp_status = f"Delta blockiert (Delta < 0 | POC {poc_aktuell:.2f} $)"
    elif not wand_frei:
        vp_status = f"Wand blockiert (Wid +{naechste_wid_pct:.2f} % voraus)"
    else:
        vp_status = (
            f"D1+VP+Delta OK (> POC {poc_aktuell:.2f} $ | ATR-SL {dyn_sl_pct * 100:.1f} %)"
        )

    markt_daten[symbol] = {
        "kurs": live_kurs,
        "quelle": quelle,
        "zeit": kerzen_zeit,
        "is_crypto": asset_cfg["is_crypto"],
        "poc": poc_aktuell,
        "val": val_aktuell,
        "vah": vah_aktuell,
        "delta": delta_aktuell,
        "rel_vol": rel_vol_aktuell,
        "ema9": float(ema_9.iloc[-1]),
        "ema21": float(ema_21.iloc[-1]),
        "sma100": float(sma_100.iloc[-1]),
        "daily_ema21": round(daily_ema21, 2),
        "daily_trend_ok": daily_trend_ok,
        "rsi": float(rsi_14.iloc[-1]),
        "atr_pct": atr_pct,
        "dyn_sl_pct": dyn_sl_pct,
        "size_faktor": size_faktor,
        "vp_delta_ok": vp_delta_ok,
        "vp_status": vp_status,
        "absorption_pct": fp_info["absorption_pct"],
        "naechste_wid_pct": naechste_wid_pct,
        "waende": fp_info["waende"],
    }

    makro_ok = dxy_makro_ok if asset_cfg["dxy_filter"] else True

    ema_kreuz_kauf = ema_9.iloc[-2] <= ema_21.iloc[-2] and ema_9.iloc[-1] > ema_21.iloc[-1]
    ema_pullback_kauf = (
        live_kurs > sma_100.iloc[-1]
        and ema_9.iloc[-1] > ema_21.iloc[-1]
        and close.iloc[-2] <= ema_21.iloc[-2]
        and live_kurs > ema_21.iloc[-1]
    )

    ema_basis_info = (
        f"EMA9 {ema_9.iloc[-1]:.2f} > EMA21 {ema_21.iloc[-1]:.2f}"
        if ema_9.iloc[-1] > ema_21.iloc[-1]
        else f"EMA9 {ema_9.iloc[-1]:.2f} < EMA21 {ema_21.iloc[-1]:.2f}"
    )

    signale[f"{symbol} | Fast EMA (9/21)"] = {
        "symbol": symbol,
        "is_crypto": asset_cfg["is_crypto"],
        "makro_ok": makro_ok,
        "kauf": (ema_kreuz_kauf or ema_pullback_kauf) and makro_ok and vp_delta_ok,
        "verkauf": ema_9.iloc[-2] >= ema_21.iloc[-2] and ema_9.iloc[-1] < ema_21.iloc[-1],
        "info": f"{ema_basis_info} | {vp_status}",
    }

    signale[f"{symbol} | RSI Momentum"] = {
        "symbol": symbol,
        "is_crypto": asset_cfg["is_crypto"],
        "makro_ok": makro_ok,
        "kauf": (
            live_kurs > sma_100.iloc[-1]
            and rsi_14.iloc[-2] <= 42
            and rsi_14.iloc[-1] > 42
            and makro_ok
            and vp_delta_ok
        ),
        "verkauf": rsi_14.iloc[-2] >= 75 and rsi_14.iloc[-1] < 75,
        "info": f"RSI={rsi_14.iloc[-1]:.1f} | {vp_status}",
    }

    signale[f"{symbol} | Bollinger Rebound"] = {
        "symbol": symbol,
        "is_crypto": asset_cfg["is_crypto"],
        "makro_ok": makro_ok,
        "kauf": (
            live_kurs > sma_100.iloc[-1]
            and close.iloc[-2] <= bb_low.iloc[-2]
            and live_kurs > bb_low.iloc[-1]
            and makro_ok
            and vp_delta_ok
        ),
        "verkauf": live_kurs < sma_100.iloc[-1],
        "info": f"BB-Low: {bb_low.iloc[-1]:.2f} $ | {vp_status}",
    }

konto = lade_konto()
meldungen = []
trade_geschlossen = False

# 4. Alpaca-Selbstabgleich (Reconciliation)
for symbol, asset_cfg in ASSETS.items():
    broker_key = symbol.replace("/", "")
    broker_qty = broker_positionen.get(broker_key, 0.0)
    asset_buckets = [
        (k, b) for k, b in konto["buckets"].items()
        if signale[k]["symbol"] == symbol and b["position"] is not None
    ]
    lokale_qty = sum(float(b["position"]["units"]) for _, b in asset_buckets)

    if lokale_qty > 1e-6 and broker_qty <= 1e-6:
        for key, bucket in asset_buckets:
            pos = bucket["position"]
            exit_kurs = markt_daten[symbol]["kurs"]
            sl_order_id = pos.get("sl_order_id")
            if sl_order_id:
                try:
                    info = alpaca_request(f"{TRADING_URL}/orders/{sl_order_id}")
                    if info.get("status") == "filled" and info.get("filled_avg_price"):
                        exit_kurs = float(info["filled_avg_price"])
                except Exception:
                    pass

            erloes = float(pos["units"]) * exit_kurs
            gewinn_usd = erloes - pos["investiert_usd"]
            gewinn_pct = (gewinn_usd / pos["investiert_usd"]) * 100
            bucket["cash"] = round(bucket["cash"] + erloes, 2)
            bucket["position"] = None
            bucket["trades"] += 1
            trade_geschlossen = True

            logge_trade({
                "Strategie": key,
                "Symbol": symbol,
                "Einstieg_Zeit": pos["entry_time"],
                "Ausstieg_Zeit": markt_daten[symbol]["zeit"],
                "Einstieg_Kurs": round(pos["entry_price"], 2),
                "Ausstieg_Kurs": round(exit_kurs, 2),
                "Anteile": pos["units"],
                "Grund": "Alpaca Sync-Ausstieg",
                "Gewinn_USD": round(gewinn_usd, 2),
                "Gewinn_Pct": round(gewinn_pct, 2),
                "Topf_Neu": bucket["cash"],
            })
            meldungen.append(
                f"**[ALPACA SYNC | {key}]**\n"
                f"• Position auf Alpaca geschlossen erkannt ({exit_kurs:.2f} $) | Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)**"
            )

    elif not asset_cfg["is_crypto"] and broker_qty > 0:
        for key, bucket in asset_buckets:
            pos = bucket["position"]
            sl_id = pos.get("sl_order_id")
            sl_anteil = float(pos.get("sl_pct", markt_daten[symbol]["dyn_sl_pct"]))
            if sl_id and sl_id not in offene_orders:
                try:
                    sl_check = alpaca_request(f"{TRADING_URL}/orders/{sl_id}")
                    if sl_check.get("status") != "filled":
                        neue_id, neuer_stop = platziere_server_trailing_stop(symbol, int(pos["units"]), sl_anteil)
                        pos["sl_order_id"] = neue_id
                        if neuer_stop > 0:
                            pos["trailing_sl"] = max(pos["trailing_sl"], round(neuer_stop, 2))
                        meldungen.append(
                            f"**[STOP-SCHUTZ ERNEUERT | {key}]**\n"
                            f"• Serverseitiger {sl_anteil * 100:.1f} % ATR-Trailing-Stop für {pos['units']} Stk {symbol} neu gesetzt ({pos['trailing_sl']:.2f} $)."
                        )
                except Exception:
                    pass

# 5. Alle 21 Strategie-Töpfe verwalten (ATR-Trailing-Stop + 50 % Teilgewinn + Break-Even)
for key, bucket in konto["buckets"].items():
    sig = signale[key]
    symbol = sig["symbol"]
    is_crypto = sig["is_crypto"]
    handel_erlaubt = True if is_crypto else session_24_5_aktiv
    aktueller_kurs = markt_daten[symbol]["kurs"]
    zeitstempel = markt_daten[symbol]["zeit"]
    akt_dyn_sl_pct = markt_daten[symbol]["dyn_sl_pct"]

    if bucket["position"] is not None:
        pos = bucket["position"]
        entry_price = float(pos["entry_price"])
        sl_anteil = float(pos.get("sl_pct", akt_dyn_sl_pct))
        teilgewinn_aktiv = bool(pos.get("teilgewinn_genommen", False))
        rendite_pct = (aktueller_kurs - entry_price) / entry_price if entry_price > 0 else 0.0

        # --- KRYPTO (24/7) ---
        if is_crypto:
            # 1) 50-%-Teilgewinnmitnahme ab +2,0 % + Break-Even-Stop
            if not teilgewinn_aktiv and rendite_pct >= TEILGEWINN_TRIGGER:
                verfuegbar = hole_verfuegbare_crypto_menge(symbol)
                gesamt_units = min(float(pos["units"]), verfuegbar) if verfuegbar > 0 else float(pos["units"])
                verkaufs_qty = math.floor((gesamt_units * TEILGEWINN_ANTEIL) * 1_000_000) / 1_000_000

                if verkaufs_qty * aktueller_kurs >= 10.0:
                    fill_kurs, fill_qty = platziere_crypto_market_order(symbol, "sell", qty=verkaufs_qty)
                    if fill_qty > 0:
                        exit_kurs = fill_kurs if fill_kurs > 0 else aktueller_kurs
                        ratio = min(1.0, fill_qty / float(pos["units"]))
                        teil_investiert = round(float(pos["investiert_usd"]) * ratio, 2)
                        erloes = fill_qty * exit_kurs
                        gewinn_usd = erloes - teil_investiert
                        gewinn_pct = (gewinn_usd / teil_investiert) * 100 if teil_investiert > 0 else 0.0

                        bucket["cash"] = round(bucket["cash"] + erloes, 2)
                        bucket["trades"] += 1
                        pos["units"] = round(max(0.0, float(pos["units"]) - fill_qty), 6)
                        pos["investiert_usd"] = round(max(0.0, float(pos["investiert_usd"]) - teil_investiert), 2)
                        pos["teilgewinn_genommen"] = True
                        be_stop = round(entry_price * 1.001, 2)
                        pos["trailing_sl"] = max(float(pos["trailing_sl"]), be_stop)

                        logge_trade({
                            "Strategie": key,
                            "Symbol": symbol,
                            "Einstieg_Zeit": pos["entry_time"],
                            "Ausstieg_Zeit": zeitstempel,
                            "Einstieg_Kurs": round(entry_price, 2),
                            "Ausstieg_Kurs": round(exit_kurs, 2),
                            "Anteile": round(fill_qty, 6),
                            "Grund": "Teilgewinn +2,0 % (50 % + Break-Even)",
                            "Gewinn_USD": round(gewinn_usd, 2),
                            "Gewinn_Pct": round(gewinn_pct, 2),
                            "Topf_Neu": bucket["cash"],
                        })

                        meldungen.append(
                            f"**[TEILGEWINN +2 % | {key}]**\n"
                            f"• 50 % verkauft ({fill_qty:.5f} {symbol.split('/')[0]}) @ **{exit_kurs:.2f} $** → **{gewinn_usd:+.2f} $ gesichert**\n"
                            f"• Restposition läuft risikofrei weiter (Break-Even SL: **{pos['trailing_sl']:.2f} $**)"
                        )

            # 2) Vollständiger Ausstieg bei Stop-Loss oder Verkaufssignal
            stop_ausgeloest = aktueller_kurs <= float(pos["trailing_sl"])
            if stop_ausgeloest or sig["verkauf"]:
                grund = (
                    f"Break-Even / ATR-Stop ({sl_anteil * 100:.1f} %)"
                    if stop_ausgeloest
                    else f"{key} Verkaufssignal"
                )
                verfuegbar = hole_verfuegbare_crypto_menge(symbol)
                verkaufs_qty = min(float(pos["units"]), verfuegbar) if verfuegbar > 0 else float(pos["units"])

                fill_kurs, fill_qty = platziere_crypto_market_order(symbol, "sell", qty=verkaufs_qty)
                exit_kurs = fill_kurs if fill_kurs > 0 else aktueller_kurs
                verkaufte_anteile = fill_qty if fill_qty > 0 else verkaufs_qty

                erloes = verkaufte_anteile * exit_kurs
                gewinn_usd = erloes - pos["investiert_usd"]
                gewinn_pct = (gewinn_usd / pos["investiert_usd"]) * 100 if pos["investiert_usd"] > 0 else 0.0

                bucket["cash"] = round(bucket["cash"] + erloes, 2)
                bucket["position"] = None
                bucket["trades"] += 1
                trade_geschlossen = True

                logge_trade({
                    "Strategie": key,
                    "Symbol": symbol,
                    "Einstieg_Zeit": pos["entry_time"],
                    "Ausstieg_Zeit": zeitstempel,
                    "Einstieg_Kurs": round(entry_price, 2),
                    "Ausstieg_Kurs": round(exit_kurs, 2),
                    "Anteile": round(verkaufte_anteile, 6),
                    "Grund": grund,
                    "Gewinn_USD": round(gewinn_usd, 2),
                    "Gewinn_Pct": round(gewinn_pct, 2),
                    "Topf_Neu": bucket["cash"],
                })

                meldungen.append(
                    f"**[VERKAUF {symbol} | {key}]**\n"
                    f"• Grund: **{grund}** | Fill-Kurs: **{exit_kurs:.2f} $**\n"
                    f"• Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)** | Topf neu: **{bucket['cash']:.2f} $**"
                )
            else:
                neuer_sl = round(aktueller_kurs * (1 - sl_anteil), 2)
                if neuer_sl > float(pos["trailing_sl"]):
                    pos["trailing_sl"] = neuer_sl
            continue

        # --- US-AKTIEN & EDELMETALL-ETFs (24/5: Asien, Europa, US-Hauptbörse & After-Hours) ---
        sl_order_id = pos.get("sl_order_id")
        sl_status_info = alpaca_request(f"{TRADING_URL}/orders/{sl_order_id}") if sl_order_id else {}

        if sl_status_info.get("status") == "filled":
            exit_kurs = float(sl_status_info["filled_avg_price"])
            verkaufte_anteile = int(float(sl_status_info["filled_qty"]))
            exit_zeit = sl_status_info.get("filled_at") or zeitstempel

            erloes = verkaufte_anteile * exit_kurs
            gewinn_usd = erloes - pos["investiert_usd"]
            gewinn_pct = (gewinn_usd / pos["investiert_usd"]) * 100 if pos["investiert_usd"] > 0 else 0.0

            bucket["cash"] = round(bucket["cash"] + erloes, 2)
            bucket["position"] = None
            bucket["trades"] += 1
            trade_geschlossen = True

            logge_trade({
                "Strategie": key,
                "Symbol": symbol,
                "Einstieg_Zeit": pos["entry_time"],
                "Ausstieg_Zeit": exit_zeit,
                "Einstieg_Kurs": round(entry_price, 2),
                "Ausstieg_Kurs": round(exit_kurs, 2),
                "Anteile": verkaufte_anteile,
                "Grund": f"Alpaca ATR-Trailing-Stop ({sl_anteil * 100:.1f} %)",
                "Gewinn_USD": round(gewinn_usd, 2),
                "Gewinn_Pct": round(gewinn_pct, 2),
                "Topf_Neu": bucket["cash"],
            })

            meldungen.append(
                f"**[STOP-LOSS AUSGEFÜHRT | {key}]**\n"
                f"• Fill-Kurs: **{exit_kurs:.2f} $** ({verkaufte_anteile} Stk {symbol})\n"
                f"• Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)** | Topf neu: **{bucket['cash']:.2f} $**"
            )
            continue

        if sl_status_info.get("stop_price"):
            pos["trailing_sl"] = max(float(pos["trailing_sl"]), round(float(sl_status_info["stop_price"]), 2))

        # 1) 50-%-Teilgewinnmitnahme ab +2,0 % + Break-Even-Stop für ETFs/Aktien
        if not teilgewinn_aktiv and rendite_pct >= TEILGEWINN_TRIGGER and handel_erlaubt:
            akt_units = int(pos["units"])
            be_stop = round(entry_price * 1.001, 2)

            if akt_units < 2:
                # Bei nur 1 Aktie zumindest Break-Even-Stop aktivieren
                pos["teilgewinn_genommen"] = True
                pos["trailing_sl"] = max(float(pos["trailing_sl"]), be_stop)
                meldungen.append(
                    f"**[BREAK-EVEN AKTIVIERT | {key}]**\n"
                    f"• {symbol} liegt > +2,0 % im Plus – Stop-Loss auf Break-Even (**{pos['trailing_sl']:.2f} $**) nachgezogen."
                )
            else:
                verkaufs_qty = akt_units // 2
                if sl_order_id:
                    storno_info = storniere_server_stop(sl_order_id)
                    if storno_info.get("status") == "filled":
                        continue

                fill_kurs, fill_qty, order_msg = platziere_etf_order(
                    symbol,
                    "sell",
                    anzahl=verkaufs_qty,
                    us_hauptboerse=us_hauptboerse,
                    fallback_kurs=aktueller_kurs,
                )
                if fill_qty > 0:
                    exit_kurs = fill_kurs if fill_kurs > 0 else aktueller_kurs
                    ratio = fill_qty / akt_units
                    teil_investiert = round(float(pos["investiert_usd"]) * ratio, 2)
                    erloes = fill_qty * exit_kurs
                    gewinn_usd = erloes - teil_investiert
                    gewinn_pct = (gewinn_usd / teil_investiert) * 100 if teil_investiert > 0 else 0.0

                    neue_units = akt_units - fill_qty
                    bucket["cash"] = round(bucket["cash"] + erloes, 2)
                    bucket["trades"] += 1
                    pos["units"] = neue_units
                    pos["investiert_usd"] = round(max(0.0, float(pos["investiert_usd"]) - teil_investiert), 2)
                    pos["teilgewinn_genommen"] = True
                    pos["trailing_sl"] = max(float(pos["trailing_sl"]), be_stop)

                    neue_sl_id, server_sl = platziere_server_trailing_stop(symbol, neue_units, sl_anteil)
                    pos["sl_order_id"] = neue_sl_id
                    if server_sl > 0:
                        pos["trailing_sl"] = max(float(pos["trailing_sl"]), round(server_sl, 2))

                    logge_trade({
                        "Strategie": key,
                        "Symbol": symbol,
                        "Einstieg_Zeit": pos["entry_time"],
                        "Ausstieg_Zeit": zeitstempel,
                        "Einstieg_Kurs": round(entry_price, 2),
                        "Ausstieg_Kurs": round(exit_kurs, 2),
                        "Anteile": fill_qty,
                        "Grund": "Teilgewinn +2,0 % (50 % + Break-Even)",
                        "Gewinn_USD": round(gewinn_usd, 2),
                        "Gewinn_Pct": round(gewinn_pct, 2),
                        "Topf_Neu": bucket["cash"],
                    })

                    meldungen.append(
                        f"**[TEILGEWINN +2 % | {key}]**\n"
                        f"• {fill_qty} Stk {symbol} verkauft @ **{exit_kurs:.2f} $** → **{gewinn_usd:+.2f} $ gesichert**\n"
                        f"• Rest ({neue_units} Stk) läuft risikofrei weiter (Break-Even SL: **{pos['trailing_sl']:.2f} $**)"
                    )
                else:
                    # Falls Extended-Hours-Limit nicht sofort griff: Server-Stop für volle Stückzahl wiederherstellen
                    neue_sl_id, _ = platziere_server_trailing_stop(symbol, akt_units, sl_anteil)
                    pos["sl_order_id"] = neue_sl_id
                    print(f"Hinweis [{key}]: Teilgewinn-Order pausiert ({order_msg}).")

        # 2) Trailing-Stop lokal nachziehen & 24/5-Ausstieg prüfen
        neuer_sl_lokal = round(aktueller_kurs * (1 - sl_anteil), 2)
        if neuer_sl_lokal > float(pos["trailing_sl"]):
            pos["trailing_sl"] = neuer_sl_lokal

        overnight_stop_hit = (not us_hauptboerse) and (aktueller_kurs <= float(pos["trailing_sl"]))

        if (sig["verkauf"] or overnight_stop_hit) and handel_erlaubt:
            if pos.get("sl_order_id"):
                storno_info = storniere_server_stop(pos["sl_order_id"])
                if storno_info.get("status") == "filled":
                    continue

            fill_kurs, fill_qty, order_msg = platziere_etf_order(
                symbol,
                "sell",
                anzahl=int(pos["units"]),
                us_hauptboerse=us_hauptboerse,
                fallback_kurs=aktueller_kurs,
            )
            if fill_qty <= 0:
                neue_sl_id, _ = platziere_server_trailing_stop(symbol, int(pos["units"]), sl_anteil)
                pos["sl_order_id"] = neue_sl_id
                print(f"Hinweis [{key}]: Verkauf pausiert ({order_msg}).")
                continue

            exit_kurs = fill_kurs if fill_kurs > 0 else aktueller_kurs
            verkaufte_anteile = fill_qty
            verkaufs_grund = (
                f"24/5 ATR-Stop ({sl_anteil * 100:.1f} % | {session_name})"
                if overnight_stop_hit
                else f"{key} Verkaufssignal ({session_name})"
            )

            erloes = verkaufte_anteile * exit_kurs
            gewinn_usd = erloes - pos["investiert_usd"]
            gewinn_pct = (gewinn_usd / pos["investiert_usd"]) * 100 if pos["investiert_usd"] > 0 else 0.0

            bucket["cash"] = round(bucket["cash"] + erloes, 2)
            bucket["position"] = None
            bucket["trades"] += 1
            trade_geschlossen = True

            logge_trade({
                "Strategie": key,
                "Symbol": symbol,
                "Einstieg_Zeit": pos["entry_time"],
                "Ausstieg_Zeit": zeitstempel,
                "Einstieg_Kurs": round(entry_price, 2),
                "Ausstieg_Kurs": round(exit_kurs, 2),
                "Anteile": verkaufte_anteile,
                "Grund": verkaufs_grund,
                "Gewinn_USD": round(gewinn_usd, 2),
                "Gewinn_Pct": round(gewinn_pct, 2),
                "Topf_Neu": bucket["cash"],
            })

            meldungen.append(
                f"**[VERKAUF {symbol} | {key}]**\n"
                f"• Grund: **{verkaufs_grund}** | Fill-Kurs: **{exit_kurs:.2f} $**\n"
                f"• Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)** | Topf neu: **{bucket['cash']:.2f} $**"
            )

    # --- KAUFSIGNAL (24/7 Krypto + 24/5 Alle Sessions mit D1-Trend & ATR-Stop) ---
    elif sig["kauf"] and bucket["cash"] >= 10.0:
        if not handel_erlaubt:
            print(f"Hinweis [{key}]: Kaufsignal aktiv, warte auf Session-Start ({session_name}).")
            continue

        poc_info = markt_daten[symbol]["poc"]
        size_faktor = markt_daten[symbol]["size_faktor"]
        ziel_budget = bucket["cash"] * size_faktor * 0.995
        coin_einheit = symbol.split("/")[0]

        if is_crypto:
            investiert = round(ziel_budget, 2)
            if investiert < 10.0:
                continue
            fill_kurs, fill_qty = platziere_crypto_market_order(symbol, "buy", betrag_usd=investiert)
            entry_kurs = fill_kurs if fill_kurs > 0 else aktueller_kurs
            gekaufte_anteile = fill_qty if fill_qty > 0 else (investiert / entry_kurs)
            sl_kurs = round(entry_kurs * (1 - akt_dyn_sl_pct), 2)

            bucket["cash"] = round(bucket["cash"] - investiert, 2)
            bucket["position"] = {
                "entry_time": zeitstempel,
                "entry_price": round(entry_kurs, 2),
                "units": round(gekaufte_anteile, 6),
                "investiert_usd": investiert,
                "trailing_sl": sl_kurs,
                "sl_pct": akt_dyn_sl_pct,
                "teilgewinn_genommen": False,
            }

            meldungen.append(
                f"**[24/7 TURBO KAUF {symbol} | {key}]**\n"
                f"• Fill-Kurs: **{entry_kurs:.2f} $** (> POC {poc_info:.2f} $ & D1-Trend +) | **{gekaufte_anteile:.5f} {coin_einheit}** (Einsatz: {investiert:.2f} $)\n"
                f"• Dynamischer ATR-Stop ({akt_dyn_sl_pct * 100:.1f} %): **{sl_kurs:.2f} $** | Teilgewinn-Ziel (+2 %): **{entry_kurs * 1.02:.2f} $**"
            )
        else:
            if ziel_budget < aktueller_kurs:
                continue
            anzahl_aktien = int(ziel_budget // aktueller_kurs)
            if anzahl_aktien < 1:
                continue

            fill_kurs, fill_qty, order_msg = platziere_etf_order(
                symbol,
                "buy",
                anzahl=anzahl_aktien,
                us_hauptboerse=us_hauptboerse,
                fallback_kurs=aktueller_kurs,
            )
            if fill_qty < 1:
                print(f"Hinweis [{key}]: Einstieg pausiert ({order_msg}).")
                continue

            entry_kurs = fill_kurs if fill_kurs > 0 else aktueller_kurs
            gekaufte_anteile = fill_qty
            investiert = round(gekaufte_anteile * entry_kurs, 2)

            sl_order_id, server_sl_preis = platziere_server_trailing_stop(symbol, gekaufte_anteile, akt_dyn_sl_pct)
            sl_kurs = round(server_sl_preis if server_sl_preis > 0 else entry_kurs * (1 - akt_dyn_sl_pct), 2)

            bucket["cash"] = round(bucket["cash"] - investiert, 2)
            bucket["position"] = {
                "entry_time": zeitstempel,
                "entry_price": round(entry_kurs, 2),
                "units": gekaufte_anteile,
                "investiert_usd": investiert,
                "trailing_sl": sl_kurs,
                "sl_pct": akt_dyn_sl_pct,
                "sl_order_id": sl_order_id,
                "teilgewinn_genommen": False,
            }

            order_art = "Market" if us_hauptboerse else "24/5 Extended-Limit"
            meldungen.append(
                f"**[24/5 KAUF {symbol} | {key}]**\n"
                f"• Session: **{session_name}** ({order_art}) | Fill: **{entry_kurs:.2f} $** (> POC {poc_info:.2f} $ & D1-Trend +)\n"
                f"• Menge: **{gekaufte_anteile} Stk** ({investiert:.2f} $) | ATR-Stop ({akt_dyn_sl_pct * 100:.1f} %): **{sl_kurs:.2f} $** | +2 %-Ziel: **{entry_kurs * 1.02:.2f} $**"
            )

# 6. Sofort-Zinseszins nach jedem vollständig geschlossenen Trade
if trade_geschlossen:
    gewichte = ziel_gewichtung()
    freie_keys = [k for k, b in konto["buckets"].items() if b["position"] is None]
    if len(freie_keys) >= 2:
        freies_cash = sum(konto["buckets"][k]["cash"] for k in freie_keys)
        gesamt_anteil = sum(gewichte[k] for k in freie_keys) or 1.0
        for k in freie_keys:
            konto["buckets"][k]["cash"] = round(freies_cash * (gewichte[k] / gesamt_anteil), 2)

# 7. Gesamtwert, Telemetrie-Export & täglicher Abendreport (22:05 MEZ)
gesamt_wert = 0.0
offene_pos_anzahl = 0
gesamt_trades = 0

for key, bucket in konto["buckets"].items():
    sig = signale[key]
    aktueller_kurs = markt_daten[sig["symbol"]]["kurs"]
    gesamt_trades += bucket["trades"]
    if bucket["position"] is not None:
        offene_pos_anzahl += 1
        gesamt_wert += bucket["position"]["units"] * aktueller_kurs + bucket["cash"]
    else:
        gesamt_wert += bucket["cash"]

gesamt_pnl = gesamt_wert - konto["startkapital"]
gesamt_pct = (gesamt_pnl / konto["startkapital"]) * 100

jetzt_de = datetime.now(ZoneInfo("Europe/Berlin"))
heute_de_str = jetzt_de.strftime("%Y-%m-%d")
abend_zeitfenster = (jetzt_de.hour == 22 and jetzt_de.minute >= 5) or (jetzt_de.hour == 23)

if abend_zeitfenster and konto.get("letzter_abendreport") != heute_de_str:
    konto["letzter_abendreport"] = heute_de_str
    asset_zeilen = []
    for sym, info in markt_daten.items():
        sym_wert = sum(
            (b["position"]["units"] * info["kurs"] + b["cash"]) if b["position"] is not None else b["cash"]
            for k, b in konto["buckets"].items()
            if signale[k]["symbol"] == sym
        )
        poc_tag = "> POC" if info["kurs"] > info["poc"] else "<= POC"
        asset_zeilen.append(
            f"• **{sym}:** {info['kurs']:.2f} $ ({poc_tag} {info['poc']:.2f} $ | ATR-SL {info['dyn_sl_pct'] * 100:.1f} %) | Töpfe: **{sym_wert:.2f} $**"
        )

    meldungen.append(
        f"**[TAGESREPORT {heute_de_str} | 22:05 MEZ]**\n"
        f"• Bot-Portfolio (90k 24/5 Pro): **{gesamt_wert:,.2f} $** (**{gesamt_pnl:+,.2f} $ / {gesamt_pct:+.2f} %**)\n"
        f"• Aktive Positionen: **{offene_pos_anzahl} / 21** | Abgeschlossene Trades: **{gesamt_trades}**\n"
        f"• Makro-Filter: {dxy_info}\n"
        + "\n".join(asset_zeilen)
    )

speichere_konto(konto)

with open(TELEMETRIE_DATEI, "w", encoding="utf-8") as f:
    json.dump({
        "aktualisiert": jetzt_de.strftime("%Y-%m-%d %H:%M:%S MEZ"),
        "us_markt_offen": us_hauptboerse,
        "session_24_5_aktiv": session_24_5_aktiv,
        "session_name": session_name,
        "broker_equity": broker_equity,
        "broker_cash": broker_cash,
        "portfolio_wert": round(gesamt_wert, 2),
        "portfolio_pnl": round(gesamt_pnl, 2),
        "portfolio_pct": round(gesamt_pct, 2),
        "dxy_kurs": round(dxy_kurs, 2),
        "dxy_sma50": round(dxy_sma50, 2),
        "dxy_makro_ok": dxy_makro_ok,
        "dxy_info": dxy_info,
        "maerkte": markt_daten,
        "signale": signale,
    }, f, indent=2)

# 8. Terminal-Ausgabe & Discord
markt_text = (
    f"{session_name} | Krypto 24/7 + Aktien/Gold/Silber 24/5 AKTIV"
    if session_24_5_aktiv
    else f"{session_name} | Krypto 24/7 AKTIV"
)
kurse_text = " | ".join(
    f"{sym}: {info['kurs']:.2f} $ (SL {info['dyn_sl_pct'] * 100:.1f}%)"
    for sym, info in markt_daten.items()
)

print(f"\n=== 24/7 + 24/5 Pro-Trader (ATR-Stop + 50% Teilgewinn + D1-Filter) | Stand: {neuester_zeitstempel} ===")
print(f"Alpaca Demokonto:       Equity {broker_equity:,.2f} $ | Cash {broker_cash:,.2f} $")
print(f"Aktive Session:         {markt_text}")
print(f"Live-Kurse & ATR-SL:    {kurse_text}")
print(f"US-Dollar-Filter (DXY): {dxy_info}\n")

for key, bucket in konto["buckets"].items():
    sig = signale[key]
    aktueller_kurs = markt_daten[sig["symbol"]]["kurs"]

    if bucket["position"] is not None:
        pos = bucket["position"]
        positions_wert = pos["units"] * aktueller_kurs
        wert = positions_wert + bucket["cash"]
        pnl = positions_wert - pos["investiert_usd"]
        einheit = sig["symbol"].split("/")[0] if sig["is_crypto"] else "Stk"
        be_tag = " | BE-SAFE" if pos.get("teilgewinn_genommen") else ""
        status = (
            f"INVESTIERT ({pos['units']} {einheit} | SL: {pos['trailing_sl']:.2f} ${be_tag} "
            f"| Rest: {bucket['cash']:.2f} $ | {pnl:+.2f} $)"
        )
    else:
        wert = bucket["cash"]
        hinweis = sig["info"] if sig["makro_ok"] else "Pausiert (DXY-Filter)"
        status = f"CASH ({hinweis})"

    print(f"• {key:<27} | Wert: {wert:8.2f} $ | Trades: {bucket['trades']} | {status}")

print("-" * 120)
print(f"MULTI-SESSION PORTFOLIO:    {gesamt_wert:,.2f} $ ({gesamt_pnl:+,.2f} $ | {gesamt_pct:+.2f} %)")

if meldungen:
    komplette_nachricht = "\n\n".join(meldungen)
    print("\n" + komplette_nachricht.replace("**", ""))
    sende_discord(komplette_nachricht)