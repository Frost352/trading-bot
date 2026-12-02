import csv
import json
import os
import time
import urllib.error
import urllib.request
from dotenv import load_dotenv
import pandas as pd
import yfinance as yf
from strategies.sma_crossover import sma
from strategies.rsi_strategy import rsi
from strategies.bollinger_strategy import bollinger_lower

load_dotenv()
WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")
ALPACA_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY")

TRADING_URL = "https://paper-api.alpaca.markets/v2"
DATA_URL = "https://data.alpaca.markets/v2"

SYMBOL = "GLD"             # SPDR Gold Shares ETF (bildet Goldpreis 1:1 ab)
KONTO_DATEI = "alpaca_account.json"
JOURNAL_DATEI = "alpaca_journal.csv"

STARTKAPITAL = 10_000.0    # Virtuelles Bot-Budget innerhalb eures Alpaca-Demokontos
TRAILING_SL = 0.025        # 2,5 % Trailing Stop
REBALANCING_TAGE = 90      # Quartalsweises Rebalancing auf 50/30/20

GEWICHTUNG = {
    "SMA Crossover": 0.50,    # 50 % Haupt-Trendfolger
    "RSI Strategie": 0.30,    # 30 % Rücksetzer im Aufwärtstrend
    "Bollinger Bands": 0.20,  # 20 % Kanal-Rebounds
}


def alpaca_request(url: str, method: str = "GET", payload: dict | None = None) -> dict:
    if not ALPACA_KEY or not ALPACA_SECRET:
        raise RuntimeError("ALPACA_API_KEY oder ALPACA_SECRET_KEY fehlt in der .env-Datei!")

    headers = {
        "APCA-API-KEY-ID": ALPACA_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET,
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "GoldAlpacaBot/2.0",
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


def hole_live_kurs_gld(fallback_kurs: float) -> tuple[float, str]:
    try:
        daten = alpaca_request(f"{DATA_URL}/stocks/{SYMBOL}/trades/latest?feed=iex")
        preis = float(daten["trade"]["p"])
        zeit = daten["trade"].get("t", "Live")
        return preis, f"Alpaca Echtzeit ({zeit})"
    except Exception:
        return fallback_kurs, "Yahoo Fallback (1h-Close)"


def platziere_market_order(side: str, anzahl: int) -> tuple[float, int]:
    order_daten = {
        "symbol": SYMBOL,
        "qty": str(anzahl),
        "side": side,
        "type": "market",
        "time_in_force": "day",
    }
    order = alpaca_request(f"{TRADING_URL}/orders", method="POST", payload=order_daten)
    order_id = order["id"]

    for _ in range(8):
        time.sleep(0.5)
        status_info = alpaca_request(f"{TRADING_URL}/orders/{order_id}")
        if status_info.get("status") == "filled":
            return float(status_info["filled_avg_price"]), int(float(status_info["filled_qty"]))

    return 0.0, 0


def platziere_server_trailing_stop(anzahl: int, trail_anteil: float) -> tuple[str, float]:
    order_daten = {
        "symbol": SYMBOL,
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
            "User-Agent": "GoldAlpacaBot/2.0",
        },
    )
    try:
        with urllib.request.urlopen(anfrage, timeout=10):
            pass
    except Exception as e:
        print(f"Discord-Hinweis: {e}")


def neues_portfolio() -> dict:
    return {
        "startkapital": STARTKAPITAL,
        "letztes_rebalancing": None,
        "buckets": {
            name: {
                "cash": round(STARTKAPITAL * anteil, 2),
                "position": None,
                "trades": 0,
            }
            for name, anteil in GEWICHTUNG.items()
        },
    }


def lade_konto() -> dict:
    if os.path.exists(KONTO_DATEI):
        with open(KONTO_DATEI, "r", encoding="utf-8") as f:
            daten = json.load(f)
        if "buckets" in daten:
            daten.setdefault("letztes_rebalancing", None)
            return daten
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


# 1. Alpaca-Verbindung, Kontostand & US-Börsenzeiten prüfen
broker_account = alpaca_request(f"{TRADING_URL}/account")
clock = alpaca_request(f"{TRADING_URL}/clock")
markt_offen = bool(clock.get("is_open", False))
broker_cash = float(broker_account.get("cash", 0.0))
broker_equity = float(broker_account.get("equity", 0.0))

# 2. Historische 4h-Kerzen für GLD abrufen
ticker = yf.Ticker(SYMBOL)
daten_1h = ticker.history(period="120d", interval="1h").dropna()
daten_1h.index = daten_1h.index.tz_localize(None)

daten = daten_1h.resample("4h").agg({
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Volume": "sum",
}).dropna().sort_index()

close = daten["Close"]
sma_20 = sma(close, 20)
sma_50 = sma(close, 50)
sma_100 = sma(close, 100)
rsi_14 = rsi(close, 14)
bb_low = bollinger_lower(close, 20, 1.5)

aktueller_kurs, kurs_quelle = hole_live_kurs_gld(float(close.iloc[-1]))
zeit = daten.index[-1]
zeitstempel = str(zeit)

# 3. Makro-Daten: US-Dollar-Index (DXY < 50-Tage-SMA)
dxy_raw = yf.Ticker("DX-Y.NYB").history(period="120d", interval="1d")["Close"].dropna()
dxy_makro_ok = True
dxy_info = "Neutral"

if len(dxy_raw) > 50:
    dxy_raw.index = dxy_raw.index.tz_localize(None)
    dxy_raw = dxy_raw.sort_index()
    dxy_abgeschlossen = dxy_raw[dxy_raw.index.date < zeit.date()]
    if len(dxy_abgeschlossen) < 50:
        dxy_abgeschlossen = dxy_raw

    dxy_kurs = float(dxy_abgeschlossen.iloc[-1])
    dxy_sma50 = float(dxy_abgeschlossen.rolling(50).mean().iloc[-1])
    dxy_makro_ok = dxy_kurs < dxy_sma50
    dxy_info = (
        f"{dxy_kurs:.2f} < SMA50 {dxy_sma50:.2f} (Rückenwind – Käufe aktiv)"
        if dxy_makro_ok
        else f"{dxy_kurs:.2f} > SMA50 {dxy_sma50:.2f} (Gegenwind – Käufe pausiert)"
    )

konto = lade_konto()
meldungen = []

# 4. Quartals-Rebalancing (90d)
if konto["letztes_rebalancing"] is None:
    konto["letztes_rebalancing"] = zeitstempel
else:
    letztes_rebal_dt = pd.Timestamp(konto["letztes_rebalancing"])
    alle_in_cash = all(b["position"] is None for b in konto["buckets"].values())
    if alle_in_cash and (zeit - letztes_rebal_dt).days >= REBALANCING_TAGE:
        gesamt_cash = sum(b["cash"] for b in konto["buckets"].values())
        for name, anteil in GEWICHTUNG.items():
            konto["buckets"][name]["cash"] = round(gesamt_cash * anteil, 2)
        konto["letztes_rebalancing"] = zeitstempel
        meldungen.append(
            f"**[ALPACA REBALANCING 50/30/20]** | {zeitstempel}\n"
            f"• Bot-Budget (**{gesamt_cash:.2f} $**) wieder auf 50/30/20 verteilt."
        )

# 5. Signale je Strategie berechnen
signale = {
    "SMA Crossover": {
        "kauf": sma_20.iloc[-2] <= sma_50.iloc[-2] and sma_20.iloc[-1] > sma_50.iloc[-1] and dxy_makro_ok,
        "verkauf": sma_20.iloc[-2] >= sma_50.iloc[-2] and sma_20.iloc[-1] < sma_50.iloc[-1],
        "info": (
            "Aufwärtstrend läuft – warte auf nächste Kreuzung"
            if sma_20.iloc[-1] > sma_50.iloc[-1]
            else "Abwärtstrend – warte auf SMA20 > SMA50"
        ),
    },
    "RSI Strategie": {
        "kauf": aktueller_kurs > sma_100.iloc[-1] and rsi_14.iloc[-2] <= 40 and rsi_14.iloc[-1] > 40 and dxy_makro_ok,
        "verkauf": rsi_14.iloc[-2] >= 75 and rsi_14.iloc[-1] < 75,
        "info": f"RSI={rsi_14.iloc[-1]:.1f} | Trend={'UP' if aktueller_kurs > sma_100.iloc[-1] else 'DOWN'}",
    },
    "Bollinger Bands": {
        "kauf": (
            aktueller_kurs > sma_100.iloc[-1]
            and close.iloc[-2] <= bb_low.iloc[-2]
            and aktueller_kurs > bb_low.iloc[-1]
            and dxy_makro_ok
        ),
        "verkauf": aktueller_kurs < sma_100.iloc[-1],
        "info": f"Unteres Band (1.5 SD): {bb_low.iloc[-1]:.2f} $",
    },
}

# 6. Töpfe verwalten & serverseitige Alpaca-Orders synchronisieren
for name, bucket in konto["buckets"].items():
    sig = signale[name]

    if bucket["position"] is not None:
        pos = bucket["position"]
        sl_order_id = pos.get("sl_order_id")
        sl_status_info = alpaca_request(f"{TRADING_URL}/orders/{sl_order_id}") if sl_order_id else {}

        # Fall A: Serverseitiger Trailing Stop wurde von Alpaca bereits ausgelöst
        if sl_status_info.get("status") == "filled":
            exit_kurs = float(sl_status_info["filled_avg_price"])
            verkaufte_anteile = int(float(sl_status_info["filled_qty"]))
            exit_zeit = sl_status_info.get("filled_at") or zeitstempel

            erloes = verkaufte_anteile * exit_kurs
            gewinn_usd = erloes - pos["investiert_usd"]
            gewinn_pct = (gewinn_usd / pos["investiert_usd"]) * 100

            bucket["cash"] = round(bucket["cash"] + erloes, 2)
            bucket["position"] = None
            bucket["trades"] += 1

            logge_trade({
                "Strategie": name,
                "Symbol": SYMBOL,
                "Einstieg_Zeit": pos["entry_time"],
                "Ausstieg_Zeit": exit_zeit,
                "Einstieg_Kurs": round(pos["entry_price"], 2),
                "Ausstieg_Kurs": round(exit_kurs, 2),
                "Anteile": verkaufte_anteile,
                "Grund": "Alpaca Server Trailing-Stop (2,5 %)",
                "Gewinn_USD": round(gewinn_usd, 2),
                "Gewinn_Pct": round(gewinn_pct, 2),
                "Topf_Neu": bucket["cash"],
            })

            meldungen.append(
                f"**[ALPACA STOP-LOSS AUSGEFÜHRT | {name}]**\n"
                f"• Fill-Kurs: **{exit_kurs:.2f} $** ({verkaufte_anteile} Stk {SYMBOL})\n"
                f"• Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)** | Topf neu: **{bucket['cash']:.2f} $**"
            )
            continue

        # Aktuellen Server-Stop-Preis in der lokalen Übersicht nachführen
        if sl_status_info.get("stop_price"):
            pos["trailing_sl"] = round(float(sl_status_info["stop_price"]), 2)

        # Fall B: Strategie-Ausstiegssignal -> Server-Stop stornieren & regulär verkaufen
        if sig["verkauf"]:
            if not markt_offen:
                print(f"Hinweis [{name}]: Verkaufssignal aktiv, warte auf US-Börsenöffnung (15:30 MEZ).")
                continue

            if sl_order_id:
                storno_info = storniere_server_stop(sl_order_id)
                if storno_info.get("status") == "filled":
                    continue

            fill_kurs, fill_qty = platziere_market_order("sell", anzahl=int(pos["units"]))
            exit_kurs = fill_kurs if fill_kurs > 0 else aktueller_kurs
            verkaufte_anteile = fill_qty if fill_qty > 0 else int(pos["units"])

            erloes = verkaufte_anteile * exit_kurs
            gewinn_usd = erloes - pos["investiert_usd"]
            gewinn_pct = (gewinn_usd / pos["investiert_usd"]) * 100

            bucket["cash"] = round(bucket["cash"] + erloes, 2)
            bucket["position"] = None
            bucket["trades"] += 1

            logge_trade({
                "Strategie": name,
                "Symbol": SYMBOL,
                "Einstieg_Zeit": pos["entry_time"],
                "Ausstieg_Zeit": zeitstempel,
                "Einstieg_Kurs": round(pos["entry_price"], 2),
                "Ausstieg_Kurs": round(exit_kurs, 2),
                "Anteile": verkaufte_anteile,
                "Grund": f"{name} Verkaufssignal",
                "Gewinn_USD": round(gewinn_usd, 2),
                "Gewinn_Pct": round(gewinn_pct, 2),
                "Topf_Neu": bucket["cash"],
            })

            meldungen.append(
                f"**[ALPACA VERKAUF {SYMBOL} | {name}]**\n"
                f"• Grund: **{name} Verkaufssignal** | Fill-Kurs: **{exit_kurs:.2f} $**\n"
                f"• Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)** | Topf neu: **{bucket['cash']:.2f} $**"
            )

    # Fall C: Kaufsignal -> Ganze GLD-Anteile kaufen & serverseitigen 2,5 % Trailing Stop setzen
    elif sig["kauf"] and bucket["cash"] >= aktueller_kurs:
        if not markt_offen:
            print(f"Hinweis [{name}]: Kaufsignal aktiv, warte auf US-Börsenöffnung (15:30 MEZ).")
            continue

        # 0,5 % Puffer gegen minimale Kursbewegungen bis zur Market-Ausführung
        anzahl_aktien = int((bucket["cash"] * 0.995) // aktueller_kurs)
        if anzahl_aktien < 1:
            continue

        fill_kurs, fill_qty = platziere_market_order("buy", anzahl=anzahl_aktien)
        entry_kurs = fill_kurs if fill_kurs > 0 else aktueller_kurs
        gekaufte_anteile = fill_qty if fill_qty > 0 else anzahl_aktien
        investiert = round(gekaufte_anteile * entry_kurs, 2)

        sl_order_id, server_sl_preis = platziere_server_trailing_stop(gekaufte_anteile, TRAILING_SL)
        sl_kurs = round(server_sl_preis if server_sl_preis > 0 else entry_kurs * (1 - TRAILING_SL), 2)

        bucket["cash"] = round(bucket["cash"] - investiert, 2)
        bucket["position"] = {
            "entry_time": zeitstempel,
            "entry_price": round(entry_kurs, 2),
            "units": gekaufte_anteile,
            "investiert_usd": investiert,
            "trailing_sl": sl_kurs,
            "sl_order_id": sl_order_id,
        }

        meldungen.append(
            f"**[ALPACA KAUF {SYMBOL} | {name}]**\n"
            f"• Fill-Kurs: **{entry_kurs:.2f} $** | **{gekaufte_anteile} Anteile** (Einsatz: {investiert:.2f} $)\n"
            f"• Serverseitiger 2,5 % Trailing Stop aktiv bei: **{sl_kurs:.2f} $**"
        )

speichere_konto(konto)

# 7. Live-Dashboard im Terminal ausgeben
markt_text = "OFFEN (Orders & Server-Stops aktiv)" if markt_offen else "GESCHLOSSEN (US-Börse: 15:30–22:00 MEZ)"
print(f"\n=== Alpaca Live-Paper-Trader ({SYMBOL}) | Kerze: {zeitstempel} ===")
print(f"Alpaca Demokonto:       Equity {broker_equity:,.2f} $ | Cash {broker_cash:,.2f} $")
print(f"US-Börsenstatus:        {markt_text}")
print(f"Aktueller Kurs ({SYMBOL}):   {aktueller_kurs:.2f} $ [{kurs_quelle}]")
print(f"US-Dollar-Filter (DXY): {dxy_info}\n")

gesamt_wert = 0.0
for name, bucket in konto["buckets"].items():
    if bucket["position"] is not None:
        pos = bucket["position"]
        positions_wert = pos["units"] * aktueller_kurs
        wert = positions_wert + bucket["cash"]
        pnl = positions_wert - pos["investiert_usd"]
        status = (
            f"INVESTIERT ({pos['units']} Stk | Server-SL: {pos['trailing_sl']:.2f} $ "
            f"| Rest-Cash: {bucket['cash']:.2f} $ | {pnl:+.2f} $)"
        )
    else:
        wert = bucket["cash"]
        hinweis = signale[name]["info"] if dxy_makro_ok else "Pausiert durch US-Dollar-Filter"
        status = f"CASH ({hinweis})"

    gesamt_wert += wert
    print(f"• {name:<16} | Wert: {wert:8.2f} $ | Trades: {bucket['trades']} | {status}")

gesamt_pnl = gesamt_wert - konto["startkapital"]
gesamt_pct = (gesamt_pnl / konto["startkapital"]) * 100
print("-" * 92)
print(f"BOT-PORTFOLIO GESAMT:   {gesamt_wert:.2f} $ ({gesamt_pnl:+.2f} $ | {gesamt_pct:+.2f} %)")

if meldungen:
    komplette_nachricht = "\n\n".join(meldungen)
    print("\n" + komplette_nachricht.replace("**", ""))
    sende_discord(komplette_nachricht)