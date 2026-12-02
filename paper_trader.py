import csv
import json
import os
import urllib.request
from dotenv import load_dotenv
import pandas as pd
import yfinance as yf
from strategies.sma_crossover import sma
from strategies.rsi_strategy import rsi
from strategies.bollinger_strategy import bollinger_lower

load_dotenv()
WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")

KONTO_DATEI = "paper_account.json"
JOURNAL_DATEI = "trade_journal.csv"

STARTKAPITAL = 10_000.0
TRAILING_SL = 0.025       # 2,5 % Trailing Stop
COMMISSION = 0.0002       # 0,02 % Gebühr pro Order
REBALANCING_TAGE = 90     # Quartalsweises Rebalancing auf 50/30/20

GEWICHTUNG = {
    "SMA Crossover": 0.50,    # 50 % Haupt-Trendfolger
    "RSI Strategie": 0.30,    # 30 % Rücksetzer im Aufwärtstrend
    "Bollinger Bands": 0.20,  # 20 % Kanal-Rebounds
}


def sende_discord(nachricht: str):
    if not WEBHOOK_URL:
        return
    daten = json.dumps({"content": nachricht}).encode("utf-8")
    anfrage = urllib.request.Request(
        WEBHOOK_URL,
        data=daten,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "GoldMultiBot/1.2",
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


# 1. Aktuelle 4h-Golddaten abrufen
ticker = yf.Ticker("GC=F")
daten_1h = ticker.history(period="60d", interval="1h").dropna()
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

aktueller_kurs = float(close.iloc[-1])
aktuelles_low = float(daten["Low"].iloc[-1])
zeit = daten.index[-1]
zeitstempel = str(zeit)

# 2. Externe Makro-Daten abrufen: US-Dollar-Index (DXY < 50-Tage-SMA)
dxy_raw = yf.Ticker("DX-Y.NYB").history(period="120d", interval="1d")["Close"].dropna()
dxy_makro_ok = True
dxy_info = "Daten nicht verfügbar (Filter neutral)"

if len(dxy_raw) > 50:
    dxy_raw.index = dxy_raw.index.tz_localize(None)
    dxy_raw = dxy_raw.sort_index()
    # Nur bereits abgeschlossene Handelstage nutzen (identisch zum Backtest)
    dxy_abgeschlossen = dxy_raw[dxy_raw.index.date < zeit.date()]
    if len(dxy_abgeschlossen) < 50:
        dxy_abgeschlossen = dxy_raw

    dxy_kurs = float(dxy_abgeschlossen.iloc[-1])
    dxy_sma50 = float(dxy_abgeschlossen.rolling(50).mean().iloc[-1])
    dxy_makro_ok = dxy_kurs < dxy_sma50
    dxy_status_text = (
        "RÜCKENWIND für Gold (Käufe aktiv)"
        if dxy_makro_ok
        else "GEGENWIND (Starker USD – neue Käufe pausiert)"
    )
    dxy_info = f"{dxy_kurs:.2f} vs. SMA50 {dxy_sma50:.2f} → {dxy_status_text}"

konto = lade_konto()
meldungen = []

# 3. Quartals-Rebalancing prüfen (wenn alle Töpfe in Cash sind und >= 90 Tage vergangen sind)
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
            f"**[PORTFOLIO REBALANCING 50/30/20]** | {zeitstempel}\n"
            f"• Gesamtkapital (**{gesamt_cash:.2f} $**) wieder exakt auf alle drei Strategien verteilt."
        )

# 4. Signale je Strategie auswerten (inklusive US-Dollar-Makrofilter für Käufe)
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
        "info": f"Unteres Band (1.5 SD): {bb_low.iloc[-1]:.1f} $",
    },
}

# 5. Jeden Strategie-Topf unabhängig verwalten
for name, bucket in konto["buckets"].items():
    sig = signale[name]

    if bucket["position"] is not None:
        pos = bucket["position"]
        stop_ausgeloest = aktuelles_low <= pos["trailing_sl"]

        if stop_ausgeloest or sig["verkauf"]:
            exit_kurs = pos["trailing_sl"] if stop_ausgeloest else aktueller_kurs
            grund = "2,5 % Trailing Stop" if stop_ausgeloest else f"{name} Verkaufssignal"

            netto_erloes = (pos["units"] * exit_kurs) * (1 - COMMISSION)
            gewinn_usd = netto_erloes - pos["investiert_usd"]
            gewinn_pct = (gewinn_usd / pos["investiert_usd"]) * 100

            bucket["cash"] = round(netto_erloes, 2)
            bucket["position"] = None
            bucket["trades"] += 1

            logge_trade({
                "Strategie": name,
                "Einstieg_Zeit": pos["entry_time"],
                "Ausstieg_Zeit": zeitstempel,
                "Einstieg_Kurs": round(pos["entry_price"], 2),
                "Ausstieg_Kurs": round(exit_kurs, 2),
                "Grund": grund,
                "Gewinn_USD": round(gewinn_usd, 2),
                "Gewinn_Pct": round(gewinn_pct, 2),
                "Topf_Neu": bucket["cash"],
            })

            meldungen.append(
                f"**[{name}] VERKAUF Gold** | {zeitstempel}\n"
                f"• Grund: **{grund}** | Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)**\n"
                f"• Neuer Topf-Stand: **{bucket['cash']:.2f} $**"
            )
        else:
            neuer_sl = round(aktueller_kurs * (1 - TRAILING_SL), 2)
            if neuer_sl > pos["trailing_sl"]:
                pos["trailing_sl"] = neuer_sl

    elif sig["kauf"] and bucket["cash"] > 0:
        investiert = bucket["cash"]
        units = (investiert * (1 - COMMISSION)) / aktueller_kurs
        sl_kurs = round(aktueller_kurs * (1 - TRAILING_SL), 2)

        bucket["position"] = {
            "entry_time": zeitstempel,
            "entry_price": round(aktueller_kurs, 2),
            "units": units,
            "investiert_usd": investiert,
            "trailing_sl": sl_kurs,
        }
        bucket["cash"] = 0.0

        meldungen.append(
            f"**[{name}] KAUF Gold** | {zeitstempel}\n"
            f"• Kurs: **{aktueller_kurs:.2f} $** | Einsatz: **{investiert:.2f} $**\n"
            f"• 2,5 % Trailing Stop: **{sl_kurs:.2f} $**"
        )

speichere_konto(konto)

# 6. Multi-Strategie-Dashboard im Terminal ausgeben
tage_seit_rebal = (zeit - pd.Timestamp(konto["letztes_rebalancing"])).days
naechstes_rebal = max(0, REBALANCING_TAGE - tage_seit_rebal)

print(f"\n=== Multi-Strategie Gold Portfolio | Stand: {zeitstempel} ===")
print(f"Aktueller Goldkurs:     {aktueller_kurs:.2f} $ | Nächstes Rebalancing in: {naechstes_rebal} Tagen")
print(f"US-Dollar-Filter (DXY): {dxy_info}\n")

gesamt_wert = 0.0
for name, bucket in konto["buckets"].items():
    if bucket["position"] is not None:
        pos = bucket["position"]
        wert = pos["units"] * aktueller_kurs
        pnl = wert - pos["investiert_usd"]
        status = f"INVESTIERT (SL: {pos['trailing_sl']:.2f} $ | {pnl:+.2f} $)"
    else:
        wert = bucket["cash"]
        hinweis = signale[name]["info"] if dxy_makro_ok else "Pausiert durch US-Dollar-Filter"
        status = f"CASH ({hinweis})"

    gesamt_wert += wert
    print(f"• {name:<16} | Wert: {wert:8.2f} $ | Trades: {bucket['trades']} | {status}")

gesamt_pnl = gesamt_wert - konto["startkapital"]
gesamt_pct = (gesamt_pnl / konto["startkapital"]) * 100
print("-" * 86)
print(f"GESAMTWERT PORTFOLIO: {gesamt_wert:.2f} $ ({gesamt_pnl:+.2f} $ | {gesamt_pct:+.2f} %)")

if meldungen:
    komplette_nachricht = "\n\n".join(meldungen)
    print("\n" + komplette_nachricht.replace("**", ""))
    sende_discord(komplette_nachricht)