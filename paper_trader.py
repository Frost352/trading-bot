import csv
import json
import os
import urllib.request
from dotenv import load_dotenv
import yfinance as yf
from strategies.sma_crossover import sma

load_dotenv()
WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")

KONTO_DATEI = "paper_account.json"
JOURNAL_DATEI = "trade_journal.csv"

STARTKAPITAL = 10_000.0
TRAILING_SL = 0.025     # 2,5 % Trailing Stop (wie im 4h-Backtest)
COMMISSION = 0.0002     # 0,02 % Gebühr pro Order


def sende_discord(nachricht: str):
    if not WEBHOOK_URL:
        return
    daten = json.dumps({"content": nachricht}).encode("utf-8")
    anfrage = urllib.request.Request(
        WEBHOOK_URL,
        data=daten,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "GoldPaperBot/1.0",
        },
    )
    try:
        with urllib.request.urlopen(anfrage, timeout=10):
            pass
    except Exception as e:
        print(f"Discord-Hinweis: {e}")


def lade_konto() -> dict:
    if os.path.exists(KONTO_DATEI):
        with open(KONTO_DATEI, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "cash": STARTKAPITAL,
        "position": None,
        "abgeschlossene_trades": 0,
    }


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
}).dropna()

close = daten["Close"]
sma_20 = sma(close, 20)
sma_50 = sma(close, 50)

aktueller_kurs = float(close.iloc[-1])
aktuelles_low = float(daten["Low"].iloc[-1])
zeitstempel = str(daten.index[-1])

konto = lade_konto()
aktion_meldung = None

# 2. Fall A: Wir haben bereits eine offene Gold-Position -> Ausstieg oder Trailing Stop prüfen
if konto["position"] is not None:
    pos = konto["position"]
    abwaertskreuzung = sma_20.iloc[-2] >= sma_50.iloc[-2] and sma_20.iloc[-1] < sma_50.iloc[-1]
    stop_ausgeloest = aktuelles_low <= pos["trailing_sl"]

    if stop_ausgeloest or abwaertskreuzung:
        exit_kurs = pos["trailing_sl"] if stop_ausgeloest else aktueller_kurs
        grund = "2,5 % Trailing Stop" if stop_ausgeloest else "SMA 20/50 Abwärtskreuzung"

        brutto_erloes = pos["units"] * exit_kurs
        netto_erloes = brutto_erloes * (1 - COMMISSION)
        gewinn_usd = netto_erloes - pos["investiert_usd"]
        gewinn_pct = (gewinn_usd / pos["investiert_usd"]) * 100

        konto["cash"] = round(netto_erloes, 2)
        konto["position"] = None
        konto["abgeschlossene_trades"] += 1

        logge_trade({
            "Einstieg_Zeit": pos["entry_time"],
            "Ausstieg_Zeit": zeitstempel,
            "Einstieg_Kurs": round(pos["entry_price"], 2),
            "Ausstieg_Kurs": round(exit_kurs, 2),
            "Grund": grund,
            "Gewinn_USD": round(gewinn_usd, 2),
            "Gewinn_Pct": round(gewinn_pct, 2),
            "Kontostand_Neu": konto["cash"],
        })

        aktion_meldung = (
            f"**PAPER-VERKAUF Gold (GC=F)** | {zeitstempel}\n"
            f"• Grund: **{grund}**\n"
            f"• Einstieg: {pos['entry_price']:.2f} $ → Ausstieg: **{exit_kurs:.2f} $**\n"
            f"• Ergebnis: **{gewinn_usd:+.2f} $ ({gewinn_pct:+.2f} %)**\n"
            f"• Neuer Kontostand: **{konto['cash']:.2f} $**"
        )
    else:
        # Position bleibt offen -> Trailing Stop nachziehen, falls Gold gestiegen ist
        neuer_sl = aktueller_kurs * (1 - TRAILING_SL)
        if neuer_sl > pos["trailing_sl"]:
            pos["trailing_sl"] = round(neuer_sl, 2)
        if aktueller_kurs > pos["peak_price"]:
            pos["peak_price"] = round(aktueller_kurs, 2)

# 3. Fall B: Keine offene Position -> Auf neues Kaufsignal prüfen
else:
    aufwaertskreuzung = sma_20.iloc[-2] <= sma_50.iloc[-2] and sma_20.iloc[-1] > sma_50.iloc[-1]
    if aufwaertskreuzung and konto["cash"] > 0:
        investiert = konto["cash"]
        netto_invest = investiert * (1 - COMMISSION)
        units = netto_invest / aktueller_kurs
        sl_kurs = round(aktueller_kurs * (1 - TRAILING_SL), 2)

        konto["position"] = {
            "entry_time": zeitstempel,
            "entry_price": round(aktueller_kurs, 2),
            "units": units,
            "investiert_usd": investiert,
            "peak_price": round(aktueller_kurs, 2),
            "trailing_sl": sl_kurs,
        }
        konto["cash"] = 0.0

        aktion_meldung = (
            f"**PAPER-KAUF Gold (GC=F)** | {zeitstempel}\n"
            f"• Einstiegskurs: **{aktueller_kurs:.2f} $**\n"
            f"• Einsatz: **{investiert:.2f} $** ({units:.4f} oz)\n"
            f"• Initialer 2,5 % Trailing Stop: **{sl_kurs:.2f} $**"
        )

speichere_konto(konto)

# 4. Aktuelles Portfolio-Dashboard im Terminal ausgeben
print(f"\n=== Gold Paper-Trading Dashboard | Stand: {zeitstempel} ===")
print(f"Aktueller Goldkurs:   {aktueller_kurs:.2f} $ (SMA20: {sma_20.iloc[-1]:.2f} | SMA50: {sma_50.iloc[-1]:.2f})")

if konto["position"] is not None:
    pos = konto["position"]
    aktueller_wert = pos["units"] * aktueller_kurs
    offener_gewinn = aktueller_wert - pos["investiert_usd"]
    offener_gewinn_pct = (offener_gewinn / pos["investiert_usd"]) * 100
    print(f"Status:               INVESTIERT seit {pos['entry_time']}")
    print(f"Einstieg / Stop-Loss: {pos['entry_price']:.2f} $ / {pos['trailing_sl']:.2f} $")
    print(f"Positionswert:        {aktueller_wert:.2f} $ ({offener_gewinn:+.2f} $ | {offener_gewinn_pct:+.2f} %)")
else:
    abstand_pct = ((sma_20.iloc[-1] - sma_50.iloc[-1]) / sma_50.iloc[-1]) * 100
    print(f"Status:               IN CASH (Warte auf SMA20 > SMA50 Kreuzung | Abstand: {abstand_pct:+.2f} %)")
    print(f"Kontostand (Cash):    {konto['cash']:.2f} $ | Abgeschlossene Trades: {konto['abgeschlossene_trades']}")

if aktion_meldung:
    print("\n" + aktion_meldung.replace("**", ""))
    sende_discord(aktion_meldung)