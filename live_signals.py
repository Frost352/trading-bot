import json
import os
import urllib.request
from dotenv import load_dotenv
import yfinance as yf
from strategies.sma_crossover import sma
from strategies.rsi_strategy import rsi

# .env-Datei mit dem Discord-Webhook laden
load_dotenv()
WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")

# Für den ersten Verbindungstest auf True lassen, danach auf False stellen
TEST_MODUS = False
STATUS_DATEI = "last_signal.json"


def sende_discord_nachricht(nachricht: str):
    if not WEBHOOK_URL:
        print("Hinweis: Keine DISCORD_WEBHOOK_URL in der .env-Datei gefunden.")
        return

    daten = json.dumps({"content": nachricht}).encode("utf-8")
    anfrage = urllib.request.Request(
        WEBHOOK_URL,
        data=daten,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "GoldTradingBot/1.0",
        },
    )
    with urllib.request.urlopen(anfrage, timeout=10) as antwort:
        if antwort.status in (200, 204):
            print("Discord-Benachrichtigung erfolgreich gesendet.")


def lade_letzten_status() -> dict:
    if os.path.exists(STATUS_DATEI):
        with open(STATUS_DATEI, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def speichere_status(status: dict):
    with open(STATUS_DATEI, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)


# 1. Aktuelle Gold-Daten abrufen und in 4h-Kerzen umwandeln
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

# 2. Indikatoren berechnen
close = daten["Close"]
sma_20 = sma(close, 20)
sma_50 = sma(close, 50)
sma_100 = sma(close, 100)
rsi_14 = rsi(close, 14)

aktueller_preis = close.iloc[-1]
zeitstempel = str(daten.index[-1])
trailing_stop = aktueller_preis * (1 - 0.025)

# 3. Signale auswerten
if sma_20.iloc[-2] <= sma_50.iloc[-2] and sma_20.iloc[-1] > sma_50.iloc[-1]:
    sma_signal = "KAUFSIGNAL"
    sma_text = "KAUFSIGNAL (Aufwärtskreuzung 20/50 SMA)"
elif sma_20.iloc[-2] >= sma_50.iloc[-2] and sma_20.iloc[-1] < sma_50.iloc[-1]:
    sma_signal = "VERKAUFSSIGNAL"
    sma_text = "VERKAUFSSIGNAL (Abwärtskreuzung 20/50 SMA)"
elif sma_20.iloc[-1] > sma_50.iloc[-1]:
    sma_signal = "HALTEN"
    sma_text = "AUFWÄRTSTREND AKTIV (Halten)"
else:
    sma_signal = "CASH"
    sma_text = "SEITENLINIE / CASH"

if aktueller_preis > sma_100.iloc[-1] and rsi_14.iloc[-2] <= 40 and rsi_14.iloc[-1] > 40:
    rsi_signal = "KAUFSIGNAL"
    rsi_text = "KAUFSIGNAL (RSI > 40 im Aufwärtstrend)"
elif rsi_14.iloc[-2] >= 75 and rsi_14.iloc[-1] < 75:
    rsi_signal = "VERKAUFSSIGNAL"
    rsi_text = "VERKAUFSSIGNAL (RSI < 75)"
else:
    rsi_signal = "ABWARTEN"
    rsi_text = "ABWARTEN"

# 4. Terminal-Ausgabe
report = (
    f"**Gold-Check (GC=F) | Kerze: {zeitstempel}**\n"
    f"• Kurs: **{aktueller_preis:.2f} $** | 2,5 % Trailing Stop: **{trailing_stop:.2f} $**\n"
    f"• SMA Crossover (4h): **{sma_text}**\n"
    f"• RSI Strategie (4h): **{rsi_text}** (RSI: {rsi_14.iloc[-1]:.1f})"
)
print("\n" + report.replace("**", ""))

# 5. Prüfen, ob ein neues Signal vorliegt und noch nicht gemeldet wurde
letzter_status = lade_letzten_status()
aktueller_status = {
    "zeitstempel": zeitstempel,
    "sma_signal": sma_signal,
    "rsi_signal": rsi_signal,
}

neues_echtes_signal = (
    (sma_signal in ("KAUFSIGNAL", "VERKAUFSSIGNAL") or rsi_signal in ("KAUFSIGNAL", "VERKAUFSSIGNAL"))
    and aktueller_status != letzter_status
)

if TEST_MODUS or neues_echtes_signal:
    sende_discord_nachricht(report)
    speichere_status(aktueller_status)