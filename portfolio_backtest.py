import webbrowser
import os
import pandas as pd
import yfinance as yf
from bokeh.plotting import figure, output_file, save
from strategies.sma_crossover import sma
from strategies.rsi_strategy import rsi
from strategies.bollinger_strategy import bollinger_lower

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

STARTKAPITAL = 10_000.0
TRAILING_SL = 0.025
COMMISSION = 0.0002

GEWICHTUNG = {
    "SMA Crossover": 0.50,
    "RSI Strategie": 0.30,
    "Bollinger Bands": 0.20,
}

# 1. Historische Gold-Daten (2 Jahre, 4h-Kerzen) laden
ticker = yf.Ticker("GC=F")
daten_1h = ticker.history(period="730d", interval="1h").dropna()
daten_1h.index = daten_1h.index.tz_localize(None)

daten = daten_1h.resample("4h").agg({
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Volume": "sum",
}).dropna()

# 2. Indikatoren vorberechnen
close = daten["Close"]
sma_20 = sma(close, 20)
sma_50 = sma(close, 50)
sma_100 = sma(close, 100)
rsi_14 = rsi(close, 14)
bb_low = bollinger_lower(close, 20, 1.5)

# 3. Portfolio-Töpfe initialisieren
buckets = {
    name: {
        "start": STARTKAPITAL * anteil,
        "cash": STARTKAPITAL * anteil,
        "position": None,
        "trades": 0,
        "wins": 0,
        "verlauf": [],
    }
    for name, anteil in GEWICHTUNG.items()
}

zeitstempel_liste = []
gesamt_verlauf = []

# 4. Simulation Kerze für Kerze (ab Kerze 100 wegen SMA100-Vorlauf)
for i in range(100, len(daten)):
    kurs = float(close.iloc[i])
    low = float(daten["Low"].iloc[i])
    zeit = daten.index[i]

    signale = {
        "SMA Crossover": {
            "kauf": sma_20.iloc[i - 1] <= sma_50.iloc[i - 1] and sma_20.iloc[i] > sma_50.iloc[i],
            "verkauf": sma_20.iloc[i - 1] >= sma_50.iloc[i - 1] and sma_20.iloc[i] < sma_50.iloc[i],
        },
        "RSI Strategie": {
            "kauf": kurs > sma_100.iloc[i] and rsi_14.iloc[i - 1] <= 40 and rsi_14.iloc[i] > 40,
            "verkauf": rsi_14.iloc[i - 1] >= 75 and rsi_14.iloc[i] < 75,
        },
        "Bollinger Bands": {
            "kauf": kurs > sma_100.iloc[i] and close.iloc[i - 1] <= bb_low.iloc[i - 1] and kurs > bb_low.iloc[i],
            "verkauf": kurs < sma_100.iloc[i],
        },
    }

    bar_gesamt = 0.0

    for name, bucket in buckets.items():
        sig = signale[name]

        if bucket["position"] is not None:
            pos = bucket["position"]
            stop_ausgeloest = low <= pos["trailing_sl"]

            if stop_ausgeloest or sig["verkauf"]:
                exit_kurs = pos["trailing_sl"] if stop_ausgeloest else kurs
                netto_erloes = (pos["units"] * exit_kurs) * (1 - COMMISSION)
                gewinn = netto_erloes - pos["investiert"]

                bucket["cash"] += netto_erloes
                bucket["trades"] += 1
                if gewinn > 0:
                    bucket["wins"] += 1
                bucket["position"] = None
            else:
                neuer_sl = kurs * (1 - TRAILING_SL)
                if neuer_sl > pos["trailing_sl"]:
                    pos["trailing_sl"] = neuer_sl

        elif sig["kauf"] and bucket["cash"] > 0:
            investiert = bucket["cash"]
            units = (investiert * (1 - COMMISSION)) / kurs
            bucket["position"] = {
                "units": units,
                "investiert": investiert,
                "trailing_sl": kurs * (1 - TRAILING_SL),
            }
            bucket["cash"] = 0.0

        aktueller_topf_wert = (
            bucket["position"]["units"] * kurs if bucket["position"] is not None else bucket["cash"]
        )
        bucket["verlauf"].append(aktueller_topf_wert)
        bar_gesamt += aktueller_topf_wert

    zeitstempel_liste.append(zeit)
    gesamt_verlauf.append(bar_gesamt)

# 5. Offene Positionen am Testende bewerten & Kennzahlen berechnen
def berechne_kennzahlen(name: str, serie: pd.Series, trades: int, wins: int) -> dict:
    rendite = ((serie.iloc[-1] / serie.iloc[0]) - 1) * 100
    drawdown = (((serie - serie.cummax()) / serie.cummax()).min()) * 100
    calmar = rendite / abs(drawdown) if drawdown != 0 else 0.0
    win_rate = (wins / trades * 100) if trades > 0 else 0.0
    return {
        "Strategie / Portfolio": name,
        "Endkapital [$]": round(serie.iloc[-1], 2),
        "Rendite [%]": round(rendite, 2),
        "Max. Verlust [%]": round(drawdown, 2),
        "Rendite/Risiko": round(calmar, 2),
        "Trefferquote [%]": round(win_rate, 2),
        "Trades": trades,
    }


gesamt_serie = pd.Series(gesamt_verlauf, index=zeitstempel_liste)
gesamt_trades = sum(b["trades"] for b in buckets.values())
gesamt_wins = sum(b["wins"] for b in buckets.values())

auswertung = [
    berechne_kennzahlen("GESAMT-PORTFOLIO (50/30/20)", gesamt_serie, gesamt_trades, gesamt_wins)
]

for name, bucket in buckets.items():
    topf_serie = pd.Series(bucket["verlauf"], index=zeitstempel_liste)
    auswertung.append(berechne_kennzahlen(f"  └─ {name}", topf_serie, bucket["trades"], bucket["wins"]))

buy_and_hold_serie = (close.iloc[100:] / close.iloc[100]) * STARTKAPITAL
auswertung.append(berechne_kennzahlen("Gold Buy & Hold (Vergleich)", buy_and_hold_serie, 1, 1))

tabelle = pd.DataFrame(auswertung)
print("\n=== Kombinierter Portfolio-Backtest auf Gold (4h | 2 Jahre) ===")
print(tabelle.to_string(index=False))

# 6. Interaktive Kapitalkurve (Equity Curve) speichern und öffnen
chart_datei = "portfolio_equity.html"
output_file(chart_datei, title="Gold Multi-Strategie Portfolio")

p = figure(
    title="Kapitalentwicklung: Multi-Strategie Gold Portfolio (50/30/20) vs. Buy & Hold",
    x_axis_type="datetime",
    width=1100,
    height=500,
)
p.line(zeitstempel_liste, gesamt_serie, line_width=3, color="#1f77b4", legend_label="Gesamt-Portfolio ($)")
p.line(zeitstempel_liste, buy_and_hold_serie, line_width=2, line_dash="dashed", color="#888888", legend_label="Gold Buy & Hold ($)")
p.legend.location = "top_left"
p.yaxis.axis_label = "Kontostand ($)"

save(p)
webbrowser.open("file://" + os.path.abspath(chart_datei))