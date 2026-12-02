import pandas as pd
import yfinance as yf
from backtesting import Backtest
from strategies.sma_crossover import GoldSmaCross
from strategies.rsi_strategy import GoldRsiStrategy
from strategies.bollinger_strategy import GoldBollingerStrategy
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

# 1. Historische Gold-Daten abrufen und zu 4-Stunden-Kerzen zusammenfassen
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

# 2. Strategien für den Vergleich eintragen
strategien = {
    "SMA Crossover (4h)": GoldSmaCross,
    "RSI Strategie (4h)": GoldRsiStrategy,
    "Bollinger Bands (4h)": GoldBollingerStrategy,
}

vergleich = []
bester_bt = None
beste_rendite = float("-inf")

# 3. Backtest mit realistischer Gold-Gebühr (0,02 %) und sauberem Trade-Abschluss
for name, strategie_klasse in strategien.items():
    bt = Backtest(
        daten,
        strategie_klasse,
        cash=10_000,
        commission=0.0002,
        exclusive_orders=True,
        finalize_trades=True,
    )
    stats = bt.run(trailing_sl=0.025)

    vergleich.append({
        "Strategie": name,
        "Rendite [%]": round(stats["Return [%]"], 2),
        "Buy & Hold [%]": round(stats["Buy & Hold Return [%]"], 2),
        "Max. Verlust [%]": round(stats["Max. Drawdown [%]"], 2),
        "Trefferquote [%]": round(stats["Win Rate [%]"], 2),
        "Anzahl Trades": int(stats["# Trades"]),
    })

    if stats["Return [%]"] > beste_rendite:
        beste_rendite = stats["Return [%]"]
        bester_bt = bt

# 4. Vergleichstabelle ausgeben und Chart ohne Warnung öffnen
tabelle = pd.DataFrame(vergleich)
print("\n=== Strategie-Vergleich auf Gold (4h-Kerzen) ===")
print(tabelle.to_string(index=False))

if bester_bt is not None:
    bester_bt.plot(filename="gold_gewinner_4h.html", open_browser=True)