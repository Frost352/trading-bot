import yfinance as yf
from backtesting import Backtest
from strategies.sma_crossover import GoldSmaCross

# 1. Historische Gold-Daten (2 Jahre, Tageskerzen) abrufen
ticker = yf.Ticker("GC=F")
daten = ticker.history(period="2y", interval="1d").dropna()

# 2. Backtest konfigurieren (10.000 $ Startkapital, 0,1 % Gebühr pro Order)
bt = Backtest(
    daten,
    GoldSmaCross,
    cash=10_000,
    commission=0.001,
    exclusive_orders=True,
)

# 3. Simulation starten und Kennzahlen ausgeben
ergebnis = bt.run()
print(ergebnis)

# 4. Interaktiven Chart speichern und im Browser öffnen
bt.plot(filename="gold_chart.html", open_browser=True)