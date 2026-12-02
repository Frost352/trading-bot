import yfinance as yf

# Gold-Futures (GC=F) oder alternativ Gold-ETF (GLD) abrufen
daten = yf.download("GC=F", period="5d", interval="1d")
print(daten)