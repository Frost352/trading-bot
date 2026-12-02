import pandas as pd
from backtesting import Strategy
from backtesting.lib import crossover


def rsi(values, n=14):
    delta = pd.Series(values).diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def sma(values, n):
    return pd.Series(values).rolling(n).mean()


class GoldRsiStrategy(Strategy):
    rsi_period = 14
    rsi_buy = 40        # Einstieg bei kurzem Rücksetzer im Aufwärtstrend
    rsi_sell = 75       # Ausstieg bei starker Überhitzung
    trend_window = 100  # Trendfilter: nur handeln, wenn Kurs über 100-Tage-SMA liegt
    trailing_sl = 0.04  # 4 % Trailing Stop

    def init(self):
        self.rsi = self.I(rsi, self.data.Close, self.rsi_period)
        self.trend_sma = self.I(sma, self.data.Close, self.trend_window)

    def next(self):
        price = self.data.Close[-1]

        # Laufenden Stop-Loss bei steigenden Kursen nachziehen
        for trade in self.trades:
            neuer_sl = price * (1 - self.trailing_sl)
            if trade.sl is None or neuer_sl > trade.sl:
                trade.sl = neuer_sl

        # Kauf nur im Aufwärtstrend (Kurs > 100-SMA), wenn RSI über 40 dreht
        if price > self.trend_sma[-1] and crossover(self.rsi, self.rsi_buy):
            if not self.position:
                self.buy(sl=price * (1 - self.trailing_sl))

        elif crossover(self.rsi_sell, self.rsi):
            if self.position:
                self.position.close()