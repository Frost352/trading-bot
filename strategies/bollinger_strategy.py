import pandas as pd
from backtesting import Strategy
from backtesting.lib import crossover


def sma(values, n):
    return pd.Series(values).rolling(n).mean()


def bollinger_upper(values, n=20, k=1.5):
    series = pd.Series(values)
    mid = series.rolling(n).mean()
    std = series.rolling(n).std()
    return mid + k * std


def bollinger_lower(values, n=20, k=1.5):
    series = pd.Series(values)
    mid = series.rolling(n).mean()
    std = series.rolling(n).std()
    return mid - k * std


class GoldBollingerStrategy(Strategy):
    bb_period = 20
    bb_std = 1.5
    trend_window = 100
    trailing_sl = 0.025  # 2,5 % Trailing Stop

    def init(self):
        self.bb_lower = self.I(bollinger_lower, self.data.Close, self.bb_period, self.bb_std)
        self.trend_sma = self.I(sma, self.data.Close, self.trend_window)

    def next(self):
        price = self.data.Close[-1]

        # Laufenden Stop-Loss nachziehen
        for trade in self.trades:
            neuer_sl = price * (1 - self.trailing_sl)
            if trade.sl is None or neuer_sl > trade.sl:
                trade.sl = neuer_sl

        # Kauf im Aufwärtstrend (Kurs > 100-SMA), wenn Kurs vom unteren 1.5er-Band abprallt
        if price > self.trend_sma[-1] and crossover(self.data.Close, self.bb_lower):
            if not self.position:
                self.buy(sl=price * (1 - self.trailing_sl))

        # Ausstieg nur über Trailing Stop oder wenn der übergeordnete Aufwärtstrend bricht
        elif price < self.trend_sma[-1]:
            if self.position:
                self.position.close()