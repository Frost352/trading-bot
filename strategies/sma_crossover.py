import pandas as pd
from backtesting import Strategy
from backtesting.lib import crossover


def sma(values, n):
    return pd.Series(values).rolling(n).mean()


class GoldSmaCross(Strategy):
    fast_window = 20
    slow_window = 50

    def init(self):
        self.sma_fast = self.I(sma, self.data.Close, self.fast_window)
        self.sma_slow = self.I(sma, self.data.Close, self.slow_window)

    def next(self):
        if crossover(self.sma_fast, self.sma_slow):
            if not self.position:
                self.buy()
        elif crossover(self.sma_slow, self.sma_fast):
            if self.position:
                self.position.close()