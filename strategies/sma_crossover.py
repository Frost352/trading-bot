import pandas as pd
from backtesting import Strategy
from backtesting.lib import crossover


def sma(values, n):
    return pd.Series(values).rolling(n).mean()


class GoldSmaCross(Strategy):
    fast_window = 20
    slow_window = 50
    stop_loss = 0.03    # 3 % maximaler Verlust pro Trade
    take_profit = 0.06  # 6 % Gewinnziel pro Trade

    def init(self):
        self.sma_fast = self.I(sma, self.data.Close, self.fast_window)
        self.sma_slow = self.I(sma, self.data.Close, self.slow_window)

    def next(self):
        price = self.data.Close[-1]

        if crossover(self.sma_fast, self.sma_slow):
            if not self.position:
                sl_price = price * (1 - self.stop_loss)
                tp_price = price * (1 + self.take_profit)
                self.buy(sl=sl_price, tp=tp_price)

        elif crossover(self.sma_slow, self.sma_fast):
            if self.position:
                self.position.close()