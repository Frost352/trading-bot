import pandas as pd
from backtesting import Strategy
from backtesting.lib import crossover


def sma(values, n):
    return pd.Series(values).rolling(n).mean()


class GoldSmaCross(Strategy):
    fast_window = 20
    slow_window = 50
    trailing_sl = 0.04  # Stop-Loss zieht 4 % unter dem Höchstkurs nach

    def init(self):
        self.sma_fast = self.I(sma, self.data.Close, self.fast_window)
        self.sma_slow = self.I(sma, self.data.Close, self.slow_window)

    def next(self):
        price = self.data.Close[-1]

        # Laufenden Stop-Loss nachziehen, wenn der Kurs steigt
        for trade in self.trades:
            neuer_sl = price * (1 - self.trailing_sl)
            if trade.sl is None or neuer_sl > trade.sl:
                trade.sl = neuer_sl

        # Einstieg bei Aufwärtskreuzung
        if crossover(self.sma_fast, self.sma_slow):
            if not self.position:
                self.buy(sl=price * (1 - self.trailing_sl))

        # Ausstieg bei Abwärtskreuzung
        elif crossover(self.sma_slow, self.sma_fast):
            if self.position:
                self.position.close()