import os
import webbrowser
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
REBALANCING_TAGE = 90

GEWICHTUNG = {
    "SMA Crossover": 0.50,
    "RSI Strategie": 0.30,
    "Bollinger Bands": 0.20,
}


def berechne_adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)).replace(
        [float("inf"), -float("inf")], 0.0
    ).fillna(0.0)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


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
}).dropna().sort_index()

# 2. Externe Makro-Daten laden: US-Dollar-Index (DXY)
dxy_raw = yf.Ticker("DX-Y.NYB").history(period="800d", interval="1d")["Close"].dropna()
if len(dxy_raw) > 50:
    dxy_raw.index = dxy_raw.index.tz_localize(None)
    dxy_raw = dxy_raw.sort_index()
    dxy_sma50 = dxy_raw.rolling(50).mean()
    # True = Dollar liegt unter seinem 50-Tage-Trend (Rückenwind für Gold)
    dxy_rueckenwind_daily = (dxy_raw < dxy_sma50).shift(1).fillna(True)
    dxy_filter_4h = dxy_rueckenwind_daily.reindex(daten.index, method="ffill").fillna(True)
else:
    dxy_filter_4h = pd.Series(True, index=daten.index)

# 3. Chart-Indikatoren inklusive ADX(14) berechnen
close = daten["Close"]
sma_20 = sma(close, 20)
sma_50 = sma(close, 50)
sma_100 = sma(close, 100)
rsi_14 = rsi(close, 14)
bb_low = bollinger_lower(close, 20, 1.5)
adx_14 = berechne_adx(daten["High"], daten["Low"], close, 14)


def simuliere_mit_filtern(nutze_adx: bool, nutze_dxy: bool) -> tuple[pd.Series, int, int]:
    buckets = {
        name: {
            "cash": STARTKAPITAL * anteil,
            "position": None,
            "trades": 0,
            "wins": 0,
        }
        for name, anteil in GEWICHTUNG.items()
    }

    zeitstempel_liste = []
    gesamt_verlauf = []
    letztes_rebalancing = daten.index[100]

    for i in range(100, len(daten)):
        kurs = float(close.iloc[i])
        low = float(daten["Low"].iloc[i])
        zeit = daten.index[i]

        # Quartals-Rebalancing (90d)
        if (zeit - letztes_rebalancing).days >= REBALANCING_TAGE:
            if all(b["position"] is None for b in buckets.values()):
                gesamt_cash = sum(b["cash"] for b in buckets.values())
                for name, anteil in GEWICHTUNG.items():
                    buckets[name]["cash"] = gesamt_cash * anteil
                letztes_rebalancing = zeit

        # Zusatz-Filter prüfen
        makro_ok = bool(dxy_filter_4h.iloc[i]) if nutze_dxy else True
        trend_stark_ok = (adx_14.iloc[i] > 20) if nutze_adx else True

        signale = {
            "SMA Crossover": {
                "kauf": (
                    sma_20.iloc[i - 1] <= sma_50.iloc[i - 1]
                    and sma_20.iloc[i] > sma_50.iloc[i]
                    and trend_stark_ok
                    and makro_ok
                ),
                "verkauf": sma_20.iloc[i - 1] >= sma_50.iloc[i - 1] and sma_20.iloc[i] < sma_50.iloc[i],
            },
            "RSI Strategie": {
                "kauf": (
                    kurs > sma_100.iloc[i]
                    and rsi_14.iloc[i - 1] <= 40
                    and rsi_14.iloc[i] > 40
                    and makro_ok
                ),
                "verkauf": rsi_14.iloc[i - 1] >= 75 and rsi_14.iloc[i] < 75,
            },
            "Bollinger Bands": {
                "kauf": (
                    kurs > sma_100.iloc[i]
                    and close.iloc[i - 1] <= bb_low.iloc[i - 1]
                    and kurs > bb_low.iloc[i]
                    and makro_ok
                ),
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

            topf_wert = (
                bucket["position"]["units"] * kurs if bucket["position"] is not None else bucket["cash"]
            )
            bar_gesamt += topf_wert

        zeitstempel_liste.append(zeit)
        gesamt_verlauf.append(bar_gesamt)

    gesamt_trades = sum(b["trades"] for b in buckets.values())
    gesamt_wins = sum(b["wins"] for b in buckets.values())
    return pd.Series(gesamt_verlauf, index=zeitstempel_liste), gesamt_trades, gesamt_wins


def berechne_kennzahlen(name: str, serie: pd.Series, trades: int, wins: int) -> dict:
    rendite = ((serie.iloc[-1] / serie.iloc[0]) - 1) * 100
    drawdown = (((serie - serie.cummax()) / serie.cummax()).min()) * 100
    calmar = rendite / abs(drawdown) if drawdown != 0 else 0.0
    win_rate = (wins / trades * 100) if trades > 0 else 0.0
    return {
        "Konfiguration": name,
        "Endkapital [$]": round(serie.iloc[-1], 2),
        "Rendite [%]": round(rendite, 2),
        "Max. Verlust [%]": round(drawdown, 2),
        "Rendite/Risiko": round(calmar, 2),
        "Trefferquote [%]": round(win_rate, 2),
        "Trades": trades,
    }


varianten = [
    ("Basis (aktueller Stand + 90d Rebal.)", False, False),
    ("+ ADX(14) Trendstärke-Filter (> 20)", True, False),
    ("+ Makro US-Dollar-Filter (DXY < SMA50)", False, True),
    ("+ Kombi: ADX-Filter & US-Dollar-Filter", True, True),
]

auswertung = []
kurven = {}

for label, adx_an, dxy_an in varianten:
    serie, trades, wins = simuliere_mit_filtern(adx_an, dxy_an)
    kurven[label] = serie
    auswertung.append(berechne_kennzahlen(label, serie, trades, wins))

tabelle = pd.DataFrame(auswertung)
print("\n=== Fütterungs-Test: ADX-Trendfilter & US-Dollar-Makrodaten ===")
print(tabelle.to_string(index=False))

chart_datei = "portfolio_equity.html"
output_file(chart_datei, title="ADX & US-Dollar Filter Vergleich")

p = figure(
    title="Einfluss von ADX-Trendfilter & US-Dollar-Index auf das Gold-Portfolio",
    x_axis_type="datetime",
    width=1100,
    height=500,
)
farben = ["#888888", "#1f77b4", "#ff7f0e", "#2ca02c"]
for (label, serie), farbe in zip(kurven.items(), farben):
    p.line(serie.index, serie, line_width=2.5, color=farbe, legend_label=label)

p.legend.location = "top_left"
p.yaxis.axis_label = "Kontostand ($)"

save(p)
webbrowser.open("file://" + os.path.abspath(chart_datei))