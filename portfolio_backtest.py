import os
import webbrowser
import pandas as pd
import yfinance as yf
from bokeh.plotting import figure, output_file, save
from strategies.sma_crossover import sma
from strategies.rsi_strategy import rsi
from strategies.bollinger_strategy import bollinger_lower
from strategies.price_action_vp import generiere_pa_vp_signale

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

STARTKAPITAL = 30_000.0
COMMISSION = 0.0002

ASSETS = {
    "Gold (GC=F)": {"ticker": "GC=F", "anteil": 0.30, "dxy_filter": True},
    "Silber (SI=F)": {"ticker": "SI=F", "anteil": 0.20, "dxy_filter": True},
    "Nasdaq (NQ=F)": {"ticker": "NQ=F", "anteil": 0.25, "dxy_filter": False},
    "Bitcoin (BTC-USD)": {"ticker": "BTC-USD", "anteil": 0.25, "dxy_filter": False},
}

GEWICHTUNG = {
    "Fast EMA (9/21)": 0.50,
    "RSI Momentum": 0.30,
    "Bollinger Rebound": 0.20,
}


def ema(values, n: int) -> pd.Series:
    return pd.Series(values).ewm(span=n, adjust=False).mean()


def berechne_atr_pct(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return (tr.rolling(n).mean() / df["Close"]).bfill()


def lade_1h_daten(symbol: str) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(period="730d", interval="1h").dropna()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df.sort_index()


dxy_raw = yf.Ticker("DX-Y.NYB").history(period="800d", interval="1d")["Close"].dropna()
if dxy_raw.index.tz is not None:
    dxy_raw.index = dxy_raw.index.tz_localize(None)
dxy_raw = dxy_raw.sort_index()
dxy_rueckenwind_daily = (dxy_raw < dxy_raw.rolling(50).mean()).shift(1).fillna(True)


def simuliere_variante(
    df_tf: pd.DataFrame,
    budget: float,
    nutze_dxy: bool,
    trailing_sl: float,
    ziel_atr_pct: float,
    sma_trend_len: int,
) -> tuple[pd.Series, int, int]:
    dxy_tf = dxy_rueckenwind_daily.reindex(df_tf.index, method="ffill").fillna(True)
    atr_pct_s = berechne_atr_pct(df_tf)

    c = df_tf["Close"]
    e9, e21 = ema(c, 9), ema(c, 21)
    s_trend = sma(c, sma_trend_len)
    r14 = rsi(c, 14)
    bb_l = bollinger_lower(c, 20, 1.5)
    vp_long_ok = (c > df_tf["POC"].fillna(0)) & (df_tf["Delta"] > 0)

    signale = {
        "Fast EMA (9/21)": (
            (((e9.shift(1) <= e21.shift(1)) & (e9 > e21)) | ((c > s_trend) & (e9 > e21) & (c.shift(1) <= e21.shift(1)) & (c > e21))) & vp_long_ok,
            (e9.shift(1) >= e21.shift(1)) & (e9 < e21),
        ),
        "RSI Momentum": (
            (c > s_trend) & (r14.shift(1) <= 42) & (r14 > 42) & vp_long_ok,
            (r14.shift(1) >= 75) & (r14 < 75),
        ),
        "Bollinger Rebound": (
            (c > s_trend) & (c.shift(1) <= bb_l.shift(1)) & (c > bb_l) & vp_long_ok,
            c < s_trend,
        ),
    }

    buckets = {
        name: {"cash": budget * anteil, "position": None, "trades": 0, "wins": 0}
        for name, anteil in GEWICHTUNG.items()
    }

    zeiten, verlauf = [], []
    low_s = df_tf["Low"]
    start_idx = max(60, sma_trend_len + 5)

    for i in range(start_idx, len(df_tf)):
        kurs = float(c.iloc[i])
        low = float(low_s.iloc[i])
        makro_ok = bool(dxy_tf.iloc[i]) if nutze_dxy else True

        atr_val = float(atr_pct_s.iloc[i])
        size_faktor = min(1.0, max(0.35, ziel_atr_pct / atr_val)) if atr_val > 0 else 1.0

        bar_wert = 0.0
        for name, bucket in buckets.items():
            kauf_s, verkauf_s = signale[name]
            kauf = bool(kauf_s.iloc[i]) and makro_ok
            verkauf = bool(verkauf_s.iloc[i])

            if bucket["position"] is not None:
                pos = bucket["position"]
                stop_hit = low <= pos["trailing_sl"]
                if stop_hit or verkauf:
                    exit_kurs = pos["trailing_sl"] if stop_hit else kurs
                    erloes = (pos["units"] * exit_kurs) * (1 - COMMISSION)
                    gewinn = erloes - pos["investiert"]
                    bucket["cash"] += erloes
                    bucket["trades"] += 1
                    if gewinn > 0:
                        bucket["wins"] += 1
                    bucket["position"] = None
                else:
                    neuer_sl = kurs * (1 - trailing_sl)
                    if neuer_sl > pos["trailing_sl"]:
                        pos["trailing_sl"] = neuer_sl
            elif kauf and bucket["cash"] > 10.0:
                investiert = bucket["cash"] * size_faktor
                units = (investiert * (1 - COMMISSION)) / kurs
                bucket["cash"] -= investiert
                bucket["position"] = {
                    "units": units,
                    "investiert": investiert,
                    "trailing_sl": kurs * (1 - trailing_sl),
                }

            bar_wert += bucket["cash"] + (bucket["position"]["units"] * kurs if bucket["position"] is not None else 0.0)

        zeiten.append(df_tf.index[i])
        verlauf.append(bar_wert)

    trades = sum(b["trades"] for b in buckets.values())
    wins = sum(b["wins"] for b in buckets.values())
    return pd.Series(verlauf, index=zeiten), trades, wins


def baue_gesamtportfolio(asset_serien: dict[str, pd.Series]) -> pd.Series:
    start_datum = max(s.index[0] for s in asset_serien.values())
    master_index = sorted(t for t in set().union(*(s.index for s in asset_serien.values())) if t >= start_datum)
    aligned = [
        s.reindex(master_index).ffill().fillna(STARTKAPITAL * ASSETS[label]["anteil"])
        for label, s in asset_serien.items()
    ]
    return pd.concat(aligned, axis=1).sum(axis=1)


def kennzahlen(name: str, serie: pd.Series, trades: int, wins: int) -> dict:
    rendite = ((serie.iloc[-1] / serie.iloc[0]) - 1) * 100
    drawdown = (((serie - serie.cummax()) / serie.cummax()).min()) * 100
    calmar = rendite / abs(drawdown) if drawdown != 0 else 0.0
    win_rate = (wins / trades * 100) if trades > 0 else 0.0
    return {
        "Variante": name,
        "Endkapital [$]": round(serie.iloc[-1], 2),
        "Rendite [%]": round(rendite, 2),
        "Max. Verlust [%]": round(drawdown, 2),
        "Rendite/Risiko": round(calmar, 2),
        "Trefferquote [%]": round(win_rate, 2),
        "Trades (2J)": trades,
    }


varianten = {
    "1: 4h Live-Setup (2.5% SL | ATR 1.2%)": {"tf": "4h", "sl": 0.025, "atr": 0.012, "sma": 100},
    "2: 1h Chart (2.5% SL | ATR 0.6% | SMA200)": {"tf": "1h", "sl": 0.025, "atr": 0.006, "sma": 200},
    "3: 1h Chart (1.5% SL | ATR 0.6% | SMA200)": {"tf": "1h", "sl": 0.015, "atr": 0.006, "sma": 200},
}

serien_map = {v: {} for v in varianten}
stats_map = {v: {"trades": 0, "wins": 0} for v in varianten}

for label, cfg in ASSETS.items():
    df_1h = lade_1h_daten(cfg["ticker"])
    df_4h = generiere_pa_vp_signale(df_1h, vp_lookback_bars=120, timeframe="4h")
    df_1h_pa = generiere_pa_vp_signale(df_1h, vp_lookback_bars=120, timeframe="1h")
    budget = STARTKAPITAL * cfg["anteil"]

    for v_name, opts in varianten.items():
        df_use = df_4h if opts["tf"] == "4h" else df_1h_pa
        s, t, w = simuliere_variante(df_use, budget, cfg["dxy_filter"], opts["sl"], opts["atr"], opts["sma"])
        serien_map[v_name][label] = s
        stats_map[v_name]["trades"] += t
        stats_map[v_name]["wins"] += w

ergebnisse = []
gesamt_serien = {}
for v_name in varianten:
    ges = baue_gesamtportfolio(serien_map[v_name])
    gesamt_serien[v_name] = ges
    ergebnisse.append(kennzahlen(v_name, ges, stats_map[v_name]["trades"], stats_map[v_name]["wins"]))

print("\n=== Zeitrahmen-Vergleich: 4h vs. 1h Chart (2 Jahre | 4 Assets) ===")
print(pd.DataFrame(ergebnisse).to_string(index=False))

chart_datei = "portfolio_equity.html"
output_file(chart_datei, title="Zeitrahmen-Vergleich: 4h vs. 1h Chart")
p = figure(title="Kapitalentwicklung: 4h vs. 1h Chart", x_axis_type="datetime", width=1100, height=500)
for (v_name, ges), farbe in zip(gesamt_serien.items(), ["#1f77b4", "#2ca02c", "#ff7f0e"]):
    p.line(ges.index, ges, line_width=2.5, color=farbe, legend_label=v_name)
p.legend.location = "top_left"
p.yaxis.axis_label = "Kontostand ($)"
save(p)
webbrowser.open("file://" + os.path.abspath(chart_datei))