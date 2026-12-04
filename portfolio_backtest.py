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

COMMISSION = 0.0002

GEWICHTUNG = {
    "Fast EMA (9/21)": 0.50,
    "RSI Momentum": 0.30,
    "Bollinger Rebound": 0.20,
}

PORTFOLIO_BASIS = {
    "Gold (GC=F)": {"ticker": "GC=F", "anteil": 0.30, "dxy_filter": True},
    "Silber (SI=F)": {"ticker": "SI=F", "anteil": 0.20, "dxy_filter": True},
    "Nasdaq (NQ=F)": {"ticker": "NQ=F", "anteil": 0.25, "dxy_filter": False},
    "Bitcoin (BTC-USD)": {"ticker": "BTC-USD", "anteil": 0.25, "dxy_filter": False},
}

PORTFOLIO_TURBO = {
    "Bitcoin (BTC-USD)": {"ticker": "BTC-USD", "anteil": 0.25, "dxy_filter": False},
    "Ethereum (ETH-USD)": {"ticker": "ETH-USD", "anteil": 0.20, "dxy_filter": False},
    "Nvidia (NVDA)": {"ticker": "NVDA", "anteil": 0.25, "dxy_filter": False},
    "Nasdaq (NQ=F)": {"ticker": "NQ=F", "anteil": 0.15, "dxy_filter": False},
    "Gold (GC=F)": {"ticker": "GC=F", "anteil": 0.15, "dxy_filter": True},
}


def ema(values, n: int) -> pd.Series:
    return pd.Series(values).ewm(span=n, adjust=False).mean()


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


def simuliere_asset(
    df_1h: pd.DataFrame,
    budget: float,
    nutze_dxy: bool,
    modus: str,
) -> tuple[pd.Series, int, int]:
    if modus == "basis_4h":
        df_tf = generiere_pa_vp_signale(df_1h, vp_lookback_bars=120, timeframe="4h")
        c = df_tf["Close"]
        e9, e21 = ema(c, 9), ema(c, 21)
        s_trend = sma(c, 100)
        r14 = rsi(c, 14)
        bb_l = bollinger_lower(c, 20, 1.5)
        vp_ok = (c > df_tf["POC"].fillna(0)) & (df_tf["Delta"] > 0)
        trend_ok = c > s_trend
        trailing_sl = 0.025
        sofort_rebalance = False
    else:
        # Multi-Timeframe Turbo: 4h-Trendfilter + 1h-Trigger über VAL + Delta > 0
        df_tf = generiere_pa_vp_signale(df_1h, vp_lookback_bars=96, timeframe="1h")
        df_4h_close = df_1h["Close"].resample("4h").last().dropna()
        trend_4h = (df_4h_close > df_4h_close.rolling(50).mean()).shift(1).reindex(df_tf.index, method="ffill").fillna(False)

        c = df_tf["Close"]
        e9, e21 = ema(c, 9), ema(c, 21)
        s_trend = sma(c, 150)
        r14 = rsi(c, 14)
        bb_l = bollinger_lower(c, 20, 1.5)
        vp_ok = (c > df_tf["VAL"].fillna(0)) & (df_tf["Delta"] > 0)
        trend_ok = trend_4h & (c > s_trend)
        trailing_sl = 0.022
        sofort_rebalance = True

    signale = {
        "Fast EMA (9/21)": (
            (((e9.shift(1) <= e21.shift(1)) & (e9 > e21)) | (trend_ok & (e9 > e21) & (c.shift(1) <= e21.shift(1)) & (c > e21))) & vp_ok,
            (e9.shift(1) >= e21.shift(1)) & (e9 < e21),
        ),
        "RSI Momentum": (
            trend_ok & (r14.shift(1) <= 45) & (r14 > 45) & vp_ok,
            (r14.shift(1) >= 75) & (r14 < 75),
        ),
        "Bollinger Rebound": (
            trend_ok & (c.shift(1) <= bb_l.shift(1)) & (c > bb_l) & vp_ok,
            c < s_trend,
        ),
    }

    dxy_tf = dxy_rueckenwind_daily.reindex(df_tf.index, method="ffill").fillna(True)
    buckets = {
        name: {"cash": budget * anteil, "anteil": anteil, "position": None, "trades": 0, "wins": 0}
        for name, anteil in GEWICHTUNG.items()
    }

    zeiten, verlauf = [], []
    low_s = df_tf["Low"]
    start_idx = 160

    for i in range(start_idx, len(df_tf)):
        kurs = float(c.iloc[i])
        low = float(low_s.iloc[i])
        makro_ok = bool(dxy_tf.iloc[i]) if nutze_dxy else True
        trade_geschlossen = False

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
                    trade_geschlossen = True
                else:
                    neuer_sl = kurs * (1 - trailing_sl)
                    if neuer_sl > pos["trailing_sl"]:
                        pos["trailing_sl"] = neuer_sl
            elif kauf and bucket["cash"] > 10.0:
                investiert = bucket["cash"]
                units = (investiert * (1 - COMMISSION)) / kurs
                bucket["cash"] = 0.0
                bucket["position"] = {
                    "units": units,
                    "investiert": investiert,
                    "trailing_sl": kurs * (1 - trailing_sl),
                }

        # Sofort-Zinseszins: Freies Cash nach jedem Trade-Abschluss direkt neu skalieren
        if sofort_rebalance and trade_geschlossen:
            freie_buckets = [b for b in buckets.values() if b["position"] is None]
            if len(freie_buckets) >= 2:
                freies_cash = sum(b["cash"] for b in freie_buckets)
                gesamt_anteil = sum(b["anteil"] for b in freie_buckets)
                for b in freie_buckets:
                    b["cash"] = freies_cash * (b["anteil"] / gesamt_anteil)

        bar_wert = sum(
            bucket["cash"] + (bucket["position"]["units"] * kurs if bucket["position"] is not None else 0.0)
            for bucket in buckets.values()
        )
        zeiten.append(df_tf.index[i])
        verlauf.append(bar_wert)

    trades = sum(b["trades"] for b in buckets.values())
    wins = sum(b["wins"] for b in buckets.values())
    return pd.Series(verlauf, index=zeiten), trades, wins


def baue_gesamtportfolio(asset_serien: dict[str, pd.Series], portfolio_cfg: dict, startkapital: float) -> pd.Series:
    start_datum = max(s.index[0] for s in asset_serien.values())
    master_index = sorted(t for t in set().union(*(s.index for s in asset_serien.values())) if t >= start_datum)
    aligned = [
        s.reindex(master_index).ffill().fillna(startkapital * portfolio_cfg[label]["anteil"])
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
        "Start [$]": round(serie.iloc[0], 0),
        "Endkapital [$]": round(serie.iloc[-1], 2),
        "Gewinn [$]": round(serie.iloc[-1] - serie.iloc[0], 2),
        "Rendite [%]": round(rendite, 2),
        "Max. DD [%]": round(drawdown, 2),
        "Rendite/Risiko": round(calmar, 2),
        "Trades / Monat": round(trades / 24.0, 1),
    }


alle_ticker = {cfg["ticker"]: lade_1h_daten(cfg["ticker"]) for cfg in {**PORTFOLIO_BASIS, **PORTFOLIO_TURBO}.values()}

setups = [
    ("1: Aktuell (30k | 4h | POC | 90d Rebal)", PORTFOLIO_BASIS, 30_000.0, "basis_4h"),
    ("2: MTF-Turbo (30k | 4h+1h | VAL | Instant)", PORTFOLIO_BASIS, 30_000.0, "mtf_turbo"),
    ("3: High-Beta Turbo (90k | ETH+NVDA+BTC)", PORTFOLIO_TURBO, 90_000.0, "mtf_turbo"),
]

ergebnisse = []
gesamt_serien = {}

for name, port_cfg, start_kap, modus in setups:
    serien = {}
    t_sum = w_sum = 0
    for label, cfg in port_cfg.items():
        s, t, w = simuliere_asset(alle_ticker[cfg["ticker"]], start_kap * cfg["anteil"], cfg["dxy_filter"], modus)
        serien[label] = s
        t_sum += t
        w_sum += w
    ges = baue_gesamtportfolio(serien, port_cfg, start_kap)
    gesamt_serien[name] = ges
    ergebnisse.append(kennzahlen(name, ges, t_sum, w_sum))

print("\n=== Skalierungs-Vergleich: Aktuell vs. Multi-Timeframe Turbo & High-Beta ===")
print(pd.DataFrame(ergebnisse).to_string(index=False))

chart_datei = "portfolio_equity.html"
output_file(chart_datei, title="Skalierungs-Vergleich: Aktuell vs. MTF-Turbo")
p = figure(title="Kapitalentwicklung: Aktuell vs. Multi-Timeframe Turbo", x_axis_type="datetime", width=1100, height=500)
for (name, ges), farbe in zip(gesamt_serien.items(), ["#888888", "#1f77b4", "#2ca02c"]):
    p.line(ges.index, ges, line_width=2.5, color=farbe, legend_label=name)
p.legend.location = "top_left"
p.yaxis.axis_label = "Kontostand ($)"
save(p)
webbrowser.open("file://" + os.path.abspath(chart_datei))