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
TRAILING_SL = 0.025
COMMISSION = 0.0002

ASSETS = {
    "Gold (GC=F)": {"ticker": "GC=F", "anteil": 0.30, "dxy_filter": True},
    "Silber (SI=F)": {"ticker": "SI=F", "anteil": 0.20, "dxy_filter": True},
    "Nasdaq (NQ=F)": {"ticker": "NQ=F", "anteil": 0.25, "dxy_filter": False},
    "Bitcoin (BTC-USD)": {"ticker": "BTC-USD", "anteil": 0.25, "dxy_filter": False},
}

GEWICHTUNG_INDIKATOREN = {
    "Fast EMA (9/21)": 0.50,
    "RSI Momentum": 0.30,
    "Bollinger Rebound": 0.20,
}

GEWICHTUNG_PA_VP = {
    "VP Value-Area Reclaim": 0.50,
    "Liquidity Sweep + Absorption": 0.30,
    "FVG + POC Breakout": 0.20,
}


def ema(values, n: int) -> pd.Series:
    return pd.Series(values).ewm(span=n, adjust=False).mean()


def lade_1h_daten(symbol: str) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(period="730d", interval="1h").dropna()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df.sort_index()


# US-Dollar-Makrofilter vorbereiten (ohne Lookahead)
dxy_raw = yf.Ticker("DX-Y.NYB").history(period="800d", interval="1d")["Close"].dropna()
if dxy_raw.index.tz is not None:
    dxy_raw.index = dxy_raw.index.tz_localize(None)
dxy_raw = dxy_raw.sort_index()
dxy_rueckenwind_daily = (dxy_raw < dxy_raw.rolling(50).mean()).shift(1).fillna(True)


def simuliere_buckets(
    df_4h: pd.DataFrame,
    signale_je_strat: dict[str, tuple[pd.Series, pd.Series]],
    budget: float,
    gewichtung: dict[str, float],
    nutze_dxy: bool,
) -> tuple[pd.Series, int, int]:
    dxy_4h = dxy_rueckenwind_daily.reindex(df_4h.index, method="ffill").fillna(True)
    buckets = {
        name: {"cash": budget * anteil, "position": None, "trades": 0, "wins": 0}
        for name, anteil in gewichtung.items()
    }

    zeiten, verlauf = [], []
    close = df_4h["Close"]
    low_s = df_4h["Low"]

    for i in range(60, len(df_4h)):
        kurs = float(close.iloc[i])
        low = float(low_s.iloc[i])
        makro_ok = bool(dxy_4h.iloc[i]) if nutze_dxy else True

        bar_wert = 0.0
        for name, bucket in buckets.items():
            kauf_s, verkauf_s = signale_je_strat[name]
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
                    neuer_sl = kurs * (1 - TRAILING_SL)
                    if neuer_sl > pos["trailing_sl"]:
                        pos["trailing_sl"] = neuer_sl
            elif kauf and bucket["cash"] > 0:
                investiert = bucket["cash"]
                units = (investiert * (1 - COMMISSION)) / kurs
                bucket["position"] = {
                    "units": units,
                    "investiert": investiert,
                    "trailing_sl": kurs * (1 - TRAILING_SL),
                }
                bucket["cash"] = 0.0

            bar_wert += bucket["position"]["units"] * kurs if bucket["position"] is not None else bucket["cash"]

        zeiten.append(df_4h.index[i])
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
        "System": name,
        "Endkapital [$]": round(serie.iloc[-1], 2),
        "Rendite [%]": round(rendite, 2),
        "Max. Verlust [%]": round(drawdown, 2),
        "Rendite/Risiko": round(calmar, 2),
        "Trefferquote [%]": round(win_rate, 2),
        "Trades": trades,
    }


serien_a, serien_b, serien_c = {}, {}, {}
trades_a = wins_a = trades_b = wins_b = trades_c = wins_c = 0

for label, cfg in ASSETS.items():
    df_1h = lade_1h_daten(cfg["ticker"])
    df_pa = generiere_pa_vp_signale(df_1h)
    budget = STARTKAPITAL * cfg["anteil"]

    c = df_pa["Close"]
    e9, e21, s100 = ema(c, 9), ema(c, 21), sma(c, 100)
    r14, bb_l = rsi(c, 14), bollinger_lower(c, 20, 1.5)

    # System A: Aktueller Live-Bot
    sig_a = {
        "Fast EMA (9/21)": (
            ((e9.shift(1) <= e21.shift(1)) & (e9 > e21))
            | ((c > s100) & (e9 > e21) & (c.shift(1) <= e21.shift(1)) & (c > e21)),
            (e9.shift(1) >= e21.shift(1)) & (e9 < e21),
        ),
        "RSI Momentum": (
            (c > s100) & (r14.shift(1) <= 42) & (r14 > 42),
            (r14.shift(1) >= 75) & (r14 < 75),
        ),
        "Bollinger Rebound": (
            (c > s100) & (c.shift(1) <= bb_l.shift(1)) & (c > bb_l),
            c < s100,
        ),
    }

    # System B: Rein Price Action + Volume Profile
    sig_b = {
        "VP Value-Area Reclaim": (df_pa["VP_Kauf"], df_pa["VP_Verkauf"]),
        "Liquidity Sweep + Absorption": (df_pa["Sweep_Kauf"], df_pa["Sweep_Verkauf"]),
        "FVG + POC Breakout": (df_pa["FVG_Kauf"], df_pa["FVG_Verkauf"]),
    }

    # System C: Hybrid (System-A-Signale + Volume Profile POC & positives Volumen-Delta)
    vp_delta_ok = (c > df_pa["POC"].fillna(0)) & (df_pa["Delta"] > 0)
    sig_c = {
        strat: (kauf & vp_delta_ok, verkauf)
        for strat, (kauf, verkauf) in sig_a.items()
    }

    sa, ta, wa = simuliere_buckets(df_pa, sig_a, budget, GEWICHTUNG_INDIKATOREN, cfg["dxy_filter"])
    sb, tb, wb = simuliere_buckets(df_pa, sig_b, budget, GEWICHTUNG_PA_VP, cfg["dxy_filter"])
    sc, tc, wc = simuliere_buckets(df_pa, sig_c, budget, GEWICHTUNG_INDIKATOREN, cfg["dxy_filter"])

    serien_a[label], serien_b[label], serien_c[label] = sa, sb, sc
    trades_a += ta
    wins_a += wa
    trades_b += tb
    wins_b += wb
    trades_c += tc
    wins_c += wc

ges_a = baue_gesamtportfolio(serien_a)
ges_b = baue_gesamtportfolio(serien_b)
ges_c = baue_gesamtportfolio(serien_c)

vergleich = pd.DataFrame([
    kennzahlen("A: Aktuell (Fast EMA + RSI + BB)", ges_a, trades_a, wins_a),
    kennzahlen("B: Rein Price Action + VP + CVD", ges_b, trades_b, wins_b),
    kennzahlen("C: Hybrid (System A + POC/Delta)", ges_c, trades_c, wins_c),
])

print("\n=== Finaler Strategie-Vergleich (2 Jahre | 4 Assets) ===")
print(vergleich.to_string(index=False))

chart_datei = "portfolio_equity.html"
output_file(chart_datei, title="Finaler Vergleich: Aktuell vs. PA/VP vs. Hybrid")
p = figure(title="Kapitalentwicklung: System A vs. System B vs. Hybrid C", x_axis_type="datetime", width=1100, height=500)
p.line(ges_a.index, ges_a, line_width=3, color="#1f77b4", legend_label="A: Aktuell (Live-Bot)")
p.line(ges_b.index, ges_b, line_width=2, color="#999999", legend_label="B: Rein PA + VP")
p.line(ges_c.index, ges_c, line_width=3, color="#2ca02c", legend_label="C: Hybrid (System A + POC/Delta)")
p.legend.location = "top_left"
p.yaxis.axis_label = "Kontostand ($)"
save(p)
webbrowser.open("file://" + os.path.abspath(chart_datei))