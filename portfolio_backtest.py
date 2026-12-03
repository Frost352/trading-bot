import os
import webbrowser
import numpy as np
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
ZIEL_ATR_PCT = 0.012  # Ziel-Volatilität für ATR-Positions-Sizing

ASSETS = {
    "Gold (GC=F)": {"ticker": "GC=F", "anteil": 0.30, "dxy_filter": True, "short_erlaubt": True},
    "Silber (SI=F)": {"ticker": "SI=F", "anteil": 0.20, "dxy_filter": True, "short_erlaubt": True},
    "Nasdaq (NQ=F)": {"ticker": "NQ=F", "anteil": 0.25, "dxy_filter": False, "short_erlaubt": True},
    "Bitcoin (BTC-USD)": {"ticker": "BTC-USD", "anteil": 0.25, "dxy_filter": False, "short_erlaubt": False},
}

GEWICHTUNG = {
    "Fast EMA (9/21)": 0.50,
    "RSI Momentum": 0.30,
    "Bollinger Rebound": 0.20,
}


def ema(values, n: int) -> pd.Series:
    return pd.Series(values).ewm(span=n, adjust=False).mean()


def bollinger_upper(values, n: int = 20, k: float = 1.5) -> pd.Series:
    s = pd.Series(values)
    return s.rolling(n).mean() + k * s.rolling(n).std()


def berechne_atr_pct(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n).mean()
    return (atr / df["Close"]).fillna(ZIEL_ATR_PCT)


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
    df_4h: pd.DataFrame,
    long_signale: dict[str, tuple[pd.Series, pd.Series]],
    short_signale: dict[str, tuple[pd.Series, pd.Series]],
    budget: float,
    nutze_dxy: bool,
    erlaube_short: bool,
    nutze_atr_sizing: bool,
) -> tuple[pd.Series, int, int]:
    dxy_4h = dxy_rueckenwind_daily.reindex(df_4h.index, method="ffill").fillna(True)
    atr_pct_s = berechne_atr_pct(df_4h)

    buckets = {
        name: {"cash": budget * anteil, "position": None, "trades": 0, "wins": 0}
        for name, anteil in GEWICHTUNG.items()
    }

    zeiten, verlauf = [], []
    close = df_4h["Close"]
    low_s = df_4h["Low"]
    high_s = df_4h["High"]

    for i in range(60, len(df_4h)):
        kurs = float(close.iloc[i])
        low = float(low_s.iloc[i])
        high = float(high_s.iloc[i])
        makro_long_ok = bool(dxy_4h.iloc[i]) if nutze_dxy else True
        makro_short_ok = (not bool(dxy_4h.iloc[i])) if nutze_dxy else True

        atr_val = float(atr_pct_s.iloc[i])
        size_faktor = min(1.0, max(0.35, ZIEL_ATR_PCT / atr_val)) if (nutze_atr_sizing and atr_val > 0) else 1.0

        bar_wert = 0.0
        for name, bucket in buckets.items():
            l_kauf_s, l_verkauf_s = long_signale[name]
            s_kauf_s, s_verkauf_s = short_signale[name]

            l_kauf = bool(l_kauf_s.iloc[i]) and makro_long_ok
            l_verkauf = bool(l_verkauf_s.iloc[i])
            s_kauf = erlaube_short and bool(s_kauf_s.iloc[i]) and makro_short_ok
            s_verkauf = bool(s_verkauf_s.iloc[i])

            if bucket["position"] is not None:
                pos = bucket["position"]
                if pos["side"] == "LONG":
                    stop_hit = low <= pos["trailing_sl"]
                    if stop_hit or l_verkauf:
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
                else:  # SHORT
                    stop_hit = high >= pos["trailing_sl"]
                    if stop_hit or s_verkauf:
                        exit_kurs = pos["trailing_sl"] if stop_hit else kurs
                        brutto_pnl = pos["units"] * (pos["entry_price"] - exit_kurs)
                        exit_fee = pos["units"] * exit_kurs * COMMISSION
                        gewinn = brutto_pnl - exit_fee - pos["entry_fee"]
                        bucket["cash"] += pos["investiert"] + brutto_pnl - exit_fee
                        bucket["trades"] += 1
                        if gewinn > 0:
                            bucket["wins"] += 1
                        bucket["position"] = None
                    else:
                        neuer_sl = kurs * (1 + TRAILING_SL)
                        if neuer_sl < pos["trailing_sl"]:
                            pos["trailing_sl"] = neuer_sl

            elif bucket["cash"] > 10.0:
                if l_kauf:
                    investiert = bucket["cash"] * size_faktor
                    units = (investiert * (1 - COMMISSION)) / kurs
                    bucket["cash"] -= investiert
                    bucket["position"] = {
                        "side": "LONG",
                        "units": units,
                        "entry_price": kurs,
                        "investiert": investiert,
                        "entry_fee": investiert * COMMISSION,
                        "trailing_sl": kurs * (1 - TRAILING_SL),
                    }
                elif s_kauf:
                    investiert = bucket["cash"] * size_faktor
                    entry_fee = investiert * COMMISSION
                    units = (investiert - entry_fee) / kurs
                    bucket["cash"] -= investiert
                    bucket["position"] = {
                        "side": "SHORT",
                        "units": units,
                        "entry_price": kurs,
                        "investiert": investiert,
                        "entry_fee": entry_fee,
                        "trailing_sl": kurs * (1 + TRAILING_SL),
                    }

            if bucket["position"] is not None:
                pos = bucket["position"]
                if pos["side"] == "LONG":
                    bar_wert += bucket["cash"] + pos["units"] * kurs
                else:
                    bar_wert += bucket["cash"] + pos["investiert"] + pos["units"] * (pos["entry_price"] - kurs)
            else:
                bar_wert += bucket["cash"]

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
        "Variante": name,
        "Endkapital [$]": round(serie.iloc[-1], 2),
        "Rendite [%]": round(rendite, 2),
        "Max. Verlust [%]": round(drawdown, 2),
        "Rendite/Risiko": round(calmar, 2),
        "Trefferquote [%]": round(win_rate, 2),
        "Trades": trades,
    }


varianten_cfg = {
    "1: Hybrid Long (Aktuell Live)": {"short": False, "atr": False},
    "2: Hybrid Long + ATR-Sizing": {"short": False, "atr": True},
    "3: Hybrid Long/Short (ETFs)": {"short": True, "atr": False},
    "4: Hybrid Long/Short + ATR-Sizing": {"short": True, "atr": True},
}

serien_map = {v: {} for v in varianten_cfg}
stats_map = {v: {"trades": 0, "wins": 0} for v in varianten_cfg}

for label, cfg in ASSETS.items():
    df_1h = lade_1h_daten(cfg["ticker"])
    df_pa = generiere_pa_vp_signale(df_1h)
    budget = STARTKAPITAL * cfg["anteil"]

    c = df_pa["Close"]
    e9, e21, s100 = ema(c, 9), ema(c, 21), sma(c, 100)
    r14 = rsi(c, 14)
    bb_l = bollinger_lower(c, 20, 1.5)
    bb_u = bollinger_upper(c, 20, 1.5)

    vp_long_ok = (c > df_pa["POC"].fillna(0)) & (df_pa["Delta"] > 0)
    vp_short_ok = (c < df_pa["POC"].fillna(np.inf)) & (df_pa["Delta"] < 0)

    long_sig = {
        "Fast EMA (9/21)": (
            (((e9.shift(1) <= e21.shift(1)) & (e9 > e21)) | ((c > s100) & (e9 > e21) & (c.shift(1) <= e21.shift(1)) & (c > e21))) & vp_long_ok,
            (e9.shift(1) >= e21.shift(1)) & (e9 < e21),
        ),
        "RSI Momentum": (
            (c > s100) & (r14.shift(1) <= 42) & (r14 > 42) & vp_long_ok,
            (r14.shift(1) >= 75) & (r14 < 75),
        ),
        "Bollinger Rebound": (
            (c > s100) & (c.shift(1) <= bb_l.shift(1)) & (c > bb_l) & vp_long_ok,
            c < s100,
        ),
    }

    short_sig = {
        "Fast EMA (9/21)": (
            (((e9.shift(1) >= e21.shift(1)) & (e9 < e21)) | ((c < s100) & (e9 < e21) & (c.shift(1) >= e21.shift(1)) & (c < e21))) & vp_short_ok,
            (e9.shift(1) <= e21.shift(1)) & (e9 > e21),
        ),
        "RSI Momentum": (
            (c < s100) & (r14.shift(1) >= 58) & (r14 < 58) & vp_short_ok,
            (r14.shift(1) <= 25) & (r14 > 25),
        ),
        "Bollinger Rebound": (
            (c < s100) & (c.shift(1) >= bb_u.shift(1)) & (c < bb_u) & vp_short_ok,
            c > s100,
        ),
    }

    for v_name, v_opts in varianten_cfg.items():
        s, t, w = simuliere_variante(
            df_pa,
            long_sig,
            short_sig,
            budget,
            cfg["dxy_filter"],
            cfg["short_erlaubt"] and v_opts["short"],
            v_opts["atr"],
        )
        serien_map[v_name][label] = s
        stats_map[v_name]["trades"] += t
        stats_map[v_name]["wins"] += w

ergebnisse = []
gesamt_serien = {}
for v_name in varianten_cfg:
    ges = baue_gesamtportfolio(serien_map[v_name])
    gesamt_serien[v_name] = ges
    ergebnisse.append(kennzahlen(v_name, ges, stats_map[v_name]["trades"], stats_map[v_name]["wins"]))

print("\n=== Ausbau-Test: ATR-Sizing & ETF-Short-Seite (2 Jahre | 4 Assets) ===")
print(pd.DataFrame(ergebnisse).to_string(index=False))

chart_datei = "portfolio_equity.html"
output_file(chart_datei, title="Ausbau-Test: ATR-Sizing & ETF-Short-Seite")
p = figure(title="Kapitalentwicklung: Hybrid Long vs. ATR-Sizing & ETF-Short", x_axis_type="datetime", width=1100, height=500)
farben = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
for (v_name, ges), farbe in zip(gesamt_serien.items(), farben):
    p.line(ges.index, ges, line_width=2.5, color=farbe, legend_label=v_name)
p.legend.location = "top_left"
p.yaxis.axis_label = "Kontostand ($)"
save(p)
webbrowser.open("file://" + os.path.abspath(chart_datei))