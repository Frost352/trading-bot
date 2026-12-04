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

STARTKAPITAL = 90_000.0
BASIS_SL = 0.025
COMMISSION = 0.0002
ZIEL_ATR_PCT = 0.015

ASSETS = {
    "BTC/USD": {"ticker": "BTC-USD", "anteil": 0.20, "dxy_filter": False},
    "ETH/USD": {"ticker": "ETH-USD", "anteil": 0.15, "dxy_filter": False},
    "SOL/USD": {"ticker": "SOL-USD", "anteil": 0.15, "dxy_filter": False},
    "NVDA": {"ticker": "NVDA", "anteil": 0.20, "dxy_filter": False},
    "QQQM": {"ticker": "QQQM", "anteil": 0.10, "dxy_filter": False},
    "GLD": {"ticker": "GC=F", "anteil": 0.10, "dxy_filter": True},
    "SLV": {"ticker": "SI=F", "anteil": 0.10, "dxy_filter": True},
}

STRATEGIEN = {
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
    return (tr.rolling(n).mean() / df["Close"]).fillna(ZIEL_ATR_PCT)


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

# Marktdaten & Signale für alle 7 Märkte vorbereiten
asset_daten = {}
alle_indizes = []

for sym, cfg in ASSETS.items():
    df_1h = lade_1h_daten(cfg["ticker"])
    df_4h = generiere_pa_vp_signale(df_1h, vp_lookback_bars=120, timeframe="4h")
    c = df_4h["Close"]
    e9, e21 = ema(c, 9), ema(c, 21)
    s100 = sma(c, 100)
    r14 = rsi(c, 14)
    bb_l = bollinger_lower(c, 20, 1.5)
    atr_pct = berechne_atr_pct(df_4h)

    vp_ok = (c > df_4h["POC"].fillna(0)) & (df_4h["Delta"] > 0)
    dxy_ok = dxy_rueckenwind_daily.reindex(df_4h.index, method="ffill").fillna(True) if cfg["dxy_filter"] else pd.Series(True, index=df_4h.index)

    sig_df = pd.DataFrame(index=df_4h.index)
    sig_df["has_bar"] = True
    sig_df["Close"] = c
    sig_df["Low"] = df_4h["Low"]
    sig_df["atr_pct"] = atr_pct
    sig_df["dxy_ok"] = dxy_ok

    sig_df["kauf_ema"] = (((e9.shift(1) <= e21.shift(1)) & (e9 > e21)) | ((c > s100) & (e9 > e21) & (c.shift(1) <= e21.shift(1)) & (c > e21))) & vp_ok
    sig_df["verkauf_ema"] = (e9.shift(1) >= e21.shift(1)) & (e9 < e21)

    sig_df["kauf_rsi"] = (c > s100) & (r14.shift(1) <= 42) & (r14 > 42) & vp_ok
    sig_df["verkauf_rsi"] = (r14.shift(1) >= 75) & (r14 < 75)

    sig_df["kauf_bb"] = (c > s100) & (c.shift(1) <= bb_l.shift(1)) & (c > bb_l) & vp_ok
    sig_df["verkauf_bb"] = c < s100

    asset_daten[sym] = sig_df
    alle_indizes.append(sig_df.index)

start_datum = max(idx[105] for idx in alle_indizes)
master_index = sorted(t for t in set().union(*alle_indizes) if t >= start_datum)

aligned_daten = {}
for sym, sig_df in asset_daten.items():
    re = sig_df.reindex(master_index)
    re["has_bar"] = re["has_bar"].fillna(False)
    re["Close"] = re["Close"].ffill().bfill()
    re["Low"] = re["Low"].fillna(re["Close"])
    re["atr_pct"] = re["atr_pct"].ffill().fillna(ZIEL_ATR_PCT)
    re["dxy_ok"] = re["dxy_ok"].ffill().fillna(True)
    for col in ["kauf_ema", "verkauf_ema", "kauf_rsi", "verkauf_rsi", "kauf_bb", "verkauf_bb"]:
        re[col] = re[col].fillna(False)
    aligned_daten[sym] = re


def simuliere_turbo_portfolio(profit_lock: bool, max_toepfe_pro_asset: int) -> tuple[pd.Series, int, int]:
    gewichte = {
        f"{sym} | {st}": ASSETS[sym]["anteil"] * st_anteil
        for sym in ASSETS
        for st, st_anteil in STRATEGIEN.items()
    }
    buckets = {
        key: {
            "sym": key.split(" | ")[0],
            "strat": key.split(" | ")[1],
            "anteil": anteil,
            "cash": STARTKAPITAL * anteil,
            "position": None,
            "trades": 0,
            "wins": 0,
        }
        for key, anteil in gewichte.items()
    }

    strat_cols = {
        "Fast EMA (9/21)": ("kauf_ema", "verkauf_ema"),
        "RSI Momentum": ("kauf_rsi", "verkauf_rsi"),
        "Bollinger Rebound": ("kauf_bb", "verkauf_bb"),
    }

    verlauf = []
    for i in range(len(master_index)):
        trade_geschlossen = False

        for key, b in buckets.items():
            sym = b["sym"]
            row = aligned_daten[sym].iloc[i]
            if not bool(row["has_bar"]):
                continue

            kurs = float(row["Close"])
            low = float(row["Low"])
            k_col, v_col = strat_cols[b["strat"]]
            kauf = bool(row[k_col]) and bool(row["dxy_ok"])
            verkauf = bool(row[v_col])

            if b["position"] is not None:
                pos = b["position"]
                stop_hit = low <= pos["trailing_sl"]
                if stop_hit or verkauf:
                    exit_kurs = pos["trailing_sl"] if stop_hit else kurs
                    erloes = (pos["units"] * exit_kurs) * (1 - COMMISSION)
                    gewinn = erloes - pos["investiert"]
                    b["cash"] += erloes
                    b["trades"] += 1
                    if gewinn > 0:
                        b["wins"] += 1
                    b["position"] = None
                    trade_geschlossen = True
                else:
                    pos["peak_price"] = max(pos["peak_price"], kurs)
                    if profit_lock:
                        max_gain = (pos["peak_price"] - pos["entry_price"]) / pos["entry_price"]
                        trail_dist = 0.012 if max_gain >= 0.05 else BASIS_SL
                        neuer_sl = pos["peak_price"] * (1 - trail_dist)
                        if max_gain >= 0.025:
                            neuer_sl = max(neuer_sl, pos["entry_price"] * 1.002)
                    else:
                        neuer_sl = kurs * (1 - BASIS_SL)

                    if neuer_sl > pos["trailing_sl"]:
                        pos["trailing_sl"] = neuer_sl

            elif kauf and b["cash"] > 10.0:
                aktive_im_asset = sum(
                    1 for ob in buckets.values() if ob["sym"] == sym and ob["position"] is not None
                )
                if aktive_im_asset >= max_toepfe_pro_asset:
                    continue

                atr_val = float(row["atr_pct"])
                size_faktor = min(1.0, max(0.45, ZIEL_ATR_PCT / atr_val)) if atr_val > 0 else 1.0
                investiert = b["cash"] * size_faktor
                units = (investiert * (1 - COMMISSION)) / kurs
                b["cash"] -= investiert
                b["position"] = {
                    "units": units,
                    "entry_price": kurs,
                    "peak_price": kurs,
                    "investiert": investiert,
                    "trailing_sl": kurs * (1 - BASIS_SL),
                }

        # Sofort-Zinseszins nach jedem abgeschlossenen Trade
        if trade_geschlossen:
            freie = [b for b in buckets.values() if b["position"] is None]
            if len(freie) >= 2:
                freies_cash = sum(b["cash"] for b in freie)
                sum_anteil = sum(b["anteil"] for b in freie) or 1.0
                for b in freie:
                    b["cash"] = freies_cash * (b["anteil"] / sum_anteil)

        gesamt_wert = sum(
            b["cash"] + (b["position"]["units"] * float(aligned_daten[b["sym"]]["Close"].iloc[i]) if b["position"] is not None else 0.0)
            for b in buckets.values()
        )
        verlauf.append(gesamt_wert)

    serie = pd.Series(verlauf, index=master_index)
    trades = sum(b["trades"] for b in buckets.values())
    wins = sum(b["wins"] for b in buckets.values())
    return serie, trades, wins


def kennzahlen(name: str, serie: pd.Series, trades: int, wins: int) -> dict:
    rendite = ((serie.iloc[-1] / serie.iloc[0]) - 1) * 100
    drawdown = (((serie - serie.cummax()) / serie.cummax()).min()) * 100
    calmar = rendite / abs(drawdown) if drawdown != 0 else 0.0
    win_rate = (wins / trades * 100) if trades > 0 else 0.0
    return {
        "Variante": name,
        "Endkapital [$]": round(serie.iloc[-1], 2),
        "Gewinn [$]": round(serie.iloc[-1] - serie.iloc[0], 2),
        "Rendite [%]": round(rendite, 2),
        "Max. DD [%]": round(drawdown, 2),
        "Rendite/Risiko": round(calmar, 2),
        "Trefferquote [%]": round(win_rate, 2),
        "Trades / Monat": round(trades / 24.0, 1),
    }


varianten = {
    "1: 90k Turbo Basis (Aktuell Live)": {"lock": False, "cap": 3},
    "2: + Breakeven & Profit-Lock Stop": {"lock": True, "cap": 3},
    "3: + Cluster-Schutz (Max. 2/Asset)": {"lock": False, "cap": 2},
    "4: Vollausbau (Profit-Lock + Cap)": {"lock": True, "cap": 2},
}

ergebnisse = []
serien_plot = {}

for v_name, opts in varianten.items():
    s, t, w = simuliere_turbo_portfolio(opts["lock"], opts["cap"])
    serien_plot[v_name] = s
    ergebnisse.append(kennzahlen(v_name, s, t, w))

print("\n=== 90k Turbo-Ausbau: Profit-Lock & Cluster-Schutz (2 Jahre | 7 Märkte | 21 Töpfe) ===")
print(pd.DataFrame(ergebnisse).to_string(index=False))

chart_datei = "portfolio_equity.html"
output_file(chart_datei, title="90k Turbo-Ausbau: Profit-Lock & Cluster-Schutz")
p = figure(title="Kapitalentwicklung: 90k Turbo-Ausbau (7 Märkte)", x_axis_type="datetime", width=1100, height=500)
for (v_name, s), farbe in zip(serien_plot.items(), ["#888888", "#1f77b4", "#ff7f0e", "#2ca02c"]):
    p.line(s.index, s, line_width=2.5, color=farbe, legend_label=v_name)
p.legend.location = "top_left"
p.yaxis.axis_label = "Kontostand ($)"
save(p)
webbrowser.open("file://" + os.path.abspath(chart_datei))