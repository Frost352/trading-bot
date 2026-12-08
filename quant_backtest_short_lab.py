import math
import numpy as np
import pandas as pd
import yfinance as yf

STARTKAPITAL = 90_000.0
FEE = 0.0004                  # 0,04 % pro Seite
MARGIN_ZINS_PA = 0.065        # 6,50 % Alpaca Margin-Zins p.a.
CATASTROPHE_VOLA_MULT = 3.0   # Katastrophen-Stop nach oben bei Short (Schutz vor Squeeze)

SHORT_UNIVERSE = {
    "SPY":  "SPY",
    "QQQ":  "QQQ",
    "IWM":  "IWM",
    "NVDA": "NVDA",
    "AAPL": "AAPL",
    "MSFT": "MSFT",
    "AMZN": "AMZN",
    "META": "META",
    "AMD":  "AMD",
    "XLE":  "XLE",
    "XLF":  "XLF",
    "XLV":  "XLV",
    "TLT":  "TLT",
    "GLD":  "GLD",
    "SLV":  "SLV",
}


def berechne_wilder_rsi(close: pd.Series, n: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def lade_short_daten() -> dict[str, pd.DataFrame]:
    syms = sorted(set(SHORT_UNIVERSE.values()) | {"SPY"})
    print(f"Lade 10-Jahres-Tagesdaten für {len(syms)} US-Märkte (Short-Labor)...")
    raw = yf.download(
        syms,
        period="11y",
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        threads=True,
        progress=False,
    )

    daten: dict[str, pd.DataFrame] = {}
    for name, yf_sym in SHORT_UNIVERSE.items():
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if yf_sym in raw.columns.get_level_values(0):
                    df = raw[yf_sym].copy()
                elif yf_sym in raw.columns.get_level_values(1):
                    df = raw.xs(yf_sym, axis=1, level=1).copy()
                else:
                    continue
            else:
                df = raw.copy()

            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
            if len(df) < 250:
                continue
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df.index = df.index.normalize()
            df = df[~df.index.duplicated(keep="last")].sort_index()

            c = df["Close"]
            ret = c.pct_change().fillna(0.0)
            df["VOL20"] = ret.rolling(20).std().fillna(0.015).clip(lower=0.005)
            df["SMA20"] = c.rolling(20).mean()
            df["SMA50"] = c.rolling(50).mean()
            df["SMA200"] = c.rolling(200).mean()
            df["RSI2"] = berechne_wilder_rsi(c, 2)
            df["LOW20_PREV"] = df["Low"].rolling(20).min().shift(1)
            df["HIGH10_PREV"] = df["High"].rolling(10).max().shift(1)
            # Kurzfristige Gegenbewegung vor dem Short-Einstieg (2-Tage-Hoch über Vor-Close)
            df["BOUNCE_2D"] = (c.shift(1) > c.shift(3)) & (df["High"].shift(1) >= df["SMA20"].shift(1) * 0.99)

            daten[name] = df[df.index >= "2015-03-01"].copy()
        except Exception:
            continue
    return daten


def baue_short_signale(daten: dict[str, pd.DataFrame], strat: str) -> dict:
    spy = daten["SPY"]
    spy_bear = (spy["Close"] < spy["SMA200"]).reindex(spy.index).fillna(False)

    sig_map = {}
    for sym, df in daten.items():
        s_bear = spy_bear.reindex(df.index).fillna(False)
        c, o = df["Close"], df["Open"]

        if strat == "BEAR_PULLBACK_SHORT":
            # Nur im SPY-Bärenmarkt + eigener Abwärtstrend + kurze Gegenbewegung bricht nach unten ab
            ent = (
                s_bear
                & (c < df["SMA200"])
                & (c < df["SMA50"])
                & df["BOUNCE_2D"]
                & (c < df["SMA20"])
                & (c < o)
            )
            ex = (c > df["SMA50"]) | (df["RSI2"] < 20.0)
            max_tage = 6

        elif strat == "TREND_BREAK_SHORT":
            # Ausbruch unter 20-Tage-Tief im klaren Abwärtstrend
            ent = (c < df["SMA200"]) & (df["SMA50"] < df["SMA200"]) & (c < df["LOW20_PREV"])
            ex = (c > df["HIGH10_PREV"]) | (c > df["SMA50"])
            max_tage = 30

        elif strat == "SPY_FILTERED_BREAK_SHORT":
            # Wie Trend-Break, aber streng nur wenn SPY selbst unter SMA200 liegt
            ent = (
                s_bear
                & (c < df["SMA200"])
                & (df["SMA50"] < df["SMA200"])
                & (c < df["LOW20_PREV"])
            )
            ex = (c > df["HIGH10_PREV"]) | (c > df["SMA50"])
            max_tage = 25

        else:
            raise ValueError(f"Unbekannte Short-Strategie: {strat}")

        sig_map[sym] = {"ent": ent, "ex": ex, "max_tage": max_tage}
    return sig_map


def teste_short_strategie(daten: dict[str, pd.DataFrame], strat: str) -> dict:
    sig_map = baue_short_signale(daten, strat)
    alle_tage = sorted(set().union(*(df[df.index >= "2016-01-01"].index for df in daten.values())))

    cash = STARTKAPITAL
    offene_shorts: dict[str, dict] = {}
    letzte_kurse = {sym: float(df["Close"].iloc[0]) for sym, df in daten.items()}

    trade_rets = []
    equity_hist = []
    peak_eq = STARTKAPITAL
    prev_dt = None
    zinsen = 0.0

    for dt in alle_tage:
        if prev_dt is not None and cash < 0.0:
            kal_tage = max(1, (dt - prev_dt).days)
            zins = (-cash) * (MARGIN_ZINS_PA / 360.0) * kal_tage
            cash -= zins
            zinsen += zins
        prev_dt = dt

        for sym, df in daten.items():
            if dt in df.index:
                letzte_kurse[sym] = float(df.loc[dt, "Close"])

        # 1. Offene Short-Positionen prüfen (Stop liegt OBEN bei Kursanstieg!)
        for sym in list(offene_shorts.keys()):
            df = daten[sym]
            if dt not in df.index:
                continue
            pos = offene_shorts[sym]
            pos["tage"] += 1
            row = df.loc[dt]
            o_p, h_p, c_p = float(row["Open"]), float(row["High"]), float(row["Close"])
            sig = sig_map[sym]

            exit_p = None
            if h_p >= pos["stop"]:
                exit_p = max(o_p, pos["stop"]) * (1.0 + FEE)
            elif bool(sig["ex"].loc[dt]) or pos["tage"] >= sig["max_tage"]:
                exit_p = c_p * (1.0 + FEE)

            if exit_p is not None:
                ret = (pos["entry"] - exit_p) / pos["entry"]
                pnl = pos["budget"] * ret
                cash += max(0.0, pos["budget"] + pnl)
                trade_rets.append(ret * 100.0)
                del offene_shorts[sym]

        # 2. Aktuelle Equity berechnen
        pos_wert = 0.0
        for sym, p in offene_shorts.items():
            cur_p = letzte_kurse[sym]
            pnl_o = p["budget"] * ((p["entry"] - cur_p) / p["entry"])
            pos_wert += max(0.0, p["budget"] + pnl_o)
        eq = cash + pos_wert
        if eq > peak_eq:
            peak_eq = eq

        # 3. Neue Short-Einstiege (max. 4 parallele Shorts, je 15 % Equity)
        if len(offene_shorts) < 4:
            for sym, sig in sig_map.items():
                if len(offene_shorts) >= 4 or sym in offene_shorts:
                    continue
                df = daten[sym]
                if dt not in df.index:
                    continue
                if bool(sig["ent"].loc[dt]):
                    row = df.loc[dt]
                    c_p = float(row["Close"])
                    vol20 = float(row["VOL20"])
                    stop_pct = min(0.10, max(0.04, vol20 * CATASTROPHE_VOLA_MULT))
                    entry_p = c_p * (1.0 - FEE)
                    stop_p = entry_p * (1.0 + stop_pct)

                    budget = min(eq * 0.15, max(0.0, eq * 1.4 - sum(x["budget"] for x in offene_shorts.values())))
                    if budget < 500.0:
                        continue

                    cash -= budget
                    offene_shorts[sym] = {
                        "entry": entry_p,
                        "stop": stop_p,
                        "budget": budget,
                        "tage": 0,
                    }

        end_pos = 0.0
        for sym, p in offene_shorts.items():
            cur_p = letzte_kurse[sym]
            pnl_o = p["budget"] * ((p["entry"] - cur_p) / p["entry"])
            end_pos += max(0.0, p["budget"] + pnl_o)
        equity_hist.append((dt, round(cash + end_pos, 2)))

    eq_df = pd.DataFrame(equity_hist, columns=["Datum", "Equity"]).set_index("Datum")
    end_k = float(eq_df["Equity"].iloc[-1])
    jahre = max(0.5, (eq_df.index[-1] - eq_df.index[0]).days / 365.25)
    cagr = (((end_k / STARTKAPITAL) ** (1.0 / jahre)) - 1.0) * 100.0
    peak_s = eq_df["Equity"].cummax()
    max_dd = float((((eq_df["Equity"] - peak_s) / peak_s) * 100.0).min())

    arr = np.array(trade_rets) if trade_rets else np.array([0.0])
    n = len(trade_rets)
    mean_r = float(np.mean(arr)) if n else 0.0
    std_r = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_stat = (mean_r / (std_r / math.sqrt(n))) if (n > 1 and std_r > 0) else 0.0
    wr = float(np.mean(arr > 0) * 100.0) if n else 0.0
    w_s = float(np.sum(arr[arr > 0])) if n else 0.0
    l_s = abs(float(np.sum(arr[arr <= 0]))) if n else 0.0
    pf = (w_s / l_s) if l_s > 0 else (9.99 if w_s > 0 else 0.0)

    def j_ret(j: int) -> float:
        s = eq_df[eq_df.index.year == j]["Equity"]
        return ((float(s.iloc[-1]) / float(s.iloc[0])) - 1.0) * 100.0 if len(s) > 1 else 0.0

    return {
        "strat": strat, "n": n, "wr": round(wr, 1), "mean": round(mean_r, 3),
        "t": round(t_stat, 2), "pf": round(pf, 2), "end": round(end_k, 0),
        "cagr": round(cagr, 2), "dd": round(max_dd, 2), "zinsen": round(zinsen, 0),
        "r2022": round(j_ret(2022), 1), "r2026": round(j_ret(2026), 1),
    }


if __name__ == "__main__":
    daten = lade_short_daten()
    print("\n" + "=" * 124)
    print("10-JAHRES-SHORT-LABOR (2016–2026 | 15 US-MÄRKTE | INKL. GEBÜHREN & 6,50 % MARGIN-ZINS)")
    print("=" * 124)
    print(
        f"{'Short-Strategie':<26} | {'Trades':>6} | {'Win%':>6} | {'Mean%':>7} | {'t-Stat':>6} | "
        f"{'PF':>5} | {'Endkapital':>12} | {'CAGR':>7} | {'Max-DD':>7} | {'2022':>6} | {'2026':>6}"
    )
    print("-" * 124)

    for st in ("BEAR_PULLBACK_SHORT", "TREND_BREAK_SHORT", "SPY_FILTERED_BREAK_SHORT"):
        r = teste_short_strategie(daten, st)
        print(
            f"{r['strat']:<26} | {r['n']:>6} | {r['wr']:>5.1f}% | {r['mean']:>+6.3f}% | {r['t']:>6.2f} | "
            f"{r['pf']:>5.2f} | {r['end']:>10,.0f} $ | {r['cagr']:>+6.2f}% | {r['dd']:>+6.2f}% | "
            f"{r['r2022']:>+5.1f}% | {r['r2026']:>+5.1f}%"
        )
    print("=" * 124)