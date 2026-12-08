from collections import defaultdict
import math
import numpy as np
import pandas as pd
import yfinance as yf

STARTKAPITAL = 90_000.0
MAX_LEV = 1.5
BASIS_TAGES_VOLA = 0.006
BASIS_MAX_POS = 0.20
MAX_OFFENE_POS = 8
CATASTROPHE_VOLA_MULT = 3.5
MARGIN_ZINS_PA = 0.065

BASIS_CLUSTER_CAPS = {
    "TECH_IDX": 0.50,
    "SECTORS":  0.45,
    "METALS":   0.45,
    "CRYPTO":   0.45,
    "FX":       0.35,
}

MARKT_CONFIG = {
    "SPY":        {"yf": "SPY",     "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG"],               "short": True},
    "QQQM (QQQ)": {"yf": "QQQ",     "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG"],               "short": True},
    "IWM":        {"yf": "IWM",     "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG"],               "short": True},
    "NVDA":       {"yf": "NVDA",    "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG"],               "short": True},
    "AAPL":       {"yf": "AAPL",    "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG"],               "short": True},
    "MSFT":       {"yf": "MSFT",    "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG"],               "short": True},
    "AMZN":       {"yf": "AMZN",    "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG"],               "short": True},
    "META":       {"yf": "META",    "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG"],               "short": True},
    "AMD":        {"yf": "AMD",     "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG"],               "short": True},
    "XLE":        {"yf": "XLE",     "cluster": "SECTORS",  "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG", "TREND_LONG"], "short": True},
    "XLF":        {"yf": "XLF",     "cluster": "SECTORS",  "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG"],               "short": True},
    "XLV":        {"yf": "XLV",     "cluster": "SECTORS",  "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG"],               "short": True},
    "TLT":        {"yf": "TLT",     "cluster": "SECTORS",  "fee": 0.0004, "is_crypto": False, "long": ["RSI2_LONG", "TREND_LONG"], "short": True},
    "GLD":        {"yf": "GLD",     "cluster": "METALS",   "fee": 0.0004, "is_crypto": False, "long": ["TREND_LONG"],              "short": False},
    "SLV":        {"yf": "SLV",     "cluster": "METALS",   "fee": 0.0004, "is_crypto": False, "long": ["TREND_LONG"],              "short": False},
    "BTC/USD":    {"yf": "BTC-USD", "cluster": "CRYPTO",   "fee": 0.0015, "is_crypto": True,  "long": ["TOM_26", "TREND_LONG"],    "short": False},
    "ETH/USD":    {"yf": "ETH-USD", "cluster": "CRYPTO",   "fee": 0.0015, "is_crypto": True,  "long": ["TOM_26", "TREND_LONG"],    "short": False},
    # Neuer Krisen-Kandidat: US-Dollar-Index-ETF
    "UUP":        {"yf": "UUP",     "cluster": "FX",       "fee": 0.0004, "is_crypto": False, "long": ["TREND_LONG"],              "short": False},
}


def berechne_wilder_rsi(close: pd.Series, n: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def lade_daten() -> dict[str, pd.DataFrame]:
    print(f"Lade 10-Jahres-Tagesdaten für {len(MARKT_CONFIG)} Märkte (inkl. UUP)...")
    daten = {}
    for name, cfg in MARKT_CONFIG.items():
        df = yf.Ticker(cfg["yf"]).history(period="11y", interval="1d", auto_adjust=True)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        if df.empty:
            continue
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = df.index.normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()

        c = df["Close"]
        df["RET"] = c.pct_change().fillna(0.0)
        df["VOL20"] = df["RET"].rolling(20).std().fillna(0.015).clip(lower=0.004)
        df["VOL_MED60"] = df["VOL20"].rolling(60).median().fillna(df["VOL20"])
        df["VOLA_OK"] = df["VOL20"] <= (df["VOL_MED60"] * 2.5)

        df["SMA5"] = c.rolling(5).mean()
        df["SMA50"] = c.rolling(50).mean()
        df["SMA200"] = c.rolling(200).mean()
        df["RSI2"] = berechne_wilder_rsi(c, 2)

        df["HIGH10_PREV"] = df["High"].rolling(10).max().shift(1)
        df["LOW10_PREV"] = df["Low"].rolling(10).min().shift(1)
        df["HIGH20_PREV"] = df["High"].rolling(20).max().shift(1)
        df["LOW20_PREV"] = df["Low"].rolling(20).min().shift(1)
        df["DOM"] = df.index.day
        daten[name] = df[df.index >= "2015-03-01"].copy()
    return daten


def baue_signale(daten: dict[str, pd.DataFrame], mit_uup: bool, mit_trend_short: bool) -> dict:
    cache = {}
    for sym, cfg in MARKT_CONFIG.items():
        if sym not in daten:
            continue
        if sym == "UUP" and not mit_uup:
            continue
        df = daten[sym]
        c = df["Close"]
        for st in cfg["long"]:
            if st == "RSI2_LONG":
                cache[(sym, st)] = {
                    "side": 1,
                    "ent": (c > df["SMA200"]) & (df["RSI2"] < 15.0) & df["VOLA_OK"],
                    "ex": (c > df["SMA5"]) | (df["RSI2"] > 70.0),
                    "score": 100.0 - df["RSI2"],
                    "max_tage": 8,
                }
            elif st == "TREND_LONG":
                cache[(sym, st)] = {
                    "side": 1,
                    "ent": (c > df["SMA200"]) & (df["SMA50"] > df["SMA200"]) & (c > df["HIGH20_PREV"]),
                    "ex": (c < df["LOW10_PREV"]) | (c < df["SMA50"]),
                    "score": (((c / df["HIGH20_PREV"]) - 1.0) * 100.0 + 50.0).fillna(50.0),
                    "max_tage": 120,
                }
            elif st == "TOM_26":
                cache[(sym, st)] = {
                    "side": 1,
                    "ent": df["DOM"] == 26,
                    "ex": df["DOM"] == 2,
                    "score": pd.Series(95.0, index=df.index),
                    "max_tage": 9,
                }
        if mit_trend_short and cfg["short"]:
            cache[(sym, "TREND_SHORT")] = {
                "side": -1,
                "ent": (c < df["SMA200"]) & (df["SMA50"] < df["SMA200"]) & (c < df["LOW20_PREV"]) & df["VOLA_OK"],
                "ex": (c > df["HIGH10_PREV"]) | (c > df["SMA50"]),
                "score": (((df["LOW20_PREV"] / c) - 1.0) * 100.0 + 50.0).fillna(50.0),
                "max_tage": 60,
            }
    return cache


def einzel_statistik(daten: dict[str, pd.DataFrame], sig_cache: dict, ziel_strat: str, nur_sym: str | None = None) -> dict:
    rets = []
    for (sym, st), sig in sig_cache.items():
        if st != ziel_strat:
            continue
        if nur_sym and sym != nur_sym:
            continue
        df = daten[sym]
        df_t = df[df.index >= "2016-01-01"]
        fee = MARKT_CONFIG[sym]["fee"]
        side = sig["side"]
        in_pos = False
        entry_p = stop_p = 0.0
        tage = 0

        for dt, row in df_t.iterrows():
            o_p, h_p, l_p, c_p = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            if in_pos:
                tage += 1
                exit_p = None
                if side == 1:
                    if l_p <= stop_p:
                        exit_p = min(o_p, stop_p) * (1.0 - fee)
                    elif bool(sig["ex"].loc[dt]) or tage >= sig["max_tage"]:
                        exit_p = c_p * (1.0 - fee)
                    if exit_p is not None:
                        rets.append(((exit_p / entry_p) - 1.0) * 100.0)
                        in_pos = False
                        continue
                else:
                    if h_p >= stop_p:
                        exit_p = max(o_p, stop_p) * (1.0 + fee)
                    elif bool(sig["ex"].loc[dt]) or tage >= sig["max_tage"]:
                        exit_p = c_p * (1.0 + fee)
                    if exit_p is not None:
                        rets.append(((entry_p - exit_p) / entry_p) * 100.0)
                        in_pos = False
                        continue
            if not in_pos and bool(sig["ent"].loc[dt]):
                cat_pct = min(0.12, max(0.05, float(row["VOL20"]) * CATASTROPHE_VOLA_MULT))
                if side == 1:
                    entry_p = c_p * (1.0 + fee)
                    stop_p = entry_p * (1.0 - cat_pct)
                else:
                    entry_p = c_p * (1.0 - fee)
                    stop_p = entry_p * (1.0 + cat_pct)
                tage = 0
                in_pos = True

    if not rets:
        return {"n": 0, "wr": 0.0, "mean": 0.0, "t": 0.0, "pf": 0.0}
    arr = np.array(rets)
    n = len(arr)
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_stat = (mean_r / (std_r / math.sqrt(n))) if std_r > 0 else 0.0
    w_s = float(np.sum(arr[arr > 0]))
    l_s = abs(float(np.sum(arr[arr <= 0])))
    return {
        "n": n,
        "wr": round(float(np.mean(arr > 0) * 100.0), 1),
        "mean": round(mean_r, 3),
        "t": round(t_stat, 2),
        "pf": round((w_s / l_s) if l_s > 0 else 9.99, 2),
    }


def simuliere(daten: dict[str, pd.DataFrame], name: str, mit_uup: bool, mit_trend_short: bool) -> dict:
    sig_cache = baue_signale(daten, mit_uup=mit_uup, mit_trend_short=mit_trend_short)
    alle_tage = sorted(set().union(*(df[df.index >= "2016-01-01"].index for df in daten.values())))

    cash = STARTKAPITAL
    offene_pos: dict[tuple[str, str], dict] = {}
    letzte_kurse = {sym: float(df["Close"].iloc[0]) for sym, df in daten.items()}
    equity_hist = []
    peak_equity = STARTKAPITAL
    prev_dt = None
    zinsen = 0.0
    long_pnl = short_pnl = 0.0
    long_n = short_n = 0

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

        # 1. Ausstiege
        for key in list(offene_pos.keys()):
            sym, st = key
            df = daten[sym]
            if dt not in df.index:
                continue
            pos = offene_pos[key]
            pos["tage"] += 1
            row = df.loc[dt]
            o_p, h_p, l_p, c_p = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            fee = MARKT_CONFIG[sym]["fee"]
            sig = sig_cache[key]

            exit_p = None
            if pos["side"] == 1:
                if l_p <= pos["stop"]:
                    exit_p = min(o_p, pos["stop"]) * (1.0 - fee)
                elif bool(sig["ex"].loc[dt]) or pos["tage"] >= sig["max_tage"]:
                    exit_p = c_p * (1.0 - fee)
                if exit_p is not None:
                    pnl = pos["units"] * (exit_p - pos["entry"])
                    cash += max(0.0, pos["budget"] + pnl)
                    long_pnl += pnl
                    long_n += 1
                    del offene_pos[key]
            else:
                if h_p >= pos["stop"]:
                    exit_p = max(o_p, pos["stop"]) * (1.0 + fee)
                elif bool(sig["ex"].loc[dt]) or pos["tage"] >= sig["max_tage"]:
                    exit_p = c_p * (1.0 + fee)
                if exit_p is not None:
                    pnl = pos["units"] * (pos["entry"] - exit_p)
                    cash += max(0.0, pos["budget"] + pnl)
                    short_pnl += pnl
                    short_n += 1
                    del offene_pos[key]

        # 2. Equity & Drawdown-Bremse
        pos_wert = 0.0
        gross_exp = 0.0
        for p in offene_pos.values():
            cur_p = letzte_kurse[p["sym"]]
            gross_exp += p["units"] * cur_p
            pnl_o = p["units"] * (cur_p - p["entry"]) if p["side"] == 1 else p["units"] * (p["entry"] - cur_p)
            pos_wert += max(0.0, p["budget"] + pnl_o)

        equity = cash + pos_wert
        if equity > peak_equity:
            peak_equity = equity
        dd_faktor = 0.5 if ((equity - peak_equity) / max(1.0, peak_equity)) <= -0.10 else 1.0

        # 3. Einstiege
        offene_syms = {p["sym"] for p in offene_pos.values()}
        kand = []
        for key, sig in sig_cache.items():
            sym, _ = key
            if key in offene_pos or sym in offene_syms:
                continue
            df = daten[sym]
            if dt in df.index and bool(sig["ent"].loc[dt]):
                kand.append((float(sig["score"].loc[dt]), key, sig))
        kand.sort(key=lambda x: x[0], reverse=True)

        for _, key, sig in kand:
            if len(offene_pos) >= MAX_OFFENE_POS:
                break
            sym, _ = key
            if sym in offene_syms:
                continue
            row = daten[sym].loc[dt]
            c_p = float(row["Close"])
            vol20 = float(row["VOL20"])
            cfg = MARKT_CONFIG[sym]
            cluster = cfg["cluster"]
            fee = cfg["fee"]
            side = sig["side"]

            lev_mult = 1.0 if cfg["is_crypto"] else MAX_LEV
            poe_w = min(BASIS_MAX_POS * lev_mult, max(0.04, (BASIS_TAGES_VOLA * lev_mult) / vol20)) * dd_faktor
            ziel_b = equity * poe_w

            cluster_belegt = sum(
                p["units"] * letzte_kurse[p["sym"]]
                for p in offene_pos.values()
                if MARKT_CONFIG[p["sym"]]["cluster"] == cluster
            )
            cluster_frei = max(0.0, (equity * BASIS_CLUSTER_CAPS[cluster] * lev_mult) - cluster_belegt)

            if cfg["is_crypto"]:
                kaufkraft_frei = max(0.0, cash * 0.99)
            else:
                kaufkraft_frei = max(0.0, (equity * MAX_LEV * 0.99) - gross_exp)

            budget = min(ziel_b, cluster_frei, kaufkraft_frei)
            if budget < 250.0:
                continue

            cat_pct = min(0.12, max(0.05, vol20 * CATASTROPHE_VOLA_MULT))
            entry_p = c_p * (1.0 + fee) if side == 1 else c_p * (1.0 - fee)
            stop_p = entry_p * (1.0 - cat_pct) if side == 1 else entry_p * (1.0 + cat_pct)

            cash -= budget
            gross_exp += budget
            offene_pos[key] = {
                "sym": sym, "side": side, "entry": entry_p, "stop": stop_p,
                "units": budget / entry_p, "budget": budget, "tage": 0,
            }
            offene_syms.add(sym)

        end_pos = 0.0
        for p in offene_pos.values():
            cur_p = letzte_kurse[p["sym"]]
            pnl_o = p["units"] * (cur_p - p["entry"]) if p["side"] == 1 else p["units"] * (p["entry"] - cur_p)
            end_pos += max(0.0, p["budget"] + pnl_o)
        equity_hist.append((dt, round(cash + end_pos, 2)))

    eq_df = pd.DataFrame(equity_hist, columns=["Datum", "Equity"]).set_index("Datum")
    end_k = float(eq_df["Equity"].iloc[-1])
    jahre = max(0.5, (eq_df.index[-1] - eq_df.index[0]).days / 365.25)
    cagr = (((end_k / STARTKAPITAL) ** (1.0 / jahre)) - 1.0) * 100.0
    d_ret = eq_df["Equity"].pct_change().dropna()
    sharpe = (float(d_ret.mean()) / float(d_ret.std())) * math.sqrt(252) if d_ret.std() > 0 else 0.0
    peak_s = eq_df["Equity"].cummax()
    max_dd = float((((eq_df["Equity"] - peak_s) / peak_s) * 100.0).min())

    def j_ret(jahr: int) -> float:
        s = eq_df[eq_df.index.year == jahr]["Equity"]
        return ((float(s.iloc[-1]) / float(s.iloc[0])) - 1.0) * 100.0 if len(s) > 1 else 0.0

    return {
        "name": name, "end": end_k, "cagr": cagr, "dd": max_dd, "sharpe": sharpe,
        "zinsen": zinsen, "r2022": j_ret(2022), "r2026": j_ret(2026),
        "short_pnl": short_pnl, "short_n": short_n,
    }


if __name__ == "__main__":
    daten = lade_daten()
    sigs_all = baue_signale(daten, mit_uup=True, mit_trend_short=True)

    print("\n" + "=" * 92)
    print("1) EINZEL-STATISTIK DER BÄRENMARKT-BAUSTEINE (2016–2026)")
    print("=" * 92)
    for lbl, st, sym in [("UUP | TREND_LONG", "TREND_LONG", "UUP"), ("ALLE US | TREND_SHORT", "TREND_SHORT", None)]:
        r = einzel_statistik(daten, sigs_all, st, sym)
        ok = "VALIDIERT *" if (r["pf"] >= 1.15 and r["t"] >= 1.8) else "SCHWACH"
        print(f"• {lbl:<24} | Trades: {r['n']:>4} | Win: {r['wr']:>5.1f}% | Mean: {r['mean']:>+6.3f}% | t: {r['t']:>5.2f} | PF: {r['pf']:>4.2f} | {ok}")

    print("\n" + "=" * 120)
    print("2) PORTFOLIO-VERGLEICH BEI 1,5x HEBEL (2016–2026 | INKL. 6,50 % ZINSEN | KRISENJAHRE 2022 & 2026)")
    print("=" * 120)
    print(f"{'Variante':<30} | {'Endkapital':>13} | {'CAGR':>7} | {'Max-DD':>8} | {'Sharpe':>6} | {'2022':>7} | {'2026':>7} | {'Short-PnL':>12}")
    print("-" * 120)
    for lbl, uup, ts in [
        ("Quant v3 Baseline (1.5x)",        False, False),
        ("Quant v3 + UUP Dollar-Long",      True,  False),
        ("Quant v3 + TREND_SHORT",          False, True),
        ("Quant v3 + UUP + TREND_SHORT",    True,  True),
    ]:
        r = simuliere(daten, lbl, mit_uup=uup, mit_trend_short=ts)
        print(
            f"{r['name']:<30} | {r['end']:>11,.0f} $ | {r['cagr']:>+6.2f}% | {r['dd']:>+7.2f}% | "
            f"{r['sharpe']:>6.2f} | {r['r2022']:>+6.1f}% | {r['r2026']:>+6.1f}% | {r['short_pnl']:>+10,.0f} $ ({r['short_n']})"
        )
    print("=" * 120)