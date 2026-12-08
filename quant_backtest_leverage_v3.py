import math
import numpy as np
import pandas as pd
import yfinance as yf

STARTKAPITAL = 90_000.0
BASIS_TAGES_VOLA = 0.006       # Quant-v3-Basis bei 1,0x
BASIS_MAX_POS = 0.20           # Max. 20 % Equity pro Position bei 1,0x
MAX_OFFENE_POS = 8
CATASTROPHE_VOLA_MULT = 3.5
MARGIN_ZINS_PA = 0.065         # 6,50 % Alpaca Standard-Margin-Zins (Actual/360)

BASIS_CLUSTER_CAPS = {
    "TECH_IDX": 0.50,
    "SECTORS":  0.45,
    "METALS":   0.45,
    "CRYPTO":   0.45,          # Krypto bleibt immer ungescalt (1,0x Cash)
}

MARKT_CONFIG = {
    "SPY":        {"yf": "SPY",     "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG"]},
    "QQQM (QQQ)": {"yf": "QQQ",     "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG"]},
    "IWM":        {"yf": "IWM",     "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG"]},
    "NVDA":       {"yf": "NVDA",    "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG"]},
    "AAPL":       {"yf": "AAPL",    "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG"]},
    "MSFT":       {"yf": "MSFT",    "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG"]},
    "AMZN":       {"yf": "AMZN",    "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG"]},
    "META":       {"yf": "META",    "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG"]},
    "AMD":        {"yf": "AMD",     "cluster": "TECH_IDX", "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG"]},
    "XLE":        {"yf": "XLE",     "cluster": "SECTORS",  "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG", "TREND_LONG"]},
    "XLF":        {"yf": "XLF",     "cluster": "SECTORS",  "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG"]},
    "XLV":        {"yf": "XLV",     "cluster": "SECTORS",  "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG"]},
    "TLT":        {"yf": "TLT",     "cluster": "SECTORS",  "fee": 0.0004, "is_crypto": False, "strats": ["RSI2_LONG", "TREND_LONG"]},
    "GLD":        {"yf": "GLD",     "cluster": "METALS",   "fee": 0.0004, "is_crypto": False, "strats": ["TREND_LONG"]},
    "SLV":        {"yf": "SLV",     "cluster": "METALS",   "fee": 0.0004, "is_crypto": False, "strats": ["TREND_LONG"]},
    "BTC/USD":    {"yf": "BTC-USD", "cluster": "CRYPTO",   "fee": 0.0015, "is_crypto": True,  "strats": ["TOM_26", "TREND_LONG"]},
    "ETH/USD":    {"yf": "ETH-USD", "cluster": "CRYPTO",   "fee": 0.0015, "is_crypto": True,  "strats": ["TOM_26", "TREND_LONG"]},
}


def berechne_wilder_rsi(close: pd.Series, n: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def lade_daten() -> dict[str, pd.DataFrame]:
    print(f"Lade 10-Jahres-Tagesdaten für {len(MARKT_CONFIG)} Quant-v3-Märkte...")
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
        df["HIGH20_PREV"] = df["High"].rolling(20).max().shift(1)
        df["LOW10_PREV"] = df["Low"].rolling(10).min().shift(1)
        df["DOM"] = df.index.day
        daten[name] = df[df.index >= "2015-03-01"].copy()
    return daten


def baue_signale(daten_map: dict[str, pd.DataFrame]) -> dict:
    cache = {}
    for sym, cfg in MARKT_CONFIG.items():
        if sym not in daten_map:
            continue
        df = daten_map[sym]
        c = df["Close"]
        for st in cfg["strats"]:
            if st == "RSI2_LONG":
                cache[(sym, st)] = {
                    "ent": (c > df["SMA200"]) & (df["RSI2"] < 15.0) & df["VOLA_OK"],
                    "ex": (c > df["SMA5"]) | (df["RSI2"] > 70.0),
                    "score": 100.0 - df["RSI2"],
                    "max_tage": 8,
                }
            elif st == "TREND_LONG":
                cache[(sym, st)] = {
                    "ent": (c > df["SMA200"]) & (df["SMA50"] > df["SMA200"]) & (c > df["HIGH20_PREV"]),
                    "ex": (c < df["LOW10_PREV"]) | (c < df["SMA50"]),
                    "score": (((c / df["HIGH20_PREV"]) - 1.0) * 100.0 + 50.0).fillna(50.0),
                    "max_tage": 120,
                }
            elif st == "TOM_26":
                cache[(sym, st)] = {
                    "ent": df["DOM"] == 26,
                    "ex": df["DOM"] == 2,
                    "score": pd.Series(95.0, index=df.index),
                    "max_tage": 9,
                }
    return cache


def simuliere_hebel(daten_map: dict[str, pd.DataFrame], sig_cache: dict, max_lev: float) -> dict:
    alle_tage = sorted(set().union(*(df[df.index >= "2016-01-01"].index for df in daten_map.values())))
    cash = STARTKAPITAL
    offene_pos: dict[tuple[str, str], dict] = {}
    letzte_kurse = {sym: float(df["Close"].iloc[0]) for sym, df in daten_map.items()}

    equity_hist = []
    peak_equity = STARTKAPITAL
    prev_dt = None
    zinsen_gesamt = 0.0
    max_erreichter_hebel = 0.0
    reg_t_warnungen = 0
    pnls = []

    for dt in alle_tage:
        # 0. Tägliche Overnight-Margin-Zinsen (Actual/360) auf negatives Cash
        if prev_dt is not None and cash < 0.0:
            kal_tage = max(1, (dt - prev_dt).days)
            zins = (-cash) * (MARGIN_ZINS_PA / 360.0) * kal_tage
            cash -= zins
            zinsen_gesamt += zins
        prev_dt = dt

        for sym, df in daten_map.items():
            if dt in df.index:
                letzte_kurse[sym] = float(df.loc[dt, "Close"])

        # 1. Ausstiege zuerst
        for key in list(offene_pos.keys()):
            sym, st = key
            df = daten_map[sym]
            if dt not in df.index:
                continue
            pos = offene_pos[key]
            pos["tage"] += 1
            row = df.loc[dt]
            o_p, l_p, c_p = float(row["Open"]), float(row["Low"]), float(row["Close"])
            fee = MARKT_CONFIG[sym]["fee"]
            sig = sig_cache[key]

            exit_p = None
            if l_p <= pos["stop"]:
                exit_p = min(o_p, pos["stop"]) * (1.0 - fee)
            elif bool(sig["ex"].loc[dt]) or pos["tage"] >= sig["max_tage"]:
                exit_p = c_p * (1.0 - fee)

            if exit_p is not None:
                erloes = pos["units"] * exit_p
                pnl = erloes - pos["budget"]
                cash += erloes
                pnls.append(pnl)
                del offene_pos[key]

        # 2. Equity & Drawdown-Bremse
        gross_exp = sum(p["units"] * letzte_kurse[p["sym"]] for p in offene_pos.values())
        equity = cash + gross_exp
        if equity > peak_equity:
            peak_equity = equity
        curr_dd = (equity - peak_equity) / max(1.0, peak_equity)
        dd_faktor = 0.5 if curr_dd <= -0.10 else 1.0

        # 3. Kandidaten sammeln & priorisieren
        offene_symbole = {p["sym"] for p in offene_pos.values()}
        kandidaten = []
        for key, sig in sig_cache.items():
            sym, _ = key
            if key in offene_pos or sym in offene_symbole:
                continue
            df = daten_map[sym]
            if dt in df.index and bool(sig["ent"].loc[dt]):
                kandidaten.append((float(sig["score"].loc[dt]), key))
        kandidaten.sort(key=lambda x: x[0], reverse=True)

        # 4. Einstiege mit Hebel- & Reg-T-Regeln (Krypto strikt 1,0x Cash)
        for _, key in kandidaten:
            if len(offene_pos) >= MAX_OFFENE_POS:
                break
            sym, _ = key
            if sym in offene_symbole:
                continue

            row = daten_map[sym].loc[dt]
            c_p = float(row["Close"])
            vol20 = float(row["VOL20"])
            cfg = MARKT_CONFIG[sym]
            cluster = cfg["cluster"]
            fee = cfg["fee"]

            # US-Märkte skalieren mit max_lev, Krypto bleibt defensiv auf 1,0x
            lev_mult = 1.0 if cfg["is_crypto"] else max_lev
            ziel_vola = BASIS_TAGES_VOLA * lev_mult
            max_pos = BASIS_MAX_POS * lev_mult
            cluster_cap = BASIS_CLUSTER_CAPS[cluster] * lev_mult

            poe_gewicht = min(max_pos, max(0.04, ziel_vola / vol20)) * dd_faktor
            ziel_budget = equity * poe_gewicht

            cluster_belegt = sum(
                p["units"] * letzte_kurse[p["sym"]]
                for p in offene_pos.values()
                if MARKT_CONFIG[p["sym"]]["cluster"] == cluster
            )
            cluster_frei = max(0.0, (equity * cluster_cap) - cluster_belegt)

            if cfg["is_crypto"]:
                # Alpaca: Krypto niemals auf Margin
                kaufkraft_frei = max(0.0, cash * 0.99)
            else:
                max_gross_erlaubt = equity * max_lev * 0.99
                kaufkraft_frei = max(0.0, max_gross_erlaubt - gross_exp)

            budget = min(ziel_budget, cluster_frei, kaufkraft_frei)
            if budget < 250.0:
                continue

            cat_pct = min(0.12, max(0.05, vol20 * CATASTROPHE_VOLA_MULT))
            entry_p = c_p * (1.0 + fee)
            stop_p = entry_p * (1.0 - cat_pct)

            cash -= budget
            gross_exp += budget
            offene_pos[key] = {
                "sym": sym,
                "entry": entry_p,
                "stop": stop_p,
                "units": budget / entry_p,
                "budget": budget,
                "tage": 0,
            }
            offene_symbole.add(sym)

        end_gross = sum(p["units"] * letzte_kurse[p["sym"]] for p in offene_pos.values())
        end_eq = cash + end_gross
        akt_hebel = end_gross / max(1.0, end_eq)
        if akt_hebel > max_erreichter_hebel:
            max_erreichter_hebel = akt_hebel
        if akt_hebel > 2.0:
            reg_t_warnungen += 1
        equity_hist.append((dt, round(end_eq, 2)))

    eq_df = pd.DataFrame(equity_hist, columns=["Datum", "Equity"]).set_index("Datum")
    endkapital = float(eq_df["Equity"].iloc[-1])
    jahre = max(0.5, (eq_df.index[-1] - eq_df.index[0]).days / 365.25)
    cagr = (((endkapital / STARTKAPITAL) ** (1.0 / jahre)) - 1.0) * 100.0
    d_ret = eq_df["Equity"].pct_change().dropna()
    sharpe = (float(d_ret.mean()) / float(d_ret.std())) * math.sqrt(252) if d_ret.std() > 0 else 0.0
    peak_s = eq_df["Equity"].cummax()
    max_dd = float((((eq_df["Equity"] - peak_s) / peak_s) * 100.0).min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    # Krisenjahre separat prüfen
    j_2022 = eq_df[eq_df.index.year == 2022]["Equity"]
    ret_2022 = ((float(j_2022.iloc[-1]) / float(j_2022.iloc[0])) - 1.0) * 100.0 if len(j_2022) > 1 else 0.0
    j_2026 = eq_df[eq_df.index.year == 2026]["Equity"]
    ret_2026 = ((float(j_2026.iloc[-1]) / float(j_2026.iloc[0])) - 1.0) * 100.0 if len(j_2026) > 1 else 0.0

    return {
        "lev": max_lev,
        "endkapital": endkapital,
        "cagr": cagr,
        "max_dd": max_dd,
        "calmar": calmar,
        "sharpe": sharpe,
        "zinsen": zinsen_gesamt,
        "max_real_lev": max_erreichter_hebel,
        "reg_t_warn": reg_t_warnungen,
        "ret_2022": ret_2022,
        "ret_2026": ret_2026,
        "trades": len(pnls),
    }


if __name__ == "__main__":
    daten = lade_daten()
    sigs = baue_signale(daten)

    print("\n" + "=" * 124)
    print("QUANT v3 OVERNIGHT-HEBEL-VERGLEICH (2016–2026 | START 90.000 $ | INKL. 6,50 % ALPACA MARGIN-ZINS | KRYPTO 1,0x)")
    print("=" * 124)
    print(
        f"{'Hebel':<7} | {'Endkapital':>13} | {'CAGR':>7} | {'Max-DD':>8} | {'Calmar':>6} | "
        f"{'Sharpe':>6} | {'Zinsen ($)':>11} | {'Max-Lev':>7} | {'2022':>7} | {'2026':>7}"
    )
    print("-" * 124)

    for lv in (1.0, 1.3, 1.5, 1.7):
        r = simuliere_hebel(daten, sigs, lv)
        print(
            f"{r['lev']:.1f}x    | {r['endkapital']:>11,.0f} $ | {r['cagr']:>+6.2f}% | {r['max_dd']:>+7.2f}% | "
            f"{r['calmar']:>6.2f} | {r['sharpe']:>6.2f} | {r['zinsen']:>9,.0f} $ | {r['max_real_lev']:>6.2f}x | "
            f"{r['ret_2022']:>+6.1f}% | {r['ret_2026']:>+6.1f}%"
        )
    print("=" * 124)