"""
quant_research_v5.py  -  ehrliche Test- und Auto-Verbesserungs-Pipeline
========================================================================
Was das Skript anders macht als die Gemini-Backtests:

 1. Ausfuehrung: Signal am Close von Tag t -> Fill am OPEN von Tag t+1
    (so handelt dein Bot wirklich). Gemini hat v3 zum Close gerechnet.
 2. Zwei Universen: dein 17-Maerkte-Universum (mit Gewinner-Aktien von heute)
    gegen ein breites ETF-Universum. Der Unterschied zeigt dir den Hindsight-Bias.
 3. Walk-Forward: Parameter werden nur auf der VERGANGENHEIT gewaehlt und dann
    auf dem naechsten, ungesehenen Jahr getestet. Nur diese OOS-Zahlen zaehlen.
 4. Ehrliche Statistik: t-Wert mit Monats-Clustering (Trades am selben Tag sind
    nicht unabhaengig) + Block-Bootstrap fuer Rendite/Drawdown-Bandbreiten.
 5. Auto-Ablation: Zusatzmodule (Vola-Skalierung, Cash-Rendite, ETF-Short)
    werden nur uebernommen, wenn sie OOS klar und jahresweise stabil helfen.
 6. Ergebnis: best_config.json, die dein Bot einlesen kann.

Start:
    python quant_research_v5.py --selftest        # Logik-Tests auf Zufallsdaten
    python quant_research_v5.py --run             # echte Daten (yfinance), ~5-15 Min.
Optionen:  --years 11  --cash-yield 0.03  --lev 1.5
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from quant_core import (DEFAULT_CLUSTER_CAPS, UNIVERSE_ETF, UNIVERSE_GEMINI17,
                        Params, make_signals, features, prepare)


# --------------------------------------------------------------------------- #
# Simulations-Konfiguration
# --------------------------------------------------------------------------- #
@dataclass
class SimConfig:
    start_capital: float = 90_000.0
    max_lev: float = 1.0            # Overnight-Hebel fuer US-Werte (Krypto immer 1,0x)
    fill: str = "open"              # "open" = live-realistisch | "close" = Gemini-Annahme
    margin_rate: float = 0.065      # Zins auf geliehenes Geld (Annahme aus dem Chat, pruefen!)
    cash_yield: float = 0.0         # Zins auf freies Cash (z. B. SGOV/BIL) - Annahme
    short_borrow: float = 0.01      # Leihgebuehr Short p. a. (Annahme)
    extra_slip: float = 0.0         # zusaetzlicher Slippage je Seite
    cluster_caps: dict = field(default_factory=lambda: dict(DEFAULT_CLUSTER_CAPS))


# --------------------------------------------------------------------------- #
# Simulator (Tagesbasis, Portfolio mit gemeinsamem Cash-Pool)
# --------------------------------------------------------------------------- #
def simulate(prep: dict, universe: dict, p: Params, sc: SimConfig,
             start: str | None = None, end: str | None = None) -> dict:
    idx, arrays, scalar = prep["idx"], prep["arrays"], prep["scalar"]
    n = len(idx)
    i0 = 0 if start is None else int(idx.searchsorted(pd.Timestamp(start)))
    i1 = n if end is None else int(idx.searchsorted(pd.Timestamp(end)))

    cands = defaultdict(list)
    for sym, a in arrays.items():
        for st, s in a["sigs"].items():
            for i in np.nonzero(s["ent"] & a["valid"])[0]:
                if i0 <= i < i1:
                    cands[int(i)].append((float(s["score"][i]), sym, st, int(i)))

    mu = {}
    for sym, a in arrays.items():
        cv = a["C"][a["valid"]]
        mu[sym] = float(np.mean(np.diff(cv) / cv[:-1])) if len(cv) > 2 else 0.0

    cash = sc.start_capital
    pos: dict = {}
    pend_exit: set = set()
    pend_enter: list = []
    eq = sc.start_capital
    peak = eq
    dd_f = 1.0
    prev_dt = None
    interest = yld = 0.0
    last_px: dict = {}
    dates, eqs, held_flags, trades = [], [], [], []

    def fee_of(sym):
        return universe[sym]["fee"] + sc.extra_slip

    def exec_exit(key, px_raw, i):
        nonlocal cash
        po = pos.pop(key)
        fee = fee_of(po["sym"])
        if po["side"] == 1:
            px = px_raw * (1.0 - fee)
            pnl = po["units"] * (px - po["entry"])
        else:
            px = px_raw * (1.0 + fee)
            pnl = po["units"] * (po["entry"] - px)
        cash += po["budget"] + pnl
        bench = po["side"] * mu[po["sym"]] * max(1, po["days"]) * 100.0   # Drift, die man auch ohne Signal bekaeme
        trades.append((idx[i], pnl / po["budget"] * 100.0, po["sym"], key[1], po["side"], po["days"], bench, pnl, po["budget"]))

    def exec_enter(sym, st, px_raw, sig_i):
        nonlocal cash
        a, cfg = arrays[sym], universe[sym]
        s = a["sigs"][st]
        vol20 = float(a["VOL20"][sig_i])
        lev_mult = 1.0 if cfg["crypto"] else sc.max_lev
        w = min(p.max_pos * lev_mult, max(0.04, p.target_vol * lev_mult / vol20)) * dd_f
        target = eq * w
        used = sum(q["units"] * last_px.get(q["sym"], q["entry"]) for q in pos.values()
                   if universe[q["sym"]]["cluster"] == cfg["cluster"])
        cluster_free = max(0.0, eq * sc.cluster_caps.get(cfg["cluster"], 0.4) * lev_mult - used)
        if cfg["crypto"]:
            bp = max(0.0, cash * 0.99)
        else:
            gross = sum(q["units"] * last_px.get(q["sym"], q["entry"]) for q in pos.values())
            bp = max(0.0, eq * sc.max_lev * float(scalar[min(sig_i + 1, n - 1)]) * 0.99 - gross)
        budget = min(target, cluster_free, bp)
        if budget < 250.0:
            return
        fee = fee_of(sym)
        cat = min(p.stop_max, max(p.stop_min, vol20 * p.stop_vol_mult))
        if s["side"] == 1:
            entry = px_raw * (1.0 + fee)
            stop = entry * (1.0 - cat)
        else:
            entry = px_raw * (1.0 - fee)
            stop = entry * (1.0 + cat)
        cash -= budget
        pos[(sym, st)] = {"sym": sym, "side": s["side"], "entry": entry, "stop": stop,
                          "units": budget / entry, "budget": budget, "days": 0,
                          "max_hold": s["max_hold"]}

    for i in range(i0, i1):
        dt = idx[i]
        if prev_dt is not None:
            days = (dt - prev_dt).days
            if cash < 0.0:
                cost = -cash * sc.margin_rate / 360.0 * days
                cash -= cost
                interest += cost
            elif cash > 0.0 and sc.cash_yield > 0.0:
                gain = cash * sc.cash_yield / 360.0 * days
                cash += gain
                yld += gain
            short_notional = sum(q["budget"] for q in pos.values() if q["side"] == -1)
            if short_notional > 0.0:
                cost = short_notional * sc.short_borrow / 360.0 * days
                cash -= cost
                interest += cost
        prev_dt = dt

        # A) ausstehende Exits zum Open
        for key in list(pend_exit):
            if key in pos and arrays[key[0]]["valid"][i]:
                exec_exit(key, arrays[key[0]]["O"][i], i)
        pend_exit.clear()
        # B) ausstehende Entries zum Open
        if pend_enter:
            held = {k[0] for k in pos}
            for _, sym, st, sig_i in pend_enter:
                if len(pos) >= p.max_open:
                    break
                if sym in held or not arrays[sym]["valid"][i]:
                    continue
                exec_enter(sym, st, arrays[sym]["O"][i], sig_i)
                if (sym, st) in pos:
                    held.add(sym)
            pend_enter = []
        # C) Intraday-Katastrophen-Stop (mit Gap-Behandlung)
        for key in list(pos):
            po = pos[key]
            a = arrays[po["sym"]]
            if not a["valid"][i]:
                continue
            if po["side"] == 1 and a["L"][i] <= po["stop"]:
                exec_exit(key, min(a["O"][i], po["stop"]), i)
            elif po["side"] == -1 and a["H"][i] >= po["stop"]:
                exec_exit(key, max(a["O"][i], po["stop"]), i)
        # D) signalbasierte Exits (am Close erkannt)
        for key in list(pos):
            po = pos[key]
            a = arrays[po["sym"]]
            po["days"] += 1
            if a["sigs"][key[1]]["ex"][i] or po["days"] >= po["max_hold"]:
                if sc.fill == "open":
                    pend_exit.add(key)
                elif a["valid"][i]:
                    exec_exit(key, a["C"][i], i)
        # E) Mark-to-Market
        pv = 0.0
        for q in pos.values():
            a = arrays[q["sym"]]
            if a["valid"][i]:
                last_px[q["sym"]] = a["C"][i]
            px = last_px.get(q["sym"], q["entry"])
            pv += q["budget"] + q["side"] * q["units"] * (px - q["entry"])
        eq = cash + pv
        peak = max(peak, eq)
        dd_f = 0.5 if (eq / peak - 1.0) <= -p.dd_brake else 1.0
        dates.append(dt)
        eqs.append(eq)
        held_flags.append(len(pos) > 0)
        # F) neue Signale vom heutigen Close
        todays = sorted(cands.get(i, []), key=lambda x: x[0], reverse=True)
        if sc.fill == "open":
            pend_enter = todays if i < i1 - 1 else []
        else:
            held = {k[0] for k in pos}
            for _, sym, st, sig_i in todays:
                if len(pos) >= p.max_open:
                    break
                if sym in held:
                    continue
                exec_enter(sym, st, arrays[sym]["C"][i], sig_i)
                if (sym, st) in pos:
                    held.add(sym)

    eq_s = pd.Series(eqs, index=pd.DatetimeIndex(dates), name="equity")
    tdf = pd.DataFrame(trades, columns=["date", "ret_pct", "sym", "strat", "side", "days", "bench_pct", "pnl", "budget"])
    return {"eq": eq_s, "trades": tdf, "interest": interest, "cash_yield_sum": yld,
            "invested_share": float(np.mean(held_flags)) if held_flags else 0.0}


# --------------------------------------------------------------------------- #
# Kennzahlen & Statistik
# --------------------------------------------------------------------------- #
def daily_returns(eq: pd.Series, start_capital: float) -> pd.Series:
    r = eq.pct_change()
    r.iloc[0] = eq.iloc[0] / start_capital - 1.0
    return r


def metrics(eq: pd.Series, start_capital: float, trades: pd.DataFrame | None = None) -> dict:
    r = daily_returns(eq, start_capital)
    yrs = max(0.25, (eq.index[-1] - eq.index[0]).days / 365.25)
    end = float(eq.iloc[-1])
    cagr = (end / start_capital) ** (1.0 / yrs) - 1.0 if end > 0 else -1.0
    dd = float((eq / eq.cummax() - 1.0).min())
    sharpe = float(r.mean() / r.std() * math.sqrt(252.0)) if r.std() > 0 else 0.0
    ends = eq.groupby(eq.index.year).last()
    yearly = ends / ends.shift(1).fillna(start_capital) - 1.0
    out = {"end": end, "cagr": cagr, "dd": dd, "sharpe": sharpe,
           "calmar": cagr / abs(dd) if dd < 0 else 0.0, "yearly": yearly.to_dict()}
    if trades is not None and len(trades):
        out["n_trades"] = len(trades)
        out["tr_week"] = len(trades) / (yrs * 52.0)
        out["win"] = float((trades["ret_pct"] > 0).mean())
        out["t_naive"], out["t_cluster"], out["t_exz"] = t_stats(trades)
    else:
        out.update(n_trades=0, tr_week=0.0, win=0.0, t_naive=0.0, t_cluster=0.0, t_exz=0.0)
    return out


def _cluster_t(x: np.ndarray, months: np.ndarray) -> float:
    n = len(x)
    if n < 3:
        return 0.0
    m = x.mean()
    sums = pd.Series(x - m).groupby(months).sum()
    se = math.sqrt(float((sums ** 2).sum())) / n
    return float(m / se) if se > 0 else 0.0


def t_stats(trades: pd.DataFrame) -> tuple:
    """(t_naiv, t_cluster, t_exzess)
    t_naiv    : jeder Trade unabhaengig (so hat Gemini getestet) - ueberschaetzt.
    t_cluster : Trades eines Monats gelten als ein Cluster (Krisenwochen!).
    t_exzess  : wie t_cluster, aber nach Abzug der Marktdrift, die der Titel im
                gleichen Zeitraum ohnehin verdient haette. Das ist der EHRLICHE
                Wert fuer 'hat das Signal Timing-Kante?' - Long-Strategien
                haben im Bullenmarkt sonst automatisch positive t-Werte."""
    x = trades["ret_pct"].to_numpy(float)
    n = len(x)
    if n < 3 or x.std(ddof=1) == 0:
        return 0.0, 0.0, 0.0
    t_naive = x.mean() / (x.std(ddof=1) / math.sqrt(n))
    key = (trades["date"].dt.year * 100 + trades["date"].dt.month).to_numpy()
    ex = x - trades["bench_pct"].to_numpy(float)
    return float(t_naive), _cluster_t(x, key), _cluster_t(ex, key)


def block_bootstrap(ret: np.ndarray, block: int = 20, n_iter: int = 1000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    L = len(ret)
    nb = int(math.ceil(L / block))
    cagr, dd, sh = [], [], []
    for _ in range(n_iter):
        st = rng.integers(0, max(1, L - block + 1), nb)
        s = np.concatenate([ret[a:a + block] for a in st])[:L]
        e = np.cumprod(1.0 + s)
        cagr.append(e[-1] ** (252.0 / L) - 1.0)
        dd.append(float((e / np.maximum.accumulate(e) - 1.0).min()))
        sh.append(float(s.mean() / s.std() * math.sqrt(252.0)) if s.std() > 0 else 0.0)
    q = lambda v: [float(np.percentile(v, k)) for k in (5, 50, 95)]
    return {"cagr_5_50_95": q(cagr), "dd_5_50_95": q(dd), "sharpe_5_50_95": q(sh)}


# --------------------------------------------------------------------------- #
# Walk-Forward
# --------------------------------------------------------------------------- #
def make_grid(base: Params) -> list:
    out = []
    for rsi_e, stop_m, don in itertools.product([10.0, 15.0, 20.0], [3.0, 3.5, 4.5], [20, 55]):
        out.append(replace(base, rsi_entry=rsi_e, stop_vol_mult=stop_m, donch_in=don))
    if base.key() not in {g.key() for g in out}:
        out.append(base)
    return out


def walk_forward(data, universe, base: Params, sc: SimConfig, modules=(),
                 first_test_year: int | None = None, verbose: bool = True) -> dict:
    grid = make_grid(base)
    preps = {g.key(): prepare(data, universe, g, modules) for g in grid}
    idx = preps[base.key()]["idx"]
    last_year = int(idx[-1].year)
    first_test_year = first_test_year or (int(idx[0].year) + 4)   # 3 Jahre Training + Warm-up
    rets_oos, rets_base, folds = [], [], []
    for y in range(first_test_year, last_year + 1):
        tr_end, te_start, te_end = f"{y}-01-01", f"{y}-01-01", f"{y + 1}-01-01"
        best, best_score = base, -1e9
        for g in grid:
            r = simulate(preps[g.key()], universe, g, sc, None, tr_end)
            m = metrics(r["eq"], sc.start_capital, r["trades"])
            score = m["sharpe"] * min(1.0, m["n_trades"] / 60.0)
            if score > best_score:
                best, best_score = g, score
        rt = simulate(preps[best.key()], universe, best, sc, te_start, te_end)
        rb = simulate(preps[base.key()], universe, base, sc, te_start, te_end)
        if len(rt["eq"]) < 20:
            continue
        rets_oos.append(daily_returns(rt["eq"], sc.start_capital))
        rets_base.append(daily_returns(rb["eq"], sc.start_capital))
        fr = float(rets_oos[-1].add(1).prod() - 1.0)
        folds.append({"jahr": y, "rsi_entry": best.rsi_entry, "stop_mult": best.stop_vol_mult,
                      "donch_in": best.donch_in, "train_score": round(best_score, 2),
                      "oos_return": fr, "trades": len(rt["trades"])})
        if verbose:
            print(f"   Fold {y}: Parameter RSI<{best.rsi_entry:.0f} | Stop {best.stop_vol_mult} | "
                  f"Donchian {best.donch_in}  ->  OOS {fr * 100:+.1f} %  ({len(rt['trades'])} Trades)")
    if not rets_oos:
        return {"folds": [], "oos": None}
    ro, rb = pd.concat(rets_oos), pd.concat(rets_base)
    eq_o = (1.0 + ro).cumprod() * sc.start_capital
    eq_b = (1.0 + rb).cumprod() * sc.start_capital
    chosen = pd.DataFrame(folds)
    modal = base
    if len(chosen):
        mode = chosen[["rsi_entry", "stop_mult", "donch_in"]].mode().iloc[0]
        modal = replace(base, rsi_entry=float(mode["rsi_entry"]),
                        stop_vol_mult=float(mode["stop_mult"]), donch_in=int(mode["donch_in"]))
    return {"folds": folds, "oos": metrics(eq_o, sc.start_capital),
            "baseline_oos": metrics(eq_b, sc.start_capital),
            "oos_returns": ro.to_numpy(float), "modal_params": modal}


# --------------------------------------------------------------------------- #
# Daten
# --------------------------------------------------------------------------- #
def load_data(universe: dict, years: int = 11, cache_dir: str = "data_cache") -> dict:
    import yfinance as yf
    os.makedirs(cache_dir, exist_ok=True)
    out = {}
    for sym, cfg in universe.items():
        tk = cfg["yf"]
        path = os.path.join(cache_dir, f"{tk}.csv")
        df = None
        if os.path.exists(path) and (pd.Timestamp.now() - pd.Timestamp(os.path.getmtime(path), unit="s")).days < 1:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
        if df is None:
            df = yf.Ticker(tk).history(period=f"{years}y", interval="1d", auto_adjust=True)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df.index = df.index.normalize()
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df.to_csv(path)
        if len(df) > 260:
            out[sym] = df
        print(f"   {sym:<8} {len(df):>5} Tageskerzen")
    return out


def synthetic_data(universe: dict, years: int = 11, seed: int = 11,
                   drift_pa: float = 0.07, ar: float = 0.0) -> dict:
    """Zufallsmaerkte OHNE jede Struktur (Random Walk, gemeinsamer Marktfaktor).
    Dienen dem Null-Test: Auf solchen Daten darf die Pipeline KEINE Kante finden."""
    rng = np.random.default_rng(seed)
    n = int(years * 252)
    idx = pd.bdate_range("2015-12-01", periods=n)
    mkt = rng.normal(drift_pa / 252, 0.16 / math.sqrt(252), n)
    out = {}
    for sym, cfg in universe.items():
        crypto = cfg["crypto"]
        vol = 0.70 if crypto else rng.uniform(0.14, 0.40)
        beta = rng.uniform(0.4, 1.3)
        idio = math.sqrt(max(vol ** 2 - (beta * 0.16) ** 2, 0.02 ** 2)) / math.sqrt(252)
        r = beta * mkt + rng.normal(0, idio, n)
        if sym == "SPY":
            r = mkt.copy()
        if ar != 0.0:                       # Positiv-Kontrolle: negative Autokorrelation (Mean Reversion)
            for t in range(1, n):
                r[t] += ar * r[t - 1]
        close = 100.0 * np.exp(np.cumsum(r))
        gap = rng.normal(0, 0.25 * vol / math.sqrt(252), n)
        opn = np.r_[close[0], close[:-1]] * np.exp(gap)
        hi = np.maximum(opn, close) * (1.0 + np.abs(rng.normal(0, 0.004, n)))
        lo = np.minimum(opn, close) * (1.0 - np.abs(rng.normal(0, 0.004, n)))
        out[sym] = pd.DataFrame({"Open": opn, "High": hi, "Low": lo, "Close": close,
                                 "Volume": 1e6}, index=idx)
    return out


# --------------------------------------------------------------------------- #
# Ausgabe-Helfer
# --------------------------------------------------------------------------- #
def fmt_row(name: str, m: dict, extra: str = "") -> str:
    return (f"{name:<44} | {m['end']:>11,.0f} $ | {m['cagr'] * 100:>+6.1f}% | {m['dd'] * 100:>+6.1f}% | "
            f"{m['sharpe']:>5.2f} | {m['calmar']:>5.2f} | {m['tr_week']:>4.1f} | "
            f"{m['t_naive']:>4.1f}/{m['t_cluster']:>4.1f}/{m['t_exz']:<4.1f}{extra}")


HEADER = (f"{'Variante':<44} | {'Endkapital':>13} | {'CAGR':>7} | {'MaxDD':>7} | {'Shrp':>5} | "
          f"{'Calm':>5} | {'Tr/W':>4} | t naiv/clu/EXZESS")


def run_one(data, universe, p, sc, modules=(), start=None, end=None):
    prep = prepare(data, universe, p, modules)
    r = simulate(prep, universe, p, sc, start, end)
    r["m"] = metrics(r["eq"], sc.start_capital, r["trades"])
    return r


# --------------------------------------------------------------------------- #
# Selbsttest
# --------------------------------------------------------------------------- #
def selftest() -> None:
    print("=" * 100)
    print("SELBSTTEST (synthetische Zufallsdaten - es duerfen KEINE echten Kanten auftauchen)")
    print("=" * 100)
    uni = UNIVERSE_ETF
    data = synthetic_data(uni, years=11, seed=11)
    p = Params()

    # 1) Look-ahead-Test: Zukunft veraendern darf vergangene Signale NICHT aendern
    df = data["SPY"]
    cut = 1800
    df2 = df.copy()
    rng = np.random.default_rng(3)
    for col in ["Open", "High", "Low", "Close"]:
        df2.iloc[cut:, df2.columns.get_loc(col)] = df2[col].iloc[cut:].to_numpy() * rng.uniform(0.7, 1.3, len(df2) - cut)
    spy_bear = df["Close"] < df["Close"].rolling(200).mean()
    spy_bear2 = df2["Close"] < df2["Close"].rolling(200).mean()
    f1, f2 = features(df, p), features(df2, p)
    ok = True
    for st in ["RSI2_LONG", "TREND_LONG", "TOM", "TSMOM_SHORT"]:
        s1 = make_signals(df, f1, st, p, spy_bear)
        s2 = make_signals(df2, f2, st, p, spy_bear2)
        for k in ("ent", "ex", "score"):
            same = np.allclose(s1[k][:cut], s2[k][:cut], equal_nan=True)
            ok &= bool(same)
            if not same:
                print(f"   LEAK in {st}/{k}!")
    print(f"1) Look-ahead-Test (Signale unveraendert, wenn die Zukunft manipuliert wird): "
          f"{'BESTANDEN' if ok else 'DURCHGEFALLEN'}")

    # 2) Buchhaltungs-Test: ohne Signale bleibt das Kapital konstant
    p0 = replace(p, rsi_entry=-1.0, donch_in=100000)
    uni_cash = {k: dict(v, strats=["RSI2_LONG"]) for k, v in uni.items()}
    r = run_one(data, uni_cash, p0, SimConfig())
    print(f"2) Buchhaltungs-Test (keine Signale -> Kapital konstant): "
          f"{'BESTANDEN' if abs(r['eq'].iloc[-1] - 90_000.0) < 1e-6 else 'DURCHGEFALLEN'}")

    # 3) Null-Test: Random Walk -> der EXZESS-t-Wert muss ~0 sein, auch wenn der
    #    rohe t-Wert wegen der Marktdrift (7 % p.a.) "signifikant" aussieht.
    print("\n3) Null-Test auf Zufallsmaerkten (Random Walk, 5 Seeds, ETF-Universum, Fill = Open):")
    print(HEADER)
    for drift in (0.07, 0.0):
        ex_ts, raw_ts = [], []
        for seed in range(21, 26):
            d = synthetic_data(uni, 11, seed, drift_pa=drift)
            m = run_one(d, uni, p, SimConfig(fill="open"))["m"]
            ex_ts.append(m["t_exz"])
            raw_ts.append(m["t_cluster"])
            print(fmt_row(f"Drift {drift * 100:.0f} % p.a. | Seed {seed}", m))
        print(f"   -> Drift {drift * 100:.0f} %: Mittel t_cluster (roh) {np.mean(raw_ts):+.2f} | "
              f"Mittel t_EXZESS {np.mean(ex_ts):+.2f}   (Erwartung Exzess ~0)")
        if abs(np.mean(ex_ts)) > 2.0:
            print("   !!! Exzess-t auf Zufallsdaten auffaellig - Simulator pruefen")

    # 4) Positiv-Kontrolle: echte Mean-Reversion eingebaut -> Pipeline MUSS Kante finden
    print("\n4) Positiv-Kontrolle (Daten MIT eingebauter Mean-Reversion, AR(1) = -0.25, Drift 0 %):")
    print(HEADER)
    dpos = synthetic_data(uni, 11, 5, drift_pa=0.0, ar=-0.25)
    rpos = run_one(dpos, uni, p, SimConfig(fill="open"))
    print(fmt_row("RSI2/Trend auf Mean-Reversion-Daten", rpos["m"]))
    tr = rpos["trades"]
    for st in ("RSI2_LONG", "TREND_LONG"):
        sub = tr[tr["strat"] == st]
        if len(sub) > 5:
            _, tc, te = t_stats(sub)
            print(f"   {st:<11}: {len(sub):>4} Trades | t_cluster {tc:+.1f} | t_EXZESS {te:+.1f}")
    print("   -> RSI2_LONG muss hier deutlich positiv sein, sonst erkennt der Detektor echte Kanten nicht.")

    # 5) Walk-Forward und Bootstrap laufen durch
    print("\n5) Walk-Forward-Durchlauf (Zufallsdaten):")
    wf = walk_forward(data, uni, p, SimConfig(), verbose=False)
    if wf["oos"]:
        print(f"   OOS: CAGR {wf['oos']['cagr'] * 100:+.1f} % | Sharpe {wf['oos']['sharpe']:.2f} | "
              f"MaxDD {wf['oos']['dd'] * 100:.1f} % | {len(wf['folds'])} Folds")
        bs = block_bootstrap(wf["oos_returns"], n_iter=200)
        print(f"   Bootstrap-Sharpe 5/50/95 %: {[round(x, 2) for x in bs['sharpe_5_50_95']]}")
    print("\nSelbsttest fertig. Auf echten Daten: python quant_research_v5.py --run")


# --------------------------------------------------------------------------- #
# Hauptlauf auf echten Daten
# --------------------------------------------------------------------------- #
def accept_rule(base_m: dict, var_m: dict) -> tuple:
    d_sh = var_m["sharpe"] - base_m["sharpe"]
    d_ca = var_m["calmar"] - base_m["calmar"]
    yrs = [y for y in base_m["yearly"] if y in var_m["yearly"]]
    better = sum(var_m["yearly"][y] >= base_m["yearly"][y] for y in yrs)
    need = math.ceil(0.6 * len(yrs))
    ok = d_sh >= 0.05 and d_ca >= 0.05 and better >= need
    return ok, d_sh, d_ca, better, len(yrs)


def main_run(args) -> None:
    all_u = {**UNIVERSE_GEMINI17, **UNIVERSE_ETF}
    print("Lade Daten ...")
    data = load_data(all_u, years=args.years)
    p = Params()
    base_sc = SimConfig(max_lev=1.0, fill="open", cash_yield=0.0)

    print("\n" + "=" * 118)
    print("1) PHASE: WIE VIEL VOM GEMINI-ERGEBNIS IST ILLUSION?  (Hebel 1,0x, ohne Cash-Zins)")
    print("=" * 118)
    print(HEADER)
    rows = [("A) Gemini-17 | Fill = Close (wie Gemini)", UNIVERSE_GEMINI17, replace(base_sc, fill="close")),
            ("B) Gemini-17 | Fill = naechster Open (live-real)", UNIVERSE_GEMINI17, base_sc),
            ("C) ETF-Universum | Fill = naechster Open", UNIVERSE_ETF, base_sc),
            ("D) Gemini-17 | Open | doppelte Kosten", UNIVERSE_GEMINI17, replace(base_sc, extra_slip=0.0005))]
    res = {}
    for name, uni, sc in rows:
        r = run_one(data, uni, p, sc)
        res[name[0]] = r
        print(fmt_row(name, r["m"]))
    print("   -> A minus B = Fehler durch Close-Ausfuehrung | B minus C = Hindsight-/Survivorship-Anteil")

    print("\n" + "=" * 118)
    print("2) PHASE: WALK-FORWARD (Parameter nur aus der Vergangenheit, Test auf ungesehenem Jahr)")
    print("=" * 118)
    summary = {}
    for label, uni in (("ETF-Universum", UNIVERSE_ETF), ("Gemini-17", UNIVERSE_GEMINI17)):
        print(f" {label}:")
        wf = walk_forward(data, uni, p, base_sc)
        summary[label] = wf
        if wf["oos"]:
            o, b = wf["oos"], wf["baseline_oos"]
            print(f"   OOS (optimiert): CAGR {o['cagr'] * 100:+.1f} % | Sharpe {o['sharpe']:.2f} | "
                  f"MaxDD {o['dd'] * 100:.1f} % | Calmar {o['calmar']:.2f}")
            print(f"   OOS (feste Standardparameter): CAGR {b['cagr'] * 100:+.1f} % | Sharpe {b['sharpe']:.2f} | "
                  f"MaxDD {b['dd'] * 100:.1f} %")

    wf = summary["ETF-Universum"]
    verdict, bs = "KEIN OOS-ERGEBNIS", None
    if wf["oos"]:
        bs = block_bootstrap(wf["oos_returns"])
        print("\n   Block-Bootstrap der OOS-Tagesrenditen (5% / 50% / 95%):")
        print(f"     CAGR   : {[round(x * 100, 1) for x in bs['cagr_5_50_95']]} %")
        print(f"     MaxDD  : {[round(x * 100, 1) for x in bs['dd_5_50_95']]} %")
        print(f"     Sharpe : {[round(x, 2) for x in bs['sharpe_5_50_95']]}")
        o = wf["oos"]
        if o["calmar"] >= 0.5 and bs["sharpe_5_50_95"][0] > 0.0:
            verdict = "GO FUER PAPER-TRADING (live erst nach 3+ Monaten Paper-Bestaetigung)"
        elif o["cagr"] > 0:
            verdict = "GRENZFALL - nur Paper-Trading, keine Hebel-Erhoehung"
        else:
            verdict = "NO-GO - Strategie zeigt OOS keine belastbare Kante"
        print(f"\n   URTEIL (Regel: OOS-Calmar >= 0.5 UND Bootstrap-Sharpe(5%) > 0): {verdict}")

    print("\n" + "=" * 118)
    print("3) PHASE: AUTO-ABLATION (nur OOS-Zeitraum, feste Parameter - Module muessen sich verdienen)")
    print("=" * 118)
    print(HEADER)
    oos_start = f"{wf['folds'][0]['jahr']}-01-01" if wf["folds"] else None
    base = run_one(data, UNIVERSE_ETF, p, base_sc, start=oos_start)
    print(fmt_row("Basis (ETF, 1,0x)", base["m"]))
    accepted = []
    variants = [
        ("+ Vola-Skalierung (1,5x Hebel-Deckel)", replace(p, vol_scaling=True), replace(base_sc, max_lev=1.5), ()),
        ("1,5x Hebel OHNE Vola-Skalierung", p, replace(base_sc, max_lev=1.5), ()),
        (f"+ Cash-Rendite {args.cash_yield * 100:.1f} % (SGOV/BIL)", p, replace(base_sc, cash_yield=args.cash_yield), ()),
        ("+ TSMOM-Short auf ETFs (Baerenregime)", p, base_sc, ("TSMOM_SHORT",)),
    ]
    for name, pp, sc, mods in variants:
        r = run_one(data, UNIVERSE_ETF, pp, sc, modules=mods, start=oos_start)
        ok, d_sh, d_ca, bet, ny = accept_rule(base["m"], r["m"])
        if name.startswith("+ Cash"):
            # Mechanischer Effekt (Zins auf Leerlauf-Cash), keine Strategie-Kante:
            # empfehlen, wenn in >= 60 % der Jahre besser. Zinssatz selbst pruefen!
            ok = bet >= math.ceil(0.6 * ny)
            tag = "OPERATIV EMPFOHLEN (Zinssatz pruefen)" if ok else "verwerfen"
        else:
            tag = "UEBERNEHMEN" if ok else "verwerfen"
        print(fmt_row(name, r["m"], f"  -> {tag} "
                                    f"(dSharpe {d_sh:+.2f}, dCalmar {d_ca:+.2f}, bessere Jahre {bet}/{ny})"))
        if ok:
            accepted.append(name)

    modal = wf["modal_params"] if wf.get("modal_params") else p
    cfg = {
        "erstellt": str(pd.Timestamp.now().date()),
        "urteil": verdict,
        "params": {k: v for k, v in modal.__dict__.items()},
        "uebernommene_module": accepted,
        "universum": "UNIVERSE_ETF",
        "annahmen": {"fill": "naechster Open", "margin_rate": 0.065,
                     "cash_yield_simuliert": args.cash_yield},
        "oos_kennzahlen": ({k: wf["oos"][k] for k in ("cagr", "dd", "sharpe", "calmar")} if wf["oos"] else None),
        "bootstrap": bs,
        "hinweis": "Nur Paper-Trading. Parameter stammen aus Walk-Forward (haeufigster Fold-Wert).",
    }
    with open("best_config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False, default=float)
    print("\nbest_config.json geschrieben.  Bitte die Tabellen (nicht nur das Urteil) lesen!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--years", type=int, default=11)
    ap.add_argument("--cash-yield", type=float, default=0.03, dest="cash_yield")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.run:
        main_run(a)
    else:
        ap.print_help()
