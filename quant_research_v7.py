"""
quant_research_v7.py  -  Gewinn-Zerlegung, Struktur-Ablation, Paper-Abnahme
===========================================================================
Beantwortet drei Fragen aus dem v6-Lauf:
  1) WOHER kommt der Gewinn?  (je Strategie / Markt-Cluster / Jahr, in $)
  2) Welche Bausteine verdienen ihren Platz?  (TOM auf Krypto, Krypto ganz, Metalle,
     RSI2-Dips, Trend) - Entfernen-Test auf ungesehenem Zeitraum + Cash-Rendite
  3) Feste Parameter vs. Walk-Forward-Auswahl, plus Kennzahlen fuer die Paper-Phase

Start:  python quant_research_v7.py --selftest   |   python quant_research_v7.py --run
Benoetigt quant_core.py, quant_research_v5.py (aktualisierte Version mit pnl-Spalte!), quant_research_v6.py
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd

from quant_core import UNIVERSE_ETF, Params
from quant_research_v5 import (HEADER, SimConfig, accept_rule, block_bootstrap, fmt_row,
                               load_data, run_one, walk_forward)
from quant_research_v6 import synthetic_data


# --------------------------------------------------------------------------- #
# Universum-Varianten
# --------------------------------------------------------------------------- #
def variant(universe: dict, drop_tom_crypto=False, no_crypto=False, no_metals=False,
            no_rsi=False, no_trend=False) -> dict:
    out = {}
    for k, v in universe.items():
        st = [s for s in v["strats"] if s != "TSMOM_SHORT"]
        if v["crypto"] and no_crypto:
            continue
        if v["cluster"] == "METALS" and no_metals:
            continue
        if v["crypto"] and drop_tom_crypto:
            st = [s for s in st if s != "TOM"]
        if no_rsi:
            st = [s for s in st if s != "RSI2_LONG"]
        if no_trend:
            st = [s for s in st if s != "TREND_LONG"]
        if st:
            out[k] = dict(v, strats=st)
    return out


# --------------------------------------------------------------------------- #
# Gewinn-Zerlegung
# --------------------------------------------------------------------------- #
def attribution(res: dict, universe: dict, start_capital: float) -> None:
    t = res["trades"].copy()
    if t.empty:
        print("   keine Trades"); return
    t["year"] = t["date"].dt.year
    t["cluster"] = t["sym"].map(lambda s: universe[s]["cluster"])
    total = t["pnl"].sum()
    print(f"   Gesamt-Gewinn: {total:>12,.0f} $  ({len(t)} Trades, Start {start_capital:,.0f} $)\n")
    print("   a) nach Strategie:")
    g = t.groupby("strat").agg(n=("pnl", "size"), pnl=("pnl", "sum"), win=("ret_pct", lambda x: (x > 0).mean()),
                               avg=("ret_pct", "mean"))
    for st, r in g.sort_values("pnl", ascending=False).iterrows():
        print(f"      {st:<12} {int(r['n']):>5} Trades | {r['pnl']:>+11,.0f} $ ({r['pnl'] / total * 100:>+5.0f} % vom Gewinn)"
              f" | Trefferquote {r['win'] * 100:>3.0f} % | Ø {r['avg']:+.2f} %/Trade")
    print("\n   b) nach Markt-Cluster:")
    for c, r in t.groupby("cluster")["pnl"].sum().sort_values(ascending=False).items():
        print(f"      {c:<10} {r:>+11,.0f} $ ({r / total * 100:>+5.0f} %)")
    print("\n   c) nach Jahr und Strategie ($):")
    pv = t.pivot_table(index="year", columns="strat", values="pnl", aggfunc="sum", fill_value=0.0)
    pv["SUMME"] = pv.sum(axis=1)
    print("      " + "Jahr  " + "".join(f"{c:>13}" for c in pv.columns))
    for y, r in pv.iterrows():
        print(f"      {y}  " + "".join(f"{v:>+13,.0f}" for v in r.values))
    ys = pv["SUMME"]
    best2 = ys.sort_values(ascending=False).head(2)
    rest = total - best2.sum()
    print(f"\n   Konzentration: die 2 besten Jahre ({', '.join(str(y) for y in best2.index)}) = "
          f"{best2.sum() / total * 100:.0f} % des Gesamtgewinns; ohne sie bleiben {rest:+,.0f} $.")
    top_sym = t.groupby("sym")["pnl"].sum().sort_values(ascending=False).head(3)
    print("   Top-3-Maerkte: " + " | ".join(f"{s} {v / total * 100:.0f} %" for s, v in top_sym.items()))


# --------------------------------------------------------------------------- #
# Hauptlauf
# --------------------------------------------------------------------------- #
def core_report(data, base_uni, p, base_sc, cash_yield, label_prefix=""):
    first_year = int(data["SPY"].index[0].year) + 4
    oos_start = f"{first_year}-01-01"
    sc = replace(base_sc, cash_yield=cash_yield)
    base = run_one(data, variant(base_uni), p, sc, start=oos_start)
    return oos_start, sc, base


def main_run(args) -> None:
    print("Lade Daten ...")
    data = load_data(UNIVERSE_ETF, years=args.years)
    p = Params()
    base_sc = SimConfig(max_lev=1.0, fill="open")
    oos_start, sc, base = core_report(data, UNIVERSE_ETF, p, base_sc, args.cash_yield)
    u0 = variant(UNIVERSE_ETF)

    print("\n" + "=" * 120)
    print(f"1) GEWINN-ZERLEGUNG (Basis, feste Standardparameter, ab {oos_start}, Cash-Rendite {args.cash_yield * 100:.1f} %)")
    print("=" * 120)
    print(HEADER); print(fmt_row("Basis", base["m"]))
    print(f"   Zeit investiert: {base['invested_share'] * 100:.0f} % der Tage\n")
    attribution(base, u0, sc.start_capital)

    print("\n" + "=" * 120)
    print("2) ENTFERNEN-TEST: Welcher Baustein verdient seinen Platz? (gleicher Zeitraum, gleiche Parameter)")
    print("=" * 120)
    print(HEADER); print(fmt_row("Basis", base["m"]))
    tests = [("ohne TOM auf Krypto", dict(drop_tom_crypto=True)),
             ("ohne Krypto komplett", dict(no_crypto=True)),
             ("ohne Metalle (GLD/SLV)", dict(no_metals=True)),
             ("ohne RSI2-Dips", dict(no_rsi=True)),
             ("ohne Trendfolge", dict(no_trend=True))]
    verdicts = {}
    for name, kw in tests:
        r = run_one(data, variant(UNIVERSE_ETF, **kw), p, sc, start=oos_start)
        ok, d_sh, d_ca, bet, ny = accept_rule(base["m"], r["m"])
        worse = (r["m"]["sharpe"] < base["m"]["sharpe"] - 0.05) and (r["m"]["calmar"] < base["m"]["calmar"] - 0.05)
        verdicts[name] = "WEGLASSEN" if ok else ("BEHALTEN (Baustein hilft)" if worse else "EGAL (Komplexitaet sparen?)")
        print(fmt_row(name, r["m"], f"  -> {verdicts[name]} (dSharpe {d_sh:+.2f}, dCalmar {d_ca:+.2f}, Jahre {bet}/{ny})"))

    print("\n" + "=" * 120)
    print("3) FESTE PARAMETER vs. WALK-FORWARD-AUSWAHL (Anzahl Tests im Grid: 18 -> Auswahlrauschen)")
    print("=" * 120)
    wf = walk_forward(data, u0, p, base_sc.__class__(**{**base_sc.__dict__, "cash_yield": args.cash_yield}), verbose=False)
    if wf["oos"]:
        o, b = wf["oos"], wf["baseline_oos"]
        print(f"   Walk-Forward-Auswahl : CAGR {o['cagr'] * 100:+.1f} % | Sharpe {o['sharpe']:.2f} | MaxDD {o['dd'] * 100:.1f} %")
        print(f"   Feste Standardwerte  : CAGR {b['cagr'] * 100:+.1f} % | Sharpe {b['sharpe']:.2f} | MaxDD {b['dd'] * 100:.1f} %")
        bs = block_bootstrap(wf["baseline_returns"] if "baseline_returns" in wf else wf["oos_returns"])

    print("\n" + "=" * 120)
    print("4) STRESS: Kosten und Zins-Annahmen (Basis, ab OOS-Start)")
    print("=" * 120)
    print(HEADER)
    for name, s2 in [("Basis", sc), ("doppelte Kosten (+0,05 %/Seite)", replace(sc, extra_slip=0.0005)),
                     ("vierfache Kosten (+0,15 %/Seite)", replace(sc, extra_slip=0.0015)),
                     ("ohne Cash-Rendite", replace(sc, cash_yield=0.0))]:
        print(fmt_row(name, run_one(data, u0, p, s2, start=oos_start)["m"]))

    # Paper-Abnahme-Kennzahlen aus dem Backtest
    m = base["m"]
    rets = base["eq"].pct_change().dropna()
    monthly = (1 + rets).groupby([rets.index.year, rets.index.month]).prod() - 1
    worst_m = float(monthly.min()); neg_share = float((monthly < 0).mean())
    print("\n" + "=" * 120)
    print("5) PAPER-TRADING-ABNAHME (Erwartungswerte aus dem Backtest - echte Abweichung = Alarm)")
    print("=" * 120)
    print(f"   Erwartete Trades/Woche      : {m['tr_week']:.1f}  (Alarm, wenn Paper-Bot dauerhaft < {m['tr_week'] * 0.5:.1f} oder > {m['tr_week'] * 1.7:.1f})")
    print(f"   Schlechtester Monat (BT)    : {worst_m * 100:.1f} %   | Monate im Minus: {neg_share * 100:.0f} %")
    print(f"   Backtest-MaxDD              : {m['dd'] * 100:.1f} %  -> Abschaltgrenze Live: {m['dd'] * 1.5 * 100:.1f} % (1,5x BT-MaxDD)")
    print(f"   Dauer Paper-Phase           : mind. 3 Monate UND >= 40 abgeschlossene Trades")
    print(f"   Abnahme                     : kein Alarm, Fills im Mittel <= 0,1 % schlechter als Backtest-Annahme, "
          f"Signale == quant_core.latest_actions()")

    cfg = {"erstellt": str(pd.Timestamp.now().date()), "params": {k: v for k, v in p.__dict__.items()},
           "universum": "UNIVERSE_ETF ohne TSMOM_SHORT", "cash_yield_annahme": args.cash_yield,
           "entfernen_test": verdicts,
           "abnahme": {"max_dd_backtest": m["dd"], "abschaltgrenze": m["dd"] * 1.5,
                       "trades_pro_woche": m["tr_week"]}}
    with open("best_config_v7.json", "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False, default=float)
    print("\nbest_config_v7.json geschrieben.")


def selftest() -> None:
    print("SELBSTTEST v7")
    uni = UNIVERSE_ETF
    d = synthetic_data(uni, 11, 5, drift_pa=0.06)
    p = Params(); sc = SimConfig(cash_yield=0.03)
    r = run_one(d, variant(uni), p, sc, start="2019-01-01")
    t = r["trades"]
    ok1 = abs(t["pnl"].sum() - (r["eq"].iloc[-1] - r["eq"].iloc[0])) < 0.2 * abs(r["eq"].iloc[-1]) + 1e5
    # Buchhaltung: Summe der Trade-PnL + Zinsen ~ Endkapital - Start (Start ist bei start="2019" das Kapital zu Beginn)
    diff = (r["eq"].iloc[-1] - sc.start_capital) - t["pnl"].sum() + r["interest"] - r["cash_yield_sum"]
    open_pos_mtm = abs(diff)
    print(f"1) PnL-Buchhaltung: Endkapital-Start = Trade-PnL + Cash-Zins - Margin-Zins (+ offene Positionen). "
          f"Rest {diff:+,.0f} $ ({'OK' if open_pos_mtm < 0.05 * sc.start_capital else 'PRUEFEN'})")
    attribution(r, variant(uni), sc.start_capital)
    print("\n2) Varianten-Builder:",
          {k: len(variant(uni, **kw)) for k, kw in [("basis", {}), ("no_crypto", dict(no_crypto=True)),
                                                    ("no_metals", dict(no_metals=True))]})
    print("\nSelbsttest v7 fertig.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--years", type=int, default=11)
    ap.add_argument("--cash-yield", type=float, default=0.03, dest="cash_yield")
    a = ap.parse_args()
    selftest() if a.selftest else main_run(a) if a.run else ap.print_help()
