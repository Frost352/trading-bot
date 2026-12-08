"""
quant_final_v8.py  -  Finale Konfiguration fuer die Paper-Phase + Benchmark + Tagessignale
==========================================================================================
Entscheidungen (aus v6/v7-Ergebnissen auf echten Daten):
  * feste Standardparameter (Walk-Forward-Auswahl bringt keinen Vorteil)
  * TOM auf Krypto gestrichen (5-Huerden-Test: letzte 5 Jahre negativ; im Portfolio 3 Jahre
    in Folge Verlust; Entfernen-Test: neutral -> Komplexitaet sparen)
  * Krypto-Trend, Aktien/ETF-Trend und RSI2-Dips bleiben (Entfernen-Test: BEHALTEN)
  * Cash-Rendite-Annahme 3 % (Zinssatz selbst pruefen!)
Ausgabe: Benchmark-Vergleich, Ergebnis ohne Krypto-Boomjahr 2021, Tagessignale, paper_config.json

Start:  python quant_final_v8.py --selftest | python quant_final_v8.py --run
"""
from __future__ import annotations
import argparse, json, math
from dataclasses import replace
import numpy as np
import pandas as pd
from quant_core import UNIVERSE_ETF, Params, latest_actions
from quant_research_v5 import HEADER, SimConfig, fmt_row, load_data, metrics, run_one
from quant_research_v6 import synthetic_data
from quant_research_v7 import variant

KILL_DD = -0.215          # 1,5 x Backtest-MaxDD aus v7 (bei neuem Lauf anpassen)


def bh_metrics(close: pd.Series, start: str) -> dict:
    c = close[close.index >= pd.Timestamp(start)].dropna()
    r = c.pct_change().dropna()
    yrs = (c.index[-1] - c.index[0]).days / 365.25
    return {"cagr": (c.iloc[-1] / c.iloc[0]) ** (1 / yrs) - 1,
            "dd": float((c / c.cummax() - 1).min()),
            "sharpe": float(r.mean() / r.std() * math.sqrt(252)) if r.std() > 0 else 0.0,
            "yearly": (c.groupby(c.index.year).last() / c.groupby(c.index.year).last().shift(1)
                       .fillna(c.iloc[0]) - 1).to_dict()}


def report(data: dict, args) -> dict:
    p = Params()
    uni = variant(UNIVERSE_ETF, drop_tom_crypto=True)
    sc = SimConfig(max_lev=1.0, fill="open", cash_yield=args.cash_yield)
    start = f"{int(data['SPY'].index[0].year) + 4}-01-01"
    res = run_one(data, uni, p, sc, start=start)
    m = res["m"]

    print("=" * 118); print(f"1) FINALE KONFIGURATION vs. BENCHMARKS (ab {start}, Fill am Open)"); print("=" * 118)
    print(HEADER); print(fmt_row("Bot final (ohne TOM-Krypto, 1,0x)", m))
    print(f"\n   {'Benchmark (Buy & Hold)':<28}{'CAGR':>8}{'MaxDD':>9}{'Sharpe':>8}")
    bms = {}
    for sym in ("SPY", "QQQ", "BTC/USD"):
        if sym in data:
            b = bh_metrics(data[sym]["Close"], start); bms[sym] = b
            print(f"   {sym:<28}{b['cagr'] * 100:>+7.1f}%{b['dd'] * 100:>+8.1f}%{b['sharpe']:>8.2f}")
    print(f"   {'Bot final':<28}{m['cagr'] * 100:>+7.1f}%{m['dd'] * 100:>+8.1f}%{m['sharpe']:>8.2f}")
    if "SPY" in bms:
        print(f"\n   Jahr    Bot      SPY     Differenz")
        for y, v in m["yearly"].items():
            s = bms["SPY"]["yearly"].get(y, float("nan"))
            print(f"   {y}  {v * 100:>+6.1f}%  {s * 100:>+6.1f}%  {(v - s) * 100:>+7.1f} Pkt")

    r = res["eq"].pct_change().dropna()
    r_ex = r[r.index.year != 2021]
    cg = lambda x: (1 + x).prod() ** (252 / len(x)) - 1
    sh = lambda x: x.mean() / x.std() * math.sqrt(252)
    print("\n" + "=" * 118); print("2) OHNE DAS KRYPTO-BOOMJAHR 2021 (Tagesrenditen von 2021 entfernt) - realistischer Normalfall?"); print("=" * 118)
    print(f"   mit 2021: CAGR {cg(r) * 100:+.1f} %, Sharpe {sh(r):.2f}   |   ohne 2021: CAGR {cg(r_ex) * 100:+.1f} %, Sharpe {sh(r_ex):.2f}")
    if "SPY" in data:
        rs = data["SPY"]["Close"][data["SPY"].index >= pd.Timestamp(start)].pct_change().dropna()
        rs_ex = rs[rs.index.year != 2021]
        print(f"   SPY ohne 2021: CAGR {cg(rs_ex) * 100:+.1f} %, Sharpe {sh(rs_ex):.2f}")

    print("\n" + "=" * 118); print("3) TAGESSIGNALE (letzte abgeschlossene Kerze) - Abgleich mit deinem Paper-Bot"); print("=" * 118)
    act = latest_actions(data, uni, p, modules=set(), held={})
    print(f"   Stand: {act['asof'].date()}   Marktskalar: {act['scalar']:.2f}")
    if act["entries"]:
        for sc_, sym, st, side in act["entries"]:
            print(f"   KAUF-KANDIDAT  {sym:<8} {st:<11} Score {sc_:.1f}  -> Ausfuehrung zum naechsten Open")
    else:
        print("   Keine Einstiegssignale -> Bot bleibt in Cash (kein Fehler!).")
    spy = data["SPY"]["Close"]; print(f"   Kontext: SPY {'UNTER' if spy.iloc[-1] < spy.rolling(200).mean().iloc[-1] else 'ueber'} SMA200")

    cfg = {"erstellt": str(pd.Timestamp.now().date()), "status": "NUR PAPER-TRADING",
           "params": p.__dict__, "universum": {k: v["strats"] for k, v in uni.items()},
           "cash_yield_annahme": args.cash_yield, "kill_switch_drawdown": KILL_DD,
           "paper_abnahme": {"min_monate": 3, "min_trades": 40,
                             "trades_pro_woche_erwartet": m["tr_week"],
                             "fill_abweichung_max_pct": 0.1},
           "backtest": {k: m[k] for k in ("cagr", "dd", "sharpe", "calmar")}}
    with open("paper_config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False, default=float)
    print("\npaper_config.json geschrieben.")
    return cfg


def selftest() -> None:
    d = synthetic_data(UNIVERSE_ETF, 11, 5, drift_pa=0.06)
    class A: cash_yield = 0.03
    cfg = report(d, A)
    ok = "TOM" not in sum(([s for s in v if s == "TOM"] for v in cfg["universum"].values()), [])
    print("\nSelbsttest: TOM aus Universum entfernt:", "OK" if ok else "FEHLER")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--years", type=int, default=11); ap.add_argument("--cash-yield", type=float, default=0.03, dest="cash_yield")
    a = ap.parse_args()
    if a.selftest: selftest()
    elif a.run: report(load_data(UNIVERSE_ETF, years=a.years), a)
    else: ap.print_help()
