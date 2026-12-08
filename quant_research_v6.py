"""
quant_research_v6.py  -  v5 + Wissen aus deinen YouTube-Videos
==============================================================
Baut auf quant_research_v5.py auf (gleicher Simulator, gleiche ehrliche Statistik)
und uebersetzt die Video-Regeln aus dem Chat in TESTBARE Module. Nichts wird
geglaubt - jedes Modul muss sich verdienen:

  Video-Idee (Quelle)                          -> Modul / Test
  ------------------------------------------------------------------------------
  Turn-of-the-Month auf Indizes (Seiler)       -> TOM_EQ        (SPY/QQQ/IWM)
  Jahresend-Rally 15.12.-5.1. (Seiler)         -> YEAREND       (SPY/QQQ/IWM)
  Friday Gold Rush (Seiler)                    -> FRI_GOLD      (GLD/SLV)
  Balance vs. Impuls, PbD (Vorwald)            -> PBD           (Efficiency-Ratio-Filter)
  Extrem-Vola: Algos pausieren (Vorwald)       -> VOLPAUSE
  Nicht in Spikes kaufen (Gold-Videos)         -> OVEREXT       (nur Trend-Kaeufe)
  Enge Stops = Rauschen (Trompeter/Luetjen)    -> Variante "enger Stop" (muss VERLIEREN)
  Korrelations-Cap (Seiler)                    -> Variante "strengere Cluster-Caps"
  Saisonalitaet in 5 Huerden pruefen (2ccx..)  -> calendar_robustness()  (siehe unten)

Bewusst NICHT automatisiert (diskretionaer, nicht ohne Overfitting codierbar):
Orderbloecke/Supply&Demand, Volume-Profile-LVN/HVN (braucht Intraday-Volumen),
Wyckoff-Spring, Liquiditaets-Sweeps auf 1-5-Minuten-Charts.

Start:
    python quant_research_v6.py --selftest
    python quant_research_v6.py --run
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd

from quant_core import (DEFAULT_CLUSTER_CAPS, UNIVERSE_ETF, UNIVERSE_V6, Params,
                        features, make_signals)
from quant_research_v5 import (HEADER, SimConfig, accept_rule, block_bootstrap, fmt_row,
                               load_data, run_one, walk_forward)
from quant_research_v5 import synthetic_data as _synthetic_v5


def synthetic_data(universe: dict, years: int = 11, seed: int = 11, drift_pa: float = 0.07,
                   ar: float = 0.0, range_mult: float = 0.6) -> dict:
    """Wie v5, aber mit REALISTISCHEN Tagesspannen. v5 hatte High/Low nur ~0,4 % ausserhalb von
    Open/Close - dadurch wirkten enge Stops auf Zufallsdaten wie eine Gratis-Put-Option
    (Stop loest nur aus, wenn der Schluss ohnehin darunter liegt, Fill zum Stop-Preis).
    Echte Intraday-Zacken, die sich erholen, fehlten und haetten dich ausgestoppt."""
    d = _synthetic_v5(universe, years, seed, drift_pa, ar)
    rng = np.random.default_rng(seed + 1000)
    for df in d.values():
        sig = float(df["Close"].pct_change().std())
        n = len(df)
        hi = np.maximum(df["Open"], df["Close"]) * (1.0 + np.abs(rng.normal(0, range_mult * sig, n)))
        lo = np.minimum(df["Open"], df["Close"]) * (1.0 - np.abs(rng.normal(0, range_mult * sig, n)))
        df["High"], df["Low"] = hi, lo
    return d


# --------------------------------------------------------------------------- #
# Saisonalitaets-Check in 5 Huerden (Video "Saisonalitaet statistisch sauber pruefen")
# --------------------------------------------------------------------------- #
def _events(sig: dict, n: int) -> list:
    """(a, b): Fill am Open a (= Signaltag+1), Exit-Fill am Open b (= Exit-Signaltag+1)."""
    ent, ex, mh = sig["ent"], sig["ex"], sig["max_hold"]
    out = []
    for i in np.nonzero(ent)[0]:
        j = i + 1
        while j < n - 1 and not ex[j] and (j - i) < mh:
            j += 1
        a, b = i + 1, j + 1
        if b < n and a < b:
            out.append((a, b))
    return out


def calendar_robustness(df: pd.DataFrame, sig: dict, label: str, verbose: bool = True) -> dict:
    """Fuenf Huerden:
      1) Einzeljahre + Median: >= 60 % der Jahre mit Exzess > 0 UND Median-Event > 0
      2) Leave-One-Day-Out: kein Einzeltag traegt > 50 % des Exzessgewinns (bei 1-2-Tage-Fenstern:
         nach Entfernen der besten 5 % der Events muss der Exzess noch > 0 sein)
      3) Nachbarfenster: Start/Ende um +-1-2 Tage verschoben -> >= 70 % der Varianten > 0
      4) Zeitraum: volle Historie UND letzte 5 Jahre beide Exzess > 0
      5) Exzess gegen Marktdrift (nicht gegen null) - gilt fuer alle Huerden
    Alle Renditen Open->Open (so wie der Bot wirklich fuellt)."""
    o = df["Open"].to_numpy(float)
    n = len(o)
    ro = np.r_[o[1:] / o[:-1] - 1.0, 0.0]            # ro[t] = Open[t] -> Open[t+1]
    mu = float(np.mean(ro[:-1]))
    ev = _events(sig, n)
    res = {"label": label, "n_events": len(ev), "pass": False}
    if len(ev) < 8:
        res["reason"] = "zu wenige Events (<8)"
        if verbose:
            print(f"   {label:<22} {len(ev):>3} Events  -> FAIL ({res['reason']})")
        return res

    def ex_ret(a, b):
        return float(np.prod(1.0 + ro[a:b]) - 1.0 - mu * (b - a))

    exz = np.array([ex_ret(a, b) for a, b in ev])
    yrs = np.array([df.index[a].year for a, _ in ev])
    yearly = pd.Series(exz).groupby(yrs).sum()
    h1 = float((yearly > 0).mean()) >= 0.6 and float(np.median(exz)) > 0.0

    avg_len = float(np.mean([b - a for a, b in ev]))
    if avg_len >= 3.0:        # mehrtaegiges Fenster: Leave-One-DAY-Out wie im Video
        day_ex = np.concatenate([ro[a:b] - mu for a, b in ev])
        total = float(day_ex.sum())
        top = float(day_ex.max() / total) if total > 0 else 9.9
        h2 = total > 0 and top <= 0.5
    else:                     # 1-2-Tage-Fenster: Tag = Event -> Leave-Top-Events-Out
        srt = np.sort(exz)[::-1]
        k = max(3, int(0.05 * len(exz)))
        total = float(exz.sum())
        top = float(srt[:k].sum() / total) if total > 0 else 9.9
        h2 = total > 0 and float(srt[k:].sum()) > 0.0

    pos = tot = 0
    # lange Fenster: alle 24 Verschiebungen. Kurze Fenster (< 3 Tage): Verkuerzen zerstoert den
    # Effekt per Definition -> nur Verlaengerungen (frueher rein / spaeter raus) testen.
    rng_s = range(-2, 3) if avg_len >= 3.0 else range(-2, 1)
    rng_e = range(-2, 3) if avg_len >= 3.0 else range(0, 3)
    for ds in rng_s:
        for de in rng_e:
            if ds == 0 and de == 0:
                continue
            vals = [ex_ret(a + ds, b + de) for a, b in ev if 0 <= a + ds < b + de < n]
            if len(vals) >= 5:
                tot += 1
                pos += float(np.mean(vals)) > 0.0
    share = pos / tot if tot else 0.0
    h3 = share >= 0.70

    cut = df.index[-1] - pd.DateOffset(years=5)
    rec = [e for e, (a, _) in zip(exz, ev) if df.index[a] >= cut]
    h4 = float(exz.mean()) > 0 and len(rec) >= 4 and float(np.mean(rec)) > 0

    res.update(mean_excess_pct=float(exz.mean() * 100), median_pct=float(np.median(exz) * 100),
               pos_years=float((yearly > 0).mean()), top_day_share=top, neighbor_share=share,
               recent_pct=float(np.mean(rec) * 100) if rec else 0.0,
               h=[h1, h2, h3, h4], **{"pass": bool(h1 and h2 and h3 and h4)})
    if verbose:
        tag = "PASS" if res["pass"] else "FAIL"
        marks = "".join("+" if x else "-" for x in res["h"])
        print(f"   {label:<22} {len(ev):>3} Ev | Exzess/Event {res['mean_excess_pct']:+.2f}% (Median {res['median_pct']:+.2f}%) | "
              f"Jahre>0 {res['pos_years'] * 100:>3.0f}% | Top-Anteil {top * 100:>4.0f}% | Nachbarn {share * 100:>3.0f}% | "
              f"letzte5J {res['recent_pct']:+.2f}% | Huerden [{marks}] -> {tag}")
    return res


def run_calendar_tests(data: dict, universe: dict, p: Params, verbose: bool = True) -> dict:
    spy_bear = data["SPY"]["Close"] < data["SPY"]["Close"].rolling(200).mean()
    plan = [("FRI_GOLD", ["GLD", "SLV"]), ("YEAREND", ["SPY", "QQQ", "IWM"]),
            ("TOM_EQ", ["SPY", "QQQ", "IWM"]), ("TOM", ["BTC/USD", "ETH/USD"])]
    out = {}
    for st, syms in plan:
        for sym in syms:
            if sym not in data:
                continue
            df = data[sym]
            f = features(df, p)
            sig = make_signals(df, f, st, p, spy_bear.reindex(df.index).fillna(False))
            out[(st, sym)] = calendar_robustness(df, sig, f"{st} {sym}", verbose)
    return out


# --------------------------------------------------------------------------- #
# Selbsttest v6
# --------------------------------------------------------------------------- #
def _inject_friday_effect(data: dict, sym: str, bump: float = 0.004) -> dict:
    """Positiv-Kontrolle: Freitag-Open->Montag-Open bekommt +bump zusaetzlich."""
    d = {k: v.copy() for k, v in data.items()}
    df = d[sym]
    fri = np.nonzero(df.index.weekday == 4)[0]
    fac = np.ones(len(df))
    for i in fri:                       # nach jedem Freitag springt alles um +bump hoch
        fac[i + 1:] *= 1.0 + bump
    for c in ("Open", "High", "Low", "Close"):
        df[c] = df[c].to_numpy() * fac
    return d


def selftest() -> None:
    print("=" * 100)
    print("SELBSTTEST v6")
    print("=" * 100)
    uni = UNIVERSE_V6
    data = synthetic_data(uni, years=11, seed=11)
    p = Params()
    mods = {"TSMOM_SHORT", "FRI_GOLD", "YEAREND", "TOM_EQ", "PBD", "OVEREXT", "VOLPAUSE"}

    # 1) Look-ahead
    df = data["SPY"]
    cut = 1800
    df2 = df.copy()
    rng = np.random.default_rng(3)
    for col in ["Open", "High", "Low", "Close"]:
        df2.iloc[cut:, df2.columns.get_loc(col)] = df2[col].iloc[cut:].to_numpy() * rng.uniform(0.7, 1.3, len(df2) - cut)
    b1 = df["Close"] < df["Close"].rolling(200).mean()
    b2 = df2["Close"] < df2["Close"].rolling(200).mean()
    f1, f2 = features(df, p), features(df2, p)
    pa = (f1["VOL20"].rolling(1).mean() > 9e9)      # Platzhalter-Pause (kausal, konstant)
    ok = True
    for st in ["RSI2_LONG", "TREND_LONG", "TOM", "TOM_EQ", "TSMOM_SHORT", "FRI_GOLD", "YEAREND"]:
        s1 = make_signals(df, f1, st, p, b1, frozenset(mods), pa)
        s2 = make_signals(df2, f2, st, p, b2, frozenset(mods), pa)
        for k in ("ent", "ex", "score"):
            same = np.allclose(s1[k][:cut], s2[k][:cut], equal_nan=True)
            ok &= bool(same)
            if not same:
                print(f"   LEAK in {st}/{k}!")
    print(f"1) Look-ahead-Test inkl. neuer Module + Filter: {'BESTANDEN' if ok else 'DURCHGEFALLEN'}")

    # 2) Positiv-Kontrolle: eingebauter Freitag-Effekt muss erkannt werden
    print("\n2) Positiv-Kontrolle Kalender-Test (GLD mit eingebautem Freitag-Effekt +0,4 %):")
    dpos = _inject_friday_effect(data, "GLD")
    r = run_calendar_tests({"GLD": dpos["GLD"], "SPY": dpos["SPY"]}, uni, p, verbose=False)
    rp = r.get(("FRI_GOLD", "GLD"), {})
    print(f"   FRI_GOLD GLD: Exzess/Event {rp.get('mean_excess_pct', 0):+.2f}% -> "
          f"{'PASS (richtig erkannt)' if rp.get('pass') else 'FAIL (Detektor zu streng!)'}")

    # 3) Null-Test: auf Zufallsdaten duerfen (fast) keine Kalender-Effekte bestehen
    print("\n3) Null-Test (Zufallsdaten, 6 Seeds x 10 Kalender-Tests):")
    passes = total = 0
    for seed in range(31, 37):
        d = synthetic_data(uni, 11, seed, drift_pa=0.05)
        for res in run_calendar_tests(d, uni, p, verbose=False).values():
            total += 1
            passes += int(res["pass"])
    rate = passes / max(1, total)
    print(f"   Fehlalarm-Quote: {passes}/{total} = {rate * 100:.1f} %  "
          f"({'OK' if rate <= 0.10 else 'ZU HOCH - Huerden verschaerfen'})")

    # 4) Simulator mit allen Modulen laeuft + Buchhaltung
    print("\n4) Simulator mit allen Modulen auf Zufallsdaten:")
    print(HEADER)
    base = run_one(data, uni, p, SimConfig())
    allm = run_one(data, uni, p, SimConfig(), modules=mods)
    print(fmt_row("Basis", base["m"]))
    print(fmt_row("Alle Module", allm["m"]))
    strats = allm["trades"]["strat"].value_counts().to_dict()
    print(f"   Trades je Strategie: {strats}")
    # 5) Stop-Kontrolle: auf Zufallsdaten darf ein enger Stop NICHT besser sein als der weite
    print("\n5) Stop-Kontrolle (Zufallsdaten, 0 % Drift, 6 Seeds): enger Stop darf keinen Vorteil zeigen")
    tight = replace(p, stop_vol_mult=1.0, stop_min=0.01, stop_max=0.03)
    cb, ct = [], []
    for seed in range(50, 56):
        d = synthetic_data(uni, 11, seed, drift_pa=0.0)
        cb.append(run_one(d, uni, p, SimConfig())["m"]["cagr"] * 100)
        ct.append(run_one(d, uni, tight, SimConfig())["m"]["cagr"] * 100)
    okc = np.mean(ct) <= np.mean(cb) + 0.5
    print(f"   Mittel-CAGR weit {np.mean(cb):+.2f} % | eng {np.mean(ct):+.2f} %  -> "
          f"{'BESTANDEN' if okc else 'DURCHGEFALLEN (Artefakt in Daten/Simulator!)'}")
    print("\nSelbsttest v6 fertig.")


# --------------------------------------------------------------------------- #
# Hauptlauf
# --------------------------------------------------------------------------- #
def main_run(args) -> None:
    print("Lade Daten ...")
    data = load_data(UNIVERSE_V6, years=args.years)
    p = Params()
    base_sc = SimConfig(max_lev=1.0, fill="open", cash_yield=0.0)

    print("\n" + "=" * 130)
    print("1) PHASE: SAISONALITAET - 5 HUERDEN PRO MARKT (Exzess gegen Marktdrift, Fill am Open)")
    print("=" * 130)
    cal = run_calendar_tests(data, UNIVERSE_V6, p)
    cal_ok = {k for k, v in cal.items() if v["pass"]}
    print(f"\n   Bestanden: {sorted(f'{a} {b}' for a, b in cal_ok) or 'KEINER'}")
    print("   (Nur bestandene Kalender-Effekte duerfen ins Portfolio. Wenige PASS sind NORMAL und ehrlich.)")

    print("\n" + "=" * 130)
    print("2) PHASE: WALK-FORWARD DER BASIS (ETF-Universum)")
    print("=" * 130)
    wf = walk_forward(data, UNIVERSE_V6, p, base_sc)
    if not wf["oos"]:
        print("   kein OOS-Ergebnis"); return
    o = wf["oos"]
    print(f"   OOS: CAGR {o['cagr'] * 100:+.1f} % | Sharpe {o['sharpe']:.2f} | MaxDD {o['dd'] * 100:.1f} % | Calmar {o['calmar']:.2f}")
    bs = block_bootstrap(wf["oos_returns"])
    print(f"   Bootstrap Sharpe 5/50/95: {[round(x, 2) for x in bs['sharpe_5_50_95']]}")
    oos_start = f"{wf['folds'][0]['jahr']}-01-01"

    print("\n" + "=" * 130)
    print("3) PHASE: PORTFOLIO-ABLATION DER VIDEO-MODULE (OOS-Zeitraum, feste Parameter)")
    print("=" * 130)
    print(HEADER)
    base = run_one(data, UNIVERSE_V6, p, base_sc, start=oos_start)
    print(fmt_row("Basis (ETF, 1,0x)", base["m"]))

    cal_mods = []
    if any(k[0] == "FRI_GOLD" for k in cal_ok): cal_mods.append("FRI_GOLD")
    if any(k[0] == "YEAREND" for k in cal_ok): cal_mods.append("YEAREND")
    if any(k[0] == "TOM_EQ" for k in cal_ok): cal_mods.append("TOM_EQ")

    tight = replace(p, stop_vol_mult=1.0, stop_min=0.01, stop_max=0.03)
    strict_caps = {k: v * 0.7 for k, v in DEFAULT_CLUSTER_CAPS.items()}
    variants = [
        ("+ PBD-Regimefilter (Balance/Impuls)", p, base_sc, ("PBD",), True),
        ("+ Extrem-Vola-Pause (SPY-Vola > 2x)", p, base_sc, ("VOLPAUSE",), True),
        ("+ Anti-Overextension (Trend, Metalle)", p, base_sc, ("OVEREXT",), True),
        ("+ Kalender-Module (nur bestandene)", p, base_sc, tuple(cal_mods), True),
        ("+ Cash-Rendite (SGOV/BIL)", p, replace(base_sc, cash_yield=args.cash_yield), (), False),
        ("KONTROLLE: enger Stop 1x Vola (muss verlieren)", tight, base_sc, (), True),
        ("+ strengere Cluster-Caps (-30 %)", p, replace(base_sc, cluster_caps=strict_caps), (), True),
    ]
    accepted = []
    for name, pp, sc, mods, strict in variants:
        if name.startswith("+ Kalender") and not mods:
            print(f"{name:<44} | (kein Kalender-Effekt hat Huerden bestanden -> nichts zu testen)")
            continue
        r = run_one(data, UNIVERSE_V6, pp, sc, modules=mods, start=oos_start)
        ok, d_sh, d_ca, bet, ny = accept_rule(base["m"], r["m"])
        if not strict:
            ok = bet >= math.ceil(0.6 * ny)
        tag = ("UEBERNEHMEN" if ok else "verwerfen") if not name.startswith("KONTROLLE") else \
              ("KONTROLLE UNAUFFAELLIG (verliert wie erwartet)" if not ok else
               "!!! KONTROLLE GEWINNT - Daten/Simulator pruefen, keine Schluesse ziehen")
        print(fmt_row(name, r["m"], f"  -> {tag} (dSharpe {d_sh:+.2f}, dCalmar {d_ca:+.2f}, Jahre {bet}/{ny})"))
        if ok and not name.startswith("KONTROLLE"):
            accepted.append({"name": name, "modules": list(mods)})

    cfg = {"erstellt": str(pd.Timestamp.now().date()),
           "params": {k: v for k, v in wf["modal_params"].__dict__.items()},
           "universum": "UNIVERSE_V6",
           "module": sorted({m for a in accepted for m in a["modules"]}),
           "uebernommen": [a["name"] for a in accepted],
           "kalender_bestanden": sorted(f"{a} {b}" for a, b in cal_ok),
           "oos": {k: o[k] for k in ("cagr", "dd", "sharpe", "calmar")},
           "bootstrap": bs,
           "hinweis": "Nur Paper-Trading. Module nur nach bestandener Ablation."}
    with open("best_config_v6.json", "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False, default=float)
    print("\nbest_config_v6.json geschrieben. Bitte die Tabellen lesen, nicht nur das Urteil!")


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
