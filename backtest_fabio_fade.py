"""
backtest_fabio_fade.py  -  Fehlausbruch-Fade (EINE neue, vorab festgelegte Regel)
==================================================================================
Testet einen Baustein aus dem Fabio-Transkript, den wir noch nicht geprueft haben:
die gescheiterte Auktion als eigenes Setup ("Wenn diese Kerze fuer mich fehlschlaegt,
ist es ein Short", ca. 1:55:15; "fehlgeschlagene Auktion" mehrfach im Transkript).

Unterschied zu backtest_fabio_rules.py: dort wurde die FORTSETZUNG nach dem Ausbruch
gehandelt (durchgefallen). Hier wird das GEGENTEIL gehandelt: Ausbruch, der sich
innerhalb weniger Bars als falsch erweist -> Fade zurueck in die Range.

REGEL (eingefroren, nicht nach dem Ergebnis aendern):
  Kaefig        : wie zuvor - Hoch/Tief der letzten 18 Bars, kompakt <= 6,5 x ATR(14)
  Ausbruch      : Bar j schliesst erstmals ueber dem Kaefig-Hoch, Koerper >= 70 %
                  (identische Definition wie in backtest_fabio_rules.py - Wiederverwendung
                  statt neuer Parameter, um keine zusaetzliche Auswahl einzubauen)
  Fehlschlag    : erste Bar k (k > j, selber Handelstag) innerhalb von 4 Bars (20 Min.),
                  die wieder UNTER das gebrochene Kaefig-Hoch schliesst. 4 Bars, weil
                  Fabio gescheiterte Auktionen als schnelle Ablehnung beschreibt, nicht
                  als stundenlangen Prozess - das ist eine Vorab-Annahme, kein Fit.
  Einstieg      : Short zum Open der naechsten Bar nach dem Fehlschlag (kein Limit,
                  kein Reload - reine Reaktion auf die Bestaetigung, Fill am naechsten Open
                  wie im gesamten v5-v8-Projekt)
  Stop          : hoechster Punkt des gescheiterten Versuchs + 0,2 x ATR
  Ziel          : 3R. Break-Even ab +1R. Zeitstopp nach 6 Bars ohne +0,6R.
  Tagesstopp    : -4R. Flat spaetestens 15:55 NY.
  Long-Fade     : spiegelbildlich (Kaefig-Tief-Ausbruch, der zurueck nach oben schliesst)
  Kosten        : Basis 0,01 % / Seite, Stress 0,03 % / Seite

NICHT GETESTET (strukturell nicht verfuegbar): Delta, Absorption, Zero Prints,
Speed of Tape. Dafuer braucht man Bid/Ask-Volumen je Preisstufe. Ein Fehlschlag
hier widerlegt nur den PREIS-Teil dieses einen Bausteins.

KRITERIEN (identisch zur Methodik aus backtest_fabio_rules.py):
  1. mindestens 150 Trades
  2. Ø R Basis > 0 UND Profit Factor >= 1,20
  3. Ø R Stress > 0
  4. Ø R Basis > 95%-Perzentil der Zufalls-Kontrolle UND positiv
  5. mindestens 4 volle Handelsjahre mit positiver Summe R

Nach diesem einen Lauf wird NICHT nachjustiert. Durchgefallen heisst durchgefallen.

Start: python backtest_fabio_fade.py
"""
from __future__ import annotations

import os
from datetime import time as dt_time

import numpy as np
import pandas as pd

PFAD = os.path.join("data_cache_5m", "QQQ_5m.csv")
CAGE_BARS = 18
CAGE_MAX_ATR = 6.5
BODY_MIN = 0.70
FAIL_WINDOW = 4
STOP_BUF_ATR = 0.2
TARGET_R = 3.0
BE_R = 1.0
TIME_STOP_BARS = 6
TIME_STOP_MIN_R = 0.6
DAILY_STOP_R = -4.0
FEE_BASE = 0.0001
FEE_STRESS = 0.0003
EOD = dt_time(15, 55)
KONTROLL_LAEUFE = 20
SEED = 43


# --------------------------------------------------------------------------- #
# Hilfsfunktionen
# --------------------------------------------------------------------------- #
def lade(pfad: str) -> pd.DataFrame:
    df = pd.read_csv(pfad, index_col=0, parse_dates=True)
    return df[["Open", "High", "Low", "Close"]].astype(float).sort_index()


def atr14(df: pd.DataFrame) -> np.ndarray:
    prev = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(14).mean().to_numpy()


def spiegle(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"Open": -df["Open"], "High": -df["Low"], "Low": -df["High"], "Close": -df["Close"]},
        index=df.index,
    )


def tag_position(df: pd.DataFrame) -> np.ndarray:
    return df.groupby(df.index.date).cumcount().to_numpy()


def zulaessig(df: pd.DataFrame) -> np.ndarray:
    """Erst ab Bar 32 des Tages: so liegt das 18-Bar-Kaefigfenster garantiert
    vollstaendig im selben Handelstag, kein Ueberlappen mit dem Vortag."""
    tage = df.index.date
    letzter = np.r_[tage[1:] != tage[:-1], True]
    return (tag_position(df) >= CAGE_BARS + 14) & ~letzter


# --------------------------------------------------------------------------- #
# Signal: Ausbruch -> Fehlschlag
# --------------------------------------------------------------------------- #
def ausbrueche(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    o, h, l, c = (df["Open"].to_numpy(), df["High"].to_numpy(),
                  df["Low"].to_numpy(), df["Close"].to_numpy())
    atr = atr14(df)
    atr_prev = np.r_[np.nan, atr[:-1]]
    chi = pd.Series(h).shift(1).rolling(CAGE_BARS).max().to_numpy()
    clo = pd.Series(l).shift(1).rolling(CAGE_BARS).min().to_numpy()
    c_prev = np.r_[np.nan, c[:-1]]
    rng = h - l
    kompakt = (chi - clo) <= CAGE_MAX_ATR * atr_prev
    ausb = (c > chi) & (c_prev <= chi)
    koerper = (c > o) & (rng > 0) & ((c - o) >= BODY_MIN * rng)
    return (ausb & koerper & kompakt & zulaessig(df)), chi


def finde_fehlschlaege(df: pd.DataFrame, breakout: np.ndarray, chi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = df["Close"].to_numpy()
    h = df["High"].to_numpy()
    tage = np.array(df.index.date)
    n = len(df)
    fail_sig = np.zeros(n, dtype=bool)
    fail_level = np.full(n, np.nan)
    j = 0
    while j < n:
        if breakout[j]:
            max_h = h[j]
            for k in range(j + 1, min(j + 1 + FAIL_WINDOW, n)):
                if tage[k] != tage[j]:
                    break
                max_h = max(max_h, h[k])
                if c[k] < chi[j]:
                    fail_sig[k] = True
                    fail_level[k] = max_h
                    break
            j += 1
        else:
            j += 1
    return fail_sig, fail_level


# --------------------------------------------------------------------------- #
# Simulation (Short-Fade auf Realdaten; Long-Fade auf gespiegelten Daten)
# --------------------------------------------------------------------------- #
def simuliere(df: pd.DataFrame, fail_sig: np.ndarray, fail_level: np.ndarray, seite: str) -> list[dict]:
    o, h, l, c = (df["Open"].to_numpy(), df["High"].to_numpy(),
                  df["Low"].to_numpy(), df["Close"].to_numpy())
    atr = atr14(df)
    tage = np.array(df.index.date)
    zeit = np.array(df.index.time)
    letzter = np.r_[tage[1:] != tage[:-1], True]
    eod = np.array([t >= EOD for t in zeit])
    n = len(df)

    trades: list[dict] = []
    pos = None
    tag_r = 0.0
    aktueller_tag = None

    for k in range(n):
        if tage[k] != aktueller_tag:
            aktueller_tag = tage[k]
            tag_r = 0.0

        if pos is not None:
            pos["bars"] += 1
            exit_px = None
            if h[k] >= pos["stop"]:
                exit_px = max(o[k], pos["stop"])
            elif l[k] <= pos["T"]:
                exit_px = pos["T"]
            else:
                pos["maxr"] = max(pos["maxr"], (pos["E"] - l[k]) / pos["R0"])
                if pos["maxr"] >= BE_R:
                    pos["stop"] = min(pos["stop"], pos["E"])
                if pos["bars"] >= TIME_STOP_BARS and pos["maxr"] < TIME_STOP_MIN_R:
                    exit_px = c[k]
                elif letzter[k] or eod[k]:
                    exit_px = c[k]
            if exit_px is not None:
                r = (pos["E"] - exit_px) / pos["R0"]
                trades.append({"seite": seite, "E": abs(pos["E"]), "X": abs(exit_px),
                               "R0": pos["R0"], "r": r, "zeit": df.index[k]})
                tag_r += r
                pos = None

        if (pos is None and k > 0 and fail_sig[k - 1] and tag_r > DAILY_STOP_R
                and not letzter[k - 1] and tage[k] == tage[k - 1]):
            E = o[k]
            stop = fail_level[k - 1] + STOP_BUF_ATR * atr[k - 1]
            R0 = stop - E
            if R0 > 0:
                pos = {"E": E, "R0": R0, "stop": stop, "T": E - TARGET_R * R0, "bars": 0, "maxr": 0.0}

    return trades


def laufe_seite(df: pd.DataFrame, seite: str) -> tuple[list[dict], np.ndarray]:
    breakout, chi = ausbrueche(df)
    fail_sig, fail_level = finde_fehlschlaege(df, breakout, chi)
    return simuliere(df, fail_sig, fail_level, seite), fail_sig


def netto(trades: list[dict], fee: float) -> np.ndarray:
    if not trades:
        return np.array([])
    return np.array([t["r"] - fee * (t["E"] + t["X"]) / t["R0"] for t in trades])


def kennzahlen(rs: np.ndarray) -> dict:
    if rs.size == 0:
        return {"n": 0, "win": 0.0, "avg": 0.0, "pf": 0.0, "sum": 0.0, "dd": 0.0}
    gewinn, verlust = rs[rs > 0].sum(), -rs[rs <= 0].sum()
    cum = np.cumsum(rs)
    peak = np.maximum.accumulate(np.r_[0.0, cum])[1:]
    return {"n": int(rs.size), "win": float((rs > 0).mean() * 100), "avg": float(rs.mean()),
            "pf": float(gewinn / verlust) if verlust > 0 else float("inf"),
            "sum": float(cum[-1]), "dd": float((cum - peak).min())}


def volle_jahre(df: pd.DataFrame) -> list[int]:
    tage = pd.Series(df.index.normalize()).groupby(df.index.year.to_numpy()).nunique()
    return [int(j) for j, t in tage.items() if t >= 180]


# --------------------------------------------------------------------------- #
def main() -> None:
    if not os.path.exists(PFAD):
        raise SystemExit(f"{PFAD} fehlt. Erst download_alpaca_bars.py ausfuehren.")
    df = lade(PFAD)
    sp = spiegle(df)

    t_short, fs_short = laufe_seite(df, "short")
    t_long, fs_long = laufe_seite(sp, "long")
    trades = t_short + t_long
    print(f"Daten: {len(df):,} Bars | {df.index[0]:%Y-%m-%d} bis {df.index[-1]:%Y-%m-%d}")
    print(f"Fehlschlag-Signale: Short {int(fs_short.sum())} | Long {int(fs_long.sum())}\n")
    if not trades:
        raise SystemExit("Keine Trades. Regel oder Daten pruefen.")

    kopf = (f"{'Gruppe':<11}{'Trades':>8}{'Win%':>8}{'Ø R Basis':>11}{'PF Basis':>10}"
            f"{'Summe R':>10}{'MaxDD R':>9}{'Ø R Stress':>12}")
    print(kopf)
    print("-" * len(kopf))
    for name, tr in [("Gesamt", trades), ("nur Short", t_short), ("nur Long", t_long)]:
        kb, ks = kennzahlen(netto(tr, FEE_BASE)), kennzahlen(netto(tr, FEE_STRESS))
        print(f"{name:<11}{kb['n']:>8}{kb['win']:>7.1f}%{kb['avg']:>+11.3f}{kb['pf']:>10.2f}"
              f"{kb['sum']:>+10.1f}{kb['dd']:>+9.1f}{ks['avg']:>+12.3f}")

    basis = netto(trades, FEE_BASE)
    stress = netto(trades, FEE_STRESS)
    jahre_daten = np.array([t["zeit"].year for t in trades])
    voll = volle_jahre(df)
    print("\nJahresaufschluesselung (Basis):")
    jahr_sum: dict[int, float] = {}
    for j in sorted(set(jahre_daten.tolist())):
        m = jahre_daten == j
        jahr_sum[j] = float(basis[m].sum())
        status = "voll" if j in voll else "Teiljahr"
        print(f"  {j}  {int(m.sum()):>5} Trades  {jahr_sum[j]:>+8.1f} R   ({status})")

    rng = np.random.default_rng(SEED)
    cand = np.nonzero(zulaessig(df))[0]
    n_short, n_long = int(fs_short.sum()), int(fs_long.sum())
    h_df, h_sp = df["High"].to_numpy(), sp["High"].to_numpy()
    kontrolle = []
    for _ in range(KONTROLL_LAEUFE):
        r_s = np.zeros(len(df), dtype=bool)
        r_l = np.zeros(len(sp), dtype=bool)
        if n_short:
            r_s[rng.choice(cand, size=min(n_short, len(cand)), replace=False)] = True
        if n_long:
            r_l[rng.choice(cand, size=min(n_long, len(cand)), replace=False)] = True
        # fail_level der Kontrolle: eigenes Hoch der Zufalls-Bar (kausal, lokal,
        # groessenordnungsmaessig vergleichbar) - traegt aber keine Ausbruch/Fehlschlag-Logik.
        fl_s = np.where(r_s, h_df, np.nan)
        fl_l = np.where(r_l, h_sp, np.nan)
        tr = simuliere(df, r_s, fl_s, "short") + simuliere(sp, r_l, fl_l, "long")
        kontrolle.append(kennzahlen(netto(tr, FEE_BASE))["avg"] if tr else 0.0)
    p95 = float(np.percentile(kontrolle, 95))
    print(f"\nKontrolle (zufaellige Einstiege, {KONTROLL_LAEUFE} Laeufe): "
          f"Ø R Basis Mittel {np.mean(kontrolle):+.3f} | 95%-Perzentil {p95:+.3f}")

    kg, ks = kennzahlen(basis), kennzahlen(stress)
    pos_jahre = sum(1 for j in voll if jahr_sum.get(j, 0.0) > 0)
    kriterien = [
        (f"mindestens 150 Trades ({kg['n']})", kg["n"] >= 150),
        (f"Ø R Basis > 0 und PF >= 1,20 (Ø {kg['avg']:+.3f} R, PF {kg['pf']:.2f})",
         kg["avg"] > 0 and kg["pf"] >= 1.20),
        (f"Ø R Stress > 0 ({ks['avg']:+.3f} R)", ks["avg"] > 0),
        (f"Basis schlaegt Zufall UND positiv (Ø {kg['avg']:+.3f} R vs. 95%-Perzentil {p95:+.3f} R)",
         kg["avg"] > p95 and kg["avg"] > 0),
        (f"mindestens 4 volle Jahre positiv ({pos_jahre} von {len(voll)})", pos_jahre >= 4),
    ]
    print("\nKRITERIEN (vorab festgelegt):")
    for text, ok in kriterien:
        print(f"  [{'OK' if ok else '--'}] {text}")
    if all(ok for _, ok in kriterien):
        print("\nERGEBNIS: BESTANDEN. Naechster Schritt: Paper-Modus, nichts live.")
    else:
        print("\nERGEBNIS: DURCHGEFALLEN. Wird NICHT nachjustiert - Baustein verworfen.")


if __name__ == "__main__":
    main()
