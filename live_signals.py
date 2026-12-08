"""
live_signals.py  -  Bruecke zwischen quant_core.py (validiert) und alpaca_trader.py (live)
=========================================================================================
Ersetzt in alpaca_trader.py:
  * die Markt-Liste QUANT_V3_MARKETS  (validiertes ETF-Universum, ohne Einzelaktien, ohne TOM)
  * die Funktion berechne_v3_signal   (nutzt jetzt EXAKT die Backtest-Signale)
  * den Hebel                          (1,0x - nur das wurde validiert)
  * Kill-Switch bei -21,5 % Drawdown
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core import DEFAULT_CLUSTER_CAPS, UNIVERSE_ETF, Params, features, make_signals

P = Params()
KILL_DD = -0.215            # 1,5 x Backtest-MaxDD (-14,3 % in v7) - bei neuem Backtest anpassen
LIVE_LEVERAGE = 1.0         # validiert wurde nur 1,0x

# Validiertes Universum im Format der alpaca_trader.py (TOM und TSMOM_SHORT entfernt)
LIVE_MARKETS = {
    sym: {"yf": cfg["yf"], "cluster": cfg["cluster"], "is_crypto": cfg["crypto"],
          "strats": [s for s in cfg["strats"] if s in ("RSI2_LONG", "TREND_LONG")]}
    for sym, cfg in UNIVERSE_ETF.items()
}
LIVE_CLUSTER_CAPS = dict(DEFAULT_CLUSTER_CAPS)


def berechne_v3_signal(df_closed: pd.DataFrame, strat_typ: str, dom_heute: int = 0) -> dict:
    """Gleiche Rueckgabe wie die alte Funktion, aber Signale kommen aus quant_core
    (identischer Code wie im Backtest). df_closed = nur ABGESCHLOSSENE Tageskerzen."""
    df = df_closed[["Open", "High", "Low", "Close"]].astype(float)
    f = features(df, P)
    spy_bear = pd.Series(False, index=df.index)          # nur fuer TSMOM (nicht genutzt)
    s = make_signals(df, f, strat_typ, P, spy_bear)
    kurs = float(df["Close"].iloc[-1])
    vol20 = float(f["VOL20"].iloc[-1])
    cat = round(min(P.stop_max, max(P.stop_min, vol20 * P.stop_vol_mult)), 4)
    ent, ex, score = bool(s["ent"][-1]), bool(s["ex"][-1]), float(s["score"][-1])
    sma200, sma50 = float(f["SMA200"].iloc[-1]), float(f["SMA50"].iloc[-1])
    rsi2, hi = float(f["RSI2"].iloc[-1]), float(f["HIGH_IN"].iloc[-1])
    over = bool(pd.notna(sma200) and kurs > sma200)
    if strat_typ == "RSI2_LONG":
        if ent:
            diag = f"SIGNAL AKTIV! RSI2 {rsi2:.1f} < {P.rsi_entry:.0f} (>SMA200)"
        elif not over:
            diag = f"Unter SMA200 ({kurs:.2f} <= {sma200:.2f})"
        elif not bool(f["VOLA_OK"].iloc[-1]):
            diag = f"Vola-Pause ({vol20 * 100:.2f}%)"
        else:
            diag = f"Trend OK (>SMA200) | RSI2 {rsi2:.1f} (Ziel <{P.rsi_entry:.0f})"
    else:
        ab = (kurs / hi - 1.0) * 100.0 if pd.notna(hi) and hi > 0 else 0.0
        if ent:
            diag = f"AUSBRUCH AKTIV! +{ab:.2f}% ueber {P.donch_in}d-High"
        elif not over:
            diag = f"Unter SMA200 ({kurs:.2f} <= {sma200:.2f})"
        elif sma50 <= sma200:
            diag = f"SMA50 <= SMA200 ({sma50:.2f} <= {sma200:.2f})"
        else:
            diag = f"Trend OK | {P.donch_in}d-High {hi:.2f} ({ab:+.2f}%)"
    return {"ent": ent, "ex": ex, "score": score, "vol20": vol20, "cat_stop_pct": cat,
            "diag": diag, "over_sma200": over}


def pruefe_kill_switch(konto: dict, curr_dd: float, meldungen: list) -> bool:
    """True = keine neuen Einstiege. Bleibt aktiv, bis du konto['kill_switch']=false setzt
    UND peak_equity auf das aktuelle Eigenkapital zuruecksetzt (manuell, nach Pruefung)."""
    if curr_dd <= KILL_DD and not konto.get("kill_switch", False):
        konto["kill_switch"] = True
        meldungen.append(f"**[KILL-SWITCH]** Drawdown {curr_dd * 100:.1f} % <= {KILL_DD * 100:.1f} % - "
                         f"keine neuen Einstiege. Bestehende Positionen laufen regulaer aus.")
    return bool(konto.get("kill_switch", False))
