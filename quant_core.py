"""
quant_core.py  -  EINE Quelle der Wahrheit fuer Signale (Backtest UND Live-Bot)
================================================================================
Warum diese Datei existiert:
  In deinem Gemini-Projekt steckt die Signal-Logik dreifach (Backtest-Skripte,
  alpaca_trader.py, dashboard_terminal.py). Jede Kopie kann leicht abweichen -
  dann testest du etwas anderes als du live handelst. Hier steht die Logik
  EINMAL. Backtest (quant_research_v5.py) und Bot importieren dieselben
  Funktionen.

Regeln, die diese Datei einhaelt:
  * Alle Indikatoren sind kausal (nur Daten bis einschliesslich Tag t).
  * Signal entsteht am Schluss von Tag t  ->  Ausfuehrung am OPEN von Tag t+1.
  * latest_actions() liefert fuer den Live-Bot exakt dieselben Signale, die der
    Backtest an diesem Tag gesehen haette.

Benutzung im Live-Bot (Skizze):
    from quant_core import Params, latest_actions, UNIVERSE_ETF
    p = Params(**json.load(open("best_config.json"))["params"])
    res = latest_actions(daten_dict, UNIVERSE_ETF, p, modules=set(), held={})
    # res["entries"]  -> Kandidaten, nach Score sortiert, Ausfuehrung zum US-Open
    # res["exits"]    -> Positionen, die zum naechsten Open geschlossen werden
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Parameter
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    # RSI(2)-Dip-Kauf (Connors-Stil)
    rsi_entry: float = 15.0
    rsi_exit: float = 70.0
    sma_exit: int = 5
    hold_rsi: int = 8
    # Donchian-Trendfolge
    donch_in: int = 20
    donch_out: int = 10
    hold_trend: int = 120
    # Turn-of-the-Month (Krypto)
    hold_tom: int = 9
    # Zeitreihen-Momentum Short (nur ETFs, nur im Baerenmarkt-Regime)
    hold_tsmom: int = 63
    # Katastrophen-Stop
    stop_vol_mult: float = 3.5
    stop_min: float = 0.05
    stop_max: float = 0.12
    # Positionsgroessen / Risiko
    target_vol: float = 0.006      # Ziel-Tagesvola je Position (0,6 %)
    max_pos: float = 0.20          # max. Anteil Equity je Position
    max_open: int = 8
    dd_brake: float = 0.10         # ab -10 % Drawdown halbe Groesse
    # Markt-Vola-Skalierung des Hebels (Moreira/Muir-Idee)
    vol_scaling: bool = False
    mkt_vol_target: float = 0.15   # annualisierte Ziel-Vola des Marktes
    # Regime-/Filter-Module (nur aktiv, wenn als Modul uebergeben)
    er_balance: float = 0.35       # PBD: RSI2-Dip nur wenn Efficiency Ratio <= Wert
    er_impulse: float = 0.25       # PBD: Trend nur wenn Efficiency Ratio >= Wert
    overext_k: float = 3.0         # OVEREXT: max. Abstand zur SMA20 in Tagesvola-Einheiten
    pause_ratio: float = 2.0       # VOLPAUSE: keine Entries, wenn SPY-Vola > 2x ihres 60T-Medians

    def key(self) -> tuple:
        return tuple(sorted(asdict(self).items()))


# --------------------------------------------------------------------------- #
# Universen   (Format: yf-Ticker, Cluster, Krypto?, Gebuehr/Seite, Strategien)
# --------------------------------------------------------------------------- #
def _m(yf, cluster, crypto, fee, strats):
    return {"yf": yf, "cluster": cluster, "crypto": crypto, "fee": fee, "strats": strats}


_FEE_US, _FEE_CR = 0.0004, 0.0015
_EQ = ["RSI2_LONG", "TREND_LONG"]

# Nachbau des Gemini-17-Universums (Strategiezuordnung aus dem Chat rekonstruiert -
# bitte gegen deine alpaca_trader.py pruefen). Enthaelt Gewinner-Aktien von HEUTE
# (NVDA, META, AMD ...) -> Survivorship/Hindsight-Bias.
UNIVERSE_GEMINI17 = {
    "SPY": _m("SPY", "TECH_IDX", False, _FEE_US, ["RSI2_LONG"]),
    "QQQ": _m("QQQ", "TECH_IDX", False, _FEE_US, ["RSI2_LONG"]),   # Proxy fuer QQQM
    "IWM": _m("IWM", "TECH_IDX", False, _FEE_US, ["RSI2_LONG"]),
    "NVDA": _m("NVDA", "TECH_IDX", False, _FEE_US, ["RSI2_LONG"]),
    "AAPL": _m("AAPL", "TECH_IDX", False, _FEE_US, ["RSI2_LONG"]),
    "MSFT": _m("MSFT", "TECH_IDX", False, _FEE_US, ["RSI2_LONG"]),
    "AMZN": _m("AMZN", "TECH_IDX", False, _FEE_US, ["RSI2_LONG"]),
    "META": _m("META", "TECH_IDX", False, _FEE_US, ["RSI2_LONG"]),
    "AMD": _m("AMD", "TECH_IDX", False, _FEE_US, ["RSI2_LONG"]),
    "XLE": _m("XLE", "SECTORS", False, _FEE_US, _EQ),
    "XLF": _m("XLF", "SECTORS", False, _FEE_US, _EQ),
    "XLV": _m("XLV", "SECTORS", False, _FEE_US, _EQ),
    "TLT": _m("TLT", "SECTORS", False, _FEE_US, _EQ),
    "GLD": _m("GLD", "METALS", False, _FEE_US, ["TREND_LONG"]),
    "SLV": _m("SLV", "METALS", False, _FEE_US, ["TREND_LONG"]),
    "BTC/USD": _m("BTC-USD", "CRYPTO", True, _FEE_CR, ["TOM", "TREND_LONG"]),
    "ETH/USD": _m("ETH-USD", "CRYPTO", True, _FEE_CR, ["TOM", "TREND_LONG"]),
}

# Bias-reduziertes Universum: breite ETFs statt handverlesener Einzelaktien.
UNIVERSE_ETF = {
    "SPY": _m("SPY", "TECH_IDX", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "QQQ": _m("QQQ", "TECH_IDX", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "IWM": _m("IWM", "TECH_IDX", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "EFA": _m("EFA", "INTL", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "EEM": _m("EEM", "INTL", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "XLE": _m("XLE", "SECTORS", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "XLF": _m("XLF", "SECTORS", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "XLV": _m("XLV", "SECTORS", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "XLY": _m("XLY", "SECTORS", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "XLP": _m("XLP", "SECTORS", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "XLI": _m("XLI", "SECTORS", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "XLU": _m("XLU", "SECTORS", False, _FEE_US, _EQ + ["TSMOM_SHORT"]),
    "TLT": _m("TLT", "BONDS", False, _FEE_US, _EQ),
    "IEF": _m("IEF", "BONDS", False, _FEE_US, _EQ),
    "GLD": _m("GLD", "METALS", False, _FEE_US, ["TREND_LONG"]),
    "SLV": _m("SLV", "METALS", False, _FEE_US, ["TREND_LONG"]),
    "UUP": _m("UUP", "FX", False, _FEE_US, ["TREND_LONG"]),
    "BTC/USD": _m("BTC-USD", "CRYPTO", True, _FEE_CR, ["TOM", "TREND_LONG"]),
    "ETH/USD": _m("ETH-USD", "CRYPTO", True, _FEE_CR, ["TOM", "TREND_LONG"]),
}

# V6: ETF-Universum + Kalender-Module aus den Videos (nur aktiv, wenn als Modul gewaehlt)
UNIVERSE_V6 = {k: dict(v, strats=list(v["strats"])) for k, v in UNIVERSE_ETF.items()}
for _k in ("SPY", "QQQ", "IWM"):
    UNIVERSE_V6[_k]["strats"] += ["YEAREND", "TOM_EQ"]
for _k in ("GLD", "SLV"):
    UNIVERSE_V6[_k]["strats"] += ["FRI_GOLD"]

DEFAULT_CLUSTER_CAPS = {
    "TECH_IDX": 0.50, "SECTORS": 0.45, "METALS": 0.45, "CRYPTO": 0.45,
    "FX": 0.35, "INTL": 0.35, "BONDS": 0.45,
}


# --------------------------------------------------------------------------- #
# Indikatoren
# --------------------------------------------------------------------------- #
def wilder_rsi(close: pd.Series, n: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(~((loss == 0.0) & (gain > 0.0)), 100.0)
    return rsi.fillna(50.0)


def features(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Alle Kennzahlen, ausschliesslich aus Daten bis Tag t (kausal)."""
    c, h, lo = df["Close"], df["High"], df["Low"]
    f = pd.DataFrame(index=df.index)
    ret = c.pct_change().fillna(0.0)
    vol20 = ret.rolling(20).std().fillna(0.015).clip(lower=0.004)
    f["VOL20"] = vol20
    f["VOLA_OK"] = vol20 <= vol20.rolling(60).median().fillna(vol20) * 2.5
    f["SMA_X"] = c.rolling(p.sma_exit).mean()
    f["SMA20"] = c.rolling(20).mean()
    f["SMA50"] = c.rolling(50).mean()
    # Efficiency Ratio (Kaufman): ~0 = Seitwaerts/Balance, ~1 = sauberer Impuls
    path = c.diff().abs().rolling(20).sum()
    f["ER20"] = ((c - c.shift(20)).abs() / path.replace(0.0, np.nan)).fillna(0.5)
    f["SMA200"] = c.rolling(200).mean()
    f["RSI2"] = wilder_rsi(c, 2)
    f["HIGH_IN"] = h.rolling(p.donch_in).max().shift(1)
    f["LOW_OUT"] = lo.rolling(p.donch_out).min().shift(1)
    f["MOM126"] = c / c.shift(126) - 1.0
    return f


OPTIONAL_STRATS = {"TSMOM_SHORT", "FRI_GOLD", "YEAREND", "TOM_EQ"}


def make_signals(df: pd.DataFrame, f: pd.DataFrame, strat: str, p: Params,
                 spy_bear: pd.Series, mods=frozenset(), pause: pd.Series | None = None) -> dict:
    c, idx = df["Close"], df.index
    if strat == "RSI2_LONG":
        ent = (c > f["SMA200"]) & (f["RSI2"] < p.rsi_entry) & f["VOLA_OK"]
        ex = (c > f["SMA_X"]) | (f["RSI2"] > p.rsi_exit)
        if "PBD" in mods:      # Mean Reversion nur in Balance-Phasen (Vorwald: D-Profil)
            ent = ent & (f["ER20"] <= p.er_balance)
        score, side, hold = 100.0 - f["RSI2"], 1, p.hold_rsi
    elif strat == "TREND_LONG":
        ent = (c > f["SMA200"]) & (f["SMA50"] > f["SMA200"]) & (c > f["HIGH_IN"])
        if "PBD" in mods:      # Trendfolge nur bei echtem Impuls (P-/b-Profil)
            ent = ent & (f["ER20"] >= p.er_impulse)
        if "OVEREXT" in mods:  # Gold-Videos: nicht in ueberdehnte Spikes kaufen
            ext = (c - f["SMA20"]) / (c * f["VOL20"])
            ent = ent & (ext <= p.overext_k)
        ex = (c < f["LOW_OUT"]) | (c < f["SMA50"])
        score, side, hold = ((c / f["HIGH_IN"]) - 1.0) * 100.0 + 50.0, 1, p.hold_trend
    elif strat == "FRI_GOLD":
        # Friday Gold Rush: Signal Donnerstag-Close -> Fill Freitag-Open -> Exit Montag-Open
        wd = pd.Series(idx.weekday, index=idx)
        ent, ex = wd == 3, wd == 4
        score, side, hold = pd.Series(90.0, index=idx), 1, 2
    elif strat == "YEAREND":
        # Jahresend-Rally: erster Handelstag ab 15.12. kaufen, erster ab 5.1. verkaufen
        dec = (pd.Series(idx.month, index=idx) == 12) & (pd.Series(idx.day, index=idx) >= 15)
        jan = (pd.Series(idx.month, index=idx) == 1) & (pd.Series(idx.day, index=idx) >= 5)
        yr = pd.Series(idx.year, index=idx)
        ent = dec & (dec.groupby(yr).cumsum() == 1)
        ex = jan & (jan.groupby(yr).cumsum() == 1)
        score, side, hold = pd.Series(92.0, index=idx), 1, 16
    elif strat in ("TOM", "TOM_EQ"):
        # erster Handelstag ab dem 26. kaufen, ersten Handelstag ab dem 2. verkaufen
        dom = pd.Series(idx.day, index=idx)
        grp = [idx.year, idx.month]
        ge26, ge2 = dom >= 26, dom >= 2
        ent = ge26 & (ge26.groupby(grp).cumsum() == 1)
        ex = ge2 & (ge2.groupby(grp).cumsum() == 1)
        score, side, hold = pd.Series(95.0, index=idx), 1, p.hold_tom
    elif strat == "TSMOM_SHORT":
        # Monatlich neu bewerten (erster Handelstag des Monats, kausal), nur wenn
        # SPY unter SMA200 UND Titel unter SMA200 UND 6-Monats-Momentum negativ.
        months = idx.month.to_numpy()
        rebal = np.zeros(len(idx), dtype=bool)
        rebal[1:] = months[1:] != months[:-1]
        rebal = pd.Series(rebal, index=idx)
        cond = (c < f["SMA200"]) & (f["MOM126"] < 0.0) & spy_bear.reindex(idx).fillna(False)
        ent, ex = rebal & cond, rebal & (~cond)
        score, side, hold = -f["MOM126"] * 100.0, -1, p.hold_tsmom
    else:
        raise ValueError(f"Unbekannte Strategie: {strat}")
    if "VOLPAUSE" in mods and pause is not None:
        ent = ent & ~pause.reindex(idx).fillna(False)
    return {
        "side": side, "max_hold": int(hold),
        "ent": ent.fillna(False).to_numpy(dtype=bool),
        "ex": ex.fillna(False).to_numpy(dtype=bool),
        "score": score.fillna(0.0).to_numpy(dtype=float),
    }


def prepare(data: dict, universe: dict, p: Params, modules=()) -> dict:
    """Berechnet Features + Signale fuer alle Maerkte auf dem SPY-Handelskalender."""
    modules = set(modules)
    idx = data["SPY"].index
    c_spy = data["SPY"]["Close"]
    spy_bear = c_spy < c_spy.rolling(200).mean()
    if p.vol_scaling:
        rv = c_spy.pct_change().rolling(20).std() * np.sqrt(252.0)
        scalar = (p.mkt_vol_target / rv).clip(0.4, 1.0).shift(1).fillna(1.0)
    else:
        scalar = pd.Series(1.0, index=idx)

    rv20 = c_spy.pct_change().rolling(20).std()
    pause = (rv20 > rv20.rolling(60).median() * p.pause_ratio).fillna(False)

    arrays = {}
    for sym, cfg in universe.items():
        if sym not in data:
            continue
        df = data[sym].reindex(idx).ffill()
        valid = df["Close"].notna().to_numpy()
        if valid.sum() < 260:
            continue
        f = features(df, p)
        sigs = {}
        for st in cfg["strats"]:
            if st in OPTIONAL_STRATS and st not in modules:
                continue
            sigs[st] = make_signals(df, f, st, p, spy_bear, frozenset(modules), pause)
        arrays[sym] = {
            "O": df["Open"].to_numpy(float), "H": df["High"].to_numpy(float),
            "L": df["Low"].to_numpy(float), "C": df["Close"].to_numpy(float),
            "VOL20": f["VOL20"].to_numpy(float), "valid": valid, "sigs": sigs,
        }
    return {"idx": idx, "arrays": arrays, "scalar": scalar.to_numpy(float)}


# --------------------------------------------------------------------------- #
# Live-Schnittstelle
# --------------------------------------------------------------------------- #
def _drop_open_bar(df: pd.DataFrame) -> pd.DataFrame:
    """Entfernt die heutige, noch laufende Tageskerze (kein Repainting)."""
    now = datetime.now(ZoneInfo("America/New_York"))
    if len(df) and df.index[-1].date() == now.date() and (now.hour, now.minute) < (16, 15):
        return df.iloc[:-1]
    return df


def latest_actions(data: dict, universe: dict, p: Params, modules=(), held=None,
                   drop_incomplete: bool = True) -> dict:
    """Signale der letzten ABGESCHLOSSENEN Tageskerze fuer den Live-Bot.
    held: {(symbol, strategie): True} der aktuell offenen Positionen."""
    held = held or {}
    if drop_incomplete:
        data = {s: _drop_open_bar(d) for s, d in data.items()}
    prep = prepare(data, universe, p, modules)
    last = len(prep["idx"]) - 1
    entries, exits = [], []
    for sym, a in prep["arrays"].items():
        for st, s in a["sigs"].items():
            if (sym, st) in held:
                if s["ex"][last]:
                    exits.append((sym, st))
            elif s["ent"][last] and a["valid"][last]:
                entries.append((float(s["score"][last]), sym, st, s["side"]))
    entries.sort(reverse=True)
    return {"asof": prep["idx"][last], "entries": entries, "exits": exits,
            "scalar": float(prep["scalar"][last])}
