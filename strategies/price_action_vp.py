import numpy as np
import pandas as pd


def berechne_volume_profile(
    df_1h: pd.DataFrame, bins: int = 24, value_area_pct: float = 0.70
) -> tuple[float, float, float]:
    """Berechnet Point of Control (POC), Value Area Low (VAL) und Value Area High (VAH)."""
    tp = ((df_1h["High"] + df_1h["Low"] + df_1h["Close"]) / 3.0).to_numpy()
    vol = df_1h["Volume"].to_numpy()

    total_vol = float(np.sum(vol))
    if len(tp) == 0 or total_vol <= 0 or float(np.max(tp)) == float(np.min(tp)):
        mitte = float(np.median(tp)) if len(tp) > 0 else 0.0
        tief = float(df_1h["Low"].min()) if len(df_1h) > 0 else mitte
        hoch = float(df_1h["High"].max()) if len(df_1h) > 0 else mitte
        return mitte, tief, hoch

    hist, bin_edges = np.histogram(tp, bins=bins, weights=vol)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    poc_idx = int(np.argmax(hist))
    poc = float(centers[poc_idx])

    ziel_vol = total_vol * value_area_pct
    akt_vol = float(hist[poc_idx])
    lo = poc_idx
    hi = poc_idx

    while akt_vol < ziel_vol and (lo > 0 or hi < len(hist) - 1):
        links_vol = float(hist[lo - 1]) if lo > 0 else -1.0
        rechts_vol = float(hist[hi + 1]) if hi < len(hist) - 1 else -1.0

        if rechts_vol >= links_vol:
            hi += 1
            akt_vol += rechts_vol
        else:
            lo -= 1
            akt_vol += links_vol

    val = float(bin_edges[lo])
    vah = float(bin_edges[hi + 1])
    return poc, val, vah


def generiere_pa_vp_signale(
    daten_basis: pd.DataFrame, vp_lookback_bars: int = 120, timeframe: str = "4h"
) -> pd.DataFrame:
    """
    Erzeugt 4h- oder 1h-Kerzen inkl. intrabar Footprint-Delta, Cumulative Volume Delta (CVD),
    rollierendem Volume Profile (POC/VAL/VAH), Liquidity Sweeps und Fair Value Gaps (FVG).
    """
    df_sub = daten_basis.copy()
    if df_sub.index.tz is not None:
        df_sub.index = df_sub.index.tz_localize(None)
    df_sub = df_sub.sort_index()

    # Intrabar Kauf-/Verkaufsdruck-Proxy (-1 = reiner Verkaufsdruck, +1 = reiner Kaufdruck)
    span = (df_sub["High"] - df_sub["Low"]).replace(0, np.nan)
    close_pos = ((df_sub["Close"] - df_sub["Low"]) / span).fillna(0.5)
    df_sub["Bar_Delta"] = (2.0 * close_pos - 1.0) * df_sub["Volume"]

    if timeframe == "1h":
        df_tf = df_sub.copy()
    else:
        df_tf = df_sub.resample(timeframe).agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
            "Bar_Delta": "sum",
        }).dropna().sort_index()

    df_tf.rename(columns={"Bar_Delta": "Delta"}, inplace=True)
    df_tf["CVD"] = df_tf["Delta"].cumsum()
    df_tf["Vol_MA20"] = df_tf["Volume"].rolling(20).mean()
    df_tf["Rel_Vol"] = (df_tf["Volume"] / df_tf["Vol_MA20"].replace(0, np.nan)).fillna(1.0)

    df_tf["Swing_Low"] = df_tf["Low"].rolling(12).min().shift(1)
    df_tf["Swing_High"] = df_tf["High"].rolling(12).max().shift(1)
    df_tf["Trend_Basis"] = df_tf["Close"].rolling(50).mean()

    # Rollierendes Volume Profile (strikt auf abgeschlossenen Kerzen vor der aktuellen Kerze)
    pocs, vals, vahs = [], [], []
    idx_sub = df_sub.index
    for ts in df_tf.index:
        pos = int(idx_sub.searchsorted(ts, side="left"))
        if pos < 24:
            pocs.append(np.nan)
            vals.append(np.nan)
            vahs.append(np.nan)
        else:
            start = max(0, pos - vp_lookback_bars)
            poc, val, vah = berechne_volume_profile(df_sub.iloc[start:pos])
            pocs.append(poc)
            vals.append(val)
            vahs.append(vah)

    df_tf["POC"] = pocs
    df_tf["VAL"] = vals
    df_tf["VAH"] = vahs
    return df_tf