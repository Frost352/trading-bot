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


def generiere_pa_vp_signale(daten_1h: pd.DataFrame, vp_lookback_1h: int = 120) -> pd.DataFrame:
    """
    Erzeugt 4h-Kerzen inkl. intrabar Footprint-Delta, Cumulative Volume Delta (CVD),
    rollierendem Volume Profile (POC/VAL/VAH), Liquidity Sweeps und Fair Value Gaps (FVG).
    """
    df_1h = daten_1h.copy()
    if df_1h.index.tz is not None:
        df_1h.index = df_1h.index.tz_localize(None)
    df_1h = df_1h.sort_index()

    # Intrabar Kauf-/Verkaufsdruck-Proxy (-1 = reiner Verkaufsdruck, +1 = reiner Kaufdruck)
    span = (df_1h["High"] - df_1h["Low"]).replace(0, np.nan)
    close_pos = ((df_1h["Close"] - df_1h["Low"]) / span).fillna(0.5)
    df_1h["Bar_Delta"] = (2.0 * close_pos - 1.0) * df_1h["Volume"]

    df_4h = df_1h.resample("4h").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
        "Bar_Delta": "sum",
    }).dropna().sort_index()

    df_4h.rename(columns={"Bar_Delta": "Delta"}, inplace=True)
    df_4h["CVD"] = df_4h["Delta"].cumsum()
    df_4h["Vol_MA20"] = df_4h["Volume"].rolling(20).mean()
    df_4h["Rel_Vol"] = (df_4h["Volume"] / df_4h["Vol_MA20"].replace(0, np.nan)).fillna(1.0)

    # Swing-Zonen & Struktur-Trend (ohne Lookahead)
    df_4h["Swing_Low"] = df_4h["Low"].rolling(12).min().shift(1)
    df_4h["Swing_High"] = df_4h["High"].rolling(12).max().shift(1)
    df_4h["Trend_Basis"] = df_4h["Close"].rolling(50).mean()

    # Rollierendes Volume Profile (strikt auf abgeschlossenen 1h-Daten vor der aktuellen 4h-Kerze)
    pocs, vals, vahs = [], [], []
    idx_1h = df_1h.index
    for ts in df_4h.index:
        pos = int(idx_1h.searchsorted(ts, side="left"))
        if pos < 24:
            pocs.append(np.nan)
            vals.append(np.nan)
            vahs.append(np.nan)
        else:
            start = max(0, pos - vp_lookback_1h)
            poc, val, vah = berechne_volume_profile(df_1h.iloc[start:pos])
            pocs.append(poc)
            vals.append(val)
            vahs.append(vah)

    df_4h["POC"] = pocs
    df_4h["VAL"] = vals
    df_4h["VAH"] = vahs

    # Hilfsgrößen für Kerzen-Anatomie (Rejection Wicks & FVG)
    body = (df_4h["Close"] - df_4h["Open"]).abs()
    lower_wick = df_4h[["Open", "Close"]].min(axis=1) - df_4h["Low"]
    bullish_fvg = df_4h["Low"] > df_4h["High"].shift(2)

    # 1. VP Value-Area Reclaim: Kurs fischt unter VAL und erobert VAL mit positivem Delta zurück
    df_4h["VP_Kauf"] = (
        (df_4h["Low"] <= df_4h["VAL"])
        & (df_4h["Close"] > df_4h["VAL"])
        & (df_4h["Delta"] > 0)
        & (df_4h["Close"] > df_4h["Trend_Basis"] * 0.97)
    )
    df_4h["VP_Verkauf"] = (
        ((df_4h["High"] >= df_4h["VAH"]) & (df_4h["Close"] < df_4h["VAH"]) & (df_4h["Delta"] < 0))
        | (df_4h["Close"] < df_4h["Swing_Low"])
    )

    # 2. Liquidity Sweep + Absorption: Stop-Hunt unter Swing-Low + lange Lunte + Volumen-Absorption
    df_4h["Sweep_Kauf"] = (
        (df_4h["Low"] < df_4h["Swing_Low"])
        & (df_4h["Close"] > df_4h["Swing_Low"])
        & (lower_wick > body * 0.8)
        & (df_4h["Delta"] > 0)
        & (df_4h["Rel_Vol"] >= 1.1)
    )
    df_4h["Sweep_Verkauf"] = (
        ((df_4h["High"] > df_4h["Swing_High"]) & (df_4h["Close"] < df_4h["Swing_High"]) & (df_4h["Delta"] < 0))
        | (df_4h["Close"] < df_4h["Swing_Low"])
    )

    # 3. FVG + POC Breakout: Impuls-Lücke oder VAH-Ausbruch oberhalb des Point of Control
    df_4h["FVG_Kauf"] = (
        (df_4h["Close"] > df_4h["POC"])
        & (df_4h["Close"] > df_4h["Trend_Basis"])
        & (bullish_fvg | ((df_4h["Close"].shift(1) <= df_4h["VAH"].shift(1)) & (df_4h["Close"] > df_4h["VAH"])))
        & (df_4h["Delta"] > 0)
        & (df_4h["Rel_Vol"] >= 1.05)
    )
    df_4h["FVG_Verkauf"] = (df_4h["Close"] < df_4h["POC"]) & (df_4h["Delta"] < 0)

    return df_4h