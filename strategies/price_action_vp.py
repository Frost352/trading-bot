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
    """Erzeugt 4h- oder 1h-Kerzen inkl. intrabar Footprint-Delta, CVD und rollierendem Volume Profile."""
    df_sub = daten_basis.copy()
    if df_sub.index.tz is not None:
        df_sub.index = df_sub.index.tz_localize(None)
    df_sub = df_sub.sort_index()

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


def berechne_footprint_und_waende(
    df_1h: pd.DataFrame, df_4h: pd.DataFrame, aktueller_kurs: float, lookback_1h: int = 120
) -> dict:
    """
    Liefert Footprint-Preisbänder (Buy vs. Sell Volumen), Support/Resistance-Wände (Sup/Wid),
    Absorptions-Score und den prozentualen Abstand zur nächsten Widerstandswand.
    """
    sub = df_1h.tail(lookback_1h).copy()
    if sub.empty:
        return {"bins": [], "waende": [], "absorption_pct": 50.0, "naechste_wid_pct": 99.0}

    span = (sub["High"] - sub["Low"]).replace(0, np.nan)
    buy_ratio = ((sub["Close"] - sub["Low"]) / span).fillna(0.5).clip(0.05, 0.95)
    sub["Buy_Vol"] = sub["Volume"] * buy_ratio
    sub["Sell_Vol"] = sub["Volume"] * (1.0 - buy_ratio)
    tp = ((sub["High"] + sub["Low"] + sub["Close"]) / 3.0).to_numpy()

    p_min, p_max = float(sub["Low"].min()), float(sub["High"].max())
    if p_max <= p_min:
        p_max = p_min * 1.01

    edges = np.linspace(p_min, p_max, 21)
    poc_val = float(df_4h["POC"].iloc[-1]) if pd.notna(df_4h["POC"].iloc[-1]) else aktueller_kurs
    val_val = float(df_4h["VAL"].iloc[-1]) if pd.notna(df_4h["VAL"].iloc[-1]) else p_min
    vah_val = float(df_4h["VAH"].iloc[-1]) if pd.notna(df_4h["VAH"].iloc[-1]) else p_max

    bins = []
    poc_bin_idx = 0
    max_tot_vol = -1.0

    for i in range(20):
        lo_e, hi_e = float(edges[i]), float(edges[i + 1])
        mitte = 0.5 * (lo_e + hi_e)
        mask = (tp >= lo_e) & (tp <= hi_e if i == 19 else tp < hi_e)
        b_vol = float(sub.loc[mask, "Buy_Vol"].sum())
        s_vol = float(sub.loc[mask, "Sell_Vol"].sum())
        tot = b_vol + s_vol
        if tot > max_tot_vol:
            max_tot_vol = tot
            poc_bin_idx = i
        bins.append({
            "lo": lo_e,
            "hi": hi_e,
            "mitte": mitte,
            "buy_vol": b_vol,
            "sell_vol": s_vol,
            "delta": b_vol - s_vol,
            "total": tot,
            "in_va": val_val <= mitte <= vah_val,
            "is_poc": False,
        })

    if bins:
        bins[poc_bin_idx]["is_poc"] = True

    # Support- (Sup) und Widerstands-Wände (Wid) aus Volume Profile & 4h-Swing-Struktur
    kandidaten = [
        ("VP-POC", poc_val, 5),
        ("VP-VAH", vah_val, 4),
        ("VP-VAL", val_val, 4),
    ]
    if len(df_4h) >= 36:
        kandidaten.extend([
            ("4h-High (12)", float(df_4h["High"].tail(12).max()), 3),
            ("4h-Low (12)", float(df_4h["Low"].tail(12).min()), 3),
            ("4h-High (36)", float(df_4h["High"].tail(36).max()), 4),
            ("4h-Low (36)", float(df_4h["Low"].tail(36).min()), 4),
        ])

    waende = []
    seen_levels = []
    for quelle, level, staerke in kandidaten:
        if not np.isfinite(level) or level <= 0:
            continue
        if any(abs(level - s) / level < 0.0025 for s in seen_levels):
            continue
        seen_levels.append(level)
        abstand_pct = ((level - aktueller_kurs) / aktueller_kurs) * 100.0
        typ = "Wid" if level >= aktueller_kurs else "Sup"
        band = level * 0.0015
        waende.append({
            "typ": typ,
            "quelle": quelle,
            "spanne": f"{level - band:,.2f} - {level + band:,.2f}",
            "mitte": round(level, 2),
            "abstand_pct": round(abstand_pct, 2),
            "staerke": staerke,
        })

    waende.sort(key=lambda w: abs(w["abstand_pct"]))
    wid_abstaende = [w["abstand_pct"] for w in waende if w["typ"] == "Wid" and w["abstand_pct"] > 0.02]
    naechste_wid_pct = min(wid_abstaende) if wid_abstaende else 99.0

    # Absorptions-Score der letzten 4h-Kerze (0 bis 100 %)
    last_bar = df_4h.iloc[-1]
    bar_span = max(float(last_bar["High"] - last_bar["Low"]), 1e-9)
    close_loc = (float(last_bar["Close"]) - float(last_bar["Low"])) / bar_span
    rel_vol = float(last_bar.get("Rel_Vol", 1.0))
    absorption_pct = float(np.clip((close_loc * 0.65 + min(rel_vol / 2.0, 1.0) * 0.35) * 100.0, 5.0, 98.0))

    return {
        "bins": list(reversed(bins)),  # Höchster Preis oben für Footprint-Darstellung
        "waende": waende[:8],
        "absorption_pct": round(absorption_pct, 1),
        "naechste_wid_pct": round(naechste_wid_pct, 2),
    }