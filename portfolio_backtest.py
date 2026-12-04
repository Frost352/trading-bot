from collections import defaultdict
import json
import numpy as np
import pandas as pd
import yfinance as yf
from strategies.sma_crossover import sma
from strategies.rsi_strategy import rsi
from strategies.bollinger_strategy import bollinger_lower
from strategies.price_action_vp import generiere_pa_vp_signale

STARTKAPITAL = 90_000.0
GEBUEHR_PCT = 0.0005  # 0,05 % Gebühren + Slippage pro Ausführung
ZIEL_ATR_PCT = 0.015

ASSETS = {
    "BTC/USD": {"yf_ticker": "BTC-USD", "anteil": 0.20, "dxy_filter": False, "is_crypto": True},
    "ETH/USD": {"yf_ticker": "ETH-USD", "anteil": 0.15, "dxy_filter": False, "is_crypto": True},
    "SOL/USD": {"yf_ticker": "SOL-USD", "anteil": 0.15, "dxy_filter": False, "is_crypto": True},
    "NVDA": {"yf_ticker": "NVDA", "anteil": 0.20, "dxy_filter": False, "is_crypto": False},
    "QQQM": {"yf_ticker": "QQQM", "anteil": 0.10, "dxy_filter": False, "is_crypto": False},
    "GLD": {"yf_ticker": "GLD", "anteil": 0.10, "dxy_filter": True, "is_crypto": False},
    "SLV": {"yf_ticker": "SLV", "anteil": 0.10, "dxy_filter": True, "is_crypto": False},
}

STRATEGIE_GEWICHTUNG = {
    "Fast EMA (9/21)": 0.50,
    "RSI Momentum": 0.30,
    "Bollinger Rebound": 0.20,
}


def ema(values, n: int) -> pd.Series:
    return pd.Series(values).ewm(span=n, adjust=False).mean()


def berechne_atr_serie(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return (tr.rolling(n).mean() / df["Close"]).fillna(ZIEL_ATR_PCT)


def ziel_gewichtung() -> dict[str, float]:
    gewichte = {}
    for sym, cfg in ASSETS.items():
        for strat, anteil in STRATEGIE_GEWICHTUNG.items():
            gewichte[f"{sym} | {strat}"] = cfg["anteil"] * anteil
    return gewichte


def lade_backtest_daten() -> dict[str, pd.DataFrame]:
    print("Lade 90-Tage-Marktdaten & US-Dollar-Index (DXY) für Stufe-6-Test...")
    dxy_raw = yf.Ticker("DX-Y.NYB").history(period="180d", interval="1d")["Close"].dropna()
    dxy_raw.index = dxy_raw.index.tz_localize(None)
    dxy_sma50 = dxy_raw.rolling(50).mean()
    dxy_ok_daily = (dxy_raw < dxy_sma50).shift(1).fillna(True)

    daten_map: dict[str, pd.DataFrame] = {}
    for sym, cfg in ASSETS.items():
        df_1h = yf.Ticker(cfg["yf_ticker"]).history(
            period="90d",
            interval="1h",
            prepost=not cfg["is_crypto"],
        ).dropna()
        df_1h.index = df_1h.index.tz_localize(None)

        df_4h = generiere_pa_vp_signale(df_1h)
        close = df_4h["Close"]

        df_4h["EMA9"] = ema(close, 9)
        df_4h["EMA21"] = ema(close, 21)
        df_4h["SMA100"] = sma(close, 100)
        df_4h["RSI14"] = rsi(close, 14)
        df_4h["BB_LOW"] = bollinger_lower(close, 20, 1.5)
        df_4h["ATR_PCT"] = berechne_atr_serie(df_4h, 14)

        daily_close = df_1h["Close"].resample("1D").last().dropna()
        daily_ema21_prev = ema(daily_close, 21).shift(1)
        d1_map = daily_ema21_prev.reindex(df_4h.index.floor("D")).ffill()
        df_4h["D1_EMA21"] = d1_map.values
        df_4h["D1_OK"] = (df_4h["Close"] > df_4h["D1_EMA21"]).fillna(True)

        dxy_mapped = dxy_ok_daily.reindex(df_4h.index.floor("D")).ffill().fillna(True)
        df_4h["DXY_OK"] = dxy_mapped.values if cfg["dxy_filter"] else True

        daten_map[sym] = df_4h

    return daten_map


def simuliere_portfolio(daten_map: dict[str, pd.DataFrame], modus: str) -> dict:
    """
    modus:
      - 'stufe2': Aktueller Live-Stand (ATR 2.0x [1,5-4,5%], 50% TP ab +2,0%, D1-Filter)
      - 'stufe6': Stufe 2 + Pullback-Bremse (2 Kerzen über EMA21) + Bollinger ohne POC-Bremse
    """
    atr_mult, min_sl, max_sl = 2.0, 0.015, 0.045
    tp_trigger, tp_anteil = 0.020, 0.50

    gewichte = ziel_gewichtung()
    buckets = {
        k: {"cash": round(STARTKAPITAL * w, 2), "pos": None, "trades": 0}
        for k, w in gewichte.items()
    }

    alle_zeitstempel = sorted(set().union(*(df.index for df in daten_map.values())))
    letzte_kurse = {sym: float(df["Close"].iloc[0]) for sym, df in daten_map.items()}

    equity_curve = []
    abgeschlossene_pnls = []
    teilgewinne_count = 0
    asset_stats = defaultdict(lambda: {"pnl": 0.0, "trades": 0, "wins": 0})
    strat_stats = defaultdict(lambda: {"pnl": 0.0, "trades": 0, "wins": 0})

    for ts in alle_zeitstempel:
        trade_geschlossen = False

        for sym, df in daten_map.items():
            if ts not in df.index:
                continue
            idx_pos = df.index.get_loc(ts)
            if isinstance(idx_pos, slice):
                idx_pos = idx_pos.start
            if idx_pos < 105:
                letzte_kurse[sym] = float(df["Close"].iloc[idx_pos])
                continue

            row = df.iloc[idx_pos]
            prev = df.iloc[idx_pos - 1]
            prev2 = df.iloc[idx_pos - 2]
            o_p, h_p, l_p, c_p = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            letzte_kurse[sym] = c_p

            atr_pct = float(row["ATR_PCT"])
            dyn_sl_pct = min(max_sl, max(min_sl, atr_pct * atr_mult))
            size_faktor = min(1.0, max(0.45, ZIEL_ATR_PCT / atr_pct)) if atr_pct > 0 else 1.0

            poc_ok = c_p > float(row["POC"]) if pd.notna(row["POC"]) else True
            delta_ok = float(row["Delta"]) > 0 if pd.notna(row["Delta"]) else True
            d1_ok = bool(row["D1_OK"])
            makro_ok = bool(row["DXY_OK"])
            basis_filter = poc_ok and delta_ok and d1_ok and makro_ok

            ema_cross = (prev["EMA9"] <= prev["EMA21"]) and (row["EMA9"] > row["EMA21"])

            if modus == "stufe2":
                ema_pullback = (
                    c_p > row["SMA100"]
                    and row["EMA9"] > row["EMA21"]
                    and prev["Close"] <= prev["EMA21"]
                    and c_p > row["EMA21"]
                )
                bb_kauf = (
                    (c_p > row["SMA100"])
                    and (prev["Close"] <= prev["BB_LOW"])
                    and (c_p > row["BB_LOW"])
                    and basis_filter
                )
            else:  # stufe6
                ema_pullback = (
                    c_p > row["SMA100"]
                    and row["EMA9"] > row["EMA21"]
                    and row["EMA9"] > prev["EMA9"]
                    and prev2["Close"] <= prev2["EMA21"]
                    and prev["Close"] > prev["EMA21"]
                    and c_p > row["EMA21"]
                )
                bb_kauf = (
                    (c_p > row["SMA100"])
                    and (prev["Close"] <= prev["BB_LOW"])
                    and (c_p > row["BB_LOW"])
                    and delta_ok
                    and d1_ok
                    and makro_ok
                )

            strat_signale = {
                "Fast EMA (9/21)": (
                    (ema_cross or ema_pullback) and basis_filter,
                    (prev["EMA9"] >= prev["EMA21"]) and (row["EMA9"] < row["EMA21"]),
                ),
                "RSI Momentum": (
                    (c_p > row["SMA100"]) and (prev["RSI14"] <= 42) and (row["RSI14"] > 42) and basis_filter,
                    (prev["RSI14"] >= 75) and (row["RSI14"] < 75),
                ),
                "Bollinger Rebound": (
                    bb_kauf,
                    c_p < row["SMA100"],
                ),
            }

            for strat_name, (kauf_sig, verkauf_sig) in strat_signale.items():
                key = f"{sym} | {strat_name}"
                b = buckets[key]
                pos = b["pos"]

                if pos is not None:
                    if l_p <= pos["sl"]:
                        exit_p = min(o_p, pos["sl"]) * (1 - GEBUEHR_PCT)
                        erloes = pos["units"] * exit_p
                        pnl = erloes - pos["investiert"]
                        b["cash"] += erloes
                        b["pos"] = None
                        b["trades"] += 1
                        abgeschlossene_pnls.append(pnl)
                        asset_stats[sym]["pnl"] += pnl
                        asset_stats[sym]["trades"] += 1
                        if pnl > 0:
                            asset_stats[sym]["wins"] += 1
                        strat_stats[strat_name]["pnl"] += pnl
                        strat_stats[strat_name]["trades"] += 1
                        if pnl > 0:
                            strat_stats[strat_name]["wins"] += 1
                        trade_geschlossen = True
                        continue

                    if not pos["tp_done"] and h_p >= pos["entry"] * (1 + tp_trigger):
                        tp_kurs = max(o_p, pos["entry"] * (1 + tp_trigger)) * (1 - GEBUEHR_PCT)
                        verkauf_units = pos["units"] * tp_anteil
                        teil_invest = pos["investiert"] * tp_anteil
                        erloes = verkauf_units * tp_kurs
                        pnl = erloes - teil_invest

                        b["cash"] += erloes
                        b["trades"] += 1
                        pos["units"] -= verkauf_units
                        pos["investiert"] -= teil_invest
                        pos["tp_done"] = True
                        pos["sl"] = max(pos["sl"], pos["entry"] * 1.0015)
                        abgeschlossene_pnls.append(pnl)
                        asset_stats[sym]["pnl"] += pnl
                        asset_stats[sym]["trades"] += 1
                        asset_stats[sym]["wins"] += 1
                        strat_stats[strat_name]["pnl"] += pnl
                        strat_stats[strat_name]["trades"] += 1
                        strat_stats[strat_name]["wins"] += 1
                        teilgewinne_count += 1

                    if verkauf_sig:
                        exit_p = c_p * (1 - GEBUEHR_PCT)
                        erloes = pos["units"] * exit_p
                        pnl = erloes - pos["investiert"]
                        b["cash"] += erloes
                        b["pos"] = None
                        b["trades"] += 1
                        abgeschlossene_pnls.append(pnl)
                        asset_stats[sym]["pnl"] += pnl
                        asset_stats[sym]["trades"] += 1
                        if pnl > 0:
                            asset_stats[sym]["wins"] += 1
                        strat_stats[strat_name]["pnl"] += pnl
                        strat_stats[strat_name]["trades"] += 1
                        if pnl > 0:
                            strat_stats[strat_name]["wins"] += 1
                        trade_geschlossen = True
                    else:
                        neuer_sl = c_p * (1 - pos["sl_pct"])
                        if neuer_sl > pos["sl"]:
                            pos["sl"] = neuer_sl

                elif kauf_sig and b["cash"] >= 25.0:
                    budget = b["cash"] * size_faktor * 0.995
                    entry_p = c_p * (1 + GEBUEHR_PCT)
                    units = budget / entry_p
                    b["cash"] -= budget
                    b["pos"] = {
                        "entry": entry_p,
                        "units": units,
                        "investiert": budget,
                        "sl": entry_p * (1 - dyn_sl_pct),
                        "sl_pct": dyn_sl_pct,
                        "tp_done": False,
                    }

        if trade_geschlossen:
            freie_keys = [k for k, b in buckets.items() if b["pos"] is None]
            if len(freie_keys) >= 2:
                freies_cash = sum(buckets[k]["cash"] for k in freie_keys)
                summe_w = sum(gewichte[k] for k in freie_keys) or 1.0
                for k in freie_keys:
                    buckets[k]["cash"] = freies_cash * (gewichte[k] / summe_w)

        ges_wert = 0.0
        for k, b in buckets.items():
            sym_k = k.split(" | ")[0]
            if b["pos"] is not None:
                ges_wert += b["pos"]["units"] * letzte_kurse[sym_k] + b["cash"]
            else:
                ges_wert += b["cash"]
        equity_curve.append((ts.strftime("%d.%m %H:%M"), round(ges_wert, 2)))

    endkapital = equity_curve[-1][1] if equity_curve else STARTKAPITAL
    nettogewinn = endkapital - STARTKAPITAL
    rendite_pct = (nettogewinn / STARTKAPITAL) * 100

    wins = [p for p in abgeschlossene_pnls if p > 0]
    losses = [p for p in abgeschlossene_pnls if p <= 0]
    win_rate = (len(wins) / len(abgeschlossene_pnls)) * 100 if abgeschlossene_pnls else 0.0
    profit_faktor = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 9.99

    werte = [v for _, v in equity_curve]
    peak = STARTKAPITAL
    max_dd = 0.0
    for w in werte:
        if w > peak:
            peak = w
        dd = ((w - peak) / peak) * 100
        if dd < max_dd:
            max_dd = dd

    return {
        "endkapital": round(endkapital, 2),
        "nettogewinn": round(nettogewinn, 2),
        "rendite_pct": round(rendite_pct, 2),
        "trades": len(abgeschlossene_pnls),
        "teilgewinne": teilgewinne_count,
        "win_rate": round(win_rate, 1),
        "profit_faktor": round(profit_faktor, 2),
        "max_dd_pct": round(max_dd, 2),
        "equity": equity_curve,
        "asset_stats": dict(asset_stats),
        "strat_stats": dict(strat_stats),
    }


def schreibe_vergleichs_html(s2: dict, s6: dict):
    s2_vals = json.dumps([x[1] for x in s2["equity"]])
    s6_vals = json.dumps([x[1] for x in s6["equity"]])

    html = f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<title>90-Tage Backtest: Stufe 2 vs. Stufe 6</title>
<style>
  body {{ background:#080c14; color:#f1f5f9; font-family:Inter,system-ui,sans-serif; padding:24px; }}
  h1 {{ color:#38bdf8; margin-bottom:6px; }}
  .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:16px 0; }}
  .card {{ background:#0e1522; border:1px solid #1e293b; border-radius:8px; padding:12px; }}
  .lbl {{ color:#94a3b8; font-size:12px; }}
  .val {{ font-size:20px; font-weight:700; margin-top:4px; color:#10b981; }}
  canvas {{ width:100%; height:420px; background:#070b12; border:1px solid #1e293b; border-radius:8px; }}
</style>
</head>
<body>
  <h1>90-Tage Portfolio-Backtest (90.000 $ Startkapital • inkl. 0,05 % Gebühren)</h1>
  <div style="color:#94a3b8;">Grün = Stufe 6 (2-Kerzen Pullback-Bremse + Bollinger Rebound aktiv) | Grau = Stufe 2</div>
  <div class="grid">
    <div class="card"><div class="lbl">Stufe-6 Endkapital</div><div class="val">{s6['endkapital']:,.2f} $ ({s6['rendite_pct']:+.2f} %)</div></div>
    <div class="card"><div class="lbl">Trefferquote (S6 vs. S2)</div><div class="val">{s6['win_rate']} % vs. {s2['win_rate']} %</div></div>
    <div class="card"><div class="lbl">Profit-Faktor</div><div class="val">{s6['profit_faktor']} (S2: {s2['profit_faktor']})</div></div>
    <div class="card"><div class="lbl">Max. Drawdown</div><div class="val" style="color:#fbbf24;">{s6['max_dd_pct']} % (S2: {s2['max_dd_pct']} %)</div></div>
  </div>
  <canvas id="c"></canvas>
<script>
  const s2V = {s2_vals}, s6V = {s6_vals};
  const cv = document.getElementById('c');
  cv.width = cv.clientWidth * 2; cv.height = 840;
  const ctx = cv.getContext('2d'); ctx.scale(2, 2);
  const W = cv.clientWidth, H = 420, pad = 55;
  const all = [...s2V, ...s6V];
  const minV = Math.min(...all) * 0.998, maxV = Math.max(...all) * 1.002;
  const xOf = i => pad + (i / (s6V.length - 1)) * (W - pad - 20);
  const yOf = v => H - 30 - ((v - minV) / (maxV - minV)) * (H - 55);

  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  for (let i = 0; i <= 5; i++) {{
    const v = minV + (i / 5) * (maxV - minV);
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - 20, y); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.font = '11px sans-serif';
    ctx.fillText(Math.round(v).toLocaleString('de-DE') + ' $', 6, y + 4);
  }}
  function drawLine(arr, col, w) {{
    ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
    arr.forEach((v, i) => i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v)));
    ctx.stroke();
  }}
  drawLine(s2V, '#64748b', 1.8);
  drawLine(s6V, '#10b981', 2.6);
</script>
</body>
</html>"""
    with open("portfolio_equity.html", "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    daten_map = lade_backtest_daten()
    s2_res = simuliere_portfolio(daten_map, modus="stufe2")
    s6_res = simuliere_portfolio(daten_map, modus="stufe6")
    schreibe_vergleichs_html(s2_res, s6_res)

    print("\n" + "=" * 82)
    print("90-TAGE VERGLEICH: STUFE 2 (AKTUELL) VS. STUFE 6 (PULLBACK-BREMSE + BB)")
    print("=" * 82)
    print(f"{'Kennzahl':<26} | {'Stufe 2 (Aktuell)':>24} | {'Stufe 6 (Feinschliff)':>24}")
    print("-" * 82)
    print(f"{'Endkapital':<26} | {s2_res['endkapital']:>22,.2f} $ | {s6_res['endkapital']:>22,.2f} $")
    print(f"{'Nettogewinn ($)':<26} | {s2_res['nettogewinn']:>+22,.2f} $ | {s6_res['nettogewinn']:>+22,.2f} $")
    print(f"{'Rendite (90 Tage)':<26} | {s2_res['rendite_pct']:>+22.2f} % | {s6_res['rendite_pct']:>+22.2f} %")
    print(f"{'Trefferquote':<26} | {s2_res['win_rate']:>22.1f} % | {s6_res['win_rate']:>22.1f} %")
    print(f"{'Profit-Faktor':<26} | {s2_res['profit_faktor']:>24.2f} | {s6_res['profit_faktor']:>24.2f}")
    print(f"{'Max. Drawdown':<26} | {s2_res['max_dd_pct']:>22.2f} % | {s6_res['max_dd_pct']:>22.2f} %")
    print(f"{'Trades / Teilgewinne':<26} | {s2_res['trades']:>17} / {s2_res['teilgewinne']:>4} | {s6_res['trades']:>17} / {s6_res['teilgewinne']:>4}")

    print("\n" + "-" * 82)
    print("DIAGNOSE PRO MARKT (STUFE 2 vs. STUFE 6)")
    print("-" * 82)
    for sym in ASSETS:
        a2 = s2_res["asset_stats"].get(sym, {"pnl": 0.0, "trades": 0, "wins": 0})
        a6 = s6_res["asset_stats"].get(sym, {"pnl": 0.0, "trades": 0, "wins": 0})
        print(f"• {sym:<10} | S2: {a2['pnl']:>+8.2f} $ ({a2['trades']:>2} Tr) | S6: {a6['pnl']:>+8.2f} $ ({a6['trades']:>2} Tr)")

    print("\n" + "-" * 82)
    print("DIAGNOSE PRO STRATEGIE (STUFE 2 vs. STUFE 6)")
    print("-" * 82)
    for st in STRATEGIE_GEWICHTUNG:
        st2 = s2_res["strat_stats"].get(st, {"pnl": 0.0, "trades": 0, "wins": 0})
        st6 = s6_res["strat_stats"].get(st, {"pnl": 0.0, "trades": 0, "wins": 0})
        print(f"• {st:<20} | S2: {st2['pnl']:>+8.2f} $ ({st2['trades']:>2} Tr) | S6: {st6['pnl']:>+8.2f} $ ({st6['trades']:>2} Tr)")
    print("=" * 82)