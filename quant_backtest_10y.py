from collections import defaultdict
import json
import math
import numpy as np
import pandas as pd
import yfinance as yf

STARTKAPITAL = 90_000.0
GEBUEHR_PCT = 0.0005          # 0,05 % Gebühren + Slippage pro Ausführung
ZIEL_TAGES_VOLA = 0.008       # 0,8 % Ziel-Tagesvolatilität pro Trade
MAX_STRAT_EQUITY = 0.35       # Max. 35 % Eigenkapital pro Einzelstrategie
CATASTROPHE_VOLA_MULT = 3.5   # Weiter Katastrophen-Stop = 3,5x Tages-Vola (min. 5 %, max. 12 %)

CLUSTER_CAPS = {
    "TECH": 0.55,
    "CRYPTO": 0.45,
    "METALS": 0.50,
}

MARKT_CONFIG = {
    "QQQM (QQQ)": {"yf": "QQQ", "cluster": "TECH", "is_crypto": False},
    "NVDA":       {"yf": "NVDA", "cluster": "TECH", "is_crypto": False},
    "GLD":        {"yf": "GLD", "cluster": "METALS", "is_crypto": False},
    "SLV":        {"yf": "SLV", "cluster": "METALS", "is_crypto": False},
    "BTC/USD":    {"yf": "BTC-USD", "cluster": "CRYPTO", "is_crypto": True},
    "ETH/USD":    {"yf": "ETH-USD", "cluster": "CRYPTO", "is_crypto": True},
}

# Die 6 handverlesenen Bausteine (4x t > 2.7 + 2x Edelmetall-Trend)
AKTIVE_STRATEGIEN = [
    ("BTC/USD",    "TOM_26"),
    ("ETH/USD",    "TOM_26"),
    ("QQQM (QQQ)", "RSI2_MR"),
    ("NVDA",       "RSI2_MR"),
    ("GLD",        "TREND_DONCHIAN"),
    ("SLV",        "TREND_DONCHIAN"),
]


def berechne_wilder_rsi(close: pd.Series, n: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def lade_10j_daten() -> dict[str, pd.DataFrame]:
    print("Lade 10-Jahres-Tagesdaten (Daily) für Quant-Backtest v2...")
    daten: dict[str, pd.DataFrame] = {}

    for name, cfg in MARKT_CONFIG.items():
        df = yf.Ticker(cfg["yf"]).history(period="11y", interval="1d", auto_adjust=True)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = df.index.normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()

        df["RET"] = df["Close"].pct_change().fillna(0.0)
        df["VOL20"] = df["RET"].rolling(20).std().fillna(0.015).clip(lower=0.004)
        df["VOL_MED60"] = df["VOL20"].rolling(60).median().fillna(df["VOL20"])
        df["VOLA_OK"] = df["VOL20"] <= (df["VOL_MED60"] * 2.4)

        df["SMA50"] = df["Close"].rolling(50).mean()
        df["SMA200"] = df["Close"].rolling(200).mean()
        df["SMA5"] = df["Close"].rolling(5).mean()
        df["RSI2"] = berechne_wilder_rsi(df["Close"], 2)

        # Donchian-Kanal (strikt kausal über Vortage .shift(1))
        df["HIGH20_PREV"] = df["High"].rolling(20).max().shift(1)
        df["LOW10_PREV"] = df["Low"].rolling(10).min().shift(1)

        df["DOM"] = df.index.day
        daten[name] = df[df.index >= "2015-03-01"].copy()

    return daten


def extrahiere_signale(df: pd.DataFrame, strat_typ: str) -> tuple[pd.Series, pd.Series, int]:
    """Liefert (entry, exit, max_haltedauer_tage)."""
    if strat_typ == "TOM_26":
        # Krypto Turn-of-the-Month (-1T optimiert): 26. Close rein -> 2. Close raus
        ent = df["DOM"] == 26
        ex = df["DOM"] == 2
        return ent.astype(bool), ex.astype(bool), 9

    if strat_typ == "RSI2_MR":
        # Tech Short-Term Mean Reversion im Aufwärtstrend
        ent = (df["Close"] > df["SMA200"]) & (df["RSI2"] < 20.0) & df["VOLA_OK"]
        ex = (df["Close"] > df["SMA5"]) | (df["RSI2"] > 70.0)
        return ent.astype(bool), ex.astype(bool), 8

    if strat_typ == "TREND_DONCHIAN":
        # Edelmetall-Trendfolger: 20-Tage-Ausbruch im intakten Aufwärtstrend -> Exit unter 10-Tage-Tief
        ent = (df["Close"] > df["SMA200"]) & (df["SMA50"] > df["SMA200"]) & (df["Close"] > df["HIGH20_PREV"])
        ex = (df["Close"] < df["LOW10_PREV"]) | (df["Close"] < df["SMA50"])
        return ent.astype(bool), ex.astype(bool), 120

    raise ValueError(f"Unbekannter Strategietyp: {strat_typ}")


def simuliere_quant_portfolio(
    daten_map: dict[str, pd.DataFrame],
    strategie_liste: list[tuple[str, str]],
    mit_katastrophen_stop: bool = False,
) -> dict:
    signale_cache = {}
    for sym, strat_typ in strategie_liste:
        signale_cache[(sym, strat_typ)] = extrahiere_signale(daten_map[sym], strat_typ)

    alle_tage = sorted(
        set().union(*(df[df.index >= "2016-01-01"].index for df in daten_map.values()))
    )

    cash = STARTKAPITAL
    offene_pos: dict[tuple[str, str], dict] = {}
    letzte_kurse = {sym: float(df["Close"].iloc[0]) for sym, df in daten_map.items()}

    equity_hist: list[tuple[pd.Timestamp, float]] = []
    peak_equity = STARTKAPITAL
    abgeschlossene_pnls = []
    stop_ausloesungen = 0
    strat_pnl = defaultdict(lambda: {"pnl": 0.0, "trades": 0, "wins": 0})

    for dt in alle_tage:
        for sym, df in daten_map.items():
            if dt in df.index:
                letzte_kurse[sym] = float(df.loc[dt, "Close"])

        # 1. Ausstiege prüfen
        for key in list(offene_pos.keys()):
            sym, strat_typ = key
            df = daten_map[sym]
            if dt not in df.index:
                continue

            pos = offene_pos[key]
            pos["tage"] += 1
            row = df.loc[dt]
            o_p, l_p, c_p = float(row["Open"]), float(row["Low"]), float(row["Close"])
            _, ex_s, max_tage = signale_cache[key]

            exit_p = None
            if mit_katastrophen_stop and l_p <= pos["cat_stop"]:
                exit_p = min(o_p, pos["cat_stop"]) * (1.0 - GEBUEHR_PCT)
                stop_ausloesungen += 1
            elif bool(ex_s.loc[dt]) or pos["tage"] >= max_tage:
                exit_p = c_p * (1.0 - GEBUEHR_PCT)

            if exit_p is not None:
                erloes = pos["units"] * exit_p
                pnl = erloes - pos["investiert"]
                cash += erloes
                abgeschlossene_pnls.append(pnl)
                strat_pnl[f"{sym} | {strat_typ}"]["pnl"] += pnl
                strat_pnl[f"{sym} | {strat_typ}"]["trades"] += 1
                if pnl > 0:
                    strat_pnl[f"{sym} | {strat_typ}"]["wins"] += 1
                del offene_pos[key]

        # 2. Equity & Drawdown-Bremse
        pos_wert = sum(p["units"] * letzte_kurse[p["sym"]] for p in offene_pos.values())
        equity = cash + pos_wert
        if equity > peak_equity:
            peak_equity = equity
        curr_dd = (equity - peak_equity) / peak_equity
        dd_faktor = 0.5 if curr_dd <= -0.10 else 1.0

        # 3. Neue Einstiege
        for key in strategie_liste:
            if key in offene_pos:
                continue
            sym, strat_typ = key
            df = daten_map[sym]
            if dt not in df.index:
                continue

            ent_s, _, _ = signale_cache[key]
            if not bool(ent_s.loc[dt]):
                continue

            row = df.loc[dt]
            c_p = float(row["Close"])
            vol20 = float(row["VOL20"])
            cluster = MARKT_CONFIG[sym]["cluster"]

            poe_gewicht = min(MAX_STRAT_EQUITY, max(0.05, ZIEL_TAGES_VOLA / vol20)) * dd_faktor
            ziel_budget = equity * poe_gewicht

            cluster_belegt = sum(
                p["units"] * letzte_kurse[p["sym"]]
                for p in offene_pos.values()
                if MARKT_CONFIG[p["sym"]]["cluster"] == cluster
            )
            cluster_frei = max(0.0, (equity * CLUSTER_CAPS[cluster]) - cluster_belegt)

            budget = min(ziel_budget, cluster_frei, cash * 0.995)
            if budget < 250.0:
                continue

            entry_p = c_p * (1.0 + GEBUEHR_PCT)
            units = budget / entry_p
            cat_stop_pct = min(0.12, max(0.05, vol20 * CATASTROPHE_VOLA_MULT))

            cash -= budget
            offene_pos[key] = {
                "sym": sym,
                "entry": entry_p,
                "units": units,
                "investiert": budget,
                "cat_stop": entry_p * (1.0 - cat_stop_pct),
                "tage": 0,
            }

        end_pos_wert = sum(p["units"] * letzte_kurse[p["sym"]] for p in offene_pos.values())
        equity_hist.append((dt, round(cash + end_pos_wert, 2)))

    eq_df = pd.DataFrame(equity_hist, columns=["Datum", "Equity"]).set_index("Datum")
    endkapital = float(eq_df["Equity"].iloc[-1])
    gesamt_ret = ((endkapital / STARTKAPITAL) - 1.0) * 100.0
    jahre = max(0.5, (eq_df.index[-1] - eq_df.index[0]).days / 365.25)
    cagr = (((endkapital / STARTKAPITAL) ** (1.0 / jahre)) - 1.0) * 100.0

    daily_ret = eq_df["Equity"].pct_change().dropna()
    sharpe = (float(daily_ret.mean()) / float(daily_ret.std())) * math.sqrt(252) if daily_ret.std() > 0 else 0.0

    rolling_peak = eq_df["Equity"].cummax()
    dd_serie = ((eq_df["Equity"] - rolling_peak) / rolling_peak) * 100.0
    max_dd = float(dd_serie.min())

    wins = [p for p in abgeschlossene_pnls if p > 0]
    losses = [p for p in abgeschlossene_pnls if p <= 0]
    win_rate = (len(wins) / len(abgeschlossene_pnls)) * 100.0 if abgeschlossene_pnls else 0.0
    pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 9.99

    jahres_stats = {}
    for jahr, grp in eq_df.groupby(eq_df.index.year):
        j_start = float(grp["Equity"].iloc[0])
        j_end = float(grp["Equity"].iloc[-1])
        j_ret = ((j_end / j_start) - 1.0) * 100.0
        j_peak = grp["Equity"].cummax()
        j_dd = float((((grp["Equity"] - j_peak) / j_peak) * 100.0).min())
        jahres_stats[int(jahr)] = {"ret": round(j_ret, 2), "dd": round(j_dd, 2), "end": round(j_end, 2)}

    return {
        "endkapital": round(endkapital, 2),
        "gesamt_ret": round(gesamt_ret, 2),
        "cagr": round(cagr, 2),
        "sharpe": round(sharpe, 2),
        "max_dd": round(max_dd, 2),
        "trades": len(abgeschlossene_pnls),
        "stops": stop_ausloesungen,
        "win_rate": round(win_rate, 1),
        "pf": round(pf, 2),
        "jahre": jahres_stats,
        "strat_pnl": dict(strat_pnl),
        "eq_df": eq_df,
    }


def schreibe_html_report(poe: dict, cat: dict):
    w_poe = poe["eq_df"]["Equity"].resample("W").last().dropna()
    w_cat = cat["eq_df"]["Equity"].resample("W").last().dropna()

    labels = json.dumps([d.strftime("%Y-%m") for d in w_poe.index])
    v_poe = json.dumps([round(float(x), 2) for x in w_poe.values])
    v_cat = json.dumps([round(float(x), 2) for x in w_cat.reindex(w_poe.index).ffill().values])

    html = f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<title>10-Jahres Quant-Backtest v2 (6 Kern-Bausteine)</title>
<style>
  body {{ background:#080c14; color:#f1f5f9; font-family:Inter,system-ui,sans-serif; padding:24px; }}
  h1 {{ color:#38bdf8; margin-bottom:4px; }}
  .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:16px 0; }}
  .card {{ background:#0e1522; border:1px solid #1e293b; border-radius:8px; padding:12px; }}
  .lbl {{ color:#94a3b8; font-size:12px; }}
  .val {{ font-size:20px; font-weight:700; margin-top:4px; }}
  canvas {{ width:100%; height:440px; background:#070b12; border:1px solid #1e293b; border-radius:8px; }}
</style>
</head>
<body>
  <h1>10-Jahres Quant-Backtest v2 (4x t>2.7 + GLD/SLV Donchian-Trend)</h1>
  <div style="color:#94a3b8;">Grün = Ohne Stop (PoE pur) | Blau = Mit weitem Katastrophen-Stop (3,5x Vola / 5–12 %)</div>
  <div class="grid">
    <div class="card"><div class="lbl">Endkapital (PoE vs. Cat-Stop)</div><div class="val" style="color:#10b981;">{poe['endkapital']:,.0f} $ <span style="font-size:13px;color:#38bdf8;">vs. {cat['endkapital']:,.0f} $</span></div></div>
    <div class="card"><div class="lbl">CAGR pro Jahr</div><div class="val" style="color:#38bdf8;">{poe['cagr']:+.2f} % <span style="font-size:13px;color:#94a3b8;">(Cat: {cat['cagr']:+.2f} %)</span></div></div>
    <div class="card"><div class="lbl">Sharpe / Profit-Faktor</div><div class="val" style="color:#fbbf24;">{poe['sharpe']} / {poe['pf']}</div></div>
    <div class="card"><div class="lbl">Max. Drawdown (10 Jahre)</div><div class="val" style="color:#f43f5e;">{poe['max_dd']} % <span style="font-size:13px;color:#38bdf8;">(Cat: {cat['max_dd']} %)</span></div></div>
  </div>
  <canvas id="c"></canvas>
<script>
  const poeV = {v_poe}, catV = {v_cat}, lbls = {labels};
  const cv = document.getElementById('c');
  cv.width = cv.clientWidth * 2; cv.height = 880;
  const ctx = cv.getContext('2d'); ctx.scale(2, 2);
  const W = cv.clientWidth, H = 440, pad = 68;
  const all = [...poeV, ...catV];
  const minV = Math.min(...all) * 0.96, maxV = Math.max(...all) * 1.04;
  const xOf = i => pad + (i / (poeV.length - 1)) * (W - pad - 20);
  const yOf = v => H - 32 - ((v - minV) / (maxV - minV)) * (H - 56);

  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  for (let i = 0; i <= 5; i++) {{
    const v = minV + (i / 5) * (maxV - minV);
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - 20, y); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.font = '11px sans-serif';
    ctx.fillText(Math.round(v).toLocaleString('de-DE') + ' $', 6, y + 4);
  }}
  for (let i = 0; i < lbls.length; i += Math.max(1, Math.floor(lbls.length / 10))) {{
    ctx.fillStyle = '#64748b'; ctx.font = '10px sans-serif';
    ctx.fillText(lbls[i], xOf(i) - 18, H - 10);
  }}
  function drawLine(arr, col, w) {{
    ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
    arr.forEach((v, i) => i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v)));
    ctx.stroke();
  }}
  drawLine(poeV, '#10b981', 2.4);
  drawLine(catV, '#38bdf8', 2.0);
</script>
</body>
</html>"""
    with open("quant_backtest_10y.html", "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    daten = lade_10j_daten()
    poe_res = simuliere_quant_portfolio(daten, AKTIVE_STRATEGIEN, mit_katastrophen_stop=False)
    cat_res = simuliere_quant_portfolio(daten, AKTIVE_STRATEGIEN, mit_katastrophen_stop=True)
    schreibe_html_report(poe_res, cat_res)

    print("\n" + "=" * 106)
    print("10-JAHRES QUANT-BACKTEST v2 (6 KERN-BAUSTEINE): POE PUR VS. WEITER KATASTROPHEN-STOP (3,5x VOLA)")
    print("=" * 106)
    print(f"{'Kennzahl':<28} | {'Percent-of-Equity (Pur)':>34} | {'Mit Katastrophen-Stop (5–12%)':>34}")
    print("-" * 106)
    print(f"{'Endkapital (Start 90.000 $)':<28} | {poe_res['endkapital']:>32,.2f} $ | {cat_res['endkapital']:>32,.2f} $")
    print(f"{'Gesamtrendite (10 Jahre)':<28} | {poe_res['gesamt_ret']:>+32.2f} % | {cat_res['gesamt_ret']:>+32.2f} %")
    print(f"{'CAGR (Rendite pro Jahr)':<28} | {poe_res['cagr']:>+32.2f} % | {cat_res['cagr']:>+32.2f} %")
    print(f"{'Sharpe Ratio':<28} | {poe_res['sharpe']:>34.2f} | {cat_res['sharpe']:>34.2f}")
    print(f"{'Profit-Faktor':<28} | {poe_res['pf']:>34.2f} | {cat_res['pf']:>34.2f}")
    print(f"{'Trefferquote / Trades':<28} | {poe_res['win_rate']:>21.1f} % ({poe_res['trades']:>4} Tr) | {cat_res['win_rate']:>21.1f} % ({cat_res['trades']:>4} Tr)")
    print(f"{'Katastrophen-Stops ausgelöst':<28} | {poe_res['stops']:>34} | {cat_res['stops']:>34}")
    print(f"{'Max. Drawdown (10 Jahre)':<28} | {poe_res['max_dd']:>32.2f} % | {cat_res['max_dd']:>32.2f} %")

    print("\n" + "-" * 106)
    print("EINZELJAHRE IM DETAIL (2016–2026)")
    print("-" * 106)
    for j in sorted(poe_res["jahre"].keys()):
        jp = poe_res["jahre"][j]
        jc = cat_res["jahre"][j]
        print(
            f"  {j} | PoE: {jp['ret']:>+7.2f} % (DD {jp['dd']:>+6.2f} % | {jp['end']:>10,.0f} $) "
            f"| Cat-Stop: {jc['ret']:>+7.2f} % (DD {jc['dd']:>+6.2f} % | {jc['end']:>10,.0f} $)"
        )

    print("\n" + "-" * 106)
    print("BEITRAG PRO KERN-BAUSTEIN (POE PUR)")
    print("-" * 106)
    for k, st in sorted(poe_res["strat_pnl"].items(), key=lambda x: x[1]["pnl"], reverse=True):
        wr = (st["wins"] / st["trades"] * 100.0) if st["trades"] > 0 else 0.0
        print(f"• {k:<28} | Nettogewinn: {st['pnl']:>+11,.2f} $ | Trades: {st['trades']:>4} | Win-Rate: {wr:>5.1f} %")
    print("=" * 106)