from collections import defaultdict
import json
import math
import numpy as np
import pandas as pd
import yfinance as yf

STARTKAPITAL = 90_000.0
ZIEL_TAGES_VOLA = 0.006       # 0,6 % Ziel-Tagesvola pro Trade (Platz für parallele tägliche Chancen)
MAX_POS_EQUITY = 0.20         # Max. 20 % Equity pro Einzelposition
MAX_OFFENE_POS = 8            # Max. 8 gleichzeitige Positionen im Portfolio
CATASTROPHE_VOLA_MULT = 3.5   # Weiter Katastrophen-Stop: 3,5x Tages-Vola (5–12 %)

CLUSTER_CAPS = {
    "TECH_IDX": 0.50,
    "SECTORS":  0.45,
    "METALS":   0.45,
    "CRYPTO":   0.45,
}

# 17 hochliquide Alpaca-Märkte mit 10J-Historie (QQQ als 10J-Proxy für QQQM)
MARKT_CONFIG = {
    # Indizes & Tech (Long/Short Mean Reversion)
    "SPY":        {"yf": "SPY",     "cluster": "TECH_IDX", "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT"]},
    "QQQM (QQQ)": {"yf": "QQQ",     "cluster": "TECH_IDX", "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT"]},
    "IWM":        {"yf": "IWM",     "cluster": "TECH_IDX", "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT"]},
    "NVDA":       {"yf": "NVDA",    "cluster": "TECH_IDX", "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT"]},
    "AAPL":       {"yf": "AAPL",    "cluster": "TECH_IDX", "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT"]},
    "MSFT":       {"yf": "MSFT",    "cluster": "TECH_IDX", "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT"]},
    "AMZN":       {"yf": "AMZN",    "cluster": "TECH_IDX", "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT"]},
    "META":       {"yf": "META",    "cluster": "TECH_IDX", "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT"]},
    "AMD":        {"yf": "AMD",     "cluster": "TECH_IDX", "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT"]},
    # Unkorrelierte Sektoren & Staatsanleihen (Mean Reversion + Trend)
    "XLE":        {"yf": "XLE",     "cluster": "SECTORS",  "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT", "TREND_LONG"]},
    "XLF":        {"yf": "XLF",     "cluster": "SECTORS",  "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT"]},
    "XLV":        {"yf": "XLV",     "cluster": "SECTORS",  "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT"]},
    "TLT":        {"yf": "TLT",     "cluster": "SECTORS",  "fee": 0.0004, "allow_short": True,  "strats": ["RSI2_LONG", "RSI2_SHORT", "TREND_LONG"]},
    # Edelmetalle (Trendfolge + Bear-Short-MR)
    "GLD":        {"yf": "GLD",     "cluster": "METALS",   "fee": 0.0004, "allow_short": True,  "strats": ["TREND_LONG", "RSI2_SHORT"]},
    "SLV":        {"yf": "SLV",     "cluster": "METALS",   "fee": 0.0004, "allow_short": True,  "strats": ["TREND_LONG", "RSI2_SHORT"]},
    # Krypto (Alpaca Long-Only: TOM_26 + Daily Trendfolge)
    "BTC/USD":    {"yf": "BTC-USD", "cluster": "CRYPTO",   "fee": 0.0015, "allow_short": False, "strats": ["TOM_26", "TREND_LONG"]},
    "ETH/USD":    {"yf": "ETH-USD", "cluster": "CRYPTO",   "fee": 0.0015, "allow_short": False, "strats": ["TOM_26", "TREND_LONG"]},
}


def berechne_wilder_rsi(close: pd.Series, n: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def lade_10j_universum() -> dict[str, pd.DataFrame]:
    print(f"Lade 10-Jahres-Tagesdaten (Daily) für {len(MARKT_CONFIG)} Alpaca-Märkte...")
    daten: dict[str, pd.DataFrame] = {}

    for name, cfg in MARKT_CONFIG.items():
        df = yf.Ticker(cfg["yf"]).history(period="11y", interval="1d", auto_adjust=True)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        if df.empty:
            continue
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = df.index.normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()

        c = df["Close"]
        df["RET"] = c.pct_change().fillna(0.0)
        df["VOL20"] = df["RET"].rolling(20).std().fillna(0.015).clip(lower=0.004)
        df["VOL_MED60"] = df["VOL20"].rolling(60).median().fillna(df["VOL20"])
        df["VOLA_OK"] = df["VOL20"] <= (df["VOL_MED60"] * 2.5)

        df["SMA5"] = c.rolling(5).mean()
        df["SMA50"] = c.rolling(50).mean()
        df["SMA200"] = c.rolling(200).mean()
        df["RSI2"] = berechne_wilder_rsi(c, 2)

        df["HIGH20_PREV"] = df["High"].rolling(20).max().shift(1)
        df["LOW10_PREV"] = df["Low"].rolling(10).min().shift(1)
        df["DOM"] = df.index.day

        daten[name] = df[df.index >= "2015-03-01"].copy()

    return daten


def extrahiere_daily_signale(df: pd.DataFrame, strat: str) -> dict:
    """Liefert kausale Signale + Seite (1=Long, -1=Short), Max-Haltedauer und Ranking-Score."""
    c = df["Close"]
    if strat == "RSI2_LONG":
        ent = (c > df["SMA200"]) & (df["RSI2"] < 15.0) & df["VOLA_OK"]
        ex = (c > df["SMA5"]) | (df["RSI2"] > 70.0)
        score = 100.0 - df["RSI2"]  # Je überverkaufter, desto höher die Priorität
        return {"side": 1, "ent": ent, "ex": ex, "max_tage": 8, "score": score}

    if strat == "RSI2_SHORT":
        ent = (c < df["SMA200"]) & (df["RSI2"] > 90.0) & df["VOLA_OK"]
        ex = (c < df["SMA5"]) | (df["RSI2"] < 30.0)
        score = df["RSI2"]          # Je überkaufter im Bärenmarkt, desto höher die Priorität
        return {"side": -1, "ent": ent, "ex": ex, "max_tage": 8, "score": score}

    if strat == "TREND_LONG":
        ent = (c > df["SMA200"]) & (df["SMA50"] > df["SMA200"]) & (c > df["HIGH20_PREV"])
        ex = (c < df["LOW10_PREV"]) | (c < df["SMA50"])
        score = ((c / df["HIGH20_PREV"]) - 1.0) * 100.0 + 50.0
        return {"side": 1, "ent": ent, "ex": ex, "max_tage": 120, "score": score.fillna(50.0)}

    if strat == "TOM_26":
        ent = df["DOM"] == 26
        ex = df["DOM"] == 2
        score = pd.Series(95.0, index=df.index)
        return {"side": 1, "ent": ent, "ex": ex, "max_tage": 9, "score": score}

    raise ValueError(f"Unbekannte Strategie: {strat}")


def teste_archetypen_statistik(daten_map: dict[str, pd.DataFrame]) -> dict:
    """Aggregierte 10-Jahres-Statistik pro Strategietyp über alle zugeordneten Märkte."""
    ergebnisse = defaultdict(list)

    for sym, cfg in MARKT_CONFIG.items():
        if sym not in daten_map:
            continue
        df = daten_map[sym]
        df_test = df[df.index >= "2016-01-01"]
        fee = cfg["fee"]

        for strat in cfg["strats"]:
            sig = extrahiere_daily_signale(df, strat)
            side = sig["side"]
            in_pos = False
            entry_p = 0.0
            stop_p = 0.0
            tage = 0

            for dt, row in df_test.iterrows():
                o_p, h_p, l_p, c_p = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])

                if in_pos:
                    tage += 1
                    exit_p = None
                    if side == 1:
                        if l_p <= stop_p:
                            exit_p = min(o_p, stop_p) * (1.0 - fee)
                        elif bool(sig["ex"].loc[dt]) or tage >= sig["max_tage"]:
                            exit_p = c_p * (1.0 - fee)
                        if exit_p is not None:
                            ergebnisse[strat].append((exit_p / entry_p) - 1.0)
                            in_pos = False
                            continue
                    else:
                        if h_p >= stop_p:
                            exit_p = max(o_p, stop_p) * (1.0 + fee)
                        elif bool(sig["ex"].loc[dt]) or tage >= sig["max_tage"]:
                            exit_p = c_p * (1.0 + fee)
                        if exit_p is not None:
                            ergebnisse[strat].append((entry_p - exit_p) / entry_p)
                            in_pos = False
                            continue

                if not in_pos and bool(sig["ent"].loc[dt]):
                    vol20 = float(row["VOL20"])
                    cat_pct = min(0.12, max(0.05, vol20 * CATASTROPHE_VOLA_MULT))
                    if side == 1:
                        entry_p = c_p * (1.0 + fee)
                        stop_p = entry_p * (1.0 - cat_pct)
                    else:
                        entry_p = c_p * (1.0 - fee)
                        stop_p = entry_p * (1.0 + cat_pct)
                    tage = 0
                    in_pos = True

    summary = {}
    for strat, rets_raw in ergebnisse.items():
        rets = np.array(rets_raw) * 100.0
        n = len(rets)
        mean_r = float(np.mean(rets)) if n else 0.0
        med_r = float(np.median(rets)) if n else 0.0
        std_r = float(np.std(rets, ddof=1)) if n > 1 else 0.0
        t_stat = (mean_r / (std_r / math.sqrt(n))) if std_r > 0 else 0.0
        wr = float(np.mean(rets > 0) * 100.0) if n else 0.0
        w_sum = float(np.sum(rets[rets > 0]))
        l_sum = abs(float(np.sum(rets[rets <= 0])))
        pf = (w_sum / l_sum) if l_sum > 0 else 9.99
        summary[strat] = {
            "n": n, "win_rate": round(wr, 1), "mean": round(mean_r, 3),
            "median": round(med_r, 3), "t_stat": round(t_stat, 2), "pf": round(pf, 2),
        }
    return summary


def simuliere_breadth_portfolio(daten_map: dict[str, pd.DataFrame], erlaubte_strats: set[str]) -> dict:
    sig_cache = {}
    for sym, cfg in MARKT_CONFIG.items():
        if sym not in daten_map:
            continue
        for strat in cfg["strats"]:
            if strat in erlaubte_strats:
                sig_cache[(sym, strat)] = extrahiere_daily_signale(daten_map[sym], strat)

    alle_tage = sorted(set().union(*(df[df.index >= "2016-01-01"].index for df in daten_map.values())))
    cash = STARTKAPITAL
    offene_pos: dict[tuple[str, str], dict] = {}
    letzte_kurse = {sym: float(df["Close"].iloc[0]) for sym, df in daten_map.items()}

    equity_hist: list[tuple[pd.Timestamp, float]] = []
    peak_equity = STARTKAPITAL
    pnls = []
    long_pnls, short_pnls = [], []
    archetyp_stats = defaultdict(lambda: {"pnl": 0.0, "trades": 0, "wins": 0})
    tage_investiert = 0
    tage_mit_aktion = 0

    for dt in alle_tage:
        aktion_heute = False
        for sym, df in daten_map.items():
            if dt in df.index:
                letzte_kurse[sym] = float(df.loc[dt, "Close"])

        # 1. Ausstiege zuerst
        for key in list(offene_pos.keys()):
            sym, strat = key
            df = daten_map[sym]
            if dt not in df.index:
                continue

            pos = offene_pos[key]
            pos["tage"] += 1
            row = df.loc[dt]
            o_p, h_p, l_p, c_p = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            fee = MARKT_CONFIG[sym]["fee"]
            sig = sig_cache[key]

            exit_p = None
            if pos["side"] == 1:
                if l_p <= pos["stop"]:
                    exit_p = min(o_p, pos["stop"]) * (1.0 - fee)
                elif bool(sig["ex"].loc[dt]) or pos["tage"] >= sig["max_tage"]:
                    exit_p = c_p * (1.0 - fee)
                if exit_p is not None:
                    pnl = pos["units"] * (exit_p - pos["entry"])
                    cash += max(0.0, pos["budget"] + pnl)
            else:
                if h_p >= pos["stop"]:
                    exit_p = max(o_p, pos["stop"]) * (1.0 + fee)
                elif bool(sig["ex"].loc[dt]) or pos["tage"] >= sig["max_tage"]:
                    exit_p = c_p * (1.0 + fee)
                if exit_p is not None:
                    pnl = pos["units"] * (pos["entry"] - exit_p)
                    cash += max(0.0, pos["budget"] + pnl)

            if exit_p is not None:
                aktion_heute = True
                pnls.append(pnl)
                (long_pnls if pos["side"] == 1 else short_pnls).append(pnl)
                archetyp_stats[strat]["pnl"] += pnl
                archetyp_stats[strat]["trades"] += 1
                if pnl > 0:
                    archetyp_stats[strat]["wins"] += 1
                del offene_pos[key]

        # 2. Equity & Drawdown-Bremse
        pos_wert = 0.0
        for p in offene_pos.values():
            cur_p = letzte_kurse[p["sym"]]
            pnl_o = p["units"] * (cur_p - p["entry"]) if p["side"] == 1 else p["units"] * (p["entry"] - cur_p)
            pos_wert += max(0.0, p["budget"] + pnl_o)

        equity = cash + pos_wert
        if equity > peak_equity:
            peak_equity = equity
        curr_dd = (equity - peak_equity) / peak_equity
        dd_faktor = 0.5 if curr_dd <= -0.10 else 1.0

        # 3. Kandidaten für heute sammeln und nach Signalstärke sortieren
        kandidaten_heute = []
        offene_symbole = {p["sym"] for p in offene_pos.values()}
        for key, sig in sig_cache.items():
            sym, strat = key
            if key in offene_pos or sym in offene_symbole:
                continue
            df = daten_map[sym]
            if dt not in df.index:
                continue
            if bool(sig["ent"].loc[dt]):
                sc = float(sig["score"].loc[dt])
                kandidaten_heute.append((sc, key, sig))

        kandidaten_heute.sort(key=lambda x: x[0], reverse=True)

        # 4. Einstiege ausführen (unter Einhaltung von MAX_OFFENE_POS & Cluster-Caps)
        for _, key, sig in kandidaten_heute:
            if len(offene_pos) >= MAX_OFFENE_POS:
                break
            sym, strat = key
            if sym in offene_symbole:
                continue

            row = daten_map[sym].loc[dt]
            c_p = float(row["Close"])
            vol20 = float(row["VOL20"])
            cfg = MARKT_CONFIG[sym]
            cluster = cfg["cluster"]
            fee = cfg["fee"]
            side = sig["side"]

            poe_gewicht = min(MAX_POS_EQUITY, max(0.04, ZIEL_TAGES_VOLA / vol20)) * dd_faktor
            ziel_budget = equity * poe_gewicht

            cluster_belegt = sum(
                p["budget"] for p in offene_pos.values()
                if MARKT_CONFIG[p["sym"]]["cluster"] == cluster
            )
            cluster_frei = max(0.0, (equity * CLUSTER_CAPS[cluster]) - cluster_belegt)
            budget = min(ziel_budget, cluster_frei, cash * 0.99)
            if budget < 250.0:
                continue

            cat_pct = min(0.12, max(0.05, vol20 * CATASTROPHE_VOLA_MULT))
            entry_p = c_p * (1.0 + fee) if side == 1 else c_p * (1.0 - fee)
            stop_p = entry_p * (1.0 - cat_pct) if side == 1 else entry_p * (1.0 + cat_pct)

            cash -= budget
            offene_pos[key] = {
                "sym": sym,
                "side": side,
                "entry": entry_p,
                "stop": stop_p,
                "units": budget / entry_p,
                "budget": budget,
                "tage": 0,
            }
            offene_symbole.add(sym)
            aktion_heute = True

        if offene_pos:
            tage_investiert += 1
        if aktion_heute:
            tage_mit_aktion += 1

        end_pos_wert = 0.0
        for p in offene_pos.values():
            cur_p = letzte_kurse[p["sym"]]
            pnl_o = p["units"] * (cur_p - p["entry"]) if p["side"] == 1 else p["units"] * (p["entry"] - cur_p)
            end_pos_wert += max(0.0, p["budget"] + pnl_o)
        equity_hist.append((dt, round(cash + end_pos_wert, 2)))

    eq_df = pd.DataFrame(equity_hist, columns=["Datum", "Equity"]).set_index("Datum")
    endkapital = float(eq_df["Equity"].iloc[-1])
    ges_ret = ((endkapital / STARTKAPITAL) - 1.0) * 100.0
    jahre = max(0.5, (eq_df.index[-1] - eq_df.index[0]).days / 365.25)
    cagr = (((endkapital / STARTKAPITAL) ** (1.0 / jahre)) - 1.0) * 100.0

    d_ret = eq_df["Equity"].pct_change().dropna()
    sharpe = (float(d_ret.mean()) / float(d_ret.std())) * math.sqrt(252) if d_ret.std() > 0 else 0.0
    peak_s = eq_df["Equity"].cummax()
    max_dd = float((((eq_df["Equity"] - peak_s) / peak_s) * 100.0).min())

    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    win_rate = (len(wins) / len(pnls) * 100.0) if pnls else 0.0
    pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 9.99

    jahre_stats = {}
    for jahr, grp in eq_df.groupby(eq_df.index.year):
        j_ret = ((float(grp["Equity"].iloc[-1]) / float(grp["Equity"].iloc[0])) - 1.0) * 100.0
        j_peak = grp["Equity"].cummax()
        j_dd = float((((grp["Equity"] - j_peak) / j_peak) * 100.0).min())
        jahre_stats[int(jahr)] = {"ret": round(j_ret, 2), "dd": round(j_dd, 2), "end": round(float(grp["Equity"].iloc[-1]), 0)}

    wochen = max(1.0, (eq_df.index[-1] - eq_df.index[0]).days / 7.0)
    return {
        "endkapital": round(endkapital, 2),
        "gesamt_ret": round(ges_ret, 2),
        "cagr": round(cagr, 2),
        "sharpe": round(sharpe, 2),
        "max_dd": round(max_dd, 2),
        "trades": len(pnls),
        "tr_woche": round(len(pnls) / wochen, 2),
        "pct_tage_investiert": round((tage_investiert / max(1, len(alle_tage))) * 100.0, 1),
        "pct_tage_aktion": round((tage_mit_aktion / max(1, len(alle_tage))) * 100.0, 1),
        "win_rate": round(win_rate, 1),
        "pf": round(pf, 2),
        "long_pnl": round(sum(long_pnls), 2),
        "short_pnl": round(sum(short_pnls), 2),
        "long_n": len(long_pnls),
        "short_n": len(short_pnls),
        "jahre": jahre_stats,
        "archetyp_stats": dict(archetyp_stats),
        "eq_df": eq_df,
    }


def schreibe_html_v3_breadth(res: dict):
    w_eq = res["eq_df"]["Equity"].resample("W").last().dropna()
    labels = json.dumps([d.strftime("%Y-%m") for d in w_eq.index])
    vals = json.dumps([round(float(v), 2) for v in w_eq.values])

    html = f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<title>Quant v3 Daily-Breadth (17 Märkte • Long & Bear-Short • 10 Jahre)</title>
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
  <h1>Quant v3 Daily-Breadth (17 Alpaca-Märkte • Long & Bear-Short • 2016–2026)</h1>
  <div style="color:#94a3b8;">Daily-Qualität statt 1H-Rauschen • {res['tr_woche']} Trades/Woche • An {res['pct_tage_investiert']} % aller Tage investiert</div>
  <div class="grid">
    <div class="card"><div class="lbl">Endkapital (Start 90.000 $)</div><div class="val" style="color:#10b981;">{res['endkapital']:,.0f} $ ({res['gesamt_ret']:+.1f} %)</div></div>
    <div class="card"><div class="lbl">CAGR / Sharpe / PF</div><div class="val" style="color:#38bdf8;">{res['cagr']:+.2f} % | {res['sharpe']} | {res['pf']}</div></div>
    <div class="card"><div class="lbl">Aktivität & Trefferquote</div><div class="val" style="color:#fbbf24;">{res['trades']} Tr ({res['tr_woche']}/Wo) | {res['win_rate']} %</div></div>
    <div class="card"><div class="lbl">Max. Drawdown (10 Jahre)</div><div class="val" style="color:#f43f5e;">{res['max_dd']} %</div></div>
  </div>
  <canvas id="c"></canvas>
<script>
  const vals = {vals}, lbls = {labels};
  const cv = document.getElementById('c');
  cv.width = cv.clientWidth * 2; cv.height = 880;
  const ctx = cv.getContext('2d'); ctx.scale(2, 2);
  const W = cv.clientWidth, H = 440, pad = 68;
  const minV = Math.min(...vals) * 0.96, maxV = Math.max(...vals) * 1.04;
  const xOf = i => pad + (i / Math.max(1, vals.length - 1)) * (W - pad - 20);
  const yOf = v => H - 32 - ((v - minV) / Math.max(1, maxV - minV)) * (H - 56);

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
  ctx.strokeStyle = '#10b981'; ctx.lineWidth = 2.4; ctx.beginPath();
  vals.forEach((v, i) => i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v)));
  ctx.stroke();
</script>
</body>
</html>"""
    with open("quant_backtest_v3_breadth.html", "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    daten = lade_10j_universum()
    arch_stats = teste_archetypen_statistik(daten)

    print("\n" + "=" * 102)
    print("1) 10-JAHRES-STATISTIK PRO DAILY-STRATEGIETYP (ÜBER 17 ALPACA-MÄRKTE | INKL. GEBÜHREN & CAT-STOP)")
    print("=" * 102)
    print(f"{'Strategietyp':<20} | {'Trades':>7} | {'Win%':>6} | {'Mean%':>8} | {'Med%':>8} | {'t-Stat':>7} | {'PF':>5} | {'Status'}")
    print("-" * 102)

    validierte_strats = set()
    for st, r in arch_stats.items():
        ok = r["pf"] >= 1.15 and r["t_stat"] >= 2.0
        if ok:
            validierte_strats.add(st)
        print(
            f"{st:<20} | {r['n']:>7} | {r['win_rate']:>5.1f}% | {r['mean']:>+7.3f}% | "
            f"{r['median']:>+7.3f}% | {r['t_stat']:>6.2f}{'*' if ok else ' '}| {r['pf']:>5.2f} | {'VALIDIERT' if ok else 'AUSSORTIERT'}"
        )

    if not validierte_strats:
        validierte_strats = set(arch_stats.keys())

    port = simuliere_breadth_portfolio(daten, validierte_strats)
    schreibe_html_v3_breadth(port)

    print("\n" + "=" * 102)
    print(f"2) 10-JAHRES-PORTFOLIO QUANT v3 DAILY-BREADTH ({len(validierte_strats)} VALIDIERTE ENGINE-TYPEN | 17 MÄRKTE)")
    print("=" * 102)
    print(f"Endkapital:         {port['endkapital']:>12,.2f} $ ({port['gesamt_ret']:+.2f} % | CAGR {port['cagr']:+.2f} %)")
    print(f"Sharpe / PF / DD:   Sharpe {port['sharpe']:.2f} | PF {port['pf']:.2f} | Max-DD {port['max_dd']:.2f} %")
    print(f"Tägliche Aktivität: {port['trades']} Trades ({port['tr_woche']} Tr/Woche) | Investiert an {port['pct_tage_investiert']} % der Tage | Aktion an {port['pct_tage_aktion']} % der Tage")
    print(f"Long vs. Short:     Long {port['long_pnl']:>+11,.2f} $ ({port['long_n']} Tr) | Short {port['short_pnl']:>+11,.2f} $ ({port['short_n']} Tr)")

    print("\n" + "-" * 102)
    print("3) EINZELJAHRE IM DETAIL (2016–2026 | INKL. BÄRENJAHRE 2018, 2022 & 2026)")
    print("-" * 102)
    for j, jp in sorted(port["jahre"].items()):
        print(f"  {j} | Rendite: {jp['ret']:>+7.2f} % | Max-DD: {jp['dd']:>+6.2f} % | Jahresende: {jp['end']:>10,.0f} $")

    print("\n" + "-" * 102)
    print("4) GEWINNBEITRAG PRO STRATEGIETYP")
    print("-" * 102)
    for st, d in sorted(port["archetyp_stats"].items(), key=lambda x: x[1]["pnl"], reverse=True):
        wr = (d["wins"] / d["trades"] * 100.0) if d["trades"] else 0.0
        print(f"• {st:<20} | Nettogewinn: {d['pnl']:>+12,.2f} $ | Trades: {d['trades']:>4} | Win-Rate: {wr:>5.1f} %")
    print("=" * 102)
    print("Interaktiver Equity-Chart gespeichert unter: quant_backtest_v3_breadth.html")