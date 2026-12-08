import json
import math
import numpy as np
import pandas as pd
import yfinance as yf

STARTKAPITAL = 90_000.0
FEE = 0.0005                  # 0,05 % Spread + Slippage pro Seite
MARGIN_ZINS_PA = 0.065        # 6,50 % Alpaca Standard-Margin-Zins (Actual/360)
CATASTROPHE_VOLA_MULT = 3.5   # Täglicher Notfall-Stop (7 % bis 15 %)

# 56 liquide US-Aktien quer über alle Sektoren (inkl. Zykliker & Verlierer gegen Cherry-Picking)
MOM_UNIVERSE = [
    # Tech, Halbleiter & Software
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO", "AMD", "TSLA", "NFLX",
    "ORCL", "CRM", "ADBE", "INTC", "QCOM", "TXN", "AMAT", "LRCX", "KLAC", "MU",
    "NOW", "INTU", "PANW", "ANET", "CSCO", "IBM", "PYPL", "SHOP",
    # Finanzen & Zahlungsverkehr
    "JPM", "GS", "MS", "BLK", "V", "MA", "AXP", "BAC",
    # Gesundheit & Pharma
    "LLY", "UNH", "JNJ", "ABBV", "ISRG", "TMO", "PFE", "MRK",
    # Konsum, Industrie & Energie
    "COST", "WMT", "HD", "MCD", "NKE", "DIS", "CAT", "GE", "BA", "DE", "XOM", "CVX",
]

# Automatisches Bärenmarkt-Schild, wenn SPY <= SMA200
DEFENSIVE_ASSETS = ["GLD", "SLV", "XLE", "TLT", "UUP"]
BENCHMARK = "SPY"


def berechne_wilder_rsi(close: pd.Series, n: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def lade_universum() -> dict[str, pd.DataFrame]:
    alle_symbole = sorted(set(MOM_UNIVERSE + DEFENSIVE_ASSETS + [BENCHMARK]))
    print(f"Lade 11 Jahre Tagesdaten per Batch-Download für {len(alle_symbole)} US-Märkte...")

    raw = yf.download(
        alle_symbole,
        period="11y",
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        threads=True,
        progress=False,
    )

    daten: dict[str, pd.DataFrame] = {}
    for sym in alle_symbole:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if sym in raw.columns.get_level_values(0):
                    df = raw[sym].copy()
                elif sym in raw.columns.get_level_values(1):
                    df = raw.xs(sym, axis=1, level=1).copy()
                else:
                    continue
            else:
                df = raw.copy()

            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
            if len(df) < 250:
                continue
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df.index = df.index.normalize()
            df = df[~df.index.duplicated(keep="last")].sort_index()

            c = df["Close"]
            ret1 = c.pct_change()
            vol20 = ret1.rolling(20).std().clip(lower=0.006)
            vol_med60 = vol20.rolling(60).median().fillna(vol20)
            vol63 = ret1.rolling(63).std().clip(lower=0.008)

            ret63 = c.pct_change(63)
            ret126 = c.pct_change(126)
            # Risk-Adjusted Momentum Score (belohnt starke, ruhige Trends)
            mom_score = (0.40 * ret63 + 0.60 * ret126) / (vol63 * math.sqrt(63))

            # STRIKT KAUSAL (.shift(1)): Alle Signale basieren auf der gestrigen Schlusskerze,
            # Ausführung erfolgt realitätsnah heute zur US-Eröffnung (Open)!
            df["C_PREV"] = c.shift(1)
            df["SMA5_PREV"] = c.rolling(5).mean().shift(1)
            df["SMA100_PREV"] = c.rolling(100).mean().shift(1)
            df["SMA200_PREV"] = c.rolling(200).mean().shift(1)
            df["RSI2_PREV"] = berechne_wilder_rsi(c, 2).shift(1)
            df["VOL20_PREV"] = vol20.shift(1)
            df["VOLA_OK_PREV"] = (vol20 <= (vol_med60 * 2.5)).shift(1).fillna(False)
            df["RET63_PREV"] = ret63.shift(1)
            df["RET126_PREV"] = ret126.shift(1)
            df["MOM_SCORE_PREV"] = mom_score.shift(1)

            daten[sym] = df[df.index >= "2015-06-01"].copy()
        except Exception:
            continue

    print(f"Erfolgreich geladen: {len(daten)} Märkte bereit.\n")
    return daten


def simuliere_v4(
    daten: dict[str, pd.DataFrame],
    name: str,
    max_lev: float = 1.5,
    mit_rsi_hybrid: bool = False,
    top_n: int = 5,
    rank_exit: int = 10,
) -> dict:
    spy_df = daten[BENCHMARK]
    handelstage = sorted(spy_df[spy_df.index >= "2016-01-01"].index)

    cash = STARTKAPITAL
    offene_pos: dict[tuple[str, str], dict] = {}   # key = (sym, engine) -> "MOM" oder "RSI2"
    letzte_kurse = {sym: float(df["Close"].iloc[0]) for sym, df in daten.items()}

    equity_hist = []
    peak_equity = STARTKAPITAL
    prev_dt = None
    prev_week = None
    zinsen_gesamt = 0.0
    max_real_lev = 0.0
    pnls = []
    engine_pnl = {"MOM": 0.0, "RSI2": 0.0}
    engine_tr = {"MOM": 0, "RSI2": 0}
    tage_investiert = 0
    tage_aktion = 0

    mom_pool = [s for s in MOM_UNIVERSE if s in daten]
    def_pool = [s for s in DEFENSIVE_ASSETS if s in daten]

    for dt in handelstage:
        aktion_heute = False

        # 0. Overnight-Margin-Zinsen (Actual/360) auf negatives Cash
        if prev_dt is not None and cash < 0.0:
            kal_tage = max(1, (dt - prev_dt).days)
            zins = (-cash) * (MARGIN_ZINS_PA / 360.0) * kal_tage
            cash -= zins
            zinsen_gesamt += zins
        prev_dt = dt

        akt_woche = dt.isocalendar()[:2]
        ist_rebalance_tag = (akt_woche != prev_week)
        prev_week = akt_woche

        # Markt-Regime aus abgeschlossener SPY-Vortageskerze
        spy_row = spy_df.loc[dt]
        spy_bull = (
            pd.notna(spy_row["C_PREV"])
            and pd.notna(spy_row["SMA200_PREV"])
            and float(spy_row["C_PREV"]) > float(spy_row["SMA200_PREV"])
        )

        # Wöchentliches Momentum-Ranking (streng aus Vortages-Schlussdaten)
        ranked_syms = []
        if ist_rebalance_tag:
            ziel_pool = mom_pool if spy_bull else def_pool
            kand = []
            for s in ziel_pool:
                df_s = daten[s]
                if dt not in df_s.index:
                    continue
                r = df_s.loc[dt]
                if (
                    pd.notna(r["MOM_SCORE_PREV"])
                    and pd.notna(r["SMA100_PREV"])
                    and float(r["C_PREV"]) > float(r["SMA100_PREV"])
                    and float(r["RET63_PREV"]) > 0.0
                    and (not spy_bull or float(r["RET126_PREV"]) > 0.0)
                ):
                    kand.append((float(r["MOM_SCORE_PREV"]), s))
            kand.sort(key=lambda x: x[0], reverse=True)
            ranked_syms = [s for _, s in kand]

        # 1. Ausstiege zur US-Eröffnung (Open[dt])
        for key in list(offene_pos.keys()):
            sym, eng = key
            df_s = daten[sym]
            if dt not in df_s.index:
                continue
            pos = offene_pos[key]
            pos["tage"] += 1
            row = df_s.loc[dt]
            o_p = float(row["Open"])

            exit_signal = False
            if eng == "MOM" and ist_rebalance_tag:
                # Raus, wenn Regime gewechselt hat, unter SMA100 gefallen oder aus Top rank_exit raus
                if spy_bull and sym in def_pool:
                    exit_signal = True
                elif (not spy_bull) and sym in mom_pool:
                    exit_signal = True
                elif pd.isna(row["SMA100_PREV"]) or float(row["C_PREV"]) <= float(row["SMA100_PREV"]):
                    exit_signal = True
                else:
                    max_rank = rank_exit if spy_bull else 2
                    if sym not in ranked_syms[:max_rank]:
                        exit_signal = True
            elif eng == "RSI2":
                c_pr = float(row["C_PREV"]) if pd.notna(row["C_PREV"]) else o_p
                s5_pr = float(row["SMA5_PREV"]) if pd.notna(row["SMA5_PREV"]) else o_p
                r2_pr = float(row["RSI2_PREV"]) if pd.notna(row["RSI2_PREV"]) else 50.0
                if (c_pr > s5_pr) or (r2_pr > 70.0) or (pos["tage"] >= 8):
                    exit_signal = True

            if exit_signal:
                exit_p = o_p * (1.0 - FEE)
                erloes = pos["units"] * exit_p
                pnl = erloes - pos["budget"]
                cash += erloes
                pnls.append(pnl)
                engine_pnl[eng] += pnl
                engine_tr[eng] += 1
                aktion_heute = True
                del offene_pos[key]

        # 2. Equity zum US-Open & Drawdown-Bremse (-15 % DD -> halbe Größe)
        gross_open = 0.0
        for p in offene_pos.values():
            s = p["sym"]
            p_open = float(daten[s].loc[dt, "Open"]) if dt in daten[s].index else letzte_kurse[s]
            gross_open += p["units"] * p_open
        equity_open = cash + gross_open
        if equity_open > peak_equity:
            peak_equity = equity_open
        curr_dd = (equity_open - peak_equity) / max(1.0, peak_equity)
        dd_faktor = 0.5 if curr_dd <= -0.15 else 1.0

        # Budget-Aufteilung (Hybrid: 70 % für Momentum-Kern, Restraum + Hebel für RSI2-Dips)
        mom_cap_share = 0.72 if mit_rsi_hybrid else 1.0

        # 3A. Neue Momentum-Einstiege am wöchentlichen Rebalance-Tag (Open[dt])
        if ist_rebalance_tag and ranked_syms:
            ziel_slots = top_n if spy_bull else 2
            akt_mom_pos = [k for k in offene_pos if k[1] == "MOM"]
            offene_syms = {k[0] for k in offene_pos}
            freie_slots = max(0, ziel_slots - len(akt_mom_pos))

            neue_mom = [s for s in ranked_syms[:ziel_slots] if s not in offene_syms][:freie_slots]
            if neue_mom:
                # Inverse-Vola-Gewichtung für ruhigere Kurve
                inv_vols = {}
                for s in neue_mom:
                    v20 = float(daten[s].loc[dt, "VOL20_PREV"])
                    inv_vols[s] = 1.0 / max(0.008, v20)
                sum_iv = sum(inv_vols.values())

                mom_belegt = sum(
                    p["units"] * (float(daten[p["sym"]].loc[dt, "Open"]) if dt in daten[p["sym"]].index else letzte_kurse[p["sym"]])
                    for k, p in offene_pos.items() if k[1] == "MOM"
                )
                mom_ziel_gesamt = equity_open * max_lev * mom_cap_share * dd_faktor * (1.0 if spy_bull else 0.70)
                mom_verfuegbar = max(0.0, mom_ziel_gesamt - mom_belegt)

                for s in neue_mom:
                    row = daten[s].loc[dt]
                    o_p = float(row["Open"])
                    v20 = float(row["VOL20_PREV"])
                    max_single = equity_open * (0.26 if max_lev <= 1.05 else 0.34) * dd_faktor
                    ziel_b = min(mom_verfuegbar * (inv_vols[s] / sum_iv), max_single)

                    max_gross_erlaubt = equity_open * max_lev * 0.98
                    kaufkraft_frei = max(0.0, max_gross_erlaubt - gross_open)
                    budget = min(ziel_b, kaufkraft_frei)
                    if budget < 500.0:
                        continue

                    cat_pct = min(0.15, max(0.07, v20 * CATASTROPHE_VOLA_MULT))
                    entry_p = o_p * (1.0 + FEE)
                    stop_p = entry_p * (1.0 - cat_pct)

                    cash -= budget
                    gross_open += budget
                    offene_pos[(s, "MOM")] = {
                        "sym": s,
                        "entry": entry_p,
                        "stop": stop_p,
                        "units": budget / entry_p,
                        "budget": budget,
                        "tage": 0,
                    }
                    aktion_heute = True

        # 3B. Tägliche RSI(2) < 10 Dip-Chancen im Hybrid-Modus (Open[dt])
        if mit_rsi_hybrid:
            akt_rsi_cnt = sum(1 for k in offene_pos if k[1] == "RSI2")
            offene_syms = {k[0] for k in offene_pos}
            if akt_rsi_cnt < 4:
                rsi_kand = []
                for s in mom_pool:
                    if s in offene_syms or dt not in daten[s].index:
                        continue
                    r = daten[s].loc[dt]
                    if (
                        pd.notna(r["SMA200_PREV"])
                        and pd.notna(r["RSI2_PREV"])
                        and float(r["C_PREV"]) > float(r["SMA200_PREV"])
                        and float(r["RSI2_PREV"]) < 10.0
                        and bool(r["VOLA_OK_PREV"])
                    ):
                        rsi_kand.append((100.0 - float(r["RSI2_PREV"]), s))
                rsi_kand.sort(key=lambda x: x[0], reverse=True)

                for _, s in rsi_kand[: (4 - akt_rsi_cnt)]:
                    row = daten[s].loc[dt]
                    o_p = float(row["Open"])
                    v20 = float(row["VOL20_PREV"])
                    poe_w = min(0.20, max(0.06, (0.006 * max_lev) / v20)) * dd_faktor
                    ziel_b = equity_open * poe_w
                    max_gross_erlaubt = equity_open * max_lev * 0.98
                    kaufkraft_frei = max(0.0, max_gross_erlaubt - gross_open)
                    budget = min(ziel_b, kaufkraft_frei)
                    if budget < 500.0:
                        continue

                    cat_pct = min(0.12, max(0.06, v20 * CATASTROPHE_VOLA_MULT))
                    entry_p = o_p * (1.0 + FEE)
                    stop_p = entry_p * (1.0 - cat_pct)

                    cash -= budget
                    gross_open += budget
                    offene_pos[(s, "RSI2")] = {
                        "sym": s,
                        "entry": entry_p,
                        "stop": stop_p,
                        "units": budget / entry_p,
                        "budget": budget,
                        "tage": 0,
                    }
                    aktion_heute = True

        # 4. Intraday-Katastrophen-Stop prüfen (Low[dt] <= stop)
        for key in list(offene_pos.keys()):
            sym, eng = key
            df_s = daten[sym]
            if dt not in df_s.index:
                continue
            pos = offene_pos[key]
            row = df_s.loc[dt]
            o_p, l_p = float(row["Open"]), float(row["Low"])
            if l_p <= pos["stop"]:
                exit_p = min(o_p, pos["stop"]) * (1.0 - FEE)
                erloes = pos["units"] * exit_p
                pnl = erloes - pos["budget"]
                cash += erloes
                pnls.append(pnl)
                engine_pnl[eng] += pnl
                engine_tr[eng] += 1
                aktion_heute = True
                del offene_pos[key]

        # 5. Tagesend-Bewertung (Close[dt])
        for s, df_s in daten.items():
            if dt in df_s.index:
                letzte_kurse[s] = float(df_s.loc[dt, "Close"])

        if offene_pos:
            tage_investiert += 1
        if aktion_heute:
            tage_aktion += 1

        end_gross = sum(p["units"] * letzte_kurse[p["sym"]] for p in offene_pos.values())
        end_eq = cash + end_gross
        akt_lev = end_gross / max(1.0, end_eq)
        if akt_lev > max_real_lev:
            max_real_lev = akt_lev
        equity_hist.append((dt, round(end_eq, 2)))

    eq_df = pd.DataFrame(equity_hist, columns=["Datum", "Equity"]).set_index("Datum")
    endkapital = float(eq_df["Equity"].iloc[-1])
    jahre = max(0.5, (eq_df.index[-1] - eq_df.index[0]).days / 365.25)
    cagr = (((endkapital / STARTKAPITAL) ** (1.0 / jahre)) - 1.0) * 100.0
    d_ret = eq_df["Equity"].pct_change().dropna()
    sharpe = (float(d_ret.mean()) / float(d_ret.std())) * math.sqrt(252) if d_ret.std() > 0 else 0.0
    peak_s = eq_df["Equity"].cummax()
    max_dd = float((((eq_df["Equity"] - peak_s) / peak_s) * 100.0).min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    wr = (len(wins) / len(pnls) * 100.0) if pnls else 0.0
    pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 9.99

    jahre_stats = {}
    for j, grp in eq_df.groupby(eq_df.index.year):
        jr = ((float(grp["Equity"].iloc[-1]) / float(grp["Equity"].iloc[0])) - 1.0) * 100.0
        jp = grp["Equity"].cummax()
        jdd = float((((grp["Equity"] - jp) / jp) * 100.0).min())
        jahre_stats[int(j)] = {"ret": round(jr, 2), "dd": round(jdd, 2), "end": round(float(grp["Equity"].iloc[-1]), 0)}

    wochen = max(1.0, (eq_df.index[-1] - eq_df.index[0]).days / 7.0)
    return {
        "name": name,
        "endkapital": endkapital,
        "cagr": cagr,
        "max_dd": max_dd,
        "calmar": calmar,
        "sharpe": sharpe,
        "pf": pf,
        "wr": wr,
        "trades": len(pnls),
        "tr_woche": len(pnls) / wochen,
        "pct_inv": (tage_investiert / max(1, len(handelstage))) * 100.0,
        "pct_akt": (tage_aktion / max(1, len(handelstage))) * 100.0,
        "zinsen": zinsen_gesamt,
        "max_lev": max_real_lev,
        "engine_pnl": engine_pnl,
        "engine_tr": engine_tr,
        "jahre": jahre_stats,
        "eq_df": eq_df,
    }


def zeige_aktuelles_v4_radar(daten: dict[str, pd.DataFrame]):
    spy = daten[BENCHMARK]
    spy_c = float(spy["Close"].iloc[-1])
    spy_sma200 = float(spy["Close"].rolling(200).mean().iloc[-1])
    spy_bull = spy_c > spy_sma200
    regime_txt = "BULLENMARKT (Top-5 Aktien-Momentum aktiv)" if spy_bull else "BÄRENMARKT-SCHILD AKTIV (Defensiv / Cash)"

    print("\n" + "=" * 116)
    print(f"AKTUELLES QUANT-v4 LIVE-RADAR | SPY {spy_c:.2f} vs. SMA200 {spy_sma200:.2f} -> {regime_txt}")
    print("=" * 116)

    pool = MOM_UNIVERSE if spy_bull else DEFENSIVE_ASSETS
    kand = []
    for s in pool:
        if s not in daten:
            continue
        df = daten[s]
        c = df["Close"]
        c_now = float(c.iloc[-1])
        sma100 = float(c.rolling(100).mean().iloc[-1])
        r63 = float(c.pct_change(63).iloc[-1])
        r126 = float(c.pct_change(126).iloc[-1])
        v63 = max(0.008, float(c.pct_change().rolling(63).std().iloc[-1]))
        score = (0.40 * r63 + 0.60 * r126) / (v63 * math.sqrt(63))
        if c_now > sma100 and r63 > 0 and (not spy_bull or r126 > 0):
            kand.append((score, s, c_now, r63 * 100, r126 * 100))

    kand.sort(key=lambda x: x[0], reverse=True)
    if not kand:
        print("• Kein Asset erfüllt aktuell den Trendfilter -> 100 % CASH (Kapitalschutz aktiv).")
    else:
        limit = 5 if spy_bull else 2
        for rank, (sc, s, p, r3m, r6m) in enumerate(kand[:limit], 1):
            print(f"  #{rank} {s:<6} | Kurs: {p:8,.2f} $ | 3M: {r3m:+6.1f} % | 6M: {r6m:+6.1f} % | Risk-Adj Score: {sc:+.2f}")


def schreibe_html_v4(res: dict):
    w_eq = res["eq_df"]["Equity"].resample("W").last().dropna()
    labels = json.dumps([d.strftime("%Y-%m") for d in w_eq.index])
    vals = json.dumps([round(float(v), 2) for v in w_eq.values])
    html = f"""<!DOCTYPE html>
<html lang="de"><head><meta charset="UTF-8"><title>Quant v4 High-Growth Backtest</title>
<style>
  body {{ background:#080c14; color:#f1f5f9; font-family:Inter,system-ui,sans-serif; padding:24px; }}
  h1 {{ color:#38bdf8; margin-bottom:4px; }}
  .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:16px 0; }}
  .card {{ background:#0e1522; border:1px solid #1e293b; border-radius:8px; padding:12px; }}
  .lbl {{ color:#94a3b8; font-size:12px; }}
  .val {{ font-size:20px; font-weight:700; margin-top:4px; }}
  canvas {{ width:100%; height:440px; background:#070b12; border:1px solid #1e293b; border-radius:8px; }}
</style></head><body>
  <h1>{res['name']} (2016–2026 • Next-Day Open • Inkl. Gebühren & 6,5 % Margin-Zins)</h1>
  <div class="grid">
    <div class="card"><div class="lbl">Endkapital (Start 90.000 $)</div><div class="val" style="color:#10b981;">{res['endkapital']:,.0f} $</div></div>
    <div class="card"><div class="lbl">CAGR / Calmar / Sharpe</div><div class="val" style="color:#38bdf8;">{res['cagr']:+.2f} % | {res['calmar']:.2f} | {res['sharpe']:.2f}</div></div>
    <div class="card"><div class="lbl">Trades / Win-Rate / PF</div><div class="val" style="color:#fbbf24;">{res['trades']} ({res['tr_woche']:.1f}/Wo) | {res['wr']:.1f} % | {res['pf']:.2f}</div></div>
    <div class="card"><div class="lbl">Max. Drawdown (10 Jahre)</div><div class="val" style="color:#f43f5e;">{res['max_dd']:.2f} %</div></div>
  </div>
  <canvas id="c"></canvas>
<script>
  const vals = {vals}, lbls = {labels};
  const cv = document.getElementById('c'); cv.width = cv.clientWidth * 2; cv.height = 880;
  const ctx = cv.getContext('2d'); ctx.scale(2, 2);
  const W = cv.clientWidth, H = 440, pad = 74;
  const minV = Math.min(...vals) * 0.96, maxV = Math.max(...vals) * 1.04;
  const xOf = i => pad + (i / Math.max(1, vals.length - 1)) * (W - pad - 20);
  const yOf = v => H - 32 - ((v - minV) / Math.max(1, maxV - minV)) * (H - 56);
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  for (let i = 0; i <= 5; i++) {{
    const v = minV + (i / 5) * (maxV - minV); const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - 20, y); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.font = '11px sans-serif';
    ctx.fillText(Math.round(v).toLocaleString('de-DE') + ' $', 6, y + 4);
  }}
  ctx.strokeStyle = '#10b981'; ctx.lineWidth = 2.4; ctx.beginPath();
  vals.forEach((v, i) => i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v)));
  ctx.stroke();
</script></body></html>"""
    with open("quant_backtest_v4_momentum.html", "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    daten = lade_universum()

    varianten = [
        simuliere_v4(daten, "V4 Momentum Pure (1.0x)", max_lev=1.0, mit_rsi_hybrid=False),
        simuliere_v4(daten, "V4 Momentum Pure (1.5x)", max_lev=1.5, mit_rsi_hybrid=False),
        simuliere_v4(daten, "V4 Hybrid MOM+RSI2 (1.5x)", max_lev=1.5, mit_rsi_hybrid=True),
    ]

    print("=" * 122)
    print("QUANT v4 HIGH-GROWTH VERGLEICH (2016–2026 | 56 US-AKTIEN + CRASH-SCHILD | NEXT-DAY OPEN | INKL. 6,5% ZINS)")
    print("=" * 122)
    print(
        f"{'Variante':<27} | {'Endkapital':>13} | {'CAGR':>7} | {'Max-DD':>8} | {'Calmar':>6} | "
        f"{'Sharpe':>6} | {'Tr/Wo':>5} | {'Zinsen':>10} | {'MaxLev':>6}"
    )
    print("-" * 122)
    for r in varianten:
        print(
            f"{r['name']:<27} | {r['endkapital']:>11,.0f} $ | {r['cagr']:>+6.2f}% | {r['max_dd']:>+7.2f}% | "
            f"{r['calmar']:>6.2f} | {r['sharpe']:>6.2f} | {r['tr_woche']:>5.1f} | {r['zinsen']:>8,.0f} $ | {r['max_lev']:>5.2f}x"
        )

    best = max(varianten, key=lambda x: x["calmar"])
    schreibe_html_v4(best)

    print("\n" + "=" * 122)
    print(f"EINZELJAHRE DES SIEGERS: {best['name']} (MOM: {best['engine_pnl']['MOM']:+,.0f} $ / {best['engine_tr']['MOM']} Tr | RSI2: {best['engine_pnl']['RSI2']:+,.0f} $ / {best['engine_tr']['RSI2']} Tr)")
    print("=" * 122)
    for j, jp in sorted(best["jahre"].items()):
        print(f"  {j} | Rendite: {jp['ret']:>+7.2f} % | Max-DD: {jp['dd']:>+6.2f} % | Jahresende: {jp['end']:>11,.0f} $")

    zeige_aktuelles_v4_radar(daten)
    print("\nChart gespeichert unter: quant_backtest_v4_momentum.html")