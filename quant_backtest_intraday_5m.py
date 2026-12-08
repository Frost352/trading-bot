from datetime import datetime, timedelta
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
import numpy as np
import pandas as pd

load_dotenv()
ALPACA_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY")
STOCK_DATA_URL = "https://data.alpaca.markets/v2"

# 8 extrem liquide US-Werte (enge Spreads, ideal für 5m-Intraday + 4x Intraday-Margin)
INTRADAY_SYMS = ["NVDA", "AMD", "TSLA", "AAPL", "MSFT", "META", "AMZN", "QQQ"]

SATELLIT_KAPITAL = 18_000.0   # 20 % Beiboot-Budget neben Quant v3
INTRADAY_HEBEL = 2.5          # Nutzt deine Alpaca-Intraday-Margin (EOD 21:50 MEZ alles flat -> 0 $ Zinsen)
FEE = 0.0003                  # 0,03 % Spread + Slippage pro Seite (0,06 % Roundtrip für US-Megacaps)
RISIKO_PRO_TRADE = 0.008      # 0,8 % Risiko vom Beiboot-Kapital pro Versuch
TAGES_KILL_SWITCH = -0.025    # Bei -2,5 % Tagesverlust im Beiboot ist für heute Schluss
TAGE_HISTORIE = 360           # 1 volles Jahr echte 5-Minuten-Daten


def alpaca_get(url: str) -> dict:
    if not ALPACA_KEY or not ALPACA_SECRET:
        raise RuntimeError("ALPACA_API_KEY / ALPACA_SECRET_KEY fehlt in .env!")
    req = urllib.request.Request(
        url,
        headers={
            "APCA-API-KEY-ID": ALPACA_KEY,
            "APCA-API-SECRET-KEY": ALPACA_SECRET,
            "Accept": "application/json",
            "User-Agent": "QuantIntraday5m/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def lade_alpaca_5m_bars(symbol: str, start_iso: str, end_iso: str) -> pd.DataFrame:
    """Lädt echte 5m-Bars inkl. Börsen-VWAP von Alpaca (probiert SIP, fällt automatisch auf IEX zurück)."""
    for feed in ("sip", "iex"):
        bars = []
        page_token = None
        fehlgeschlagen = False
        while True:
            params = {
                "timeframe": "5Min",
                "start": start_iso,
                "end": end_iso,
                "limit": "10000",
                "adjustment": "split",
                "feed": feed,
            }
            if page_token:
                params["page_token"] = page_token
            url = f"{STOCK_DATA_URL}/stocks/{symbol}/bars?{urllib.parse.urlencode(params)}"
            try:
                res = alpaca_get(url)
            except urllib.error.HTTPError as e:
                if e.code in (403, 422) and feed == "sip":
                    fehlgeschlagen = True
                    break
                raise
            batch = res.get("bars") or []
            bars.extend(batch)
            page_token = res.get("next_page_token")
            if not page_token:
                break

        if not fehlgeschlagen and bars:
            df = pd.DataFrame(bars)
            ts = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York")
            df.index = ts
            df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume", "vw": "BarVWAP"})
            df = df[["Open", "High", "Low", "Close", "Volume", "BarVWAP"]].astype(float)
            df = df[~df.index.duplicated(keep="last")].sort_index()

            # Nur reguläre US-Handelszeit (09:30–16:00 NY = 15:30–22:00 MEZ)
            mins = df.index.hour * 60 + df.index.minute
            df = df[(mins >= 570) & (mins < 960)].copy()
            if not df.empty:
                return df
    return pd.DataFrame()


def bereite_intraday_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["SESS_DATE"] = df.index.date
    df["NY_MINS"] = df.index.hour * 60 + df.index.minute

    # Kumulativer Session-VWAP pro Handelstag (exakt aus Börsen-VWAP * Volumen)
    pv = df["BarVWAP"] * df["Volume"]
    cum_pv = pv.groupby(df["SESS_DATE"]).cumsum()
    cum_v = df["Volume"].groupby(df["SESS_DATE"]).cumsum().replace(0.0, np.nan)
    df["VWAP"] = (cum_pv / cum_v).fillna(df["Close"])

    # Tages-Open & 15-Minuten Opening Range (09:30, 09:35, 09:40 NY)
    df["DAY_OPEN"] = df.groupby("SESS_DATE")["Open"].transform("first")
    orb_mask = df["NY_MINS"] < 585
    df["ORB_HIGH"] = df["High"].where(orb_mask).groupby(df["SESS_DATE"]).transform("max")
    df["ORB_LOW"] = df["Low"].where(orb_mask).groupby(df["SESS_DATE"]).transform("min")

    # Intraday-Indikatoren (strikt kausal)
    c = df["Close"]
    prev_c = c.shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_c).abs(),
        (df["Low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    df["ATR_PCT"] = (tr.rolling(14).mean() / c).fillna(0.004).clip(lower=0.002, upper=0.02)
    df["EMA20"] = c.ewm(span=20, adjust=False).mean()
    df["EMA50"] = c.ewm(span=50, adjust=False).mean()
    vol_ma = df["Volume"].rolling(20).mean().replace(0.0, np.nan)
    df["REL_VOL"] = (df["Volume"] / vol_ma).fillna(1.0)
    return df.iloc[60:].copy()


def teste_einzel_symbol(df: pd.DataFrame, strat: str, max_versuche_tag: int) -> list[dict]:
    """
    Simuliert 1 Symbol auf 5m-Basis (Long & Short, EOD 15:50 NY = 21:50 MEZ).
    Misst exakt Initial-Trades (Versuch #1) vs. Re-Entries (Versuch #2/#3 nach Stop-Out).
    """
    trades = []
    side = 0
    entry_p = 0.0
    stop_p = 0.0
    tp_p = 0.0
    stop_pct = 0.005
    versuch_nr = 0

    akt_tag = None
    versuche_heute = 0
    cooldown = 0
    hatte_stopout_heute = False

    for row in df.itertuples():
        tag = row.SESS_DATE
        mins = row.NY_MINS
        o_p, h_p, l_p, c_p = row.Open, row.High, row.Low, row.Close

        if akt_tag != tag:
            akt_tag = tag
            versuche_heute = 0
            cooldown = 0
            hatte_stopout_heute = False
            side = 0

        if cooldown > 0:
            cooldown -= 1

        # 1. Offene Position prüfen (konservativ: SL vor TP falls beides in derselben 5m-Kerze)
        if side != 0:
            exit_p = None
            grund = None
            if side == 1:
                if l_p <= stop_p:
                    exit_p = min(o_p, stop_p) * (1.0 - FEE)
                    grund = "SL"
                elif h_p >= tp_p:
                    exit_p = max(o_p, tp_p) * (1.0 - FEE)
                    grund = "TP"
                elif mins >= 950:  # 15:50 NY (21:50 MEZ) EOD-Exit
                    exit_p = c_p * (1.0 - FEE)
                    grund = "EOD"
                if exit_p is not None:
                    ret = (exit_p / entry_p) - 1.0
                    r_mult = ret / max(1e-6, stop_pct)
                    trades.append({
                        "date": tag, "side": 1, "ret": ret, "r_mult": r_mult,
                        "stop_pct": stop_pct, "grund": grund, "is_reentry": versuch_nr > 1,
                    })
                    if grund == "SL":
                        hatte_stopout_heute = True
                        cooldown = 2  # 10 Min Abkühlung nach Stop-Out gegen sofortiges Messerfangen
                    side = 0
                    continue
            else:
                if h_p >= stop_p:
                    exit_p = max(o_p, stop_p) * (1.0 + FEE)
                    grund = "SL"
                elif l_p <= tp_p:
                    exit_p = min(o_p, tp_p) * (1.0 + FEE)
                    grund = "TP"
                elif mins >= 950:
                    exit_p = c_p * (1.0 + FEE)
                    grund = "EOD"
                if exit_p is not None:
                    ret = (entry_p - exit_p) / entry_p
                    r_mult = ret / max(1e-6, stop_pct)
                    trades.append({
                        "date": tag, "side": -1, "ret": ret, "r_mult": r_mult,
                        "stop_pct": stop_pct, "grund": grund, "is_reentry": versuch_nr > 1,
                    })
                    if grund == "SL":
                        hatte_stopout_heute = True
                        cooldown = 2
                    side = 0
                    continue

        # 2. Neue Einstiege (inkl. Re-Entry nach Stop-Out, falls max_versuche_tag > 1)
        if side != 0 or versuche_heute >= max_versuche_tag or cooldown > 0:
            continue

        # Bei max_versuche_tag > 1 erlauben wir weitere Einstiege auch nach TP oder Stop-Out,
        # solange klares Setup zwischen 09:45 und 14:30 NY (15:45–20:30 MEZ) entsteht
        if not (585 <= mins <= 870):
            continue

        new_side = 0
        if strat == "VWAP_RECLAIM":
            # Pullback an Session-VWAP im Trend + sofortige bullische/bärische Rückeroberung mit Volumen
            long_ok = (
                (row.EMA20 > row.EMA50)
                and (c_p > row.DAY_OPEN)
                and (l_p <= row.VWAP * 1.001)
                and (c_p > row.VWAP)
                and (c_p > o_p)
                and (row.REL_VOL >= 1.1)
            )
            short_ok = (
                (row.EMA20 < row.EMA50)
                and (c_p < row.DAY_OPEN)
                and (h_p >= row.VWAP * 0.999)
                and (c_p < row.VWAP)
                and (c_p < o_p)
                and (row.REL_VOL >= 1.1)
            )
            if long_ok:
                new_side = 1
            elif short_ok:
                new_side = -1

        elif strat == "ORB_15M":
            if mins <= 810 and pd.notna(row.ORB_HIGH) and pd.notna(row.ORB_LOW):
                # Nach Stop-Out darf ein sauberer Re-Breakout über ORB_HIGH + VWAP erneut genommen werden
                if (c_p > row.ORB_HIGH) and (c_p > row.VWAP) and (c_p > o_p) and (row.REL_VOL >= 1.05):
                    new_side = 1
                elif (c_p < row.ORB_LOW) and (c_p < row.VWAP) and (c_p < o_p) and (row.REL_VOL >= 1.05):
                    new_side = -1

        if new_side != 0:
            stop_pct = min(0.015, max(0.0035, row.ATR_PCT * 1.6))
            tp_pct = stop_pct * 2.2  # 2,2 : 1 Chance-Risiko-Verhältnis
            side = new_side
            versuche_heute += 1
            versuch_nr = versuche_heute
            if side == 1:
                entry_p = c_p * (1.0 + FEE)
                stop_p = entry_p * (1.0 - stop_pct)
                tp_p = entry_p * (1.0 + tp_pct)
            else:
                entry_p = c_p * (1.0 - FEE)
                stop_p = entry_p * (1.0 + stop_pct)
                tp_p = entry_p * (1.0 - tp_pct)

    return trades


def bewerte_trades(trades: list[dict], handelstage: int) -> dict:
    if not trades:
        return {"n": 0, "tr_tag": 0.0, "wr": 0.0, "mean_r": 0.0, "t_stat": 0.0, "pf": 0.0, "net_r": 0.0}
    r_arr = np.array([t["r_mult"] for t in trades], dtype=float)
    n = len(r_arr)
    wr = float(np.mean(r_arr > 0) * 100.0)
    mean_r = float(np.mean(r_arr))
    std_r = float(np.std(r_arr, ddof=1)) if n > 1 else 0.0
    t_stat = (mean_r / (std_r / math.sqrt(n))) if std_r > 0 else 0.0
    wins = float(np.sum(r_arr[r_arr > 0]))
    losses = abs(float(np.sum(r_arr[r_arr <= 0])))
    pf = (wins / losses) if losses > 0 else 9.99
    return {
        "n": n,
        "tr_tag": round(n / max(1, handelstage), 2),
        "wr": round(wr, 1),
        "mean_r": round(mean_r, 3),
        "t_stat": round(t_stat, 2),
        "pf": round(pf, 2),
        "net_r": round(float(np.sum(r_arr)), 1),
    }


def simuliere_beiboot_equity(alle_trades: list[dict]) -> dict:
    """Simuliert das 18.000-$-Beiboot inkl. -2,5 % Tages-Kill-Switch und 2,5x Intraday-Margin-Cap."""
    if not alle_trades:
        return {"end": SATELLIT_KAPITAL, "ret_pct": 0.0, "max_dd": 0.0, "kill_tage": 0}

    nach_tag = {}
    for t in alle_trades:
        nach_tag.setdefault(t["date"], []).append(t)

    eq = SATELLIT_KAPITAL
    peak = eq
    max_dd = 0.0
    kill_tage = 0

    for tag in sorted(nach_tag.keys()):
        start_tag_eq = eq
        tages_kill = False
        for t in nach_tag[tag]:
            if tages_kill:
                break
            # Positionsgröße nach Risiko-Budget, gedeckelt durch Intraday-Hebel
            risiko_usd = eq * RISIKO_PRO_TRADE
            max_notional = (eq * INTRADAY_HEBEL) / 3.0  # Platz für bis zu 3 parallele Intraday-Positionen
            notional = min(risiko_usd / max(1e-6, t["stop_pct"]), max_notional)
            pnl = notional * t["ret"]
            eq += pnl
            if eq > peak:
                peak = eq
            dd = ((eq - peak) / max(1.0, peak)) * 100.0
            if dd < max_dd:
                max_dd = dd
            if ((eq - start_tag_eq) / max(1.0, start_tag_eq)) <= TAGES_KILL_SWITCH:
                tages_kill = True
                kill_tage += 1

    return {
        "end": round(eq, 2),
        "ret_pct": round(((eq / SATELLIT_KAPITAL) - 1.0) * 100.0, 2),
        "max_dd": round(max_dd, 2),
        "kill_tage": kill_tage,
    }


if __name__ == "__main__":
    jetzt_utc = datetime.now(ZoneInfo("UTC"))
    end_dt = jetzt_utc - timedelta(minutes=20)
    start_dt = end_dt - timedelta(days=TAGE_HISTORIE)
    start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_iso = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    print(f"Lade echte Alpaca-5m-Historie ({TAGE_HISTORIE} Tage) für {len(INTRADAY_SYMS)} US-Aktien...")
    daten = {}
    for sym in INTRADAY_SYMS:
        df_raw = lade_alpaca_5m_bars(sym, start_iso, end_iso)
        if not df_raw.empty:
            daten[sym] = bereite_intraday_features(df_raw)
            print(f"  • {sym:<5}: {len(daten[sym]):>6} 5m-Kerzen geladen")

    if not daten:
        raise SystemExit("Keine Alpaca-5m-Daten geladen – API-Keys in .env prüfen.")

    handelstage = max(df["SESS_DATE"].nunique() for df in daten.values())

    print("\n" + "=" * 118)
    print(f"ALPACA 5m-INTRADAY-VERGLEICH ({handelstage} US-Handelstage | 0,03 % Spread/Seite | EOD 21:50 MEZ Flat | 0 $ Zinsen)")
    print("=" * 118)
    print(
        f"{'Strategie & Modus':<32} | {'Trades':>6} | {'Tr/Tag':>6} | {'Win%':>6} | {'Mean R':>7} | "
        f"{'t-Stat':>6} | {'PF':>5} | {'Beiboot (18k $)':>17} | {'Max-DD':>7}"
    )
    print("-" * 118)

    for strat in ("VWAP_RECLAIM", "ORB_15M"):
        for max_v, label in ((1, "Ohne Re-Entry (max 1/Tag)"), (3, "MIT Re-Entry  (max 3/Tag)")):
            alle = []
            for sym, df in daten.items():
                alle.extend(teste_einzel_symbol(df, strat, max_v))
            st = bewerte_trades(alle, handelstage)
            sim = simuliere_beiboot_equity(alle)
            print(
                f"{strat + ' | ' + label:<32} | {st['n']:>6} | {st['tr_tag']:>6.2f} | {st['wr']:>5.1f}% | "
                f"{st['mean_r']:>+6.3f}R | {st['t_stat']:>6.2f} | {st['pf']:>5.2f} | "
                f"{sim['end']:>9,.0f} $ ({sim['ret_pct']:>+5.1f}%) | {sim['max_dd']:>+6.1f}%"
            )

            if max_v == 3:
                init_tr = [t for t in alle if not t["is_reentry"]]
                re_tr = [t for t in alle if t["is_reentry"]]
                s_init = bewerte_trades(init_tr, handelstage)
                s_re = bewerte_trades(re_tr, handelstage)
                print(
                    f"   ↳ Davon 1. Versuch:  {s_init['n']:>4} Tr | Win {s_init['wr']:>4.1f}% | Mean {s_init['mean_r']:>+6.3f}R | PF {s_init['pf']:.2f} | t {s_init['t_stat']:>5.2f}"
                )
                print(
                    f"   ↳ Davon RE-ENTRIES:  {s_re['n']:>4} Tr | Win {s_re['wr']:>4.1f}% | Mean {s_re['mean_r']:>+6.3f}R | PF {s_re['pf']:.2f} | t {s_re['t_stat']:>5.2f}"
                )
        print("-" * 118)