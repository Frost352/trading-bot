import argparse
import csv
from datetime import datetime, timezone
import json
import os
import urllib.parse
import urllib.request

from dotenv import load_dotenv
import numpy as np
import pandas as pd

load_dotenv()

DISCORD_WEBHOOK = os.getenv("DISCORD_WEBHOOK_URL") or ""
STATE_FILE = "btc_state.json"
JOURNAL_FILE = "btc_journal.csv"

# Validierte Parameter — Variante C (Core-Duo Trend-Fokus)
START_EQUITY = 10_000.0
FEE_PCT = 0.0006
SLIP_PCT = 0.0002
VOL_TARGET = 0.28
BASE_RISK = 0.015
MAX_GROSS_LEV = 1.5
REGIME_ER_MIN = 0.28  # 4h ER >= 0.28 = Trend-Regime (filtert Swing2h-Chop)


# ---------------------------------------------------------------------------
# 1. Marktdaten (Binance Public API — kein API-Key nötig)
# ---------------------------------------------------------------------------
def fetch_json(url: str, timeout: float = 15.0):
    req = urllib.request.Request(url, headers={"User-Agent": "BTCPaperBot/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def lade_live_1h_bars(limit: int = 1000) -> pd.DataFrame:
    url = f"https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=1h&limit={limit}"
    raw = fetch_json(url)
    rows = [{
        "timestamp": pd.to_datetime(int(k[0]), unit="ms", utc=True),
        "open": float(k[1]), "high": float(k[2]),
        "low": float(k[3]), "close": float(k[4]), "volume": float(k[5]),
    } for k in raw]
    df = pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").set_index("timestamp")
    # Laufende (noch offene) 1h-Kerze verwerfen -> 100% kausal
    now_floor = pd.Timestamp(datetime.now(timezone.utc)).floor("1h")
    return df[df.index < now_floor]


def lade_live_funding(limit: int = 120) -> pd.DataFrame:
    try:
        url = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&limit={limit}"
        raw = fetch_json(url)
        rows = [{
            "timestamp": pd.to_datetime(int(x["fundingTime"]), unit="ms", utc=True).round("1h"),
            "funding_rate": float(x["fundingRate"]),
        } for x in raw]
        return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").set_index("timestamp")
    except Exception as e:
        print(f"[Hinweis] Funding-Abruf fehlgeschlagen ({e}) — fahre mit neutralem Funding (0.0) fort.")
        return pd.DataFrame(columns=["funding_rate"], index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))


def resample_closed(df_1h: pd.DataFrame, rule: str, hours: int) -> pd.DataFrame:
    res = df_1h.resample(rule).agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
    }).dropna(subset=["open", "close"])
    # Nur vollständig abgeschlossene 2h-/4h-Blöcke behalten
    cutoff = pd.Timestamp(datetime.now(timezone.utc)).floor(rule) - pd.Timedelta(hours=hours)
    return res[res.index <= cutoff]


# ---------------------------------------------------------------------------
# 2. Indikatoren & Signale (1:1 identisch zu btc_stress_lab.py Variante C)
# ---------------------------------------------------------------------------
def calc_ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def calc_atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_c = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_c).abs(),
        (df["low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def calc_er(s: pd.Series, n: int = 20) -> pd.Series:
    chg = (s - s.shift(n)).abs()
    vol = s.diff().abs().rolling(n).sum().replace(0.0, np.nan)
    return (chg / vol).fillna(0.0)


def berechne_snapshot(df_1h: pd.DataFrame, fdf: pd.DataFrame) -> dict:
    df_2h = resample_closed(df_1h, "2h", 2)
    df_4h = resample_closed(df_1h, "4h", 4)
    if len(df_2h) < 120 or len(df_4h) < 160:
        raise RuntimeError(f"Zu wenige Kerzen geladen (2h={len(df_2h)}, 4h={len(df_4h)}).")

    last_2h = df_2h.iloc[-1]
    ts_2h = df_2h.index[-1]
    last_4h = df_4h.iloc[-1]
    ts_4h = df_4h.index[-1]

    # Funding-Rate & 30d Z-Score
    fund_rate = 0.0
    fund_z = 0.0
    fund_settlement_ts = None
    if len(fdf) >= 30:
        fr = fdf["funding_rate"]
        fz = ((fr - fr.rolling(90, min_periods=30).mean()) /
              fr.rolling(90, min_periods=30).std().replace(0.0, np.nan)).clip(-4.0, 4.0).fillna(0.0)
        fund_rate = float(fr.iloc[-1])
        fund_z = float(fz.iloc[-1])
        # Gab es ein Funding-Settlement exakt am Start/Ende dieser 2h-Kerze?
        if ts_2h in fr.index:
            fund_settlement_ts = ts_2h.isoformat()

    # 20-Tage EWMA Volatilität (365-Tage-Kalender)
    log_ret = np.log(df_2h["close"] / df_2h["close"].shift(1)).fillna(0.0)
    ann_vol = float(np.clip(log_ret.ewm(span=240, adjust=False).std().iloc[-1] * np.sqrt(12.0 * 365.0), 0.20, 2.00))

    # 4h Indikatoren (Trend4h_Core)
    atr_4h = calc_atr(df_4h, 14)
    er_4h = calc_er(df_4h["close"], 20)
    ema50_4h = calc_ema(df_4h["close"], 50)
    ema150_4h = calc_ema(df_4h["close"], 150)
    hi42_4h = df_4h["high"].rolling(42).max().shift(1)
    lo42_4h = df_4h["low"].rolling(42).min().shift(1)

    c4 = float(last_4h["close"])
    er4_val = float(er_4h.iloc[-1])
    atr4_val = float(atr_4h.iloc[-1])
    ema50_4_val = float(ema50_4h.iloc[-1])
    ema150_4_val = float(ema150_4h.iloc[-1])
    regime_trend = bool(er4_val >= REGIME_ER_MIN)

    # Trend4h feuert nur, wenn gerade eine 4h-Kerze abgeschlossen wurde (ts_2h == ts_4h + 2h)
    is_4h_close = (ts_2h == ts_4h + pd.Timedelta(hours=2))
    sig_trend4h = 0
    if is_4h_close and er4_val >= 0.25:
        if ema50_4_val > ema150_4_val and c4 > float(hi42_4h.iloc[-1]) and fund_z <= 2.5:
            sig_trend4h = 1
        elif ema50_4_val < ema150_4_val and c4 < float(lo42_4h.iloc[-1]) and fund_z >= -2.5:
            sig_trend4h = -1

    # 2h Indikatoren (Swing2h_Fast — Variante C: nur im 4h-Trend-Regime!)
    atr_2h = calc_atr(df_2h, 14)
    er_2h = calc_er(df_2h["close"], 18)
    ema21_2h = calc_ema(df_2h["close"], 21)
    ema80_2h = calc_ema(df_2h["close"], 80)
    hi18_2h = df_2h["high"].rolling(18).max().shift(1)
    lo18_2h = df_2h["low"].rolling(18).min().shift(1)

    c2 = float(last_2h["close"])
    atr2_val = float(atr_2h.iloc[-1])
    er2_val = float(er_2h.iloc[-1])
    kc_up = float(ema21_2h.iloc[-1]) + 1.8 * atr2_val
    kc_dn = float(ema21_2h.iloc[-1]) - 1.8 * atr2_val

    sig_swing2h = 0
    if regime_trend and er2_val >= 0.24:
        if c4 > ema50_4_val and c2 > float(ema80_2h.iloc[-1]) and c2 > kc_up and c2 > float(hi18_2h.iloc[-1]) and fund_z < 2.2:
            sig_swing2h = 1
        elif c4 < ema50_4_val and c2 < float(ema80_2h.iloc[-1]) and c2 < kc_dn and c2 < float(lo18_2h.iloc[-1]) and fund_z > -2.2:
            sig_swing2h = -1

    return {
        "ts_2h": ts_2h.isoformat(),
        "ts_4h": ts_4h.isoformat(),
        "bar": {
            "open": float(last_2h["open"]), "high": float(last_2h["high"]),
            "low": float(last_2h["low"]), "close": c2,
        },
        "ann_vol": round(ann_vol, 4),
        "er_4h": round(er4_val, 3),
        "er_2h": round(er2_val, 3),
        "regime": "TREND" if regime_trend else "CHOP",
        "macro_4h": "BULL" if c4 > ema50_4_val else "BEAR",
        "fund_rate": fund_rate,
        "fund_z": round(fund_z, 2),
        "fund_settlement_ts": fund_settlement_ts,
        "sleeves": {
            "trend4h": {"sig": sig_trend4h, "atr": atr4_val, "sl_m": 2.5, "trail_m": 3.8, "be_r": 1.5, "max_bars": 0},
            "swing2h": {"sig": sig_swing2h, "atr": atr2_val, "sl_m": 2.4, "trail_m": 3.4, "be_r": 1.3, "max_bars": 72},
        },
    }


# ---------------------------------------------------------------------------
# 3. State, Journal & Discord
# ---------------------------------------------------------------------------
def lade_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "strategy": "BTC Core-Duo Variante C (Trend4h + Swing2h)",
        "start_equity": START_EQUITY,
        "equity": START_EQUITY,
        "peak_equity": START_EQUITY,
        "total_funding_usd": 0.0,
        "last_processed_2h_ts": None,
        "last_funding_ts": None,
        "positions": {"trend4h": None, "swing2h": None},
        "stats": {"trades": 0, "wins": 0, "sum_r": 0.0},
        "telemetry": {},
    }


def speichere_state(state: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def logge_journal(row: dict):
    exists = os.path.exists(JOURNAL_FILE)
    cols = ["closed_at", "sleeve", "side", "entry_px", "exit_px", "qty", "pnl_usd", "funding_usd", "true_r", "reason", "equity_after"]
    with open(JOURNAL_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists:
            w.writeheader()
        w.writerow(row)


def sende_discord(nachricht: str, dry_run: bool = False):
    print(f"[Alert] {nachricht}")
    if dry_run or not DISCORD_WEBHOOK:
        return
    try:
        payload = json.dumps({"content": nachricht}).encode("utf-8")
        req = urllib.request.Request(
            DISCORD_WEBHOOK, data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "BTCPaperBot/1.0"},
        )
        urllib.request.urlopen(req, timeout=10.0).read()
    except Exception as e:
        print(f"[Discord-Fehler] {e}")


# ---------------------------------------------------------------------------
# 4. Hauptlauf (Paper-Execution auf abgeschlossener 2h-Kerze)
# ---------------------------------------------------------------------------
def run_bot(dry_run: bool = False):
    state = lade_state()
    df_1h = lade_live_1h_bars(limit=1000)
    fdf = lade_live_funding(limit=120)
    snap = berechne_snapshot(df_1h, fdf)

    ts_2h = snap["ts_2h"]
    bar = snap["bar"]
    c = bar["close"]
    be_buf = 2.0 * (FEE_PCT + SLIP_PCT)
    events = []

    already_done = (state.get("last_processed_2h_ts") == ts_2h)
    if already_done:
        print(f"[Idempotenz] 2h-Kerze {ts_2h} bereits verarbeitet — nur Telemetrie-Update.")
    else:
        # 1) Laufende Positionen verwalten (Funding + SL/Time/Flip + Breakeven/Trailing)
        for slv_key, cfg in snap["sleeves"].items():
            p = state["positions"].get(slv_key)
            if not p:
                continue
            p["bars"] += 1
            side = p["side"]

            # Echte 8h-Funding-Abrechnung
            if snap["fund_settlement_ts"] and state.get("last_funding_ts") != snap["fund_settlement_ts"]:
                f_cf = -side * (p["qty"] * bar["open"]) * snap["fund_rate"]
                p["fund_usd"] += f_cf
                state["equity"] = max(100.0, state["equity"] + f_cf)
                state["total_funding_usd"] += f_cf

            exit_px = None
            reason = ""
            opp_sig = (cfg["sig"] == -side)

            if side == 1:
                if bar["open"] <= p["sl"]:
                    exit_px, reason = bar["open"] * (1.0 - SLIP_PCT), "SL-Gap"
                elif bar["low"] <= p["sl"]:
                    exit_px, reason = p["sl"] * (1.0 - SLIP_PCT), "Stop-Loss/Trail"
                elif opp_sig:
                    exit_px, reason = c * (1.0 - SLIP_PCT), "Gegensignal"
                elif cfg["max_bars"] > 0 and p["bars"] >= cfg["max_bars"]:
                    exit_px, reason = c * (1.0 - SLIP_PCT), "Zeitstopp"
            else:
                if bar["open"] >= p["sl"]:
                    exit_px, reason = bar["open"] * (1.0 + SLIP_PCT), "SL-Gap"
                elif bar["high"] >= p["sl"]:
                    exit_px, reason = p["sl"] * (1.0 + SLIP_PCT), "Stop-Loss/Trail"
                elif opp_sig:
                    exit_px, reason = c * (1.0 + SLIP_PCT), "Gegensignal"
                elif cfg["max_bars"] > 0 and p["bars"] >= cfg["max_bars"]:
                    exit_px, reason = c * (1.0 + SLIP_PCT), "Zeitstopp"

            if exit_px is not None:
                gross = p["qty"] * (exit_px - p["entry_px"]) * side
                net_pnl = gross - p["open_fee"] - p["qty"] * exit_px * FEE_PCT
                state["equity"] = max(100.0, state["equity"] + net_pnl)
                tot_pnl = net_pnl + p["fund_usd"]
                true_r = tot_pnl / max(1.0, p["risk_usd"])
                state["stats"]["trades"] += 1
                if tot_pnl > 0:
                    state["stats"]["wins"] += 1
                state["stats"]["sum_r"] += true_r

                if not dry_run:
                    logge_journal({
                        "closed_at": ts_2h, "sleeve": slv_key, "side": "LONG" if side == 1 else "SHORT",
                        "entry_px": round(p["entry_px"], 2), "exit_px": round(exit_px, 2),
                        "qty": round(p["qty"], 6), "pnl_usd": round(tot_pnl, 2),
                        "funding_usd": round(p["fund_usd"], 2), "true_r": round(true_r, 3),
                        "reason": reason, "equity_after": round(state["equity"], 2),
                    })
                emoji = "🟢" if tot_pnl >= 0 else "🔴"
                events.append(
                    f"{emoji} **BTC EXIT [{slv_key.upper()} {'LONG' if side==1 else 'SHORT'}]** ({reason}) | "
                    f"Exit: ${exit_px:,.0f} | PnL: **${tot_pnl:+,.2f} ({true_r:+.2f}R)** | Equity: ${state['equity']:,.2f}"
                )
                state["positions"][slv_key] = None
            else:
                # Breakeven & ATR-Trailing nachziehen
                old_be = p.get("be_active", False)
                if side == 1:
                    p["ext"] = max(p["ext"], bar["high"])
                    if (p["ext"] - p["entry_px"]) >= cfg["be_r"] * p["r_px"]:
                        p["sl"] = max(p["sl"], p["entry_px"] * (1.0 + be_buf))
                        p["be_active"] = True
                    p["sl"] = max(p["sl"], p["ext"] - cfg["trail_m"] * cfg["atr"])
                else:
                    p["ext"] = min(p["ext"], bar["low"])
                    if (p["entry_px"] - p["ext"]) >= cfg["be_r"] * p["r_px"]:
                        p["sl"] = min(p["sl"], p["entry_px"] * (1.0 - be_buf))
                        p["be_active"] = True
                    p["sl"] = min(p["sl"], p["ext"] + cfg["trail_m"] * cfg["atr"])
                if p.get("be_active") and not old_be:
                    events.append(f"🛡️ **BTC BREAKEVEN [{slv_key.upper()}]** SL auf ${p['sl']:,.0f} abgesichert.")

        if snap["fund_settlement_ts"]:
            state["last_funding_ts"] = snap["fund_settlement_ts"]

        # 2) Neue Einstiege prüfen (mit Vol-Targeting & Gross-Leverage-Cap)
        cur_gross = sum((p["qty"] * c) for p in state["positions"].values() if p)
        vol_scale = float(np.clip(VOL_TARGET / max(0.20, snap["ann_vol"]), 0.45, 1.35))

        for slv_key, cfg in snap["sleeves"].items():
            if state["positions"].get(slv_key) is not None or cfg["sig"] == 0 or cfg["atr"] <= 0:
                continue
            side = cfg["sig"]
            entry_px = c * (1.0 + SLIP_PCT) if side == 1 else c * (1.0 - SLIP_PCT)
            r_px = cfg["sl_m"] * cfg["atr"]
            risk_usd = state["equity"] * BASE_RISK * vol_scale
            raw_not = risk_usd / (r_px / entry_px)
            rem_cap = max(0.0, state["equity"] * MAX_GROSS_LEV - cur_gross)
            notional = min(raw_not, state["equity"] * 0.85, rem_cap)
            if notional < 200.0:
                continue

            qty = notional / entry_px
            open_fee = notional * FEE_PCT
            cur_gross += notional
            sl = max(1.0, entry_px - r_px) if side == 1 else (entry_px + r_px)

            state["positions"][slv_key] = {
                "side": side, "qty": qty, "entry_px": entry_px, "open_fee": open_fee,
                "risk_usd": qty * r_px, "fund_usd": 0.0, "sl": sl, "r_px": r_px,
                "ext": c, "bars": 0, "be_active": False, "opened_at": ts_2h,
            }
            events.append(
                f"🚀 **BTC ENTRY [{slv_key.upper()} {'LONG' if side==1 else 'SHORT'}]** | "
                f"Preis: ${entry_px:,.0f} | SL: ${sl:,.0f} | Size:${notional:,.0f} (Vol-Scale {vol_scale:.2f}x)"
            )

        state["last_processed_2h_ts"] = ts_2h

    # Mark-to-Market & Telemetrie fürs Dashboard aktualisieren
    unrealized = sum(
        p["qty"] * (c - p["entry_px"]) * p["side"] - p["open_fee"]
        for p in state["positions"].values() if p
    )
    mtm_equity = round(state["equity"] + unrealized, 2)
    state["peak_equity"] = max(state.get("peak_equity", START_EQUITY), mtm_equity)
    dd_pct = round(((mtm_equity - state["peak_equity"]) / state["peak_equity"]) * 100.0, 2)

    state["telemetry"] = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "btc_price": round(c, 2),
        "mtm_equity": mtm_equity,
        "return_pct": round((mtm_equity / START_EQUITY - 1.0) * 100.0, 2),
        "drawdown_pct": dd_pct,
        "regime": snap["regime"],
        "macro_4h": snap["macro_4h"],
        "er_4h": snap["er_4h"],
        "er_2h": snap["er_2h"],
        "ann_vol_pct": round(snap["ann_vol"] * 100.0, 1),
        "fund_z": snap["fund_z"],
    }

    if not dry_run:
        speichere_state(state)

    print(
        f"[BTC Paper Bot] {ts_2h} | BTC ${c:,.0f} | MTM${mtm_equity:,.2f} ({state['telemetry']['return_pct']:+.2f}%) | "
        f"Regime: {snap['regime']} (4h ER {snap['er_4h']:.2f}, {snap['macro_4h']}) | Fund-Z: {snap['fund_z']:+.2f}"
    )
    for ev in events:
        sende_discord(ev, dry_run=dry_run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Isolierter 24/7 BTC Paper-Bot (Core-Duo Variante C)")
    parser.add_argument("--dry-run", action="store_true", help="Nur simulieren, kein State/Discord")
    args = parser.parse_args()
    run_bot(dry_run=args.dry_run)