import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, time as dt_time, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")

# === KONFIGURATION (validiertes 3-Jahres-Setup: ORB15 Intraday) ===
SATELLITE_ALLOCATION = 0.20   # 20 % der Konto-Equity für den aktiven Satelliten
MAX_GLEICHZEITIG = 3          # Top-3 "Stocks in Play" pro Tag
MAX_POS_ANTEIL = 0.33         # 0.33 = konservativ (11,4% CAGR / -11,1% DD) | 0.50 = offensiv (17,4% / -16,5%)
RISIKO_1R = 0.01              # 1,0 % Risiko des Satelliten-Topfs pro Trade
MIN_RVOL_SOT = 1.40           # Mind. 1,4x Eröffnungs-Volumen oder Order-Frequenz (SOT) vs. 15-Tage-Schnitt
MIN_BODY_PCT = 0.40           # Klare Richtung der 15m-Eröffnungskerze
TP_MULT = 3.0                 # Festes 3,0R Take-Profit
ALLOW_SHORT = True            # True = Long+Short | False = Long-Only (PF 1.32, geringerer DD)
MAX_SLIPPAGE_CHASE = 0.0020   # Max. 0,20 % Toleranz, falls Ausbruch schon bei 09:46 NY leicht gelaufen ist
STATE_FILE = "orb_state.json"
JOURNAL_FILE = "alpaca_journal.csv"

# 4 Fokus-Märkte (Nasdaq, Dow Jones, Bitcoin-ETF, Gold) + 19 Momentum-Titel
ORB_UNIVERSUM = [
    "QQQ", "DIA", "IBIT", "GLD",
    "SMH", "NVDA", "AMD", "AVGO",
    "TSLA", "META", "MSFT", "AMZN", "AAPL",
    "GOOGL", "NFLX", "COIN", "PLTR", "MSTR",
    "SHOP", "UBER", "CRWD", "PANW", "JPM",
]


def _safe_float(val, default: float = 0.0) -> float:
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def _format_ts_berlin(iso_str: str | None) -> str:
    if not iso_str:
        return datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d %H:%M:%S MEZ")
    try:
        ts = pd.to_datetime(iso_str, utc=True).tz_convert("Europe/Berlin")
        return ts.strftime("%Y-%m-%d %H:%M:%S MEZ")
    except Exception:
        return str(iso_str)


def sende_orb_discord(nachricht: str):
    if not DISCORD_WEBHOOK_URL:
        return
    daten = json.dumps({"content": nachricht}).encode("utf-8")
    req = urllib.request.Request(
        DISCORD_WEBHOOK_URL,
        data=daten,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "ORB15Satellite/1.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception as e:
        print(f"  [ORB15 Discord-Hinweis] {e}")


def logge_orb_journal(eintrag: dict):
    fieldnames = [
        "Strategie", "Symbol", "Einstieg_Zeit", "Ausstieg_Zeit",
        "Einstieg_Kurs", "Ausstieg_Kurs", "Anteile", "Grund",
        "Gewinn_USD", "Gewinn_Pct", "Topf_Neu",
    ]
    datei_existiert = os.path.exists(JOURNAL_FILE) and os.path.getsize(JOURNAL_FILE) > 0
    with open(JOURNAL_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not datei_existiert:
            writer.writeheader()
        writer.writerow(eintrag)


class AlpacaClient:
    def __init__(self):
        self.key = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID")
        self.sec = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY")
        if not self.key or not self.sec:
            raise RuntimeError("ALPACA_API_KEY / ALPACA_SECRET_KEY fehlen in .env")
        raw_base = (
            os.getenv("ALPACA_BASE_URL")
            or os.getenv("APCA_API_BASE_URL")
            or "https://paper-api.alpaca.markets"
        ).rstrip("/")
        if raw_base.endswith("/v2"):
            raw_base = raw_base[:-3]
        self.trade_base = raw_base
        self.data_base = "https://data.alpaca.markets"
        self.headers = {
            "APCA-API-KEY-ID": self.key,
            "APCA-API-SECRET-KEY": self.sec,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def request(self, method: str, url: str, payload: dict | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self.headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Alpaca HTTP {e.code} ({method} {url}): {body}") from e

    def get_account(self) -> dict:
        return self.request("GET", f"{self.trade_base}/v2/account")

    def get_clock(self) -> dict:
        return self.request("GET", f"{self.trade_base}/v2/clock")

    def get_positions(self) -> list[dict]:
        return self.request("GET", f"{self.trade_base}/v2/positions")

    def get_asset(self, sym: str) -> dict:
        return self.request("GET", f"{self.trade_base}/v2/assets/{sym}")

    def get_orders(self, status: str = "open", after: str | None = None, nested: bool = True) -> list[dict]:
        params = {"status": status, "limit": "200", "nested": str(nested).lower()}
        if after:
            params["after"] = after
        url = f"{self.trade_base}/v2/orders?{urllib.parse.urlencode(params)}"
        return self.request("GET", url)

    def submit_order(self, order_payload: dict) -> dict:
        return self.request("POST", f"{self.trade_base}/v2/orders", payload=order_payload)

    def cancel_order(self, order_id: str):
        return self.request("DELETE", f"{self.trade_base}/v2/orders/{order_id}")

    def get_latest_price(self, sym: str) -> float | None:
        url = f"{self.data_base}/v2/stocks/{sym}/trades/latest?feed=sip"
        try:
            res = self.request("GET", url)
            px = res.get("trade", {}).get("p")
            return float(px) if px is not None else None
        except Exception:
            return None

    def get_5m_bars(self, sym: str, tage: int = 30) -> pd.DataFrame:
        start_iso = (datetime.now(timezone.utc) - timedelta(days=tage)).strftime("%Y-%m-%dT00:00:00Z")
        bars = []
        page_token = None
        for _ in range(10):
            params = {
                "timeframe": "5Min",
                "start": start_iso,
                "limit": "10000",
                "adjustment": "all",
                "feed": "sip",
            }
            if page_token:
                params["page_token"] = page_token
            url = f"{self.data_base}/v2/stocks/{sym}/bars?{urllib.parse.urlencode(params)}"
            res = self.request("GET", url)
            bars.extend(res.get("bars") or [])
            page_token = res.get("next_page_token")
            if not page_token:
                break

        if not bars:
            return pd.DataFrame()

        df = pd.DataFrame(bars)
        df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
        df = df.set_index("t").sort_index()
        df = df.rename(columns={
            "o": "Open", "h": "High", "l": "Low", "c": "Close",
            "v": "Volume", "n": "Trades", "vw": "BarVWAP",
        })
        df = df[["Open", "High", "Low", "Close", "Volume", "Trades", "BarVWAP"]].dropna()
        df = df[~df.index.duplicated(keep="last")]
        return df.between_time("09:30", "15:55").copy()


def berechne_vp_va(highs: np.ndarray, lows: np.ndarray, vws: np.ndarray, vols: np.ndarray, bins: int = 20):
    lo, hi, tot = float(np.min(lows)), float(np.max(highs)), float(np.sum(vols))
    if hi <= lo or tot <= 0:
        return np.nan, np.nan
    hist, edges = np.histogram(vws, bins=bins, range=(lo, hi), weights=vols)
    poc_idx = int(np.argmax(hist))
    left, right = poc_idx, poc_idx
    acc = float(hist[poc_idx])
    ziel = 0.70 * tot
    while acc < ziel and (left > 0 or right < bins - 1):
        vl = float(hist[left - 1]) if left > 0 else -1.0
        vr = float(hist[right + 1]) if right < bins - 1 else -1.0
        if vl >= vr:
            left -= 1
            acc += max(0.0, vl)
        else:
            right += 1
            acc += max(0.0, vr)
    return float(edges[left]), float(edges[right + 1])


def lade_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def speichere_state(state: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def sync_orb_journal(client: AlpacaClient, dry_run: bool = False) -> int:
    """
    Gleicht geschlossene ORB15-Trades der letzten 5 Tage (TP, SL, EOD oder manuell)
    gegen Alpaca ab und schreibt jeden abgeschlossenen Trade genau einmal in alpaca_journal.csv.
    """
    state = lade_state()
    synced_ids = list(state.get("synced_order_ids") or [])
    synced_set = set(synced_ids)

    after_5d = (datetime.now(timezone.utc) - timedelta(days=5)).strftime("%Y-%m-%dT00:00:00Z")
    try:
        all_orders = client.get_orders(status="all", after=after_5d, nested=True)
        open_pos_syms = {p["symbol"] for p in client.get_positions() if abs(_safe_float(p.get("qty"))) > 1e-6}
        equity_now = round(_safe_float(client.get_account().get("equity")), 2)
    except Exception as e:
        print(f"  [ORB15 Journal-Sync Warnung] {e}")
        return 0

    eod_by_cid = {
        (o.get("client_order_id") or ""): o
        for o in all_orders
        if (o.get("client_order_id") or "").endswith("_EOD") and _safe_float(o.get("filled_qty")) > 0
    }

    neue_eintraege = 0
    discord_zeilen = []

    for o in all_orders:
        cid = o.get("client_order_id") or ""
        oid = o.get("id") or ""
        if not cid.startswith("ORB15_") or cid.endswith("_EOD"):
            continue
        if not oid or oid in synced_set:
            continue

        entry_qty = _safe_float(o.get("filled_qty"))
        entry_px = _safe_float(o.get("filled_avg_price"))
        if entry_qty <= 0 or entry_px <= 0:
            continue

        sym = o["symbol"]
        entry_side = o.get("side", "buy")
        orb_dir = "LONG" if entry_side == "buy" else "SHORT"
        entry_ts_raw = o.get("filled_at") or o.get("created_at") or ""
        legs = o.get("legs") or []

        exit_px = 0.0
        exit_qty = 0.0
        exit_ts_raw = ""
        grund = ""

        # 1. Bracket-Leg gefüllt (Take-Profit oder Stop-Loss)
        for lg in legs:
            if lg.get("status") == "filled" and _safe_float(lg.get("filled_qty")) > 0:
                exit_px = _safe_float(lg.get("filled_avg_price"))
                exit_qty = _safe_float(lg.get("filled_qty"))
                exit_ts_raw = lg.get("filled_at") or lg.get("updated_at") or ""
                grund = "ORB15 3R Take-Profit" if lg.get("type") == "limit" else "ORB15 Stop-Loss"
                break

        # 2. EOD-Market-Order um 15:50 NY gefüllt
        if exit_px <= 0:
            eod_o = eod_by_cid.get(f"{cid}_EOD")
            if eod_o is not None:
                exit_px = _safe_float(eod_o.get("filled_avg_price"))
                exit_qty = _safe_float(eod_o.get("filled_qty"))
                exit_ts_raw = eod_o.get("filled_at") or eod_o.get("updated_at") or ""
                grund = "ORB15 EOD 15:50 NY"

        # 3. Manueller Exit über Terminal / Alpaca-Dashboard (keine offene Pos & kein offenes Leg mehr)
        if exit_px <= 0:
            hat_offenes_leg = any(
                lg.get("status") in ("new", "accepted", "held", "pending_new", "partially_filled")
                for lg in legs
            )
            if sym in open_pos_syms or hat_offenes_leg:
                continue  # Trade läuft noch

            opp_side = "sell" if entry_side == "buy" else "buy"
            entry_dt = pd.to_datetime(entry_ts_raw, utc=True, errors="coerce")
            kandidat_exit = None
            for cand_o in all_orders:
                if cand_o.get("symbol") != sym or cand_o.get("side") != opp_side:
                    continue
                if _safe_float(cand_o.get("filled_qty")) <= 0 or _safe_float(cand_o.get("filled_avg_price")) <= 0:
                    continue
                c_dt = pd.to_datetime(cand_o.get("filled_at") or cand_o.get("updated_at"), utc=True, errors="coerce")
                if pd.notna(entry_dt) and pd.notna(c_dt) and c_dt >= entry_dt:
                    kandidat_exit = cand_o
                    break
            if kandidat_exit is None:
                continue
            exit_px = _safe_float(kandidat_exit.get("filled_avg_price"))
            exit_qty = _safe_float(kandidat_exit.get("filled_qty"))
            exit_ts_raw = kandidat_exit.get("filled_at") or kandidat_exit.get("updated_at") or ""
            grund = "ORB15 Manueller Exit"

        qty = min(entry_qty, exit_qty)
        investiert = qty * entry_px
        pnl_usd = (exit_px - entry_px) * qty if orb_dir == "LONG" else (entry_px - exit_px) * qty
        pnl_pct = (pnl_usd / investiert * 100.0) if investiert > 0 else 0.0

        eintrag = {
            "Strategie": f"{sym} | ORB15_{orb_dir}",
            "Symbol": sym,
            "Einstieg_Zeit": _format_ts_berlin(entry_ts_raw),
            "Ausstieg_Zeit": _format_ts_berlin(exit_ts_raw),
            "Einstieg_Kurs": round(entry_px, 2),
            "Ausstieg_Kurs": round(exit_px, 2),
            "Anteile": int(qty) if float(qty).is_integer() else round(qty, 4),
            "Grund": grund,
            "Gewinn_USD": round(pnl_usd, 2),
            "Gewinn_Pct": round(pnl_pct, 2),
            "Topf_Neu": equity_now,
        }

        print(
            f"  [ORB15 JOURNAL] {sym} {orb_dir} ({grund}) | "
            f"{entry_px:.2f} -> {exit_px:.2f} $ | G/V: {pnl_usd:+.2f} $ ({pnl_pct:+.2f} %)"
        )

        if not dry_run:
            logge_orb_journal(eintrag)
            synced_ids.append(oid)
            synced_set.add(oid)
            discord_zeilen.append(
                f"• **{sym} {orb_dir}** ({grund}) | {entry_px:.2f} -> {exit_px:.2f} $ | "
                f"Ergebnis: **{pnl_usd:+.2f} $ ({pnl_pct:+.2f} %)**"
            )
        neue_eintraege += 1

    if neue_eintraege > 0 and not dry_run:
        state["synced_order_ids"] = synced_ids[-200:]
        state["last_journal_sync"] = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d %H:%M:%S")
        speichere_state(state)
        if discord_zeilen:
            sende_orb_discord("**[ORB15 TRADE-ERGEBNIS | JOURNAL SYNC]**\n" + "\n".join(discord_zeilen))

    return neue_eintraege


def pruefe_kandidat_aus_df(sym: str, df: pd.DataFrame, today_date) -> tuple[dict | None, str]:
    if df.empty:
        return None, "keine Daten"

    dates = df.index.date
    heute_df = df[dates == today_date]
    if heute_df.empty:
        return None, "kein Handelstag"

    b15 = heute_df[(heute_df.index.time >= dt_time(9, 30)) & (heute_df.index.time <= dt_time(9, 40))]
    if len(b15) < 3:
        return None, f"nur {len(b15)}/3 15m-Bars"

    vor_tage = sorted({d for d in dates if d < today_date})
    if len(vor_tage) < 10:
        return None, "zu wenig Historie"

    hist_v15, hist_s15 = [], []
    for d in vor_tage[-15:]:
        g = df[dates == d]
        gb15 = g[(g.index.time >= dt_time(9, 30)) & (g.index.time <= dt_time(9, 40))]
        if len(gb15) == 3:
            hist_v15.append(float(gb15["Volume"].sum()))
            hist_s15.append(float(gb15["Trades"].sum()))

    if len(hist_v15) < 8 or np.mean(hist_v15) <= 0 or np.mean(hist_s15) <= 0:
        return None, "zu wenig 15m-Vergleichstage"

    gestern_df = df[dates == vor_tage[-1]]
    pd_val, pd_vah = berechne_vp_va(
        gestern_df["High"].to_numpy(),
        gestern_df["Low"].to_numpy(),
        gestern_df["BarVWAP"].to_numpy(),
        gestern_df["Volume"].to_numpy(),
    )

    o15 = float(b15["Open"].iloc[0])
    h15 = float(b15["High"].max())
    l15 = float(b15["Low"].min())
    c15 = float(b15["Close"].iloc[-1])
    v15 = float(b15["Volume"].sum())
    s15 = float(b15["Trades"].sum())
    vw15 = float((b15["BarVWAP"] * b15["Volume"]).sum() / max(1.0, v15))

    rng_pct = (h15 - l15) / max(1e-6, c15)
    bp15 = abs(c15 - o15) / max(1e-6, h15 - l15)
    rvol = v15 / float(np.mean(hist_v15))
    sot = s15 / float(np.mean(hist_s15))

    if not (0.0020 <= rng_pct <= 0.035):
        return None, f"Range {rng_pct*100:.2f}% außerhalb [0.2%, 3.5%]"
    if bp15 < MIN_BODY_PCT:
        return None, f"Body {bp15:.2f} < {MIN_BODY_PCT} (RVOL={rvol:.2f}, SOT={sot:.2f})"
    if max(rvol, sot) < MIN_RVOL_SOT:
        return None, f"RVOL={rvol:.2f} / SOT={sot:.2f} < {MIN_RVOL_SOT}"

    side = "LONG" if c15 > o15 else "SHORT"
    if side == "SHORT" and not ALLOW_SHORT:
        return None, "SHORT deaktiviert"

    if side == "LONG" and c15 < vw15:
        return None, f"LONG unter 15m-VWAP ({c15:.2f} < {vw15:.2f})"
    if side == "SHORT" and c15 > vw15:
        return None, f"SHORT über 15m-VWAP ({c15:.2f} > {vw15:.2f})"

    trigger = h15 if side == "LONG" else l15
    raw_sl = l15 if side == "LONG" else h15
    if np.isfinite(pd_val) and np.isfinite(pd_vah) and (pd_val <= trigger <= pd_vah):
        return None, f"in Vortages-VA [{pd_val:.2f}..{pd_vah:.2f}] (RVOL={rvol:.2f}, SOT={sot:.2f})"

    return {
        "sym": sym,
        "side": side,
        "trigger": round(trigger, 2),
        "raw_sl": round(raw_sl, 2),
        "rvol": round(rvol, 2),
        "sot": round(sot, 2),
        "score": round(0.5 * rvol + 0.5 * sot, 3),
        "bp": round(bp15, 2),
    }, "OK"


def pruefe_kandidat(client: AlpacaClient, sym: str, today_date) -> dict | None:
    df = client.get_5m_bars(sym, tage=32)
    cand, _ = pruefe_kandidat_aus_df(sym, df, today_date)
    return cand


def storniere_unausgefuehrte_orb_orders(client: AlpacaClient, prefix: str, today_str: str, dry_run: bool):
    offene = client.get_orders(status="open", nested=True)
    storniert = []
    for o in offene:
        cid = o.get("client_order_id") or ""
        if cid.startswith(prefix) and o.get("status") in ("new", "accepted", "held", "pending_new"):
            print(f"  [ORB15 12:00] Storniere unausgeführte Entry-Order: {o['symbol']} ({cid})")
            if not dry_run:
                client.cancel_order(o["id"])
            storniert.append(o["symbol"])

    if not storniert:
        print("  [ORB15] Keine offenen Entry-Orders zum Stornieren.")
        return

    if not dry_run:
        state = lade_state()
        state["last_cancel_date"] = today_str
        state["cancelled_symbols"] = storniert
        speichere_state(state)
        sende_orb_discord(
            f"**[ORB15 12:00 NY]** {len(storniert)} unausgeführte Entry-Stop-Order(s) storniert: {', '.join(storniert)}"
        )


def schliesse_orb_eod(client: AlpacaClient, prefix: str, today_str: str, today_iso: str, dry_run: bool):
    heute_orders = client.get_orders(status="all", after=today_iso, nested=True)
    orb_filled: dict[str, dict] = {}
    for o in heute_orders:
        cid = o.get("client_order_id") or ""
        if cid.startswith(prefix) and not cid.endswith("_EOD") and _safe_float(o.get("filled_qty")) > 0:
            sym = o["symbol"]
            orb_filled[sym] = {
                "side": o["side"],
                "qty": int(_safe_float(o.get("filled_qty"))),
                "legs": o.get("legs") or [],
            }

    if not orb_filled:
        print("  [ORB15 EOD] Keine offenen Satelliten-Positionen für Glattstellung.")
        return

    broker_pos = {p["symbol"]: p for p in client.get_positions()}
    open_orders = client.get_orders(status="open", nested=False)
    geschlossen = []

    for sym, info in orb_filled.items():
        if sym not in broker_pos:
            continue
        pos = broker_pos[sym]
        pos_qty = abs(int(_safe_float(pos["qty"])))
        if pos_qty <= 0:
            continue

        leg_ids = {lg["id"] for lg in info["legs"] if lg.get("id")}
        for oo in open_orders:
            if oo["symbol"] == sym and (oo["id"] in leg_ids or (oo.get("client_order_id") or "").startswith(prefix)):
                print(f"  [ORB15 EOD] Storniere Bracket-Leg {oo['type']} auf {sym}")
                if not dry_run:
                    try:
                        client.cancel_order(oo["id"])
                    except Exception as e:
                        print(f"    Warnung Cancel {sym}: {e}")

        if not dry_run:
            time.sleep(0.6)

        close_qty = min(pos_qty, info["qty"])
        close_side = "sell" if info["side"] == "buy" else "buy"
        print(f"  [ORB15 EOD] Schließe Satelliten-Position: {close_side.upper()} {close_qty}x {sym} (Market)")
        if not dry_run:
            client.submit_order({
                "symbol": sym,
                "qty": str(close_qty),
                "side": close_side,
                "type": "market",
                "time_in_force": "day",
                "client_order_id": f"{prefix}_{sym}_EOD",
            })
        geschlossen.append(f"{close_side.upper()} {close_qty}x {sym}")

    if geschlossen and not dry_run:
        state = lade_state()
        state["last_eod_date"] = today_str
        state["eod_closed"] = geschlossen
        speichere_state(state)
        sende_orb_discord(
            "**[ORB15 EOD 15:50 NY]** Satelliten-Positionen glattgestellt: " + ", ".join(geschlossen)
        )
        time.sleep(1.5)
        sync_orb_journal(client, dry_run=False)


def get_active_orb_symbols() -> set[str]:
    """Liefert alle Symbole, die heute vom ORB15-Satelliten verwaltet werden (Schutz für den v8-Kern)."""
    try:
        now_ny = pd.Timestamp.now(tz="America/New_York")
        today_str = now_ny.strftime("%Y-%m-%d")
        prefix = f"ORB15_{now_ny.strftime('%Y%m%d')}"
        client = AlpacaClient()
        orders = client.get_orders(status="all", after=f"{today_str}T00:00:00Z", nested=False)
        return {
            o["symbol"]
            for o in orders
            if (o.get("client_order_id") or "").startswith(prefix)
            and (
                o.get("status") in ("new", "accepted", "held", "pending_new", "partially_filled")
                or _safe_float(o.get("filled_qty")) > 0
            )
        }
    except Exception as e:
        print(f"  [ORB15] Warnung beim Lesen aktiver Satelliten-Symbole: {e}")
        return set()


def run_orb_satellite(dry_run: bool = False, test_scan: bool = False):
    if test_scan:
        dry_run = True

    now_ny = pd.Timestamp.now(tz="America/New_York")
    today_date = now_ny.date()
    now_t = now_ny.time()

    client = AlpacaClient()

    # Immer zuerst geschlossene ORB15-Trades der letzten 5 Tage ins Journal synchronisieren
    if not test_scan:
        sync_orb_journal(client, dry_run=dry_run)

    if test_scan:
        ref_df = client.get_5m_bars("QQQ", tage=10)
        if ref_df.empty:
            print("  [ORB15 TEST] Konnte keine Referenz-Daten für QQQ laden.")
            return
        today_date = ref_df.index[-1].date()

    today_str = today_date.strftime("%Y-%m-%d")
    today_compact = today_date.strftime("%Y%m%d")
    today_iso = f"{today_str}T00:00:00Z"
    prefix = f"ORB15_{today_compact}"

    modus_lbl = f"TestScan={today_str}" if test_scan else f"DryRun={dry_run}"
    print(f"\n=== ORB15 INTRADAY SATELLIT | NY-Zeit: {now_ny.strftime('%Y-%m-%d %H:%M:%S')} | {modus_lbl} ===")

    if not test_scan:
        clock = client.get_clock()
        if not clock.get("is_open") and not dry_run:
            print("  [ORB15] US-Börse geschlossen -> überspringe.")
            return

        if now_t >= dt_time(15, 50):
            schliesse_orb_eod(client, prefix, today_str, today_iso, dry_run=dry_run)
            return

        if now_t >= dt_time(12, 0):
            storniere_unausgefuehrte_orb_orders(client, prefix, today_str, dry_run=dry_run)
            return

        if not (dt_time(9, 45) <= now_t <= dt_time(10, 15)) and not dry_run:
            print("  [ORB15] Außerhalb Scan-Fenster (09:45–10:15 NY). Aktive Bracket-Orders laufen direkt bei Alpaca.")
            return

        state = lade_state()
        heute_orders = client.get_orders(status="all", after=today_iso, nested=False)
        bereits_gesendet = any((o.get("client_order_id") or "").startswith(prefix) for o in heute_orders)
        if (state.get("last_scan_date") == today_str or bereits_gesendet) and not dry_run:
            print(f"  [ORB15] Scan für {today_str} bereits ausgeführt -> keine doppelten Orders.")
            return
    else:
        state = lade_state()

    acc = client.get_account()
    equity = _safe_float(acc.get("equity"))
    bp = _safe_float(acc.get("buying_power"))
    sat_equity = equity * SATELLITE_ALLOCATION
    risk_usd = sat_equity * RISIKO_1R
    max_pos_usd = sat_equity * MAX_POS_ANTEIL

    print(f"  Konto-Equity: {equity:,.2f} $ | Buying Power: {bp:,.2f} $ | Satelliten-Topf (20%): {sat_equity:,.2f} $")
    if bp < 500.0:
        print("  [ORB15] WARNUNG: Zu wenig Buying Power.")
        if not test_scan:
            return
        print("  [ORB15 TEST] Rechne Test-Stückzahlen trotzdem gegen den 20%-Satelliten-Topf durch.")

    offene_broker_syms = {p["symbol"] for p in client.get_positions()}
    if offene_broker_syms:
        print(f"  Geschützte Bestands-Positionen (v8-Kern): {', '.join(sorted(offene_broker_syms))}")

    kandidaten = []
    for sym in ORB_UNIVERSUM:
        if sym in offene_broker_syms:
            continue
        try:
            cand = pruefe_kandidat(client, sym, today_date)
            if cand:
                kandidaten.append(cand)
        except Exception as e:
            print(f"  Warnung Scan {sym}: {e}")

    kandidaten.sort(key=lambda x: x["score"], reverse=True)
    print(f"  Qualifizierte ORB15-Kandidaten ({today_str}): {len(kandidaten)}")

    platziert = 0
    platzierte_orders = []
    discord_zeilen = []
    sim_bp = bp if bp >= 500.0 else sat_equity

    for cand in kandidaten:
        if platziert >= MAX_GLEICHZEITIG:
            break

        sym = cand["sym"]
        side = cand["side"]
        trig = cand["trigger"]
        raw_sl = cand["raw_sl"]

        if side == "SHORT":
            try:
                asset = client.get_asset(sym)
                if not (asset.get("shortable") and asset.get("easy_to_borrow")):
                    print(f"  Überspringe SHORT {sym}: nicht easy-to-borrow.")
                    continue
            except Exception:
                continue

        order_type = "stop"
        entry_ref = trig

        if not test_scan:
            last_px = client.get_latest_price(sym)
            if last_px is None or last_px <= 0:
                continue
            if side == "LONG" and last_px >= trig:
                if (last_px - trig) / trig <= MAX_SLIPPAGE_CHASE:
                    order_type = "market"
                    entry_ref = last_px
                else:
                    print(f"  Überspringe LONG {sym}: bereits über 0,20 % über Trigger ({last_px:.2f} vs {trig:.2f}).")
                    continue
            elif side == "SHORT" and last_px <= trig:
                if (trig - last_px) / trig <= MAX_SLIPPAGE_CHASE:
                    order_type = "market"
                    entry_ref = last_px
                else:
                    print(f"  Überspringe SHORT {sym}: bereits über 0,20 % unter Trigger ({last_px:.2f} vs {trig:.2f}).")
                    continue

        sl_dist = max(entry_ref * 0.003, min(entry_ref * 0.018, abs(entry_ref - raw_sl)))
        if side == "LONG":
            sl_px = round(entry_ref - sl_dist, 2)
            tp_px = round(entry_ref + TP_MULT * sl_dist, 2)
            if sl_px >= entry_ref - 0.01 or tp_px <= entry_ref + 0.01:
                continue
        else:
            sl_px = round(entry_ref + sl_dist, 2)
            tp_px = round(entry_ref - TP_MULT * sl_dist, 2)
            if sl_px <= entry_ref + 0.01 or tp_px >= entry_ref - 0.01:
                continue

        qty = int(min(risk_usd / sl_dist, max_pos_usd / entry_ref, (sim_bp * 0.90) / entry_ref))
        if qty < 1:
            continue

        order_payload = {
            "symbol": sym,
            "qty": str(qty),
            "side": "buy" if side == "LONG" else "sell",
            "type": order_type,
            "time_in_force": "day",
            "order_class": "bracket",
            "take_profit": {"limit_price": f"{tp_px:.2f}"},
            "stop_loss": {"stop_price": f"{sl_px:.2f}"},
            "client_order_id": f"{prefix}_{sym}",
        }
        if order_type == "stop":
            order_payload["stop_price"] = f"{trig:.2f}"

        print(
            f"  -> PLATZIERE {side:<5} {qty:>3}x {sym:<5} [{order_type.upper():<6}] | "
            f"Entry={entry_ref:.2f} | SL={sl_px:.2f} | TP={tp_px:.2f} (3R) | "
            f"RVOL={cand['rvol']} SOT={cand['sot']} Score={cand['score']}"
        )

        order_summary = {
            "symbol": sym,
            "side": side,
            "qty": qty,
            "type": order_type,
            "entry": round(entry_ref, 2),
            "sl": sl_px,
            "tp": tp_px,
            "rvol": cand["rvol"],
            "sot": cand["sot"],
            "score": cand["score"],
        }

        if not dry_run:
            try:
                client.submit_order(order_payload)
                sim_bp -= qty * entry_ref
                platziert += 1
                platzierte_orders.append(order_summary)
                discord_zeilen.append(
                    f"• **{side} {qty}x {sym}** ({order_type.upper()}) | Entry: **{entry_ref:.2f} $** | "
                    f"SL: **{sl_px:.2f} $** | TP: **{tp_px:.2f} $** (3R) | RVOL {cand['rvol']} / SOT {cand['sot']}"
                )
            except Exception as e:
                print(f"    FEHLER Order {sym}: {e}")
        else:
            sim_bp -= qty * entry_ref
            platziert += 1
            platzierte_orders.append(order_summary)

    if not dry_run:
        state["last_scan_date"] = today_str
        state["last_scan_ny"] = now_ny.strftime("%Y-%m-%d %H:%M:%S")
        state["last_placed"] = platziert
        state["qualified_count"] = len(kandidaten)
        state["orders"] = platzierte_orders
        speichere_state(state)

        if discord_zeilen:
            sende_orb_discord(
                f"**[ORB15 INTRADAY SCAN {today_str} | 09:45 NY]**\n" + "\n".join(discord_zeilen)
            )

    print(f"  [ORB15] Durchlauf beendet ({platziert} Bracket-Orders {'simuliert' if dry_run else 'gesendet'}).")


def diagnose_letzte_tage(tage: int = 5):
    client = AlpacaClient()
    print(f"\n=== ORB15 DIAGNOSE: LETZTE {tage} HANDELSTAGE (alle {len(ORB_UNIVERSUM)} Titel) ===")
    dfs = {sym: client.get_5m_bars(sym, tage=35) for sym in ORB_UNIVERSUM}
    ref_days = sorted({d for d in dfs["QQQ"].index.date})[-tage:]

    for d in ref_days:
        treffer = []
        fokus_logs = []
        for sym in ORB_UNIVERSUM:
            cand, grund = pruefe_kandidat_aus_df(sym, dfs[sym], d)
            if cand:
                treffer.append(cand)
            if sym in ("QQQ", "DIA", "IBIT", "GLD"):
                fokus_logs.append(f"{sym}: {grund}")
        treffer.sort(key=lambda x: x["score"], reverse=True)
        top3 = ", ".join(
            f"{c['sym']} {c['side']} @{c['trigger']} (SL {c['raw_sl']} | RVOL {c['rvol']} SOT {c['sot']})"
            for c in treffer[:MAX_GLEICHZEITIG]
        ) or "keine (Balance-Tag)"
        print(f"  {d} | Treffer: {len(treffer):>2} | Top-3: {top3}")
        print("             | Fokus: " + " | ".join(fokus_logs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ORB15 Intraday Live-Satellit")
    parser.add_argument("--dry-run", action="store_true", help="Nur simulieren, keine Orders an Alpaca senden")
    parser.add_argument("--test-scan", action="store_true", help="09:45-Scan sofort auf letztem Handelstag simulieren")
    parser.add_argument("--diagnose", action="store_true", help="Letzte 5 Handelstage inkl. Filter-Gründen prüfen")
    parser.add_argument("--sync-journal", action="store_true", help="Geschlossene ORB15-Trades sofort ins Journal synchronisieren")
    args = parser.parse_args()
    if args.diagnose:
        diagnose_letzte_tage(5)
    elif args.sync_journal:
        cnt = sync_orb_journal(AlpacaClient(), dry_run=args.dry_run)
        print(f"  [ORB15 JOURNAL] {cnt} abgeschlossene Trade(s) synchronisiert.")
    else:
        run_orb_satellite(dry_run=args.dry_run, test_scan=args.test_scan)