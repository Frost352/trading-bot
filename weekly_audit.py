import argparse
from datetime import datetime, time as dt_time, timedelta, timezone
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
import pandas as pd

load_dotenv()

ALPACA_KEY = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID") or ""
ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY") or ""
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL") or ""

KONTO_DATEI = "alpaca_account.json"
JOURNAL_DATEI = "alpaca_journal.csv"
TELEMETRIE_DATEI = "bot_telemetry.json"
ORB_STATE_DATEI = "orb_state.json"


def _http_json(url: str, headers: dict | None = None, method: str = "GET", payload: dict | None = None, timeout: float = 10.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = dict(headers or {"User-Agent": "QuantAudit/1.0"})
    if data is not None and "Content-Type" not in hdrs:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _alpaca_headers() -> dict:
    return {
        "APCA-API-KEY-ID": ALPACA_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET,
        "Accept": "application/json",
        "User-Agent": "QuantAudit/1.0",
    }


def _lade_json(pfad: str, fallback):
    if os.path.exists(pfad):
        try:
            with open(pfad, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return fallback


def _fmt_usd(val: float, plus: bool = False) -> str:
    sign = "+" if (plus and val > 0) else ""
    return f"{sign}{val:,.2f} $".replace(",", "X").replace(".", ",").replace("X", ".")


def _sende_discord(payload: dict, dry_run: bool):
    emb = payload["embeds"][0]
    print(f"=== {emb['title']} ===")
    for f in emb.get("fields", []):
        print(f"\n[{f['name']}]\n{f['value']}")
    if dry_run:
        print("\n[Dry-Run] Nicht an Discord gesendet.")
        return
    if not DISCORD_WEBHOOK_URL:
        print("[Fehler] DISCORD_WEBHOOK_URL fehlt.", file=sys.stderr)
        sys.exit(1)
    _http_json(
        DISCORD_WEBHOOK_URL,
        headers={"Content-Type": "application/json", "User-Agent": "QuantAudit/1.0"},
        method="POST",
        payload=payload,
        timeout=10.0,
    )
    print("\n[OK] Discord-Nachricht gesendet.")


def berechne_slippage_audit(tage: int = 7) -> dict:
    leer = {"count": 0, "avg_bps": 0.0, "max_bps": 0.0, "cost_usd": 0.0, "details": []}
    if not (ALPACA_KEY and ALPACA_SECRET):
        return leer

    after_iso = (datetime.now(timezone.utc) - timedelta(days=tage)).strftime("%Y-%m-%dT%H:%M:%SZ")
    params = urllib.parse.urlencode({
        "status": "closed",
        "limit": "200",
        "after": after_iso,
        "direction": "desc",
    })
    try:
        orders = _http_json(
            f"https://paper-api.alpaca.markets/v2/orders?{params}",
            headers=_alpaca_headers(),
            timeout=10.0,
        )
    except Exception as e:
        print(f"[Warnung] Alpaca Order-Historie nicht abrufbar: {e}")
        return leer

    if not isinstance(orders, list):
        return leer

    bps_liste, details = [], []
    cost_usd = 0.0
    for o in orders:
        if str(o.get("status", "")).lower() != "filled":
            continue
        otype = str(o.get("type", "")).lower()
        if otype not in ("stop", "stop_limit"):
            continue
        ref = float(o.get("stop_price") or 0.0)
        fill = float(o.get("filled_avg_price") or 0.0)
        qty = float(o.get("filled_qty") or 0.0)
        side = str(o.get("side", "")).lower()
        sym = str(o.get("symbol", "?"))
        if ref <= 0 or fill <= 0 or qty <= 0:
            continue

        # Positiv = ungünstige Slippage (teurer gekauft / billiger verkauft)
        diff = (fill - ref) if side == "buy" else (ref - fill)
        bps = (diff / ref) * 10_000.0
        usd = diff * qty
        bps_liste.append(bps)
        cost_usd += usd
        details.append({"sym": sym, "side": side.upper(), "bps": round(bps, 1), "usd": round(usd, 2)})

    if not bps_liste:
        return leer

    details.sort(key=lambda x: -x["bps"])
    return {
        "count": len(bps_liste),
        "avg_bps": round(sum(bps_liste) / len(bps_liste), 1),
        "max_bps": round(max(bps_liste), 1),
        "cost_usd": round(cost_usd, 2),
        "details": details[:5],
    }


def analysiere_wochen_journal() -> dict:
    jetzt_de = datetime.now(ZoneInfo("Europe/Berlin"))
    montag = (jetzt_de - timedelta(days=jetzt_de.weekday())).date()
    leer = {
        "wk_n": 0, "wk_wr": 0.0, "wk_pf": 0.0, "wk_sum": 0.0,
        "wk_v8": 0.0, "wk_orb": 0.0, "best": None, "worst": None,
        "all_n": 0, "all_wr": 0.0, "all_pf": 0.0,
    }
    if not os.path.exists(JOURNAL_DATEI):
        return leer
    try:
        df = pd.read_csv(JOURNAL_DATEI)
        if df.empty:
            return leer
    except Exception:
        return leer

    def _agg(rows):
        pnls = [float(r.get("Gewinn_USD", 0.0) or 0.0) for r in rows]
        wins = [x for x in pnls if x > 0]
        losses = [x for x in pnls if x < 0]
        gp, gl = sum(wins), abs(sum(losses))
        pf = round(gp / gl, 2) if gl > 0 else (9.99 if gp > 0 else 0.0)
        wr = round((len(wins) / len(pnls)) * 100.0, 1) if pnls else 0.0
        return len(pnls), wr, pf, round(sum(pnls), 2)

    all_rows = df.to_dict(orient="records")
    all_n, all_wr, all_pf, _ = _agg(all_rows)

    wk_rows, wk_v8, wk_orb = [], 0.0, 0.0
    for r in all_rows:
        ts = pd.to_datetime(str(r.get("Ausstieg_Zeit", "")), errors="coerce")
        if pd.isna(ts) or ts.date() < montag:
            continue
        wk_rows.append(r)
        pnl = float(r.get("Gewinn_USD", 0.0) or 0.0)
        if "ORB" in str(r.get("Strategie", "")).upper():
            wk_orb += pnl
        else:
            wk_v8 += pnl

    wk_n, wk_wr, wk_pf, wk_sum = _agg(wk_rows)
    best = max(wk_rows, key=lambda r: float(r.get("Gewinn_USD", 0.0) or 0.0)) if wk_rows else None
    worst = min(wk_rows, key=lambda r: float(r.get("Gewinn_USD", 0.0) or 0.0)) if wk_rows else None

    return {
        "wk_n": wk_n, "wk_wr": wk_wr, "wk_pf": wk_pf, "wk_sum": wk_sum,
        "wk_v8": round(wk_v8, 2), "wk_orb": round(wk_orb, 2),
        "best": (str(best.get("Symbol", "")), float(best.get("Gewinn_USD", 0.0) or 0.0)) if best else None,
        "worst": (str(worst.get("Symbol", "")), float(worst.get("Gewinn_USD", 0.0) or 0.0)) if worst else None,
        "all_n": all_n, "all_wr": all_wr, "all_pf": all_pf,
    }


def run_weekly_audit(dry_run: bool, ny_guard: bool):
    jetzt_ny = datetime.now(ZoneInfo("America/New_York"))
    jetzt_de = datetime.now(ZoneInfo("Europe/Berlin"))
    if ny_guard and not (jetzt_ny.weekday() == 4 and jetzt_ny.hour == 16 and 5 <= jetzt_ny.minute <= 50):
        print(f"[Weekly-Guard] Übersprungen — NY-Zeit ist {jetzt_ny.strftime('%A %H:%M')}.")
        return

    konto = _lade_json(KONTO_DATEI, {"startkapital": 100_000.0, "peak_equity": 100_000.0})
    telemetrie = _lade_json(TELEMETRIE_DATEI, {})
    acc = {}
    if ALPACA_KEY and ALPACA_SECRET:
        try:
            acc = _http_json("https://paper-api.alpaca.markets/v2/account", headers=_alpaca_headers())
        except Exception:
            pass

    start_kap = float(konto.get("startkapital", 100_000.0))
    equity = float(acc.get("equity") or telemetrie.get("broker_equity") or start_kap)
    peak_eq = max(float(konto.get("peak_equity", start_kap)), equity, start_kap)
    dd_pct = round(((equity - peak_eq) / peak_eq) * 100.0, 2)
    kill_switch = bool(telemetrie.get("kill_switch", False))

    wk = analysiere_wochen_journal()
    slip = berechne_slippage_audit(tage=7)

    checks = [
        (wk["all_n"] >= 30, f"Stichprobe ≥ 30 Trades ({wk['all_n']}/30)"),
        (wk["all_pf"] >= 1.30, f"Profit Factor ≥ 1,30 ({wk['all_pf']:.2f})"),
        (dd_pct > -10.0 and not kill_switch, f"Drawdown > -10% ({dd_pct:.2f}%)"),
        (slip["count"] == 0 or slip["avg_bps"] <= 15.0, f"Ø Stop-Slippage ≤ 15 bps ({slip['avg_bps']:+.1f} bps)"),
    ]
    score = sum(1 for ok, _ in checks if ok)
    check_txt = "\n".join(f"{'✅' if ok else '⬜'} {lbl}" for ok, lbl in checks)

    slip_lines = (
        f"**Ausgelöste Stop-Orders (7d):** {slip['count']}\n"
        f"**Ø Slippage:** {slip['avg_bps']:+.1f} bps | **Max:** {slip['max_bps']:+.1f} bps\n"
        f"**Slippage-Kosten:** {_fmt_usd(slip['cost_usd'], True)}"
    )
    if slip["details"]:
        top_s = ", ".join(f"`{d['sym']}` {d['bps']:+.1f}bps" for d in slip["details"][:3])
        slip_lines += f"\n**Auffälligste Fills:** {top_s}"

    hl_txt = "_Keine abgeschlossenen Trades diese Woche._"
    if wk["wk_n"] > 0:
        b_sym, b_val = wk["best"]
        w_sym, w_val = wk["worst"]
        hl_txt = (
            f"**Trades:** {wk['wk_n']} | **WR:** {wk['wk_wr']}% | **PF:** {wk['wk_pf']:.2f}\n"
            f"**Wochen-PnL:** **{_fmt_usd(wk['wk_sum'], True)}** *(v8: {_fmt_usd(wk['wk_v8'], True)} | ORB15: {_fmt_usd(wk['wk_orb'], True)})*\n"
            f"**Best:** `{b_sym}` {_fmt_usd(b_val, True)} | **Worst:** `{w_sym}` {_fmt_usd(w_val, True)}"
        )

    kw = jetzt_de.isocalendar().week
    payload = {
        "username": "QUANT TERMINAL • Wochen-Audit",
        "embeds": [
            {
                "title": f"📈 Wochen- & Slippage-Audit — KW {kw} ({jetzt_de.strftime('%d.%m.%Y')})",
                "color": 0x10B981 if wk["wk_sum"] >= 0 else 0xF59E0B,
                "fields": [
                    {"name": "🗓️ 80/20 Wochenbilanz (Mo–Fr)", "value": hl_txt, "inline": False},
                    {"name": "⚡ Execution & Slippage (Alpaca Stop-Fills)", "value": slip_lines, "inline": False},
                    {
                        "name": f"🚦 Paper-to-Live Readiness ({score}/{len(checks)})",
                        "value": f"**Equity:** {_fmt_usd(equity)} | **DD:** {dd_pct:.2f}%\n{check_txt}",
                        "inline": False,
                    },
                ],
                "footer": {"text": f"Quant v8 + ORB15 • Stand {jetzt_de.strftime('%d.%m.%Y %H:%M MEZ')}"},
            }
        ],
    }
    _sende_discord(payload, dry_run)


def _bot_state_alter_minuten() -> int | None:
    try:
        res = subprocess.run(
            ["git", "log", "-1", "--format=%ct", "origin/bot-state"],
            capture_output=True, text=True, timeout=6, check=False,
        )
        if res.returncode == 0 and res.stdout.strip().isdigit():
            ts = int(res.stdout.strip())
            return max(0, int((datetime.now(timezone.utc).timestamp() - ts) / 60.0))
    except Exception:
        pass
    if os.path.exists(TELEMETRIE_DATEI):
        return max(0, int((datetime.now(timezone.utc).timestamp() - os.path.getmtime(TELEMETRIE_DATEI)) / 60.0))
    return None


def run_watchdog(dry_run: bool, ny_guard: bool, max_age_min: int):
    jetzt_ny = datetime.now(ZoneInfo("America/New_York"))
    jetzt_de = datetime.now(ZoneInfo("Europe/Berlin"))
    t_ny = jetzt_ny.time()

    if ny_guard:
        if jetzt_ny.weekday() >= 5 or not (dt_time(9, 35) <= t_ny <= dt_time(16, 10)):
            print(f"[Watchdog-Guard] Außerhalb US-Handelszeit ({jetzt_ny.strftime('%A %H:%M NY')}).")
            return

    probleme = []
    age_min = _bot_state_alter_minuten()
    if age_min is None:
        probleme.append("`bot-state` / `bot_telemetry.json` nicht gefunden.")
    elif age_min > max_age_min:
        probleme.append(f"Letzter `bot-state`-Sync vor **{age_min} Min** (Grenze: {max_age_min} Min) — Cron `trading_bot.yml` prüfen!")

    telemetrie = _lade_json(TELEMETRIE_DATEI, {})
    if bool(telemetrie.get("kill_switch", False)):
        probleme.append("**KILL-SWITCH AKTIV** — neue Entries sind gesperrt.")

    orb_state = telemetrie.get("orb15_state") or _lade_json(ORB_STATE_DATEI, {})
    if orb_state and t_ny >= dt_time(9, 55):
        heute_ny = jetzt_ny.strftime("%Y-%m-%d")
        last_scan = str(orb_state.get("last_scan_date", "-"))
        if last_scan != heute_ny:
            probleme.append(f"ORB15-Scan für heute (`{heute_ny}`) noch nicht erfasst (letzter Stand: `{last_scan}`).")

    if not probleme:
        print(f"[Watchdog OK] bot-state Alter: {age_min} Min | Keine Störungen ({jetzt_de.strftime('%H:%M MEZ')}).")
        return

    payload = {
        "username": "QUANT TERMINAL • Watchdog",
        "embeds": [
            {
                "title": f"🚨 Cloud-Watchdog Alarm — {jetzt_de.strftime('%d.%m.%Y %H:%M MEZ')}",
                "color": 0xDC2626,
                "fields": [
                    {
                        "name": "Erkannte Störungen",
                        "value": "\n".join(f"• {p}" for p in probleme),
                        "inline": False,
                    }
                ],
                "footer": {"text": f"NY-Zeit: {jetzt_ny.strftime('%H:%M')} • Prüfe GitHub Actions"},
            }
        ],
    }
    _sende_discord(payload, dry_run)


def main():
    parser = argparse.ArgumentParser(description="Wochen-/Slippage-Audit & Cloud-Watchdog")
    parser.add_argument("--mode", choices=["weekly", "watchdog"], required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ny-guard", action="store_true")
    parser.add_argument("--max-age-min", type=int, default=30)
    args = parser.parse_args()

    if args.mode == "weekly":
        run_weekly_audit(args.dry_run, args.ny_guard)
    else:
        run_watchdog(args.dry_run, args.ny_guard, args.max_age_min)


if __name__ == "__main__":
    main()