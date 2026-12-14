import argparse
from datetime import datetime
import json
import os
import sys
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
KILL_SWITCH_DD_PCT = -21.5


def _http_json(url: str, headers: dict | None = None, method: str = "GET", payload: dict | None = None, timeout: float = 8.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = dict(headers or {"User-Agent": "QuantDailyReport/1.0"})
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
        "User-Agent": "QuantDailyReport/1.0",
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


def hole_alpaca_daten() -> tuple[dict, list[dict], list[dict]]:
    if not (ALPACA_KEY and ALPACA_SECRET):
        return {}, [], []
    hdrs = _alpaca_headers()
    acc, pos, ords = {}, [], []
    try:
        acc = _http_json("https://paper-api.alpaca.markets/v2/account", headers=hdrs)
    except Exception as e:
        print(f"[Warnung] Account-Abruf fehlgeschlagen: {e}")
    try:
        res = _http_json("https://paper-api.alpaca.markets/v2/positions", headers=hdrs)
        if isinstance(res, list):
            pos = res
    except Exception as e:
        print(f"[Warnung] Positions-Abruf fehlgeschlagen: {e}")
    try:
        res = _http_json("https://paper-api.alpaca.markets/v2/orders?status=open&limit=50", headers=hdrs)
        if isinstance(res, list):
            ords = res
    except Exception as e:
        print(f"[Warnung] Order-Abruf fehlgeschlagen: {e}")
    return acc, pos, ords


def analysiere_journal(datum_ny: str, datum_de: str) -> dict:
    leer = {
        "today_trades": [],
        "today_v8_pnl": 0.0,
        "today_orb_pnl": 0.0,
        "all_n": 0,
        "all_wr": 0.0,
        "all_pf": 0.0,
        "all_v8_real": 0.0,
        "all_orb_real": 0.0,
    }
    if not os.path.exists(JOURNAL_DATEI):
        return leer
    try:
        df = pd.read_csv(JOURNAL_DATEI)
        if df.empty:
            return leer
    except Exception:
        return leer

    today_trades = []
    today_v8, today_orb = 0.0, 0.0
    all_v8, all_orb = 0.0, 0.0
    pnls = []

    for row in df.to_dict(orient="records"):
        pnl = float(row.get("Gewinn_USD", 0.0) or 0.0)
        strat = str(row.get("Strategie", "V8"))
        sym = str(row.get("Symbol", "?"))
        exit_t = str(row.get("Ausstieg_Zeit", ""))
        grund = str(row.get("Grund", ""))
        is_orb = "ORB" in strat.upper()

        pnls.append(pnl)
        if is_orb:
            all_orb += pnl
        else:
            all_v8 += pnl

        if exit_t.startswith(datum_ny) or exit_t.startswith(datum_de):
            today_trades.append({
                "sym": sym,
                "engine": "ORB15" if is_orb else "v8",
                "pnl": pnl,
                "grund": grund,
            })
            if is_orb:
                today_orb += pnl
            else:
                today_v8 += pnl

    wins = [x for x in pnls if x > 0]
    losses = [x for x in pnls if x < 0]
    gp, gl = sum(wins), abs(sum(losses))
    pf = round(gp / gl, 2) if gl > 0 else (9.99 if gp > 0 else 0.0)
    wr = round((len(wins) / len(pnls)) * 100.0, 1) if pnls else 0.0

    return {
        "today_trades": today_trades,
        "today_v8_pnl": round(today_v8, 2),
        "today_orb_pnl": round(today_orb, 2),
        "all_n": len(pnls),
        "all_wr": wr,
        "all_pf": pf,
        "all_v8_real": round(all_v8, 2),
        "all_orb_real": round(all_orb, 2),
    }


def baue_report_embed() -> dict:
    jetzt_de = datetime.now(ZoneInfo("Europe/Berlin"))
    jetzt_ny = datetime.now(ZoneInfo("America/New_York"))
    datum_de = jetzt_de.strftime("%Y-%m-%d")
    datum_ny = jetzt_ny.strftime("%Y-%m-%d")

    konto = _lade_json(KONTO_DATEI, {"startkapital": 100_000.0, "peak_equity": 100_000.0, "cash_pool": 100_000.0})
    telemetrie = _lade_json(TELEMETRIE_DATEI, {})
    orb_state = telemetrie.get("orb15_state") or _lade_json(ORB_STATE_DATEI, {})
    orb_geschuetzt = set(telemetrie.get("orb_geschuetzte_symbole", []))
    for o in (orb_state.get("orders") or []):
        if isinstance(o, dict) and o.get("symbol"):
            orb_geschuetzt.add(str(o["symbol"]))

    acc, broker_pos, open_orders = hole_alpaca_daten()
    jrn = analysiere_journal(datum_ny, datum_de)

    start_kap = float(konto.get("startkapital", 100_000.0))
    equity = float(acc.get("equity") or telemetrie.get("broker_equity") or konto.get("cash_pool") or start_kap)
    last_equity = float(acc.get("last_equity") or equity)
    cash = float(acc.get("cash") or telemetrie.get("broker_cash") or konto.get("cash_pool") or 0.0)

    day_pnl = round(equity - last_equity, 2)
    day_pct = round((day_pnl / last_equity) * 100.0, 2) if last_equity > 0 else 0.0
    total_pnl = round(equity - start_kap, 2)
    total_pct = round((total_pnl / start_kap) * 100.0, 2) if start_kap > 0 else 0.0

    peak_eq = max(float(konto.get("peak_equity", start_kap)), equity, start_kap)
    dd_pct = round(((equity - peak_eq) / peak_eq) * 100.0, 2)
    puffer_ks = round(dd_pct - KILL_SWITCH_DD_PCT, 2)
    kill_switch = bool(telemetrie.get("kill_switch", False))

    v8_open_pnl, orb_open_pnl = 0.0, 0.0
    pos_zeilen = []
    for p in broker_pos:
        sym = str(p.get("symbol", "?"))
        pl = float(p.get("unrealized_pl", 0.0) or 0.0)
        plpc = float(p.get("unrealized_plpc", 0.0) or 0.0) * 100.0
        mv = float(p.get("market_value", 0.0) or 0.0)
        is_orb = sym in orb_geschuetzt
        if is_orb:
            orb_open_pnl += pl
        else:
            v8_open_pnl += pl
        tag = "ORB15" if is_orb else "v8"
        emoji = "🟢" if pl >= 0 else "🔴"
        pos_zeilen.append(f"{emoji} `{sym:<7}` [{tag}] {_fmt_usd(pl, True)} ({plpc:+.1f}%) | Wert {_fmt_usd(mv)}")

    heute_zeilen = []
    for t in jrn["today_trades"][:10]:
        emoji = "✅" if t["pnl"] >= 0 else "❌"
        heute_zeilen.append(f"{emoji} `{t['sym']:<7}` [{t['engine']}] {_fmt_usd(t['pnl'], True)} — {t['grund'][:32]}")

    orb_scan_info = "Kein Scan heute"
    if orb_state.get("last_scan_date") == datum_ny:
        placed = orb_state.get("last_placed", 0)
        qual = orb_state.get("qualified_count", 0)
        eod = len(orb_state.get("eod_closed") or [])
        orb_scan_info = f"{placed}/{qual} Orders platziert | {eod} EOD geschlossen"

    v8_gesamt = round(jrn["all_v8_real"] + v8_open_pnl, 2)
    orb_gesamt = round(jrn["all_orb_real"] + orb_open_pnl, 2)

    farbe = 0x10B981 if day_pnl >= 0 else 0xF43F5E
    if kill_switch:
        farbe = 0xDC2626

    fields = [
        {
            "name": "💼 Konto & Tages-PnL",
            "value": (
                f"**Equity:** {_fmt_usd(equity)}\n"
                f"**Heute:** **{_fmt_usd(day_pnl, True)}** ({day_pct:+.2f}%)\n"
                f"**Gesamt:** {_fmt_usd(total_pnl, True)} ({total_pct:+.2f}%)\n"
                f"**Cash / Margin:** {_fmt_usd(cash)}"
            ),
            "inline": True,
        },
        {
            "name": "⚖️ 80/20 Split-Bilanz",
            "value": (
                f"**80% Quant v8:** {_fmt_usd(v8_gesamt, True)}\n"
                f"*(Heute real.: {_fmt_usd(jrn['today_v8_pnl'], True)} | Offen: {_fmt_usd(v8_open_pnl, True)})*\n"
                f"**20% ORB15:** {_fmt_usd(orb_gesamt, True)}\n"
                f"*(Heute real.: {_fmt_usd(jrn['today_orb_pnl'], True)} | {orb_scan_info})*"
            ),
            "inline": True,
        },
        {
            "name": "🛡️ Risiko & Statistik",
            "value": (
                f"**Drawdown:** {dd_pct:.2f}% (Puffer bis Kill-Switch: +{puffer_ks:.2f}%)\n"
                f"**Kill-Switch:** {'🚨 AKTIV' if kill_switch else 'OK'}\n"
                f"**Journal ({jrn['all_n']} Trades):** WR {jrn['all_wr']}% | PF {jrn['all_pf']:.2f} | Offene Orders: {len(open_orders)}"
            ),
            "inline": False,
        },
        {
            "name": f"📌 Offene Positionen ({len(pos_zeilen)})",
            "value": "\n".join(pos_zeilen[:10]) if pos_zeilen else "_Aktuell komplett in Cash._",
            "inline": False,
        },
        {
            "name": f"🧾 Abgeschlossene Trades heute ({len(jrn['today_trades'])})",
            "value": "\n".join(heute_zeilen) if heute_zeilen else "_Keine abgeschlossenen Exits heute._",
            "inline": False,
        },
    ]

    return {
        "username": "QUANT TERMINAL • Abendreport",
        "embeds": [
            {
                "title": f"📊 22:05 Tagesbilanz — {jetzt_de.strftime('%d.%m.%Y')}",
                "color": farbe,
                "fields": fields,
                "footer": {"text": f"Quant v8 (80%) + ORB15 (20%) • Stand {jetzt_de.strftime('%H:%M MEZ')} / {jetzt_ny.strftime('%H:%M NY')}"},
            }
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Kombinierter 22:05-MEZ Discord-Abendreport (v8 + ORB15)")
    parser.add_argument("--dry-run", action="store_true", help="Report nur in der Konsole ausgeben, nicht an Discord senden")
    parser.add_argument("--ny-close-guard", action="store_true", help="Nur senden, wenn New York zwischen 16:00 und 16:45 Uhr ist (Sommer-/Winterzeit-Schutz)")
    args = parser.parse_args()

    if args.ny_close_guard:
        ny = datetime.now(ZoneInfo("America/New_York"))
        if ny.weekday() >= 5 or not (ny.hour == 16 and 0 <= ny.minute <= 45):
            print(f"[Guard] Übersprungen — aktuelle NY-Zeit ist {ny.strftime('%A %H:%M')}.")
            return

    payload = baue_report_embed()
    emb = payload["embeds"][0]

    print(f"=== {emb['title']} ===")
    for f in emb["fields"]:
        print(f"\n[{f['name']}]\n{f['value']}")

    if args.dry_run:
        print("\n[Dry-Run] Nicht an Discord gesendet.")
        return

    if not DISCORD_WEBHOOK_URL:
        print("[Fehler] DISCORD_WEBHOOK_URL fehlt in .env / Secrets.", file=sys.stderr)
        sys.exit(1)

    _http_json(
        DISCORD_WEBHOOK_URL,
        headers={"Content-Type": "application/json", "User-Agent": "QuantDailyReport/1.0"},
        method="POST",
        payload=payload,
        timeout=10.0,
    )
    print("\n[OK] Abendreport erfolgreich an Discord gesendet.")


if __name__ == "__main__":
    main()