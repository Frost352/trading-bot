"""
forward_check.py  -  Paper-Phase Kontrolle fuer den Quant-v8-Bot
==================================================================
Liest deine Bot-Dateien und ANDERT NICHTS. Prueft:
  1. Laeuft der Bot in der erwarteten Trade-Frequenz?
  2. Was ist das Ergebnis bisher (Summe, Trefferquote, je Strategie)?
  3. Wie tief ist der Drawdown gegenueber der Kill-Switch-Grenze?
  4. Gibt es operative Fehler? (Uebergroesse, Hebel, Broker-Abweichung,
     veraltete Daten, Mehrfachkaeufe am selben Tag)

SPIELREGELN FUER DIE PAPER-PHASE (verbindlich, nicht nach Ergebnis aendern):
  * Entscheidung fruehestens nach 3 Monaten UND 40 abgeschlossenen v8-Trades.
  * Kill-Switch bei -21,5 % Drawdown: keine neuen Einstiege. Erst pruefen, dann entscheiden.
  * Kein Hebel, kein neues Universum, keine neue Strategie in dieser Zeit.
  * Betriebsfixes an der Ausfuehrung sind erlaubt. Strategieaenderungen sind es nicht.
  * Neue Ideen gehen auf eine Liste und werden erst nach der Auswertung angefasst.

Nicht geprueft wird hier die Fill-Qualitaet (Kaufpreis gegen Open). Das braucht
Tageskurse und kommt im naechsten Schritt dazu.

Start:  python forward_check.py                    (Start = erster v8-Trade)
        python forward_check.py --start 2026-12-11 (Start = Tag des v8-Livegangs)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime

import pandas as pd

KONTO = "alpaca_account.json"
JOURNAL = "alpaca_journal.csv"
TELEMETRIE = "bot_telemetry.json"
PAPER = "paper_config.json"
ERLAUBTE_STRATEGIEN = {"RSI2_LONG", "TREND_LONG"}
MAX_PROZENT_POSITION = 0.25   # Uebergroesse: eine Position ueber 25 % des Topfes
MAX_HEBEL = 1.05              # v8 ist 1,0x; alles darueber ist ein Fehler
MAX_ALTER_STUNDEN = 36        # Telemetrie aelter als das -> Bot laeuft nicht
MAX_TRADES_JE_TAG = 2         # mehr Trades desselben Symbols an einem Tag -> Verdacht auf Doppelkauf


def lade_json(pfad: str):
    if not os.path.exists(pfad):
        return None
    with open(pfad, encoding="utf-8") as f:
        return json.load(f)


def zeit(s) -> pd.Timestamp:
    return pd.to_datetime(str(s).replace(" MEZ", ""), errors="coerce")


def v8_schluessel(paper: dict) -> set[str]:
    return {
        f"{sym} | {st}"
        for sym, strats in paper["universum"].items()
        for st in strats
        if st in ERLAUBTE_STRATEGIEN
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None, help="Starttag der Paper-Phase, z. B. 2026-12-11")
    args = ap.parse_args()

    paper = lade_json(PAPER)
    konto = lade_json(KONTO)
    tel = lade_json(TELEMETRIE)
    flags: list[str] = []

    print("=" * 74)
    print("PAPER-PHASE CHECK  (nur Lesen, keine Aenderungen)")
    print("=" * 74)

    if paper is None:
        raise SystemExit("paper_config.json fehlt. Erst quant_final_v8.py --run ausfuehren.")

    # ---------- 1) Trades ----------
    jetzt = pd.Timestamp(datetime.now())
    if os.path.exists(JOURNAL):
        j = pd.read_csv(JOURNAL)
        j = j[j["Strategie"].isin(v8_schluessel(paper))].copy()
    else:
        j = pd.DataFrame()

    if not j.empty:
        j["einstieg"] = j["Einstieg_Zeit"].map(zeit)
        j["ausstieg"] = j["Ausstieg_Zeit"].map(zeit)
    start = pd.Timestamp(args.start) if args.start else (
        j["einstieg"].min().normalize() if not j.empty else jetzt.normalize()
    )
    if not j.empty:
        j = j[j["einstieg"] >= start]

    tage = max((jetzt - start).days, 0)
    wochen = max(tage / 7.0, 0.1)
    n = len(j)
    erwartet = float(paper["paper_abnahme"]["trades_pro_woche_erwartet"])

    print(f"\n1) TRADES seit {start:%Y-%m-%d}  ({tage} Tage)")
    print(f"   Abgeschlossene v8-Trades : {n}  (Ziel fuer Abnahme: 40)")
    if wochen >= 1:
        rate = n / wochen
        print(f"   Trades pro Woche         : {rate:.2f}  (Backtest erwartet: {erwartet:.2f})")
        if wochen >= 4 and n > 0 and (rate < 0.5 * erwartet or rate > 1.7 * erwartet):
            flags.append(f"Trade-Frequenz {rate:.2f}/Woche liegt ausserhalb 0,5x bis 1,7x der Erwartung")
    else:
        print(f"   Trades pro Woche         : noch zu frueh (unter 1 Woche), keine Aussage")
    if n == 0:
        print("   Noch keine abgeschlossenen v8-Trades. Bei Bear-Markt-Lagen ist das normal.")

    if n > 0:
        gewinn = j["Gewinn_USD"].sum()
        win = (j["Gewinn_USD"] > 0).mean() * 100
        print(f"\n2) ERGEBNIS (abgeschlossene Trades)")
        print(f"   Summe Gewinn/Verlust     : {gewinn:+,.2f} $")
        print(f"   Trefferquote             : {win:.1f} %")
        print(f"   Ø Gewinn je Trade        : {j['Gewinn_Pct'].mean():+.2f} %")
        for strat, g in j.groupby("Strategie"):
            print(f"   {strat:<22} {len(g):>3} Trades  {g['Gewinn_USD'].sum():+10,.2f} $  "
                  f"Trefferquote {(g['Gewinn_USD'] > 0).mean() * 100:5.1f} %")

        mehrfach = j.assign(tag=j["einstieg"].dt.date).groupby(["Symbol", "tag"]).size()
        verdaechtig = mehrfach[mehrfach > MAX_TRADES_JE_TAG]
        for (sym, tag), anz in verdaechtig.items():
            flags.append(f"Mehrfach-Trades: {sym} am {tag} ({anz}x) - Verdacht auf Doppelkauf")

    # ---------- 3) Drawdown ----------
    print("\n3) DRAWDOWN GEGEN KILL-SWITCH")
    grenze = float(paper.get("kill_switch_drawdown", -0.215))
    dd = None
    if tel and konto:
        wert = float(tel.get("portfolio_wert", 0.0))
        peak = float(konto.get("peak_equity", 0.0))
        dd = (wert - peak) / peak if peak > 0 else 0.0
        print(f"   Portfolio aktuell        : {wert:,.2f} $  (Hoechststand {peak:,.2f} $)")
        print(f"   Drawdown aktuell         : {dd * 100:+.2f} %  (Kill-Switch bei {grenze * 100:.1f} %)")
        if dd <= grenze:
            flags.append(f"Kill-Switch-Grenze erreicht ({dd * 100:.1f} %) - Ursache pruefen")
    else:
        print("   Keine Konto-/Telemetriedaten gefunden.")
    if konto and konto.get("kill_switch", False):
        print("   Kill-Switch ist AKTIV (keine neuen Einstiege).")
        flags.append("Kill-Switch ist aktiv")

    # ---------- 4) Operative Checks ----------
    print("\n4) OPERATIVE CHECKS")
    if tel is None:
        flags.append("bot_telemetry.json fehlt - Bot hat noch nie gelaufen oder Sync fehlt")
    else:
        alter_h = (time.time() - os.path.getmtime(TELEMETRIE)) / 3600.0
        print(f"   Telemetrie-Alter         : {alter_h:.1f} Stunden")
        if alter_h > MAX_ALTER_STUNDEN:
            flags.append(f"Telemetrie {alter_h:.0f} h alt - Bot laeuft nicht (GitHub Actions pruefen)")

        hebel = float(tel.get("aktueller_hebel", 0.0))
        margin = float(tel.get("margin_genutzt", 0.0))
        print(f"   Hebel                    : {hebel:.2f}x  (erlaubt: 1,0x)")
        if hebel > MAX_HEBEL:
            flags.append(f"Hebel {hebel:.2f}x ueber 1,0x")
        if margin > 0:
            flags.append(f"Margin-Kredit {margin:,.2f} $ aktiv")

        if konto and tel.get("portfolio_wert"):
            wert = float(tel["portfolio_wert"])
            for key, b in konto.get("buckets", {}).items():
                p = b.get("position")
                if p:
                    anteil = float(p["investiert_usd"]) / wert
                    if anteil > MAX_PROZENT_POSITION:
                        flags.append(f"Uebergroesse: {key} ist {anteil * 100:.0f} % des Topfes")

        if konto:
            konto_units: dict[str, float] = {}
            for key, b in konto.get("buckets", {}).items():
                p = b.get("position")
                if p:
                    sym = key.split(" | ")[0].replace("/", "")
                    konto_units[sym] = konto_units.get(sym, 0.0) + float(p["units"])
            broker = {p["symbol"]: float(p["qty"]) for p in tel.get("broker_positionen", [])}
            for sym in sorted(set(konto_units) | set(broker)):
                a, b_ = konto_units.get(sym, 0.0), broker.get(sym, 0.0)
                if abs(a - b_) > max(1e-4, 0.01 * max(abs(a), abs(b_))):
                    flags.append(f"Broker-Abweichung {sym}: Bot {a:g} vs. Alpaca {b_:g} Stueck")
            if broker:
                print(f"   Offene Broker-Positionen : {', '.join(f'{s} {q:g}' for s, q in broker.items())}")
            else:
                print("   Offene Broker-Positionen : keine")

    # ---------- Entscheidung ----------
    print("\n" + "=" * 74)
    print("STATUS")
    print("=" * 74)
    kriterien = [
        ("Dauer: mindestens 3 Monate", tage >= 90),
        ("Trades: mindestens 40 abgeschlossen", n >= 40),
        ("Kill-Switch nicht ausgeloest", not (konto or {}).get("kill_switch", False)),
        ("Drawdown oberhalb der Grenze", dd is None or dd > grenze),
    ]
    for text, ok in kriterien:
        print(f"  [{'OK' if ok else '--'}] {text}")

    if flags:
        print("\n  OPERATIVE FLAGS (vor jeder Auswertung klaeren):")
        for f in flags:
            print(f"   ! {f}")
    else:
        print("\n  Keine operativen Flags.")

    if flags:
        print("\nERGEBNIS: ACHTUNG. Erst die Flags klaeren, dann weiterbeobachten.")
    elif all(ok for _, ok in kriterien):
        print("\nERGEBNIS: Abnahme moeglich. Entscheidung ueber Weiterbetrieb, nicht ueber Hebel.")
    else:
        print("\nERGEBNIS: Noch nicht entscheidbar. Weiter beobachten, nichts aendern.")


if __name__ == "__main__":
    main()
