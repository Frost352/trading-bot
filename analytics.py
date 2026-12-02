import json
import os
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

JOURNALE = {
    "Alpaca Live-Paper-Journal": "alpaca_journal.csv",
    "Lokales Paper-Journal": "trade_journal.csv",
}
ALPACA_KONTO_DATEI = "alpaca_account.json"


def formatiere_dauer(td: pd.Timedelta) -> str:
    if pd.isna(td):
        return "-"
    gesamt_stunden = td.total_seconds() / 3600
    if gesamt_stunden < 24:
        return f"{gesamt_stunden:.1f} Std."
    tage = int(gesamt_stunden // 24)
    rest_stunden = int(gesamt_stunden % 24)
    return f"{tage}d {rest_stunden}h"


def berechne_statistik_zeile(name: str, gruppe: pd.DataFrame) -> dict:
    trades = len(gruppe)
    gewinne = gruppe[gruppe["Gewinn_USD"] > 0]["Gewinn_USD"]
    verluste = gruppe[gruppe["Gewinn_USD"] <= 0]["Gewinn_USD"]

    trefferquote = (len(gewinne) / trades * 100) if trades > 0 else 0.0
    netto_pnl = gruppe["Gewinn_USD"].sum()

    brutto_gewinn = gewinne.sum()
    brutto_verlust = abs(verluste.sum())
    if brutto_verlust > 0:
        profit_faktor = f"{brutto_gewinn / brutto_verlust:.2f}"
    elif brutto_gewinn > 0:
        profit_faktor = "∞"
    else:
        profit_faktor = "0.00"

    avg_win = gewinne.mean() if len(gewinne) > 0 else 0.0
    avg_loss = verluste.mean() if len(verluste) > 0 else 0.0
    avg_dauer = formatiere_dauer(gruppe["Haltedauer"].mean())

    return {
        "Strategie": name,
        "Trades": trades,
        "Trefferquote [%]": round(trefferquote, 2),
        "Netto-PnL [$]": round(netto_pnl, 2),
        "Profit-Faktor": profit_faktor,
        "Ø Gewinn [$]": round(avg_win, 2),
        "Ø Verlust [$]": round(avg_loss, 2),
        "Ø Haltedauer": avg_dauer,
    }


def werte_journal_aus(titel: str, pfad: str) -> bool:
    if not os.path.exists(pfad):
        return False

    df = pd.read_csv(pfad)
    if df.empty:
        return False

    start_zeit = pd.to_datetime(df["Einstieg_Zeit"], utc=True, errors="coerce")
    ende_zeit = pd.to_datetime(df["Ausstieg_Zeit"], utc=True, errors="coerce")
    df["Haltedauer"] = ende_zeit - start_zeit

    zeilen = []
    for strategie_name, gruppe in df.groupby("Strategie", sort=False):
        zeilen.append(berechne_statistik_zeile(str(strategie_name), gruppe))

    zeilen.append(berechne_statistik_zeile("GESAMT-PORTFOLIO", df))

    print(f"\n=== {titel} ({pfad}) ===")
    print(pd.DataFrame(zeilen).to_string(index=False))

    if "Grund" in df.columns:
        ausstiege = (
            df.groupby("Grund")
            .agg(Anzahl=("Gewinn_USD", "count"), Summe_USD=("Gewinn_USD", "sum"))
            .reset_index()
        )
        ausstiege["Summe_USD"] = ausstiege["Summe_USD"].round(2)
        print("\nAusstiegsgründe im Detail:")
        print(ausstiege.to_string(index=False))

    return True


def zeige_aktuellen_kontostand():
    if not os.path.exists(ALPACA_KONTO_DATEI):
        return
    with open(ALPACA_KONTO_DATEI, "r", encoding="utf-8") as f:
        konto = json.load(f)

    print("\n=== Aktueller Stand der Strategie-Töpfe (alpaca_account.json) ===")
    for name, bucket in konto.get("buckets", {}).items():
        pos = bucket.get("position")
        if pos:
            print(
                f"• {name:<16} | OFFENE POSITION: {pos['units']} Stk @ {pos['entry_price']:.2f} $ "
                f"(Server-SL: {pos['trailing_sl']:.2f} $) | Rest-Cash: {bucket['cash']:.2f} $"
            )
        else:
            print(f"• {name:<16} | IN CASH: {bucket['cash']:.2f} $ | Abgeschlossene Trades: {bucket['trades']}")


if __name__ == "__main__":
    gefunden = False
    for titel, datei in JOURNALE.items():
        if werte_journal_aus(titel, datei):
            gefunden = True

    if not gefunden:
        print("\n=== Trade-Journal Auswertung ===")
        print("Noch keine abgeschlossenen Trades im Journal vorhanden.")
        print("Sobald der erste Trade über alpaca_trader.py geschlossen wird, erscheinen hier alle Kennzahlen.")

    zeige_aktuellen_kontostand()