import json
import os
import webbrowser
import pandas as pd
from bokeh.layouts import column
from bokeh.plotting import figure, output_file, save

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

KONTO_DATEI = "alpaca_account.json"
JOURNAL_DATEI = "alpaca_journal.csv"


def berechne_kennzahlen(gruppe: pd.DataFrame, label: str) -> dict:
    trades = len(gruppe)
    wins = int((gruppe["Gewinn_USD"] > 0).sum())
    losses = trades - wins
    win_rate = (wins / trades * 100) if trades > 0 else 0.0
    brutto_gewinn = float(gruppe.loc[gruppe["Gewinn_USD"] > 0, "Gewinn_USD"].sum())
    brutto_verlust = abs(float(gruppe.loc[gruppe["Gewinn_USD"] <= 0, "Gewinn_USD"].sum()))
    profit_faktor = round(brutto_gewinn / brutto_verlust, 2) if brutto_verlust > 0 else float("inf")
    netto_pnl = float(gruppe["Gewinn_USD"].sum())
    avg_pct = float(gruppe["Gewinn_Pct"].mean()) if trades > 0 else 0.0

    return {
        "Kategorie": label,
        "Trades": trades,
        "Siege": wins,
        "Verluste": losses,
        "Trefferquote [%]": round(win_rate, 2),
        "Profit-Faktor": profit_faktor,
        "Ø Trade [%]": round(avg_pct, 2),
        "Netto PnL [$]": round(netto_pnl, 2),
    }


print("\n================ 24/7 MULTI-ASSET BOT ANALYTICS ================")

# 1. Aktuellen Live-Kontostand & offene Positionen aus alpaca_account.json laden
if os.path.exists(KONTO_DATEI):
    with open(KONTO_DATEI, "r", encoding="utf-8") as f:
        konto = json.load(f)

    startkapital = float(konto.get("startkapital", 30_000.0))
    buckets = konto.get("buckets", {})
    offene_liste = []
    cash_summe = 0.0
    investiert_summe = 0.0

    for name, b in buckets.items():
        cash_summe += float(b.get("cash", 0.0))
        if b.get("position") is not None:
            pos = b["position"]
            investiert_summe += float(pos["investiert_usd"])
            offene_liste.append({
                "Topf": name,
                "Einstieg_Zeit": pos["entry_time"],
                "Einstieg [$]": pos["entry_price"],
                "Menge": pos["units"],
                "Einsatz [$]": pos["investiert_usd"],
                "Trailing SL [$]": pos["trailing_sl"],
            })

    print(f"Startbudget: {startkapital:,.2f} $ | Freies Cash: {cash_summe:,.2f} $ | Aktiv investiert: {investiert_summe:,.2f} $")
    if offene_liste:
        print("\n--- Aktuell laufende Live-Positionen ---")
        print(pd.DataFrame(offene_liste).to_string(index=False))
    else:
        print("Aktuell keine offenen Positionen (100 % Cash).")
else:
    print("Hinweis: Noch keine alpaca_account.json gefunden.")

# 2. Abgeschlossene Trades aus alpaca_journal.csv auswerten
if not os.path.exists(JOURNAL_DATEI):
    print("\nNoch keine abgeschlossenen Trades in alpaca_journal.csv – sobald der erste Trade schließt, erscheint hier die Statistik.")
    raise SystemExit(0)

df = pd.read_csv(JOURNAL_DATEI)
if df.empty:
    print("\nalpaca_journal.csv ist noch leer.")
    raise SystemExit(0)

df["Strategie_Typ"] = df["Strategie"].apply(lambda s: s.split(" | ")[-1] if " | " in str(s) else str(s))
df["Kumuliert_USD"] = df["Gewinn_USD"].cumsum()
df["Max_Kumuliert"] = df["Kumuliert_USD"].cummax()
max_dd_usd = float((df["Kumuliert_USD"] - df["Max_Kumuliert"]).min())

gesamt_stats = berechne_kennzahlen(df, "GESAMTPORTFOLIO")
gesamt_stats["Max Drawdown [$]"] = round(max_dd_usd, 2)

print("\n--- Gesamtperformance (Abgeschlossene Trades) ---")
print(pd.DataFrame([gesamt_stats]).to_string(index=False))

print("\n--- Aufschlüsselung nach Asset (GLD / SLV / QQQM / BTC) ---")
asset_rows = [berechne_kennzahlen(grp, sym) for sym, grp in df.groupby("Symbol")]
print(pd.DataFrame(asset_rows).to_string(index=False))

print("\n--- Aufschlüsselung nach Strategie-Typ ---")
strat_rows = [berechne_kennzahlen(grp, st) for st, grp in df.groupby("Strategie_Typ")]
print(pd.DataFrame(strat_rows).to_string(index=False))

# 3. Interaktives Bokeh-Dashboard erzeugen
chart_datei = "analytics_report.html"
output_file(chart_datei, title="24/7 Multi-Asset Trading Bot Analytics")

p1 = figure(title="Realisierte Gewinnentwicklung ($)", x_axis_label="Trade Nr.", y_axis_label="Kumulierter Gewinn ($)", width=1100, height=400)
trade_nr = list(range(1, len(df) + 1))
p1.line(trade_nr, df["Kumuliert_USD"], line_width=3, color="#1f77b4", legend_label="Kumulierter PnL ($)")
p1.circle(trade_nr, df["Kumuliert_USD"], size=7, color="#1f77b4")
p1.legend.location = "top_left"

asset_pnl = df.groupby("Symbol")["Gewinn_USD"].sum()
symbole = list(asset_pnl.index)
werte = list(asset_pnl.values)
farben = ["#2ca02c" if v >= 0 else "#d62728" for v in werte]

p2 = figure(x_range=symbole, title="Netto-Gewinn / Verlust je Asset ($)", y_axis_label="PnL ($)", width=1100, height=350)
p2.vbar(x=symbole, top=werte, width=0.45, color=farben)

save(column(p1, p2))
webbrowser.open("file://" + os.path.abspath(chart_datei))