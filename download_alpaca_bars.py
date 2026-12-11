"""
download_alpaca_bars.py  -  5-Minuten-Kerzen seit 2019 von Alpaca (Daten-API)
=============================================================================
Warum:
  yfinance liefert 5-Minuten-Daten nur fuer die letzten 60 Tage. Damit ist jeder
  Intraday-Test statistisch wertlos (wenige Dutzend Trades). Alpaca liefert dieselben
  Bars ueber Jahre zurueck, mit deinen bestehenden API-Schluesseln aus der .env.

Wichtig zum Feed:
  feed=iex  (Standard hier, Gratis-Plan): nur Trades der IEX-Boerse, grob 2-3 % des
            Gesamtvolumens. Die PREISE sind brauchbar, das VOLUMEN nicht.
            Volumen-Signale (Rel_Vol, Volume Profile, Delta) messen damit etwas anderes.
  feed=sip  : konsolidierte Daten, kostenpflichtiges Abo.

Verhalten:
  Erster Lauf laedt und speichert nach data_cache_5m/. Weitere Laeufe lesen den Cache.
  Zum Aktualisieren den Ordner data_cache_5m/ loeschen.
  Nur regulaere Handelszeit (Bar-Start 09:30 bis 15:55 New Yorker Zeit), 78 Bars pro Tag.
  Halbe Handelstage (z. B. vor Feiertagen) haben weniger Bars, das ist normal.

Start:  python download_alpaca_bars.py
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import pandas as pd

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

KEY = os.getenv("ALPACA_API_KEY", "")
SECRET = os.getenv("ALPACA_SECRET_KEY", "")
DATA_URL = "https://data.alpaca.markets/v2/stocks/bars"
CACHE_DIR = "data_cache_5m"
FEED = "iex"


def _get(params: dict) -> dict:
    """Eine GET-Anfrage an die Daten-API mit Wiederholung bei 429/5xx und Netzfehlern."""
    url = DATA_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        headers={
            "APCA-API-KEY-ID": KEY,
            "APCA-API-SECRET-KEY": SECRET,
            "Accept": "application/json",
        },
    )
    letzter_fehler = None
    for versuch in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf-8", errors="ignore")
            if e.code == 429 or e.code >= 500:
                letzter_fehler = f"HTTP {e.code}: {text}"
                time.sleep(2**versuch)
                continue
            raise RuntimeError(f"Alpaca-Fehler {e.code}: {text}") from e
        except urllib.error.URLError as e:
            letzter_fehler = str(e)
            time.sleep(2**versuch)
    raise RuntimeError(f"Alpaca nach 5 Versuchen nicht erreichbar: {letzter_fehler}")


def lade_bars(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Alle 5-Minuten-Bars eines Symbols zwischen start und end, seitenweise geladen."""
    zeilen: list[dict] = []
    token = None
    while True:
        params = {
            "symbols": symbol,
            "timeframe": "5Min",
            "start": start,
            "end": end,
            "limit": 10000,
            "adjustment": "all",
            "feed": FEED,
            "sort": "asc",
        }
        if token:
            params["page_token"] = token
        daten = _get(params)
        zeilen.extend((daten.get("bars") or {}).get(symbol) or [])
        token = daten.get("next_page_token")
        if not token:
            break
        time.sleep(0.25)

    if not zeilen:
        return pd.DataFrame()

    df = pd.DataFrame(zeilen)
    # Zeitstempel kommen als UTC, die Handelszeit rechnen wir in New Yorker Zeit
    df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    df = df.rename(columns={"t": "Time", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    df = df.set_index("Time")[["Open", "High", "Low", "Close", "Volume"]]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.between_time("09:30", "15:55")
    return df.astype(float)


def hole_cache(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Liest den Cache, falls vorhanden, sonst Download und Speichern."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    pfad = os.path.join(CACHE_DIR, f"{symbol.replace('/', '')}_5m.csv")
    if os.path.exists(pfad):
        return pd.read_csv(pfad, index_col=0, parse_dates=True)
    df = lade_bars(symbol, start, end)
    if not df.empty:
        df.to_csv(pfad)
    return df


def qualitaet(symbol: str, df: pd.DataFrame) -> None:
    """Kurzer Plausibilitaets-Check: Zeitraum, Anzahl Handelstage, Bars pro Tag."""
    if df.empty:
        print(f"{symbol:<8} KEINE DATEN")
        return
    pro_tag = df.groupby(df.index.normalize()).size()
    print(
        f"{symbol:<8} {len(df):>7} Bars | {len(pro_tag):>4} Handelstage | "
        f"Ø {pro_tag.mean():.0f} Bars/Tag | {df.index[0].date()} bis {df.index[-1].date()}"
    )


if __name__ == "__main__":
    if not KEY or not SECRET:
        raise SystemExit("ALPACA_API_KEY / ALPACA_SECRET_KEY fehlen (.env pruefen).")

    SYMBOLE = ["SPY", "QQQ", "IWM", "NVDA", "AMD", "META", "TSLA", "AAPL"]
    START = "2019-01-01T00:00:00Z"
    ENDE = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    print(f"Lade 5-Minuten-Bars (Feed: {FEED}) von {START[:10]} bis heute ...")
    for s in SYMBOLE:
        df = hole_cache(s, START, ENDE)
        qualitaet(s, df)
    print(f"\nFertig. Dateien liegen in ./{CACHE_DIR}/")
