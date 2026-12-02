import os
import subprocess
import sys
import time
import pandas as pd

INTERVALL_MINUTEN = 15
TRADER_SKRIPT = "alpaca_trader.py"


def ist_us_handelszeit() -> tuple[bool, str]:
    ny_jetzt = pd.Timestamp.now(tz="America/New_York")
    wochentag = ny_jetzt.weekday()  # 0 = Montag, 4 = Freitag
    zeit_str = ny_jetzt.strftime("%Y-%m-%d %H:%M:%S %Z")

    if wochentag >= 5:
        return False, f"Wochenende ({zeit_str})"

    aktuelle_minute = ny_jetzt.hour * 60 + ny_jetzt.minute
    start_minute = 9 * 60 + 25   # 09:25 Uhr NY-Zeit (5 Min. vor Börsenstart)
    ende_minute = 16 * 60 + 5    # 16:05 Uhr NY-Zeit (5 Min. nach Börsenschluss)

    if start_minute <= aktuelle_minute <= ende_minute:
        return True, f"US-Markt aktiv ({zeit_str})"

    return False, f"Außerhalb der US-Handelszeit ({zeit_str})"


def starte_trader_durchlauf():
    skript_pfad = os.path.join(os.path.dirname(os.path.abspath(__file__)), TRADER_SKRIPT)
    lokal_zeit = pd.Timestamp.now().strftime("%H:%M:%S")
    print(f"\n[{lokal_zeit}] Starte Check via {TRADER_SKRIPT} ...")

    try:
        ergebnis = subprocess.run(
            [sys.executable, skript_pfad],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if ergebnis.stdout:
            print(ergebnis.stdout.strip())
        if ergebnis.returncode != 0 and ergebnis.stderr:
            print(f"[WARNUNG] Fehler im Durchlauf:\n{ergebnis.stderr.strip()}")
    except Exception as e:
        print(f"[NETZWERK-HINWEIS] Durchlauf übersprungen ({e}) – nächster Versuch in {INTERVALL_MINUTEN} Min.")


if __name__ == "__main__":
    print("=== Gold Alpaca Bot-Runner gestartet (Stoppen mit rotem Stop-Button in PyCharm) ===")

    # Beim Start sofort einmal ausführen, damit ihr direkt den aktuellen Status seht
    starte_trader_durchlauf()

    while True:
        time.sleep(INTERVALL_MINUTEN * 60)
        handelszeit, status_info = ist_us_handelszeit()

        if handelszeit:
            starte_trader_durchlauf()
        else:
            lokal_zeit = pd.Timestamp.now().strftime("%H:%M:%S")
            print(f"[{lokal_zeit}] Standby – {status_info}. Nächster Check in {INTERVALL_MINUTEN} Min.")