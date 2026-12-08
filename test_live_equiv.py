# Vergleich: ALTE Live-Logik (aus alpaca_trader.py nachgebaut) vs. NEUE (quant_core) auf Zufallsdaten
import numpy as np, pandas as pd
from quant_research_v6 import synthetic_data
from quant_core import UNIVERSE_ETF
import live_signals as L

CAT = 3.5
def rsi_old(close, n=2):
    d = close.diff(); g = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean(); rs = g / l.replace(0, np.nan)
    return (100 - 100/(1+rs)).fillna(50.0)
def old(df, st):
    c, h, lo = df.Close, df.High, df.Low; kurs = float(c.iloc[-1]); ret = c.pct_change().fillna(0)
    vol20 = max(0.004, float(ret.rolling(20).std().iloc[-1])) if len(ret) >= 20 else 0.015
    med = float(ret.rolling(20).std().rolling(60).median().iloc[-1]) if len(ret) >= 80 else vol20
    vok = vol20 <= med*2.5
    s5 = float(c.rolling(5).mean().iloc[-1]); s50 = float(c.rolling(50).mean().iloc[-1]); s200 = float(c.rolling(200).mean().iloc[-1])
    r2 = float(rsi_old(c).iloc[-1]); h20 = float(h.rolling(20).max().iloc[-2]); l10 = float(lo.rolling(10).min().iloc[-2])
    if st == "RSI2_LONG": return (kurs > s200 and r2 < 15 and vok), (kurs > s5 or r2 > 70)
    return (kurs > s200 and s50 > s200 and kurs > h20), (kurs < l10 or kurs < s50)

tot = {"RSI2_LONG": [0,0,0,0,0], "TREND_LONG": [0,0,0,0,0]}   # n, ent_diff, ex_diff, ent_old, ent_new
for seed in (1,):
    d = synthetic_data(UNIVERSE_ETF, 11, seed, drift_pa=0.06)
    for sym, df in list(d.items())[:8]:
        for st in ("RSI2_LONG", "TREND_LONG"):
            if st not in L.LIVE_MARKETS.get(sym, {}).get("strats", []): continue
            for end in range(300, len(df), 40):
                sub = df.iloc[:end]
                o_e, o_x = old(sub, st); n = L.berechne_v3_signal(sub, st)
                t = tot[st]; t[0] += 1; t[1] += (o_e != n["ent"]); t[2] += (o_x != n["ex"]); t[3] += o_e; t[4] += n["ent"]
for st, t in tot.items():
    print(f"{st:<11}: {t[0]} Stichproben | Entry-Abweichungen {t[1]} ({t[1]/t[0]*100:.2f} %) | Exit-Abweichungen {t[2]} ({t[2]/t[0]*100:.2f} %) | Entries alt/neu {t[3]}/{t[4]}")
print("Markets live:", len(L.LIVE_MARKETS), "| Slots:", sum(len(v['strats']) for v in L.LIVE_MARKETS.values()), "| TOM drin:", any('TOM' in v['strats'] for v in L.LIVE_MARKETS.values()))
