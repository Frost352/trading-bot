window.onerror = function(msg, src, line) {
  const b = document.getElementById('err-banner');
  if (b) { b.style.display = 'block'; b.textContent = 'JS-FEHLER (Zeile ' + line + '): ' + msg; }
};

let DATA = window.__INITIAL_DATA__;
if (!DATA || typeof DATA !== 'object') DATA = {};
if (!DATA.maerkte || typeof DATA.maerkte !== 'object') DATA.maerkte = {};
let SYMBOLS = Object.keys(DATA.maerkte);
const QUAD_SYMS = ['QQQ', 'DIA', 'IBIT', 'GLD'];

const LS_KEY = 'quant_terminal_v8_prefs';
function loadPrefs() { try { return JSON.parse(localStorage.getItem(LS_KEY) || '{}'); } catch { return {}; } }
const PREFS = loadPrefs();
function savePrefs() {
  try {
    localStorage.setItem(LS_KEY, JSON.stringify({
      themeIdx, activeTf, visibleCandles, soundEnabled, whaleThreshold, whaleDiscord,
      radarFilter, eventTab, panel7Tab, panel11Tab, panel6Mode
    }));
  } catch {}
}

let activeSym = SYMBOLS[0] || '';
let activeTf = PREFS.activeTf || '5m';
let quadMode = false;
let visibleCandles = PREFS.visibleCandles || 65;
let panOffset = 0, isDragging = false, dragStartX = 0, dragStartOffset = 0;
let radarFilter = PREFS.radarFilter || 'ALL';
let eventTab = PREFS.eventTab || 'LOG';
let panel7Tab = PREFS.panel7Tab || 'JRN';
let panel11Tab = PREFS.panel11Tab || 'MAKRO';
let panel6Mode = PREFS.panel6Mode || 'EQ';
let showEmas = true, liveStream = true;
let soundEnabled = !!PREFS.soundEnabled;
let whaleThreshold = PREFS.whaleThreshold || 100000;
let whaleDiscord = !!PREFS.whaleDiscord;
let pinnedWhale = null;
let lastSignalFingerprint = '', lastAlertSeq = DATA.alert_seq || 0;
let countdown = 3, tickCount = 0, isFetching = false, hoverIdx = -1, hoverY = -1;
let lastPriceMap = {};

const wsLivePrices = {};
const wsL2Book = {};
const wsWhales = [];
let wsTickCounter = 0, wsLastPaintTs = 0, cryptoWs = null, sipWs = null;
const sipSubscribed = new Set();
let chartWhaleBubbles = [];
let chartGeom = null;

const THEMES = [
  { cls:'', name:'Amber', accent:'#f59e0b', cyan:'#38bdf8', mag:'#e879f9', green:'#10b981', red:'#f43f5e', gold:'#fbbf24', bg:'#030406' },
  { cls:'theme-obsidian', name:'Obsidian', accent:'#38bdf8', cyan:'#38bdf8', mag:'#c084fc', green:'#10b981', red:'#f43f5e', gold:'#fbbf24', bg:'#060a11' },
  { cls:'theme-navy', name:'Navy', accent:'#f59e0b', cyan:'#38bdf8', mag:'#f472b6', green:'#2dd4bf', red:'#fb7185', gold:'#38bdf8', bg:'#050d1a' },
  { cls:'theme-violet', name:'Violet', accent:'#a78bfa', cyan:'#38bdf8', mag:'#f472b6', green:'#34d399', red:'#fb7185', gold:'#f472b6', bg:'#07060e' }
];
let themeIdx = Number(PREFS.themeIdx || 0) % THEMES.length;

function playTone(freq, dur = 0.18, delay = 0) {
  if (!soundEnabled) return;
  try {
    const ac = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ac.createOscillator(), g = ac.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, ac.currentTime + delay);
    g.gain.setValueAtTime(0.08, ac.currentTime + delay);
    g.gain.exponentialRampToValueAtTime(0.001, ac.currentTime + delay + dur);
    osc.connect(g); g.connect(ac.destination);
    osc.start(ac.currentTime + delay); osc.stop(ac.currentTime + delay + dur + 0.02);
  } catch {}
}
function playWhalePing(side) {
  if (side === 'BUY') { playTone(920, 0.12, 0); playTone(1240, 0.16, 0.11); }
  else { playTone(310, 0.24, 0); }
}

function toggleSound() { soundEnabled = !soundEnabled; document.getElementById('sound-label').textContent = `Ping: ${soundEnabled ? 'AN' : 'AUS'}`; savePrefs(); if (soundEnabled) playTone(880); }
function setWhaleThreshold(val) { whaleThreshold = val; savePrefs(); renderAll(); }
function toggleWhaleDiscord() { whaleDiscord = !whaleDiscord; savePrefs(); renderAll(); }
function pinWhaleLevel(sym, price, side, usd) {
  pinnedWhale = { sym, price: Number(price), side, usd: Number(usd || 0) };
  if (DATA.maerkte[sym]) { activeSym = sym; panOffset = 0; if (quadMode) toggleQuad(); }
  renderAll();
}
async function quickAlert(sym, price, ev) {
  if (ev) ev.stopPropagation();
  await apiPost('/api/alert', { action: 'add', symbol: sym, price: Number(price) });
}

function setTf(tf) { activeTf = tf; panOffset = 0; ['5m','15m','1h','4h'].forEach(k => document.getElementById('tf-'+k).classList.toggle('active', k===tf)); savePrefs(); hoverIdx = -1; renderActiveChartView(); }
function toggleQuad() { quadMode = !quadMode; document.getElementById('tf-quad').classList.toggle('active', quadMode); document.getElementById('mainChart').style.display = quadMode?'none':'block'; document.getElementById('chart-hover').style.display = quadMode?'none':'block'; document.getElementById('quadGrid').style.display = quadMode?'grid':'none'; renderActiveChartView(); }
function quadSelect(sym) { if (DATA.maerkte[sym]) { activeSym = sym; panOffset = 0; if (quadMode) toggleQuad(); renderAll(); } }
function setRadarFilter(f) {
  radarFilter = f;
  ['all','sig','lng','orb','pm'].forEach(id => {
    const el = document.getElementById('rf-' + id);
    if (el) el.classList.remove('active');
  });
  const btn = document.getElementById({ ALL:'rf-all', SIG:'rf-sig', LONG:'rf-lng', ORB15:'rf-orb', PREMKT:'rf-pm' }[f]);
  if (btn) btn.classList.add('active');
  savePrefs();
  renderAll();
}
function setEventTab(tab) { eventTab = tab; ['log','news','bot'].forEach(id => document.getElementById('ev-'+id).classList.toggle('active', id===tab.toLowerCase())); savePrefs(); renderAll(); }
function setPanel7Tab(tab) { panel7Tab = tab; document.getElementById('p7-jrn').classList.toggle('active', tab==='JRN'); document.getElementById('p7-st').classList.toggle('active', tab==='STATS'); savePrefs(); renderAll(); }
function setPanel11Tab(tab) { panel11Tab = tab; document.getElementById('p11-mk').classList.toggle('active', tab==='MAKRO'); document.getElementById('p11-cl').classList.toggle('active', tab==='CLUSTER'); savePrefs(); renderAll(); }
function setPanel6Mode(mode) { panel6Mode = mode; document.getElementById('p6-eq').classList.toggle('active', mode==='EQ'); document.getElementById('p6-dd').classList.toggle('active', mode==='DD'); document.getElementById('p6-mode-lbl').textContent = mode==='EQ'?'EQUITY':'DRAWDOWN'; savePrefs(); renderAll(); }
function cycleTheme() { themeIdx = (themeIdx + 1) % THEMES.length; applyThemeUi(); savePrefs(); renderAll(); }
function applyThemeUi() { const t = THEMES[themeIdx]; document.body.className = t.cls; document.getElementById('theme-label').textContent = `Theme: ${t.name}`; }
function toggleLive() {
  liveStream = !liveStream;
  const pill = document.getElementById('live-pill'), dot = document.getElementById('live-dot');
  if (liveStream) { countdown = 3; pill.classList.remove('paused'); pill.textContent = `LIVE • ${countdown}s (#${tickCount})`; dot.style.background = '#10b981'; }
  else { pill.classList.add('paused'); pill.textContent = 'PAUSIERT'; dot.style.background = '#f43f5e'; }
}

function openOrderModal(symOverride, slOverride = null) {
  const sym = symOverride || (activeSym.includes('/') ? 'QQQ' : (activeSym || 'QQQ'));
  const m = DATA.maerkte[sym];
  const px = m ? m.kurs : 100;
  document.getElementById('ord-sym').value = sym;
  document.getElementById('ord-entry').value = px.toFixed(2);
  if (slOverride !== null && !isNaN(slOverride) && slOverride > 0 && slOverride !== px) {
    document.getElementById('ord-side').value = slOverride < px ? 'LONG' : 'SHORT';
    document.getElementById('ord-sl').value = Number(slOverride).toFixed(2);
  } else {
    document.getElementById('ord-side').value = 'LONG';
    document.getElementById('ord-sl').value = (px * 0.99).toFixed(2);
  }
  document.getElementById('orderModal').classList.add('open');
  recalcBracket();
}
function closeOrderModal() { document.getElementById('orderModal').classList.remove('open'); }
function recalcBracket() {
  const side = document.getElementById('ord-side').value;
  const riskPct = parseFloat(document.getElementById('ord-risk').value) || 1.0;
  const entry = parseFloat(document.getElementById('ord-entry').value) || 0;
  const sl = parseFloat(document.getElementById('ord-sl').value) || 0;
  const rMult = parseFloat(document.getElementById('ord-rmult').value) || 3.0;
  const satPot = Number(DATA.orb15_topf_usd || 20000);
  const riskUsd = satPot * (riskPct / 100.0);
  const dist = Math.abs(entry - sl);
  const tp = side === 'LONG' ? entry + dist * rMult : entry - dist * rMult;
  document.getElementById('ord-tp').value = (entry > 0 && dist > 0) ? tp.toFixed(2) : '';
  const qty = (dist > 0 && entry > 0) ? Math.floor(Math.min(riskUsd / dist, (satPot * 0.5) / entry)) : 0;
  const valid = (side === 'LONG' && sl < entry && tp > entry) || (side === 'SHORT' && sl > entry && tp < entry);
  document.getElementById('ord-preview').innerHTML = valid && qty >= 1
    ? `Topf: <b>${fmt(satPot,0)} $</b> | Risiko: <b class="gld">${fmt(riskUsd)} $</b><br>Menge: <b class="pos">${qty} Stk</b> (${fmt(qty * entry, 0)} $) | TP (${rMult}R): <b class="pos">${fmt(tp)} $</b>`
    : `<span class="neg">Ungültige Stop-/Entry-Werte für ${side} (oder Menge &lt; 1).</span>`;
  return { qty, tp: Number(tp.toFixed(2)), valid };
}
async function submitBracketOrder() {
  const sym = document.getElementById('ord-sym').value.trim().toUpperCase();
  const side = document.getElementById('ord-side').value;
  const otype = document.getElementById('ord-type').value;
  const entry = parseFloat(document.getElementById('ord-entry').value);
  const sl = parseFloat(document.getElementById('ord-sl').value);
  const calc = recalcBracket();
  if (!calc.valid || calc.qty < 1) { alert('Bitte gültige Entry/SL-Werte prüfen.'); return; }
  if (!confirm(`Alpaca Paper Bracket senden?\n${side} ${calc.qty}x ${sym} (${otype.toUpperCase()}) | Entry ${fmt(entry)} | SL ${fmt(sl)} | TP ${fmt(calc.tp)}`)) return;
  const res = await apiPost('/api/bracket_order', { symbol: sym, side, order_type: otype, entry, sl, tp: calc.tp, qty: calc.qty });
  if (res.ok) closeOrderModal();
}

async function loadAndSelectSymbol(sym) {
  const s = sym.trim().toUpperCase();
  if (DATA.maerkte[s]) { selectAsset(s); return; }
  const pill = document.getElementById('live-pill');
  pill.textContent = `LADE ${s}...`;
  const res = await apiPost('/api/load_symbol', { symbol: s });
  if (res.ok && DATA.maerkte[s]) {
    SYMBOLS = Object.keys(DATA.maerkte);
    activeSym = s;
    setTf('5m');
    renderAll();
  }
}

function applyWsPricesToData() {
  Object.entries(wsLivePrices).forEach(([sym, px]) => {
    const m = DATA && DATA.maerkte ? DATA.maerkte[sym] : null;
    if (!m || !px) return;
    m.kurs = px;
    if (m.kerzen_tf) {
      ['5m','15m','1h','4h'].forEach(tf => {
        const arr = m.kerzen_tf[tf];
        if (arr && arr.length > 0) {
          const last = arr[arr.length - 1];
          last.c = px; if (px > last.h) last.h = px; if (px < last.l) last.l = px;
        }
      });
    }
  });
}

function updateTopPriceBadge(m) {
  const prevP = lastPriceMap[m.symbol];
  const priceEl = document.getElementById('top-price');
  priceEl.textContent = `${fmt(m.kurs)} $ (${m.chg_4h >= 0 ? '+' : ''}${m.chg_4h}% 4h)`;
  priceEl.className = `price-box ${m.chg_4h >= 0 ? 'pos' : 'neg'}`;
  if (prevP !== undefined && prevP !== m.kurs) {
    const cls = m.kurs > prevP ? 'flash-up' : 'flash-dn';
    priceEl.classList.add(cls); setTimeout(() => priceEl.classList.remove(cls), 260);
  }
  lastPriceMap[m.symbol] = m.kurs;
}

function connectCryptoWebSocket() {
  const badge = document.getElementById('ws-badge');
  try {
    cryptoWs = new WebSocket('wss://stream.binance.com:9443/stream?streams=btcusdt@aggTrade/ethusdt@aggTrade/btcusdt@depth20@1000ms/ethusdt@depth20@1000ms');
    badge.textContent = 'WS: CONN'; badge.classList.remove('on');
    cryptoWs.onopen = () => { badge.textContent = 'WS: LIVE'; badge.classList.add('on'); };
    cryptoWs.onmessage = (ev) => {
      if (!liveStream) return;
      try {
        const msg = JSON.parse(ev.data), stream = msg.stream || '', d = msg.data || {};
        const sym = stream.startsWith('btcusdt') ? 'BTC/USD' : (stream.startsWith('ethusdt') ? 'ETH/USD' : null);
        if (!sym) return;

        if (stream.endsWith('@aggTrade')) {
          const px = Math.round(parseFloat(d.p) * 100) / 100;
          const qty = parseFloat(d.q || '0');
          const side = d.m ? 'SELL' : 'BUY';
          if (!px || isNaN(px)) return;
          wsLivePrices[sym] = px; wsTickCounter += 1;

          const usdVal = px * qty;
          if (usdVal >= 50000) {
            const nowMs = Date.now();
            const nowStr = new Date().toLocaleTimeString('de-DE', { timeZone: 'Europe/Berlin' });
            wsWhales.unshift({ tsMs: nowMs, zeit: nowStr, sym, price: px, qty, usd: usdVal, side });
            if (wsWhales.length > 80) wsWhales.pop();

            if (usdVal >= whaleThreshold) {
              playWhalePing(side);
              if (whaleDiscord && usdVal >= 500000) {
                fetch('/api/whale_discord', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ text: `**[MEGA-WAL]** ${sym} Taker-${side} ${qty.toFixed(2)} (${fmtUsdCompact(usdVal)}) @ ${fmt(px)} $` })
                }).catch(() => {});
              }
              if (eventTab === 'LOG') renderPanel12();
            }
          }

          if (sym === activeSym && (Date.now() - wsLastPaintTs) >= 220) {
            wsLastPaintTs = Date.now();
            applyWsPricesToData();
            const m = DATA.maerkte[activeSym];
            if (m) { updateTopPriceBadge(m); if (!quadMode) renderChart(m); }
          }
        } else if (stream.includes('@depth20')) {
          const bids = (d.bids || []).map(([p, q]) => [parseFloat(p), parseFloat(q)]);
          const asks = (d.asks || []).map(([p, q]) => [parseFloat(p), parseFloat(q)]);
          const bVol = bids.reduce((s, x) => s + x[1], 0), aVol = asks.reduce((s, x) => s + x[1], 0);
          wsL2Book[sym] = { bids: bids.slice(0, 5), asks: asks.slice(0, 5), imb_pct: Math.round((bVol / Math.max(1e-9, bVol + aVol)) * 1000) / 10 };
          if (sym === activeSym) renderPanel10(DATA.maerkte[activeSym]);
        }
      } catch {}
    };
    cryptoWs.onclose = () => { badge.textContent = 'WS: RETRY'; badge.classList.remove('on'); setTimeout(connectCryptoWebSocket, 4000); };
    cryptoWs.onerror = () => { try { cryptoWs.close(); } catch {} };
  } catch { badge.textContent = 'WS: OFF'; }
}

function syncSipSubscriptions() {
  if (!sipWs || sipWs.readyState !== WebSocket.OPEN) return;
  const stockSyms = Object.keys(DATA.maerkte || {}).filter(s => !(DATA.maerkte[s] && DATA.maerkte[s].is_crypto));
  const missing = stockSyms.filter(s => !sipSubscribed.has(s));
  if (!missing.length) return;
  missing.forEach(s => sipSubscribed.add(s));
  sipWs.send(JSON.stringify({ action: 'subscribe', trades: missing, quotes: missing }));
}

function connectAlpacaSipWebSocket() {
  const badge = document.getElementById('ws-badge');
  const aKey = window.__ALPACA_KEY__ || '';
  const aSec = window.__ALPACA_SECRET__ || '';
  if (!aKey || !aSec) return;
  try {
    sipWs = new WebSocket('wss://stream.data.alpaca.markets/v2/sip');
    sipWs.onopen = () => {
      sipSubscribed.clear();
      sipWs.send(JSON.stringify({ action: 'auth', key: aKey, secret: aSec }));
    };
    sipWs.onmessage = (ev) => {
      if (!liveStream) return;
      try {
        const arr = JSON.parse(ev.data);
        if (!Array.isArray(arr)) return;
        for (const msg of arr) {
          if (msg.T === 'success' && msg.msg === 'authenticated') {
            badge.textContent = 'WS: CRYPTO+SIP';
            badge.classList.add('on');
            syncSipSubscriptions();
          } else if (msg.T === 't' && msg.S && msg.p) {
            const sym = String(msg.S).toUpperCase();
            const px = Math.round(parseFloat(msg.p) * 100) / 100;
            const qty = parseFloat(msg.s || '0');
            if (!px || isNaN(px)) continue;
            wsLivePrices[sym] = px;
            wsTickCounter += 1;

            const usdVal = px * qty;
            if (usdVal >= 100000) {
              const nowMs = Date.now();
              const nowStr = new Date().toLocaleTimeString('de-DE', { timeZone: 'Europe/Berlin' });
              const side = (msg.c || []).includes('1') ? 'SELL' : 'BUY';
              wsWhales.unshift({ tsMs: nowMs, zeit: nowStr, sym, price: px, qty, usd: usdVal, side });
              if (wsWhales.length > 80) wsWhales.pop();
              if (usdVal >= whaleThreshold) {
                playWhalePing(side);
                if (eventTab === 'LOG') renderPanel12();
              }
            }

            if (sym === activeSym && (Date.now() - wsLastPaintTs) >= 220) {
              wsLastPaintTs = Date.now();
              applyWsPricesToData();
              const m = DATA.maerkte[activeSym];
              if (m) { updateTopPriceBadge(m); if (!quadMode) renderChart(m); }
            }
          }
        }
      } catch {}
    };
    sipWs.onclose = () => { setTimeout(connectAlpacaSipWebSocket, 5000); };
    sipWs.onerror = () => { try { sipWs.close(); } catch {} };
  } catch {}
}

async function apiPost(path, body) {
  try {
    const resp = await fetch(path, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body || {}) });
    const res = await resp.json();
    if (!res.ok) alert('Hinweis: ' + (res.msg || 'Fehler'));
    await fetchLiveTick();
    return res;
  } catch (e) { alert('Netzwerkfehler: ' + e); return { ok: false }; }
}
async function cancelAlpacaOrder(id, sym) { if (confirm(`Alpaca-Order für ${sym} stornieren?`)) await apiPost('/api/cancel_order', { id, symbol: sym }); }
async function closeAlpacaPosition(sym) { if (confirm(`Position ${sym} per Market-Order glattstellen?`)) await apiPost('/api/close_position', { symbol: sym }); }
async function moveSlBreakeven(sym) {
  if (confirm(`Stop-Loss für ${sym} auf Breakeven (Entry) ziehen?`)) {
    const res = await apiPost('/api/move_sl_be', { symbol: sym });
    if (res.ok && res.msg) document.getElementById('chart-hover').innerHTML = `<b class="acc">✓ ${res.msg}</b>`;
  }
}
async function partialClosePosition(sym, pct = 50) {
  if (confirm(`${pct}% Teilgewinn für ${sym} per Market-Order mitnehmen?`)) {
    const res = await apiPost('/api/partial_close', { symbol: sym, pct });
    if (res.ok && res.msg) document.getElementById('chart-hover').innerHTML = `<b class="pos">✓ ${res.msg}</b>`;
  }
}
async function deletePriceAlert(id) { await apiPost('/api/alert', { action:'delete', id }); }
async function runBotAction(a) { if (a==='v8' && !confirm('alpaca_trader.py jetzt ausführen?')) return; setEventTab('BOT'); await apiPost('/api/run_bot', { action: a }); }

async function fetchLiveTick() {
  if (isFetching) return;
  isFetching = true;
  const pill = document.getElementById('live-pill');
  try {
    const resp = await fetch('/api/live', { cache:'no-store' });
    if (resp.ok) {
      DATA = await resp.json();
      if (!DATA.maerkte || typeof DATA.maerkte !== 'object') DATA.maerkte = {};
      SYMBOLS = Object.keys(DATA.maerkte);
      applyWsPricesToData();
      tickCount += 1;
      const sigFp = JSON.stringify((DATA.v3_radar||[]).filter(r=>r.badge==='SIGNAL!').map(r=>r.slot)) + String((DATA.orb15_state&&DATA.orb15_state.orders)?DATA.orb15_state.orders.length:0);
      if (lastSignalFingerprint && sigFp !== lastSignalFingerprint) playTone(880);
      lastSignalFingerprint = sigFp;
      if ((DATA.alert_seq || 0) > lastAlertSeq) { lastAlertSeq = DATA.alert_seq; playTone(1180); }
      renderAll();
    }
  } catch { pill.classList.add('paused'); pill.textContent = 'OFFLINE'; }
  finally {
    isFetching = false; countdown = 3;
    if (liveStream && !pill.textContent.startsWith('OFFLINE')) { pill.classList.remove('paused'); pill.textContent = `LIVE • ${countdown}s (#${tickCount})`; }
  }
}

function fmt(n, d = 2) { return Number(n || 0).toLocaleString('de-DE', {minimumFractionDigits:d, maximumFractionDigits:d}); }
function fmtQty(q) { return Number(q || 0).toFixed(5).replace(/\.?0+$/, ''); }
function fmtUsdCompact(v) { const n = Number(v || 0); return n>=1e9?(n/1e9).toFixed(2)+' Mrd $':(n>=1e6?(n/1e6).toFixed(1)+' Mio $':(n>=1e3?(n/1e3).toFixed(0)+'k $':fmt(n,0)+' $')); }

function nextOrb15Label() {
  const [hh, mm] = new Date().toLocaleTimeString('en-GB', {timeZone:'Europe/Berlin', hour12:false}).split(':').map(Number);
  const mins = hh * 60 + mm;
  for (const s of [{m:945,l:'15:45 Scan'},{m:1080,l:'18:00 Storno'},{m:1310,l:'21:50 EOD'}]) {
    if (mins < s.m) return `${s.l} (${Math.floor((s.m-mins)/60)}h ${String((s.m-mins)%60).padStart(2,'0')}m)`;
  }
  return 'Morgen 15:45';
}

function updateClocksAndStream() {
  const now = new Date();
  const zones = [['SYD','Australia/Sydney'],['TOK','Asia/Tokyo'],['HKG','Asia/Hong_Kong'],['FRA','Europe/Berlin'],['LON','Europe/London'],['NY','America/New_York'],['CME','America/Chicago']];
  document.getElementById('world-clocks').innerHTML = zones.map(([l, tz]) => `${l} ${now.toLocaleTimeString('de-DE',{timeZone:tz,hour:'2-digit',minute:'2-digit'})}`).join(' • ');
  const [hh, mm] = now.toLocaleTimeString('en-GB', {timeZone:'Europe/Berlin', hour12:false}).split(':').map(Number);
  const m02 = ((hh * 60 + mm) - 120 + 1440) % 1440;
  document.getElementById('sess-needle').style.left = `${((m02/1440)*100).toFixed(2)}%`;
  ['seg-asia','seg-eu','seg-us','seg-after'].forEach(id => document.getElementById(id).classList.remove('active'));
  let nt = 480, nl = '10:00 EU';
  if (m02 < 480) document.getElementById('seg-asia').classList.add('active');
  else if (m02 < 810) { document.getElementById('seg-eu').classList.add('active'); nt = 810; nl = '15:30 US'; }
  else if (m02 < 1200) { document.getElementById('seg-us').classList.add('active'); nt = 1200; nl = '22:00 After'; }
  else { document.getElementById('seg-after').classList.add('active'); nt = 1440; nl = '02:00 Asien'; }
  document.getElementById('session-countdown').textContent = `Wechsel: ${nl} (${Math.floor((nt-m02)/60)}h ${String((nt-m02)%60).padStart(2,'0')}m) | ORB15: ${nextOrb15Label()}`;

  if (liveStream && !isFetching) {
    countdown -= 1;
    if (countdown <= 0) fetchLiveTick();
    else document.getElementById('live-pill').textContent = `LIVE • ${countdown}s (#${tickCount})`;
  }
}
setInterval(updateClocksAndStream, 1000);
updateClocksAndStream();

async function handleCommand(raw) {
  const cmd = raw.trim().toUpperCase();
  if (!cmd) return;
  const p = cmd.split(/\s+/);
  if (p[0] === 'ALERT' && p.length >= 3) {
    const px = parseFloat(p[2].replace(',', '.'));
    const match = SYMBOLS.find(s => s === p[1] || s.replace('/USD','') === p[1]);
    if (!match || isNaN(px) || px <= 0) { alert('Format: ALERT QQQ 515.5'); return; }
    await apiPost('/api/alert', { action:'add', symbol:match, price:px }); selectAsset(match); return;
  }
  if (p[0] === 'WHALE' && p.length >= 2) {
    const val = parseFloat(p[1].replace('K','')) * (p[1].includes('K') ? 1000 : 1);
    if (val >= 10000) setWhaleThreshold(val); return;
  }
  if (p[0] === 'DELALERT' && p.length >= 2) { await apiPost('/api/alert', { action:'clear_symbol', symbol:p[1] }); return; }
  if (cmd === 'ALERTS CLEAR') { await apiPost('/api/alert', { action:'clear_all' }); return; }
  if (cmd === 'UNPIN') { pinnedWhale = null; renderActiveChartView(); return; }
  if (cmd === 'ORDER' || cmd === 'F10') { openOrderModal(); return; }
  if (cmd === 'RUN V8') { await runBotAction('v8'); return; }
  if (cmd === 'ORB DIAG') { await runBotAction('orb_diag'); return; }
  if (cmd === 'ORB TEST') { await runBotAction('orb_test'); return; }
  if (cmd === 'QUAD' || cmd === 'F6') { toggleQuad(); return; }
  if (['5M','15M','1H','4H'].includes(cmd)) { setTf(cmd.toLowerCase()); return; }
  if (cmd === 'THEME' || cmd === 'F7') { cycleTheme(); return; }
  if (cmd === 'EMA' || cmd === 'F2') { showEmas = !showEmas; renderActiveChartView(); return; }
  if (cmd === 'PING' || cmd === 'F8') { toggleSound(); return; }
  if (cmd === 'LIVE' || cmd === 'F9') { toggleLive(); return; }
  if (cmd === 'DD') { setPanel6Mode('DD'); return; }
  if (cmd === 'EQ') { setPanel6Mode('EQ'); return; }
  if (cmd === 'NEWS') { setEventTab('NEWS'); return; }
  if (cmd === 'BOT') { setEventTab('BOT'); return; }
  if (cmd === 'STATS') { setPanel7Tab('STATS'); return; }
  if (cmd === 'CLUSTER') { setPanel11Tab('CLUSTER'); return; }
  if (cmd === 'ORB15') { setRadarFilter('ORB15'); return; }
  if (cmd === 'PREMKT' || cmd === 'PM') { setRadarFilter('PREMKT'); return; }
  if (cmd === 'HELP' || cmd === 'F1') {
    alert('Befehle & Chart-Shortcuts:\n• Shift + Klick im Chart = Preis-Alarm auf geklicktem Kurs\n• Rechtsklick im Chart = F10-Bracket-Ticket mit geklicktem Stop-Loss\n• Ticker (on-the-fly): TSLA, PLTR, AMD, MSTR, QQQ, DIA, IBIT, GLD, BTC\n• Wal-Filter: WHALE 50K / 100K / 250K / 500K | UNPIN\n• Alarm: ALERT QQQ 515.5 | DELALERT QQQ | ALERTS CLEAR\n• Ansicht: 5M/15M/1H/4H, QUAD, EQ, DD, CLUSTER, STATS, ORB15, NEWS, BOT');
    return;
  }
  const match = SYMBOLS.find(s => s === cmd || s.replace('/USD','') === cmd);
  if (match) selectAsset(match);
  else if (/^[A-Z]{1,6}$/.test(cmd)) await loadAndSelectSymbol(cmd);
}

const cmdInput = document.getElementById('cmd-input');
cmdInput.addEventListener('keydown', e => {
  if (e.key === 'Enter') { handleCommand(cmdInput.value); cmdInput.value = ''; cmdInput.blur(); }
  else if (e.key === 'Escape') { cmdInput.value = ''; cmdInput.blur(); }
});

function selectAsset(sym) { if (!DATA.maerkte[sym]) return; activeSym = sym; panOffset = 0; hoverIdx = -1; renderAll(); }

function gaugeSvg(val, label, sub, color) {
  const pct = Math.max(0, Math.min(100, val)), angle = -90 + (pct / 100) * 180;
  return `<div><svg viewBox="0 0 100 58" width="70" height="40">
    <path d="M12,50 A38,38 0 0,1 88,50" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="7" stroke-linecap="round"/>
    <path d="M12,50 A38,38 0 0,1 88,50" fill="none" stroke="${color}" stroke-width="7" stroke-linecap="round" stroke-dasharray="${pct*1.19} 200"/>
    <line x1="50" y1="50" x2="50" y2="20" stroke="#f8fafc" stroke-width="2" stroke-linecap="round" transform="rotate(${angle} 50 50)"/>
    <circle cx="50" cy="50" r="3" fill="${color}"/></svg>
    <div style="font-weight:800;color:${color};font-size:9.8px">${label}</div><div class="mut" style="font-size:8.2px">${sub}</div></div>`;
}

function miniSparkSvg(sym, gCol, rCol) {
  const m = DATA.maerkte[sym];
  const c = m && m.kerzen_tf ? (m.kerzen_tf[activeTf] || m.kerzen_tf['15m'] || []) : [];
  if (c.length < 2) return '';
  const sl = c.slice(-20).map(x => Number(x.c)), mn = Math.min(...sl), mx = Math.max(...sl), sp = (mx - mn) || 1;
  const pts = sl.map((v, i) => `${((i/(sl.length-1))*58).toFixed(1)},${(16-((v-mn)/sp)*12).toFixed(1)}`).join(' ');
  const chg = m.chg_4h ?? 0;
  return `<div onclick="selectAsset('${sym}')" style="cursor:pointer;background:#06080c;border:1px solid ${sym===activeSym?'var(--accent)':'var(--border)'};border-radius:3px;padding:2px 3px;">
    <div style="display:flex;justify-content:space-between;font-size:8px;font-weight:800;">
      <span style="color:${sym===activeSym?'var(--accent)':'var(--text)'}">${sym.replace('/USD','')}</span>
      <span class="${chg>=0?'pos':'neg'}">${chg>=0?'+':''}${chg.toFixed(1)}%</span>
    </div><svg viewBox="0 0 58 20" width="100%" height="14"><polyline fill="none" stroke="${sl[sl.length-1]>=sl[0]?gCol:rCol}" stroke-width="1.6" points="${pts}"/></svg></div>`;
}

function priceFromCanvasY(y) {
  if (!chartGeom) return null;
  const { padT, priceH, minP, maxP } = chartGeom;
  if (y < padT || y > padT + priceH) return null;
  const p = minP + ((padT + priceH - y) / priceH) * (maxP - minP);
  return Math.round(p * 100) / 100;
}

function renderActiveChartView() { if (quadMode) renderQuadCharts(); else renderChart(DATA.maerkte[activeSym]); }

function renderQuadCharts() {
  const t = THEMES[themeIdx];
  QUAD_SYMS.forEach((sym, i) => {
    const m = DATA.maerkte[sym], canvas = document.getElementById('qChart' + i);
    if (!m || !canvas) return;
    const dpr = window.devicePixelRatio || 1, rect = canvas.parentElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    canvas.width = rect.width * dpr; canvas.height = rect.height * dpr;
    const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
    const W = rect.width, H = rect.height;
    ctx.fillStyle = t.bg; ctx.fillRect(0, 0, W, H);
    const candles = ((m.kerzen_tf && m.kerzen_tf[activeTf]) || []).slice(-40);
    if (!candles.length) return;
    const padR = 46, padT = 17, padB = 8, priceH = H - padT - padB;
    let minP = Math.min(...candles.map(c=>c.l), m.kurs), maxP = Math.max(...candles.map(c=>c.h), m.kurs);
    if (m.orb_box && (activeTf==='5m'||activeTf==='15m')) { minP = Math.min(minP, m.orb_box.lo); maxP = Math.max(maxP, m.orb_box.hi); }
    const rng = (maxP - minP) || (m.kurs * 0.002); minP -= rng*0.08; maxP += rng*0.08;
    const yOf = p => padT + priceH - ((p - minP) / (maxP - minP)) * priceH;
    const stepX = (W - padR - 8) / candles.length;
    if (m.orb_box && (activeTf==='5m'||activeTf==='15m')) { ctx.fillStyle='rgba(245,158,11,0.10)'; ctx.fillRect(4, yOf(m.orb_box.hi), W-padR-4, Math.max(2, yOf(m.orb_box.lo)-yOf(m.orb_box.hi))); }
    candles.forEach((c, idx) => {
      const x = 6 + idx * stepX + stepX * 0.5, col = c.c >= c.o ? t.green : t.red;
      ctx.strokeStyle = col; ctx.fillStyle = col;
      ctx.beginPath(); ctx.moveTo(x, yOf(c.h)); ctx.lineTo(x, yOf(c.l)); ctx.stroke();
      const yO = yOf(c.o), yC = yOf(c.c), bw = Math.max(1.8, stepX * 0.62);
      ctx.fillRect(x - bw/2, Math.min(yO, yC), bw, Math.max(1.5, Math.abs(yC - yO)));
    });
    const yL = yOf(m.kurs);
    ctx.fillStyle = t.accent; ctx.fillRect(W-padR+1, yL-7, 44, 14);
    ctx.fillStyle = '#050608'; ctx.font = 'bold 8.5px monospace'; ctx.fillText(fmt(m.kurs, 1), W-padR+3, yL+3);
    ctx.fillStyle = t.accent; ctx.font = 'bold 9.2px monospace'; ctx.fillText(`${sym} (${activeTf.toUpperCase()})`, 6, 12);
    ctx.fillStyle = (m.chg_24h??0)>=0 ? t.green : t.red; ctx.fillText(`${(m.chg_24h??0)>=0?'+':''}${(m.chg_24h??0).toFixed(2)}%`, 82, 12);
  });
}

function renderChart(m) {
  if (!m) return;
  const t = THEMES[themeIdx], canvas = document.getElementById('mainChart');
  const dpr = window.devicePixelRatio || 1, rect = canvas.parentElement.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  canvas.width = rect.width * dpr; canvas.height = rect.height * dpr;
  const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  ctx.fillStyle = t.bg; ctx.fillRect(0, 0, W, H);

  const allC = (m.kerzen_tf && m.kerzen_tf[activeTf]) || [];
  if (!allC.length) return;
  panOffset = Math.max(0, Math.min(Math.max(0, allC.length - visibleCandles), panOffset));
  const endIdx = allC.length - panOffset, startIdx = Math.max(0, endIdx - visibleCandles);
  const candles = allC.slice(startIdx, endIdx);

  const padR = 66, padT = 24, padB = 14, priceH = (H - padT - padB) * 0.72, deltaTop = padT + priceH + 10, deltaH = (H - padT - padB) * 0.23;
  let minP = Math.min(...candles.map(c=>c.l), panOffset===0 ? m.kurs : candles[0].l);
  let maxP = Math.max(...candles.map(c=>c.h), panOffset===0 ? m.kurs : candles[0].h);
  if (panOffset===0 && m.orb_box && (activeTf==='5m'||activeTf==='15m')) { minP = Math.min(minP, m.orb_box.lo); maxP = Math.max(maxP, m.orb_box.hi); }
  if (m.min_sl && m.min_sl >= minP * 0.90) minP = Math.min(minP, m.min_sl);
  const rng = (maxP - minP) || (m.kurs * 0.002); minP -= rng * 0.07; maxP += rng * 0.07;

  chartGeom = { padT, priceH, minP, maxP, W, padR, sym: m.symbol, kurs: m.kurs };

  const yOf = p => padT + priceH - ((p - minP) / (maxP - minP)) * priceH;
  const pOf = y => minP + ((padT + priceH - y) / priceH) * (maxP - minP);
  const stepX = (W - padR - 14) / candles.length;

  ctx.strokeStyle = 'rgba(255,255,255,0.05)'; ctx.font = '9px monospace';
  for (let i = 0; i <= 5; i++) {
    const p = minP + (i/5)*(maxP - minP), y = yOf(p);
    ctx.beginPath(); ctx.moveTo(6, y); ctx.lineTo(W-padR, y); ctx.stroke();
    ctx.fillStyle = '#64748b'; ctx.fillText(fmt(p, 2), W-padR+5, y+3);
  }

  if (m.orb_box && (activeTf==='5m'||activeTf==='15m')) {
    const yHi = yOf(m.orb_box.hi), yLo = yOf(m.orb_box.lo);
    ctx.fillStyle = 'rgba(245,158,11,0.09)'; ctx.fillRect(6, yHi, W-padR-6, Math.max(2, yLo-yHi));
    ctx.save(); ctx.setLineDash([2,3]); ctx.strokeStyle='rgba(245,158,11,0.7)';
    ctx.beginPath(); ctx.moveTo(6,yHi); ctx.lineTo(W-padR,yHi); ctx.moveTo(6,yLo); ctx.lineTo(W-padR,yLo); ctx.stroke(); ctx.restore();
    ctx.fillStyle = t.accent; ctx.font = 'bold 8px monospace';
    ctx.fillText(`ORB15 HI ${fmt(m.orb_box.hi)}`, W-padR-106, yHi-2);
    ctx.fillText(`ORB15 LO ${fmt(m.orb_box.lo)}`, W-padR-106, yLo+9);
  }

  const levels = [{p:m.vah,col:t.red,lbl:'VAH'},{p:m.poc,col:t.gold,lbl:'POC'},{p:m.val,col:t.green,lbl:'VAL'}];
  if (m.vwap) levels.push({p:m.vwap, col:t.mag, lbl:`VWAP ${fmt(m.vwap)}`});
  if (m.pdh) levels.push({p:m.pdh, col:'rgba(148,163,184,0.45)', lbl:'PDH'});
  if (m.pdl) levels.push({p:m.pdl, col:'rgba(148,163,184,0.45)', lbl:'PDL'});
  if (activeTf === '5m' || activeTf === '15m') {
    if (m.pmh) levels.push({p:m.pmh, col:'rgba(56,189,248,0.65)', lbl:`PMH ${fmt(m.pmh)}`});
    if (m.pml) levels.push({p:m.pml, col:'rgba(56,189,248,0.65)', lbl:`PML ${fmt(m.pml)}`});
  }
  if (m.avg_entry) levels.push({p:m.avg_entry, col:t.cyan, lbl:'V8 ENTRY'});
  if (m.min_sl) levels.push({p:m.min_sl, col:t.red, lbl:`CAT-SL -${m.q2_cat_sl_pct??6}%`});
  if (m.orb_order) {
    levels.push({p:m.orb_order.entry, col:t.accent, lbl:`ORB15 ${m.orb_order.side}`});
    levels.push({p:m.orb_order.sl, col:t.red, lbl:'ORB15 SL'});
    levels.push({p:m.orb_order.tp, col:t.green, lbl:'ORB15 TP'});
  }
  (m.broker_orders||[]).forEach(bo => {
    if (bo.stop_price) levels.push({p:bo.stop_price, col:t.accent, lbl:`ALPACA ${bo.side.toUpperCase()} STP`});
    if (bo.limit_price) levels.push({p:bo.limit_price, col:t.cyan, lbl:`ALPACA ${bo.side.toUpperCase()} LMT`});
    (bo.legs||[]).forEach(lg => {
      if (lg.stop_price) levels.push({p:lg.stop_price, col:t.red, lbl:'ALPACA SL'});
      if (lg.limit_price) levels.push({p:lg.limit_price, col:t.green, lbl:'ALPACA TP'});
    });
  });
  (m.alerts||[]).forEach(al => levels.push({p:al.price, col:'#22d3ee', lbl:`ALARM ${fmt(al.price)}`}));
  if (pinnedWhale && pinnedWhale.sym === m.symbol) {
    levels.push({p:pinnedWhale.price, col:t.mag, lbl:`WHALE-LEVEL ${pinnedWhale.side} ${fmtUsdCompact(pinnedWhale.usd)}`});
  }

  levels.forEach(lv => {
    if (!lv.p || lv.p < minP || lv.p > maxP) return;
    const y = yOf(lv.p);
    ctx.save(); ctx.setLineDash([4,4]); ctx.strokeStyle = lv.col;
    ctx.beginPath(); ctx.moveTo(6, y); ctx.lineTo(W-padR, y); ctx.stroke(); ctx.restore();
    ctx.fillStyle = lv.col; ctx.font = 'bold 8px monospace'; ctx.fillText(lv.lbl, 8, y-2);
  });

  if (m.kurs >= minP && m.kurs <= maxP) {
    const yL = yOf(m.kurs);
    ctx.save(); ctx.setLineDash([2,2]); ctx.strokeStyle = t.accent;
    ctx.beginPath(); ctx.moveTo(6, yL); ctx.lineTo(W-padR, yL); ctx.stroke(); ctx.restore();
    ctx.fillStyle = t.accent; ctx.fillRect(W-padR+2, yL-8, 62, 16);
    ctx.fillStyle = '#050608'; ctx.font = 'bold 9.3px monospace'; ctx.fillText(fmt(m.kurs, 2), W-padR+5, yL+3);
  }

  candles.forEach((c, idx) => {
    const x = 10 + idx * stepX + stepX * 0.5, col = c.c >= c.o ? t.green : t.red;
    ctx.strokeStyle = col; ctx.fillStyle = col;
    ctx.beginPath(); ctx.moveTo(x, yOf(c.h)); ctx.lineTo(x, yOf(c.l)); ctx.stroke();
    const yO = yOf(c.o), yC = yOf(c.c), bw = Math.max(2, stepX * 0.64);
    ctx.fillRect(x - bw/2, Math.min(yO, yC), bw, Math.max(1.8, Math.abs(yC - yO)));
    if (c.markers && c.markers.length) {
      c.markers.forEach((mk, mi) => {
        const isB = mk.typ === 'BUY', yB = isB ? yOf(c.l)+10+mi*13 : yOf(c.h)-10-mi*13;
        ctx.fillStyle = isB ? t.green : (mk.typ==='TP' ? t.gold : t.red);
        ctx.beginPath();
        if (isB) { ctx.moveTo(x,yB-6); ctx.lineTo(x-4.5,yB+2); ctx.lineTo(x+4.5,yB+2); }
        else { ctx.moveTo(x,yB+6); ctx.lineTo(x-4.5,yB-2); ctx.lineTo(x+4.5,yB-2); }
        ctx.closePath(); ctx.fill(); ctx.font='bold 8px monospace'; ctx.fillText(mk.typ, x-9, isB?yB+10:yB-5);
      });
    }
  });

  if (showEmas) {
    [['e9', t.cyan], ['e21', t.gold]].forEach(([k, col]) => {
      ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.beginPath();
      let st = false;
      candles.forEach((c, idx) => {
        if (c[k] == null || c[k] < minP || c[k] > maxP) return;
        const x = 10 + idx * stepX + stepX * 0.5, y = yOf(c[k]);
        if (!st) { ctx.moveTo(x, y); st = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
  }

  chartWhaleBubbles = [];
  const symWhales = wsWhales.filter(w => w.sym === m.symbol && w.usd >= whaleThreshold && w.price >= minP && w.price <= maxP);
  symWhales.forEach(w => {
    let bestIdx = candles.length - 1, bestDiff = Infinity;
    for (let i = 0; i < candles.length; i++) {
      const df = Math.abs((candles[i].ts_ms || 0) - w.tsMs);
      if (df < bestDiff) { bestDiff = df; bestIdx = i; }
    }
    const bx = 10 + bestIdx * stepX + stepX * 0.5;
    const by = yOf(w.price);
    const r = Math.min(14, 4.5 + Math.sqrt(w.usd / 50000) * 2.6);
    ctx.beginPath(); ctx.arc(bx, by, r, 0, Math.PI * 2);
    ctx.fillStyle = w.side === 'BUY' ? 'rgba(16, 185, 129, 0.36)' : 'rgba(244, 63, 94, 0.36)';
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = w.side === 'BUY' ? '#34d399' : '#fb7185';
    ctx.stroke();
    chartWhaleBubbles.push({ x: bx, y: by, r, w });
  });

  const maxD = Math.max(...candles.map(c=>Math.abs(c.d)), 1), midD = deltaTop + deltaH / 2;
  ctx.strokeStyle = 'rgba(255,255,255,0.12)'; ctx.beginPath(); ctx.moveTo(6, deltaTop-4); ctx.lineTo(W-padR, deltaTop-4); ctx.stroke();
  ctx.fillStyle = '#64748b'; ctx.font = 'bold 8px monospace'; ctx.fillText(`DELTA / CVD (${candles.length} Bars${panOffset>0?' • PAN -'+panOffset:''})`, 8, deltaTop+7);
  candles.forEach((c, idx) => {
    const x = 10 + idx * stepX + stepX * 0.5, bh = (Math.abs(c.d)/maxD)*(deltaH/2), bw = Math.max(2, stepX*0.64);
    ctx.fillStyle = c.d >= 0 ? 'rgba(16,185,129,0.72)' : 'rgba(244,63,94,0.72)';
    ctx.fillRect(x-bw/2, c.d>=0?midD-bh:midD, bw, Math.max(1.5, bh));
  });
  const cvds = candles.map(c=>Number(c.cvd||0)), mnC = Math.min(...cvds), mxC = Math.max(...cvds), spC = (mxC-mnC)||1;
  ctx.strokeStyle = t.accent; ctx.lineWidth = 1.4; ctx.beginPath();
  candles.forEach((c, idx) => {
    const x = 10 + idx * stepX + stepX * 0.5, y = deltaTop + deltaH - ((Number(c.cvd||0)-mnC)/spC)*(deltaH-6) - 3;
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  if (hoverIdx >= 0 && hoverIdx < candles.length) {
    const hc = candles[hoverIdx], hx = 10 + hoverIdx * stepX + stepX * 0.5;
    ctx.save(); ctx.setLineDash([3,3]); ctx.strokeStyle = 'rgba(248,250,252,0.35)';
    ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, H-padB); ctx.stroke();
    let whaleHover = null;
    if (hoverY >= padT && hoverY <= padT + priceH) {
      ctx.beginPath(); ctx.moveTo(6, hoverY); ctx.lineTo(W-padR, hoverY); ctx.stroke();
      ctx.fillStyle = '#334155'; ctx.fillRect(W-padR+2, hoverY-7, 62, 14);
      ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 8.5px monospace'; ctx.fillText(fmt(pOf(hoverY), 2), W-padR+5, hoverY+3);
      for (const b of chartWhaleBubbles) {
        if (Math.hypot(hx - b.x, hoverY - b.y) <= b.r + 6) { whaleHover = b.w; break; }
      }
    }
    ctx.restore();
    document.getElementById('chart-hover').innerHTML = whaleHover
      ? `<b class="mag">WAL ${whaleHover.side}</b> • ${whaleHover.qty.toFixed(2)} (${fmtUsdCompact(whaleHover.usd)}) @ <b>${fmt(whaleHover.price)} $</b> • ${whaleHover.zeit}`
      : `<b>${hc.t}</b> • O:${fmt(hc.o)} H:${fmt(hc.h)} L:${fmt(hc.l)} C:<b>${fmt(hc.c)}</b> • Δ:${Math.round(hc.d)} • <span class="mut">Shift+Klick=Alarm | Rechtsklick=SL</span>`;
  } else {
    document.getElementById('chart-hover').innerHTML = `<b>LIVE (${activeTf.toUpperCase()})</b> • C:<b>${fmt(m.kurs)} $</b>${m.vwap?' • VWAP:'+fmt(m.vwap):''} • Wal: ${symWhales.length} • <span class="mut">Shift+Klick=Alarm | Rechtsklick=SL</span>`;
  }
}

function renderPanel10(m) {
  if (!m) return;
  const drv = (DATA.crypto_derivs && DATA.crypto_derivs[m.symbol]) || null;
  const wsBook = wsL2Book[m.symbol] || null;
  if (drv && drv.quelle !== 'Offline') {
    const bids = (wsBook && wsBook.bids) || drv.bids || [], asks = (wsBook && wsBook.asks) || drv.asks || [];
    const imb = wsBook ? wsBook.imb_pct : drv.l2_imb_pct;
    const maxQ = Math.max(...bids.map(x=>x[1]), ...asks.map(x=>x[1]), 0.001);
    document.getElementById('p10-tag').textContent = wsBook ? 'WS L2 LIVE (1s)' : drv.quelle;
    document.getElementById('panel-10').innerHTML = `
      <div class="kv"><span class="mut">FUND / BASIS</span><span><b class="${drv.funding_pct>=0?'gld':'pos'}">${drv.funding_pct>=0?'+':''}${drv.funding_pct}%</b> | <b class="${drv.basis_pct>=0?'pos':'neg'}">${drv.basis_pct>=0?'+':''}${drv.basis_pct}%</b></span></div>
      <div class="kv"><span class="mut">OI / L2 BID%</span><span><b class="acc">${fmtUsdCompact(drv.oi_usd)}</b> | <b class="${imb>=50?'pos':'neg'}">${imb}%</b></span></div>
      <div class="l2-grid">
        <div><div style="font-size:7.8px;color:var(--green);font-weight:800;margin-bottom:2px;">TOP 5 BIDS</div>
          ${bids.map(([p,q])=>`<div class="l2-row"><div class="l2-bar" style="right:0;width:${(q/maxQ)*100}%;background:var(--green)"></div><span class="pos" style="font-weight:700">${fmt(p,1)}</span><span>${q.toFixed(2)}</span></div>`).join('')}</div>
        <div><div style="font-size:7.8px;color:var(--red);font-weight:800;margin-bottom:2px;">TOP 5 ASKS</div>
          ${asks.map(([p,q])=>`<div class="l2-row"><div class="l2-bar" style="left:0;width:${(q/maxQ)*100}%;background:var(--red)"></div><span class="neg" style="font-weight:700">${fmt(p,1)}</span><span>${q.toFixed(2)}</span></div>`).join('')}</div>
      </div>`;
  } else {
    document.getElementById('p10-tag').textContent = '4H ORDERFLOW';
    document.getElementById('panel-10').innerHTML = `<table><tr><th>Metrik</th><th>Wert</th><th>Status</th></tr>
      <tr><td>4H Delta</td><td class="${m.delta>=0?'pos':'neg'}" style="font-weight:800">${m.delta>=0?'+':''}${Math.round(m.delta)}</td><td>${m.delta>=0?'Käufer':'Verkäufer'}</td></tr>
      <tr><td>Absorption</td><td class="acc" style="font-weight:800">${m.absorption_pct}%</td><td>${m.absorption_pct>=60?'Stark':'Moderat'}</td></tr>
      <tr><td>Rel. Vol</td><td class="gld" style="font-weight:800">${fmt(m.rel_vol,2)}x</td><td>${m.rel_vol>=1.2?'Aktiv':'Normal'}</td></tr>
      <tr><td>Spread</td><td class="${m.spread_ok?'pos':'neg'}" style="font-weight:800">${fmt(m.spread_pct,2)}%</td><td>${m.spread_ok?'Frei':'Breit'}</td></tr>
      <tr><td>PDH / PDL</td><td class="neg">${fmt(m.pdh)}</td><td class="pos">${fmt(m.pdl)}</td></tr></table>`;
  }
}

function renderPanel12() {
  if (eventTab === 'NEWS') {
    const news = DATA.news || [];
    document.getElementById('panel-12').innerHTML = news.length === 0 ? `<div class="mut">Keine Live-News geladen.</div>`
      : news.map(n => `<div class="log-item"><div><span class="mut">${n.zeit}</span> <span class="pill-info">${n.syms||'MKT'}</span> <a class="news-link" href="${n.url||'#'}" target="_blank">${n.headline}</a></div></div>`).join('');
    return;
  }
  if (eventTab === 'BOT') {
    const bc = DATA.bot_console || { running:false, cmd:'', lines:[] };
    document.getElementById('panel-12').innerHTML = `<div class="kv" style="margin-bottom:3px;"><span class="${bc.running?'gld':'acc'}" style="font-weight:800">${bc.running?'● LÄUFT: '+bc.cmd:(bc.cmd||'Bereit')}</span></div>` +
      ((bc.lines||[]).length ? bc.lines.map(l => `<div class="bot-line">${l.replace(/</g,'&lt;')}</div>`).join('') : `<div class="mut">Klicke oben auf <b>RUN v8</b> oder <b>ORB DIAG</b>.</div>`);
    return;
  }

  const cutoff = Date.now() - 15 * 60 * 1000;
  const recentW = wsWhales.filter(w => w.tsMs >= cutoff && w.usd >= whaleThreshold);
  const buy15 = recentW.filter(w => w.side === 'BUY').reduce((s, w) => s + w.usd, 0);
  const sell15 = recentW.filter(w => w.side === 'SELL').reduce((s, w) => s + w.usd, 0);
  const tot15 = Math.max(1, buy15 + sell15);
  const net15 = buy15 - sell15;

  const ctrlHtml = `<div class="whale-bar-box">
    <div class="whale-controls">
      <span class="mag" style="font-weight:800">WAL ≥</span>
      <div>${[50000,100000,250000,500000].map(v => `<button class="w-btn ${whaleThreshold===v?'active':''}" onclick="setWhaleThreshold(${v})">${v/1000}k</button>`).join(' ')}
      <button class="w-btn ${whaleDiscord?'active':''}" title="Mega-Wal >500k an Discord senden" onclick="toggleWhaleDiscord()">DC</button></div>
    </div>
    <div class="bar-label" style="font-size:8.2px;">
      <span class="pos">BUY ${fmtUsdCompact(buy15)}</span>
      <span class="${net15>=0?'pos':'neg'}" style="font-weight:800">15m: ${net15>=0?'+':''}${fmtUsdCompact(Math.abs(net15))}</span>
      <span class="neg">SELL ${fmtUsdCompact(sell15)}</span>
    </div>
    <div class="fp-balance" style="margin:2px 0 0 0;">
      <div style="width:${((buy15/tot15)*100).toFixed(1)}%;background:var(--green)"></div>
      <div style="width:${((sell15/tot15)*100).toFixed(1)}%;background:var(--red)"></div>
    </div>
  </div>`;

  const wItems = wsWhales.filter(w => w.usd >= whaleThreshold).slice(0, 14).map(w => ({
    zeit: w.zeit, typ: 'WHALE', sym: w.sym, price: w.price, side: w.side, usd: w.usd,
    text: `${w.sym.replace('/USD','')} ${w.side} ${w.qty.toFixed(2)} (${fmtUsdCompact(w.usd)}) @ ${fmt(w.price)}`
  }));
  const allEvs = [...wItems, ...(DATA.ereignisse || [])].slice(0, 32);

  document.getElementById('panel-12').innerHTML = ctrlHtml + allEvs.map(e => {
    const isW = e.typ === 'WHALE' || e.typ === 'BLOCK';
    const col = e.typ==='WHALE' ? (e.side==='BUY'?'pos':'neg') : (e.typ==='BLOCK'?'gld':((e.typ==='PROFIT'||e.typ==='TP')?'pos':(e.typ==='STOP'?'neg':(e.typ==='ALERT'?'acc':'mut'))));
    const pill = e.typ==='WHALE' ? 'pill-whale' : (e.typ==='BLOCK'||e.typ==='ORB15'||e.typ==='ALERT'?'pill-gold':((e.typ==='PROFIT'||e.typ==='TP')?'pill-ok':(e.typ==='STOP'?'pill-warn':'pill-info')));
    const clk = (isW && e.sym && e.price) ? `class="log-item clickable" onclick="pinWhaleLevel('${e.sym}',${e.price},'${e.side||'BLOCK'}',${e.usd||0})"` : 'class="log-item"';
    const bell = (e.sym && e.price) ? `<button class="bell-btn" title="Alarm auf ${fmt(e.price)} $ setzen" onclick="quickAlert('${e.sym}',${e.price},event)">🔔</button>` : '';
    return `<div ${clk}><div><span class="mut">${e.zeit}</span> <span class="${pill}">${e.typ}</span> <span class="${col}">${e.text}</span></div>${bell}</div>`;
  }).join('');
}

function renderAll() {
  const scrollState = {};
  document.querySelectorAll('.p-body').forEach(el => { if (el.id) scrollState[el.id] = el.scrollTop; });

  const t = THEMES[themeIdx];
  const m = DATA.maerkte[activeSym] || DATA.maerkte[SYMBOLS[0]];
  if (!m) {
    document.getElementById('stand-info').textContent = `Warte auf Marktdaten ... • ${DATA.stand || ''}`;
    return;
  }
  activeSym = m.symbol;

  const pnlCls = (DATA.gesamt_pnl || 0) >= 0 ? 'pos' : 'neg', sign = (DATA.gesamt_pnl || 0) >= 0 ? '+' : '';
  const mGen = Number(DATA.margin_genutzt || 0), orbPct = Math.round((Number(DATA.orb15_allocation ?? 0.20))*100);
  document.getElementById('kpi-strip').innerHTML = `
    <div class="kpi-card"><span class="kpi-lbl">Konto-Equity</span><span class="kpi-val">${fmt(DATA.gesamt_wert)} $</span></div>
    <div class="kpi-card"><span class="kpi-lbl">Gesamt PnL</span><span class="kpi-val ${pnlCls}">${sign}${fmt(DATA.gesamt_pnl)} $ (${sign}${fmt(DATA.gesamt_pct)}%)</span></div>
    <div class="kpi-card"><span class="kpi-lbl">${mGen>0?'Margin':'Cash-Pool'}</span><span class="kpi-val ${mGen>0?'gld':'acc'}">${mGen>0?'-'+fmt(mGen):fmt(DATA.gesamt_cash)} $</span></div>
    <div class="kpi-card"><span class="kpi-lbl">Split / Broker</span><span class="kpi-val gld">${100-orbPct}/${orbPct}% • ${Number(DATA.aktueller_hebel||0).toFixed(2)}x • ${(DATA.broker_positionen||[]).length}P/${(DATA.broker_open_orders||[]).length}O</span></div>
    <div class="kpi-card"><span class="kpi-lbl">DD / Alarme</span><span class="kpi-val ${DATA.kill_switch?'neg':((DATA.drawdown_pct||0)<=-8?'gld':'pos')}">${fmt(DATA.drawdown_pct,2)}% • ${(DATA.alerts||[]).length} AL</span></div>`;

  const orbSet = new Set(DATA.orb_geschuetzte_symbole || []);
  document.getElementById('asset-tabs').innerHTML = SYMBOLS.map(s => {
    const dot = orbSet.has(s) ? '◈ ' : (DATA.maerkte[s].aktive_pos > 0 ? '● ' : '');
    return `<button class="tab-btn ${s===activeSym?'active':''}" onclick="selectAsset('${s}')">${dot}${s}</button>`;
  }).join('');

  const botRun = DATA.bot_console && DATA.bot_console.running;
  document.getElementById('btn-run-v8').disabled = !!botRun;
  document.getElementById('btn-orb-diag').disabled = !!botRun;
  document.getElementById('ev-bot').textContent = botRun ? 'BOT ●' : 'BOT';
  document.getElementById('top-ticker').textContent = `${m.symbol} • ${m.sektor}`;
  updateTopPriceBadge(m);

  const ageMin = Number(DATA.telemetry_age_min ?? 0);
  const ageTxt = ageMin > 500 ? 'lokal' : `${ageMin}m`;
  const healthHtml = DATA.cloud_stale
    ? `<span class="health-bad">⚠ CLOUD-CRON FEHLT (${ageTxt})</span>`
    : `<span class="pos">API:${DATA.api_latency_ms||0}ms</span> • Cloud:${ageTxt}`;
  document.getElementById('stand-info').innerHTML = `${healthHtml} • WS:${wsTickCounter} • ${DATA.stand || ''}`;

  const pocDiff = m.poc ? ((m.kurs - m.poc) / m.poc) * 100 : 0, over200 = m.kurs > (m.q2_sma200_d ?? m.kurs);
  const verwaltungTxt = m.aktive_pos > 0 ? 'VERWALTET (v8)' : (orbSet.has(m.symbol) ? 'GESCHÜTZT (ORB15)' : 'BEOBACHTET');
  document.getElementById('p1-badge').textContent = over200 ? '> SMA200' : '< SMA200';
  document.getElementById('panel-1').innerHTML = `
    <div class="sec-title" style="margin-top:0">QUANT v8 / ORB15 STATUS</div>
    <div class="kv"><span class="mut">STATUS</span><span class="${m.aktive_pos>0?'pill-ok':(m.orb_order?'pill-gold':(over200?'pill-info':'pill-warn'))}">${m.signal_status}</span></div>
    <div class="kv"><span class="mut">VERWALTUNG</span><span class="${m.aktive_pos>0?'pos':'acc'}" style="font-weight:800">${verwaltungTxt}</span></div>
    <div class="kv"><span class="mut">D1 SMA200</span><span class="${over200?'pos':'neg'}" style="font-weight:800">${over200?'BULL ▲':'BEAR ▼'} (${fmt(m.q2_sma200_d)})</span></div>
    ${m.vwap?`<div class="kv"><span class="mut">SESSION VWAP</span><span class="mag" style="font-weight:800">${fmt(m.vwap)} (${m.kurs>=m.vwap?'ÜBER':'UNTER'})</span></div>`:''}
    <div class="mut" style="margin:2px 0 4px 0;font-size:8.9px;">${m.diagnose}</div>
    <div class="sec-title">WAND • LAUFENDE KERZE</div>
    <div class="bar-row"><div class="bar-label"><span>Delta</span><span class="${m.delta>=0?'pos':'neg'}" style="font-weight:800">${m.delta>=0?'+':''}${Math.round(m.delta)}</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100,Math.max(15,m.absorption_pct))}%;background:${m.delta>=0?t.green:t.red}"></div></div></div>
    <div class="bar-row"><div class="bar-label"><span>Absorption / Rel.Vol</span><span class="acc" style="font-weight:800">${m.absorption_pct}% | ${fmt(m.rel_vol,2)}x</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${m.absorption_pct}%;background:${t.cyan}"></div></div></div>
    <div class="bar-row"><div class="bar-label"><span>RSI(2) / 20d-High</span><span class="gld" style="font-weight:800">${m.q2_rsi2} | ${m.q2_dist_high20_pct>=0?'+':''}${fmt(m.q2_dist_high20_pct,1)}%</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100,Math.max(6,m.q2_rsi2))}%;background:${m.q2_rsi2<15?t.green:t.gold}"></div></div></div>
    <div class="bar-row"><div class="bar-label"><span>vPOC-Abst. / Cat-SL</span><span class="${pocDiff>=0?'pos':'neg'}" style="font-weight:800">${pocDiff>=0?'+':''}${fmt(pocDiff)}% | -${fmt(m.q2_cat_sl_pct,1)}%</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100,Math.max(10,50+pocDiff*15))}%;background:${t.accent}"></div></div></div>`;

  document.getElementById('p3-poc').textContent = `POC ${fmt(m.poc)}`;
  const fp = m.footprint || [], tBuy = fp.reduce((s,b)=>s+Number(b.buy_vol||0),0), tSell = fp.reduce((s,b)=>s+Number(b.sell_vol||0),0);
  const tVol = Math.max(1, tBuy+tSell), maxB = Math.max(...fp.map(b=>Math.max(b.buy_vol,b.sell_vol)), 1);
  document.getElementById('panel-3').innerHTML = `
    <div class="fp-summary"><span class="neg">SELL ${Math.round(tSell)}</span><span class="${tBuy-tSell>=0?'pos':'neg'}">Δ ${tBuy-tSell>=0?'+':''}${Math.round(tBuy-tSell)}</span><span class="pos">BUY ${Math.round(tBuy)}</span></div>
    <div class="fp-balance"><div style="width:${((tSell/tVol)*100).toFixed(1)}%;background:var(--red)"></div><div style="width:${((tBuy/tVol)*100).toFixed(1)}%;background:var(--green)"></div></div>
    ${fp.map(b => {
      const sv = Number(b.sell_vol||0), bv = Number(b.buy_vol||0), isN = Math.abs(b.mitte-m.kurs)/m.kurs < 0.0035;
      const isI = (bv>sv*2.5&&bv>maxB*0.25)||(sv>bv*2.5&&sv>maxB*0.25);
      return `<div class="fp-row ${b.is_poc?'poc-row':(isN?'live-row':'')}">
        <span style="color:${b.is_poc?t.gold:(isN?t.cyan:'var(--muted)')};font-weight:${b.is_poc||isN?800:500}">${fmt(b.mitte,1)}${b.is_poc?'★':(isN?'◀':'')}</span>
        <div class="fp-sell-wrap"><div class="fp-sell" style="width:${(sv/maxB)*100}%"></div></div>
        <div class="fp-buy-wrap"><div class="fp-buy" style="width:${(bv/maxB)*100}%"></div></div>
        <span class="${isI?'fp-imb':(b.delta>=0?'pos':'neg')}" style="text-align:right;font-weight:800">${b.delta>=0?'+':''}${Math.round(b.delta)}</span></div>`;
    }).join('')}`;

const bPos = DATA.broker_positionen || [], bOrd = DATA.broker_open_orders || [], alList = DATA.alerts || [];
  const sa = DATA.sync_audit || { checked: false, ok: true, diffs: [] };
  document.getElementById('p4-sl').innerHTML = !sa.checked ? '80/20' : (sa.ok ? '<span style="color:#064e3b">SYNC OK</span>' : '<span style="color:#7f1d1d">⚠ DRIFT</span>');
  const syncHtml = (sa.checked && !sa.ok)
    ? `<div class="sync-warn"><b>⚠ STATE-DRIFT (v8 vs. Alpaca):</b><br>${sa.diffs.map(d => '• ' + d).join('<br>')}</div>`
    : '';
  document.getElementById('panel-4').innerHTML = `
    ${syncHtml}
    <div class="kv"><span class="mut">ORB15-TOPF (${orbPct}%)</span><span class="gld" style="font-weight:800">${fmt(DATA.orb15_topf_usd,0)} $</span></div>
    <div class="sec-title">ALPACA POSITIONEN (${bPos.length})</div>
    ${bPos.length===0?'<div class="mut" style="font-size:8.8px">Keine offenen Positionen.</div>':`<table><tr><th>Sym</th><th>Qty</th><th>G/V</th><th style="text-align:right">Aktion</th></tr>${bPos.map(p=>`<tr><td style="font-weight:800">${p.symbol}${orbSet.has(p.symbol)?' <span class="pill-gold">ORB</span>':''}</td><td>${fmtQty(p.qty)}</td><td class="${p.unrealized_pl>=0?'pos':'neg'}" style="font-weight:800">${p.unrealized_pl>=0?'+':''}${fmt(p.unrealized_pl)}$</td><td><div class="pos-acts"><button class="be-btn" title="SL auf Breakeven ziehen" onclick="moveSlBreakeven('${p.symbol}')">BE</button><button class="tp-btn" title="50% Teilgewinn nehmen" onclick="partialClosePosition('${p.symbol}',50)">50%</button><button class="x-btn" title="Komplett schließen" onclick="closeAlpacaPosition('${p.symbol}')">×</button></div></td></tr>`).join('')}</table>`}
    <div class="sec-title">OFFENE ORDERS (${bOrd.length})</div>
    ${bOrd.length===0?'<div class="mut" style="font-size:8.8px">Keine offenen Orders.</div>':`<table><tr><th>Order</th><th>Typ</th><th>Px</th><th></th></tr>${bOrd.map(o=>`<tr><td style="font-weight:800;color:${o.side==='buy'?'var(--green)':'var(--red)'}">${o.side.toUpperCase()} ${fmtQty(o.qty)} ${o.symbol}</td><td class="mut">${o.type}</td><td>${(o.stop_price||o.limit_price)?fmt(o.stop_price||o.limit_price):'MKT'}</td><td style="text-align:right"><button class="x-btn" onclick="cancelAlpacaOrder('${o.id}','${o.symbol}')">×</button></td></tr>`).join('')}</table>`}
    <div class="sec-title">PREIS-ALARME (${alList.length})</div>
    ${alList.length===0?'<div class="mut" style="font-size:8.5px">Shift+Klick im Chart oder <code>ALERT QQQ 515</code>.</div>':alList.map(a=>`<div class="kv" style="font-size:8.8px"><span class="acc" style="cursor:pointer" onclick="selectAsset('${a.symbol}')">🔔 <b>${a.symbol}</b> ${a.dir==='ABOVE'?'▲':'▼'} ${fmt(a.price)}$</span><button class="x-btn" onclick="deletePriceAlert('${a.id}')">×</button></div>`).join('')}`;
  const nahC = (m.waende||[]).filter(w=>Math.abs(Number(w.abstand_pct||0))<=0.5).length;
  document.getElementById('p5-count').textContent = `${(m.waende||[]).length} AKTIV • ${nahC} NAH`;
  document.getElementById('panel-5').innerHTML = `<table><tr><th>Typ</th><th>Quelle</th><th>Mitte</th><th>Abst.</th><th>Str</th></tr>${(m.waende||[]).map(w=>{const n=Math.abs(Number(w.abstand_pct||0))<=0.5;return `<tr style="${n?'background:rgba(56,189,248,0.10)':''}"><td><span class="${w.typ==='Sup'?'pill-ok':'pill-warn'}">${w.typ}</span></td><td>${w.quelle}${n?' <span class="pill-info">NAH</span>':''}</td><td style="font-weight:700">${fmt(w.mitte)}</td><td class="${w.abstand_pct>=0?'neg':'pos'}">${w.abstand_pct>=0?'+':''}${fmt(w.abstand_pct)}%</td><td class="gld">${'●'.repeat(w.staerke)}</td></tr>`;}).join('')}</table>`;

  const eq = DATA.equity_punkte || [100000];
  let chartSvgHtml = '';
  if (panel6Mode === 'DD') {
    let pk = eq[0];
    const dds = eq.map(v => { pk = Math.max(pk, v); return ((v - pk) / Math.max(1, pk)) * 100.0; });
    const minDd = Math.min(-2.0, ...dds) * 1.15;
    const pts = dds.map((v, i) => `${((i/Math.max(1,dds.length-1))*280).toFixed(1)},${(6 + (v / minDd) * 60).toFixed(1)}`).join(' ');
    chartSvgHtml = `<svg viewBox="0 0 280 74" style="width:100%;height:50px;margin-top:2px;background:var(--chart-bg);border:1px solid var(--border);border-radius:3px;">
      <polygon fill="rgba(244,63,94,0.28)" points="0,6 ${pts} 280,6"/>
      <polyline fill="none" stroke="${t.red}" stroke-width="1.8" points="${pts}"/>
      <text x="6" y="68" fill="#fb7185" font-size="9" font-family="monospace">Max DD: ${Math.min(...dds).toFixed(2)}% | Aktuell: ${dds[dds.length-1].toFixed(2)}%</text></svg>`;
  } else {
    const mnE = Math.min(...eq)*0.999, mxE = Math.max(...eq)*1.001;
    const pts = eq.map((v,i)=>`${((i/Math.max(1,eq.length-1))*280).toFixed(1)},${(66-((v-mnE)/((mxE-mnE)||1))*56).toFixed(1)}`).join(' ');
    chartSvgHtml = `<svg viewBox="0 0 280 74" style="width:100%;height:50px;margin-top:2px;background:var(--chart-bg);border:1px solid var(--border);border-radius:3px;">
      <polygon fill="rgba(16,185,129,0.22)" points="0,72 ${pts} 280,72"/>
      <polyline fill="none" stroke="${t.green}" stroke-width="2" points="${pts}"/></svg>`;
  }
  const spSyms = ['BTC/USD','QQQ','DIA','IBIT','GLD','NVDA'].filter(s=>DATA.maerkte[s]);
  document.getElementById('panel-6').innerHTML = `
    <div class="gauges">${gaugeSvg(DATA.win_rate||0,`${DATA.win_rate||0}%`,'Win-Rate',t.green)}${gaugeSvg(DATA.hebel_auslastung_pct??0,`${Number(DATA.aktueller_hebel||0).toFixed(2)}x`,`Hebel/${Number(DATA.max_overnight_hebel||1).toFixed(1)}x`,t.cyan)}${gaugeSvg(m.treiber_score||0,`${m.treiber_score||0}%`,'Score',t.gold)}</div>
    ${chartSvgHtml}
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:3px;margin-top:4px;">${spSyms.map(s=>miniSparkSvg(s,t.green,t.red)).join('')}</div>`;

  if (panel7Tab === 'STATS') {
    const st = DATA.journal_stats || {total:0,pf:0,wr:0,exp:0,avg_w:0,avg_l:0,v8_pnl:0,orb_pnl:0,by_strat:[]};
    document.getElementById('panel-7').innerHTML = `
      <div class="sec-title" style="margin-top:0">80/20 PNL-AUFTEILUNG</div>
      <div class="kv"><span class="mut">80% QUANT v8 KERN</span><span class="${st.v8_pnl>=0?'pos':'neg'}" style="font-weight:800">${st.v8_pnl>=0?'+':''}${fmt(st.v8_pnl)} $</span></div>
      <div class="kv"><span class="mut">20% ORB15 SATELLIT</span><span class="${st.orb_pnl>=0?'pos':'neg'}" style="font-weight:800">${st.orb_pnl>=0?'+':''}${fmt(st.orb_pnl)} $</span></div>
      <div class="sec-title">JOURNAL-KENNZAHLEN (${st.total})</div>
      <div class="kv"><span class="mut">PROFIT FACTOR / WR</span><span class="acc" style="font-weight:800">${fmt(st.pf)} | ${st.wr}%</span></div>
      <div class="kv"><span class="mut">Ø WIN / Ø LOSS</span><span><b class="pos">+${fmt(st.avg_w)}$</b> / <b class="neg">${fmt(st.avg_l)}$</b></span></div>
      <table><tr><th>Engine</th><th>N</th><th>WR</th><th>PF</th><th>Summe</th></tr>
        ${(st.by_strat||[]).map(b=>`<tr><td style="font-weight:700">${b.name.replace('_LONG','')}</td><td>${b.n}</td><td>${b.wr}%</td><td class="${b.pf>=1.2?'pos':'gld'}">${fmt(b.pf)}</td><td class="${b.sum>=0?'pos':'neg'}" style="font-weight:800">${b.sum>=0?'+':''}${fmt(b.sum,0)}$</td></tr>`).join('')}</table>`;
  } else {
    const fl = ['QQQ','DIA','IBIT','GLD'].filter(s=>DATA.maerkte[s]);
    document.getElementById('panel-7').innerHTML = `
      <div class="sec-title" style="margin-top:0">ORB15 FOKUS-UPDATE</div>
      <div class="focus-grid">${fl.map(s=>{const fm=DATA.maerkte[s],c=fm.chg_24h??0;return `<div class="focus-card" onclick="selectAsset('${s}')"><div><div style="font-weight:800;color:var(--accent);font-size:8.8px">${s}</div><div style="font-weight:800;font-size:9.8px">${fmt(fm.kurs)}</div></div><div class="${c>=0?'pos':'neg'}" style="font-weight:800;font-size:8.8px">${c>=0?'▲':'▼'} ${Math.abs(c).toFixed(2)}%</div></div>`;}).join('')}</div>
      <div class="sec-title">TRADE-JOURNAL (${(DATA.journal||[]).length})</div>
      ${!(DATA.journal||[]).length?'<div class="mut" style="font-size:8.8px">Noch keine abgeschlossenen Trades.</div>':`<table><tr><th>Zeit</th><th>Markt</th><th>Exit</th><th>PnL</th></tr>${(DATA.journal||[]).slice(0,10).map(j=>`<tr title="${j.grund}"><td class="mut">${j.zeit}</td><td><span class="${j.tag==='TP'?'pill-gold':(j.pnl_usd>=0?'pill-ok':'pill-warn')}">${j.symbol}</span></td><td>${fmt(j.ausstieg)}</td><td class="${j.pnl_usd>=0?'pos':'neg'}" style="font-weight:800">${j.pnl_usd>=0?'+':''}${fmt(j.pnl_usd)}</td></tr>`).join('')}</table>`}`;
  }

  if (radarFilter === 'ORB15') {
    const sc = DATA.orb15_scanner || {date:'-',status:'Lädt...',rows:[]};
    document.getElementById('panel-8').innerHTML = `
      <div class="kv" style="margin-bottom:3px;"><span class="mut">23-TICKER SIP (${sc.date}) • Klick=Chart</span><span class="gld" style="font-weight:800">${sc.status}</span></div>
      <table><tr><th>Sym</th><th>Side</th><th>Stat</th><th>RVOL</th><th>SOT</th><th>Body</th><th>Trig</th></tr>
        ${(sc.rows||[]).map(r=>`<tr class="clickable" style="${r.status==='QUAL!'?'background:rgba(251,191,36,0.10)':''}" onclick="loadAndSelectSymbol('${r.sym}')">
          <td style="font-weight:800;color:${DATA.maerkte[r.sym]?'var(--cyan)':'var(--text)'}">${r.sym}</td>
          <td class="${r.side==='LONG'?'pos':'neg'}" style="font-weight:700">${r.side}</td>
          <td><span class="${r.status==='QUAL!'?'pill-gold':'mut'}">${r.status}</span></td>
          <td class="${r.rvol>=1.4?'pos':'mut'}">${r.rvol}</td><td class="${r.sot>=1.4?'pos':'mut'}">${r.sot}</td>
          <td>${r.bp}%</td><td style="font-weight:700">${fmt(r.trig)}</td></tr>`).join('')}</table>`;
  } else {
    let rad = DATA.v3_radar || [];
    if (radarFilter === 'SIG') rad = rad.filter(r=>r.badge==='SIGNAL!');
    if (radarFilter === 'LONG') rad = rad.filter(r=>r.badge==='LONG');
    document.getElementById('panel-8').innerHTML = rad.length===0 ? '<div class="mut">Keine Treffer.</div>'
      : `<table><tr><th>Markt / Engine</th><th>Status</th><th>D1-Diagnose</th></tr>${rad.map(r=>`<tr class="clickable" style="${r.symbol===activeSym?'background:var(--accent-soft)':(r.badge==='SIGNAL!'?'background:rgba(251,191,36,0.09)':'')}" onclick="loadAndSelectSymbol('${r.symbol}')" title="${r.full_info}"><td style="font-weight:800;color:${DATA.maerkte[r.symbol]?'var(--cyan)':'var(--text)'};white-space:nowrap">${r.symbol} <span class="mut" style="font-size:7.8px">${r.strategie.replace('_LONG','')}</span></td><td><span class="${r.cls}">${r.badge}</span></td><td class="mut" style="font-size:8.6px">${r.info}</td></tr>`).join('')}</table>`;
  }
} else if (radarFilter === 'PREMKT') {
    const pm = DATA.premarket_radar || { stand: '-', status: 'Lädt...', rows: [] };
    const fmtVol = v => v >= 1e6 ? (v / 1e6).toFixed(1) + 'M' : (v >= 1e3 ? Math.round(v / 1e3) + 'k' : (v > 0 ? String(v) : '-'));
    document.getElementById('panel-8').innerHTML = `
      <div class="kv" style="margin-bottom:3px;"><span class="mut">PRE-MKT &amp; KATALYSATOR (${pm.stand}) • Hover=News • Klick=Chart</span><span class="gld" style="font-weight:800">${pm.status}</span></div>
      <table><tr><th>Sym</th><th>Gap%</th><th>Preis</th><th>PM-Vol</th><th>Kat.</th><th>Status</th></tr>
        ${(pm.rows||[]).map(r => {
          const tip = [
            r.pmh && r.pml ? `PMH ${fmt(r.pmh)} / PML ${fmt(r.pml)} | Spread ${fmt(r.spread_pct)}%` : `Spread ${fmt(r.spread_pct)}%`,
            r.headline ? `News (${r.news_n}): ${r.headline}` : 'Keine frischen News (18h)'
          ].join(' — ').replace(/"/g, '&quot;');
          const stCls = r.status === 'EARN ⚠' ? 'pill-warn' : (r.status === 'IN PLAY!' ? 'pill-gold' : (r.status === 'GAP' || r.status === 'NEWS' ? 'pill-info' : 'mut'));
          const catCls = r.cat === 'EARN' ? 'neg' : (r.cat === 'RATE' ? 'gld' : (r.cat === 'NEWS' ? 'acc' : 'mut'));
          const bg = r.status === 'EARN ⚠' ? 'background:rgba(244,63,94,0.10)' : (r.status === 'IN PLAY!' ? 'background:rgba(251,191,36,0.10)' : '');
          return `<tr class="clickable" style="${bg}" title="${tip}" onclick="loadAndSelectSymbol('${r.sym}')">
            <td style="font-weight:800;color:${DATA.maerkte[r.sym]?'var(--cyan)':'var(--text)'}">${r.sym}</td>
            <td class="${r.gap_pct>=0?'pos':'neg'}" style="font-weight:800">${r.gap_pct>=0?'+':''}${fmt(r.gap_pct,2)}%</td>
            <td>${fmt(r.px)}</td>
            <td class="mut">${fmtVol(r.pm_vol)}</td>
            <td class="${catCls}" style="font-weight:800">${r.cat}${r.news_n>1?'('+r.news_n+')':''}</td>
            <td><span class="${stCls}">${r.status}</span></td></tr>`;
        }).join('')}</table>`;
  document.getElementById('p9-score').textContent = `${m.treiber_score||0}/100`;
  document.getElementById('panel-9').innerHTML = `
    <div style="display:flex;align-items:center;gap:6px;margin-bottom:4px;">
      ${gaugeSvg(m.treiber_score||0, (m.treiber_score||0)>=70?'BULL':((m.treiber_score||0)<=35?'BEAR':'NEUTRAL'), m.symbol, (m.treiber_score||0)>=70?t.green:((m.treiber_score||0)<=35?t.red:t.gold))}
      <div style="flex:1">
        <div class="kv"><span class="mut">D1 EMA21</span><span class="${m.daily_trend_ok?'pos':'neg'}" style="font-weight:800">${m.daily_trend_ok?'ÜBER ▲':'UNTER ▼'}</span></div>
        <div class="kv"><span class="mut">EMA 9/21</span><span class="${m.ema9>m.ema21?'pos':'neg'}" style="font-weight:800">${m.ema9>m.ema21?'BULL':'BEAR'}</span></div>
        <div class="kv"><span class="mut">RSI (14)</span><span class="acc" style="font-weight:800">${m.rsi}</span></div>
      </div></div>
    <table><tr><th>1H</th><th>4H</th><th>24H</th><th>Cat-SL</th></tr><tr><td class="${m.chg_1h>=0?'pos':'neg'}" style="font-weight:700">${m.chg_1h}%</td><td class="${m.chg_4h>=0?'pos':'neg'}" style="font-weight:700">${m.chg_4h}%</td><td class="${m.chg_24h>=0?'pos':'neg'}" style="font-weight:700">${m.chg_24h}%</td><td class="gld" style="font-weight:800">-${m.q2_cat_sl_pct??6}%</td></tr></table>`;

  renderPanel10(m);

  if (panel11Tab === 'CLUSTER') {
    const cl = DATA.cluster_risiko || [];
    document.getElementById('panel-11').innerHTML = `<div class="kv" style="margin-bottom:3px;"><span class="mut">v8-BASIS (80%)</span><span class="acc" style="font-weight:800">${fmt((DATA.gesamt_wert||0)*(1-(DATA.orb15_allocation??0.2)),0)} $</span></div>` +
      cl.map(c => { const col = c.fill_pct>=80?t.red:(c.fill_pct>=50?t.gold:t.green);
        return `<div class="bar-row"><div class="bar-label"><span style="font-weight:700">${c.cluster}<span class="mut" style="font-size:7.8px">${c.symbols.length?' ('+c.symbols.join(',')+')':''}</span></span><span style="color:${col};font-weight:800">${c.used_pct}%/${c.cap_pct}%</span></div><div class="bar-bg"><div class="bar-fill" style="width:${Math.max(2,c.fill_pct)}%;background:${col}"></div></div></div>`;
      }).join('');
  } else {
    const mk = DATA.makro || {dxy:DATA.dxy||{kurs:100,sma50:100,makro_ok:true},vix:{kurs:0,regime:'-'},us10y:{kurs:0},fng:{value:50,label:'-'}};
    const ddA = Math.abs(Math.min(0, Number(DATA.drawdown_pct||0)));
    document.getElementById('panel-11').innerHTML = `
      <div class="kv"><span class="mut">DXY / SMA50</span><span class="${mk.dxy.makro_ok?'pos':'neg'}" style="font-weight:800">${mk.dxy.kurs} / ${mk.dxy.sma50}</span></div>
      <div class="kv"><span class="mut">VIX / US 10Y</span><span class="${mk.vix.regime==='RUHIG'?'pos':(mk.vix.regime==='ERHÖHT'?'gld':'neg')}" style="font-weight:800">${mk.vix.kurs} (${mk.vix.regime}) | ${mk.us10y.kurs}%</span></div>
      <div class="kv"><span class="mut">FEAR &amp; GREED</span><span class="${mk.fng.value>=55?'pos':(mk.fng.value<=35?'neg':'gld')}" style="font-weight:800">${mk.fng.value}/100 (${mk.fng.label})</span></div>
      <div class="kv"><span class="mut">REG-T BP</span><span class="pos" style="font-weight:800">${fmt(DATA.broker_regt_bp||0,0)} $</span></div>
      <div class="bar-row" style="margin-top:3px"><div class="bar-label"><span>DD zu Kill-Switch (-21,5%)</span><span class="${ddA>=10?'neg':'acc'}" style="font-weight:800">-${fmt(ddA,2)}%</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:${Math.max(3,Math.min(100,(ddA/21.5)*100))}%;background:${ddA>=10?t.red:(ddA>=5?t.gold:t.green)}"></div></div></div>`;
  }

  renderPanel12();
  syncSipSubscriptions();

  Object.entries(scrollState).forEach(([id, top]) => { const el = document.getElementById(id); if (el) el.scrollTop = top; });
  renderActiveChartView();
}

const mainCanvas = document.getElementById('mainChart');

mainCanvas.addEventListener('mousedown', e => {
  if (e.button !== 0) return;
  if (e.shiftKey) {
    const rect = mainCanvas.getBoundingClientRect();
    const px = priceFromCanvasY(e.clientY - rect.top);
    if (px && chartGeom) {
      quickAlert(chartGeom.sym, px, e);
      document.getElementById('chart-hover').innerHTML = `<b class="acc">🔔 ALARM GESETZT:</b> ${chartGeom.sym} @ <b>${fmt(px)} $</b>`;
    }
    return;
  }
  isDragging = true; dragStartX = e.clientX; dragStartOffset = panOffset; mainCanvas.style.cursor = 'grabbing';
});

mainCanvas.addEventListener('contextmenu', e => {
  e.preventDefault();
  const rect = mainCanvas.getBoundingClientRect();
  const px = priceFromCanvasY(e.clientY - rect.top);
  if (!px || !chartGeom) return;
  if (chartGeom.sym.includes('/')) {
    document.getElementById('chart-hover').innerHTML = `<b class="gld">Hinweis:</b> Rechtsklick-Bracket gilt für US-Aktien/ETFs (Shift+Klick setzt Alarm).`;
    return;
  }
  openOrderModal(chartGeom.sym, px);
});

window.addEventListener('mouseup', () => { if (isDragging) { isDragging = false; mainCanvas.style.cursor = 'crosshair'; } });
mainCanvas.addEventListener('mousemove', e => {
  const m = DATA.maerkte[activeSym], allC = (m && m.kerzen_tf) ? m.kerzen_tf[activeTf] : [];
  if (!allC || !allC.length) return;
  const rect = mainCanvas.getBoundingClientRect(), usableW = rect.width - 80;
  if (isDragging) { panOffset = Math.round(dragStartOffset + (e.clientX - dragStartX) * (visibleCandles / Math.max(100, usableW))); renderChart(m); return; }
  const count = Math.min(allC.length, visibleCandles), idx = Math.floor(((e.clientX - rect.left - 10) / usableW) * count);
  hoverY = e.clientY - rect.top;
  if (idx >= 0 && idx < count) { hoverIdx = idx; renderChart(m); }
});
mainCanvas.addEventListener('mouseleave', () => { if (!isDragging) { hoverIdx = -1; hoverY = -1; renderChart(DATA.maerkte[activeSym]); } });
mainCanvas.addEventListener('dblclick', () => { panOffset = 0; visibleCandles = 65; savePrefs(); renderChart(DATA.maerkte[activeSym]); });
mainCanvas.addEventListener('wheel', e => { e.preventDefault(); visibleCandles = Math.max(20, Math.min(160, visibleCandles + (e.deltaY > 0 ? 10 : -10))); savePrefs(); hoverIdx = -1; renderChart(DATA.maerkte[activeSym]); }, { passive:false });

document.addEventListener('keydown', e => {
  if (document.activeElement === cmdInput || document.getElementById('orderModal').classList.contains('open')) {
    if (e.key === 'Escape') closeOrderModal();
    return;
  }
  if (e.key === 'F1') { e.preventDefault(); handleCommand('HELP'); }
  if (e.key === 'F2') { e.preventDefault(); showEmas = !showEmas; renderActiveChartView(); }
  if (e.key === 'F3') { e.preventDefault(); if (SYMBOLS.length) selectAsset(SYMBOLS[(SYMBOLS.indexOf(activeSym)+1)%SYMBOLS.length]); }
  if (e.key === 'F4') { e.preventDefault(); const o=['5m','15m','1h','4h']; setTf(o[(o.indexOf(activeTf)+1)%o.length]); }
  if (e.key === 'F5') { e.preventDefault(); cmdInput.focus(); }
  if (e.key === 'F6') { e.preventDefault(); toggleQuad(); }
  if (e.key === 'F7') { e.preventDefault(); cycleTheme(); }
  if (e.key === 'F8') { e.preventDefault(); toggleSound(); }
  if (e.key === 'F9') { e.preventDefault(); toggleLive(); }
  if (e.key === 'F10') { e.preventDefault(); openOrderModal(); }
  if (e.key === 'F11') { e.preventDefault(); if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(()=>{}); else document.exitFullscreen().catch(()=>{}); }
});

window.addEventListener('resize', () => renderActiveChartView());

applyThemeUi();
document.getElementById('sound-label').textContent = `Ping: ${soundEnabled ? 'AN' : 'AUS'}`;
['5m','15m','1h','4h'].forEach(k => document.getElementById('tf-'+k).classList.toggle('active', k===activeTf));
setPanel6Mode(panel6Mode); setPanel7Tab(panel7Tab); setPanel11Tab(panel11Tab); setEventTab(eventTab); setRadarFilter(radarFilter);
renderAll();
connectCryptoWebSocket();
connectAlpacaSipWebSocket();
fetchLiveTick();