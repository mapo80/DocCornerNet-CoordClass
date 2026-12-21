// Legge dal Chrome del telefono (porta DevTools inoltrata da adb su localhost:9222) lo stato della pagina di misura e,
// alla fine, il JSON dei risultati (window.__deviceBenchmark). uso: node leggi_telefono.mjs <uscita.json> [minuti massimi]
import fs from 'node:fs';
const [out, maxMin = '25'] = process.argv.slice(2);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function tab() {
  const list = await (await fetch('http://localhost:9222/json')).json();
  return list.find((t) => t.type === 'page' && t.url.includes('device-benchmark'));
}
async function evaluate(wsUrl, expression) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl);
    const timer = setTimeout(() => { try { ws.close(); } catch {} reject(new Error('timeout')); }, 15000);
    ws.onopen = () => ws.send(JSON.stringify({ id: 1, method: 'Runtime.evaluate', params: { expression, returnByValue: true } }));
    ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id === 1) { clearTimeout(timer); ws.close(); resolve(d.result?.result?.value); } };
    ws.onerror = (e) => { clearTimeout(timer); reject(new Error('websocket')); };
  });
}
const deadline = Date.now() + Number(maxMin) * 60000;
let last = '';
while (Date.now() < deadline) {
  try {
    const t = await tab();
    if (!t) { console.log('pagina non trovata tra le schede'); await sleep(5000); continue; }
    const s = await evaluate(t.webSocketDebuggerUrl, `JSON.stringify({status: document.getElementById('status').textContent, isolated: self.crossOriginIsolated, visible: document.visibilityState, done: !!window.__deviceBenchmark, complete: window.__deviceBenchmark ? window.__deviceBenchmark.complete : null})`);
    if (s !== last) { console.log(new Date().toISOString().slice(11, 19), s); last = s; }
    const st = JSON.parse(s);
    if (st.done) {
      const json = await evaluate(t.webSocketDebuggerUrl, 'JSON.stringify(window.__deviceBenchmark)');
      fs.writeFileSync(out, json);
      console.log('salvato', out, json.length, 'byte');
      process.exit(0);
    }
    if (/^Error/.test(st.status)) { console.log('errore della pagina'); process.exit(2); }
  } catch (e) { console.log('lettura fallita:', e.message); }
  await sleep(10000);
}
console.log('tempo scaduto'); process.exit(3);
