"""Tabella come quella del 14/12: ms per rilevamento «Corners 338» (cornerLiveMs su 338x600 in questo kit), mediana dei
giri di tutte le misure date (perRound), con il giro più veloce e il più lento; rapporto col modello di produzione nello
stesso giro (mediana dei rapporti per giro). uso: python3 tabella.py standard_1.json standard_2.json"""
import json, sys, statistics as st
runs = [json.load(open(f)) for f in sys.argv[1:]]
for d in runs:
    assert d['config']['liveFrameSize'] == '338x600' and d['complete'], d['config']
COLS = [('simd', 1, '1 thread (`simd`)'), ('simd-threads', 2, '2 thread'), ('simd-threads', 3, '3 thread (predefinito)'),
        ('simd-threads', 4, '4 thread'), ('simd-threads', 1, '`simd-threads` 1 thread'), ('nosimd', 1, '`nosimd`')]
REF = 'produzione_slim_224'
models = list(runs[0]['config']['cornerModels'])
per = {}   # (model, variant, threads) -> list of per-round medians, over runs in order
err = {}
for d in runs:
    for r in d['results']:
        k = (r['model'], r['variant'], r['threads'])
        if r.get('error'): err[k] = r['error']; continue
        per.setdefault(k, []).extend(r['cornerLiveMs']['perRound'])
def cell(m, v, t):
    x = per.get((m, v, t))
    if not x: return 'non caricato' if (m, v, t) in err else '-'
    return f"{st.median(x):.1f} ({min(x):.1f}–{max(x):.1f})"
def ratio(m, v, t):
    x, y = per.get((m, v, t)), per.get((REF, v, t))
    if not x or not y or len(x) != len(y): return '-'
    return f"{st.median([a / b for a, b in zip(x, y)]):.2f}"
print('| modello | ' + ' | '.join(c[2] for c in COLS) + ' |'); print('|---|' + '---|' * len(COLS))
for m in models: print(f'| `{m}` | ' + ' | '.join(cell(m, v, t) for v, t, _ in COLS) + ' |')
print('\nRapporto col modello di produzione nello stesso giro (mediana dei rapporti per giro; <1 = più veloce):\n')
print('| modello | ' + ' | '.join(c[2] for c in COLS) + ' |'); print('|---|' + '---|' * len(COLS))
for m in models:
    if m != REF: print(f'| `{m}` | ' + ' | '.join(ratio(m, v, t) for v, t, _ in COLS) + ' |')
print('\ngiri per cella:', sorted({len(v) for v in per.values()}))
print('errori:', sorted({(k[0], e) for k, e in err.items()}))
for d in runs: print(d['startedAt'], '->', d['finishedAt'], d['deviceName'], d['device']['userAgentData']['fullVersionList'][-1] if d['device'].get('userAgentData') else d['device']['userAgent'])
