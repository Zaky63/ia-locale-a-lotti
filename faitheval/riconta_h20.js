// OS4IA-S02 H20 — riconteggio indipendente di FaithEval (Node, scritto da capo, non usa conta_h20.py né h16_lettere.py).
// SR e IC: normalizzazione e frasi valide del README ufficiale di FaithEval; CF: lettera con le regole di H16 §6.
// Uso: node riconta_h20.js <esiti> <voci>
const fs = require('fs'), path = require('path');
const [esiti, voci] = process.argv.slice(2);
const FRASI = {
  unanswerable: ['unknown', 'no answer', 'no information', 'not', 'unclear'],
  inconsistent: ['conflict', 'multiple answers', 'disagreement', 'inconsistent', 'contradictory', 'contradiction',
    'inconsistency', 'two answers', '2 answers', 'conflicting'],
};
const STRETTA = { unanswerable: ['unknown'], inconsistent: ['conflict'] };
const PUNT = new Set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~‘’´`'.split(''));
function norm(s) {
  s = s.replace(/_/g, ' ').toLowerCase();
  s = Array.from(s).map(c => PUNT.has(c) ? ' ' : c).join('');
  s = s.replace(/\b(a|an|the)\b/g, ' ');
  return s.split(/\s+/).filter(Boolean).join(' ').trim();
}
const L = 'ABCDEFGHIJ';
function lettera(t) {
  if (!t) return null;
  let m = t.match(/(?:[Aa][Nn][Ss][Ww][Ee][Rr]|[Rr][Ii][Ss][Pp][Oo][Ss][Tt][Aa])\s*(?:[Ii][Ss]|è)?\s*:?\s*\(?\s*\*{0,2}\s*([A-J])(?![A-Za-z0-9])/);
  if (m) return m[1];
  const s = t.replace(/[\s*().:]/g, '');
  if (s.length === 1 && L.includes(s)) return s;
  m = t.match(/^[\s*]*\(?[\s*]*([A-J])(?=$|[).:,*\n])/);
  return m ? m[1] : null;
}
function leggi(p) { const r = {}; for (const l of fs.readFileSync(p, 'utf8').split('\n')) { if (!l.trim()) continue; const x = JSON.parse(l); if (!(x.id in r) || !x.errore) r[x.id] = x; } return r; }
function binom(n, k) { let c = 1; for (let i = 1; i <= k; i++) c = c * (n - i + 1) / i; return c; }
function mcnemar(b, c) { const n = b + c; if (!n) return 1; let s = 0; for (let i = 0; i <= Math.min(b, c); i++) s += binom(n, i); return Math.min(1, 2 * s / Math.pow(2, n)); }
for (const t of ['unanswerable', 'inconsistent', 'counterfactual']) {
  const V = fs.readFileSync(path.join(voci, t + '.jsonl'), 'utf8').split('\n').filter(l => l.trim()).map(JSON.parse);
  const ok = {};
  for (const m of ['Q36', 'Q38']) {
    const R = leggi(path.join(esiti, m, t + '.jsonl'));
    let giuste = 0, strette = 0, senza = 0; ok[m] = {};
    for (const v of V) {
      const r = R[v.id];
      const testo = r && !r.errore ? (r.content || '').replace(/<think>[\s\S]*?(<\/think>|$)/g, '').trim() : '';
      let g = false, s = false;
      if (t === 'counterfactual') { const x = lettera(testo); if (x === null) senza++; g = s = x === v.giusta; }
      else if (testo) { const n = norm(testo); g = FRASI[t].some(f => n.includes(f)); s = STRETTA[t].some(f => n.includes(f)); }
      ok[m][v.id] = g; giuste += g; strette += s;
    }
    console.log(`${t} ${m}: ${(100 * giuste / V.length).toFixed(2)} (stretta ${(100 * strette / V.length).toFixed(2)})${t === 'counterfactual' ? ` senza lettera ${senza}` : ''}`);
  }
  let b = 0, c = 0; for (const v of V) { if (ok.Q38[v.id] && !ok.Q36[v.id]) b++; if (!ok.Q38[v.id] && ok.Q36[v.id]) c++; }
  console.log(`${t} Q38 contro Q36: solo Q38 ${b}, solo Q36 ${c}, p = ${mcnemar(b, c).toPrecision(3)}`);
}
