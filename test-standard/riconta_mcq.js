// OS4IA-S02 H16 — riconteggio indipendente delle domande a scelta multipla (Node, scritto da capo, non usa h16_lettere.py).
// Regole del BR H16 §6. Uso: node riconta_mcq.js <esiti> <voci>
const fs = require('fs'), path = require('path');
const [esiti, voci, ...altri] = process.argv.slice(2);
const MOD = ['Q36', 'Q38', ...altri];
const L = 'ABCDEFGHIJ';
function lettera(t) {
  if (!t) return null;
  t = t.replace(/<think>[\s\S]*?(<\/think>|$)/g, '');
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
for (const t of ['mmlupro', 'supergpqa']) {
  const V = fs.readFileSync(path.join(voci, t + '.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);
  const giusta = {};
  for (const m of MOD) {
    const R = leggi(path.join(esiti, m, t + '.jsonl'));
    giusta[m] = {}; let ok = 0, senza = 0;
    for (const v of V) {
      const r = R[v.id]; const x = r && !r.errore ? lettera(r.content || '') : null;
      const valida = x !== null && L.indexOf(x) < v.n_opzioni;
      if (!valida) senza++;
      giusta[m][v.id] = valida && x === v.giusta; if (giusta[m][v.id]) ok++;
    }
    console.log(`${t} ${m}: giuste ${ok}/${V.length} = ${(100 * ok / V.length).toFixed(2)}%, senza risposta ${senza}`);
  }
  for (const m of MOD.slice(1)) {
    let b = 0, c = 0; for (const v of V) { if (giusta[m][v.id] && !giusta.Q36[v.id]) b++; if (giusta.Q36[v.id] && !giusta[m][v.id]) c++; }
    console.log(`${t} appaiato ${m}: solo ${m} ${b}, solo Q36 ${c}, differenza ${(100 * (b - c) / V.length).toFixed(2)} punti, p = ${mcnemar(b, c).toPrecision(3)}`);
  }
}
