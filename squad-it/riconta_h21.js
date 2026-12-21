// OS4IA-S02 H21 passo 7 - ricontata indipendente (Node). Stessa regola di conta_h21.py, scritta da capo. Uso: node riconta_h21.js <voci> <A> <B> <riepA> <riepB> <uscita> <etA> <etB>
const fs = require('fs');
const [,, vociP, aP, bP, rAP, rBP, outP, eA, eB] = process.argv;
const ART = new Set(['il', 'lo', 'la', 'i', 'gli', 'le', 'l', 'un', 'uno', 'una']);
const ASCII_P = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~';
function norm(s) {
  let t = s.toLowerCase().replace(/['’]/g, ' ');
  let o = '';
  for (const ch of t) { if (!ASCII_P.includes(ch) && !/\p{P}/u.test(ch)) o += ch; }
  return o.split(/\s+/).filter(w => w && !ART.has(w)).join(' ');
}
function f1(p, g) {
  const pt = p.split(' ').filter(Boolean), gt = g.split(' ').filter(Boolean);
  if (!pt.length || !gt.length) return (pt.length === gt.length) ? 1 : 0;
  const cp = {}, cg = {}; pt.forEach(w => cp[w] = (cp[w] || 0) + 1); gt.forEach(w => cg[w] = (cg[w] || 0) + 1);
  let n = 0; for (const w in cp) if (cg[w]) n += Math.min(cp[w], cg[w]);
  if (!n) return 0; const pr = n / pt.length, rc = n / gt.length; return 2 * pr * rc / (pr + rc);
}
function inCtx(p, c) {
  if (!p.length) return true;
  for (let i = 0; i + p.length <= c.length; i++) { let ok = true; for (let k = 0; k < p.length; k++) if (c[i + k] !== p[k]) { ok = false; break; } if (ok) return true; }
  return false;
}
function mcnemar(b, c) {
  const n = b + c; if (!n) return 1; const k = Math.min(b, c);
  let comb = 1n, s = 0n; const N = BigInt(n);
  for (let i = 0; i <= k; i++) { if (i > 0) comb = comb * (N - BigInt(i) + 1n) / BigInt(i); s += comb; }
  const p = Number(2n * s * 10n ** 18n / (1n << N)) / 1e18; return Math.min(1, p);
}
const righe = f => fs.readFileSync(f, 'utf8').split('\n').filter(l => l.trim()).map(l => JSON.parse(l));
const voci = new Map(righe(vociP).map(v => [v.id, v]));
function carica(f) { const m = new Map(); for (const x of righe(f)) { if (!m.has(x.id) || !x.errore) m.set(x.id, x); } return m; }
function valuta(ris) {
  const o = new Map();
  for (const [id, v] of voci) {
    const x = ris.get(id); if (!x || x.errore) { o.set(id, null); continue; }
    const p = norm(x.content || ''), g = v.risposte.map(norm), cx = norm(v.contesto).split(' ').filter(Boolean);
    o.set(id, { em: g.includes(p) ? 1 : 0, f1: Math.max(...g.map(q => f1(p, q))), vuota: p === '' ? 1 : 0, fuori: (p !== '' && !inCtx(p.split(' ').filter(Boolean), cx)) ? 1 : 0 });
  }
  return o;
}
const A = valuta(carica(aP)), B = valuta(carica(bP));
const rA = JSON.parse(fs.readFileSync(rAP, 'utf8')), rB = JSON.parse(fs.readFileSync(rBP, 'utf8'));
const r2 = x => Math.round(x * 100) / 100;
function riass(V, r) {
  const ok = [...V.values()].filter(x => x); const n = ok.length; const sum = k => ok.reduce((s, x) => s + x[k], 0);
  return { voci_valutate: n, senza_risposta: V.size - n, EM: r2(100 * sum('em') / n), F1: r2(100 * sum('f1') / n), risposte_vuote: sum('vuota'), fuori_dal_contesto: sum('fuori') };
}
const sA = riass(A, rA), sB = riass(B, rB);
const ids = [...voci.keys()].filter(i => A.get(i) && B.get(i));
const b = ids.filter(i => A.get(i).em === 1 && B.get(i).em === 0).length, c = ids.filter(i => A.get(i).em === 0 && B.get(i).em === 1).length;
const both = ids.filter(i => A.get(i).em && B.get(i).em).length, neither = ids.filter(i => !A.get(i).em && !B.get(i).em).length;
const p = mcnemar(b, c), diff = r2(sA.EM - sB.EM);
const verdetto = (diff >= 3 && p < 0.05) ? 'meglio' : (diff <= -3 && p < 0.05) ? 'peggio' : 'pari';
const res = { [eA]: sA, [eB]: sB, appaiato: { voci_in_comune: ids.length, ['giuste_solo_' + eA]: b, ['giuste_solo_' + eB]: c, giuste_entrambi: both, sbagliate_entrambi: neither, p_McNemar_esatto_bilaterale: p },
  differenza_EM_punti: diff, differenza_F1_punti: r2(sA.F1 - sB.F1), verdetto_BR_5: verdetto };
fs.writeFileSync(outP, JSON.stringify(res, null, 1));
console.log(JSON.stringify(res));
