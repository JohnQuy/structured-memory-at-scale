/**
 * Where similarity search breaks as a tenant grows, and typed graph memory does not.
 *
 *   S1  Cross-system join ("does any other business with the same owner have a 90-day-late loan?")
 *       Three silos: ownership records, loan openings, loan status updates. Graph (3 key hops) vs
 *       single-shot vector RAG vs iterative (agentic, per-hop) vector RAG, 50 → 3,000 businesses.
 *   S2  Evidence grounding for agent reports: a figure check that accepts any number found in a
 *       flat tenant-wide evidence bag vs one scoped to the cited entities' 1-hop subgraph.
 *
 * Readers are perfect (anything retrieved is interpreted correctly), which favours the text baselines.
 * Usage: npx tsx src/run.ts [--seeds 5]   →  results/s1.json, results/s2.json
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const OUT = join(ROOT, 'results');
mkdirSync(OUT, { recursive: true });
const ai = process.argv.indexOf('--seeds');
const SEEDS = [11, 23, 37, 41, 53, 67, 79, 83, 97, 101].slice(0, ai >= 0 ? Number(process.argv[ai + 1]) : 5);

class Rng {
  private s: number;
  constructor(seed: number) { this.s = seed >>> 0; }
  next(): number {
    this.s = (this.s + 0x6d2b79f5) >>> 0;
    let t = this.s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  int(min: number, max: number): number { return min + Math.floor(this.next() * (max - min + 1)); }
  chance(p: number): boolean { return this.next() < p; }
}
const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
const r2 = (x: number) => Math.round(x * 100) / 100;
const tokens = (s: string) => Math.ceil(s.length / 4);

/** Hashed bag-of-words embedding (stand-in for a sentence embedder) + cosine. */
const DIM = 256;
function embed(text: string): number[] {
  const v = new Array<number>(DIM).fill(0);
  for (const w of text.toLowerCase().match(/[a-z0-9]+/g) ?? []) {
    if (w.length < 3) continue;
    let h = 2166136261;
    for (let i = 0; i < w.length; i += 1) h = Math.imul(h ^ w.charCodeAt(i), 16777619);
    v[Math.abs(h) % DIM] = (v[Math.abs(h) % DIM] ?? 0) + 1;
  }
  return v;
}
function cosine(a: number[], b: number[]): number {
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i += 1) { const x = a[i] ?? 0, y = b[i] ?? 0; d += x * y; na += x * x; nb += y * y; }
  return na && nb ? d / Math.sqrt(na * nb) : 0;
}

/** Minimal typed graph store: nodes by key with typed adjacency (what a graph DB gives you). */
class Graph {
  private nodes = new Map<string, Record<string, unknown>>();
  upsert(key: string, props: Record<string, unknown>) { this.nodes.set(key, { ...(this.nodes.get(key) ?? {}), ...props }); }
  get(keys: string[]): Array<{ key: string } & Record<string, unknown>> {
    return keys.filter((k) => this.nodes.has(k)).map((k) => ({ ...(this.nodes.get(k) ?? {}), key: k }));
  }
}

// ─── S1: cross-system join ──────────────────────────────────────────────────
const SECTORS = ['bakery', 'logistics', 'dental', 'printing', 'catering', 'joinery', 'florist', 'garage'];
const STREETS = ['harrow', 'lantern', 'mill', 'quay', 'abbey', 'station', 'market', 'canal', 'orchard', 'bridge'];
const STATUS = ['current', 'late-30', 'late-90'] as const;
const pad = (p: string, i: number) => `${p}${String(i).padStart(5, '0')}`;

function genWorld(rng: Rng, nBiz: number) {
  const nOwn = Math.max(4, Math.round(nBiz * 0.6));
  const name = Array.from({ length: nBiz }, () => `${STREETS[rng.int(0, 9)]} ${STREETS[rng.int(0, 9)]} ${SECTORS[rng.int(0, 7)]}`);
  const owners = new Map<number, number[]>();
  const owns = new Map<number, number[]>();
  const records: Array<{ t: number; text: string }> = [];
  let t = 0;
  for (let o = 0; o < nOwn; o += 1) {
    const k = rng.chance(0.55) ? 1 : rng.chance(0.6) ? 2 : 3;
    const set = new Set<number>();
    while (set.size < k) set.add(rng.int(0, nBiz - 1));
    owns.set(o, [...set]);
    for (const b of set) {
      owners.set(b, [...(owners.get(b) ?? []), o]);
      records.push({ t: t++, text: `[t=${t}] Ownership system: owner ${pad('own', o)} holds ${rng.int(10, 100)} percent of business ${pad('biz', b)} (${name[b]}).` });
    }
  }
  const loansOf = new Map<number, number[]>();
  const loanBiz: number[] = [];
  const status: number[] = [];
  for (let b = 0; b < nBiz; b += 1) {
    for (let i = rng.int(0, 2); i > 0; i -= 1) {
      const l = status.length;
      loansOf.set(b, [...(loansOf.get(b) ?? []), l]);
      loanBiz.push(b);
      status.push(0);
      records.push({ t: t++, text: `[t=${t}] Loan system: loan ${pad('lon', l)} opened for business ${pad('biz', b)} status current.` });
    }
  }
  const updates: Array<{ loan: number; s: number }> = [];
  for (let i = 0; i < status.length * 4; i += 1) {
    const loan = rng.int(0, status.length - 1);
    const s = rng.chance(0.75) ? (rng.chance(0.6) ? 0 : 1) : 2;
    status[loan] = s;
    updates.push({ loan, s });
    records.push({ t: t++, text: `[t=${t}] Loan system: loan ${pad('lon', loan)} for business ${pad('biz', loanBiz[loan] ?? 0)} status is now ${STATUS[s]}.` });
  }
  return { name, owners, owns, loansOf, status, updates, records };
}
type W = ReturnType<typeof genWorld>;

function truth(w: W, b: number): string {
  const out = new Set<number>();
  for (const o of w.owners.get(b) ?? []) for (const b2 of w.owns.get(o) ?? []) if (b2 !== b && (w.loansOf.get(b2) ?? []).some((l) => w.status[l] === 2)) out.add(b2);
  return [...out].sort((x, y) => x - y).join(',');
}

function readText(b: number, lines: string[]): string {
  const owners = new Map<number, Set<number>>();
  const loanBiz = new Map<number, number>();
  const st = new Map<number, { t: number; s: string }>();
  for (const line of lines) {
    const t = Number(/\[t=(\d+)\]/.exec(line)?.[1] ?? 0);
    let m: RegExpExecArray | null;
    if ((m = /owner own(\d+) holds \d+ percent of business biz(\d+)/.exec(line))) {
      const bb = Number(m[2]);
      owners.set(bb, (owners.get(bb) ?? new Set()).add(Number(m[1])));
    } else if ((m = /loan lon(\d+) (?:opened for|for) business biz(\d+) (?:status is now |status )(\S+?)\.?$/.exec(line))) {
      const l = Number(m[1]);
      loanBiz.set(l, Number(m[2]));
      const p = st.get(l);
      if (!p || p.t <= t) st.set(l, { t, s: m[3] ?? '' });
    }
  }
  const mine = owners.get(b) ?? new Set<number>();
  const related = new Set<number>();
  for (const [bb, os] of owners) if (bb !== b && [...os].some((o) => mine.has(o))) related.add(bb);
  const out = new Set<number>();
  for (const [l, bb] of loanBiz) if (related.has(bb) && st.get(l)?.s === 'late-90') out.add(bb);
  return [...out].sort((x, y) => x - y).join(',');
}

function s1() {
  const rows: Array<Record<string, unknown>> = [];
  for (const nBiz of [50, 200, 1000, 3000]) {
    const acc: Record<string, number[]> = {}, tok: Record<string, number[]> = {}, calls: Record<string, number[]> = {};
    const push = (k: string, ok: boolean, t: number, c: number) => { (acc[k] ??= []).push(ok ? 1 : 0); (tok[k] ??= []).push(t); (calls[k] ??= []).push(c); };
    for (const seed of SEEDS) {
      const w = genWorld(new Rng(seed * 7919 + nBiz), nBiz);
      const tmax = w.records.length;
      const index = w.records.map((r) => ({ ...r, vec: embed(r.text) }));
      const retrieve = (q: string, k: number, lambda: number) => {
        const qv = embed(q);
        return index.map((r) => ({ r, s: cosine(qv, r.vec) + lambda * (r.t / tmax) })).sort((a, b) => b.s - a.s).slice(0, k).map((x) => x.r.text);
      };
      const g = new Graph();
      for (let b = 0; b < nBiz; b += 1) g.upsert(`BIZ:${b}`, { owners: (w.owners.get(b) ?? []).map((o) => `OWN:${o}`), loans: (w.loansOf.get(b) ?? []).map((l) => `LOAN:${l}`) });
      for (const [o, bs] of w.owns) g.upsert(`OWN:${o}`, { owns: bs.map((b) => `BIZ:${b}`) });
      for (let l = 0; l < w.status.length; l += 1) g.upsert(`LOAN:${l}`, { status: 'current' });
      for (const u of w.updates) g.upsert(`LOAN:${u.loan}`, { status: STATUS[u.s] });

      const qrng = new Rng(seed * 131 + nBiz);
      // Applicants whose owners own other businesses (the case cross-system checks exist for),
      // restricted to ones where a related-party risk actually exists, so "none" is never a free win.
      const cands = [...w.owners.keys()].filter((b) => truth(w, b) !== '');
      for (let i = 0; i < 30 && cands.length; i += 1) {
        const b = cands[qrng.int(0, cands.length - 1)] ?? 0;
        const gt = truth(w, b);
        const [bn] = g.get([`BIZ:${b}`]);
        const os = g.get((bn?.owners as string[]) ?? []);
        const others = [...new Set(os.flatMap((o) => (o.owns as string[]) ?? []))].filter((k) => k !== `BIZ:${b}`);
        const ob = g.get(others);
        const loans = g.get(ob.flatMap((x) => (x.loans as string[]) ?? []));
        const late = new Set(loans.filter((l) => l.status === 'late-90').map((l) => l.key));
        const ans = ob.filter((x) => ((x.loans as string[]) ?? []).some((l) => late.has(l))).map((x) => Number(x.key.slice(4))).sort((p, q) => p - q).join(',');
        push('Typed graph (3 key hops)', ans === gt, tokens(JSON.stringify({ owners: os.map((o) => o.key), related: ob.map((x) => x.key), late: [...late] })), 4);
        for (const k of [8, 32]) {
          const lines = retrieve(`Which other businesses owned by the owners of business ${pad('biz', b)} have a loan that is late-90?`, k, 0.3);
          push(`Vector RAG, single shot (top-${k})`, readText(b, lines) === gt, lines.reduce((s, x) => s + tokens(x), 0), 1);
        }
        const ctx = new Set<string>();
        let n = 0;
        const step = (q: string) => { n += 1; for (const l of retrieve(q, 8, 0.05)) ctx.add(l); };
        step(`owner holds percent of business ${pad('biz', b)}`);
        const ownersFound = new Set([...ctx].map((l) => new RegExp(`owner own(\\d+) holds \\d+ percent of business ${pad('biz', b)}`).exec(l)?.[1]).filter(Boolean));
        for (const o of ownersFound) step(`owner own${o} holds percent of business`);
        const bizFound = new Set([...ctx].map((l) => /business biz(\d+)/.exec(l)?.[1]).filter((x) => x && Number(x) !== b));
        for (const bb of bizFound) step(`loan for business biz${bb} status is now late-90`);
        push('Iterative agentic RAG (per hop, top-8)', readText(b, [...ctx]) === gt, [...ctx].reduce((s, x) => s + tokens(x), 0), n);
      }
    }
    for (const k of Object.keys(acc)) rows.push({ businesses: nBiz, system: k, accuracy: r2(mean(acc[k] ?? [])), contextTokens: Math.round(mean(tok[k] ?? [])), retrievalCalls: r2(mean(calls[k] ?? [])) });
  }
  return rows;
}

// ─── S2: evidence grounding ─────────────────────────────────────────────────
/** Extracts `[cite: KEY]` keys and £ / % / x / days figures, and checks each against allowlists. */
function checkReport(text: string, allowedKeys: Set<string>, allowedNumbers: Set<number>): boolean {
  const cites = [...text.matchAll(/\[cite:\s*([^\]]+)\]/g)].map((m) => (m[1] ?? '').trim());
  if (!cites.length || cites.some((k) => !allowedKeys.has(k))) return false;
  const nums: number[] = [];
  for (const m of text.matchAll(/£([\d,]+(?:\.\d+)?)/g)) nums.push(Number((m[1] ?? '').replace(/,/g, '')));
  for (const m of text.matchAll(/(\d+(?:\.\d+)?)%/g)) nums.push(Number(m[1]));
  for (const m of text.matchAll(/(\d+(?:\.\d+)?)x\b/g)) nums.push(Number(m[1]));
  for (const m of text.matchAll(/(\d+) days\b/g)) nums.push(Number(m[1]));
  return nums.every((n) => allowedNumbers.has(n));
}

function s2() {
  const rows: Array<Record<string, unknown>> = [];
  for (const M of [5, 50, 500, 5000]) {
    type Tally = Record<'invented' | 'misattributed' | 'clean', [number, number]>;
    const c: { flat: Tally; scoped: Tally } = { flat: { invented: [0, 0], misattributed: [0, 0], clean: [0, 0] }, scoped: { invented: [0, 0], misattributed: [0, 0], clean: [0, 0] } };
    for (const seed of SEEDS) {
      const rng = new Rng(seed * 4099 + M);
      const ent = Array.from({ length: M }, (_, i) => ({ key: `BIZ:${i}`, exposure: rng.int(10, 5000) * 10, util: rng.int(1, 99), dpd: rng.int(0, 120), dscr: rng.int(5, 30) / 10 }));
      const nums = (e: (typeof ent)[number]) => [e.exposure, e.util, e.dpd, e.dscr];
      const flatNums = new Set(ent.flatMap(nums));
      const keys = new Set(ent.map((e) => e.key));
      for (let i = 0; i < 400; i += 1) {
        const ix = rng.int(0, M - 1);
        const e = ent[ix]!;
        const nb = ent[(ix + 1) % M]!;
        const kind = (['clean', 'invented', 'misattributed'] as const)[i % 3]!;
        const field = (['exposure', 'util', 'dpd', 'dscr'] as const)[rng.int(0, 3)]!;
        const v = { ...e };
        if (kind === 'invented') {
          const fresh = { exposure: rng.int(10, 5000) * 10, util: rng.int(1, 99), dpd: rng.int(0, 120), dscr: rng.int(5, 30) / 10 }[field];
          if (fresh === e[field]) continue;
          v[field] = fresh;
        } else if (kind === 'misattributed') {
          const other = ent[rng.int(0, M - 1)]!;
          if (other === e || other === nb || other[field] === e[field]) continue;
          v[field] = other[field];
        }
        const text = `Decline recommended for ${e.key} [cite: ${e.key}] (peer ${nb.key} [cite: ${nb.key}]): exposure £${v.exposure.toLocaleString('en-GB')}, ${v.util}% utilisation, ${v.dpd} days past due, DSCR ${v.dscr.toFixed(1)}x.`;
        const flatOk = checkReport(text, keys, flatNums);
        const scopedOk = checkReport(text, new Set([e.key, nb.key]), new Set([...nums(e), ...nums(nb)]));
        // "caught" = rejected; for clean reports a rejection is a false alarm.
        c.flat[kind][0] += flatOk ? 0 : 1; c.flat[kind][1] += 1;
        c.scoped[kind][0] += scopedOk ? 0 : 1; c.scoped[kind][1] += 1;
      }
    }
    const rate = (x: [number, number]) => r2(x[0] / Math.max(1, x[1]));
    rows.push({
      tenantEntities: M,
      flatCatchInvented: rate(c.flat.invented), flatCatchMisattributed: rate(c.flat.misattributed), flatFalseAlarm: rate(c.flat.clean),
      scopedCatchInvented: rate(c.scoped.invented), scopedCatchMisattributed: rate(c.scoped.misattributed), scopedFalseAlarm: rate(c.scoped.clean),
    });
  }
  return rows;
}

const t0 = Date.now();
const r1 = s1();
console.log('S1 cross-system join (accuracy on questions where a related-party risk exists)');
console.table(r1);
writeFileSync(join(OUT, 's1.json'), JSON.stringify({ seeds: SEEDS, rows: r1 }, null, 2));
const rs2 = s2();
console.log('S2 evidence grounding: share of bad reports caught (and clean reports wrongly rejected)');
console.table(rs2);
writeFileSync(join(OUT, 's2.json'), JSON.stringify({ seeds: SEEDS, rows: rs2 }, null, 2));
console.log(`done in ${Math.round((Date.now() - t0) / 1000)}s → results/`);
