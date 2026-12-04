/** Renders figures/*.svg from results/. Run after src/run.ts. */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { C, lineChart } from './svgchart.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
mkdirSync(join(ROOT, 'figures'), { recursive: true });
const s1 = JSON.parse(readFileSync(join(ROOT, 'results/s1.json'), 'utf8')).rows as Array<{ businesses: number; system: string; accuracy: number }>;
const pts = (sys: string) => s1.filter((r) => r.system === sys).map((r) => [r.businesses, r.accuracy * 100] as [number, number]);
writeFileSync(join(ROOT, 'figures/fig1-cross-system-join.svg'), lineChart({
  title: 'Cross-system questions: similarity search collapses as the tenant grows',
  subtitle: '"Does another business with the same owner have a 90-day-late loan?" Three siloed systems, 5 seeds.',
  xLabel: 'Businesses in the tenant (log scale)', yLabel: 'Correct answers (%)', logX: true,
  xMin: 50, xMax: 3000, yMin: 0, yMax: 100, xTicks: [50, 200, 1000, 3000], yTicks: [0, 25, 50, 75, 100],
  series: [
    { name: 'Typed graph, 3 key hops|~25 tokens of context', color: C.s1, points: pts('Typed graph (3 key hops)') },
    { name: 'Agentic RAG, one search per hop|~1.5–2k tokens, 10–15 calls', color: C.s2, points: pts('Iterative agentic RAG (per hop, top-8)') },
    { name: 'Single-shot RAG (top-32)|never finds the related business', color: C.s3, points: pts('Vector RAG, single shot (top-32)') },
  ],
}));
const s2 = JSON.parse(readFileSync(join(ROOT, 'results/s2.json'), 'utf8')).rows as Array<Record<string, number>>;
const p2 = (k: string) => s2.map((r) => [r.tenantEntities ?? 0, (r[k] ?? 0) * 100] as [number, number]);
writeFileSync(join(ROOT, 'figures/fig2-grounding-check.svg'), lineChart({
  title: 'A flat "is this number in our data?" check stops catching made-up figures',
  subtitle: 'Agent reports with one invented or misattributed figure. Neither check rejected any clean report.',
  xLabel: 'Entities in the tenant (log scale)', yLabel: 'Bad reports caught (%)', logX: true,
  xMin: 5, xMax: 5000, yMin: 0, yMax: 100, xTicks: [5, 50, 500, 5000], yTicks: [0, 25, 50, 75, 100],
  series: [
    { name: 'Evidence scoped to cited entities|invented figures (misattributed: same)', color: C.s1, points: p2('scopedCatchInvented') },
    { name: 'Flat tenant-wide bag|invented figures', color: C.s2, points: p2('flatCatchInvented') },
    { name: 'Flat tenant-wide bag|misattributed figures (never caught)', color: C.s3, points: p2('flatCatchMisattributed') },
  ],
}));
console.log('wrote figures/fig1-cross-system-join.svg, figures/fig2-grounding-check.svg');
