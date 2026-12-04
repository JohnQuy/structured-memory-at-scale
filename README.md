# Structured memory at scale: where similarity search breaks

**Agent memory is usually built on similarity search: embed everything, retrieve the top-k.** That works for "what did the user say about X?" It breaks, quietly and in proportion to how much the agent knows, for two kinds of question long-running business agents must answer:

1. **Cross-system joins.** *Does any other business owned by this applicant's owners have a 90-day-late loan?* The answer lives in three separate systems, and nothing in the question resembles it.
2. **Grounding checks.** *Is every figure in this report backed by the evidence it cites?*

A typed graph (entities, typed relationships and their current state) answers both exactly, at any scale, using about 25 tokens of context.

## S1: Cross-system joins

![Cross-system join accuracy](figures/fig1-cross-system-join.svg)

Three silos (ownership records, loan openings, loan status updates) are modelled on the loan-demo pattern from `zach-blumenfeld/graph-memory-system-one-demo`. Questions are asked only where a related-party risk actually exists, so answering "none" never scores. Readers are perfect.

| Businesses | Typed graph (3 key hops) | Agentic RAG (one search per hop) | Single-shot RAG (top-32) |
| ---: | ---: | ---: | ---: |
| 50 | **100%** · 21 tokens | 83% · 957 tokens · 11 calls | 0% |
| 200 | **100%** · 23 tokens | 65% · 1,639 tokens · 13 calls | 0% |
| 1,000 | **100%** · 23 tokens | 24% · 2,026 tokens · 15 calls | 0% |
| 3,000 | **100%** · 25 tokens | 0% · 1,503 tokens · 11 calls | 0% |

- **Single-shot retrieval never finds the related business,** because the question does not mention it.
- **Agentic, multi-hop retrieval works on small tenants but collapses as the tenant grows.** Each hop's top-k fills with status updates and with other owners' records.
- **The graph's cost and accuracy do not depend on tenant size.**

## S2: Grounding checks

![Grounding check catch rate](figures/fig2-grounding-check.svg)

A common anti-hallucination gate checks that every figure in an agent's report appears in the evidence. When "the evidence" is one flat bag of numbers for the whole tenant, the gate decays as the tenant grows, because almost any plausible number exists *somewhere*.

| Entities in tenant | Flat bag: invented figure caught | Flat bag: real figure from the wrong entity caught | Graph-scoped (cited entities + 1 hop): either caught | False alarms on clean reports |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 92% | 0% | 97–98% | 0 / 0 |
| 50 | 49% | 0% | 98% | 0 / 0 |
| 500 | 23% | 0% | 97% | 0 / 0 |
| 5,000 | **9%** | **0%** | **97–98%** | 0 / 0 |

This check uses exact matching. Production checks that allow numeric tolerances decay faster; in our own system's linter the flat-bag catch rate fell to about 1% at 5,000 entities. The fix is a graph query: take the allowed numbers from the cited entities and their 1-hop neighbours only.

## What this does and does not show

- **Supported:**
  - For questions that need joins or scoped evidence, typed structure is not just cheaper, it is the difference between right and wrong. The gap widens with scale.
  - A relational database with the same schema would answer S1 equally well. The claim is "typed, relational memory", not "any graph database". A graph adds schema-flexible typed edges and bounded variable-depth walks.
- **Limits:**
  - The data is synthetic.
  - The embedder is a hashed bag-of-words, not a neural model. A neural embedder improves fuzzy matching but not the missing-link and top-k crowding failures shown here.
  - Readers are perfect.

## Run it

```bash
npm install
```
```bash
npm start
```
```bash
npm run figures
```

`npm start` takes about 20 seconds.
