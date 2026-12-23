---
name: void-mining
description: Structured discovery of missing topics, blind spots, and non-obvious opportunities in any body of knowledge — a conversation, a document set, a project corpus, a research field, or a product's coverage. Use this skill whenever the user asks what's missing, uncovered, or unexplored; asks for gap analysis, blind-spot detection, whitespace analysis, coverage audit, or "void mining"; asks what topics hide between the things already discussed; or wants innovation candidates from an existing corpus. Trigger even if they phrase it casually ("what are we not seeing here?", "what did we forget?", "mine the voids", "run the void thing on this").
---

# Void Mining (LLM-only Topological Void Analysis)

Adaptation of Topological Void Analysis (TVA, Pan 2026, arXiv:2607.00005) that runs
without embeddings: the LLM performs pair enumeration, marginality filtering, vacancy
checking, and verbalization directly. The geometric insight this preserves: valuable
missing topics live BETWEEN pairs of covered concepts that are related-but-not-obviously
-connected, in regions nothing currently occupies. The LLM does not extract knowledge
from empty space — voids only *trigger* recombination of parametric knowledge. Never
claim otherwise in output.

## Procedure

**Step 0 — Anchor.** State the target: whose value, for what goal (the v_target).
One sentence, written before mining. Every candidate is later scored against it.

**Step 1 — Inventory.** List 10–30 distinct concepts actually present in the corpus
(conversation, docs, project files). Concrete nouns/claims/methods, not themes.
If the corpus is files, read them first. If inventory < 8 concepts, tell the user
the corpus is too thin for pair mining and do a plain gap review instead.

**Step 2 — Pair enumeration in the marginality band.** Form candidate pairs that are:
- both cohesive with the anchor (C1),
- neither obviously connected (already linked in the corpus) nor unrelated (no
  conceivable bridge) (C2),
- sharing at least one bridging element — a common term, mechanism, constraint,
  or stakeholder (C3).
Deliberately include cross-category pairs (method × business, risk × artifact,
two different subprojects); these outperform same-category pairs.

**Step 3 — Vacancy check (C4).** For each pair, ask: is the midpoint topic already
present in the corpus, even under another name? If yes → pseudo-void, discard.
This check is mandatory; skipping it is the main failure mode.

**Step 4 — Verbalize.** For surviving pairs, name the topic that lives between them:
what it is, why it follows from the pair, what acting on it looks like.

**Step 5 — Adversarial self-filter.** Review each candidate as a hostile reviewer:
(a) genuinely absent from corpus? (b) grounded — could a domain expert act on it,
or is it plausible-sounding fluff? (c) anchored — does it serve the Step-0 goal?
Expect to kill most candidates. In verifiable domains, high survival rates signal
weak filtering, not a rich corpus. Cap output at ~5, ranked by value to the anchor.

## Output format

For each surviving candidate:
**N. <Topic name>** (bridges: <concept A> × <concept B>) — what it is, why it's a
void, what it's worth to the anchor. One paragraph each. Rank by value, not by
cleverness.

End every report with an honesty block, ~3 sentences:
- These came from parametric knowledge triggered by pair structure, not from geometry
  or the corpus itself — unverifiable-domain candidates are unfiltered speculation.
- Self-review inflates hit rates; treat verdicts as candidates for the user's
  judgment, not conclusions.
- If the domain permits, name a concrete verification for the top candidate
  (an experiment, a backtest, a source to check).

## Rules

- Never present a candidate as "knowledge extracted from the void"; the void selects
  the search region, the model supplies the content.
- Never pad to 5 candidates; 2 strong beats 5 mixed.
- If the user has run this before on the same corpus, do not resurface prior
  candidates — mine pairs not previously enumerated, and say so.
- If the corpus is a set of project docs with a backlog or open-problems register,
  offer to format surviving candidates as register entries (ID, description,
  why-missed, proposed owner/next step).
- Do not build an embedding pipeline for a corpus that fits in context. In a
  2026-12-23 trial on such corpora (med/research/void_mining_vs_embeddings_2026-12-23),
  a TVA-style pipeline chose worse pairs than this skill did, and worse than random
  pairs. For a corpus too large to read whole, embeddings may help pick what to read;
  that is untested.
