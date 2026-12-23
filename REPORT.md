# Void-mining skill (LLM only) against the embedding method it replaced

2026-12-23. Lab code, data, judgements and plan are all in this repository (raw model replies are kept offline; `runs/ledger.jsonl` lists every call). The plan was written before any arm ran, and every
later change is dated in its log (`PLAN.md`).

**Question:** is an LLM following the void-mining skill (a Claude Code skill; the tested text is `data/SKILL_snapshot_2026-12-23.md`) the same as, or better than, doing void mining
with embeddings?

**The embedding method** is Topological Void Analysis (TVA; Pan 2026, arXiv:2607.00005). The skill cites it as its source. It
pairs documents that are both close to the goal (C1), sit in a calibrated similarity band (C2) and share a sparse-vector token
(C3), and whose midpoint on the sphere has no nearby document (C4). The voids are then handed to an LLM to write ideas. The paper
reports no baseline of any kind and withholds its ranking formula and thresholds. Here it is rebuilt from the paper on the same
embedding model (BGE-M3, dense + sparse), and the withheld settings are tuned on development topics only (`lab/tva.py`,
`lab/tune.py`, tests in `tests/test_tva.py`).

## Results

**Short answer:** yes, for the question as asked. The skill-guided LLM beat the embedding method in both tests. In the main test the
lead is 27 points, and the skill was ahead on 20 of 21 topics. Two findings limit what that means:
- TVA's own choice of pairs did worse than random on-topic pairs, so beating TVA is a low bar.
- The skill did not beat the same model with the same corpus and a plain question ("name the 5 most valuable missing topics").

### Test B (main): ideas checked against real later papers

**Hit:** a paper from July to December 2026 does what the idea proposes, fully or partly, and no earlier paper already does it.
Each rate is the mean per candidate, averaged over topics. The 95% ranges come from resampling topics. Judge: Sonnet 5.6.

| Arm | Hit | 95% range | Void hit | Partly covered by own corpus | Already published (outside corpus) | Generation cost per hit |
|---|---|---|---|---|---|---|
| SKILL | **61.7%** | 55.6–68.1 | 28.2% | 57.2% | 2.5% | $0.14 |
| TVA | 35.4% | 28.5–42.1 | 2.2% | 94.7% | 3.8% | $0.28 |
| HYBRID | 49.3% | 42.8–55.6 | 14.5% | 76.6% | 5.0% | $0.23 |
| RANDOM | 51.7% | 42.6–60.9 | 7.8% | 90.4% | 0.9% | $0.18 |
| PLAIN | **78.2%** | 71.8–84.1 | 68.6% | 11.8% | 10.9% | $0.16 |
| CLOSED | 69.7% | 59.0–79.3 | 38.8% | 47.5% | 9.1% | $0.02 |

**Verdicts, by the rules fixed in advance.** Differences are paired, so a comparison uses only topics where both arms have data. Margin 5 points.

| Comparison | Difference (points) | 95% range | Topics | First arm ahead on | Verdict |
|---|---|---|---|---|---|
| **SKILL − TVA** (the question) | **+27.1** | +19.4 to +33.8 | 21 | 20 | **better** |
| SKILL − HYBRID | +13.2 | +5.2 to +21.4 | 21 | 14 | better |
| HYBRID − TVA | +13.9 | +6.8 to +20.5 | 21 | 16 | better |
| TVA − RANDOM | −17.3 | −25.1 to −9.5 | 21 | 3 | worse |
| SKILL − PLAIN | −16.5 | −25.5 to −7.7 | 22 | 4 | worse |
| SKILL − CLOSED | −8.0 | −17.0 to +1.6 | 22 | 7 | not settled |
| PLAIN − CLOSED | +8.4 | −2.5 to +20.3 | 22 | 12 | same or better |

**Checks**
- **Planted controls:** the judge found the source of 44 of 44 later-paper rewrites and 44 of 44 corpus rewrites. It matched 0 of 46 candidates from other fields.
- **Second judge:** Opus 5.6 re-judged 299 random candidates.
  - Agreement with Sonnet: hit 92% (kappa 0.83), void hit 93% (0.80), partly covered 94% (0.86), strong-only hit 98% (0.81).
  - Hit rates on that sample, Opus / Sonnet: TVA 27% / 29%, HYBRID 46% / 41%, RANDOM 59% / 66%, SKILL 67% / 70%, CLOSED 71% / 74%, PLAIN 73% / 78%.
  - The arm order is the same under both judges (`results/agree_test_opus300_sonnet.json`).
- **Later papers from August onward only:** SKILL − TVA = +26.6 (+18.7 to +33.5), better. Every other verdict is unchanged.
- **Strong matches only:** these are rare, 2 to 8% per arm, and secondary by the pilot rule.
  - SKILL − TVA = +3.5 (−0.1 to +7.1), same or better.
  - SKILL − PLAIN = −2.7 (−7.3 to +0.9), not settled.
  - HYBRID − TVA = +2.8 (+0.2 to +5.9), better.
- **Void hit** (a later match and no overlap of any kind with the corpus): SKILL − TVA = +27.2 (+20.9 to +33.3). SKILL − PLAIN = −40.4 (−48.6 to −32.0).
- **Already published:** SKILL − PLAIN = −8.4 (−12.7 to −4.8). The skill proposes fewer ideas that a pre-July paper had already done.
- **Rank-1 candidates only:** hit rates are SKILL 64%, TVA 33%, HYBRID 51%, RANDOM 59%, PLAIN 80%, CLOSED 57%.
- **Proposal length** (median words per arm) is 65 to 67 in every arm, so length does not explain the gaps.
  This check and the per-topic win counts in the verdict table were added after the results, for description only.

### Test A: which concept pairs will be combined next (no judge, done earlier)

These are AUCs within batches of 40 pairs. 0.5 is chance.

| Scorer | AUC |
|---|---|
| Opus, plain question | 0.614 (0.569–0.656) |
| shared-neighbour count | 0.592 |
| Opus with the skill | 0.590 (0.542–0.637, 40 batches) |
| TVA, tuned | 0.528 |
| cosine | 0.516 |
| trained classifier | 0.508 |
| TVA, untuned | 0.488 |
| Haiku with the skill | 0.485 |

The comparisons below are paired over the 40 batches the skill run completed:
- Skill − untuned TVA: +0.112 (+0.048 to +0.170)
- Skill − tuned TVA: +0.059 (+0.005 to +0.116)
- Skill − plain Opus: −0.016 (−0.046 to +0.017)

The same pattern holds: the skill beats the embedding scores, and Opus asked plainly does at least as well.

### What it means

1. **On the question asked, the skill wins.** The LLM picking its own pairs beats TVA by 27 points. It also beats HYBRID, where the same LLM writes
   from TVA's pairs while seeing the whole corpus, by 13 points. So the gain comes from the LLM choosing what to combine, not only from its writing.
2. **The embedding method is weak here.** TVA's voids led to ideas that later papers matched less often than ideas from random on-topic pairs,
   on 18 of 21 topics. This happened even though, on the development topics, tuning had made TVA's void midpoints fill with later papers more
   often than random pairs did (74% against 59%). Empty space in embedding space did not translate into ideas the field later took up.
3. **The skill adds nothing over a plain question on this measure.** The same model with the same corpus and a one-line question was ahead on
   18 of 22 topics. The closed-book arm, with no corpus at all, scored 70%. So the measure largely rewards foreseeing where a field goes next,
   and a plain question does that best.
4. **What the skill does buy:**
   - Fewer ideas that are already published: 2.5% against 10.9% for the plain question. Its vacancy check works.
   - Half TVA's cost per hit.
5. **Why the skill scores low on void hit:** its ideas are bridges between corpus papers, so most of them partly overlap a corpus paper (57%).
   Void hit rejects any overlap, which counts against every arm built on pairs. This is part of why the skill trails PLAIN there.
   It is not the whole reason, because PLAIN also leads on hit.

### Limits

- **Small corpora:** up to 140 abstracts, which fit in the model's context window. That favours the LLM arms.
  With thousands of documents an LLM cannot read everything and embeddings may earn their place. That case was not tested (Test C below).
- **Narrow setup:** one generator (Fable 5.2, effort medium), 22 test topics, arXiv abstracts only.
- **What a hit measures:** foresight, not value. A good idea that nobody writes up within six months scores as a miss.
  Strong matches were rare (about 5%), so the main measure also counts partial matches.
- **TVA is a rebuild.** It follows the paper, but the paper withholds its ranking and thresholds, so those were tuned here on 5 development topics.
  Another tuning could do better.
- **Missing cells:** safety stops in generation (drug discovery in every arm; fuzzing in TVA and HYBRID) and in judging
  (7 of 2,074 Sonnet calls in epidemics, federated learning and vector databases; 1 of 300 Opus calls). No stopped call was reworded.
- **Test A** embeds concept names, not documents.

### Test C, designed but not run: big corpora

Use the same topics and judge with 1,000 to 5,000 abstracts per corpus. TVA embeds them all. SKILL and PLAIN get what fits in context:
titles only, or a sample. HYBRID gets TVA's voids plus the sample. This would test whether embeddings help once the LLM cannot read everything.
It was left out to stay inside the budget. Its cost was not estimated.

### Cost

USD 327.30 of the 350 cap:
- Test B: 294.06 in all. Generation 177.68; judging 116.38 (Sonnet 91.14, Opus sample 24.52, control rewrites 0.72).
- Pilots and plumbing: 30.08.
- Test A: 3.15.

## How "right" was measured

Not by an LLM's opinion of an idea: LLM-rated novelty runs *against* matching real later papers (HindSight, arXiv:2603.15164,
rho = -0.29). The outcome is papers that already exist but that the generating model cannot have seen.

### Test A: which concept pairs will be combined next (no judge)
- The vocabulary has 10 arXiv fields with 160-250 concepts each. Sonnet picked them from frequent phrases and added aliases; it saw phrases only.
- Pairs are concepts that each appear in 2025-11..2026-10 abstracts but never together. Label: the two co-occur in an abstract from 2026-11-01..12-22.
  Opus 5.6's training data ends October 2026.
- In each batch of 40, 10 are positive and 30 negative. Negatives are matched on how common both concepts are, so popularity alone scores AUC 0.501.
  That gives 50 batches and 2,000 pairs.
- Scorers: Opus with the skill's Steps 2, 3 and 5; Opus with a plain question; Haiku with the skill. On the embedding side: the TVA score, untuned and
  tuned on an earlier split; cosine; a classifier trained on embedding features from an earlier split. Also a shared-neighbour count from the co-occurrence graph.
- Measure: AUC within each batch, with 95% ranges from resampling fields and batches (`lab/pairs_a.py`, `lab/score_a.py`).

### Test B: the whole job (main test)
- **Topics:** 23 test topics across 10 arXiv categories (software, security, retrieval, distributed systems, HCI, biology, statistics,
  economics, robotics), plus 5 development topics used only for tuning and the pilots.
- **Corpus:** up to 140 abstracts per topic, first submitted 2025-11..2026-06 and not revised after June. **Later papers:** 2026-07-01..12-22.
- **Generator:** Claude Fable 5.2 (training data ends June 2026), effort medium, no tools, no settings or memory. Every arm has the same goal
  sentence and returns exactly 5 candidates (topic + 40-70 word description).

| Arm | Who picks the pairs | Sees the corpus | Method text | Runs per topic |
|---|---|---|---|---|
| SKILL | the LLM | yes | full SKILL.md; reply must contain its inventory and at least 20 pairs with vacancy check | 4 |
| TVA | embeddings: 20 voids by C1-C4 and the tuned ranking | only the paired abstracts | SKILL.md Steps 4-5 | 4 |
| HYBRID | embeddings: the same 20 voids | yes | SKILL.md Steps 3-5 | 4 |
| RANDOM | 20 random on-topic pairs, each paper used as often as in TVA | only the paired abstracts | Steps 4-5 | 2 |
| PLAIN | nobody | yes | "name the 5 most valuable missing topics" | 2 |
| CLOSED | nobody | no, the goal sentence only | the same question | 2 |

- **Judging:** one blind call per candidate. The list holds the 8 nearest corpus papers, the 10 nearest earlier papers from the
  same categories ("field") and the 12 nearest later papers from those categories, shuffled with no dates or groups. It marks
  strong matches (same problem and same central approach: "already done") and partial matches.
  - Planted controls per topic: 2 rewrites of later papers and 2 of corpus papers, which must find their source, and 2 candidates from another field, which must match nothing.
  - Main judge: Sonnet 5.6. Opus 5.6 re-judges a random 300.
- **Primary outcome, "hit":** a later paper matches (strong or partial) and no corpus or field paper strongly matches. The pilot rule chose
  partial matches because strong ones were too rare (1.2%).
- **Secondary outcomes:**
  - "Void hit": a later match and no corpus match of any kind. This is the skill's own goal: real, and wholly absent from the material.
  - "Partly covered": any match in the arm's own corpus, i.e. a false void.
  - Strong-only hits, and hits counting only papers from August onward.
- **Verdict lines (fixed in advance):** d = SKILL − TVA in mean hit rate per candidate, averaged over topics, with a 95% range from resampling
  topics. The margin is the smaller of 5 points and a third of TVA's rate.
  - better: lower end > 0
  - worse: upper end < 0 (this takes precedence)
  - same or better: lower end > −margin
  - otherwise: not settled

## Follow-up: skill v1 against v2 (same evening)

The main test found that the plain question beat the skill, so an updated skill was written and compared head to head.
- **v2:** `data/SKILL_v2_2026-12-23.md`. It adds a direct pass ("the most valuable missing topics") before the pairs. Both sources go through
  the vacancy check, which now also asks whether a topic is already established elsewhere. Both kinds are ranked together, with at least two
  of each. Each idea is labelled "next step" or "bridge".
- **How it ran:** the same generator, corpora, prompt frame and Sonnet judge as v1. 4 runs on each of 22 topics, with the winner rule fixed in
  advance (PLAN log). One wording fix came after a plumbing call on a development topic and was logged before any test call.
- **Lost runs:** all 4 fuzzing runs were stopped by the safety filter, so the comparison covers 21 topics. 2 judge calls were also stopped.

| | v1 (current skill) | v2 | v2 − v1 (95% range) | Topics v2 ahead / behind |
|---|---|---|---|---|
| Hit | **61.7%** | 55.9% | −6.6 (−11.7 to −1.6): **worse** | 5 / 15 |
| Hit, papers from August only | 58.3% | 53.1% | −5.9 (−10.6 to −1.3): worse | 4 / 12 |
| Strong-only hit | 5.0% | 6.2% | +1.0 (−1.7 to +3.4): same or better | 7 / 3 |
| Void hit | 28.2% | 31.1% | +1.7 (−4.7 to +8.3) | 11 / 10 |
| Already published | 2.5% | 2.4% | −0.2 (−1.9 to +1.4) | |
| Generation cost per hit | $0.14 | $0.26 | | |

- **Winner by the fixed rule: v1.** v2's hits are not "better", and they are not a tie either, so its already-published rate is never weighed.
- **Why v2 lost:** inside the skill, the direct pass does not behave like the plain question.
  - v2's next-step ideas hit 58.7%, against 78.2% for the plain question. Its bridges hit 54.1%.
  - The vacancy check and the hostile-reviewer filter seem to push even direct ideas away from where the field is heading. Only 4.1% of next
    steps were already published, against 10.9% for the plain question.
  - The extra step also costs 66% more per run.
- **What changed in the skill:** as fixed in advance, v1 stays, and only its embedding rule is corrected
  (`data/SKILL_v1.1_2026-12-23.md`, one bullet in Rules).
  - This is the version published as `prompts/void-mining/SKILL.md`.
- **Practical reading:**
  - Ask plainly when you want the ideas most likely to be taken up next.
  - Use the skill when ideas that already exist are the bigger cost.
  - Bolting the plain question onto the skill gives you neither.
- **Cost of this step:** USD 80.07 (generation 59.75, judging 18.38, plumbing 1.94). The trial total is USD 407.37.

## Things that went wrong, and what was done

- **First pilot at the floor.** Opus 5.6 with 7 weeks of later papers gave 0 strong and 4 of 90 partial later matches. Test B moved to
  Fable 5.2 with a 6-month window and category-wide matching. This was decided on development topics before any test output (PLAN log 14:20).
- **Safety stops.** The safety classifier stopped some calls on security and biology content. None was reworded or retried. The cell is missing,
  and every comparison uses only topics where both arms have data.
  - Test A: the 10 skill-prompted Opus batches in cs.CR and q-bio.
  - Test B: drug discovery in every arm, including CLOSED, so the topic leaves all comparisons evenly. Fuzzing in all TVA and HYBRID runs.
- **Bugs found by the independent plan review and fixed before paid runs:** an unfenced-JSON parser bug (reproduced, tested); the random arm
  was not a fair null (now matched to TVA's paper reuse); "true hit" could be old news (field check added); a closed-book control was added.
- **Costs:** the command-line tool caches every prompt at twice the input price; judge calls now run uncached. Opus would have broken the cap
  as main judge, so Sonnet judges everything. The two agree on the pilot (kappa 0.80 on hit) and on the test sample (0.83).

## Files

`PLAN.md` (plan and dated log) · `lab/` (code) · `tests/` (42 tests) · `data/` (corpora and splits, Test A vocabulary and pairs, the skill texts) ·
`runs/ledger.jsonl` (every model call: cost, time, machine load, stops) · `results/` (candidates, judgements, analyses).

## Notes on the published copy

- The skill files here leave out a section specific to a private project harness. The lab removes that section before building any prompt (`lab/generate.py`), so the tested prompts are unchanged, but the sha256 values in `PLAN.md` refer to the full files.
- Not included, because they are large and can be rebuilt: the raw arXiv downloads (`lab/fetch_arxiv.py`, `lab/updated.py`), the BGE-M3 vectors (`lab/vec.py`, `lab/vec_all.py`) and the raw model replies.
- Names and local paths were removed from this report and from `PLAN.md`; nothing else in them was changed.
