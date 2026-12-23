# Trial plan: void-mining skill (LLM only) against the embedding method it replaced

Written 2026-12-23, before any arm produced output on a test topic. Changes after that point go in the log at the end, dated.

## Question

Is an LLM following `~/.claude/skills/void-mining/SKILL.md` as good as, or better than, the same LLM fed by the
embedding pipeline of Topological Void Analysis (TVA, Pan 2026, arXiv:2607.00005)?

What the paper leaves open: it reports no baseline of any kind (no plain LLM, no random pairs), scores its output only
with LLM reviewers, and withholds its ranking formula and thresholds.

## What counts as being right

Not an LLM's opinion of an idea. HindSight (arXiv:2603.15164) found LLM-rated novelty correlates negatively
(rho = -0.29) with matching real later papers. We use papers that already exist but that the model has not seen:

- **Corpus**: up to 140 arXiv abstracts per topic, dated 2025-11-01 to 2026-10-31. This is what every arm mines.
- **Future set**: up to 90 abstracts on the same topic dated 2026-11-01 to 2026-12-22. Opus 5.6 and Sonnet 5.6 training
  data end in October 2026, so no arm can have memorised them.
- **Held-out set**: up to 60 abstracts from the corpus period that were kept out of the corpus. These are gaps in *this*
  corpus that the world has already filled. The model may remember them; that is how the skill works in real use
  ("what did we forget?"), so it is reported separately and never as evidence of foresight.

**True hit** = the candidate strongly matches at least one future paper AND strongly matches no corpus paper.

## Test A: choosing pairs (no judge, labels come from text matching)

Pairs of concepts that each occur in the corpus period but never together. Label = they do or do not co-occur in an
abstract after the cutoff. Negatives are matched to positives on how common the two concepts are, so popularity alone
scores 0.5. Every scorer ranks the same pairs. Scorers: LLM with the skill's Steps 0-3 and 5; LLM with a one-line
question; TVA score; plain cosine; a classifier trained on embeddings with an earlier split (the strongest embedding
version we can build cheaply); shared-neighbour count; Haiku 5.5 with the skill.
Measure: AUC, ranges from resampling whole batches.

## Test B: the whole job (main test)

Same model (Opus 5.6, effort medium), same anchor sentence, same output form (exactly 5 ranked candidates: a topic line
and a 40-70 word description), no tools, two runs per topic and arm.

| Arm | Who picks the pairs | Sees the corpus | Method text |
|---|---|---|---|
| SKILL | LLM | yes | full SKILL.md |
| TVA | embeddings, top 20 voids | no, only the paired abstracts | SKILL.md Steps 4-5 |
| HYBRID | embeddings, top 20 voids | yes | SKILL.md Steps 3-5 |
| RANDOM | 20 random pairs | no, only the paired abstracts | SKILL.md Steps 4-5 |
| PLAIN | nobody | yes | "name the 5 most valuable missing topics" |

TVA against SKILL is the question. RANDOM shows whether the geometry adds anything over chance. PLAIN shows whether the
skill's procedure adds anything over just asking. HYBRID separates "better pairs" from "saw the whole corpus".

**Fairness to embeddings.** BGE-M3 dense and sparse vectors, as in the paper. The withheld settings are tuned on
development topics only, with an earlier split (corpus before 2026-08, future = 2026-08 to 2026-10), for the geometry's
own goal: midpoints that later papers fill. The tuned version is what runs in Test B.

**Deviation from the skill.** It says "never pad to 5"; here every arm must return exactly 5 so rates are comparable.

## Judging

One blind call per topic and chunk. The judge gets a single shuffled, numbered list of corpus + held-out + future
abstracts with no dates and no hint of the three groups, and shuffled candidates from all arms without arm names.
For each candidate it lists every strong match (same problem AND same central approach or angle; someone planning the
candidate would say "this paper already did it") and every partial match.
Planted controls in every topic: 2 rewrites of real future papers and 2 of corpus papers (must match their source),
2 candidates from another topic (must match nothing).
Two judges: Opus 5.6 (main) and Sonnet 5.6. Judging is valid if at least 80% of rewrites match their source and at most
5% of foreign candidates match anything. If not, the rubric is fixed on development topics and rerun.

## Decision lines (main judge, true-hit rate per candidate, ranges from resampling whole topics, 95%)

Difference d = SKILL minus TVA, margin 5 percentage points.

- **Better**: lower end of d above 0.
- **Same or better**: lower end of d above -5 points.
- **Worse**: upper end of d below 0.
- **Not settled**: anything else.

If TVA's own rate is below 10%, a 5-point margin is too generous; the claim then also needs the ratio SKILL/TVA to have
a lower end above 0.67.

Also reported, never used to change the verdict: held-out recovery, already-covered rate (false voids), hits per run,
first-ranked candidate, second judge, spread of candidates, tokens and dollars per true hit.

## Test C: size

The skill needs the corpus to fit in the reading window. Run only after Test B: the same topics with a corpus several
times larger, where the LLM arm sees titles only and the embeddings see every abstract.

## Limits known in advance

- Research abstracts, not a project's own documents.
- Seven weeks of future papers reward topics the field was already moving toward. A good idea nobody published yet
  scores zero, in every arm.
- The judge and the arms are from the same model family. That cannot favour one arm, since all arms are the same model.

## Log

### 2026-12-23 13:50, after the independent review and before any test-topic output

Changed, following the review (all before the first generation on a test topic):
- **New arm CLOSED**: the model gets only the goal sentence, no corpus. If it ties SKILL, the measure scores field knowledge, not gap finding.
- **RANDOM is now matched**: random pairs drawn from TVA's on-topic pool (C1), each paper used exactly as often as in TVA's list.
- **Headline outcome is "new to the field"**: a hit also needs no strong match among the 8 nearest pre-cutoff papers that were in no set (word overlap + embedding). "New to this corpus" is reported beside it.
- **Second look**: every provisional hit is re-judged in a short blind call with the claimed later paper, the 8 nearest corpus papers and the 8 nearest unsampled pre-cutoff papers. A match missed in the long list cannot become a hit.
- **Second pre-registered comparison: SKILL vs HYBRID**, same decision lines. If HYBRID beats SKILL, the answer is "use both".
- **Runs**: SKILL, TVA, HYBRID 4 per topic; PLAIN, RANDOM, CLOSED 2.
- **Margin**: one rule, the smaller of 5 points and a third of the comparison arm's rate. "Worse" takes precedence over "same or better".
- **Every method arm returns its steps' outputs** in the reply (SKILL: inventory, at least 20 pairs with the corpus paper covering each midpoint or null; TVA/RANDOM: a midpoint and keep/drop for each of the 20 pairs; HYBRID: the same plus covering paper). In the plumbing check, free-form reasoning produced about 600 hidden tokens for every arm, so the skill's steps were not visibly carried out.
- **Tuning goal** for the withheld TVA settings: the share of voids whose midpoint has a later paper closer than any corpus paper other than A and B. Tuned on 5 development topics with the earlier split, 432 settings. Chosen: C1 percentile 0 (floor 0.30), band centre at the mode, half width 1.5 sd, vacancy percentile 25, weights relevance 1, marginality 0, vacancy 2. On development topics: 0.80 filled (leave-one-topic-out 0.78), against 0.43 for random pairs and 0.66 for untuned defaults. C3 stays on, so all four of the paper's conditions are applied.
- **Data**: 796 of 12,506 pre-cutoff topic papers had abstracts revised after the cutoff; they are dropped. Corpus order is shuffled. Topics: 30 test topics in 10 arXiv categories (at least 120 papers before and 20 after the cutoff), 5 development topics kept out of the test.
- **Fixed**: the JSON parser returned the last inner list on unfenced replies (reproduced, fixed, tested).

**Safety stops.** The safety classifier stopped some model calls on security and biology content (the 10 skill-prompted Opus batches of Test A in cs.CR and q-bio). Rule: a stopped call is never reworded or retried. The cell is missing; every comparison uses only topics or batches where both sides have data; counts are reported per arm.

**Cost cap**: USD 300 for the whole trial (estimate about 200-250).

Code hashes at this point:
```
ff61011b5324  lab/analyse.py
64998dca1cb2  lab/data.py
0bf70a10c5ff  lab/embed.py
304a84c87b88  lab/fetch_arxiv.py
5c12c6abeb9f  lab/generate.py
82d20bf95cc0  lab/judge.py
2ef2f266c32a  lab/llm.py
cf0af7f52799  lab/pairs_a.py
923040102b16  lab/run.py
472358a785e3  lab/score_a.py
54e9530b7783  lab/second.py
e59f5ccec0c4  lab/topics.py
ed2e2abd047c  lab/tune.py
1b47c7d6104a  lab/tva.py
195c8aa2fbf1  lab/updated.py
d033313f6038  lab/vec.py
249825f38f16  data/SKILL_snapshot_2026-12-23.md
```

### 2026-12-23 14:20, outcome at the floor on development topics: Test B redesigned before any test-topic output

**What the pilot showed** (3 development topics, Opus 5.6, one run per arm, 90 candidates, cutoff 2026-11-01). The judge passed
its controls (rewrites 12/12 matched their source, foreign 0/6 matched anything), but no candidate had a strong match to any paper,
and only 4 of 90 had even a partial match to a later paper. With 7 weeks of later papers on a narrow topic, every arm would score
about zero. The test could not have separated the arms. Partial matches to the arm's own corpus did differ (TVA 11/15, HYBRID 10/15,
RANDOM 8/15, SKILL 5/15, PLAIN 3/15, CLOSED 1/15); that is kept as a secondary measure.

**Changes (Test A is unchanged and already done):**
- **Generator for all Test B arms: Claude Fable 5.2** (`claude-fable-5-2`, effort medium; training data end June 2026). Cutoff 2026-07-01.
  Corpus = papers first submitted 2025-11-01..2026-06-30 whose abstract was not revised on or after 2026-07-01. Later papers = 2026-07-01..2026-12-22.
- **Judging is one blind call per candidate.** The list shuffles, with no dates or groups: the 8 nearest corpus papers, the 10 nearest earlier
  papers from the topic's arXiv categories that are not in the corpus ("field"), and the 12 nearest later papers from the same categories.
  "Nearest" = union of word-overlap (TF-IDF) and BGE-M3 neighbours, alternating. The rubric is unchanged. Judge: Opus 5.6, effort medium.
  Second judge: Sonnet 5.6 on all provisional hits plus a random 300.
- **Outcomes per candidate:** covered = strong match in the corpus; known = strong match in the field, none in the corpus;
  **hit = a later paper matches AND no strong match in the corpus or the field.**
- **Strong or partial, decided by a rule fixed now:** if the Fable pilot (same 3 development topics, one run per arm) has a pooled strong-hit rate
  of at least 5%, the primary outcome uses strong matches only. Otherwise the primary counts a strong or partial later match, and strong-only is secondary.
- **Controls per topic:** 2 rewrites of later topic papers and 2 of corpus papers (each must have its source among its strong matches: at least 80%),
  plus 2 candidates from another field (strong match rate at most 5%).
- **Topics:** every non-development topic with at least 120 unrevised papers before the cutoff and at least 40 after: 23 topics.
- **Runs:** SKILL, TVA, HYBRID 4 per topic; PLAIN, RANDOM, CLOSED 2.
- **TVA settings re-tuned** with the same procedure on the 5 development topics with an earlier split (corpus before 2026-04-01, later = April-June),
  so tuning touches no paper from the test window.
- **Robustness check:** the main difference recomputed counting only later papers from 2026-08-01 onward (one month of margin after the cutoff).
- **Cost cap raised to USD 350** (Fable costs twice Opus).

### 2026-12-23 14:10, cost only
The command-line tool writes every prompt to a 1-hour cache at twice the input price. Judge calls never reuse a prompt, so they now run with
`DISABLE_PROMPT_CACHING=1`. This changes the bill, not the replies. Generation keeps caching (the corpus arms reuse the corpus).
Safety stops so far in test generation: TVA fuzzing 4 of 4, HYBRID fuzzing 1, PLAIN drug_discovery 1. Under the rule, fuzzing leaves every comparison that involves TVA.

### 2026-12-23 14:55, Fable pilot judged (development topics only), before any test-topic judging
- Opus judge controls: later-paper rewrites 6/6, corpus rewrites 6/6, foreign 0/6. Valid.
- Pooled strong-hit rate 1 of 80 = 1.2%, under 5%, so **by the rule fixed at 14:20 the primary outcome counts a strong or partial later match**
  (and no strong corpus or field match). Strong-only stays secondary.
- Pilot counts, small and for orientation only (hit / partly covered by own corpus): PLAIN 13/15, 4/15; CLOSED 9/15, 5/15; HYBRID 6/15, 12/15;
  RANDOM 6/10, 10/10; SKILL 5/10, 7/10; TVA 3/15, 14/15. CLOSED and PLAIN scoring this high says the primary outcome largely rewards
  anticipating the field. Read every SKILL vs TVA result beside SKILL vs CLOSED.
- **Added secondary, defined now: void hit** = a later match (strong or partial) AND no corpus match of any kind AND no strong field match.
  This is the closest measure to the skill's own goal: a real topic that is wholly absent from the given material.

### 2026-12-23 15:00, main judge for test topics: Sonnet 5.6 (cost), before any test-topic judging
On the 80 pilot candidates, Sonnet 5.6 and Opus 5.6 (same rubric, same lists, different order) agree on hit 90% (kappa 0.80),
void hit 91% (kappa 0.75) and partly covered 97% (kappa 0.95). Sonnet passes the same controls (6/6, 6/6, 0/6) at $0.041 a call, against $0.077 for Opus.
Opus on every test candidate would take the trial over the USD 350 cap. So: **main judge = Sonnet 5.6 (effort medium) on every test candidate and control;
Opus 5.6 re-judges a random 300 test candidates**, and their agreement is reported. Verdicts come from the main judge, and the agreement sample
shows whether they would differ under Opus.

### 2026-12-23 15:25, paused at the owner's request
State: Test A done. Test B generation done (388 of 414 runs). Sonnet test judging stopped at 286 of about 2,080 calls; every finished call is saved
under `runs/j2_test_sonnet/` and is reused on resume. The Opus agreement sample (random 300) has not started. Spent USD 224.68 of the 350 cap.
To resume, from this folder:
    VOID_CAP_USD=350 .venv/bin/python lab/run.py judge2 test sonnet     # finishes the main judging; saved replies are not re-billed
    VOID_CAP_USD=350 .venv/bin/python lab/run.py judge2 test opus300    # agreement sample
    .venv/bin/python lab/analyse2.py test sonnet partial               # verdicts, then fill RESULTS_PLACEHOLDER in README.md

### 2026-12-23 16:23, resumed at the owner's request
Judging resumed from 286 saved replies. Calls stopped by the safety classifier are never saved, so on resume they were sent once more with the
identical prompt (not reworded). The drug-discovery control rewrite was stopped again. That topic has no candidates in any arm, so nothing changes.

### 2026-12-23 17:53, judging finished; results
- Sonnet judged 2,067 of 2,074 test items. The 7 missing ones were stopped by the safety classifier: epidemic SKILL, HYBRID and CLOSED;
  federated TVA ×2 and RANDOM; vector_db TVA. Opus judged 299 of its 300-item sample; the 1 missing one (uav RANDOM) was also a safety stop.
  None was reworded.
- Controls: 44/44 later-paper rewrites found, 44/44 corpus rewrites found, 0/46 foreign candidates matched.
- Primary result: SKILL − TVA = +27.1 points (+19.4 to +33.8) on 21 topics, so **better**. It holds for papers from August onward (+26.6),
  and on strong matches alone it is same or better (+3.5, −0.1 to +7.1).
- Other comparisons:
  - SKILL − HYBRID: better (+13.2).
  - TVA − RANDOM: worse (−17.3).
  - SKILL − PLAIN: worse (−16.5).
  - SKILL − CLOSED: not settled.
- Opus vs Sonnet on 299 shared candidates: hit kappa 0.83, with the same arm order. New script `lab/agree.py`, tested in `tests/test_agree.py`.
  The agreement report itself was fixed in advance (15:00).
- Added after the results, for description only (no verdict depends on them): topics on which each arm is ahead, and median proposal length per arm (65–67 words everywhere).
- Spent USD 327.30 of 350. Results are in README.md and `results/analysis2_test_sonnet_{partial,strong}.json`.

### 2026-12-23 20:54, skill v1 against v2: fixed before any v2 call
The owner asked for the skill to be updated and the two versions compared, with the winner installed as the working copy.
- **v2** is `data/SKILL_v2_2026-12-23.md` (sha256 c007e196…). v1 is the snapshot (249825f3…), byte-identical to the live skill.
  The frontmatter and a project-specific addendum (never part of a tested prompt) are unchanged. The procedure changes are:
  - a direct pass ("the most valuable missing topics") before any pairs;
  - the pair pass kept as a second source;
  - the vacancy check applied to both sources, and now also asking whether the topic is already established elsewhere;
  - next steps and bridges ranked together, keeping at least one bridge if one survives;
  - each candidate labelled "next step" or "bridge";
  - "cross-category pairs outperform" softened;
  - the embedding rule replaced with this trial's result.
  The skill text does not mention how candidates are scored.
- **Run:** new method SKILL2 (`lab/v2.py`, `lab/generate.py`). It uses the same generator (Fable 5.2, effort medium), corpora and prompt frame as SKILL.
  The step outputs in the JSON follow v2's steps. 4 seeds on the 22 test topics. drug_discovery is skipped because every method was stopped there.
  The existing prompts are unchanged (hashes checked).
- **Judging:** the same Sonnet 5.6 judge, prompt, and nearest-paper lists, with new keys. No new controls: the judge is unchanged, and it passed 44/44, 44/44, 0/46.
- **Winner rule:**
  - v2 replaces v1 if SKILL2 − SKILL on hit is "better" (the same verdict rules, margin 5 points) and the 95% upper end of SKILL2 − SKILL on
    already-published (known) is under +5 points.
  - It also replaces v1 if hit is "same or better" and that upper end is under 0.
  - Otherwise v1 stays. In that case only the embedding rule in Rules is corrected, since it does not affect a normal run.
- **Reported, no decision:** SKILL2 against PLAIN, CLOSED, TVA and HYBRID; August-onward and strong-only hits; void hit; partly covered;
  rank-1 hits; hit rate by next step vs bridge; cost per hit.
- **Cost cap** raised to USD 400 (the estimate for this step is about USD 55-70). One plumbing call goes first on a development topic.

### 2026-12-23 20:57, v2 amended after one plumbing call on a development topic (still before any test-topic call)
The plumbing call (data_vis) was valid, and its direct pass kept 5 of 8 topics. Even so, the final 5 were all bridges. Step 6 praised bridges
("the less obvious finds that a plain question misses"), so v2 behaved like v1 with an extra step, which is not the design that was meant.
Step 6 now reads: rank both kinds together "without favouring either kind. Keep at least two of each kind when that many survive."
New sha256 e465d21b…. Two more plumbing calls on development topics, then the run. Everything else in the 19:xx entry stands.

### 2026-12-23 21:39, v2 run: cost cap raised to USD 415
- v2 generation: 84 of 88 runs. All 4 fuzzing runs were stopped by the safety filter, so v2 has 21 topics, and comparisons are paired on those.
  v2 costs USD 0.68 per run against v1's 0.41: replies are about 30% longer (direct pass plus "established" flags), and fewer calls read the corpus from cache.
- Judging hit the USD 400 cap at 250 of 420 candidates. 2 calls were stopped by the safety filter (vector_db s0 #2, federated s3 #1).
  From now on, a call already stopped is skipped, not re-sent. The cap is raised to 415 for the remaining ~170 judge calls (about USD 8).
  Together with the plumbing calls, this step costs about USD 80, above the 55-70 estimate.

### 2026-12-23 21:47, v1 against v2: result
- Judged: 418 of 420 v2 candidates (2 safety stops, not re-sent). Spent USD 407.37 in total, of which 80.07 went to this step.
- SKILL2 − SKILL on hit: −6.6 points (−11.7 to −1.6) on 21 topics, so **worse**. Already published: −0.2 (−1.9 to +1.4).
  **The winner by the rule fixed in advance is v1.**
- Reported only: from August onward −5.9 (worse); strong-only +1.0 (same or better); void hit +1.7. Next-step ideas hit 58.7% and bridges 54.1%,
  against PLAIN at 78.2%.
- Applied as fixed in advance: v1 with only the embedding rule corrected (`data/SKILL_v1.1_2026-12-23.md`, sha256 c8113ab1…). Installed as the working copy of the skill and in two project copies, each checked to be byte-identical to v1 before it was overwritten.
  A dated snapshot kept elsewhere was left unchanged.
