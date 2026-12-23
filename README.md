# Finding what's missing: an LLM prompt against embeddings

A pre-registered trial (December 2026) of a prompt-only "void mining" method against the embedding method it was adapted from
(Topological Void Analysis, arXiv:2607.00005), scored against real papers published after the generating model's training data ends.

**Read it as a page:** https://mmatulenko.github.io/void-mining-study/

- **The prompt beat the embedding method:** 62% of its ideas were later done by a real paper, against 35% (+27 points, 95% range +19 to +34).
- **A plain one-line question beat both** (78%). The void-mining prompt's ideas were the least often already published (2.5% against 11%).
- **Folding the plain question into the prompt made it worse** (v2: 56%).

## Reusable prompts

- [`prompts/plain-question.md`](prompts/plain-question.md): for the ideas most likely to be taken up next.
- [`prompts/void-mining/SKILL.md`](prompts/void-mining/SKILL.md): a Claude Code skill (v1.1), for when proposing something that already exists is the bigger cost.
  Install it with:
  `mkdir -p ~/.claude/skills/void-mining && curl -fsSL https://mmatulenko.github.io/void-mining-study/prompts/void-mining/SKILL.md -o ~/.claude/skills/void-mining/SKILL.md`

## What is here

| Path | Contents |
|---|---|
| `REPORT.md` | Full write-up: methods, results, checks, limits, deviations, cost |
| `PLAN.md` | The plan, written before any arm ran, and a dated log of every later change |
| `lab/` | Code: data, embedding method (`tva.py`), generation, judging, analysis |
| `tests/` | 42 tests (`pytest tests`) |
| `data/` | Corpora and splits (arXiv abstracts), Test A vocabulary and pairs, the tested skill texts |
| `results/` | Candidates, judgements and analyses (JSON) |
| `runs/ledger.jsonl` | Every model call: cost, time, machine load, safety stops |
| `index.html`, `tools/build_page.py` | The page, built from `results/` |

## Reproduce

Python 3.12 with `requirements.txt`. The model calls use the Claude Code command-line tool (`lab/llm.py`).

```
python lab/fetch_arxiv.py && python lab/updated.py         # arXiv metadata (not included: large)
python lab/vec.py && python lab/vec_all.py                 # BGE-M3 vectors (not included: large)
python lab/run.py gen test && python lab/run.py judge2 test sonnet && python lab/run.py judge2 test opus300
python lab/analyse2.py test sonnet partial                 # verdicts
python lab/v2.py gen && python lab/v2.py judge && python lab/v2.py analyse
```
Every number in `REPORT.md` and on the page can be recomputed from the saved `results/` without new model calls, once the arXiv
metadata is downloaded (the analyses read paper dates from it): `python lab/analyse2.py test sonnet partial`,
`python lab/agree.py test opus300 sonnet`, `python lab/v2.py analyse`.
