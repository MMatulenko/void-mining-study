"""Builds index.html from results/ (no model calls, no arXiv download needed). python tools/build_page.py"""
import json, html, pathlib, collections
ROOT = pathlib.Path(__file__).resolve().parents[1]
R = lambda f: json.loads((ROOT / 'results' / f).read_text())
A2, V2, AA, AG = R('analysis2_test_sonnet_partial.json'), R('analysis_v2.json'), R('analysis_a.json'), R('agree_test_opus300_sonnet.json')
NAME = dict(PLAIN='Plain question', CLOSED='Plain question, no corpus', SKILL='Void-mining prompt v1', SKILL2='Void-mining prompt v2',
            RANDOM='Random pairs', HYBRID='Embedding pairs, LLM sees corpus', TVA='Embedding method (TVA)')
SHORT = dict(PLAIN='plain question', CLOSED='no-corpus question', SKILL='prompt v1', SKILL2='prompt v2', RANDOM='random pairs', HYBRID='hybrid', TVA='TVA')
ARMS = ['SKILL', 'TVA', 'HYBRID', 'PLAIN', 'RANDOM', 'CLOSED', 'SKILL2']

# per-topic hit means straight from the judgements (hit = a later paper matches, strong or partial, and no corpus or field paper strongly matches)
def hit(r):
    s = {g for _, g in r['strong']}; p = {g for _, g in r['partial']}
    return ('later' in s or 'later' in p) and not s & {'corpus', 'field'}
T = collections.defaultdict(list)
for f in ('judged2_test_sonnet.json', 'judged2_test_v2_sonnet.json'):
    for r in R(f):
        if not r['arm'].startswith('ctl'): T[(r['topic'], r['arm'])].append(hit(r))
M = {k: sum(v) / len(v) for k, v in T.items()}
topics = sorted({t for t, _ in M})
for a in ARMS:   # cross-check against the saved analysis: mean over topics of per-topic means
    vals = [M[(t, a)] for t in topics if (t, a) in M]
    assert abs(sum(vals) / len(vals) - V2['hit'][a][0]) < 1e-9, a
def wins(a, b):
    both = [t for t in topics if (t, a) in M and (t, b) in M]
    return dict(n=len(both), ahead=sum(M[(t, a)] > M[(t, b)] for t in both), behind=sum(M[(t, a)] < M[(t, b)] for t in both))

order = sorted(ARMS, key=lambda a: -V2['hit'][a][0])
row = lambda key, a: dict(id=a, name=NAME[a], v=V2[key][a][0], lo=V2[key][a][1], hi=V2[key][a][2])
DIFFS = []
for a, b, src in [('SKILL', 'TVA', A2), ('SKILL', 'HYBRID', A2), ('HYBRID', 'TVA', A2), ('TVA', 'RANDOM', A2),
                  ('SKILL', 'PLAIN', A2), ('SKILL', 'CLOSED', A2), ('SKILL2', 'SKILL', V2)]:
    x = src['hit'][f'{a}-{b}']
    d, lo, hi, verdict = (x[0], x[1], x[2], x[3]) if isinstance(x, list) else (x['d'], x['lo'], x['hi'], x['verdict'])
    lab = f'{SHORT[a]} − {SHORT[b]}'
    DIFFS.append(dict(name=lab[0].upper() + lab[1:], d=d * 100, lo=lo * 100, hi=hi * 100, verdict=verdict, **wins(a, b)))
TA = [('opus_plain', 'Opus, plain question'), ('shared_neighbours', 'Shared-neighbour count'), ('opus_skill', 'Opus with the prompt'),
      ('emb_tva_tuned', 'Embedding method, tuned'), ('emb_cosine', 'Embedding cosine'), ('emb_trained', 'Classifier on embeddings'),
      ('popularity', 'Popularity only'), ('emb_tva', 'Embedding method, untuned'), ('haiku_skill', 'Haiku with the prompt')]
TESTA = [dict(name=n, v=AA[k][0], lo=AA[k][1], hi=AA[k][2], n=AA[k][3]) for k, n in TA]
KEYS = [('hit', 'Later done'), ('hit_aug', 'Aug+ only'), ('hit_strong', 'Strong only'),
        ('void_hit', 'Void hit'), ('known', 'Already published'), ('partly_covered', 'Partly covered')]
TABLE = dict(cols=[NAME[a] for a in order], rows=[dict(label=lab, cells=[[V2[k][a][0], V2[k][a][1], V2[k][a][2]] for a in order]) for k, lab in KEYS])

L = [json.loads(l) for l in open(ROOT / 'runs/ledger.jsonl')]
def usd(pred): return round(sum(l['usd'] for l in L if pred(l['key'])), 2)
COST = dict(total=round(sum(l['usd'] for l in L), 2),
            gen=usd(lambda k: k.startswith('test/') and '/SKILL2/' not in k),
            judge=usd(lambda k: (k.startswith('j2_test_sonnet/') and '/SKILL2_' not in k) or k.startswith('ctl_test/')),
            opus=usd(lambda k: k.startswith('j2_test_opus300/')),
            v2=usd(lambda k: k.startswith('test/SKILL2/') or (k.startswith('j2_test_sonnet/') and '/SKILL2_' in k) or k.startswith('plumb_v2')),
            testa=usd(lambda k: k.split('/')[0] in ('a', 'vocab')))
COST['setup'] = round(COST['total'] - COST['gen'] - COST['judge'] - COST['opus'] - COST['v2'] - COST['testa'], 2)
CTL = A2['controls']
DATA = dict(hit=[row('hit', a) for a in order], known=[row('known', a) for a in order], diffs=DIFFS, testa=TESTA, table=TABLE)

def pct(x): return f'{100 * x:.1f}%'
v = lambda k, a: V2[k][a][0]
S = dict(
    SKILL=pct(v('hit', 'SKILL')), TVA=pct(v('hit', 'TVA')), PLAIN=pct(v('hit', 'PLAIN')), RANDOM=pct(v('hit', 'RANDOM')), SKILL2=pct(v('hit', 'SKILL2')),
    CLOSED=pct(v('hit', 'CLOSED')), HYBRID=pct(v('hit', 'HYBRID')),
    KSKILL=pct(v('known', 'SKILL')), KPLAIN=pct(v('known', 'PLAIN')),
    D1=f"{DIFFS[0]['d']:+.1f}", D1LO=f"{DIFFS[0]['lo']:+.1f}", D1HI=f"{DIFFS[0]['hi']:+.1f}", D1A=str(DIFFS[0]['ahead']), D1N=str(DIFFS[0]['n']),
    DV2=f"{abs(DIFFS[6]['d']):.1f}", DV2LO=f"{abs(DIFFS[6]['lo']):.1f}", DV2HI=f"{abs(DIFFS[6]['hi']):.1f}", DV2B=str(DIFFS[6]['behind']), DV2N=str(DIFFS[6]['n']),
    TVAR=str(DIFFS[3]['behind']), TVARN=str(DIFFS[3]['n']), SPA=str(DIFFS[4]['behind']), SPN=str(DIFFS[4]['n']),
    KAPPA=f"{AG['hit']['kappa']:.2f}", AGREE=f"{100 * AG['hit']['agree']:.0f}%", AGN=str(AG['n']),
    CF=f"{CTL['ctl_future'][0]} of {CTL['ctl_future'][1]}", CC=f"{CTL['ctl_corpus'][0]} of {CTL['ctl_corpus'][1]}", CX=f"{CTL['ctl_foreign'][0]} of {CTL['ctl_foreign'][1]}",
    COST=f"{COST['total']:.2f}", CGEN=f"{COST['gen']:.2f}", CJUDGE=f"{COST['judge']:.2f}", COPUS=f"{COST['opus']:.2f}", CV2=f"{COST['v2']:.2f}",
    CTA=f"{COST['testa']:.2f}", CSETUP=f"{COST['setup']:.2f}",
    UPH_SKILL=f"{A2['usd_per_hit']['SKILL']:.2f}", UPH_TVA=f"{A2['usd_per_hit']['TVA']:.2f}", UPH_PLAIN=f"{A2['usd_per_hit']['PLAIN']:.2f}",
    NK_HIT=pct(V2['by_kind']['next step']['hit']), BR_HIT=pct(V2['by_kind']['bridge']['hit']),
)
skill = (ROOT / 'prompts/void-mining/SKILL.md').read_text()
plain = (ROOT / 'prompts/plain-question.md').read_text().split('```')[1].strip('\n')
page = (ROOT / 'tools/page_template.html').read_text()
for k, val in S.items(): page = page.replace('{{' + k + '}}', val)
page = page.replace('{{SKILLTEXT}}', html.escape(skill)).replace('{{PLAINTEXT}}', html.escape(plain)).replace('/*DATA*/null', json.dumps(DATA))
assert DIFFS[6]['hi'] < 0, 'v2 text assumes a negative range'
assert '{{' not in page, page[page.index('{{'):page.index('{{') + 40]
(ROOT / 'index.html').write_text(page)
print('index.html written;', json.dumps({k: S[k] for k in ('SKILL', 'TVA', 'PLAIN', 'SKILL2', 'D1', 'COST')}), 'costs', COST)
