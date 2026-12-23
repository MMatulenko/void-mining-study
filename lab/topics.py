"""Topic definitions: a regex over title+abstract, restricted to home categories. Chosen by paper counts only, before any arm ran."""
import json, re, pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
CUT='2026-11-01'   # Test A (Opus 5.6 / Sonnet 5.6 training data end Oct 2026)
CUT_B='2026-07-01' # Test B (Fable 5.2 training data end Jun 2026)
T={ # name: (home categories, regex, anchor phrase)
'prompt_injection':(['cs.CR'],r'prompt injection','defending LLM applications and agents against prompt injection'),
'fuzzing':(['cs.SE','cs.CR'],r'\bfuzz(ing|er|ers)\b','fuzz testing of software'),
'program_repair':(['cs.SE'],r'program repair|patch generation|automated repair|issue resolution','automated program repair'),
'smart_contracts':(['cs.SE','cs.CR'],r'smart contract','security and correctness of smart contracts'),
'code_review':(['cs.SE'],r'code review','code review of software changes'),
'test_generation':(['cs.SE'],r'(unit )?test (case )?generation|generat\w+ (unit )?tests','automated test generation for software'),
'formal_verification':(['cs.SE'],r'formal(ly)? verif|proof assistant|\bLean ?4?\b.{0,40}(proof|theorem)|\bDafny\b|\bVerus\b','formal verification of software'),
'supply_chain':(['cs.SE','cs.CR'],r'supply chain|\bSBOM|malicious package|dependency (update|management)','software supply chain security'),
'federated':(['cs.CR','cs.DC'],r'federated learning','privacy, security and efficiency of federated learning'),
'llm_serving':(['cs.DC'],r'(LLM|language model).{0,60}(serving|inference)|KV cache','efficient serving of large language models'),
'serverless':(['cs.DC','cs.SE'],r'serverless|microservice','serverless and microservice systems'),
'rec_sequential':(['cs.IR'],r'sequential recommend|generative recommend|semantic IDs?','sequential and generative recommendation'),
'rag':(['cs.IR'],r'retrieval-augmented generation|\bRAG\b','retrieval-augmented generation'),
'conv_search':(['cs.IR'],r'conversational (search|recommend)|query (rewriting|reformulation)|deep research','conversational and agentic search'),
'text2sql':(['cs.DB'],r'text-to-sql|text2sql|nl2sql|natural language interface','natural language interfaces to databases'),
'vector_db':(['cs.DB','cs.IR'],r'vector (database|search)|nearest neighbou?r search|\bANNS?\b','vector databases and nearest neighbour search'),
'accessibility':(['cs.HC'],r'accessib(le|ility).{0,80}(blind|low vision|deaf|disab|visual impair)|(blind|low vision|deaf|visually impaired) (and low vision )?(people|users|individuals)','accessibility technology for disabled users'),
'vr_interaction':(['cs.HC'],r'virtual reality|\bVR\b|mixed reality','interaction in virtual and mixed reality'),
'mental_health':(['cs.HC'],r'mental health|well-?being support|psychotherap','digital mental health support'),
'human_ai_trust':(['cs.HC'],r'(appropriate|over)[- ]?(reliance|trust)|trust in AI|human-AI (collaboration|decision)','human reliance on AI in decisions'),
'data_vis':(['cs.HC'],r'\bvisuali[sz]ation(s)?\b.{0,60}(data|chart|author|literacy|design)','data visualization design and authoring'),
'protein_design':(['q-bio'],r'protein (design|language model|engineering)','protein design with machine learning'),
'single_cell':(['q-bio'],r'single[- ]cell','computational analysis of single-cell data'),
'drug_discovery':(['q-bio'],r'drug (discovery|design|response|target)|molecul\w+ generation|binding affinity','computational drug discovery'),
'epidemic':(['q-bio'],r'epidemi(c|ology|ological)|infectious disease|transmission dynamics','modelling infectious disease epidemics'),
'neuro_dyn':(['q-bio'],r'neural (population|dynamics|circuit|coding)|spiking|cortical','neural population dynamics and coding'),
'causal':(['stat.ME'],r'treatment effect|causal inference','estimating causal and treatment effects'),
'clinical_trials':(['stat.ME'],r'clinical trial|randomi[sz]ed (controlled )?trial','design and analysis of clinical trials'),
'bayes_comp':(['stat.ME'],r'\bMCMC\b|posterior (inference|sampling|computation)|variational (inference|bayes)','Bayesian computation'),
'econ_ai':(['econ'],r'artificial intelligence|\bAI\b|generative AI|language model','economic effects of artificial intelligence'),
'mechanism':(['econ'],r'mechanism design|auction|matching market','auctions, matching and mechanism design'),
'dexterous':(['cs.RO'],r'dexterous|in-hand manipulation|robotic hand','dexterous robotic manipulation'),
'legged':(['cs.RO'],r'legged|quadruped|humanoid.{0,30}(locomotion|walking)','legged and humanoid locomotion'),
'slam':(['cs.RO'],r'\bSLAM\b|visual[- ]inertial odometry|LiDAR odometry','simultaneous localization and mapping'),
'uav':(['cs.RO'],r'\bUAVs?\b|quadrotor|\bdrones?\b','autonomous flight of drones'),
}
def load():
    seen={}
    for f in sorted((ROOT/'data/raw').glob('*.jsonl')):
        for l in open(f):
            r=json.loads(l)
            if len(r['abstract'])>200: seen[r['id']]=r
    return list(seen.values())
def members(R,name):
    cats,rx,_=T[name]; rx=re.compile(rx,re.I)
    return sorted([r for r in R if any(c==h or c.startswith(h+'.') for c in r['cats'] for h in cats) and rx.search(r['title']+'. '+r['abstract'])],key=lambda r:(r['date'],r['id']))
if __name__=='__main__':
    R=load(); print(len(R),'papers', min(r['date'] for r in R),max(r['date'] for r in R))
    for n in T:
        m=members(R,n); print(f"{n:20s} pre {sum(r['date']<CUT for r in m):5d}  post {sum(r['date']>=CUT for r in m):4d}")
