"""Test the payment workflow example at rank 3 on Telecom train #48."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from train74_oracle import plan, SEEDS
from coverage_oracle import trial, g

p = plan()[48]
assert p['old']==[2,8,10] and p['new']==[2,8,1]
p['new']=[2,8,3]
assert [p['pool'][j-1] for j in p['new']]==['task69_trial3','task62_trial2','task64_trial2']
assert g.runner.MAX_STEPS==100 and g.reward._trial_seeds(4)==SEEDS
assert p['task'] in g.runner._tasks()
g.runner._meta()
g.runner.SIM_DUMP=os.environ['CHECK48_DUMP']
g.log('train48',p['task'],p['new'],p['pool'],g.runner.USER_LLM,g.runner.AGENT_LLM,SEEDS,'max_steps',100)
scores={int(z[4]):int(z[5]) for line in Path(os.environ['EVAL_LOG']).read_text().splitlines()
        if (z:=line.split())[2:4]==['oracle_result','48']}
with ThreadPoolExecutor(max_workers=4) as pool:
    jobs={s:pool.submit(trial,48,p,s) for s in SEEDS if s not in scores}
    for s,job in jobs.items():
        scores[s]=job.result()
g.log('TRAIN74_COMPLETE','train48',scores,sum(scores.values()),'/ 4')
