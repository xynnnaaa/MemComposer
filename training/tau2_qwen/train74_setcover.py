"""Exact maximum coverage, then minimum cardinality, on Telecom train Top-10."""
import ast
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from train74 import BANK, LOGS, REPORT, SEEDS, inputs, pct, read
from train74_oracle import atoms

LOG = Path('runs/telecom_glm47_setcover_train74_steps100.log')


def choose(target, sources):
    hits = {j: target & atoms(t) for j,t in enumerate(sources, 1)}
    def covered(c):
        return set().union(*(hits[j] for j in c))
    sets = (c for k in range(len(hits)+1) for c in combinations(hits,k))
    best = min(sets, key=lambda c: (-len(covered(c)),len(c),sum(c),c))
    assert covered(best) == covered(hits)
    return list(best), sorted(target - covered(best))


def plan():
    logged = {}
    for line in LOGS[1].read_text().splitlines():
        z = line.split(maxsplit=5)
        if z[2:3] == ['pool']:
            logged[int(z[3])] = ast.literal_eval(z[5])
    picks = read(LOGS[1])[0]
    plans = {}
    for i,row in enumerate(inputs()):
        e = row['extra_info']
        t, pool = e['task_id'], list(e['folders'])
        assert t == picks[i][0] and len(pool) == len(set(pool)) == 10
        if i >= 53:
            assert pool == logged[i]
        sources = [json.loads((BANK/f/'memory.json').read_text())['task_id'] for f in pool]
        assert t not in sources, (i,t)
        target = atoms(t)
        new, missing = choose(target,sources)
        plans[i] = dict(task=t,opening=e['opening'],pool=pool,new=new,
                        n=len(target),missing=missing)
    assert len(plans) == len({p['task'] for p in plans.values()}) == 74
    return plans


def render(text, plans, done):
    scores = {i: sum(done[i,s] for s in SEEDS) for i in plans
              if all((i,s) in done for s in SEEDS)}
    lines = text.splitlines()
    headers = [j for j,line in enumerate(lines) if line.startswith('| 难度 | 训练任务 |')]
    assert len(headers)==2
    for h in headers:
        four = 'Pass⁴' in lines[h]
        title = 'Set Cover'
        add = title not in lines[h]
        for j in range(h,h+9):
            cols = [x.strip() for x in lines[j].strip('|').split('|')]
            if j==h:
                cell = title
            elif j==h+1:
                cell = '---:'
            else:
                level,subset,count = cols[:3]
                lo,hi = {'Easy':(2,3),'Medium':(4,5),'Hard':(6,9),'总体':(2,9)}[level]
                ids = [i for i,p in plans.items() if lo <= p['n'] <= hi and
                       subset in ('全部','保留' if i<53 else '过滤')]
                assert len(ids)==int(count)
                cell = '待测'
                if all(i in scores for i in ids):
                    if four:
                        a = sum(scores[i]==4 for i in ids)
                        cell = f'{a}/{count}（{pct(a,len(ids))}）'
                    else:
                        cell = pct(sum(scores[i] for i in ids),4*len(ids))
            if not add:
                cols.pop()
            lines[j] = '| ' + ' | '.join(cols+[cell]) + ' |'
    start,end = '<!-- setcover:start -->','<!-- setcover:end -->'
    if start in lines:
        del lines[lines.index(start):lines.index(end)+2]
    block = [start,'## Set Cover · 独立选择记忆','',
             f'已完成 {len(scores)}/74 题，{len(done)}/296 次模拟。每组完成后更新上方两张表。[逐题选择与评测日志](../{LOG})','',
             '每题沿用原 Top-10 和开场，核验全部候选均不来自当前 Task ID。枚举含空集在内的 1024 个子集，最大化目标子任务覆盖率，再最小化条数。并列时先取排名之和最小的组合，再按升序排名序列的字典序决胜。按检索排名升序注入。沿用原执行器、模拟用户、四个种子和 100 步上限。','',
             '选择时使用目标 Task ID 中的真实子任务标签，属于已知任务结构的诊断实验。与 Vanilla + Coverage Oracle 相比，这里不固定记忆条数，也不优先保留 Vanilla 的选择。覆盖率先逐题计算再平均。','',
             '| 难度 | 题数 | 平均选入条数 | 平均覆盖率 | 完整覆盖 |','|---|---:|---:|---:|---:|']
    for level,lo,hi in [('Easy',2,3),('Medium',4,5),('Hard',6,9),('总体',2,9)]:
        group = [p for p in plans.values() if lo<=p['n']<=hi]
        n = len(group)
        avg = sum(len(p['new']) for p in group)/n
        cov = sum(1-len(p['missing'])/p['n'] for p in group)/n
        full = sum(not p['missing'] for p in group)
        block.append(f'| {level} | {n} | {avg:.2f} | {cov:.2%} | {full}/{n} |')
    j = lines.index('## 口径与限制')
    lines[j:j] = block+['',end,'']
    return '\n'.join(lines)+'\n'


def update(plans,done):
    tmp = REPORT.with_suffix('.setcover.tmp')
    tmp.write_text(render(REPORT.read_text(),plans,done))
    tmp.replace(REPORT)


def main():
    evaluate(plan, LOG, update, 'TRAIN74_COMPLETE')


def evaluate(make_plans, log_path, write_report, marker):
    from coverage_oracle import g, trial
    assert Path(os.environ['EVAL_LOG']) == log_path
    assert g.runner.MAX_STEPS == 100 and g.reward._trial_seeds(4) == SEEDS
    plans = make_plans()
    total = len(plans)*len(SEEDS)
    tasks = g.runner._tasks()
    assert all(p['task'] in tasks for p in plans.values())
    g.runner._meta()
    digest = hashlib.sha256(json.dumps(plans,sort_keys=True).encode()).hexdigest()
    done = {}
    for line in log_path.read_text().splitlines(keepends=True):
        z = line.split()
        if z[2:3] == ['plan_hash']:
            assert z[3] == digest
        if z[2:3] == ['oracle_result'] and line.endswith('\n'):
            i,s,r = map(int,z[3:6])
            assert i in plans and s in SEEDS and r in (0,1)
            done[i,s] = r
    g.log('plan_hash',digest)
    g.log(f'Set Cover {len(plans)} x 4',g.runner.USER_LLM,g.runner.AGENT_LLM,'max_steps',100,'seeds',SEEDS,'done',len(done))
    for i,p in plans.items():
        g.log('selection',i,p['task'],'ranks',p['new'],'missing',p['missing'],'pool',p['pool'])
    write_report(plans,done)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,p in plans.items():
            jobs = {s:pool.submit(trial,i,p,s) for s in SEEDS if (i,s) not in done}
            for s,job in jobs.items():
                done[i,s] = job.result()
            if jobs:
                g.log('task',i,'passed',sum(done[i,s] for s in SEEDS),'progress',len(done),'/',total)
                write_report(plans,done)
    assert len(done)==total
    g.log(marker,'Set Cover',pct(sum(done.values()),total),'Pass4',pct(sum(all(done[i,s] for s in SEEDS) for i in plans),len(plans)))


if __name__ == '__main__':
    main()
