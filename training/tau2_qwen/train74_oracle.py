"""Matched-budget coverage intervention on the saved Vanilla train74 run."""
import ast
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from train74 import BANK, LOGS, REPORT, SEEDS, inputs, pct, read


def atoms(task):
    return set(task.split(']', 1)[1].split('[', 1)[0].split('|'))


def plan():
    picks, scores, invalid, results = read(LOGS[1])
    assert not invalid and len(scores) == len(picks) == 74
    pools = {}
    for line in LOGS[1].read_text().splitlines():
        z = line.split(maxsplit=5)
        if z[2:3] == ['pool']:
            pools[int(z[3])] = ast.literal_eval(z[5])
    plans = {}
    for i, row in enumerate(inputs()):
        e = row['extra_info']
        task, status, selected = picks[i]
        assert task == e['task_id'] and status == 'ok'
        assert scores[i] == sum(results[i,s] for s in SEEDS)
        pool = list(e['folders'])
        assert len(set(pool)) == len(pool) == 10
        if i >= 53:
            assert pool == pools[i]
        old = [pool.index(f)+1 for f in selected]
        assert len(set(old)) == len(old)
        target = atoms(task)
        sources = [json.loads((BANK/f/'memory.json').read_text())['task_id'] for f in pool]
        assert task not in sources
        covered = {j: atoms(t) & target for j,t in enumerate(sources,1)}

        def missed(c):
            return target.difference(*(covered[j] for j in c))

        def key(c):
            added = tuple(j for j in c if j not in old)
            return len(missed(c)), len(added), sum(added), added, tuple(j not in c for j in old)

        best = min(combinations(covered, len(old)), key=key)
        additions = iter(j for j in best if j not in old)
        new = [j if j in best else next(additions) for j in old]
        assert sorted(new) == list(best)
        assert (old != new) == (len(missed(old)) > len(missed(new)))
        plans[i] = dict(task=task, opening=e['opening'], pool=pool, old=old, new=new,
                        n=len(target), before=len(target)-len(missed(old)),
                        after=len(target)-len(missed(new)), base=scores[i])
    return plans


LOG = Path('runs/telecom_glm47_vanilla_oracle_train74_steps100.log')
TITLE = 'Vanilla + Coverage Oracle'


def render(text, plans, done):
    changed = [i for i,p in plans.items() if p['old'] != p['new']]
    base = {i:p['base'] for i,p in plans.items()}
    scores = {i:base[i] for i in plans if i not in changed}
    for i in changed:
        if all((i,s) in done for s in SEEDS):
            scores[i] = sum(done[i,s] for s in SEEDS)

    def value(data, ids, four, counts=False):
        if not all(i in data for i in ids):
            return '待测'
        a = sum(data[i] == 4 if four else data[i] for i in ids)
        b = len(ids) * (1 if four else 4)
        return f'{a}/{b}（{pct(a,b)}）' if counts or four else pct(a,b)

    lines = text.splitlines()
    headers = [j for j,line in enumerate(lines) if line.startswith('| 难度 | 训练任务 |')]
    assert len(headers) == 2
    for start in headers:
        four = 'Pass⁴' in lines[start]
        for j in range(start,start+9):
            cols = [x.strip() for x in lines[j].strip('|').split('|')]
            if j == start:
                cell = TITLE
            elif j == start+1:
                cell = '---:'
            else:
                level, subset, count = cols[:3]
                lo,hi = {'Easy':(2,3),'Medium':(4,5),'Hard':(6,9),'总体':(2,9)}[level]
                ids = [i for i,p in plans.items() if lo <= p['n'] <= hi and
                       subset in ('全部','保留' if i < 53 else '过滤')]
                assert len(ids) == int(count) and value(base, ids, four) == cols[3]
                cell = value(scores,ids,four)
            lines[j] = '| ' + ' | '.join(cols[:6]+[cell]) + ' |'

    n = len(changed)
    complete = sum(i in scores for i in changed)
    def coverage(field):
        return f"{sum(plans[i][field]/plans[i]['n'] for i in changed)*100/n:.2f}%"
    full = sum(plans[i]['after']==plans[i]['n'] for i in changed)
    stats = ['<!-- oracle:start -->','## Vanilla + Coverage Oracle · 仅统计替换任务','',
             f'共替换 **{n}/74（{pct(n,74)}）** 题，其中 {full} 题达到完整覆盖，{n-full} 题部分改善。其余 {74-n} 题沿用 Vanilla 四次结果。新增模拟已完成 {len(done)}/{4*n} 次（{complete}/{n} 题）。','',
             '| 方法 | Pass¹ | Pass⁴ | 平均子任务覆盖率 |','|---|---:|---:|---:|']
    for label,data,field in [('Vanilla',base,'before'),(TITLE,scores,'after')]:
        stats.append(f'| {label} | {value(data,changed,False,True)} | {value(data,changed,True)} | {coverage(field)} |')
    if complete == n:
        diff = [scores[i]-base[i] for i in changed]
        stats += ['',f'按每题四次中的成功次数比较，提升 **{sum(d>0 for d in diff)}** 题，持平 **{diff.count(0)}** 题，下降 **{sum(d<0 for d in diff)}** 题。']
    stats += ['', '覆盖率按题平均。每题用所选记忆来源任务的子任务并集与目标子任务取交集，再除以目标子任务数。枚举同一 Top-10 内与 Vanilla 等长的组合，依次最大化覆盖、最小化替换数、最小化新增条目的检索排名之和。同分优先更靠前的新增排名，再优先保留原序列前部。未替换条目位置固定，新条目按排名顺序填空。','',
              f'沿用原开场、执行器、模拟用户、100 步上限和四个种子。此实验检验结构覆盖伪标签的下游表现，未训练 SFT 模型。上表 RL 变化仍以 Vanilla 为基准。[替换与逐次结果日志](../{LOG})','<!-- oracle:end -->','']
    if stats[0] in lines:
        del lines[lines.index(stats[0]):lines.index(stats[-2])+2]
    j = lines.index('## 口径与限制')
    lines[j:j] = stats
    return '\n'.join(lines)+'\n'


def update(plans, done):
    tmp = REPORT.with_suffix('.oracle.tmp')
    tmp.write_text(render(REPORT.read_text(),plans,done))
    tmp.replace(REPORT)


def main():
    from coverage_oracle import trial, g
    assert Path(os.environ['EVAL_LOG']) == LOG
    assert g.runner.MAX_STEPS == 100 and g.reward._trial_seeds(4) == SEEDS
    plans = plan()
    tasks = g.runner._tasks()
    assert all(p['task'] in tasks for p in plans.values())
    g.runner._meta()
    changed = {i:p for i,p in plans.items() if p['old'] != p['new']}
    digest = hashlib.sha256(json.dumps(plans,sort_keys=True).encode()).hexdigest()
    done = {}
    for line in LOG.read_text().splitlines(keepends=True):
        z = line.split()
        if z[2:3] == ['plan_hash']:
            assert z[3] == digest
        if z[2:3] == ['oracle_result'] and line.endswith('\n'):
            i,s,r = map(int,z[3:6])
            assert i in changed and s in SEEDS and r in (0,1)
            done[i,s] = r
    g.log('plan_hash',digest)
    g.log(TITLE,len(changed),'x 4',g.runner.USER_LLM,g.runner.AGENT_LLM,'max_steps',100,'seeds',SEEDS)
    for i,p in changed.items():
        g.log('replace',i,p['task'],p['old'],'->',p['new'],'hits',p['before'],p['after'],'of',p['n'],'pool',p['pool'])
    update(plans,done)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,p in changed.items():
            jobs = {s:pool.submit(trial,i,p,s) for s in SEEDS if (i,s) not in done}
            for s,job in jobs.items():
                done[i,s] = job.result()
            if jobs:
                g.log('task',i,'passed',sum(done[i,s] for s in SEEDS),'progress',len(done),'/',4*len(changed))
                update(plans,done)
    g.log('TRAIN74_COMPLETE',len(done))


if __name__ == '__main__':
    main()
