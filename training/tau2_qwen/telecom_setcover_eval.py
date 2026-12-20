"""Set Cover on the released Telecom evaluation rows."""
import json
from pathlib import Path
from pyarrow import parquet
from train74 import BANK, SEEDS, pct
from train74_setcover import atoms, choose, evaluate

LOG = Path('runs/telecom_glm47_setcover_test40_steps100.log')
REPORT = Path('analysis/telecom_vanilla_vs_memcomposer_steps100.md')


def plan():
    rows = parquet.read_table('data/training/tau2/qwen/telecom/val.parquet').to_pylist()
    split = json.loads(Path('tau2-bench/data/tau2/domains/telecom/split_tasks.json').read_text())
    train = set(split['train'])
    assert len(rows)==40 and {r['extra_info']['task_id'] for r in rows}==set(split['test'])
    plans = {}
    for i,r in enumerate(rows):
        e = r['extra_info']
        task, pool = e['task_id'], list(e['folders'])
        assert len(set(pool))==len(pool)==10 and e['n_trials']==4
        sources = [json.loads((BANK/f/'memory.json').read_text())['task_id'] for f in pool]
        assert set(sources)<=train and task not in sources
        target = atoms(task)
        ranks, missing = choose(target,sources)
        plans[i] = dict(task=task,opening=e['opening'],pool=pool,new=ranks,
                        n=len(target),missing=missing)
    return plans


def render(text,plans,done):
    lines = text.splitlines()
    h = next(j for j,l in enumerate(lines) if l.startswith('| 分组 | 已评 / 总题数 |'))
    scores = {i:sum(done[i,s] for s in SEEDS) for i in plans if all((i,s) in done for s in SEEDS)}
    groups = [[i for i,p in plans.items() if lo<=p['n']<=hi] for lo,hi in [(2,3),(4,5),(6,9),(2,9)]]
    groups.append([i for i,p in plans.items() if not p['missing'] and len(p['new'])>1])
    assert list(map(len,groups))==[19,12,9,40,22]
    values = [['Set Cover Pass¹','Set Cover Pass⁴'],['---:','---:']]
    for ids in groups:
        n=len(ids)
        values.append([pct(sum(scores[i] for i in ids),4*n),pct(sum(scores[i]==4 for i in ids),n)]
                      if all(i in scores for i in ids) else ['待测','待测'])
    for j,extra in enumerate(values,h):
        cols = [x.strip() for x in lines[j].strip('|').split('|')]
        assert len(cols) in (7,9)
        lines[j]='| '+' | '.join(cols[:7]+extra)+' |'
    label='[Set Cover 日志]'
    note=f'{label}(../{LOG}) · 已完成 {len(scores)}/40 题。Set Cover 使用目标任务的真实子任务标签，按训练集相同规则从原 Top-10 中选取达到最大覆盖率的最少记忆。各组完成后显示成绩。'
    if any(l.startswith(label) for l in lines):
        lines[next(j for j,l in enumerate(lines) if l.startswith(label))]=note
    else:
        lines[h+7:h+7]=['',note]
    return '\n'.join(lines)+'\n'


def update(plans,done):
    tmp=REPORT.with_suffix('.setcover.tmp')
    tmp.write_text(render(REPORT.read_text(),plans,done))
    tmp.replace(REPORT)


if __name__=='__main__':
    evaluate(plan,LOG,update,'TEST40_COMPLETE')
