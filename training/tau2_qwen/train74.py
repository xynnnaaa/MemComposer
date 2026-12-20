"""Supplement MemComposer on 21 excluded tasks or evaluate vanilla on all 74."""
import ast, json, os, fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
from train_eval_report import train_rows, TrainReport, BANK
from memcomposer_prompt import build_messages

ROOT = Path('runs')
OLD = ROOT/'telecom_glm47_train_steps100.log'
LOGS = [ROOT/f'telecom_glm47_{method}_steps100.log' for method in ('train_filtered21','vanilla_train74')]
REPORT = Path('analysis/telecom_train74_vanilla_vs_memcomposer_steps100.md')
SEEDS = [626729,373753,361454,1567]


def inputs():
    rows = train_rows()
    index = np.load(BANK/'index.npz',allow_pickle=True)
    vectors = index['embeddings']
    folders = list(map(str,index['folders']))
    mem = {f:json.loads((BANK/f/'memory.json').read_text()) for f in folders}
    def prompt(query,fs):
        cases = [dict(text=(BANK/f/'digest.txt').read_text().strip()) for f in fs]
        return build_messages(query,cases,domain='telecom',template='qwen')
    official = json.loads(Path('tau2-bench/data/tau2/domains/telecom/split_tasks.json').read_text())['train']
    for row in rows:
        e = row['extra_info']
        assert prompt(e['opening'],e['folders']) == row['prompt']
    keep = {r['extra_info']['task_id'] for r in rows}
    for t in official:
        if t in keep:
            continue
        f = min(f for f in folders if mem[f]['task_id']==t)
        query = mem[f]['retrieval_key']['text']
        assert query==mem[f]['user_turns'][0]
        pool=[]
        for j in np.argsort(-(vectors @ vectors[folders.index(f)]),kind='stable'):
            other=folders[j]
            src=mem[other]['task_id']
            if src!=t and sum(mem[a]['task_id']==src for a in pool)<2:
                pool.append(other)
            if len(pool)==10:
                break
        assert len(pool)==10
        rows.append(dict(prompt=prompt(query,pool),extra_info=dict(task_id=t,opening=query,folders=pool,origin=f)))
    assert len(rows)==74 and {r['extra_info']['task_id'] for r in rows}==set(official)
    return rows


def read(path):
    picks, scores, invalid, results = {},{},set(),{}
    if path.exists():
        for line in path.read_text().splitlines(keepends=True):
            if not line.endswith('\n'): continue
            z=line.split()
            if len(z)<5:continue
            if z[2:4]==['resume','task']:
                scores={i:x for i,x in scores.items() if i<int(z[4])}
                invalid={i for i in invalid if i<int(z[4])}
            if z[2]=='selection':
                picks[int(z[3])]=(z[4],z[5],ast.literal_eval(line.split(maxsplit=6)[6]))
            if z[2]=='task':
                i=int(z[3])
                if int(z[9]):
                    invalid.add(i)
                    scores[i]=0
                elif int(z[7])==4:
                    scores[i]=int(z[5])
            if z[2]=='result':
                results[int(z[3]),int(z[4])]=int(float(z[11]))
    return picks,scores,invalid,results


def pct(a,b):
    return str((Decimal(a)*100/b).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))+'%'


def report(rows):
    with OLD.open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        _,base,bad,_=read(OLD)
        _,extra,bad2,_=read(LOGS[0])
        _,v,badv,_=read(LOGS[1])
        assert set(base)==set(range(53)) and sum(base.values())==132
        r=base|extra
        def level(row):
            k=row['extra_info']['task_id'].count('|')+1
            return 'Easy' if k<=3 else 'Medium' if k<=5 else 'Hard'
        lines=['# Telecom 官方训练集 · Vanilla 与 MemComposer（100 步）','',
               f'已评 Vanilla {len(v)}/74 题，MemComposer {len(r)}/74 题（复用 53 题，补测 {len(extra)}/21 题）。各组跑完后显示该组成绩。','',
               f'无效任务按 0/4 计入，Vanilla {len(badv)} 题 {sorted(badv)}，MemComposer {len(bad|bad2)} 题 {sorted(bad|bad2)}。编号从 0 开始，前 53 题沿用原日志。','',
               'Pass¹ 为单次成功率，Pass⁴ 为四次全胜的任务比例。RL 变化按 MemComposer 减 Vanilla 计算，单位为百分点。']
        def delta(x,n):
            return format((Decimal(x)*100/n).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP),'+.2f')
        def groups(name,idx):
            return [i for i in idx if name=='总体' or level(rows[i])==name]
        for metric,den,tests in [('Pass¹',4,[(5,76),(1,48),(7,36),(13,160)]),
                                 ('Pass⁴',1,[(-1,19),(-1,12),(1,9),(-1,40)])]:
            def total(d,ids):
                if all(i in d for i in ids):
                    return sum(d[i] if den==4 else int(d[i]==4) for i in ids)
            def gain(ids):
                a,b=total(v,ids),total(r,ids)
                return '—' if None in (a,b) else delta(b-a,den*len(ids))
            def value(d,ids):
                x=total(d,ids)
                if x is None: return '—'
                rate=pct(x,den*len(ids))
                return rate if den==4 else f'{x}/{len(ids)}（{rate}）'
            lines+=['',f'## {metric} · 官方训练集','',
                    f'| 难度 | 训练任务 | 题数 | Vanilla {metric} | MemComposer {metric} | RL 变化（百分点） |',
                    '|---|---|---:|---:|---:|---:|']
            for name in ('Easy','Medium','Hard','总体'):
                subsets=[('全部',range(74))] if name=='总体' else [('保留',range(53)),('过滤',range(53,74))]
                for label,idx in subsets:
                    ids=groups(name,idx)
                    lines.append(f'| {name} | {label} | {len(ids)} | {value(v,ids)} | {value(r,ids)} | {gain(ids)} |')
            lines+=['',f'### {metric} · 训练与测试的 RL 变化（百分点）','',
                    '测试数据来自[同配置的 40 题对照](telecom_vanilla_vs_memcomposer_steps100.md)。','',
                    '| 难度 | 训练保留组 | 训练过滤组 | 测试集 |','|---|---:|---:|---:|']
            for name,test in zip(('Easy','Medium','Hard','总体'),tests):
                lines.append(f'| {name} | {gain(groups(name,range(53)))} | {gain(groups(name,range(53,74)))} | {delta(*test)} |')
        lines+=['','## 口径与限制','',
                '- 两组均使用 Qwen3-4B-Instruct-2507 执行、GLM-4.7 模拟用户。每题贪心选择一次，四个种子相同。只有 MemComposer 的选择器使用 Telecom LoRA。',
                '- 保留组沿用 train.parquet 的 opening_sample=0 和排名 1–10。过滤组缺少发布的候选，按官方 train 顺序追加。使用各题最早保留轨迹的用户开场白及其已有文档向量，在同一索引按余弦检索，排除同题，每个来源最多两条。两组模型共享输入。重建查询没有额外的检索指令，和原预计算检索有差异。',
                '- 解析失败计零，未完成的模拟不算失败。保留组经过筛选，过滤组也可能为记忆库贡献案例。比较两组及测试集的 RL 增益可以提示泛化差异，任务组成、开场与检索差异仍可能影响结果，无法单独识别过拟合或难度的因果贡献。',
                '', ' · '.join(f'[{p.stem}](../{p})' for p in [OLD,*LOGS])]
        tmp=REPORT.with_suffix('.tmp')
        tmp.write_text('\n'.join(lines)+'\n')
        tmp.replace(REPORT)


def main():
    import glm_telecom as g
    from time import sleep
    g.sock.close()
    rows=inputs()
    assert g.runner.MAX_STEPS==100 and g.reward._trial_seeds(4)==SEEDS
    assert all(row['extra_info']['task_id'] in g.runner._tasks() for row in rows)
    g.runner._meta()
    ids=list(range(74)) if g.VANILLA else list(range(53,74))
    path=LOGS[int(g.VANILLA)]
    assert Path(os.environ['EVAL_LOG'])==path
    picks,scores,invalid,results=read(path)
    g.log('Telecom',len(ids),'x 4',g.SELECTOR,g.runner.USER_LLM,g.runner.AGENT_LLM,'max_steps',100,'seeds',SEEDS)
    tok=g.AutoTokenizer.from_pretrained(os.environ['MODEL'])
    pending=[i for i in ids if i not in picks]
    for offset in range(0,len(pending),4):
        batch=pending[offset:offset+4]
        replies=g.select([rows[i] for i in batch],tok)
        for j,i in enumerate(batch):
            e=rows[i]['extra_info']
            nums,status=g.reward.read_answer(replies[j],range(1,11))
            picks[i]=(e['task_id'],status,[e['folders'][k-1] for k in nums])
            if 'origin' in e:
                g.log('pool',i,e['origin'],e['folders'])
            g.log('selection',i,*picks[i])
    report(rows)
    def trial(i,seed):
        e=rows[i]['extra_info']
        for attempt in range(2):
            g.log('start',i,seed)
            try:
                out=g.runner.run_one(e['task_id'],e['opening'],picks[i][2],seed,None,100)
                assert out['reward'] in (0,1)
            except Exception as exc:
                g.log('trial error',i,seed,type(exc).__name__,getattr(exc,'status_code',None))
                if attempt: raise RuntimeError('Incomplete simulation, resume after checking API') from None
                sleep(3)
                continue
            g.log('result',i,seed,out['termination'],'messages',out['n_messages'],'user_tools',out['user_tool_calls'],'reward',out['reward'],out['reward_breakdown'])
            return int(out['reward'])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in ids:
            if i in scores:continue
            tid,status,folders=picks[i]
            assert tid==rows[i]['extra_info']['task_id'] and set(folders)<=set(rows[i]['extra_info']['folders'])
            fail=int(status!='ok')
            if not fail:
                jobs={s:pool.submit(trial,i,s) for s in SEEDS if (i,s) not in results}
                for s,job in jobs.items():results[i,s]=job.result()
            scores[i]=0 if fail else sum(results[i,s] for s in SEEDS)
            g.log('task',i,'passed',scores[i],'valid',0 if fail else 4,'parse_failed',fail,'reward',scores[i]/4,'progress',len(scores),'/',len(ids))
            report(rows)
    g.log('TRAIN74_COMPLETE',pct(sum(scores.values()),4*len(ids)))


if __name__=='__main__':
    main()
