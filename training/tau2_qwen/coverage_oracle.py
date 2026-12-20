"""Telecom coverage diagnostic. Run via run_oracle_telecom.sh."""
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import glm_telecom as g

g.sock.close()  # Call the same simulator in-process, without the HTTP transport.
BASE = Path('runs/telecom_glm47.log')
BANK = Path('data/tau2/memory_banks/qwen/telecom')
REPORT = Path('analysis/telecom_coverage_oracle_steps100.md')
SEEDS = g.reward._trial_seeds(4)


def atoms(task):
    return set(task.split(']', 1)[1].split('[', 1)[0].split('|'))


def plan():
    rows = g.parquet.read_table('data/training/tau2/qwen/telecom/val.parquet').to_pylist()
    answers, scores = g.restore(rows, BASE)
    assert len(scores) == len(rows) == 40 and g.runner.MAX_STEPS == 100
    assert SEEDS == [626729, 373753, 361454, 1567]
    assert f'{g.runner.USER_LLM} {g.runner.AGENT_LLM} selector=tau2_qwen_telecom seeds {SEEDS} max_steps 100' in BASE.read_text().splitlines()[0]
    result = {}
    for i, row in enumerate(rows):
        e = row['extra_info']
        pool = list(e['folders'])
        assert len(set(pool)) == len(pool) == 10 and e['n_trials'] == 4
        old, status = g.reward.read_answer(answers[i], range(1, 11))
        assert status == 'ok' and len(old) == len(set(old))
        target = atoms(e['task_id'])
        source = {j: atoms(json.loads((BANK / f / 'memory.json').read_text())['task_id'])
                  for j, f in enumerate(pool, 1)}

        def missing(indices):
            return target.difference(*(source[j] for j in indices))

        if missing(source) or not missing(old):
            continue
        full = [c for c in combinations(source, len(old)) if not missing(c)]

        def ranking(c):
            added = tuple(j for j in c if j not in old)
            return len(added), sum(added), added, tuple(j not in c for j in old)

        best = min(full, key=ranking)
        added = iter(j for j in best if j not in old)
        new = [j if j in best else next(added) for j in old]
        assert sorted(new) == list(best) and not missing(new)
        score, valid, failed = scores[i]
        assert valid == 4 and not failed
        result[i] = dict(task=e['task_id'], opening=e['opening'], pool=pool,
                         old=old, new=new, count=len(full), missing=sorted(missing(old)),
                         baseline=int(score * 4))
    assert list(result) == [0, 1, 3, 4, 6, 13, 15, 18, 27, 30, 34, 35, 37, 38, 39], list(result)
    assert sum(p['baseline'] for p in result.values()) == 25
    assert sum(p['baseline'] == 4 for p in result.values()) == 1
    assert sum(len(p['old']) for p in result.values()) == 65
    return result


def report(tasks, done):
    scores = {i: sum(done[i, s] for s in SEEDS) for i in tasks if all((i, s) in done for s in SEEDS)}
    a = sum(scores.values())
    b = sum(v == 4 for v in scores.values())
    complete = len(scores) == 15
    metrics = f'{a}/60（{a/60:.2%}） | {b}/15（{b/15:.2%}）' if complete else '待测 | 待测'
    lines = ['# Telecom 同条数 Coverage Oracle 对照实验', '',
             f'已完成 {len(done)}/60 次有效试验。仅纳入 Top-10 完整覆盖、MemComposer 选后有遗漏的 15 题。', '',
             '| 方法 | 任务数 | 完整覆盖率 | Pass¹ | Pass⁴ |', '|---|---:|---:|---:|---:|',
             '| MemComposer | 15 | 0% | 25/60（41.67%） | 1/15（6.67%） |',
             f'| Coverage Oracle | 15 | 100% | {metrics} |', '']
    if complete:
        delta = [v - tasks[i]['baseline'] for i, v in scores.items()]
        summary = (f'Pass¹ 变化 {(a-25)/60*100:+.2f} 个百分点，Pass⁴ 变化 {(b-1)/15*100:+.2f} 个百分点。'
                   f'按每题四次成功数比较，提升 {sum(d>0 for d in delta)} 题，持平 {delta.count(0)} 题，下降 {sum(d<0 for d in delta)} 题。')
        lines.extend([summary, ''])
        g.log('Oracle', metrics, summary)
    lines.extend(['基线来自 `runs/telecom_glm47.log`。两组均为 Qwen3-4B-Instruct-2507 执行、GLM-4.7 模拟用户，最多 100 步。'
                  f'每题复用同一选择，种子为 {SEEDS}。Pass¹ 为成功次数占比，Pass⁴ 为四次全成功的任务占比。', '',
                  '按任务 ID 中的原子子任务名精确匹配，忽略问题类型和 persona。枚举等条数组合，完整覆盖后优先保留最多原记忆，'
                  '再最小化新增项排名之和、按新增排名字典序择优、优先保留原序靠前项。保留项位置不变，按检索顺序填空。'
                  '两组各选 65 条，条数相同不代表 token 数相同。结构覆盖不保证内容有效或性能最优。此对照只针对这 15 题，仍存在模拟随机性。', '',
                  '任务编号从 0 开始，候选排名从 1 开始。可行数是完全覆盖的同条数组合数。', '',
                  '| 任务 | k | 原选择 | Oracle | 可行数 | 原遗漏 | 基线成功 | Oracle 成功 | 成功次数变化 |',
                  '|---:|---:|---|---|---:|---|---:|---:|---:|'])
    for i, p in tasks.items():
        v = scores.get(i)
        change = '待测' if v is None else f"{v-p['baseline']:+d}"
        lines.append(f"| {i} | {len(p['old'])} | {p['old']} | {p['new']} | {p['count']} | {', '.join(p['missing'])} | {p['baseline']}/4 | {str(v)+'/4' if v is not None else '待测'} | {change} |")
    tmp = REPORT.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(REPORT)


def trial(i, p, seed):
    folders = [p['pool'][j-1] for j in p['new']]
    for attempt in range(2):
        g.log('start', i, seed, 'attempt', attempt+1)
        try:
            r = g.runner.run_one(p['task'], p['opening'], folders, seed, None, 100)
            assert r['reward'] in (0, 1)
        except Exception as exc:
            g.log('error', i, seed, type(exc).__name__, getattr(exc, 'status_code', None))
            if attempt:
                raise RuntimeError('Trial failed twice, resume from log') from None
            time.sleep(2)
            continue
        score = int(r['reward'])
        g.log('oracle_result', i, seed, score, r['termination'], 'messages', r['n_messages'],
              'user_tools', r['user_tool_calls'], r['reward_breakdown'])
        return score


def main():
    tasks = plan()
    assert g.runner.AGENT_BASES[0] == 'http://127.0.0.1:18221/v1'
    digest = hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest()
    done = {}
    for line in Path(os.environ['ORACLE_LOG']).read_text().splitlines():
        parts = line.split()
        if parts[2:3] == ['plan_hash']:
            assert parts[3] == digest
        if parts[2:3] == ['oracle_result']:
            i, seed, score = map(int, parts[3:6])
            assert i in tasks and seed in SEEDS and (i, seed) not in done and score in (0, 1)
            done[i, seed] = score
    g.log('plan_hash', digest, g.runner.USER_LLM, g.runner.AGENT_LLM, 'max_steps 100 seeds', SEEDS, 'resume', len(done))
    if not done:
        for i, p in tasks.items():
            g.log('selection', i, p['task'], p['old'], '->', p['new'], 'full', p['count'], 'pool', p['pool'])
    report(tasks, done)
    g.runner._tasks()
    g.runner._meta()
    with ThreadPoolExecutor(max_workers=2) as executor:
        for i, p in tasks.items():
            jobs = {s: executor.submit(trial, i, p, s) for s in SEEDS if (i, s) not in done}
            if not jobs:
                continue
            for s, future in jobs.items():
                done[i, s] = future.result()
            g.log('task', i, 'baseline', p['baseline'], 'oracle', sum(done[i,s] for s in SEEDS), 'progress', len(done), '/ 60')
            report(tasks, done)
    assert len(done) == 60
    g.log('ORACLE_COMPLETE')


if __name__ == '__main__':
    main()
