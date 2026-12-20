"""Evaluate one held-fixed training prompt per task with the test protocol."""
from pathlib import Path
import json
from statistics import mean
from pyarrow import parquet

REPORT = Path('analysis/telecom_train_vs_test_steps100.md')
BANK = Path('data/tau2/memory_banks/qwen/telecom')
NAMES = ['Easy（2–3）', 'Medium（4–5）', 'Hard（6–9）', '总体']


def train_rows():
    data = parquet.read_table('data/training/tau2/qwen/telecom/train.parquet').to_pylist()
    rows = []
    for row in data:
        e = row['extra_info']
        if e['opening_sample'] != 0 or e['rank_offset'] != 0:
            continue
        assert len(set(e['folders'])) == 10
        for f in e['folders']:
            assert json.loads((BANK/f/'memory.json').read_text())['task_id'] != e['task_id']
        e.update(n_trials=4, is_eval=1)
        rows.append(row)
    assert len(rows) == len({r['extra_info']['task_id'] for r in rows}) == 53
    return rows


def groups(rows):
    out = [[], [], [], list(range(len(rows)))]
    for i,row in enumerate(rows):
        count = row['extra_info']['task_id'].count('|') + 1
        out[0 if count <= 3 else 1 if count <= 5 else 2].append(i)
    return out


def metrics(scores, ids):
    return mean(scores[i] for i in ids), mean(scores[i] == 1 for i in ids)


class TrainReport:
    def __init__(self, test, restore):
        _, done = restore(test, 'runs/telecom_glm47.log')
        assert len(done) == 40 and all(n == 4 and not f for _, n, f in done)
        self.test = [s for s, _, _ in done]
        self.test_groups = groups(test)
        assert sum(self.test) == 22

    def set_selection(self, rows, answers, parse):
        self.train_groups = groups(rows)
        assert list(map(len, self.train_groups)) == [27, 18, 8, 53]
        self.ks = [len(parse(a, range(1,11))[0]) for a in answers]

    def write(self, scores, valid, failed):
        n = len(scores)
        clean = valid + 4*failed == 4*n
        lines = ['# Telecom · MemComposer 训练集与测试集对比（100 步）','',
                 f'训练集已评 {n}/53 题，有效试验 {valid}/212，无效任务 {failed} 题（选择解析失败，按 0/4 计）。测试集已完成 40 题、160 次试验。',
                 '训练集按已完成任务统计，分组未跑完时仅显示阶段成绩，完成整组后计算差值。' if n<53 else '',
                 '', '| 难度 | 训练已评 / 总题数 | 测试题数 | 训练 Pass¹ | 测试 Pass¹ | 训练减测试（百分点） | 训练 Pass⁴ | 测试 Pass⁴ | 训练平均选入条数 |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name, train, test in zip(NAMES,self.train_groups,self.test_groups):
            ids = [i for i in train if i < n]
            t1,t4 = metrics(self.test,test)
            a=b=diff='—'
            if ids and clean:
                x,y = metrics(scores,ids)
                a,b = f'{x:.2%}',f'{y:.2%}'
                if len(ids)==len(train):
                    diff=f'{100*(x-t1):+.2f}'
            k = mean(self.ks[i] for i in train)
            lines.append(f'| {name} | {len(ids)}/{len(train)} | {len(test)} | {a} | {t1:.2%} | {diff} | {b} | {t4:.2%} | {k:.2f} |')
        if not clean:
            lines.append('存在缺失试验或解析错误，暂不汇总训练成绩。')
        if n == 53 and clean:
            lines += ['',f'训练集共成功 {round(sum(scores)*4)}/212 次，四次全胜 {scores.count(1)}/53 题。测试集成功 88/160 次，四次全胜 9/40 题。']
        lines += ['','## 评测口径','',
                  '- 使用已发布的 Telecom RL LoRA 选择记忆，由原始 Qwen3-4B-Instruct-2507 执行，GLM-4.7 模拟用户。每题贪心选一次，固定选择运行四次，种子为 626729、373753、361454、1567。',
                  '- 从训练数据的 424 行中按任务取 opening_sample=0、rank_offset=0 的 Top-10，逐条排除同题记忆。平均选入条数按全组统计。测试成绩来自已完成的 100 步日志。',
                  '- Pass¹ 为平均成功率，Pass⁴ 为四次全部成功的任务占比。难度按原子子任务数划分。53 题经过训练前筛选，两组任务分布不同，差距不能单独证明过拟合。',
                  '', '[训练集评测日志](../runs/telecom_glm47_train_steps100.log) · [测试集评测日志](../runs/telecom_glm47.log)']
        tmp = REPORT.with_suffix('.tmp')
        tmp.write_text('\n'.join(lines)+'\n')
        tmp.replace(REPORT)
