"""Paired evaluation against completed 100-step MemComposer trials."""
from pathlib import Path
from statistics import mean
import json

REPORT = Path('analysis/telecom_vanilla_vs_memcomposer_steps100.md')
BANK = Path('data/tau2/memory_banks/qwen/telecom')


def atoms(t):
    return set(t.split(']', 1)[1].split('[', 1)[0].split('|'))


class Comparison:
    def __init__(self, rows, answers, restore, parse):
        baseline, done = restore(rows, 'runs/telecom_glm47.log')
        assert len(done) == len(rows) == len(answers) == 40
        assert all(n == 4 and not f for _, n, f in done)
        self.rl = [v for v, _, _ in done]
        assert sum(self.rl) == 22
        self.groups = {g: [] for g in ('Easy（2–3）', 'Medium（4–5）', 'Hard（6–9）')}
        self.picks = [[], []]
        self.joint = []
        self.invalid = []
        bank = {}
        for i, row in enumerate(rows):
            e = row['extra_info']
            t = atoms(e['task_id'])
            size = len(t)
            group = list(self.groups)[0 if size <= 3 else 1 if size <= 5 else 2]
            self.groups[group].append(i)
            pool = []
            for folder in e['folders']:
                if folder not in bank:
                    bank[folder] = atoms(json.loads((BANK/folder/'memory.json').read_text())['task_id'])
                pool.append(bank[folder])
            assert len(pool) == 10
            if not t.difference(*pool) and not any(t <= a for a in pool):
                self.joint.append(i)
            for dest, answer in zip(self.picks, (answers[i], baseline[i])):
                ids, status = parse(answer, range(1, 11))
                if status != 'ok':
                    self.invalid.append(i)
                coverage = 1 - len(t.difference(*(pool[j-1] for j in ids))) / size
                dest.append((ids, coverage))
        assert len(self.joint) == 22 and sum(len(p) for p, _ in self.picks[1]) == 188
        self.groups['总体'] = list(range(40))
        self.groups['必须联合覆盖'] = self.joint

    def write(self, scores, valid, failed):
        n = len(scores)
        lines = ['# Telecom · Vanilla Selector 与 MemComposer（100 步）', '',
                 f'Vanilla 已评 {n}/40 题，有效试验 {valid}/160，选择无效任务 {failed} 题（选择解析失败，按 0/4 计）。'
                 '性能只比较两边已评的相同任务，未完成时各组结果为阶段值。', '',
                 '两组使用相同的固定开场、Top-10 候选和提示词。Vanilla 使用原始 Qwen3-4B-Instruct-2507，'
                 'MemComposer 使用 Telecom RL LoRA。每题贪心选择一次，原始 Qwen3-4B 执行，GLM-4.7 模拟用户，'
                 '四次试验种子为 626729、373753、361454、1567。按 Task ID 原子子任务数分组，忽略 persona。', '',
                 '## 下游表现', '',
                 '| 分组 | 已评 / 总题数 | Vanilla Pass¹ | MemComposer Pass¹ | RL 变化（百分点） | Vanilla Pass⁴ | MemComposer Pass⁴ |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for name, ids in self.groups.items():
            ix = [i for i in ids if i < n]
            prefix = f'| {name} | {len(ix)}/{len(ids)} |'
            if not ix or valid + 4*failed != n * 4:
                lines.append(prefix + ' — | — | — | — | — |')
                continue
            v, r = [mean(a[i] for i in ix) for a in (scores, self.rl)]
            x, y = [mean(a[i] == 1 for i in ix) for a in (scores, self.rl)]
            lines.append(prefix + f' {v:.2%} | {r:.2%} | {(r-v)*100:+.2f} | {x:.2%} | {y:.2%} |')
        if valid + 4*failed != n*4:
            lines.append('存在缺失试验或解析错误，暂不汇总成绩。')
        elif n:
            up = sum(self.rl[i] > s for i,s in enumerate(scores))
            down = sum(self.rl[i] < s for i,s in enumerate(scores))
            lines += ['', f'按每题成功次数比较，MemComposer 提升 {up} 题，持平 {n-up-down} 题，下降 {down} 题。']
        lines += ['', '## 记忆选择行为（全部 40 题）', '',
                  '每格先列 Vanilla，再列 MemComposer。结构覆盖按来源任务标签并集计算，不能保证实际解决了对应故障。'
                  '必须联合覆盖的 22 题是总体的子集，单条候选均不够，但 Top-10 联合可完整覆盖。', '',
                  '| 分组 | 题数 | 平均条数 | 平均子任务覆盖率 | 完整覆盖题数 | 两组选择集合相同 |',
                  '|---|---:|---:|---:|---:|---:|']
        if self.invalid:
            lines.append(f'解析异常任务 {self.invalid}，暂不汇总选择。')
        else:
            for name, ix in self.groups.items():
                a,b = self.picks
                k = ' / '.join(f'{mean(len(p[i][0]) for i in ix):.2f}' for p in (a,b))
                cov = ' / '.join(f'{mean(p[i][1] for i in ix):.2%}' for p in (a,b))
                full = ' / '.join(str(sum(p[i][1]==1 for i in ix)) for p in (a,b))
                same = sum(set(a[i][0])==set(b[i][0]) for i in ix)
                lines.append(f'| {name} | {len(ix)} | {k} | {cov} | {full} | {same} |')
        lines += ['', 'Pass¹ 为平均成功率，Pass⁴ 为四次全胜的任务比例。RL 变化按 MemComposer 减 Vanilla 计算。'
                  '两次评测有模拟波动，组内任务数有限。', '',
                  '[Vanilla 日志](../runs/telecom_glm47_vanilla_steps100.log) · [MemComposer 日志](../runs/telecom_glm47.log)']
        tmp = REPORT.with_suffix('.tmp')
        tmp.write_text('\n'.join(lines)+'\n')
        tmp.replace(REPORT)
