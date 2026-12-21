"""Evaluate Top-1, SFT or RL with the same Telecom executor as the baselines."""
import ast
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from pyarrow import parquet
import torch
from torch.utils.data import DataLoader

from . import DATA, WORK
from .data import EmbeddingCache, load_rows
from .model import SegmentPointerPolicy


@torch.inference_mode()
def plan(path=Path('memory_selector/checkpoint/best_validation_loss.ckpt'), *, rl=False):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    model = SegmentPointerPolicy()
    model.load_state_dict(ckpt['selector_state_dict'])
    model.eval()
    cache = EmbeddingCache(WORK / 'embeddings.npz')
    rows = load_rows(WORK / 'data', 'test')
    selected = []
    for batch, _ in DataLoader(rows, batch_size=32, collate_fn=cache.collate):
        selected.extend(model(**batch).sets())
    official = parquet.read_table(DATA / 'training/tau2/qwen/telecom/val.parquet').to_pylist()
    assert len(official) == len(rows) == 40
    plans = {}
    for i, (row, original, ids) in enumerate(zip(rows, official, selected, strict=True)):
        e = original['extra_info']
        assert all(row[key] == e[key] for key in ('task_id', 'opening', 'folders'))
        assert ids and e['n_trials'] == 4 and not set(e['source_task_ids']) & {e['task_id']}
        plans[i] = dict(task=e['task_id'], opening=e['opening'], pool=e['folders'],
                        new=[j+1 for j in ids])
    return plans, ckpt['step' if rl else 'epoch']


def top1_plan():
    rows = parquet.read_table(DATA / 'training/tau2/qwen/telecom/val.parquet').to_pylist()
    official = json.loads(Path('tau2-bench/data/tau2/domains/telecom/split_tasks.json').read_text())
    assert len(rows) == 40 and {r['extra_info']['task_id'] for r in rows} == set(official['test'])
    plans = {}
    for i, row in enumerate(rows):
        e = row['extra_info']
        assert e['rank_offset'] == 0 and len(e['folders']) == 10 and e['n_trials'] == 4
        assert set(e['source_task_ids']) <= set(official['train'])
        plans[i] = dict(task=e['task_id'], opening=e['opening'], pool=e['folders'], new=[1])
    return plans


def sft_matches(plans, seeds):
    """Validate the original SFT inputs against its logged plan before reusing trials."""
    root = Path('memory_selector/runfile')
    data = (root / 'test40_best_validation_loss_steps100.log').read_text().splitlines()
    predictions = [json.loads(l) for l in (root / 'test40_best_validation_loss.jsonl').read_text().splitlines()]
    original, results, selections = {}, {}, {}
    for line in data:
        z = line.split()
        if z[2:3] == ['oracle_result']:
            key = int(z[3]), int(z[4])
            assert key not in results and z[5] in ('0','1')
            results[key] = line.split(maxsplit=5)[5]
        if z[2:3] == ['selection']:
            selections[int(z[3])] = (z[4], ast.literal_eval(line.split(maxsplit=6)[6]))
    assert len(predictions) == len(plans) == 40
    assert set(results) == {(i, seed) for i in plans for seed in seeds}
    assert any('SFT best_validation_loss epoch 43' in l and
               f'max_steps 100 seeds {seeds}' in l and
               'openai/glm-4.7 openai/Qwen3-4B-Instruct-2507' in l for l in data)
    for i,p in plans.items():
        r = predictions[i]
        assert (r['task_id'], r['opening']) == (p['task'], p['opening'])
        assert selections[i] == (p['task'], r['folders'])
        assert r['folders'] == [p['pool'][j] for j in r['indices']]
        original[i] = dict(p, new=[j+1 for j in r['indices']])
    digest = hashlib.sha256(json.dumps(original,sort_keys=True).encode()).hexdigest()
    assert any(l.endswith('plan_hash '+digest) for l in data)
    return {(i,s):value for (i,s),value in results.items() if original[i] == plans[i]}


def main():
    if os.environ.get('TEST_SELECTOR') == 'top1':
        plans, label = top1_plan(), 'Top-1 Retrieval'
    elif os.environ.get('TEST_SELECTOR') == 'rl':
        path = Path(os.environ['RL_CHECKPOINT'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != os.environ['RL_SHA256']:
            raise ValueError("RL checkpoint changed before evaluation")
        plans, step = plan(path, rl=True)
        label = f'RL step {step} sha256 {os.environ["RL_SHA256"]}'
    else:
        plans, epoch = plan()
        label = f'SFT best_validation_loss epoch {epoch}'
    from coverage_oracle import trial, g
    from train74 import SEEDS, pct
    assert g.runner.MAX_STEPS == 100 and g.reward._trial_seeds(4) == SEEDS
    tasks = g.runner._tasks()
    assert all(p['task'] in tasks for p in plans.values())
    g.runner._meta()
    digest = hashlib.sha256(json.dumps(plans, sort_keys=True).encode()).hexdigest()
    done = {}
    for line in Path(os.environ['EVAL_LOG']).read_text().splitlines(keepends=True):
        z = line.split()
        if z[2:3] == ['plan_hash']:
            assert z[3] == digest
        if z[2:3] == ['oracle_result'] and line.endswith('\n'):
            i,s,r = map(int,z[3:6])
            assert i in plans and s in SEEDS and r in (0,1)
            done[i,s] = r
    g.log('plan_hash',digest)
    g.log(label,'40 x 4',g.runner.USER_LLM,
          g.runner.AGENT_LLM,'max_steps',100,'seeds',SEEDS,'done',len(done))
    for i,p in plans.items():
        g.log('selection',i,p['task'],'ok',[p['pool'][j-1] for j in p['new']])
    if os.environ.get('TEST_SELECTOR') == 'top1':
        matches = sft_matches(plans, SEEDS)
        g.log('reuse_sft', 'best_validation_loss epoch 43', len(matches), 'trials',
              'tasks', sorted({i for i,s in matches}))
        for (i,s),value in sorted(matches.items()):
            if (i,s) in done:
                assert done[i,s] == int(value.split()[0])
                continue
            g.log('oracle_result',i,s,value,'source=sft_best_validation_loss')
            done[i,s] = int(value.split()[0])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,p in plans.items():
            jobs = {s:pool.submit(trial,i,p,s) for s in SEEDS if (i,s) not in done}
            for s,job in jobs.items():
                done[i,s] = job.result()
            if jobs or (os.environ.get('TEST_SELECTOR') == 'top1' and (i,SEEDS[0]) in matches):
                g.log('task',i,'passed',sum(done[i,s] for s in SEEDS),'progress',len(done),'/',160,
                      'source', 'live' if jobs else 'sft_best_validation_loss')
    assert len(done) == 160
    g.log('TEST40_COMPLETE','Pass1',pct(sum(done.values()),160),
          'Pass4',pct(sum(all(done[i,s] for s in SEEDS) for i in plans),40))


if __name__ == '__main__':
    main()
