"""Telecom-only evaluation against a running vLLM server. See local_telecom.sh."""
import os
import sys
import time
from threading import Lock
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import mean

import requests
from loguru import logger
from pyarrow import parquet
from transformers import AutoTokenizer

import tau2_runner as runner
from memcomposer.reward import _trial_seeds, read_answer


_log_lock = Lock()


def log(*args):
    with _log_lock:
        print(time.strftime('%F %T'), *args, flush=True)


def main(stage):
    # Local inference has no API price in LiteLLM. Keep actual simulation errors.
    logger.remove()
    logger.add(sys.stderr, level='ERROR', filter=lambda r: r['function'] != 'get_response_cost')
    started = time.monotonic()
    assert runner.DOMAIN == 'telecom'
    rows = parquet.read_table('data/training/tau2/qwen/telecom/val.parquet').to_pylist()
    assert len(rows) == 40
    indices = [6, 7, 19, 21, 28, 34] if stage == 1 else list(range(40))
    trials = 4 if stage == 3 else 1
    seeds = _trial_seeds(trials)
    log('Telecom stage', stage, 'tasks', len(indices), 'seeds', seeds, 'selector=telecom',
        'executor', runner.AGENT_LLM, 'user', runner.USER_LLM, 'max_steps', runner.MAX_STEPS)
    tasks = runner._tasks()
    runner._meta()
    tok = AutoTokenizer.from_pretrained(os.environ['MODEL'])
    prompts = {}
    for i in indices:
        row = rows[i]
        e = row['extra_info']
        assert row['data_source'] == 'memsel/telecom' and e['n_trials'] == 4
        assert not tasks[str(e['task_id'])].evaluation_criteria.nl_assertions
        prompts[i] = tok.apply_chat_template(row['prompt'], add_generation_prompt=True, tokenize=True)
        assert len(prompts[i]) <= 16384

    results = defaultdict(list)
    terms = Counter()
    tools = 0
    failures = 0

    def simulate(i, seed, folders):
        e = rows[i]['extra_info']
        log('start', i, seed)
        return runner.run_one(e['task_id'], e['opening'], folders, seed=seed)

    # Select once per task, then replay the same ordered memories for all seeds.
    with ThreadPoolExecutor(2) as pool:
        jobs = {}
        for offset in range(0, len(indices), 4):
            batch = indices[offset:offset + 4]
            response = requests.post(runner.AGENT_BASES[0] + '/completions', timeout=900,
                json=dict(model='telecom', prompt=[prompts[i] for i in batch],
                          max_tokens=1024, temperature=0, top_p=1, top_k=-1))
            response.raise_for_status()
            replies = {c['index']: c['text'] for c in response.json()['choices']}
            for j, i in enumerate(batch):
                e = rows[i]['extra_info']
                picked, status = read_answer(replies[j], range(1, len(e['folders']) + 1))
                folders = [e['folders'][k - 1] for k in picked]
                log('selection', i, e['task_id'], status, folders)
                if status != 'ok':
                    results[i].append(0.0)
                    terms['parse_failed'] += 1
                    continue
                for seed in seeds:
                    jobs[pool.submit(simulate, i, seed, folders)] = (i, seed)
        for job in as_completed(jobs):
            i, seed = jobs[job]
            try:
                r = job.result()
            except Exception as exc:
                failures += 1
                log('ERROR', i, seed, type(exc).__name__, str(exc)[:300])
                continue
            term = r['termination'].split('.')[-1]
            terms[term] += 1
            tools += r['user_tool_calls']
            results[i].append(r['reward'])
            log('result', i, seed, term, 'messages', r['n_messages'], 'user_tools',
                r['user_tool_calls'], 'reward', r['reward'], r['reward_breakdown'],
                'completed', sum(map(len, results.values())) - terms['parse_failed'], '/', len(jobs))
    log('summary', dict(terms), 'exceptions', failures, 'user_tools', tools,
        'elapsed_seconds', round(time.monotonic() - started))
    if failures or len(results) != len(indices) or any(terms[k] for k in
            ('INFRASTRUCTURE_ERROR', 'UNEXPECTED_ERROR', 'CONTEXT_WINDOW_EXCEEDED', 'TIMEOUT')):
        raise RuntimeError('Incomplete evaluation. Inspect stage log before continuing.')
    if not tools or not (terms['USER_STOP'] + terms['AGENT_STOP']):
        raise RuntimeError('No user tool calls or no normal termination')
    log('PASS^1', mean(mean(v) for v in results.values()), 'tasks', len(results), 'stage complete', stage)


if __name__ == '__main__':
    main(int(sys.argv[1]))
