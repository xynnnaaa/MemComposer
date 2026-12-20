"""Run with runfile/settings.sh sourced and local_telecom.sh serve running."""
import ast
import asyncio
from pathlib import Path
import os
import secrets
import socket
import sys
import time
from threading import Lock
from statistics import mean
from urllib.parse import urlsplit

import requests
import uvicorn
from dotenv import dotenv_values
from fastapi import FastAPI
from loguru import logger
from pyarrow import parquet
from transformers import AutoTokenizer

# The simulator is the only client that gets the hosted credential.
cfg = dotenv_values('runfile/.env', interpolate=False)
base = cfg['BEDROCK_BASE_URL'].strip().rstrip('/')
if urlsplit(base).scheme != 'https' or urlsplit(base).hostname != 'open.bigmodel.cn':
    raise ValueError('Expected the configured Zhipu HTTPS endpoint')
os.environ.update(MEMSEL_DOMAIN='telecom', MEMSEL_USER_LLM='openai/glm-4.7',
                  BEDROCK_BASE_URL=base, OPENAI_API_KEY=cfg['BEDROCK_API_KEY'].strip(),
                  MEMSEL_REWARD_LOG=os.devnull, MEMSEL_REWARD_CONCURRENCY='2',
                  MEMSEL_USER_CONC='2', MEMSEL_SIM_TIMEOUT='3600')
for name in ('MEMSEL_USER_BASE_URL', 'MEMSEL_USER_API_KEY', 'MEMSEL_SIM_DUMP',
             'MEMSEL_LLM_TIMING', 'MEMSEL_TAU2_URLS', 'MEMSEL_REWARD_CACHE'):
    os.environ.pop(name, None)
sock = socket.socket()
sock.bind(('127.0.0.1', 0))
route = '/' + secrets.token_hex(24)
os.environ['MEMSEL_TAU2_URL'] = f'http://127.0.0.1:{sock.getsockname()[1]}{route}'
sys.argv = [sys.argv[0], '--domain', 'telecom']
import tau2_service as service
import tau2_runner as runner
from memcomposer import reward

logger.remove()
runner.litellm.suppress_debug_info = True


SELECTOR = os.environ.get('TELECOM_SELECTOR', 'telecom')
TRAIN_EVAL = os.environ.get('TELECOM_SPLIT') == 'train'
VANILLA = SELECTOR == 'Qwen3-4B-Instruct-2507'
assert VANILLA or SELECTOR == 'telecom'
_log_lock = Lock()

def log(*args):
    with _log_lock:
        print(time.strftime('%F %T'), *args, flush=True)


def select(rows, tok):
    prompts = [tok.apply_chat_template(r['prompt'], tokenize=True, add_generation_prompt=True)
               for r in rows]
    assert max(map(len, prompts)) <= 16384
    r = requests.post(runner.AGENT_BASES[0] + '/completions', timeout=900,
                      json=dict(model=SELECTOR, prompt=prompts, max_tokens=1024,
                                temperature=0, top_p=1, top_k=-1))
    r.raise_for_status()
    return {c['index']: c['text'] for c in r.json()['choices']}


def restore(rows, path):
    answers = {}
    completed = {}
    for line in Path(path).read_text().splitlines():
        fields = line.split(maxsplit=6)
        if len(fields) < 7:
            continue
        if fields[2] == 'Telecom':
            parts = line.split()
            if int(parts[parts.index('max_steps') + 1]) != runner.MAX_STEPS:
                raise ValueError('Cannot resume a log with a different max_steps')
        elif fields[2:4] == ['resume', 'task']:
            # A restart supersedes earlier partial scores from that task onward.
            completed = {i: score for i, score in completed.items() if i < int(fields[4])}
        elif fields[2] == 'selection':
            i = int(fields[3])
            info = rows[i]['extra_info']
            assert fields[4] == info['task_id'] and i not in answers
            folders = ast.literal_eval(fields[6])
            pool = list(info['folders'])
            picked = [pool.index(f) + 1 for f in folders]
            answer = f'<answer>{picked}</answer>' if fields[5] == 'ok' else ''
            assert reward.read_answer(answer, range(1, len(pool)+1))[0] == picked
            answers[i] = answer
        elif fields[2] == 'task':
            parts = line.split()
            i, passed, valid, failed = map(int, (parts[3], parts[5], parts[7], parts[9]))
            if valid or failed:
                score = float(parts[11])
                assert score == (passed / valid if valid else 0)
                completed[i] = (score, valid, failed)
    assert set(answers) == set(range(len(rows)))
    assert set(completed) == set(range(len(completed)))
    return [answers[i] for i in range(len(rows))], [completed[i] for i in range(len(completed))]


async def main():
    rows = parquet.read_table('data/training/tau2/qwen/telecom/val.parquet').to_pylist()
    if TRAIN_EVAL:
        from train_eval_report import TrainReport, train_rows
        assert not VANILLA and runner.MAX_STEPS == 100
        comparison = TrainReport(rows, restore)
        rows = train_rows()
    assert service.DOMAIN == runner.DOMAIN == 'telecom' and len(rows) == (53 if TRAIN_EVAL else 40)
    assert reward.EVAL_RAW_SCORE and runner.MAX_STEPS > 0
    tasks = runner._tasks()
    for row in rows:
        e = row['extra_info']
        assert row['data_source'] == 'memsel/telecom' and e['n_trials'] == 4
        assert not tasks[e['task_id']].evaluation_criteria.nl_assertions
    log(f'Telecom {len(rows)} x 4', runner.USER_LLM, runner.AGENT_LLM, 'selector=vanilla' if VANILLA else 'selector=tau2_qwen_telecom',
        'seeds', reward._trial_seeds(4), 'max_steps', runner.MAX_STEPS, 'memories', len(runner._meta()))
    idx = {r['extra_info']['task_id']: i for i, r in enumerate(rows)}
    original = service.run_one

    def measured(task_id, opening, folders, seed, *args):
        log('start', idx[task_id], seed)
        try:
            r = original(task_id, opening, folders, seed, *args)
        except Exception as exc:
            log('trial error', idx[task_id], seed, type(exc).__name__, getattr(exc, 'status_code', None))
            raise
        log('result', idx[task_id], seed, r['termination'], 'messages', r['n_messages'],
            'user_tools', r['user_tool_calls'], 'reward', r['reward'], r['reward_breakdown'])
        return r

    service.run_one = measured
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount(route, service.app)
    server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level='critical'))
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    scores = []
    valid = failed = 0
    try:
        while not server.started:
            if serving.done():
                raise RuntimeError('Failed to start tau2 service')
            await asyncio.sleep(.1)
        if os.environ.get('MEMSEL_RESUME_LOG'):
            answers, done = restore(rows, os.environ['MEMSEL_RESUME_LOG'])
            restart = int(os.environ.get('MEMSEL_RESTART_TASK', len(done)))
            if not 0 <= restart <= len(done):
                raise ValueError('Restart would skip unfinished tasks')
            done = done[:restart]
            scores = [x[0] for x in done]
            valid = sum(x[1] for x in done)
            failed = sum(x[2] for x in done)
            log('resume task', len(done), 'previous valid trials', valid, 'reused selections', len(answers))
        else:
            tok = AutoTokenizer.from_pretrained(os.environ['MODEL'])
            answers = []
            for offset in range(0, len(rows), 4):
                batch = rows[offset:offset + 4]
                replies = await asyncio.to_thread(select, batch, tok)
                for j, row in enumerate(batch):
                    answer = replies[j]
                    pool = row['extra_info']['folders']
                    picked, status = reward.read_answer(answer, range(1, len(pool) + 1))
                    log('selection', offset+j, row['extra_info']['task_id'], status, [pool[k-1] for k in picked])
                    answers.append(answer)
        if TRAIN_EVAL:
            comparison.set_selection(rows, answers, reward.read_answer)
            comparison.write(scores, valid, failed)
        if VANILLA:
            from vanilla_report import Comparison
            comparison = Comparison(rows, answers, restore, reward.read_answer)
            comparison.write(scores, valid, failed)
        for i, (row, answer) in enumerate(zip(rows, answers)):
            if i < len(scores):
                continue
            out = await reward.compute_score(row['data_source'], answer,
                                             row['reward_model']['ground_truth'], row['extra_info'])
            scores.append(out['task_reward'])
            valid += out['trials_ok']
            failed += out['parse_failed']
            log('task', i, 'passed', out['trials_passed'], 'valid', out['trials_ok'],
                'parse_failed', out['parse_failed'], 'reward', out['task_reward'], 'progress', i+1, '/', len(rows))
            if not out['parse_failed'] and not out['trials_ok']:
                raise RuntimeError('All trials failed after retries')
            if VANILLA or TRAIN_EVAL:
                comparison.write(scores, valid, failed)
        log('PASS^1', mean(scores), 'tasks', len(scores), 'valid_trials', valid, 'parse_failed', failed)
    finally:
        if reward._session is not None:
            await reward._session.close()
        server.should_exit = True
        await serving


if __name__ == '__main__':
    asyncio.run(main())
