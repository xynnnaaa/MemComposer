"""Run the two remaining one-swap solutions with run_oracle_telecom.sh --task38."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from coverage_oracle import SEEDS, g, plan, trial

trace = threading.local()
simulate = g.runner.run_simulation


def traced(*args, **kwargs):
    sim = simulate(*args, **kwargs)
    calls = [f'{m.role}:{c.name}' for m in sim.messages
             for c in getattr(m, 'tool_calls', None) or []]
    g.log('tools', trace.group, trace.seed, calls)
    return sim


def run(group, p, seed):
    trace.group, trace.seed = group, seed
    return trial(group, p, seed)


def main():
    p = plan()[38]
    assert p['old'] == [6, 9, 4] and p['new'] == [6, 9, 3]
    assert [p['pool'][j-1] for j in (3,4,6,9)] == [
        'task72_trial3', 'task67_trial1', 'task69_trial3', 'task65_trial3']
    variants = {'38_drop9': [6, 3, 4], '38_drop6': [3, 9, 4]}
    done = {}
    for line in Path(os.environ['ORACLE_LOG']).read_text().splitlines():
        parts = line.split()
        if parts[2:3] == ['oracle_result']:
            key = parts[3], int(parts[4])
            assert key not in done and key[0] in variants and key[1] in SEEDS
            done[key] = int(parts[5])
    g.runner.run_simulation = traced
    g.runner._tasks()
    g.runner._meta()
    g.log('task38', p['task'], g.runner.USER_LLM, g.runner.AGENT_LLM,
          'max_steps', g.runner.MAX_STEPS, 'seeds', SEEDS, 'pool', p['pool'])
    with ThreadPoolExecutor(max_workers=2) as executor:
        for group, ranks in variants.items():
            g.log('selection', group, ranks, [p['pool'][j-1] for j in ranks])
            jobs = {s: executor.submit(run, group, dict(p, new=ranks), s)
                    for s in SEEDS if (group, s) not in done}
            for seed, job in jobs.items():
                done[group, seed] = job.result()
            g.log('summary', group, ranks, sum(done[group, s] for s in SEEDS), '/ 4')
    assert len(done) == 8
    g.log('ORACLE_COMPLETE')


if __name__ == '__main__':
    main()
