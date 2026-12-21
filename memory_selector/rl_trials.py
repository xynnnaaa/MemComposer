"""Bounded, restartable Telecom simulations for the pointer policy."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections import deque
import hashlib
import json
import os
import sqlite3
import sys

from . import BANK, ROOT


def telecom(rows, n_trials):
    """Use the same GLM setup as the existing in-process coverage experiment."""
    os.environ["MEMSEL_MEMORY_BASE"] = str(BANK.parent)
    sys.path[:0] = [str(ROOT / "training/tau2_qwen"), str(ROOT / "memcomposer/tau2")]
    argv = sys.argv
    try:
        import glm_telecom as g
        g.sock.close()  # No HTTP reward service is needed.
    finally:
        sys.argv = argv
    tasks, meta = g.runner._tasks(), g.runner._meta()
    for row in rows:
        if row["task_id"] not in tasks or not set(row["folders"]) <= meta.keys():
            raise ValueError("Telecom task or candidate missing from the runner")
    seeds = g.reward._trial_seeds(max(n_trials, 4))
    if seeds[:4] != [626729, 373753, 361454, 1567] or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct MemComposer trial seeds (MEMSEL_TAU2_SEED=300)")
    return g.runner.run_one, seeds


class BudgetExceeded(RuntimeError):
    pass


def trial_key(scope, row, ids, seed, limit):
    # The scope includes phase and update. Reuse within an update or its restart only.
    folders = tuple(row["folders"][i] for i in sorted(ids))
    if not folders or len(set(folders)) != len(folders):
        raise ValueError("Expected a nonempty selection without replacement")
    return (scope, row["task_id"], row["opening"], folders, seed, limit)


class Trials:
    """Only the main thread writes the journal. Reserve attempts before submission."""

    def __init__(self, db, run_one, workers, retries, budget):
        self.db, self.run_one = db, run_one
        self.workers, self.retries, self.budget = workers, retries, budget
        db.execute("CREATE TABLE IF NOT EXISTS trials "
                   "(key TEXT PRIMARY KEY, phase_step TEXT, attempts INTEGER, result TEXT)")
        self.used = db.execute("SELECT COALESCE(SUM(attempts), 0) FROM trials").fetchone()[0]

    def summary(self, scope):
        rows = self.db.execute("SELECT result, attempts FROM trials WHERE phase_step=?", (scope,))
        trials = retries = timeouts = 0
        for result, attempts in rows:
            trials += 1
            retries += attempts - 1
            if result and "MAX_STEPS" in json.loads(result)["termination"].upper():
                timeouts += 1
        return dict(simulations=trials, retries=retries, max_steps_reached=timeouts)

    def _run(self, key):
        _, task, opening, folders, seed, limit = key
        result = self.run_one(task, opening, list(folders), seed, None, limit)
        if result.get("sim_error") or result["reward"] not in (0, 1):
            raise ValueError("Invalid Telecom result")
        termination = str(result["termination"])
        score = 0 if "MAX_STEPS" in termination.upper() else int(result["reward"])
        return dict(reward=score, termination=termination, n_messages=result.get("n_messages"),
                    user_tool_calls=result.get("user_tool_calls"))

    def evaluate(self, keys):
        results, queue = {}, deque()
        for key in dict.fromkeys(keys):
            digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
            found = self.db.execute("SELECT result FROM trials WHERE key=?", (digest,)).fetchone()
            if found and found[0]:
                results[key] = json.loads(found[0])
            else:
                queue.append((key, digest, 0))
        if self.used + len(queue) > self.budget:
            raise BudgetExceeded(f"{self.used} attempts used, need at least {len(queue)} more")
        if not queue:
            return results
        print(f"{queue[0][0][0]} new simulations {len(queue)}, used {self.used}", flush=True)
        pending = {}
        error = None
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while pending or (queue and not error):
                while queue and len(pending) < self.workers and not error:
                    if self.used >= self.budget:
                        error = BudgetExceeded("Retry exhausted simulation budget")
                        break
                    key, digest, attempt = queue.popleft()
                    with self.db:
                        self.db.execute("INSERT INTO trials VALUES (?, ?, 1, NULL) "
                                        "ON CONFLICT(key) DO UPDATE SET attempts=attempts+1",
                                        (digest, key[0]))
                    self.used += 1
                    pending[pool.submit(self._run, key)] = (key, digest, attempt)
                if not pending:
                    break
                for future in wait(pending, return_when=FIRST_COMPLETED).done:
                    key, digest, attempt = pending.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        # Do not print provider exception bodies or turn them into task failures.
                        print(f"Simulation {digest[:12]} failed ({type(exc).__name__})", flush=True)
                        if attempt < self.retries:
                            queue.appendleft((key, digest, attempt + 1))
                        else:
                            error = RuntimeError("Simulation failed. Fix the backend and resume.")
                        continue
                    with self.db:
                        self.db.execute("UPDATE trials SET result=? WHERE key=?",
                                        (json.dumps(result), digest))
                    results[key] = result
        if error:
            raise error
        return results
