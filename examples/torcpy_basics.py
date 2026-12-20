"""torcpy in five minutes. COMPLETE: run it, read it, then delete what you do not need.

    mpirun -n 1 python3 examples/torcpy_basics.py
    mpirun -n 3 python3 examples/torcpy_basics.py

Every MPI process runs this file. torcpy.start(main) runs main() as the
primary task on rank 0; all other ranks serve tasks until main() returns.

The example shows four things:
  1. submit + wait: independent tasks, results read after wait();
  2. map: the same function over a sequence;
  3. callbacks: code that runs on rank 0 when a task finishes;
  4. where tasks run, and for how long.
"""

import os
import threading
import time

import torcpy as torc

# Results that callbacks deliver to the primary task. Callbacks may run in a
# runtime thread, so protect shared state with a lock.
finished = []
finished_lock = threading.Lock()


def work(x, seconds):
    """A stand-in for evaluate(): sleeps, then reports where it ran."""
    t0 = time.time()
    time.sleep(seconds)
    return {"x": x, "y": x * x, "node": torc.node_id(), "pid": os.getpid(),
            "t0": t0, "t1": time.time()}


def on_done(task):
    """Callback. Must be a module-level function: tasks and callbacks are
    pickled and sent over MPI, so lambdas and closures do not work."""
    with finished_lock:
        finished.append(task.result())


def main():
    P = torc.num_workers()
    print(f"[main] {torc.num_nodes()} MPI processes, {P} workers in total", flush = True)

    # 1. submit + wait --------------------------------------------------
    # Keep the object that submit() returns until the task has finished.
    # torcpy finds a task by the id() of its descriptor; if the descriptor is
    # garbage-collected while the task runs, the runtime fails.
    t0 = torc.gettime()
    tasks = [torc.submit(work, i, 0.5) for i in range(2 * P)]
    torc.wait()                    # waits for ALL children of this task
    print(f"[1] {len(tasks)} tasks of 0.5 s in {torc.gettime() - t0:.2f} s:",
          [t.result()["node"] for t in tasks], flush = True)

    # 2. map ------------------------------------------------------------
    ys = torc.map(work, range(P), [0.2] * P)
    print("[2] map ->", [y["y"] for y in ys], flush = True)

    # 3. callbacks ------------------------------------------------------
    # With async_callback = False the callback runs as soon as the result
    # arrives on rank 0, in a runtime thread. With the default (True) it is
    # queued as a task on rank 0 and runs when a worker there is free.
    tasks = [torc.submit(work, i, 0.1 * (i % 3 + 1), callback = on_done,
                         async_callback = False)
             for i in range(2 * P)]
    torc.wait()
    print("[3] completion order:", [r["x"] for r in finished], flush = True)

    # 4. placement and timing -------------------------------------------
    # qid selects the worker (with one worker per process, the MPI rank).
    tasks = [torc.submit(work, w, 0.3, qid = w) for w in range(P)]
    torc.wait()
    base = min(t.result()["t0"] for t in tasks)
    for t in tasks:
        r = t.result()
        print(f"[4] task {r['x']} on node {r['node']}: "
              f"{r['t0'] - base:.2f} s -> {r['t1'] - base:.2f} s", flush = True)


if __name__ == "__main__":
    torc.start(main)