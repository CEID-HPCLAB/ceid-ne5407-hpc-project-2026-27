"""Check that this machine is ready for the project. COMPLETE.

    python3 scripts/check_env.py

Prints versions and checks cgroup v2, MPI thread support and PyTorch
threads. Include its output in your report.
"""

import os
import platform
import shutil
import subprocess
import sys


def line(name, value, ok=True):
    print(f"  [{'ok' if ok else '!!'}] {name:<28} {value}")


def version(mod):
    try:
        m = __import__(mod)
        return getattr(m, "__version__", "installed"), True
    except Exception as e: # noqa: BLE001
        return f"missing ({type(e).__name__})", False


def main():
    print("System")
    line("python", sys.version.split()[0], sys.version_info >= (3, 10))
    line("platform", platform.platform())
    line("cpu cores (logical)", os.cpu_count())
    try:
        with open("/proc/meminfo") as f:
            total = int(f.readline().split()[1]) // 1024
        line("memory", f"{total} MB", total >= 8000)
    except OSError:
        line("memory", "unknown", False)

    print("Python packages")
    for mod in ("numpy", "scipy", "sklearn", "torch", "mpi4py",
                "torcpy", "matplotlib"):
        v, ok = version(mod)
        line(mod, v, ok)

    try:
        import torch
        torch.set_num_threads(1)
        line("torch threads after set", torch.get_num_threads(), torch.get_num_threads() == 1)
        line("torch CUDA build", torch.version.cuda or "no (CPU build)")
    except Exception: # noqa: BLE001
        pass
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        line(var, os.environ.get(var, "unset"), os.environ.get(var) == "1")

    print("MPI")
    line("mpirun", shutil.which("mpirun") or "not found", bool(shutil.which("mpirun")))
    try:
        from mpi4py import MPI
        lib = MPI.Get_library_version().splitlines()[0].strip()
        line("library", lib[:60])
        names = {MPI.THREAD_SINGLE: "SINGLE", MPI.THREAD_FUNNELED: "FUNNELED",
                 MPI.THREAD_SERIALIZED: "SERIALIZED", MPI.THREAD_MULTIPLE: "MULTIPLE"}
        level = MPI.Query_thread()
        line("thread level", names.get(level, level), level == MPI.THREAD_MULTIPLE)
    except Exception as e: # noqa: BLE001
        line("mpi4py", f"failed: {e}", False)

    print("Memory limiting")
    v2 = os.path.exists("/sys/fs/cgroup/cgroup.controllers")
    line("cgroup v2", "yes" if v2 else "no", v2)
    try:
        out = subprocess.run(["swapon", "--show", "--noheadings"], capture_output=True, text = True, timeout = 5).stdout.strip()
        line("swap devices", out.replace("\n", "; ") or "none")
    except Exception: # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
