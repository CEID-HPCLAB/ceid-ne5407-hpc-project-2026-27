<div align="center">

# Semester Project 2026-2027

[**Part A** · Parallel Multi-Fidelity Hyperparameter Optimization](#1-overview) | [**Part B** · K-Means Clustering on the GPU with OpenACC](#12-overview)

[**CEID_NE5407 · Software and Programming of High Performance Computing Systems** - **Parallel Programming for Machine Learning Problems**](https://eclass.upatras.gr/courses/CEID1246/)   

[Computer Engineering & Informatics Department · University of Patras](https://www.ceid.upatras.gr/)

**Instructors:** Panagiotis Hadjidoukas ([Scholar](https://scholar.google.com/citations?user=rWIwygQAAAAJ&hl=en "Google Scholar") · [GitHub](https://github.com/phadjido)) · Evangelos Dermatas ([Scholar](https://scholar.google.com/citations?user=ireNT3QAAAAJ&hl=en "Google Scholar"))\
**Teaching assistants:** Argiris Sofotasios ([Scholar](https://scholar.google.com/citations?user=OsbJKd0AAAAJ&hl=en "Google Scholar") · [GitHub](https://github.com/Sofosss)) · Dimitris Metaxakis ([Scholar](https://scholar.google.com/citations?user=bc7wYJcAAAAJ&hl=en "Google Scholar") · [GitHub](https://github.com/DmMeta))

</div>

> [!IMPORTANT]
> **Released:** December 20, 2026 · **Due:** *to be announced* · **Teams:** one or two students; working in pairs is strongly recommended.

This repository contains the specification of the semester project, the starter code, and the scripts you need to run, monitor and measure your computing system. The project consists of two independent parts, both specified in this file: **Part A** in **Sections 1–11** and **Part B** in **Sections 12–17**; **Sections 18–21** apply to **both**. Start with the summary provided below, **then read the rest in order before you write any code**: each section builds on the previous ones.

---

## At a glance

| | Part A | Part B |
|---|---|---|
| Topic | Parallel multi-fidelity hyperparameter optimization | K-means clustering on the GPU |
| Tools | Python, MPI, torcpy, PyTorch | C, OpenACC, NVIDIA HPC SDK |
| Runs on | your own computer (CPU, Linux), or the course machine (Krylov) | the course machine (Krylov), or your own GPU (preferred NVIDIA)|
| Specification | Sections 1–11 | Sections 12–17 |
| Report | at most 20 pages | at most 12 pages |
| Weight | 70% | 30% |

> [!NOTE]
> The page limits are a guide, not a hard rule: we are flexible with them. 

> [!IMPORTANT]
> **You can choose where each part runs.**
> - **Part A on the course machine.** If your computer is not powerful enough for the experiments of Part A (fewer than 8 physical cores, less than 16 GB of memory, or no Linux; see Section 4.1), you may run them on the course machine with your Part B account. Use the CPU cores only and keep to the rules of [Section 20.1](#201-rules).
> - **Part B on your own GPU.** If you have your own GPU, you may develop and measure Part B on it instead of the V100. An NVIDIA GPU with the NVIDIA HPC SDK (Linux or WSL2) is the recommended setup. Other GPUs need a compiler with OpenACC offloading for them, such as GCC for AMD GPUs. Use the numbers of your GPU instead of those of the V100 in the roofline analysis. Your code must still build and pass `tools/compare.py` on Krylov, where it is graded.
>
> Whatever you choose, run all final measurements of a part on one machine, and state that machine in the report.

---

**What you build.**

**Part A.** A system that searches for good hyperparameters of a neural network by training many configurations on small parts of the data and promoting the best ones to larger parts. You implement two schedulers, synchronous **Successive Halving (SHA)** and its asynchronous variant (ASHA), on **MPI** with the Python tasking library [`torcpy`](https://github.com/ibm/torc_py).

**Part B.** A GPU version of **k-means clustering** in C with OpenACC, ported step by step from a provided sequential version, with every step measured and explained with a roofline model of the V100.

---

**What is assessed.** 

**Part A**. How the schedulers spend a fixed training budget and how the data is read from disk under a strict memory limit.

**Part B**. Whether each version is correct, how much of the GPU's capability it uses and whether you can explain why.

---

**What you submit.** One zip file with the code of both parts, a README with the exact commands, a pinned `requirements.txt`, the JSON logs and results of every run in your report, the plotting scripts, and one PDF report: at most 20 pages for Part A and at most 12 for Part B. No data. Details in [Section 20](#20-deliverables-and-rules).

---

**What you get.** 

**Part A**. The model, the search space, a log writer, interfaces and tests for the parts you write, an example for `torcpy`, and a script for the environment checks. 

**Part B**. A sequential reference, an OpenACC skeleton, a data generator and a comparison tool ([Section 15](#15-starter-code-of-part-b)), plus the `run_gpu` wrapper on the course machine for the shared GPU ([Section 14.4](#144-sharing-the-gpu)).

---

**How much computing it takes.** 

**Part A**. Training one configuration on the full dataset (10 million rows, one epoch, on a single core) takes roughly 1 to 11 minutes, depending on the model. All final experiments together need about 35 to 65 such trainings, that is from under one to about 12 core-hours, spread over 4 workers (8 for one experiment). See [Section 10.1](#101-planning-the-runs).

**Part B.** All experiments together need less than an hour of GPU time, but the GPU is shared by everyone: measure each step as soon as it works ([Section 15.3](#153-working-in-steps)), not in the last days.

---

**Checklist before you submit.**

- [ ] `python -m pytest tests/` passes.
- [ ] Every figure is produced by a submitted script from the submitted logs.
- [ ] The set of commands for each execution (experiment/task) is clearly stated in the README file of your submission.
- [ ] The report states the hardware, $N$, $P$ and $n_p$ of every experiment.
- [ ] Part B: the final version in the report builds with `make` on the GPU machine, and `tools/compare.py` tests pass.
- [ ] Part B: Every measured run should be written in JSON files appropriately in `openacc/results/`.

## Contents

**Part A: Parallel multi-fidelity hyperparameter optimization**

1. [Overview](#1-overview)
2. [Background: hyperparameter optimization](#2-background-hyperparameter-optimization)
3. [Background: task-based parallelism and the TORC family](#3-background-task-based-parallelism-and-the-torc-family)
4. [Requirements](#4-requirements)
5. [Installation](#5-installation)
6. [Repository layout](#6-repository-layout)
7. [Dataset and I/O](#7-dataset-and-io)
8. [Model and objective function](#8-model-and-objective-function)
9. [Implementation tasks](#9-implementation-tasks)
10. [Experiments](#10-experiments)
11. [Logs and submission layout](#11-logs-and-submission-layout)

**Part B: K-means clustering on the GPU with OpenACC**

12. [Overview](#12-overview)
13. [Background: k-means, the target architecture and OpenACC](#13-background-k-means-the-target-architecture-and-openacc)
14. [The toolchain on the GPU machine](#14-the-toolchain-on-the-gpu-machine)
15. [Starter code of Part B](#15-starter-code-of-part-b)
16. [Part B tasks](#16-part-b-tasks)
17. [Part B experiments](#17-part-b-experiments)

**Both parts**  

18. [Troubleshooting](#18-troubleshooting)
19. [Access to the GPU machine](#19-access-to-the-gpu-machine)
20. [Deliverables and rules](#20-deliverables-and-rules)
21. [References](#21-references)

---

## 1. Overview

### Sections 1 to 11 specify Part A.

You will build a **parallel hyperparameter optimization (HPO) system** for a neural network classifier. The system implements **two multi-fidelity schedulers**:

- **[Successive Halving (SHA)](https://proceedings.mlr.press/v51/jamieson16.html)**: evaluate many configurations cheaply, then promote the best fraction to more expensive evaluations, rung by rung, with a barrier between rungs.
- **[Asynchronous Successive Halving (ASHA)](https://arxiv.org/abs/1810.05934)**: the same idea without the barrier. A configuration is promoted as soon as enough results are available.

Both run on top of the task-parallel runtime library [`torcpy`](https://github.com/IBM/torc_py) over **MPI**.

The model is a residual multilayer perceptron written in [PyTorch](https://docs.pytorch.org/docs/2.15/index.html#) and **trained on CPUs**. The data is the [UCI HIGGS dataset](https://archive.ics.uci.edu/dataset/280/higgs): 11 million rows, 28 features, binary target variable.

Two aspects of your system are assessed:

1. **Budget**: how the schedulers spend a fixed amount of training.
2. **I/O**: how evaluations read the data from disk in bounded memory.

## 2. Background: hyperparameter optimization

### 2.1 The problem

A training algorithm has parameters that are learned, the weights, and **hyperparameters** that are fixed before training starts: learning rate, weight decay, depth, width, batch size, dropout, and so on. A configuration $\lambda$ assigns a value to each hyperparameter. HPO searches for the configuration whose trained model performs best on held-out data.

Three properties make HPO expensive and different from conventional optimization:

- **Each evaluation requires a full model training run.** Its cost is generally minutes to hours, not microseconds.
- **The objective is noisy and has no gradient** with respect to $\lambda$. Initial weights, batch order and dropout all change the result.
- **The search space is mixed**: continuous (learning rate), integer (blocks), categorical (normalization), often on a logarithmic scale.

### 2.2 Families of methods

| Family | Idea | Parallelism |
|---|---|---|
| Grid search | Evaluate every point of a grid. | Trivial, but the number of points grows exponentially with the number of hyperparameters. |
| Random search | Sample configurations independently. Covers the important dimensions better than a grid of the same size. | Trivial: evaluations are independent. |
| Model-based (Bayesian) optimization | Fit a surrogate model of $f(\lambda)$ to past results, choose the next configuration where the model expects improvement. | Limited: each choice depends on all previous results. |
| Multi-fidelity (bandit-based) | Evaluate many configurations cheaply, stop the poor ones early, spend the rest of the budget on the promising ones. | Good, but synchronization between fidelity levels limits it. **This project is about that limit**. |

> [!IMPORTANT]
> In this project you'll implement two algorithms from the multi-fidelity family and compare them with random search.

### 2.3 Fidelity and why the budget here is training data

A **fidelity** is a cheaper approximation of a full evaluation. Common choices are fewer epochs, fewer training samples, a smaller model or lower-resolution input. In this project **the fidelity is the number of training samples**.

- The **resource** $r$ of one evaluation is the number of training rows it uses: the first $r$ rows of the shuffled training file.
- One **evaluation** trains one configuration **from scratch** for **one epoch** over those $r$ rows, then scores it on the validation set.
- The **maximum resource** is $R = N = 10{,}000{,}000$. An evaluation on all $N$ rows costs one **full training**. An evaluation on $r$ rows costs about $r/N$ of that.
- The **total budget** $B$ of a search is the sum of $r_i/N$ over all evaluations it submits, measured in full trainings. A promoted configuration is trained again from scratch, and that training counts again. Validation **is not** counted.

$$
B = \sum_{i \in\ \text{submitted evaluations}} \frac{r_i}{N}
$$

> [!WARNING]
> Using data instead of epochs as the resource has a consequence for the I/O design: an evaluation on rung $k$ reads exactly $r_k$ rows, so the amount of data read grows with the fidelity, and many evaluations read the same file at the same time.

### 2.4 Rungs

A **rung** $k$ is one fidelity level. All evaluations on rung $k$ use the **same number of samples**

$$
r_k = r_{\min}\eta^{k}, \qquad k = 0, \dots, s_{\max}, \qquad s_{\max} = \log_{\eta}\frac{R}{r_{\min}},
$$

and the top rung has $r_{s_{\max}} = R$. The **reduction factor** $\eta$ means that about one in $\eta$ configurations moves up a rung, and each move gives it $\eta$ times more data.

Within the scope of this exercise, we set $n = 81$ initial configurations, $\eta = 3$ and $r_{\min} = N/81$ for the subsequent analysis:

| Rung $k$ | Configurations $n_k$ | Samples $r_k$ | Cost of one evaluation | Cost of the rung |
|---:|---:|---:|---:|---:|
| 0 | 81 | 123,457 | 1/81 | 1 |
| 1 | 27 | 370,370 | 1/27 | 1 |
| 2 | 9 | 1,111,111 | 1/9 | 1 |
| 3 | 3 | 3,333,333 | 1/3 | 1 |
| 4 | 1 | 10,000,000 | 1 | 1 |

### 2.5 Successive Halving (synchronous)

Start $n$ random configurations on rung 0. When **all** evaluations of rung $k$ have finished, promote the best $\lfloor n_k/\eta \rfloor$ to rung $k+1$. The number of configurations on rung $k$ is

$$
n_k = \left\lfloor \frac{n}{\eta^{k}} \right\rfloor .
$$

Every rung costs about the same, so the budget of one SHA run is

$$
B = \sum_{k=0}^{s_{\max}} n_k \frac{r_k}{N} \approx\ (s_{\max}+1)\,\frac{n \cdot r_{\min}}{N}.
$$

For the setting above $B = 5$. Training all 81 configurations on all data would cost 81.

### 2.6 Asynchronous Successive Halving

ASHA has no barrier between rungs. Whenever a worker becomes free, it asks the scheduler for a job:

```text
get_job():
    for k = s_max - 1 down to 0:
        top        = the best floor(|completed[k]| / η) of completed[k]
        candidates = configurations in top not yet promoted from k
        if candidates is not empty:
            c = the best of candidates
            mark c as promoted from k
            return (c, k + 1)
    return (new random configuration, 0)
```

A configuration $\lambda$ is promotable from rung $k$ as soon as it is among the best $1/\eta$ of the $m_k$ results that are available on that rung:

```math
\lambda \text{ is promotable from rung } k \iff \mathrm{rank}_k(\lambda) \le \left\lfloor \frac{m_k}{\eta} \right\rfloor
```

Because $m_k$ grows over time, an early promotion can turn out to be wrong. SHA avoids this by waiting for all $n_k$ results. ASHA accepts some wrong promotions so that no worker waits for the slowest evaluation. Note also that ASHA, unlike SHA, has no fixed number of configurations: it keeps starting new ones on rung 0 until the budget is spent.

### 2.7 Why multi-fidelity works, and when it does not

Let $f(\lambda, r)$ be the validation log-loss of configuration $\lambda$ after training on $r$ samples. We want

$$
\lambda^\star = \arg\min_{\lambda} f(\lambda, R),
$$

but one evaluation at $R$ costs a full training, $c(r) = r/N$. Multi-fidelity methods use $f(\lambda, r)$ with $r < R$ as a cheaper, noisier proxy. Halving works only if the ranking at $r_k$ predicts the ranking at $R$.

### 2.8 Speedup model for SHA

Assume $P$ workers and an evaluation cost proportional to $r$. Rung $k$ then takes $\lceil n_k/P \rceil$ rounds of evaluations of length $r_k/N$:

$$
T(P) = \sum_{k=0}^{s_{\max}} \left\lceil \frac{n_k}{P} \right\rceil \frac{r_k}{N}, \qquad
S(P) = \frac{B}{T(P)}, \qquad
\lim_{P\to\infty} S(P) = \frac{B}{\sum_k r_k/N} \approx 3.35 .
$$

The limit is set by the last rungs, where there are fewer configurations than workers; in particular rung 4 is a single evaluation on $R$ samples. This is an instance of Amdahl's law: the part of the work that cannot be divided bounds the speedup. You will compare this model with measurements in experiment E2.

### 2.9 Metrics

- **Log-loss** (binary cross-entropy) on the validation set ranks configurations. For labels $y_i \in \{0,1\}$ and predicted probabilities $p_i$, it is $-\frac{1}{m}\sum_i \bigl[y_i \log p_i + (1-y_i)\log(1-p_i)\bigr]$. Lower is better. It rewards calibrated probabilities, not only correct ordering.
- **ROC AUC** is the probability that a random positive example receives a higher score than a random negative one. It is reported but not used for ranking.

### 2.10 Notation

| Symbol | Meaning | Base value |
|---|---|---|
| $N$ | number of rows of the training split | 10,000,000 |
| $R$ | maximum resource (rows) of one evaluation; here $R = N$ | 10,000,000 |
| $r$, $r_k$ | resource of an evaluation; resource of rung $k$ | - |
| $r_{\min}$ | resource of rung 0 | $N/81$ |
| $\eta$ | reduction factor | 3 |
| $s_{\max}$ | index of the top rung; there are $s_{\max}+1$ rungs | 4 |
| $n$, $n_k$ | configurations started by SHA; configurations on rung $k$ | 81 |
| $m_k$ | results available on rung $k$ at a given moment (ASHA) | - |
| $B$ | budget, in full trainings | 5 |
| $P$ | number of workers that execute evaluations | 4 |
| $n_p$ | number of MPI processes | $P$ or $P+1$ |
| $f(\lambda, r)$ | validation log-loss of configuration $\lambda$ trained on $r$ rows | - |

## 3. Background: task-based parallelism and the TORC family

### 3.1 Task-based parallelism

In the classic MPI programming style (SPMD), every process runs the same program, and the programmer decides which process computes what and when it communicates. Load balancing and communication are the programmer's responsibility.

In the task-based model, the program is a set of **tasks**: function calls with arguments that may run asynchronously. The programmer submits tasks and waits for their results. A **runtime system** decides where each task runs, moves arguments and results, and **balances the load**, for example by **work sharing** and **work stealing**. Master–worker parallelism is the simplest case: one task submits many independent tasks and collects their results.

HPO under the multi-fidelity family scope fits this model well: each evaluation is an **independent task** of unpredictable duration, and the scheduler is the master that decides what to submit next.

### 3.2 The TORC family

The runtime you will use belongs to a family of libraries that share a similar MPI+X execution model.

| Library | Language | Description | Paper | Code |
|---|---|---|---|---|
| **TORC** (2012) | C | The original runtime for task parallelism on clusters, built on MPI and POSIX threads. Supports nested tasks, transparent data movement and load balancing on heterogeneous and GPU clusters. Used in optimization and uncertainty-quantification frameworks. | Hadjidoukas, Lappas, Dimakopoulos, Euromicro PDP 2012 [[1]](#ref-torc) | [CEID-HPCLAB/torc_lite](https://github.com/CEID-HPCLAB/torc_lite) |
| **torcpy** (2020) | Python | The same model in Python, on top of `mpi4py` and threads, with nested tasks, parallel map and callbacks. **Used in this project.** | Hadjidoukas et al., SoftwareX 2020 [[2]](#ref-torcpy) | [IBM/torc_py](https://github.com/IBM/torc_py) |
| **Torcalia.jl** (2026) | Julia | Asynchronous task parallelism in Julia, inspired by TORC and torcpy. Adds parallel skeletons (map, reduce, filter) task priorities, adding and removing processes at runtime, and application-level distributed shared memory support. | Sofotasios, Metaxakis, Stylios, Hadjidoukas, arXiv 2026 [[3]](#ref-torcalia) | [CEID-HPCLAB/Torcalia.jl](https://github.com/CEID-HPCLAB/Torcalia.jl) |

All three follow the same pattern: every MPI process starts the program, the primary task runs on `rank 0`, and the other processes serve tasks until the primary task returns. If you know one, you can read code written for the others.

### 3.3 torcpy: what you need

The core interface is small:

| Function | Meaning |
|---|---|
| `torcpy.start(main)` | Initialize the runtime, run `main()` as the primary task on rank 0, shut down when it returns. Call it under `if __name__ == "__main__":`. |
| `torcpy.submit(f, *args, qid = -1, callback = None, async_callback = True)` | Submit `f(*args)` as a task and return a task object. `qid = -1` distributes tasks cyclically; `qid = w` assigns the task to worker with rank `w`. |
| `task.result()` | The return value of a finished task. |
| `torcpy.wait()` | Wait until all tasks submitted by the calling task have finished. |
| `torcpy.map(f, *seqs)` | Parallel map; returns the list of results. |
| `torcpy.worker_id()`, `torcpy.node_id()`, `torcpy.num_workers()`, `torcpy.num_nodes()` | Where am I, and how many are there. |
| `torcpy.gettime()` | Wall-clock time. |

The number of worker threads per MPI process is set with the environment variable `TORCPY_WORKERS` (default 1). In this project you use one worker per process.

[`examples/torcpy_basics.py`](examples/torcpy_basics.py) demonstrates all of the above. Run it before you write any code against `torcpy`.

### 3.4 torcpy: behaviour to be aware of

1. **Keep a reference to every task object until the task has finished.** `torcpy` finds a task through the memory address of its descriptor. If you discard the object that `submit` returns, the descriptor can be garbage-collected while the task runs, and the runtime fails with a `KeyError` in its communication thread. The program then hangs instead of exiting.
2. **`wait(tasks)` and `as_completed(tasks)` wait for all children of the calling task**, whatever list you pass. `as_completed` returns the tasks in completion order, but only after all of them have finished. Neither can be used to react to the first task that completes.
3. **Task functions and callbacks must be picklable**: module-level functions, not lambdas or closures. They are sent over MPI.
4. **The primary task occupies worker 0 of rank 0.** While it runs, and is not inside `wait()`, that worker does not execute other tasks.
5. **Callbacks.** With `async_callback = True` (the default) a callback is queued as a task on rank 0, so point 4 applies to it. With `async_callback=False` it runs as soon as the result arrives on rank 0, in a runtime thread; protect any state it shares with the primary task by a lock.

> [!TIP]
> Points 2, 4 and 5 decide how you can make ASHA truly asynchronous (task T4). Designing around them is part of the task.

## 4. Requirements

### 4.1 System

| Component | Requirement |
|---|---|
| OS | Linux with cgroup v2. Ubuntu 22.04 or later, or Debian 12 or later, is recommended. macOS and Windows are not supported for the measured runs. WSL2 may work for development. |
| CPU | At least 8 cores for development. The final experiments need up to 8 workers (E2). Report the exact hardware you used. |
| GPU | Not used. All training runs on CPU. |
| Memory | At least 8 GB of RAM. |
| Disk | At least 15 GB free: the downloaded archive (2.6 GB), the compressed CSV, the binary splits (about 1.3 GB) and temporary shuffle files. |
| Memory limit | Your slice is constrained to 8GB of RAM. Plan accordingly in your code when loading or creating large files |

### 4.2 Software

| Package | Purpose | Notes |
|---|---|---|
| Python ≥ 3.10 | - | Use a virtual environment. |
| An MPI implementation | Process launch and communication | Open MPI or MPICH, with development headers. Must support `MPI_THREAD_MULTIPLE`, since `torcpy` uses threads. |
| `mpi4py` | Python bindings for MPI | Built against the MPI installed on your system. |
| `torcpy` | Task-parallel runtime | From PyPI (`pip install torcpy`). Depends on `mpi4py` and `termcolor`. |
| `torch` | Model and training | CPU build. |
| `numpy` | Binary data, chunked reads | - |
| `scikit-learn` | ROC AUC and log-loss | Or your own implementation, verified against it. |
| `scipy` | Scientific utilities | Optional. |
| `matplotlib` | All figures | - |
| `pandas` | Reading the JSON-lines logs | Optional. |
| `pytest` | Running the provided tests | - |

All of these are listed in [`requirements.txt`](requirements.txt). Pin the exact versions you used in the `requirements.txt` you submit (`pip freeze`).


## 5. Installation

The commands below are for Ubuntu or Debian. Adapt them to your distribution. 

### 5.1 MPI and Python

On your own computer, install the system packages first. These commands need `sudo` (administrator) privileges. **Skip them on Krylov**, where these packages are already installed and you do not have `sudo`.

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-dev build-essential git \
                    openmpi-bin libopenmpi-dev
# or, for MPICH:  sudo apt install -y mpich libmpich-dev
```

Then, on your own computer and on Krylov alike:

```bash
git clone https://github.com/CEID-HPCLAB/ceid-ne5407-hpc-project-2026-27.git
cd ceid-ne5407-hpc-project-2026-27
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 5.2 PyTorch (CPU build)

The default PyTorch wheels include CUDA libraries that you do not need and that take several GB of disk. Install the **CPU build** first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 5.3 Everything else

```bash
pip install -r requirements.txt
```

This installs `mpi4py`, which is compiled against the MPI found through `mpicc`, so MPI must be installed first. It also installs `torcpy` from PyPI:

```bash
pip install torcpy        # what requirements.txt does; version 0.1.1
```

> [!TIP]
> The PyPI package is the same code as the [GitHub repository](https://github.com/IBM/torc_py), whose examples (`examples/` there) are worth reading.

### 5.4 Threads

Every evaluation runs on one thread. Besides calling `torch.set_num_threads(1)` in your code, add these to your shell profile so that no library starts its own thread pool:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

### 5.5 Verify the installation

```bash
python3 scripts/check_env.py                       # versions, MPI thread level, cgroups
python -m pytest tests/test_space.py               # must pass
mpirun -n 1 python3 examples/torcpy_basics.py
mpirun -n 3 python3 examples/torcpy_basics.py
```

> [!WARNING]
> `tests/test_rungs.py` fails until you implement `hpo/rungs.py` (task T2).

### 5.6 Practical notes

- **Process placement.** With Open MPI, `--bind-to core` pins each process to one core. If you request more processes than cores, Open MPI needs `--oversubscribe`. Do not oversubscribe in measured runs.
- **Output.** Output of ranks other than 0 is forwarded by `mpirun` and may interleave. Use `print(..., flush = True)` or write to files.

## 6. Repository layout

```text
.
├── README.md                 this file
├── requirements.txt          Python dependencies
├── hpo/                      starter package
│   ├── model.py              COMPLETE   model and learning-rate schedule (Section 8)
│   ├── space.py              COMPLETE   search space, seeded sampling
│   ├── logs.py               COMPLETE   evaluation record, JSON-lines writer and reader
│   ├── rungs.py              SKELETON   rung computation
│   ├── data.py               SKELETON   binary splits, chunked readers, normalization
│   └── objective.py          SKELETON   evaluate(config, r, seed, data_dir)
├── examples/
│   └── torcpy_basics.py      submit, wait, map, callbacks, placement
├── scripts/
│   └── check_env.py          checks the machine and prints what to report
├── tests/
│   ├── test_space.py         passes as provided
│   └── test_rungs.py         defines the expected behaviour of hpo/rungs.py
└── openacc/                  Part B (Sections 12–17)
    ├── Makefile              NVIDIA HPC SDK, or gcc for development without a GPU
    ├── src/
    │   ├── common.c, .h      COMPLETE   options, file I/O, timing, JSON report
    │   ├── kmeans_seq.c      COMPLETE   sequential reference
    │   └── kmeans_acc.c      SKELETON   the file you start Part B from
    ├── tools/
    │   ├── gen_blobs.c       COMPLETE   synthetic data generator
    │   └── compare.py        COMPLETE   checks a run against the reference
    └── results/              your JSON results of Part B
```

**`COMPLETE`** modules may be used as they are. 

**`SKELETON`** modules define the interfaces, with docstrings that state the requirements; you write the bodies. You may change any file, including the complete ones, provided that you explain the change in your report.

The starter code of Part A does not contain any scheduler. SHA, ASHA and the data preparation are yours to write. 

## 7. Dataset and I/O

### 7.1 The HIGGS dataset

HIGGS comes from Monte Carlo simulations of particle collisions. The task is to separate collisions that produce Higgs bosons (signal) from those that do not (background). Each row has 21 low-level kinematic features measured by the detector and 7 high-level features derived from them by physicists. 

It was introduced to show that deep networks can learn the high-level features from the low-level ones. The dataset is large enough that reading it, not computing on it, becomes a design problem, which is why it is used here.

### 7.2 Download

```bash
mkdir -p data/raw
wget -O data/raw/higgs.zip https://archive.ics.uci.edu/static/public/280/higgs.zip
unzip data/raw/higgs.zip -d data/raw         # produces HIGGS.csv.gz
```

Never commit data to your repository; the provided `.gitignore` excludes `data/`.

### 7.3 Splits

The file has 11,000,000 rows. The first column is the label (1 for signal, 0 for background), followed by 28 features.

| Split | Rows of the file | Use |
|---|---|---|
| Training | first 10,000,000 | the budget: an evaluation on rung $k$ reads $r_k$ of them |
| Validation | next 500,000 | ranking and promotion, the same at every rung |
| Test | last 500,000 | one final evaluation |

As `float32` the training split is about 1.16 GB. Many evaluations read it at the same time, under a memory limit, and most of them need only a small part of it. 

> [!IMPORTANT]
> The I/O subcomponent is part of what you design and what is assessed.

### 7.4 Requirements on the I/O subcomponent

1. Parse the CSV **once** and store each split as `float32` binary.
2. Shuffle the training rows **once**, uniformly, with a fixed seed, **without loading all of them**. One way is two passes through bucket files: in the first pass, send each row to a random bucket; in the second, load one bucket at a time, shuffle it in memory and append it to the output.
3. Resource $r$ means **the first $r$ rows** of the shuffled training file, read incrementally in chunks. Memory use must not grow with $r$.
4. Workers must not each hold a private copy of a whole split. A task receives only the configuration, $r$, a seed and file paths.
5. Normalization statistics are computed from the **training rows only**.
6. Read time and compute time are measured **separately** for every evaluation (the `t_read` field of the log, Section 11.1).

The interfaces in [`hpo/data.py`](hpo/data.py) follow these requirements and suggest an on-disk format.

### 7.5 Questions for the report

- Which normalization do you use, and how do you compute its statistics in a single streaming pass?
- How do you hold the validation set during ranking without one copy per worker? Do you use memory mapping, shared memory, or do you stream it too? Give the memory cost of your choice for $n_p = 5$.
- Because resources are prefixes, the data of rung $k$ is contained in the data of rung $k+1$. How does this interact with the operating system's page cache? Does it make your read-time measurements depend on the order of evaluations? How do you measure cold-cache read times, if at all?

## 8. Model and objective function

### 8.1 Model

The model is a residual multilayer perceptron with layer or batch normalization, GELU and dropout. It is provided in [`hpo/model.py`](hpo/model.py):

```python
NORMS = {"layer": nn.LayerNorm, "batch": nn.BatchNorm1d}

class ResidualBlock(nn.Module):
    def __init__(self, width, norm, dropout):
        super().__init__()
        self.body = nn.Sequential(NORMS[norm](width), nn.Linear(width, width),
                                  nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.body(x)                 # skip connection

def build_model(cfg, n_features = 28):
    w = cfg["width"]
    return nn.Sequential(
        nn.Linear(n_features, w),
        *[ResidualBlock(w, cfg["norm"], cfg["dropout"]) for _ in range(cfg["blocks"])],
        NORMS[cfg["norm"]](w),
        nn.Linear(w, 1))                        # one logit

def warmup_cosine(optimizer, total_steps, warmup_frac):
    warm = round(warmup_frac * total_steps)

    def factor(step):                           # multiplies the peak lr
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
```

The skip connections let the signal and its gradient bypass each block, so deeper variants train as easily as shallow ones. The normalization in front of each block (pre-norm) keeps the input of every linear layer at a stable scale.

### 8.2 Training

- Loss: binary cross-entropy on the logit (`nn.BCEWithLogitsLoss`), which is numerically stable for large logits.
- Optimizer: AdamW with the sampled peak learning rate and weight decay. AdamW applies weight decay directly to the weights instead of adding it to the gradient.
- Gradient clipping by global norm, with the sampled maximum norm (`torch.nn.utils.clip_grad_norm_`).
- Learning rate: linear warmup followed by cosine decay over the steps of the **current** evaluation. An evaluation on a low rung therefore runs the whole schedule, compressed into fewer steps.
- `torch.set_num_threads(1)`.

The number of optimizer steps of an evaluation is

$$
\text{steps} = \left\lceil \frac{r}{\text{batch size}} \right\rceil .
$$

### 8.3 Objective

```python
evaluate(config, r, seed, data_dir) -> {"logloss": ..., "auc": ..., "t_total": ..., ...}
```

returns the validation log-loss, the validation ROC AUC and the running time, as specified in [`hpo/objective.py`](hpo/objective.py). **Ranking uses log-loss.**

Each configuration is sampled from its own seed, derived from `(search_seed, config_id)`, so that the same configuration is produced regardless of which process samples it or when. [`hpo/space.py`](hpo/space.py) implements this.

### 8.4 Search space

| Hyperparameter | Key | Sampling distribution |
|---|---|---|
| Learning rate (peak) | `lr` | log-uniform in [1e-4, 3e-2] |
| Weight decay | `weight_decay` | log-uniform in [1e-7, 1e-2] |
| Residual blocks | `blocks` | integer in {1, …, 4} |
| Hidden width | `width` | {64, 128, 256} |
| Normalization | `norm` | {layer, batch} |
| Batch size | `batch_size` | {512, 1024, 2048} |
| Dropout | `dropout` | uniform in [0, 0.3] |
| Warmup fraction of steps | `warmup_frac` | uniform in [0, 0.1] |
| Gradient clipping max norm | `clip_norm` | {0.5, 1, 5} |

A log-uniform distribution samples the logarithm uniformly, so that each order of magnitude is equally likely. This suits hyperparameters whose effect depends on their scale rather than their absolute value.

### 8.5 Questions for the report

- How do you handle a last batch that is smaller than the batch size? What happens with batch normalization if that batch has a single row?
- How long does one evaluation take on rung 0 and on the top rung on your hardware? Is the cost really proportional to $r$? 

## 9. Implementation tasks

Use `torcpy` as described in [Section 3](#3-background-task-based-parallelism-and-the-torc-family) and in its [documentation](https://github.com/IBM/torc_py), with one worker thread per MPI process.

### T1. Data preparation

Write `prepare_data.py` according to [Section 7](#7-dataset-and-io).

**Report:** its running time, its peak memory, and the time of one sequential pass over the training file.

**Questions.** How many passes over the data does your script make, and which of them could be merged? Is the script I/O-bound or CPU-bound? Is the time of one sequential pass over the training file small compared with the shortest evaluation (rung 0)?

### T2. Objective and sequential SHA

Implement `hpo/rungs.py`, `hpo/data.py`, `hpo/objective.py` and a sequential SHA. This is your reference for correctness and timing. Seeds must determine the configurations, the initial weights and dropout. `python -m pytest tests/` must pass.

**Questions.**
- Which seeds exist in your system, how is each derived, and from what? Show that running the same search twice gives identical logs, apart from times.
- Training a promoted configuration again from scratch on more data is part of the definition of the budget. What would change, in cost and in results, if evaluations resumed from the previous rung instead?

### T3. Parallel SHA

Parallelize each rung with `torcpy`. The parallel version **must select the same configurations as T2 for any number of processes.**

**Questions.**
- What makes the result independent of the number of processes and of which worker runs which evaluation? Show it for $P = 1, 2, 4, 8$.
- How do you order the evaluations of a rung when you submit them, and does the order matter for the running time? Consider that their durations differ with batch size and model size.

### T4. ASHA

Implement ASHA with `torcpy`. It must be **truly asynchronous**: a free worker thread receives new work without waiting for any other evaluation. Stop submitting when the submitted budget reaches $B$. Evaluations that are already running finish.

**Questions.**
- Which `torcpy` mechanisms do you use to learn that a single task has finished, and to submit the next one? How do you work around the behaviour described in [Section 3.4](#34-torcpy-behaviour-to-be-aware-of)?
- What exactly is the stopping rule? By how much can the submitted budget exceed $B$, and how much does the final budget exceed it once running evaluations finish?
- Give one concrete situation from your logs in which ASHA promoted a configuration that SHA would not have promoted.

### T5. Logs

Every scheduler writes **one JSON line per evaluation** (format in [Section 11.1](#111-log-format), writer in [`hpo/logs.py`](hpo/logs.py)). **All figures are produced from these files**, by scripts that you submit. Ensure that writing to the file is performed without race conditions (Hint: Multi-process write with lock or rank 0 writes). 

## 10. Experiments

**Base setting:** $n = 81$, $\eta = 3$, $r_{\min} = N/81$, $B = 5$, $P = 4$, unless an experiment says otherwise.

**Development.** Develop with $N = 202{,}500 = 81 \times 2{,}500$, so that every rung is an integer number of rows. Rung 0 then has 2,500 rows, which is two to five optimizer steps (batch size 2048 to 512): enough to test correctness and timing, not to judge quality. Run the final experiments with $N = 10{,}000{,}000$ or with a slightly smaller $N$ (at least 6,000,000). Use the same $N$ for all final experiments.

**Workers and processes.** $P$ is the number of workers that **execute evaluations**. $n_p$ is the number of MPI processes. If every process executes evaluations, $n_p = P$. If your design keeps the worker of rank 0 for the scheduler ([Section 3.4](#34-torcpy-behaviour-to-be-aware-of)), $n_p = P + 1$; the base setting $P = 4$ then runs with `mpirun -n 5`. Compare schedulers only at equal $P$, and report both $P$ and $n_p$ for every run.

**Hardware.** Run measured experiments with at most one process per physical core, and nothing else running. If your machine has fewer cores than an experiment needs, run the values of $P$ that it supports and say so; the model of [Section 2.8](#28-speedup-model-for-sha) provides the rest.

In every case, report the hardware, $N$, $P$ and $n_p$.

| Exp. | Run | Report |
|---|---|---|
| E1 | SHA, ASHA and random search with the same budget $B = 5$ | best value over time; test performance |
| E2 | SHA with $P = 1, 2, 4, 8$ | speedup and its limit |

### 10.1 Planning the runs

The cost of an experiment in full trainings follows from the budget. With a measured time per full training you can estimate its wall-clock time before you start it.

| Exp. | Full trainings | Why |
|---|---:|---|
| E1 | 15 per search seed | three methods × $B = 5$; with three seeds, 45 |
| E2 | 20 | four different values of $P$ with the $B$ set above|
| **Total** | **35–65** | one to three search seeds in E1 |

For orientation, on one core of our test machine one full training took about 1 minute for the smallest model and about 11 minutes for the largest, training only. Your times may differ.

### 10.2 The experiments

#### E1. Quality for a fixed budget

Run SHA, ASHA and random search, each with $B = 5$. With this budget random search evaluates 5 configurations on full data.

- Plot the best validation log-loss found so far against wall-clock time and against consumed budget.
- Which model do you evaluate on the test set, and how do you ensure that the test set is used only once per method?
- Are the differences between the methods larger than the differences between seeds? Are the differences driven by seed noise?

#### E2. Speedup of SHA

Run SHA with $P = 1, 2, 4, 8$.

- Compute $T(P)$ and $S(P)$ from the model in [Section 2.8](#28-speedup-model-for-sha) and plot them together with your measurements.
- Where do the measurements deviate from the model, and why? Consider that evaluation cost is not exactly proportional to $r$ (fixed costs, validation, model size, batch size), as well as I/O and scheduling overhead.
- What limits speedup at rung 4, and what would you change in the design of the search to raise the limit?

## 11. Logs and submission layout

### 11.1 Log format

One JSON object per line, one line per evaluation. The following fields are required. You may add more; [`hpo/logs.py`](hpo/logs.py) has an `extra` field for that.

```json
{"scheduler": "asha", "search_seed": 0, "config_id": 17,
 "config": {"lr": 0.0021, "weight_decay": 3.4e-05, "blocks": 2, "width": 128,
            "norm": "layer", "batch_size": 1024, "dropout": 0.12,
            "warmup_frac": 0.04, "clip_norm": 1.0},
 "rung": 1, "r": 370370, "worker": 3,
 "t_start": 152.31, "t_end": 171.88, "t_read": 2.07,
 "logloss": 0.5123, "auc": 0.8214}
```

Times are in seconds from a common origin, the start of the search.

### 11.2 Suggested layout of your submission

The following layout is a suggestion. Whatever you choose, document it in your own README.

```text
.
├── README.md              installation and the exact commands for every experiment
├── requirements.txt       pinned versions
├── prepare_data.py        T1
├── hpo/                   the starter package, completed
│   ├── sha.py             T2, T3
│   └── asha.py            T4
├── scripts/               one script per experiment
├── plots/                 plotting scripts, reading only logs/
├── logs/                  JSON-lines logs of the runs in the report
└── report.pdf
```

### 11.3 Rung computation

Rungs are computed from $(R, r_{\min}, \eta)$, never typed in, and must also work for other ratios. Computing $s_{\max}$ with a floating-point logarithm can be off by one: `math.log(243, 3)` evaluates to `4.999999999999999`. Use integer arithmetic where you can. When $r_{\min}$ is not an integer, round $r_k$ to the nearest integer, as in the table of Section 2.4. `tests/test_rungs.py` checks these cases.

All rungs are ranked on the same validation set. Ties and NaN should be handled deterministically. A configuration is promoted at most once from each rung.

## 12. Overview

Sections 12 to 17 specify Part B; Sections 18 to 21 apply to both parts. Part B is independent of Part A.

**What you build.** A GPU implementation of k-means clustering in C with OpenACC, starting from a provided sequential version. You port it in steps, measure each step as you complete it, and explain the performance of each step with a simple model of the hardware.

**How you work.** You develop **one program** that you improve step by step (tasks B2 to B4). After each step you measure it and keep its results; you do not keep a separate source file for every step. What you submit is your **final version**, together with the measurements of every step on the way to it (Section 15.3).

**Where it runs.** On a shared machine with one NVIDIA V100 GPU, or on your own GPU (see [*At a glance*](#at-a-glance)). You receive your credentials by email; Section 19 explains how to log in. You can develop and test correctness on your own computer with gcc, without a GPU.

**What you get.** A sequential reference implementation, an OpenACC skeleton with the places to change marked, a data generator, a comparison tool, and a Makefile for the NVIDIA and GNU compilers.

**What you submit.** The final version of your code, the JSON results of every measured run (including those of the intermediate steps), the plotting scripts, and at most 12 pages of report for this part (Section 20).

**Weight.** 30% of the project grade.

**Level.** The first steps need only a few directives. The update step requires you to reason about how the GPU executes your loops.

## 13. Background: k-means, the target architecture and OpenACC

### 13.1 K-means

Given $n$ points $x_1, \dots, x_n \in \mathbb{R}^d$ and a number of clusters $k$, k-means looks for $k$ centroids $c_1, \dots, c_k$ that minimize the **inertia**, the sum of squared distances of the points to their nearest centroid:

$$
J = \sum_{i=1}^{n} \min_{1 \le m \le k} \lVert x_i - c_m \rVert^2 .
$$

Lloyd's algorithm alternates two steps until the centroids stop moving or a number of iterations is reached:

1. **Assignment.** Assign every point to its nearest centroid: $\ell_i = \arg\min_m \lVert x_i - c_m \rVert^2$.
2. **Update.** Move every centroid to the mean of the points assigned to it: $c_m = \frac{1}{|S_m|}\sum_{i \in S_m} x_i$, with $S_m = \{ i : \ell_i = m \}$.

Neither step increases $J$, so the algorithm converges, to a local minimum that depends on the initial centroids. In this project the initial centroids are the first $k$ points of the (shuffled) data, and the number of iterations is fixed, so that every version does the same work.

### 13.2 The cost of one iteration

| Step | Floating-point operations | Data read | Parallel structure |
|---|---|---|---|
| Assignment | $3nkd$ (subtract, multiply, add) | $4nd$ bytes of points, $4kd$ bytes of centroids (read $n$ times) | Independent per point. |
| Update | $nd$ additions | $4nd$ bytes of points, $4n$ bytes of labels | Many points add to the same centroid: a **reduction into $k$ bins**. |

For $n = 10^7$, $d = 28$, $k = 64$, the assignment step is about 54 GFLOP per iteration and reads 1.1 GB of points. The update step is 0.3 GFLOP and reads the same 1.1 GB. The two steps are therefore limited by different things, and they need different parallelism schemes.

### 13.3 The target architecture: NVIDIA V100

The V100 (Volta architecture, compute capability 7.0) has 80 streaming multiprocessors (SMs). Each SM runs groups of 32 threads, called **warps**, that execute the same instruction at the same time. Threads are grouped into thread blocks, each of which runs on one SM.

| Property | V100 |
|---|---|
| Streaming multiprocessors | 80 |
| FP32 cores | 5,120 (64 per SM) |
| Peak FP32 / FP64 | about 14–15.7 / 7–7.8 TFLOP/s, depending on the model (PCIe or SXM2) |
| Memory | 16 or 32 GB HBM2, about 900 GB/s |
| L2 cache | 6 MB |
| L1 cache / shared memory | 128 KB per SM, configurable |
| Link to the host | PCIe 3.0 x16, about 12 GB/s in practice |

Three consequences matter for this project:

- **Memory bandwidth versus compute.** The GPU can do about 17 FP32 operations in the time it reads one byte from memory ($15.7 \cdot 10^{12} / 900 \cdot 10^9$). A kernel that does fewer operations per byte is limited by memory bandwidth, one that does more is limited by compute. This is the **roofline model**.
- **Coalescing.** When the 32 threads of a warp read 32 consecutive 4-byte words, the hardware serves them with one memory transaction. When they read words far apart, it needs up to 32. The layout of your arrays decides which case you are in.
- **The host link is slow.** Copying the 1.1 GB of points over PCIe takes about 0.1 s, longer than an iteration on the GPU should take. Therefore, frequent data moving matters.

`run_gpu test.out nvidia-smi` tells you which V100 model the machine has. Use its numbers in your analysis.

### 13.4 OpenACC

OpenACC is a set of compiler directives for C, C++ and Fortran that offload loops to an accelerator. You annotate loops and data; the compiler generates the GPU kernels and the data transfers.

| Directive or clause | Meaning |
|---|---|
| `#pragma acc parallel loop` | Run the following loop in parallel on the device. |
| `#pragma acc kernels` | Let the compiler decide which loops in the region to parallelize. |
| `gang`, `worker`, `vector` | The three levels of parallelism. On NVIDIA GPUs they map roughly to thread blocks, warps, and threads within a warp. |
| `seq`, `collapse(n)`, `vector_length(v)` | Run a loop sequentially; merge nested loops; set the number of vector lanes per gang. |
| `#pragma acc data copyin(...) copyout(...) copy(...) create(...)` | A region during which arrays live on the device. Data is copied at the start and/or end of the region. |
| `present(...)` | Assert that an array is already on the device. |
| `#pragma acc update host(...)` / `device(...)` | Copy an array between host and device inside a data region. |
| `#pragma acc enter data` / `exit data` | Unstructured versions of the data region. |
| `reduction(op:var)` | Combine a private value of each iteration into one result. |
| `#pragma acc atomic update` | Make one memory update indivisible. |
| `#pragma acc cache(...)` | Ask for an array section to be kept in fast on-chip memory. |
| `#pragma acc routine seq` | Allow a function to be called from device code. |

> [!NOTE]
> An array section is written `a[start:length]`, for example `x[0:n*d]`.


## 14. The toolchain on the GPU machine

### 14.1 Compiler

Krylov has the NVIDIA HPC SDK 26.9, whose C compiler is `nvc`. Set it up with two commands after every login; add them to your `~/.bashrc` so that you do not forget them:

```bash
module load nvhpc-nompi/26.9
export NVHPC_CUDA_HOME=/usr/local/cuda-12.2
```

Then check:

```bash
nvc --version
run_gpu test.out /opt/nvidia/hpc_sdk/Linux_x86_64/26.9/compilers/bin/nvaccelinfo | grep -E "Device Name|Revision|CUDA Driver"    # the V100, compute capability 7.0
```

**Why the second line.** The HPC SDK on Krylov ships with CUDA 13, which no longer supports the V100 (Volta, compute capability 7.0); compiling with it fails with `-arch=compute_70 is an unsupported option`. The GPU driver on Krylov supports CUDA up to 12.2, and a CUDA 12.2 toolkit is installed in `/usr/local/cuda-12.2`. `NVHPC_CUDA_HOME` tells `nvc` to use that toolkit instead of the one in the SDK. Do not add a `cuda12.x` option to `-gpu`: it selects only toolkits bundled with the SDK, and fails here.

On your own NVIDIA GPU (see the notice under [*At a glance*](#at-a-glance)), a recent GPU works with the default CUDA of the SDK and needs neither line; set `-gpu` to its compute capability.

### 14.2 Useful flags and environment variables

| What | How |
|---|---|
| See what the compiler did with every loop: parallelized or not, gang/vector mapping, data movement | `-Minfo=accel` (in the Makefile) |
| Build for the GPU | `-acc=gpu -gpu=cc70` |
| Time of every kernel and transfer, printed at exit | `NVCOMPILER_ACC_TIME=1 run_gpu ...` |
| Print every kernel launch and transfer as it happens | `NVCOMPILER_ACC_NOTIFY=3 run_gpu ...` (use on small inputs) |

`run_gpu` passes these variables on to your program.

### 14.3 Developing without a GPU

GCC compiles OpenACC directives and runs them on the host:

```bash
make TOOLCHAIN=gnu
```

This checks that your directives are syntactically valid and that your results are correct, on your own computer. It says nothing about GPU performance, and GCC accepts some code that NVHPC rejects and the reverse. Measure only with `nvc` on the GPU machine.

### 14.4 Sharing the GPU

The machine has one GPU and many users. Two programs on the same GPU may slow each other down and give the wrong picture for both measurements. Therefore:

- **Every GPU run goes through the `run_gpu` wrapper.** It waits until the GPU is free, runs your command with a fixed time limit of **5 minutes**, and, if your program exits successfully, appends the lines of its output that start with `{` (the JSON line of Section 15.1) to the file you name first:

  ```bash
  run_gpu results/x2.jsonl ./bin/kmeans_acc_gpu -i data/blobs_10M.kmf -k 64 -n 20
  ```

- A run that exceeds the limit is killed, and a run that fails adds nothing to the file. Typically the runs required for this project don't need more than a few minutes. In case yours does, experiment with a smaller input until you get a clearer picture of why this occurs.
- Expect full queues near the deadline. Plan your measurements early.

## 15. Starter code of Part B

```text
openacc/
├── Makefile               builds everything for NVHPC (default) or GNU (TOOLCHAIN=gnu)
├── src/
│   ├── common.h, common.c COMPLETE   options, file I/O, timing, inertia, JSON report
│   ├── kmeans_seq.c       COMPLETE   sequential reference: correctness and baseline
│   └── kmeans_acc.c       SKELETON   copy of the reference with the places to change marked
├── tools/
│   ├── gen_blobs.c        COMPLETE   synthetic data: Gaussian blobs, any n, d, k, seed
│   └── compare.py         COMPLETE   compares two runs: centroids and labels
└── results/               your JSON results go here
```

The starter code of Part B is a working sequential program. The OpenACC version is yours to write.

### 15.1 Build and first run

```bash
cd openacc
make  # on your own computer without a GPU: make TOOLCHAIN=gnu
mkdir -p data
./bin/gen_blobs -n 1000000 -d 28 -k 64 -s 1 -o data/blobs_1M.kmf
./bin/kmeans_seq -i data/blobs_1M.kmf -k 64 -n 20 -o results/seq_1M
run_gpu results/first.jsonl ./bin/kmeans_acc_gpu -i data/blobs_1M.kmf -k 64 -n 20 -o results/acc_1M
python3 tools/compare.py results/seq_1M results/acc_1M --d 28
```

Every program prints one JSON line with the parameters, the times and the final inertia, for example:

```json
{"impl": "seq", "input": "data/blobs_1M.kmf", "n": 1000000, "d": 28, "k": 64, "iters": 20,
 "t_read": 0.047, "t_total": 10.30, "t_assign": 10.04, "t_update": 0.259, "t_transfer": 0.0,
 "t_per_iter": 0.515, "inertia": 1.2503711100e+08}
```

All figures in your report should be produced from the data reported in these lines.

### 15.2 Data

The data files use a simple binary format (`.kmf`): two 64-bit integers $n$ and $d$, followed by $n \cdot d$ float32 values, row by row. `gen_blobs` writes points drawn from $k$ Gaussian blobs in random order, so the first $k$ points are a random sample. With $d = 28$, $10^7$ points take 1.1 GB. Generate data on the machine instead of copying it there, and delete files you no longer need.

### 15.3 Working in steps

You work on a single file, `src/kmeans_acc.c`, and improve it step by step: B2, B3, B4. When a step works:

1. **Name it.** Change the name passed to `report()` to the step: `"acc_b2"`, `"acc_b3"`, `"acc_b4_atomic"`, `"acc_b4_partial"`, and `"acc_final"` for the version you submit. The name ends up in every JSON line, so your measurements say which step they belong to.
2. **Check it.** Run it against `kmeans_seq` with `tools/compare.py` (n = $10^6$, k = 64).
3. **Measure it.** Run the measurements that the step and the experiments of Section 17 ask for, through `run_gpu`, before you start the next step. Keep the JSON lines; they are part of your submission.
4. **Optionally commit it.** A helpful strategy is to commit the step to your working repository and tag it (`git tag b2`, ...), so that you can go back to it. You do not submit the code of the intermediate steps, but we may ask you to show one.

Your final version keeps **at least one** of the two update strategies of B4. If you implement both, which is welcome, create a mechanism to select the strategy at compile time with a macro (for example `-DUPDATE_ATOMIC`), so that both can be rebuilt from your submission. If you improve the program further after B4 (experimenting with loop mapping, data layout etc ), do it in the final version and describe each change and its effect in the report.

## 16. Part B tasks

Each task lists what to measure and the questions your report must answer. Keep the answers short: a few sentences and a number or a figure each.

### B1. Baseline and analysis

Build and run `kmeans_seq` on the machine for $n = 10^6$ and $k \in \{8, 64, 256\}$.

**Questions.**
- How does the time per iteration split between assignment and update, and does it scale with $k$ as Section 13.2 predicts?
- What is the arithmetic intensity (operations per byte read from memory) of each step, as a function of $k$ and $d$? Where does each step lie on the V100 roofline?

### B2. First port

Parallelize the loop over points in the assignment step with `parallel loop`. Leave the update step on the host. Do not add data directives yet. Use `-Minfo=accel` to see which arrays the compiler copies, in which direction and how often.

**Question.**
- Run with `NVCOMPILER_ACC_TIME=1`. What fraction of the time is spent in transfers, and is this step faster than `kmeans_seq`? Explain with the numbers of Section 13.3.

### B3. Data management

Keep the data on the device for the whole iteration loop: a data region, `present` clauses in the kernels, and explicit `update` directives only for what must move between host and device in each iteration.

**Question.**
- Which arrays move in each iteration, in which direction, and how many bytes is that? Verify the number with `NVCOMPILER_ACC_TIME`, and say how much faster this step is than B2.

### B4. The update step on the device

Move the update step to the GPU. Many threads add to the same $k \cdot d$ sums at the same time. Implement at least one of the two strategies; implementing both and comparing them is welcome:

1. **Atomic updates.** Each point adds its coordinates to the sums of its centroid with `atomic update`.
2. **Partial sums.** Each gang accumulates private sums for a block of points, and the partial sums are added together in a second step.

Then nothing but the final centroids and labels should move between host and device.

**Questions.**
- How does the time of your strategy change with $k$ (8, 64, 256)? Explain the trend: when do many threads compete for the same address? If you implemented both strategies, compare them.
- Can the `reduction` clause express this step directly in OpenACC? Try it: put an array reduction such as `reduction(+:sum[0:k*d])` on the loop over points. Start with a small input ($n = 10^5$, $k = 8$) and read what `-Minfo=accel` says about the reduction array. Then run it at $n = 10^6$ and $10^7$ with $k = 64$. Expect some of these runs to fail; explain from the compiler's message how much device memory the reduction needs, and how that grows with $n$, $k$ and $d$. This attempt answers the question only: it is not one of the two strategies, and it is not part of the experiments of Section 17.


## 17. Part B experiments

**Data.** Blobs with $d = 28$, 64 blobs, seed 1, and $n \in \{10^6, 4 \cdot 10^6, 10^7\}$.

**Runs.** 20 iterations (`-n 20`) for GPU runs. The sequential version may run fewer iterations for large inputs (`-n 3`); compare times per iteration. Repeat every GPU measurement at least 3 times and report the median.

| Exp. | Run | Report |
|---|---|---|
| X1 | Final version (each update strategy you implemented) against `kmeans_seq`, $n = 10^6$, $k = 64$ | `tools/compare.py` passes: centroids within relative difference $10^{-3}$ and at least 99.9% equal labels. Inertia. |
| X2 | Every step (B2, B3, B4), $n = 10^7$, $k \in \{8, 64, 256\}$, measured when the step was completed | Table and bar chart of the time per iteration, split into assignment, update and transfer. Speedup over the sequential version. |
| X3 | Final version, $n \in \{10^6, 4 \cdot 10^6, 10^7\}$, $k = 64$ | Time per iteration against $n$; achieved bandwidth and FLOP rate of each step. |
| X4 | Every step of X2, $k = 64$ | Roofline plot of the V100 with the assignment and update steps of every step placed on it. |

**Questions on the experiments.**
- X1: why are the centroids of your GPU version not bit-for-bit equal to those of the sequential version, even though the algorithm is the same? Is your final version deterministic from run to run, with each update strategy you implemented?
- X3: does the time per iteration grow linearly with $n$? At what $n$ does the GPU stop being under-used?

## 18. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `mpirun` refuses to start: *running as root is not supported* | You are root, typically in a container. Run as an ordinary user, or add `--allow-run-as-root` for tests only. |
| `mpirun` refuses to start: *not enough slots* | You asked for more processes than cores. Add `--oversubscribe` for development; do not oversubscribe in measured runs. |
| `mpi4py` fails to build during `pip install` | MPI or its headers are missing. Install `libopenmpi-dev` (or `libmpich-dev`) and retry. |
| `check_env.py` reports a thread level other than `MULTIPLE` | Your MPI was built without full thread support; torcpy needs it. Use the distribution's Open MPI or MPICH packages. |
| A torcpy program hangs, and there is a `KeyError` in a `_server` thread | A task object was discarded before its task finished. Keep every object that `submit` returns (Section 3.4). |
| A torcpy program hangs with no error | A task or callback is a lambda or closure and cannot be pickled, or the primary task is waiting for something that only worker 0 of rank 0 can run. |
| A process is killed and the exit status is 137 | The group exceeded its memory limit. Check which step allocates; see Section 4.1. |
| Every evaluation takes far longer than in Section 10.1 | Several thread pools are competing. Check `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)` and process binding. |
| Different results for the same seeds | Something is seeded globally, or depends on the worker or on timing. See the questions of T2 and T3. |
| `ssh` times out | You are outside the university network and the machine needs the VPN, or the port is wrong. Check the email. |
| `ssh` says *Permission denied (publickey,password)* | Wrong user name or password. Check them against the email (Section 19). |
| `ssh` warns that the *remote host identification has changed* | Do not ignore it. Write to the teaching assistants before you connect. |
| `nvc: command not found` | Load the compiler: `module load nvhpc-nompi/26.9` (Section 14.1). |
| `nvc` fails with *-arch=compute_70 is an unsupported option* | `NVHPC_CUDA_HOME` is not set, so the compiler uses CUDA 13, which does not support the V100. Run `export NVHPC_CUDA_HOME=/usr/local/cuda-12.2` (Section 14.1). |
| `nvc` says *A CUDA toolkit matching the current driver version (12.2) ... was not installed* | You added `cuda12.x` to `-gpu`. Remove it, and set `NVHPC_CUDA_HOME` instead (Section 14.1). |
| A GPU run fails with *Out of memory allocating ... bytes of device memory* | Your program asks for more device memory than the GPU has. Read the number in the message: it usually comes from a private or reduction array (see B4). |
| `run_gpu` waits for a long time | Someone else is measuring. Wait, or measure at another time. |
| `run_gpu` prints *killed after ... s* | Your run exceeded the time limit of Section 14.4. Find out why on a smaller input. |

## 19. Access to the GPU machine

Part B runs on a shared Linux machine with one NVIDIA V100 GPU. Each team receives an account by email. The email contains:

- the **host name** of the machine, written below as `<host>`
- the **SSH port**, written below as `<port>`
- your **user name**, written below as `<user>`
- an **initial password**

Log in with `ssh -p <port> <user>@<host>`. The host name is not published in this repository on purpose. Do not commit it, or your credentials, to any repository, and do not share the account with anyone outside your team.

### 19.1 Working on the machine

```bash
run_gpu test.out nvidia-smi                    # the GPU, and whether someone is using it right now
module load nvhpc-nompi/26.9                   # the compiler (Section 14.1)
export NVHPC_CUDA_HOME=/usr/local/cuda-12.2
tmux new -s acc            # a session that survives a dropped connection
                           # detach: Ctrl-b then d; reattach later: tmux attach -t acc
```

## 20. Deliverables and rules

Submit one zip file containing:

- the code of both parts: your Part A code, and the directory `openacc/` with the final version of Part B (Section 15.3);
- a README with installation instructions and the exact command for each run of both parts;
- `requirements.txt` with pinned versions;
- the logs of Part A (`logs/`), the JSON results of Part B (`openacc/results/`, including the measurements of every step), and the scripts that make every figure from them;
- one PDF report with two separate sections: **Part A, at most 20 pages**, and **Part B, at most 12 pages**. Each section states your design decisions, your results and your answers to the questions of its specification.

**Do not include any data.**

In Part B, the final version must build from your submission with `make`, with each update strategy you implemented, and `tools/compare.py` must pass for it (X1). A final version that does not pass is not graded for performance. The intermediate steps are assessed from their JSON results and your report.

### 20.1 Rules

- The machine is intended for Part B, and for the experiments of Part A of students whose own computer is not powerful enough. Part A runs use the CPU cores only, run under the memory limit (Section 4.1).
- Every GPU run goes through the wrapper `run_gpu` (Section 14.4).
- Do not leave programs running after you log out, unless they are inside `tmux` and you are waiting for them.
- Keep only the data you need, and delete large files when you are done.
- The machine is not backed up. Keep your code in your own repository, not only on the machine.
- Problems with access: write to the teaching assistants, from your university e-mail, with your user name and the exact error message.



## 21. References

**Hyperparameter optimization**
- J. Bergstra, Y. Bengio. *Random Search for Hyper-Parameter Optimization.* JMLR 13, 2012. [jmlr.org](https://jmlr.org/papers/v13/bergstra12a.html)
- K. Jamieson, A. Talwalkar. *Non-stochastic Best Arm Identification and Hyperparameter Optimization.* AISTATS 2016. [PMLR 51](https://proceedings.mlr.press/v51/jamieson16.html)
- L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh, A. Talwalkar. *Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization.* JMLR 18, 2018. [jmlr.org](https://jmlr.org/papers/v18/16-558.html)
- L. Li, K. Jamieson, A. Rostamizadeh, E. Gonina, M. Hardt, B. Recht, A. Talwalkar. *A System for Massively Parallel Hyperparameter Tuning.* MLSys 2020. [arXiv:1810.05934](https://arxiv.org/abs/1810.05934)


**Task-based runtimes**
- <a id="ref-torc"></a>[1] P. E. Hadjidoukas, E. Lappas, V. V. Dimakopoulos. *A Runtime Library for Platform-Independent Task Parallelism.* 20th Euromicro International Conference on Parallel, Distributed and Network-Based Processing (PDP), 2012, pp. 229–236. [pdf](https://paragroup.cse.uoi.gr/publications/files/154pdp2012.pdf) · code: [github.com/CEID-HPCLAB/torc_lite](https://github.com/CEID-HPCLAB/torc_lite)
- <a id="ref-torcpy"></a>[2] P. E. Hadjidoukas, A. Bartezzaghi, F. Scheidegger, R. Istrate, C. Bekas, A. C. I. Malossi. *torcpy: Supporting task parallelism in Python.* SoftwareX 12, 100517, 2020. [doi:10.1016/j.softx.2020.100517](https://doi.org/10.1016/j.softx.2020.100517) · code: [github.com/IBM/torc_py](https://github.com/IBM/torc_py)
- <a id="ref-torcalia"></a>[3] A. Sofotasios, D. Metaxakis, C. Stylios, P. Hadjidoukas. *Torcalia.jl: An MPI-based Runtime System for Asynchronous Task Parallelism in Julia.* 2026. [arXiv:2611.30776](https://arxiv.org/abs/2611.30776) · code: [github.com/CEID-HPCLAB/Torcalia.jl](https://github.com/CEID-HPCLAB/Torcalia.jl)

**Data and model**
- P. Baldi, P. Sadowski, D. Whiteson. *Searching for Exotic Particles in High-Energy Physics with Deep Learning.* Nature Communications 5, 2014.
- D. Whiteson. *HIGGS* [Dataset]. UCI Machine Learning Repository, 2014. [doi:10.24432/C5V312](https://doi.org/10.24432/C5V312)
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019. (AdamW)

**GPU programming (Part B)**
- S. Lloyd. *Least squares quantization in PCM.* IEEE Transactions on Information Theory 28(2), 1982.
- OpenACC specification and resources: [openacc.org](https://www.openacc.org/specification)
- NVIDIA HPC SDK documentation: [docs.nvidia.com/hpc-sdk](https://docs.nvidia.com/hpc-sdk/index.html) (compiler user guide, OpenACC getting started guide, release notes)
- NVIDIA. *Tesla V100 GPU Architecture* (whitepaper), 2017.
- S. Williams, A. Waterman, D. Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures.* Communications of the ACM 52(4), 2009.
- Nsight Systems: [docs.nvidia.com/nsight-systems](https://docs.nvidia.com/nsight-systems/index.html)

---

© 2026 CEID HPCLAB. All rights reserved.\
This material is provided for the students of CEID_NE5407 at the University of Patras. Redistribution or reuse without permission is prohibited.\
The model code in `hpo/model.py` and the example programs may be used by students in their submissions.
