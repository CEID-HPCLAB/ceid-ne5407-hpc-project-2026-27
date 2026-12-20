"""The objective function. SKELETON: you write the body.

evaluate(config, r, seed, data_dir) trains `config` from scratch for one epoch
over the first r training rows and scores it on the validation set
(README, Section 8). It is the only function that runs on the workers.

It receives only small arguments: the configuration, r, a seed and the data
directory.
"""

import time

import torch

from .model import build_model, warmup_cosine


def evaluate(config: dict, r: int, seed: int, data_dir: str) -> dict:
    """Return a dict with at least:

        logloss   validation log-loss (ranking uses this)
        auc       validation ROC AUC
        t_total   wall-clock time of the evaluation, in seconds
        t_read    time spent reading training and validation data
        steps     number of optimizer steps, ceil(r / batch_size)

    Outline:

        torch.set_num_threads(1)
        torch.manual_seed(seed)                        # weights, dropout
        model = build_model(config)
        opt   = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
        steps = ceil(r / config["batch_size"])
        sched = warmup_cosine(opt, steps, config["warmup_frac"])
        loss  = torch.nn.BCEWithLogitsLoss()

        for each chunk of the first r rows (hpo.data.iter_chunks):
            normalize, then for each mini-batch, in a seeded order:
                opt.zero_grad(); loss(model(x).squeeze(1), y).backward()
                clip_grad_norm_(model.parameters(), config["clip_norm"])
                opt.step(); sched.step()

        model.eval(); compute log-loss and AUC on the validation set in chunks

    Things to settle (some are questions of README, Section 8.5): the last,
    incomplete batch; batch normalization on a batch of one row; NaN losses;
    a finite log-loss when a probability is exactly 0 or 1.
    """
    raise NotImplementedError
