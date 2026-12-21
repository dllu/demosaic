# Research checkout

The [inference guide](../docs/usage.md) covers all five CLI modes, including how to select the separate Stage 2 NAFNet weights. Their model parameters, engine settings and training records are linked from the [model guide](../docs/current-model.md).

The source checkout also supports data preparation, training and evaluation. For a full checkout, run `git sparse-checkout disable` if sparse checkout was enabled.

```sh
source scripts/env.sh
uv sync --locked --extra dev --extra eval --extra nonlocal --extra fast
.venv/bin/python -m demosaic.cli --help
.venv/bin/python -m demosaic.experiments.cli models
PYTHONPATH=.:src:scripts .venv/bin/pytest -q
```

Historical reports use the original checkpoint-first `demosaic infer` syntax. From the research checkout, substitute `python -m demosaic.cli` for that executable. The archived `demosaic-experiment` command corresponds to `python -m demosaic.experiments.cli`.

For an older run, check its checkpoint SHA256 before replaying it. The December 4 storage receipt identifies superseded weights retired from the workstation and lists the affected PSNR chart entries. [Checkpoint availability and file ledger](../docs/storage.md#december-4-external-checkpoint-retirement)

[Archived workflows and recipes](archive) contains superseded study-specific training, queuing and review scripts and model recipes. Their original bytes and paths, matching imports and configurations are available together in the [pre-cleanup tree](https://github.com/dllu/demosaic/tree/3b2e916efab53dbc3114a978bd2e48aedd9ead83). Use a detached worktree to replay a study in its original layout.

```sh
git worktree add --detach ../demosaic-research 3b2e916efab53dbc3114a978bd2e48aedd9ead83
```

[Experiment status](../docs/experiments.md) · [Archived command reference](../docs/research-usage.md) · [Report index](../docs/research-index.md) · [Timestamped decisions](../diary/index.md)
