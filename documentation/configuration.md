# Configuration

Hyperparameters and paths live in YAML files in `configs/`, not on the command line. Three files
are merged for every run:

| File | Contents |
|---|---|
| `paths.yaml` | machine-specific roots (`project_location`, `deepfri2_src`, `runs_dir`) and the `layout:` of the data tree. The only file to edit when moving to another machine. |
| `data.yaml` | dataset and GO versions, annotation threshold, sequence length, batch size, workers |
| `sequence.yaml`, `structure.yaml`, `fusion.yaml` | architecture, optimiser, loss, epochs, initial weights |

In `paths.yaml`, `{project_location}` expands to the data-tree root. Values containing a
`{placeholder}` must be quoted.

A `per_ontology:` block in a model config is merged in for the selected ontology:

```yaml
per_ontology:
  BP:
    training:
      num_epochs: 15
```

`--set` overrides any key (dotted path, value parsed as YAML):

```bash
python train.py --ontology MF --set training.num_epochs=5 data.batch_size=16
```

`--config-dir DIR` replaces the whole `configs/` directory, which keeps an experiment's settings
next to the experiment.

## Defaults

The defaults reproduce the released models: annotation threshold 50, data version `20250908`,
GO version `20250722`; sequence 20 epochs at 1e-4, structure 20 epochs at 2e-4 with class
weights, fusion 20 epochs at 1e-4. The one deliberate change is checkpoint selection
(`best_min`, see [training](training.md)). `run.sh` lists the commands used for the released
models.

## Initial weights

Each model config has a `weights` block per ontology:

- **sequence / structure run**: the checkpoint to start from; `null` trains from scratch;
- **fusion run**: the two frozen sub-models (required; default: the released ones).

They can be overridden per run:

```bash
python train.py --ontology CC --stages fusion --weights-sequence <run> --weights-structure <run>
```

A reference is a wandb run name, a run directory name or a path to a `.pth`. When the sequence
and structure models are trained in the same call, the fusion stage uses them automatically.

`python train.py --import-released` copies the released checkpoints (named in deepFRI2's
`config.py :: MODEL_NAMES`) into ordinary run directories, so they can be referred to by name.

## Reproducibility

`training.seed` (default 42) seeds Python, NumPy, PyTorch and the dataloaders. On a GPU, two runs
with the same seed still differ slightly, because some kernels accumulate in a non-fixed order;
expect Fmax to vary by a few thousandths between repeats. Runs on different GPUs or library
versions are not comparable at that level. `config_<run>.yaml` records the machine, GPU, driver
and library versions.

By default, cuDNN executes the Structural prober's convolutions in TF32. To make results
reproducible between GPU and CPU, this is disabled (`cudnn_allow_tf32: false` in
`structure.yaml`), as for the released models.
