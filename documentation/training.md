# Training

Training fits the three deepFRI2 models of one ontology from scratch on GO labels.

```bash
python train.py --ontology MF                         # all models: sequence -> structure -> fusion
python train.py --ontology MF --stages fusion         # one stage
python train.py --ontology MF --train-on train+eval   # train on everything (production)
python train.py --ontology MF --max-steps-per-epoch 2 --set training.num_epochs=1 --no-wandb  # smoke test
```

`python train.py --help` and the docstring of [`train.py`](../train.py) list every option.

## Outputs

One directory per run, `<runs_dir>/<ontology>__<model type>__<run name>/`, where the run name
is the wandb name (`local-<timestamp>` with `--no-wandb`):

```
<run>.pth                            weights, loadable by deepFRI2 inference
<run>_best.pth, <run>_last.pth       the two candidate epochs (see below)
labels_<run>.json                    output index -> GO term
config_<run>.yaml                    merged config + provenance (commits, machine, selected epoch, checks)
predictions{,_test,_cazy}_<run>.tsv  eval, test and CAZy predictions
log.txt                              console output of this run
source/                              snapshot of the code that produced the run
```

Every run also adds `START` and `DONE` (or `FAILED`) lines to the shared `<runs_dir>/training.log`.

To ship a run with deepFRI2, copy `<run>.pth` and `labels_<run>.json` (and the calibration file,
if any) to `deepFRI2/params/<ontology>/` and add the run name to `MODEL_NAMES` in deepFRI2's
`config.py`.

## Checkpoint selection

Training keeps two checkpoints: the best epoch so far by `training.selection_metric`
(`_best.pth`) and the last epoch (`_last.pth`). `training.selection` decides which one becomes
`<run>.pth`:

| `selection` | Ships |
|---|---|
| `last` | the final epoch |
| `best_strict` | the best epoch |
| `best` | the final epoch if within `selection_tolerance` (0.002) of the best, else the best |
| `best_min` (default) | the best epoch from `selection_min_epoch` (5) onwards |

`best_min` keeps the first epochs from shipping: early on a metric can be high for the wrong
reason (for example, a classifier predicting only the majority class).

The selection metric is `eval_fmax`: protein-centric Fmax on the eval split, propagated over the
GO graph — the CAFA metric computed during training. Eval loss and fixed-threshold F1 peak at
different epochs and do not follow CAFA.

**Note:** with `--train-on train+eval` there is no held-out split, so every rule effectively
ships the final epoch and the eval metrics are not held out.

The fusion gate can also be trained on proteins its sub-models have not seen; see
[held-out fusion gate](retraining.md#held-out-fusion-gate).

## Logged metrics

Each epoch logs loss, eval Fmax (and train Fmax on a 10,000-protein subsample), and macro and
micro precision, recall and F1. Macro averages skip terms where they are undefined (as in
scikit-learn with `zero_division=nan`), so macro F1 is not computed from macro precision and
recall.
