# Automatic checks

Every training run checks that its model can be used by deepFRI2 inference, and that each stage
has loaded and written what it should. Neither check stops training.

## Parity with deepFRI2 inference

The trainer keeps its own copy of the model definitions
([`model.py`](../src/deepfri2_trainer/model.py)), so architectures can be changed here without
touching inference. Every run checks that the two have not drifted apart
([`parity.py`](../src/deepfri2_trainer/parity.py)):

1. **source**: each architecture class compared line by line with deepFRI2's `model.py`;
2. **checkpoint**: the trained checkpoint loaded into the inference classes (`strict=True`) and
   the outputs compared.

The verdict goes to the console, `config_<run>.yaml`, `training.log` and wandb. The report states
when deepFRI2 can no longer run the checkpoint.
`--no-parity-check` (or `deepfri2_src: null`) skips it when no deepFRI2 checkout is available.

## Sanity checks

Run in every stage ([`sanity.py`](../src/deepfri2_trainer/sanity.py)):

| Check | Catches |
|---|---|
| `check_label_space` | model output width different from the number of labels |
| `report_trainable_parameters` | a fusion sub-model that is not frozen |
| `check_fusion_branches` | a sub-model loaded wrongly (frozen branches must reproduce its own predictions) |
| `check_prediction_file` | a truncated or out-of-range prediction file |
