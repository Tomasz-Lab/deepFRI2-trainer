# Fine-tuning

Fine-tuning trains an existing deepFRI2 model further on a new dataset, keeping its architecture
and its full GO output layer. The new dataset usually labels only some of the model's GO terms
(for example, ten ligand-binding terms); all other terms are **missing labels**.

## Missing labels

A missing label is an empty cell in the labels CSV, stored as NaN. It takes no part in the loss
(`MCLossDAG`, `WeightedFocalLoss`) or in the metrics. Inside the hierarchical loss it counts as
not positive, so a labelled negative term still constrains its descendants. Without NaN the
losses are unchanged.

## Steps

1. **Labels.** One CSV per split, keyed by protein id, with one column per output GO term of the
   starting model, **in the model's order** (`labels_<run>.json`). Label the terms you have
   (0/1); leave the rest empty. Labels should be propagated to ancestors within the labelled
   terms, as for GO.

2. **Target matrix.** Build it as a multi-label task (see [retraining](retraining.md)):

   ```bash
   python preprocess.py --task NAME --task-type multi-task-classification \
       --train-csv train.csv --train-dataset fridata/train \
       --eval-csv  valid.csv --eval-dataset  fridata/valid \
       --test-csv  test.csv  --test-dataset  fridata/test
   ```

   A custom task has no label hierarchy and trains with BCE. To fine-tune as deepFRI2 was
   trained:
   - replace the task's `adjacency.pkl` with the ontology's `adjacency.pkl` (same term order);
   - in the task's `overrides.yaml`, replace the `training:` block with
     `training: {selection_metric: eval_fmax}`, so each stage keeps its own loss
     (`MCLossDAG` or `WeightedFocalLoss`) and selection follows CAFA Fmax.

3. **Train**, starting from the existing checkpoints:

   ```bash
   python train.py --task NAME --stages sequence  --weights-sequence  <released sequence run>
   python train.py --task NAME --stages structure --weights-structure <released structure run>
   python train.py --task NAME --stages fusion \
       --weights-sequence <fine-tuned sequence run> --weights-structure <fine-tuned structure run>
   ```

## Recommendations

- Fewer epochs than for training from scratch are usually enough (e.g. `training.num_epochs=10`).
- `data.drop_last_train: true` drops an incomplete last batch; a batch of one protein breaks the
  structure model's BatchNorm.
- `data.train_subset: <file of protein ids>` restricts the train split, e.g. for a
  [held-out fusion gate](retraining.md#held-out-fusion-gate).
- Unlabelled outputs are not constrained during fine-tuning, so the model's accuracy on them
  drops. Use the fine-tuned model for the fine-tuned terms, and the original model for the rest.
