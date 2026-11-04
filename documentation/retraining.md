# Retraining

Retraining trains the deepFRI2 architecture from scratch on any dataset of structures with
labels: classification, multi-label classification or regression.

## Input generation

Run [FRIdata](https://github.com/Tomasz-Lab/FRIdata) over the structures of each split. Each
dataset holds `dataset.json`, ESM-2 embeddings and distograms. If a dataset was moved after it
was built, the loader finds its root from the dataset's own location.

## Preprocessing

Prepare one labels CSV per split, keyed by protein id, e.g.:

```csv
protein_id,label
P12345,1.7
```

Then run:

```bash
python preprocess.py --task NAME --task-type TYPE \
    --train-csv train.csv --train-dataset fridata/train \
    --eval-csv  valid.csv --eval-dataset  fridata/valid \
    --test-csv  test.csv  --test-dataset  fridata/test
```

| `--task-type` | Label columns | Output | Loss | Selected on |
|---|---|---|---|---|
| `classification` | one, integer classes | softmax | cross-entropy, balanced class weights | `eval_accuracy` |
| `multi-task-classification` | two or more, 0/1 | sigmoid per label | BCE, `pos_weight` = n_neg / n_pos | `eval_f1` |
| `regression` | one, real | one value | MSE | `eval_spearman_mean` |
| `multi-task-regression` | two or more, real | one value per label | MSE | `eval_spearman_mean` |

- The split is taken as given, one CSV and dataset per split.
- Empty cells are missing labels; they count in neither the loss nor the metrics.
- Column names: `--id-column` (default `protein_id`), `--label-columns y1,y2` (default `label`).
- Ids are matched to the dataset automatically (bare id, `<id>_A` or the AlphaFold name).
- Regression targets are standardised on the train split; predictions and reported errors are
  converted back to the original units.

Output: `<custom_tasks_dir>/NAME/target_matrix/` and `overrides.yaml`, which `train.py --task NAME`
reads (`--set` still wins).

**Note:** unmatched ids are skipped silently; check the `Number of proteins` lines at the start
of training.

## Training

```bash
python train.py --task NAME                   # all models: sequence -> structure -> fusion
python train.py --task NAME --stages fusion   # one stage
```

Everything works as for GO, except: no CAZy set, no Fmax for non-GO tasks, and the metrics follow
the task (accuracy and macro F1; P/R/F1 and AUROC; MSE, RMSE, MAE, R², Pearson, Spearman).

## Held-out fusion gate

The fusion gate learns, per output, how much to trust each sub-model. Trained on the same proteins
as the sub-models, it sees their predictions on data they have already fitted, where both look
better than they are on new proteins; the gate then tends to favour whichever sub-model fits the
training data most closely, usually the sequence model. A **held-out gate** avoids this: the
sub-models are trained on most of the train split, and the gate on the rest, where the sub-models'
predictions look as they will on new proteins.

```bash
# fit90.txt / ho10.txt: a random 90 / 10 split of the train protein ids, one per line
python train.py --task NAME --stages sequence structure --set data.train_subset=fit90.txt
python train.py --task NAME --stages fusion --set data.train_subset=ho10.txt \
    --weights-sequence <sequence run> --weights-structure <structure run>
```

`data.train_subset` takes a file of protein ids (first column) and restricts the train split to
them; the label space, class weights and eval split stay those of the full task. It works the
same for [training](training.md) on GO and for [fine-tuning](fine_tuning.md).

## Recommendations

- Use the held-out gate when the structure is expected to carry information the ssequence does not (e.g. fold classification). Choose between the held-out and the standard gate
on the eval split.
