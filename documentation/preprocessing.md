# Preprocessing

Preprocessing turns GO annotations into the labels the models are trained on, and splits the
proteins into train and eval sets.

```bash
python preprocess.py --dry-run                      # resolved config, every input checked
python preprocess.py --ontology MF                  # all three steps
python preprocess.py --ontology MF --steps split    # re-split only
python preprocess.py --set annotation_threshold=70  # a different label space
```

## Target matrix

[`preprocess.py`](../preprocess.py) builds the **target matrix** that `train.py` reads:

| File | Contents |
|---|---|
| `go_indices.pkl` | GO term -> output index of the model |
| `protein_vectors{,_eval,_test}.pkl` | the labels of every protein |
| `weights.pkl` | per-term loss weights |
| `adjacency.pkl` | the GO graph among the output terms (used by the hierarchical loss) |

## Steps

For GO it runs three steps, each runnable alone with `--steps`:

| Step | Produces |
|---|---|
| `targets` | target matrix, CAFA ground truth, test-set FASTA (slow: reads the annotation tables) |
| `split` | homology-aware train/eval split |
| `cazy` | labels of the CAZy benchmark in the model's term order |

**Label space.** A GO term becomes an output if at least `annotation_threshold` proteins carry
it. The ground truth used by CAFA covers the full GO graph and high-quality annotations only.

**Split.** Sequences are clustered with MMseqs2 at `min_seq_id`, and whole clusters are assigned
to train or eval, so no eval protein has a close homologue in training. Of `num_trials` random
assignments the one that best balances every term between the two sets is kept.

**Rebuild or reproduce.** Two settings in `configs/data.yaml :: preprocess`:

| Setting | `null` | set |
|---|---|---|
| `go_indices_from` | derive the term order from the graph | reuse an existing `go_indices.pkl` |
| `split.adopt_from` | compute the split | copy an existing `train.tsv` / `eval.tsv` |

Leave both set to reproduce the released label space and split; set both to `null` for a new model.

Each run appends its output, with the date and command, to `data/data.log`.

For labels from CSV files instead of GO, see [retraining](retraining.md).
