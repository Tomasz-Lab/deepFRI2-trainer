# deepFRI2-trainer

Training, fine-tuning and retraining of the [deepFRI2](https://github.com/Tomasz-Lab/deepFRI2)
protein function predictor. Input datasets (sequences, distograms, ESM-2 embeddings) come from
[FRIdata](https://github.com/Tomasz-Lab/FRIdata); this repository only reads them.

deepFRI2 predicts Gene Ontology (GO) terms for a protein, separately for each of the three
ontologies: Molecular Function (MF), Cellular Component (CC) and Biological Process (BP). For
each ontology it uses three models. The first table lists them in the order they are trained;
each row is one training stage:

| Stage | Model | Input | Loss |
|---|---|---|---|
| `sequence` | Sequence analyzer | ESM-2 embeddings | `MCLossDAG` |
| `structure` | Structural prober | Cα distograms | `WeightedFocalLoss` |
| `fusion` | Fusion model | frozen sequence + frozen structure model, trainable gate | `MCLossDAG` |

The Sequence analyzer reads the protein sequence, through its ESM-2 language-model embeddings.
The Structural prober reads the 3D structure, as a map of distances between residues. The Fusion
model combines the two: it keeps both models fixed and learns, for each GO term, how much to
trust each of them. `MCLossDAG` uses the GO hierarchy and penalises child terms that score
higher than their parent terms. `WeightedFocalLoss` puts more weight on rare and hard examples.

The second table shows the workflow: the script for each step and what it produces. Each step
reads the output of the previous one:

| Step | Script | Produces |
|---|---|---|
| preprocessing | `preprocess.py` | labels in the model's format (target matrix), train/eval split |
| training | `train.py` | trained models (checkpoints), their predictions |
| evaluation | `validate.ipynb` | accuracy scores (CAFA), figures, tables |
| calibration | `calibrate.py` | per-GO-term precision/recall curves (used in interpretability report) |

## Setup

```bash
conda env create -f environment.yml && conda activate deepfri2_trainer
wandb login                      # optional; --no-wandb trains offline
```

All paths are in `configs/paths.yaml`. They are built from three roots, each of which can be set
by an environment variable, so a new machine usually needs no edit to the file:

| Root | Environment variable | What it is |
|---|---|---|
| `project_location` | `PROJECT_LOCATION` | the working tree holding the sibling repositories |
| `source_data` | `DEEPFRI2_SOURCE_DATA` | the published training inputs: GO graph, target matrices, splits |
| `fridata_root` | `DEEPFRI2_FRIDATA` | the FRIdata embedding and distogram stores |

The source data is published with the paper; the embedding and distogram stores are too large to
archive and are rebuilt with FRIdata. Hyperparameters are in
`configs/{data,sequence,structure,fusion}.yaml`; any key can be overridden with `--set`.

```bash
export DEEPFRI2_SOURCE_DATA=/path/to/source_data/training
export DEEPFRI2_FRIDATA=/path/to/the/fridata/stores
```

Details: [configuration](documentation/configuration.md).

## Preprocessing

Turns GO annotations into the target matrix: which of the model's GO terms each protein has.
It also splits proteins into train and eval sets so that no eval protein is similar in sequence
to a training protein (MMseqs2 clustering).

```bash
python preprocess.py --dry-run           # check that every input exists
python preprocess.py --ontology MF
```

Details: [preprocessing](documentation/preprocessing.md).

## Training

`train.py` trains the three models of one ontology from scratch on the preprocessed GO labels,
selects the best epoch on the eval split and writes predictions for the eval and test sets and
for CAZy (an independent benchmark of carbohydrate-active enzymes).

```bash
python train.py --import-released                    # once: make the released models available by name
python train.py --ontology MF                        # all three stages
python train.py --ontology MF --stages fusion        # the fusion gate only
python train.py --ontology MF --train-on train+eval  # production setting: no held-out split
```

Each stage writes one run directory under `runs_dir` (set in `configs/paths.yaml`) with the
checkpoint, its GO-term list, the full config, the predictions and a log.

Details: [training](documentation/training.md).

## Fine-tuning

Starts from a released (or any trained) checkpoint and trains it further on a new, usually
smaller dataset that labels only some GO terms; the remaining terms are treated as missing.

```bash
python train.py --task NAME --stages sequence --weights-sequence <checkpoint>
```

Details: [fine-tuning](documentation/fine_tuning.md).

## Retraining

The same architectures trained from scratch on any labels: classification, multi-label
classification or regression, one CSV per split.

```bash
python preprocess.py --task NAME --task-type classification --train-csv ... --train-dataset ...
python train.py --task NAME
```

**Held-out fusion gate.** By default the fusion gate is trained on the same proteins as the
sub-models. Alternatively, the sub-models can be trained on 90 % of the train split and the gate
on the remaining 10 %, so it learns how far to trust each sub-model on proteins they have not
seen. This works in training, fine-tuning and retraining alike, and pays off mainly on tasks where
structure adds information beyond sequence (e.g. fold classification).

Details: [retraining](documentation/retraining.md).

## Evaluation

[`validate.ipynb`](validate.ipynb) compares runs with each other and with other methods using
[CAFA-evaluator](https://github.com/BioComputingUP/CAFA-evaluator), the standard benchmark for
protein function prediction. It reports Fmax (the best F1 over score thresholds), Smin (a
distance that penalises missed and wrong terms), precision–recall and coverage, unweighted and
weighted by how informative each term is, and draws the paper's figures and tables.

Details: [evaluation](documentation/evaluation.md).

## Calibration

A given score (e.g. 0.5) does not mean the same for every GO term. Calibration measures, per GO
term, the precision and recall at each score, so that deepFRI2's interpretability reports can say how far
a given prediction can be trusted.

```bash
python calibrate.py --ontology MF
```

Details: [calibration](documentation/calibration.md).

## Layout

```
configs/                    paths, data versions, hyperparameters
preprocess.py               CLI: GO annotations or label CSVs -> target matrix
train.py                    CLI: training, fine-tuning, retraining
calibrate.py                CLI: per-GO-term calibration
validate.ipynb              CAFA evaluation, figures, tables
run.sh                      commands used for the released models
documentation/              details of each step
src/deepfri2_trainer/
    model.py                model definitions (copy of deepFRI2's, checked for parity)
    load_model.py           config -> model, checkpoint loading
    config.py               config merging and path resolution
    data.py                 target-matrix loading, dataloaders
    train.py, pipeline.py   training loop and stage orchestration
    predict.py, outputs.py  prediction files, run directory, logs, wandb
    preprocess.py           GO target matrix and split
    csv_target_matrix.py    target matrix from label CSVs
    calibrate.py            per-GO-term threshold sweep
    import_released.py      import of the released checkpoints
    parity.py, sanity.py    automatic checks
    utils/                  losses, training loop, dataloader, split, CAFA evaluator, figures
```

Automatic checks run with every training: [checks](documentation/checks.md).

## Troubleshooting

If you run into installation problems, find a bug, or would like to propose an improvement, please raise an issue or write directly to p.szczerbiak[at]sanoscience.org.
