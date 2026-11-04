# Evaluation

Evaluation scores trained runs, [deepFRI](https://github.com/flatironinstitute/deepFRI) and other
reference methods (competitors) on the eval, test and CAZy sets with
[CAFA-evaluator](https://github.com/BioComputingUP/CAFA-evaluator), and produces the paper's
figures and tables in [`validate.ipynb`](../validate.ipynb).

Runs, method names and colours are set in the notebook's **Setup** cell; paths come from
`configs/paths.yaml`. If `cafaeval` is not installed, point `CAFA_EVALUATOR_SRC` at a checkout's
`src` directory.

```python
paths = EvalPaths.from_configs()
ev = CafaEvaluation(paths)
ev.add_runs({"MF": {"deepFRI2 (fusion)": "<run name>"}})
ev.add_deepfri1(DEEPFRI1)
ev.add_competitors(COMPETITORS, keep=KEEP)

curves = ev.curves                        # one row per (method, ontology, split, threshold)
ev.summary(weighted=True)                 # Fmax, threshold, precision, recall, coverage, Smin
figures.panel(curves, split="test", ontology="MF", weighted=True)   # F1, PR, S, coverage
```

Metrics are protein-centric: precision over proteins with at least one prediction, recall over
all proteins, Fmax and Smin over thresholds. `weighted=True` weights each term by its information
accretion (`ia` in `paths.yaml`); without that file only unweighted metrics are available.

Each method is scored once and cached next to its predictions
(`cafa-{eval,test,cazy}-all_<name>.pickle`); `CafaEvaluation(paths, recompute=True)` rescores.
Figures save as png + pdf, tables as csv + tex, under names that state what they show.

**Note:** `summary()` reports Smin as the minimum of the selected column; CAFA-evaluator's own
tables choose the threshold by the unweighted S, so their weighted S can be slightly higher.

Code: [`utils/evaluator.py`](../src/deepfri2_trainer/utils/evaluator.py),
[`utils/figures.py`](../src/deepfri2_trainer/utils/figures.py).
