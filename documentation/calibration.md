# Calibration

Calibration measures, per GO term, how precise and complete predictions are at each score. CAFA
gives one number per ontology and does not say what a given score means for a given GO term: a
fusion score of 0.92 can mean 39 % precision on one term and 95 % on another, because frequent
and rare terms peak at very different thresholds.

[`calibrate.py`](../calibrate.py) sweeps the threshold per GO term, per sub-model and per split
over the prediction files a run has written, and saves precision, recall and F1 curves next to
the fusion checkpoint:

```bash
python calibrate.py --dry-run          # resolved paths, inputs checked
python calibrate.py                    # the released models, all ontologies
python calibrate.py --ontology MF --sequence <run> --structure <run> --fusion <run>
```

Output: `<runs_dir>/MF__fusion__<run>/calibration_<run>.json`. Copied into
`deepFRI2/params/<ontology>/`, it adds a row of precision/recall/F1 panels to every deepFRI2
interpretability report, marking the score the protein received.

**Note:** when eval and test disagree on a term, the cause is usually the small number of proteins.
