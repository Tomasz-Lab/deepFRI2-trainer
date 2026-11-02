"""The deepFRI2 training loop.

Optimizer, loss selection, AMP handling, gradient clipping and metrics are unchanged from the
code that produced the released checkpoints. ``wandb.init`` lives in
``deepfri2_trainer.outputs.start_run`` -- run outputs are named after the wandb run, so the
session must be open before training begins; per-epoch metric logging still happens here.
"""

import os
import random
import time

from functools import partial

import numpy as np
import torch
import torch.optim as optim
import tqdm
import wandb
from scipy.special import expit as sigmoid
from scipy.special import softmax

from .losses import MCLossDAG, WeightedFocalLoss, cross_entropy, masked_bce, masked_mse

# `MCMLossDAG` is the pre-rename spelling, still present in archived run configs.
MCLOSS_NAMES = ("MCLossDAG", "MCMLossDAG")

#: Losses for a custom task: multi-task classification, classification, regression.
PLAIN_LOSSES = {"BCE": masked_bce, "CE": cross_entropy, "MSE": masked_mse}

#: What the first three numbers of each metric function are called, per task kind.
METRIC_NAMES = {
    "multilabel": ("precision", "recall", "f1"),
    "multiclass": ("accuracy", "balanced_accuracy", "f1"),
    "regression": ("mse", "mae", "r2"),
}


def format_duration(seconds: float) -> str:
    """``1:23:45`` / ``4m11s`` / ``12s`` -- readable at every scale a run spans."""
    seconds = float(seconds)
    if seconds >= 3600:
        return f"{int(seconds // 3600)}:{int(seconds % 3600 // 60):02d}:{int(seconds % 60):02d}"
    if seconds >= 60:
        return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"
    return f"{seconds:.0f}s"


def seed_everything(seed: int) -> int:
    """Seed python, numpy and torch, and return the seed.

    Makes weight initialisation and batch order reproducible. It does not fix how the GPU
    executes the run: kernel and accumulation-order choices are left to the libraries, so two
    runs of one config on one machine can still differ in the last decimals of each update and
    end up as slightly different models. See the README for what that costs in practice.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return seed


def count_trainable_parameters(model):
    count = 0
    for i in model.named_parameters():
        if i[1].requires_grad:
            count += i[1].numel()
    return count


def initialize_training(
    model,
    learning_rate,
    weights=None,
    loss_fn_name=None,
    loss_fn_kwargs=None,
):
    """Initialize the optimizer and the loss function."""
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    if loss_fn_name in MCLOSS_NAMES:
        assert isinstance(loss_fn_kwargs, dict)
        loss_fn = MCLossDAG(
            A=loss_fn_kwargs["A"],
            num_steps=loss_fn_kwargs.get("num_steps"),
            raw_violation_weight=loss_fn_kwargs.get("raw_violation_weight", 0.0),
            raw_violation_margin=loss_fn_kwargs.get("raw_violation_margin", 0.0),
        )
    elif loss_fn_name in PLAIN_LOSSES:
        loss_fn = PLAIN_LOSSES[loss_fn_name]
        if weights is not None and loss_fn_name != "MSE":  # pos_weight / class weights
            device = next(model.parameters()).device
            loss_fn = partial(loss_fn, weights=torch.as_tensor(weights, device=device))
    elif loss_fn_name is None:
        loss_fn = WeightedFocalLoss(alpha=weights)
    else:
        raise ValueError(
            f"unknown loss_fn_name {loss_fn_name!r}; expected one of "
            f"{sorted((*MCLOSS_NAMES, *PLAIN_LOSSES))} or None (None selects WeightedFocalLoss)"
        )

    return optimizer, loss_fn


def output_scores(logits: np.ndarray, task_kind: str | None, scaler=None) -> np.ndarray:
    """What a model's logits mean as predictions: probabilities, or the values themselves.

    ``scaler`` is a standardised regression task's ``(mean, std)``; predictions are returned
    in the target's original units, which is what the prediction files carry.
    """
    if task_kind == "regression":
        if scaler is not None:
            mean, std = scaler
            return logits * std + mean
        return logits
    if task_kind == "multiclass":
        return softmax(logits, axis=-1)
    return sigmoid(logits)


def process_batch(batch, device, use_embeddings, use_distograms):
    """Move a batch to ``device``, dropping the modalities the model does not consume."""
    _, embeds, disto, targets, masks = batch

    if use_embeddings:
        embeds = embeds.to(device=device)
    else:
        embeds = None

    if use_distograms:
        disto = disto.to(device=device)
    else:
        disto = None

    targets = targets.to(device=device)
    masks = masks.to(device=device)

    return embeds, disto, targets, masks


def train_epoch(
    model,
    train_dataloader,
    optimizer,
    loss_fn,
    device,
    use_embeddings,
    use_distograms,
    pbar: tqdm.tqdm = None,
    max_steps_per_epoch: int | None = None,
    grad_clip_max_norm: float | None = 1.0,
):
    """Run a single training epoch."""
    model.train()
    total_loss = 0
    num_batches = 0
    all_predictions = []
    all_targets = []

    scaler = torch.amp.GradScaler()

    for idx, batch in enumerate(train_dataloader):
        embeds, disto, targets, masks = process_batch(
            batch, device, use_embeddings, use_distograms
        )

        optimizer.zero_grad()

        with torch.amp.autocast(torch.device(device).type):
            logits = model(embeds, disto, masks)

        loss = loss_fn(logits, targets)

        scaler.scale(loss).backward()
        if grad_clip_max_norm is not None and grad_clip_max_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
        scaler.step(optimizer)
        scaler.update()

        # epoch-level metrics are computed over all batches
        all_predictions.append(logits.float().cpu().detach().numpy())
        all_targets.append(targets.cpu().detach().numpy())

        total_loss += loss.item()
        num_batches += 1

        if pbar is not None:
            pbar.set_postfix(
                loss=loss.item(), progress=f"{idx}/{max_steps_per_epoch or len(train_dataloader)}"
            )

        if max_steps_per_epoch is not None and (idx + 1) >= max_steps_per_epoch:
            break

    all_predictions = np.concatenate(all_predictions)
    all_targets = np.concatenate(all_targets)
    train_loss = total_loss / num_batches

    return train_loss, all_predictions, all_targets


def evaluate_model(
    model,
    eval_dataloader,
    loss_fn,
    device,
    use_embeddings,
    use_distograms,
    max_steps_per_epoch: int | None = None,
):
    """Evaluate the model on the evaluation dataset."""
    model.eval()
    eval_predictions = []
    eval_targets = []
    eval_loss = 0
    eval_batches = 0

    with torch.no_grad():
        for idx, batch in enumerate(tqdm.tqdm(eval_dataloader)):
            embeds, disto, targets, masks = process_batch(
                batch, device, use_embeddings, use_distograms
            )

            logits = model(embeds, disto, masks)
            loss = loss_fn(logits, targets)

            eval_predictions.append(logits.float().cpu().detach().numpy())
            eval_targets.append(targets.cpu().numpy())
            eval_loss += loss.item()
            eval_batches += 1

            if max_steps_per_epoch is not None and (idx + 1) >= max_steps_per_epoch:
                break

    eval_predictions = np.concatenate(eval_predictions)
    eval_targets = np.concatenate(eval_targets)
    eval_loss = eval_loss / eval_batches

    return eval_loss, eval_predictions, eval_targets


def calculate_metrics(predictions, targets, threshold=0.3, compute_auroc=False):
    """Macro-averaged precision / recall / F1 over GO terms, plus micro averages.

    Returns ``(macro_precision, macro_recall, macro_f1, extras)``.

    Macro averaging over a very sparse label space needs care about undefined classes, and
    this is where the previous implementation was wrong. Conventions (sklearn's, with
    ``zero_division=np.nan``):

    - precision is undefined for a GO term the model never predicts (tp + fp == 0);
      such terms are excluded from the macro precision.
    - recall is undefined for a GO term with no ground truth (tp + fn == 0); such terms are
      excluded from the macro recall.
    - **F1 is undefined only for terms that are absent from both** -- no ground truth and no
      prediction. A term with ground truth that was never predicted scores F1 = 0 and *must*
      be counted. F1 is therefore computed as ``2 * tp / (predicted + support)``, which is
      the harmonic mean wherever both are defined and gives the right answer in the
      degenerate cases (this is also how sklearn computes it).

    The previous version computed ``f1 = 2pr/(p+r)`` elementwise, so a never-predicted term
    inherited precision's NaN and was dropped by ``nanmean``. With a few hundred predicted
    terms out of a few thousand, that averaged F1 over only the terms the model happened to
    fire on and inflated it several-fold (e.g. macro F1 0.17 where sklearn reports 0.005,
    alongside macro recall 0.006). Reported F1 values from before this fix are not comparable
    with the ones after it.

    The three macro numbers are still averaged over different sets of terms, so F1 is not
    ``2PR/(P+R)`` of the reported P and R -- that is inherent to nan-skipping macro
    averaging. ``extras`` therefore also carries the micro averages (which are mutually
    consistent) and the class counts each macro average is over.

    Vectorized numpy, ~17x faster than sklearn at this problem size (~110K proteins x 5467 GO
    terms) and numerically identical to it (asserted in tests/test_metrics.py).

    ``compute_auroc`` adds AUROC to ``extras``. It is sklearn, looping per class in Python,
    which is fine for a few labels and far too slow for GO's thousands.

    Missing labels (NaN, from a custom multi-task CSV) count as neither true nor predicted,
    which takes them out of tp/fp/fn -- the only counts used here.
    """
    preds_bin = (sigmoid(predictions) >= threshold).astype(np.float64)
    t = targets.astype(np.float64)
    missing = None
    if np.isnan(t.sum()):  # a single pass over GO-sized arrays, which never have gaps
        missing = np.isnan(t)
        t[missing] = 0
        preds_bin[missing] = 0
    # float64 accumulation: float32 sums over ~10^5 proteins lose enough precision to show up
    # against sklearn.
    tp = (preds_bin * t).sum(axis=0)
    fp = (preds_bin * (1 - t)).sum(axis=0)
    fn = ((1 - preds_bin) * t).sum(axis=0)

    predicted = tp + fp   # terms the model fired on -> precision defined
    support = tp + fn     # terms with ground truth  -> recall defined

    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(predicted > 0, tp / np.where(predicted > 0, predicted, 1), np.nan)
        recall = np.where(support > 0, tp / np.where(support > 0, support, 1), np.nan)
        f1_denominator = predicted + support
        f1 = np.where(
            f1_denominator > 0, 2 * tp / np.where(f1_denominator > 0, f1_denominator, 1), np.nan
        )

        total_tp, total_fp, total_fn = float(tp.sum()), float(fp.sum()), float(fn.sum())
        micro_precision = total_tp / (total_tp + total_fp) if total_tp + total_fp > 0 else np.nan
        micro_recall = total_tp / (total_tp + total_fn) if total_tp + total_fn > 0 else np.nan
        micro_denominator = micro_precision + micro_recall
        micro_f1 = (
            2 * micro_precision * micro_recall / micro_denominator
            if np.isfinite(micro_denominator) and micro_denominator > 0
            else np.nan
        )

    extras = {
        "precision_micro": float(micro_precision),
        "recall_micro": float(micro_recall),
        "f1_micro": float(micro_f1),
        "classes_predicted": int((predicted > 0).sum()),
        "classes_with_support": int((support > 0).sum()),
        "classes_total": int(tp.shape[0]),
    }

    if compute_auroc:
        from sklearn.metrics import roc_auc_score  # noqa: PLC0415

        aurocs = []
        for i in range(t.shape[1]):
            rows = slice(None) if missing is None else ~missing[:, i]
            labels = t[rows, i]
            if 0 < labels.sum() < labels.size:  # undefined unless both classes are present
                aurocs.append(roc_auc_score(labels, predictions[rows, i]))
        extras["auroc"] = float(np.mean(aurocs)) if aurocs else float("nan")
    return (
        float(np.nanmean(precision)),
        float(np.nanmean(recall)),
        float(np.nanmean(f1)),
        extras,
    )


def calculate_regression_metrics(predictions, targets, scaler=None):
    """The regression counterpart of :func:`calculate_metrics`, averaged over the tasks.

    Returns ``(mse, mae, r2, extras)`` -- same shape as the classification tuple, so callers
    need not care which they got. Each task is scored on the proteins that have its label. R2
    and the correlations are undefined when a task's targets or predictions are constant;
    those drop out of the mean rather than counting as zero.
    """
    from scipy.stats import pearsonr, spearmanr  # noqa: PLC0415

    if scaler is not None:
        # Undo the training-time standardisation so MSE / RMSE / MAE are in the target's own
        # units. R2 and the correlations are invariant under this, and come out unchanged.
        mean, std = scaler
        predictions = predictions * std + mean
        targets = targets * std + mean

    per_task = []
    for y, p in zip(targets.T.astype(np.float64), predictions.T.astype(np.float64)):
        labelled = ~np.isnan(y)
        y, p = y[labelled], p[labelled]
        mse = ((p - y) ** 2).mean()
        defined = y.size > 1 and y.std() > 0 and p.std() > 0
        per_task.append((
            mse,
            np.abs(p - y).mean(),
            1 - mse / y.var() if defined else np.nan,
            pearsonr(y, p)[0] if defined else np.nan,
            spearmanr(y, p)[0] if defined else np.nan,
        ))
    mse, mae, r2, pearson, spearman = np.array(per_task).T

    extras = {
        "rmse_mean": float(np.nanmean(np.sqrt(mse))),
        "pearson_mean": float(np.nanmean(pearson)),
        "spearman_mean": float(np.nanmean(spearman)),
        "tasks": int(predictions.shape[1]),
    }
    return float(np.nanmean(mse)), float(np.nanmean(mae)), float(np.nanmean(r2)), extras


def calculate_multiclass_metrics(predictions, targets):
    """Accuracy, balanced accuracy and macro F1 for one-of-K labels (one-hot targets).

    Same ``(a, b, c, extras)`` shape as the other two metric functions.
    """
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score  # noqa: PLC0415

    y, p = targets.argmax(axis=1), predictions.argmax(axis=1)
    return (
        float(accuracy_score(y, p)),
        float(balanced_accuracy_score(y, p)),
        float(f1_score(y, p, average="macro", zero_division=0)),
        {"classes": int(targets.shape[1])},
    )


def calculate_fmax(predictions, targets, propagate=None, steps: int = 51,
                   max_proteins: int | None = None, seed: int = 0):
    """Protein-centric Fmax -- the CAFA metric, computed on the eval split.

    For each threshold: precision averaged over proteins with at least one prediction, recall
    averaged over all proteins, F = 2PR/(P+R); the maximum over thresholds is returned with the
    threshold that achieved it.

    Unlike the loss it is insensitive to calibration (only the ranking and the best threshold
    matter), and unlike macro/micro F1 at a fixed threshold it is protein-centric. With
    ``propagate`` (a :class:`~deepfri2_trainer.utils.losses.DAGPropagator`) this reproduces the
    between-model differences of the real CAFA evaluation.

    ``max_proteins`` subsamples the rows with a fixed seed, so the estimate is comparable
    across epochs. It exists for the train split: propagating all probabilities every
    epoch would cost gigabytes, while a fixed 10k-protein sample costs the same as eval.

    Missing labels (NaN): a term with no label in the split is not scored -- it is still
    propagated through, so a GO-term subset task keeps the full model's hierarchy -- and any
    remaining NaN counts as negative.
    """
    if max_proteins is not None and predictions.shape[0] > max_proteins:
        rows = np.random.default_rng(seed).choice(
            predictions.shape[0], size=max_proteins, replace=False
        )
        predictions, targets = predictions[rows], targets[rows]

    probabilities = sigmoid(predictions)
    if propagate is not None:
        probabilities = propagate(probabilities)
    if np.isnan(np.sum(targets)):  # one pass; GO targets never have gaps and are not copied
        scored = ~np.isnan(targets).all(axis=0)
        probabilities, targets = probabilities[:, scored], np.nan_to_num(targets[:, scored])
    truth = targets.astype(bool)
    support = np.maximum(truth.sum(axis=1), 1)

    best_f, best_threshold = 0.0, 0.0
    for threshold in np.linspace(0.01, 0.99, steps):
        predicted = probabilities >= threshold
        n_predicted = predicted.sum(axis=1)
        covered = n_predicted > 0
        if not covered.any():
            continue
        true_positives = (predicted & truth).sum(axis=1)
        precision = (true_positives[covered] / n_predicted[covered]).mean()
        recall = (true_positives / support).mean()
        if precision + recall > 0:
            f = 2 * precision * recall / (precision + recall)
            if f > best_f:
                best_f, best_threshold = float(f), float(threshold)
    return best_f, best_threshold


def log_metrics(
    train_loss,
    eval_loss,
    all_predictions,
    all_targets,
    eval_predictions,
    eval_targets,
    prfs_train,
    prfs_eval,
    epoch,
    log_wandb=True,
    eval_fmax=None,
    train_fmax=None,
    seconds=None,
    task_kind=None,
):
    """Log metrics to console and wandb if enabled."""
    metrics = {
        "train_loss": train_loss,
        "eval_loss": eval_loss,
        "train_predictions_mean": np.mean(all_predictions),
        "train_predictions_std": np.std(all_predictions),
        "eval_predictions_mean": np.mean(eval_predictions),
        "eval_predictions_std": np.std(eval_predictions),
    }
    # The three headline numbers, plus whatever the metric function left in `extras`.
    names = METRIC_NAMES[task_kind or "multilabel"]  # a GO run is multi-label too
    for split, prfs in (("train", prfs_train), ("eval", prfs_eval)):
        metrics.update({f"{split}/{name}": value for name, value in zip(names, prfs)})
        metrics.update({f"{split}/{key}": value for key, value in (prfs[3] or {}).items()})

    if task_kind not in (None, "multilabel"):
        eval_fmax = train_fmax = None  # Fmax needs multi-label outputs; other custom tasks leave it at nan
    if eval_fmax is not None:
        metrics["eval/fmax"], metrics["eval/fmax_threshold"] = eval_fmax
    if train_fmax is not None:
        metrics["train/fmax"], metrics["train/fmax_threshold"] = train_fmax
    if seconds is not None:
        metrics["epoch_seconds"] = seconds

    if log_wandb:
        wandb.log(metrics, step=epoch + 1)

    print(f"Epoch {epoch + 1}" + (f"  [{format_duration(seconds)}]" if seconds else ""))
    print(f"Train - Loss: {train_loss:.4f}")
    print(f"Eval  - Loss: {eval_loss:.4f}")

    if task_kind == "regression":
        for split, prfs in (("Train", prfs_train), ("Eval ", prfs_eval)):
            extras = prfs[3] or {}
            print(
                f"{split} - MSE/RMSE/MAE/R2: {prfs[0]:.4f}"
                f" / {extras.get('rmse_mean', float('nan')):.4f} / {prfs[1]:.4f} / {prfs[2]:.4f}"
                f" | Pearson/Spearman: {extras.get('pearson_mean', float('nan')):.4f}"
                f" / {extras.get('spearman_mean', float('nan')):.4f}"
            )
        return
    if task_kind == "multiclass":
        for split, prfs in (("Train", prfs_train), ("Eval ", prfs_eval)):
            print(f"{split} - accuracy / balanced accuracy / macro F1: "
                  f"{prfs[0]:.4f} / {prfs[1]:.4f} / {prfs[2]:.4f}")
        return

    if eval_fmax is not None:
        train_part = f"  train {train_fmax[0]:.4f}" if train_fmax is not None else ""
        print(
            f"Eval  - Fmax : {eval_fmax[0]:.4f} (tau={eval_fmax[1]:.2f})  <- CAFA proxy"
            f"{train_part}"
        )
    for split, prfs in (("Train", prfs_train), ("Eval ", prfs_eval)):
        extras = prfs[3] or {}
        print(
            f"{split} - macro P/R/F1: {prfs[0]:.4f} / {prfs[1]:.4f} / {prfs[2]:.4f}"
            f" | micro P/R/F1: {extras.get('precision_micro', float('nan')):.4f}"
            f" / {extras.get('recall_micro', float('nan')):.4f}"
            f" / {extras.get('f1_micro', float('nan')):.4f}"
            f" | GO terms predicted/with support/total:"
            f" {extras.get('classes_predicted')}/{extras.get('classes_with_support')}"
            f"/{extras.get('classes_total')}"
            + (f" | AUROC: {extras['auroc']:.4f}" if "auroc" in extras else "")
        )


def train_model(
    model,
    train_dataloader,
    eval_dataloader,
    num_epochs: int = 20,
    learning_rate=1e-4,
    use_distograms=True,
    use_embeddings=True,
    threshold=0.3,
    log_wandb=True,
    weights=None,
    loss_fn_name=None,
    loss_fn_kwargs=None,
    grad_clip_max_norm: float | None = 1.0,
    max_steps_per_epoch: int | None = None,
    on_epoch_end=None,
    propagate=None,
    fmax_max_proteins: int | None = 10_000,
    task_kind: str | None = None,
    target_scaler=None,
):
    """
    Universal training function that can use embeddings, distograms, or both.

    Args:
        model: The model to train
        train_dataloader: DataLoader for training data
        eval_dataloader: DataLoader for evaluation data
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        use_distograms: Whether to use distogram data
        use_embeddings: Whether to use embedding data
        threshold: Threshold for binary classification
        log_wandb: Whether to log per-epoch metrics to the active wandb run
        grad_clip_max_norm: Per-step gradient clipping max norm
        max_steps_per_epoch: Optional cap on train/eval batches per epoch (smoke tests)
        on_epoch_end: Optional ``callback(epoch, model, record)`` run after every epoch, where
            ``record`` holds that epoch's losses and metrics. Used to checkpoint each epoch.
        propagate: Optional DAG propagator; enables the protein-centric train/eval Fmax.
        fmax_max_proteins: Cap on proteins used for Fmax (fixed subsample, comparable across
            epochs); keeps the train-split Fmax affordable.
        task_kind: None for a GO run (macro P/R/F1 + Fmax). "multilabel" adds AUROC to P/R/F1
            and Fmax (unpropagated unless ``propagate`` is given, e.g. a subset of GO terms);
            "multiclass" reports accuracy and macro F1, "regression" MSE/MAE/R2 (no Fmax).

    Returns:
        Trained model and evaluation metrics, including ``history``: one record per epoch.
    """
    device = next(model.parameters()).device

    optimizer, loss_fn = initialize_training(
        model,
        learning_rate,
        weights,
        loss_fn_name=loss_fn_name,
        loss_fn_kwargs=loss_fn_kwargs,
    )
    total_epochs = max(1, int(num_epochs))
    history: list[dict] = []
    training_started = time.perf_counter()

    # Training loop
    with tqdm.trange(total_epochs, desc="Training") as pbar:
        for epoch in pbar:
            epoch_started = time.perf_counter()
            train_loss, all_predictions, all_targets = train_epoch(
                model,
                train_dataloader,
                optimizer,
                loss_fn,
                device,
                use_embeddings,
                use_distograms,
                pbar,
                max_steps_per_epoch=max_steps_per_epoch,
                grad_clip_max_norm=grad_clip_max_norm,
            )

            eval_loss, eval_predictions, eval_targets = evaluate_model(
                model,
                eval_dataloader,
                loss_fn,
                device,
                use_embeddings,
                use_distograms,
                max_steps_per_epoch=max_steps_per_epoch,
            )

            if task_kind == "regression":
                prfs_train = calculate_regression_metrics(all_predictions, all_targets, target_scaler)
                prfs_eval = calculate_regression_metrics(eval_predictions, eval_targets, target_scaler)
            elif task_kind == "multiclass":
                prfs_train = calculate_multiclass_metrics(all_predictions, all_targets)
                prfs_eval = calculate_multiclass_metrics(eval_predictions, eval_targets)
            else:
                auroc = task_kind is not None  # few enough labels for sklearn to keep up
                prfs_train = calculate_metrics(all_predictions, all_targets, threshold, auroc)
                prfs_eval = calculate_metrics(eval_predictions, eval_targets, threshold, auroc)

            eval_fmax = train_fmax = (float("nan"), float("nan"))
            if task_kind in (None, "multilabel"):  # a multi-label task gets Fmax over its own labels
                eval_fmax = calculate_fmax(
                    eval_predictions, eval_targets, propagate, max_proteins=fmax_max_proteins
                )
                train_fmax = calculate_fmax(
                    all_predictions, all_targets, propagate, max_proteins=fmax_max_proteins
                )

            log_metrics(
                train_loss,
                eval_loss,
                all_predictions,
                all_targets,
                eval_predictions,
                eval_targets,
                prfs_train,
                prfs_eval,
                epoch,
                log_wandb,
                eval_fmax=eval_fmax,
                train_fmax=train_fmax,
                seconds=time.perf_counter() - epoch_started,
                task_kind=task_kind,
            )

            record = {
                "epoch": epoch + 1,
                "seconds": time.perf_counter() - epoch_started,
                "train_loss": train_loss,
                "eval_loss": eval_loss,
                "train_metrics": prfs_train,
                "eval_metrics": prfs_eval,
                "eval_fmax": eval_fmax[0],
                "eval_fmax_threshold": eval_fmax[1],
                "train_fmax": train_fmax[0],
            }
            # Flatten the headline metrics (accuracy/balanced_accuracy/f1, or mse/mae/r2) onto
            # the record so `training.selection_metric` can name one. Without this the only
            # selectable numbers are eval_loss and eval_fmax, and for many-class classification
            # eval_loss is the wrong thing to select on -- cross-entropy bottoms out early and
            # then rises while accuracy is still improving.
            for _name, _value in zip(METRIC_NAMES[task_kind or "multilabel"], prfs_eval):
                record[f"eval_{_name}"] = float(_value)
            for _key, _value in (prfs_eval[3] or {}).items():
                record[f"eval_{_key}"] = float(_value)
            history.append(record)
            if on_epoch_end is not None:
                on_epoch_end(epoch + 1, model, record)

    elapsed = time.perf_counter() - training_started
    per_epoch = elapsed / max(1, len(history))
    print(f"training time: {format_duration(elapsed)} total, {format_duration(per_epoch)} per epoch")

    return model, {
        "history": history,
        "training_seconds": elapsed,
        "seconds_per_epoch": per_epoch,
        "train_loss": train_loss,
        "eval_loss": eval_loss,
        "train_metrics": prfs_train,
        "eval_metrics": prfs_eval,
        "all_predictions": all_predictions,
        "all_targets": all_targets,
        "eval_predictions": eval_predictions,
        "eval_targets": eval_targets,
        "experiment_name": wandb.run.name if wandb.run is not None else None,
    }
