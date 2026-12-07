"""The four frozen WESAD models of PRE_DECLARED.md Amendment 8, loaded read-only.

THE ONLY MODELS THAT SCORE PERSONAL DATA
----------------------------------------
wearable-ml refits the HR_mean threshold, SVM, random forest and MLP once on the
15 WESAD subjects (eval/freeze_final.py) and saves them in models/final/ with a
model card. This module loads exactly those files and nothing else. Before
anything is unpickled, the sha256 of every file is compared with the card; if a
file is missing, or any hash, the feature list or the scikit-learn version
differs, loading raises FinalModelsUnavailable and nothing is scored. Nothing
here fits, tunes or saves a model, and no file is ever opened for writing.

FEATURES
--------
The five heart-rate features HR_mean, HR_std, HR_min, HR_max, HR_slope, in that
order, with HR_slope in bpm per second (health.arousal.basic_features). The
models were fitted on WESAD at R2 (3 s bins, Amendment 5).

The directory is settings.FINAL_MODELS_DIR (default: <WEARABLE_ML_DIR>/models/final).
"""

import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache

from django.conf import settings

FEATURE_NAMES = ["HR_mean", "HR_std", "HR_min", "HR_max", "HR_slope"]
CARD_FILENAME = "model_card.json"

#: (key, display name), in the order every page shows them.
MODEL_NAMES = [("threshold", "Threshold (HR_mean cut)"), ("svm", "SVM"),
               ("rf", "Random forest"), ("mlp", "MLP")]
MODEL_KEYS = [key for key, _ in MODEL_NAMES]


class FinalModelsUnavailable(Exception):
    """The frozen models are missing, altered or cannot be loaded."""


@dataclass(frozen=True)
class FinalModels:
    models: dict          # key -> {"cut": ...} for the threshold, else a fitted Pipeline
    card: dict

    @property
    def distribution(self):
        """The WESAD R2 training statistics, in the shape out_of_distribution reads."""
        return {"features": self.card["training_distribution"]}

    @property
    def threshold(self):
        return float(self.models["threshold"]["cut"])

    @property
    def n_windows(self):
        return int(self.card["training_table"]["n_windows"])

    @property
    def n_subjects(self):
        return int(self.card["training_table"]["n_subjects"])


def final_dir():
    return settings.FINAL_MODELS_DIR


#: sha256 per (path, size, modified, changed) in this process. A file is hashed
#: once, and again whenever any of those change, so an altered or replaced file
#: is still caught on the next request without re-reading megabytes every time.
_HASHES = {}


def _sha256(path):
    status = os.stat(path)
    stamp = (os.path.abspath(path), status.st_size, status.st_mtime_ns, status.st_ctime_ns)
    if stamp not in _HASHES:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        _HASHES[stamp] = digest.hexdigest()
    return _HASHES[stamp]


def cache_fingerprint(final):
    """sha256 of the verified model card (which holds every frozen file's
    sha256 and the scikit-learn version), for keying cached model output; None
    for anything not loaded from verified files, such as test stand-ins."""
    entries = final.card.get("models") or {}
    if any("sha256" not in (entries.get(key) or {}) for key in MODEL_KEYS):
        return None
    return hashlib.sha256(json.dumps(final.card, sort_keys=True).encode()).hexdigest()


def read_card(directory=None):
    """The model card as a dict. Raises FinalModelsUnavailable if absent or unreadable."""
    path = os.path.join(directory or final_dir(), CARD_FILENAME)
    if not os.path.exists(path):
        raise FinalModelsUnavailable(
            "The frozen model card was not found at {}. Run python -m eval.freeze_final "
            "in wearable-ml, or set FINAL_MODELS_DIR.".format(path))
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as exc:
        raise FinalModelsUnavailable("The model card could not be read: {}".format(exc))


def verify(directory=None):
    """(card, {key: path}) after checking every file against the card. Loads nothing."""
    directory = directory or final_dir()
    card = read_card(directory)
    if card.get("features") != FEATURE_NAMES:
        raise FinalModelsUnavailable(
            "The model card lists features {} but this dashboard computes {}. Nothing is "
            "scored.".format(card.get("features"), FEATURE_NAMES))
    paths = {}
    for key in MODEL_KEYS:
        entry = card.get("models", {}).get(key)
        if not entry:
            raise FinalModelsUnavailable("The model card has no entry for {}.".format(key))
        path = os.path.join(directory, entry["file"])
        if not os.path.exists(path):
            raise FinalModelsUnavailable("Frozen model file missing: {}".format(path))
        actual = _sha256(path)
        if actual != entry["sha256"]:
            raise FinalModelsUnavailable(
                "Frozen model file {} does not match its model card (sha256 {}... expected "
                "{}...). It may have been altered or re-trained; nothing is scored."
                .format(entry["file"], actual[:12], entry["sha256"][:12]))
        paths[key] = path
    return card, paths


def load(directory=None):
    """The verified frozen models. Hashes are checked on every call (re-read only
    when a file's size or times change, see _sha256); the unpickled objects are
    cached per (directory, hashes)."""
    card, paths = verify(directory)
    try:
        import sklearn
    except ImportError as exc:
        raise FinalModelsUnavailable(
            "scikit-learn is not installed, so the frozen models cannot be loaded ({}).".format(exc))
    expected = card.get("versions", {}).get("scikit-learn")
    if sklearn.__version__ != expected:
        raise FinalModelsUnavailable(
            "The frozen models were saved by scikit-learn {}, but {} is installed. Refusing "
            "to load them rather than trust a migrated model.".format(expected, sklearn.__version__))
    key = tuple((k, paths[k], card["models"][k]["sha256"]) for k in MODEL_KEYS)
    return FinalModels(models=_unpickle(key), card=card)


@lru_cache(maxsize=2)
def _unpickle(key):
    import joblib

    models = {}
    for name, path, _ in key:
        try:
            if path.endswith(".json"):
                with open(path, "r", encoding="utf-8") as handle:
                    models[name] = json.load(handle)
            else:
                models[name] = joblib.load(path)
        except Exception as exc:  # a corrupt or incompatible file
            raise FinalModelsUnavailable("Frozen model {} could not be loaded: {}".format(name, exc))
    return models


def predict_all(final, rows):
    """{key: (labels, scores)} for the same windows, from every frozen model.

    labels: 1 = stress-like, 0 = non-stress. scores: threshold HR_mean - cut, SVM
    decision function, RF and MLP probability of stress (used only for AUROC).
    """
    import numpy as np
    import pandas as pd

    if not rows:
        return {key: ([], []) for key in MODEL_KEYS}
    # Named columns in the fitted order: the right numbers in the wrong order
    # raise nothing, they just give a different answer.
    frame = pd.DataFrame(rows)[FEATURE_NAMES]
    out = {}
    for key in MODEL_KEYS:
        model = final.models[key]
        if key == "threshold":
            scores = frame["HR_mean"].to_numpy(dtype=float) - float(model["cut"])
            labels = (scores > 0).astype(int)
        else:
            labels = np.asarray(model.predict(frame)).astype(int)
            scores = (model.decision_function(frame) if key == "svm"
                      else model.predict_proba(frame)[:, 1])
        out[key] = ([int(v) for v in labels], [float(v) for v in scores])
    return out


EVIDENCE_METRICS = [("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy"),
                    ("auroc", "AUROC")]


def card_rows(card):
    """One display row per model from the card: its entry and its WESAD evidence as
    [(metric title, {mean, ci_low, ci_high})], pre-declared and (MLP) exploratory."""
    rows = []
    for key, title in MODEL_NAMES:
        entry = card.get("models", {}).get(key, {})
        evidence = card.get("wesad_evidence", {}).get(key, {})

        def pick(block):
            return [(name, block[metric]) for metric, name in EVIDENCE_METRICS if metric in block]

        rows.append({"key": key, "title": title, "entry": entry,
                     "pre_declared": pick(evidence.get("pre_declared_R2_amendment5", {})),
                     "exploratory": pick(evidence.get("exploratory_R2_amendment7a_max_iter_2000", {})),
                     "note": evidence.get("note", "")})
    return rows
