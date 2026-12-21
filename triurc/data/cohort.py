"""Array contract shared by training, replay and evaluation."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

LABELS = ("CN", "SMCI", "PMCI", "MCI", "AD")


TASKS = {
    "CN-AD": ("CN", "AD"),
    "CN-MCI": ("CN", "MCI"),
    "MCI-AD": ("MCI", "AD"),
    "SMCI-PMCI": ("SMCI", "PMCI"),
}


def task_labels(fine, task):
    negative, positive = TASKS[task]
    labels = fine if task == "SMCI-PMCI" else fine.replace({"SMCI": "MCI", "PMCI": "MCI"})
    return labels.map({negative: 0, positive: 1}).to_numpy()


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch in {path}")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding="utf8")


def validate_split(parts, subject):
    n = len(subject)
    if not all(p.ndim == 1 and p.dtype.kind in "iu" and len(p) for p in parts):
        raise ValueError("Expected nonempty integer partitions")
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(n))
    if sum(len(np.unique(subject[p])) for p in parts) != len(np.unique(subject)):
        raise ValueError("Subject overlap across train/validation/test")


@dataclass
class Cohort:
    image: np.ndarray
    fine: np.ndarray
    clinical: np.ndarray
    available: np.ndarray
    subject: np.ndarray
    diagnosis: np.ndarray
    membership: np.ndarray
    splits: dict
    fingerprint: str

    @property
    def labels(self):
        fine = pd.Series(np.asarray(LABELS)[self.diagnosis])
        return np.column_stack([task_labels(fine, t) for t in TASKS])

    @classmethod
    def load(cls, folder):
        path = folder / "cohort.npz"
        signature = digest(path)
        if (folder / "manifest.json").exists():
            check(path, read(folder / "manifest.json")["cohort.npz"])
        with np.load(path, allow_pickle=False) as z:
            splits = {
                i: tuple(z[f"{key}_{i}"] for key in ("train", "validation", "test"))
                for i in range(1, 6)
            }
            obj = cls(
                **{
                    k: z[k]
                    for k in (
                        "image",
                        "fine",
                        "clinical",
                        "available",
                        "subject",
                        "diagnosis",
                        "membership",
                    )
                },
                splits=splits,
                fingerprint=signature,
            )
        obj.validate()
        return obj

    def validate(self):
        n = len(self.subject)
        for key, shape in dict(
            image=(n, 2, 90, 11),
            fine=(n, 2, 1620),
            clinical=(n, 4),
            available=(n, 2),
            subject=(n,),
            diagnosis=(n,),
            membership=(90, 7),
        ).items():
            a = getattr(self, key)
            if a.shape != shape or np.isinf(a).any() or (key != "clinical" and np.isnan(a).any()):
                raise ValueError(f"Invalid {key}, expected {shape}")
        if (
            self.subject.dtype.kind != "i"
            or self.diagnosis.dtype.kind != "i"
            or set(self.diagnosis) != set(range(5))
        ):
            raise ValueError("Expected integer subjects and all five diagnosis codes")
        if self.available.dtype != bool or not self.available.any(1).all():
            raise ValueError("At least one real image per visit is required")
        if any(
            x.dtype != np.float32 for x in (self.image, self.fine, self.clinical, self.membership)
        ):
            raise ValueError("Expected float32 features and membership")
        g = self.membership
        if not (np.isin(g, [0, 1]).all() and (g.sum(1) == 1).all() and g.sum(0).all()):
            raise ValueError("Invalid anatomical membership")
        for parts in self.splits.values():
            validate_split(parts, self.subject)
            tr = parts[0]
            if len(np.unique(self.subject[tr[self.available[tr].all(1)]])) < 4:
                raise ValueError("Need at least four paired training subjects")
            if not np.isfinite(self.clinical[tr]).any(0).all():
                raise ValueError("Missing clinical field in training set")
            if any(set(self.diagnosis[p]) != set(range(5)) for p in parts):
                raise ValueError("Every partition needs all five classes")
        np.testing.assert_array_equal(
            np.sort(np.concatenate([s[2] for s in self.splits.values()])), np.arange(n)
        )
