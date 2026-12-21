"""Generate a small, fully artificial feature archive without any external inputs."""
from io import BytesIO
from pathlib import Path

import numpy as np


SEED = 314159


def arrays():
    rng = np.random.default_rng(SEED)
    # Each fold has all five labels under every observation pattern.
    fold, diagnosis, pattern = np.indices((5, 5, 5), dtype=np.int64).reshape(3, -1)
    # The last visit repeats a participant in the same fold.
    subject = (fold * 5 + diagnosis) * 4 + pattern.clip(max=3)
    available = np.column_stack((pattern != 1, pattern != 0))
    n = len(subject)
    traits = rng.normal(size=(100, 90))[subject]
    signal = np.array([-0.6, -0.2, 0.2, 0.0, 0.6])[diagnosis]
    latent = traits + signal[:, None] * np.cos(np.arange(90) / 12)
    clinical = np.column_stack((
        rng.integers(55, 86, 100)[subject] + (pattern == 4),
        rng.integers(0, 2, 100)[subject],
        rng.integers(8, 21, 100)[subject],
        rng.integers(0, 3, 100)[subject],
    )).astype(np.float32)
    clinical[pattern == 2, 3] = np.nan

    # These bounded random features exercise the input schema. They do not
    # approximate anatomy or estimate a distribution from patient records.
    shape = (n, 2, 90)
    mean = np.array([0., 1.])[None, :, None] + 0.15 * latent[:, None]
    mean += rng.normal(0, 0.12, shape)
    spread = rng.uniform(0.1, 0.6, shape)
    coverage = rng.uniform(0.55, 1.0, shape)
    hist = rng.dirichlet(np.ones(8), size=shape)
    image = np.concatenate((np.stack((mean, spread, coverage), axis=-1), hist), axis=-1)
    halves = (n, 2, 3, 90, 2)
    fine = np.stack((
        mean[:, :, None, :, None] + rng.normal(0, 0.07, halves),
        rng.uniform(0.5, 1, halves),
        rng.uniform(0, 0.25, halves),
    ), axis=3).reshape(n, 2, 1620)
    image[~available] = 0
    fine[~available] = 0
    out = dict(image=image.astype(np.float32), fine=fine.astype(np.float32),
               subject=subject, diagnosis=diagnosis, clinical=clinical, available=available,
               membership=np.eye(7, dtype=np.float32)[np.arange(90) % 7],
               synthetic_seed=np.int64(SEED))
    for i in range(5):
        test = fold == i
        val = fold == (i + 1) % 5
        for key, mask in (("train", ~(test | val)), ("validation", val), ("test", test)):
            out[f"{key}_{i + 1}"] = np.flatnonzero(mask).astype(np.int64)
    return out


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "cohort.npz"
    payload = BytesIO()
    np.savez_compressed(payload, **arrays())
    if path.exists():
        if path.read_bytes() != payload.getvalue():
            raise ValueError(f"Refusing to overwrite {path}. Choose a new --output.")
    else:
        with path.open("xb") as stream:
            stream.write(payload.getvalue())
    print(f"Synthetic data only: 125 simulated visits, 100 fictional participants. {path}")
    return path
