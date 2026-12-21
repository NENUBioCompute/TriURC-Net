"""Compact AAL statistics, within-region texture and disease priors learned on training data."""
import numpy as np
from sklearn.preprocessing import StandardScaler


def anatomical_view(images):
    mean, std, coverage = images[..., 0], images[..., 1], images[..., 2]
    valid = coverage > 0.15
    typical = (mean * valid).sum(-1, keepdims=True) / valid.sum(-1, keepdims=True).clip(1)
    asymmetry = mean[..., 0::2] - mean[..., 1::2]
    return np.concatenate((mean, mean - typical, std, coverage, asymmetry), axis=-1)


def normalized_views(images, masks, train, source="compact"):
    raw = anatomical_view(images) if source == "compact" else images.reshape(*images.shape[:2], -1)
    features = np.zeros_like(raw)
    for m in range(2):
        fit = raw[train[masks[train, m]], m]
        scaler = StandardScaler().fit(fit)
        scaler.scale_ = np.maximum(scaler.scale_, 0.04 if source == "compact" else 0.025)
        features[:, m] = scaler.transform(raw[:, m]).clip(-7, 7) * masks[:, m, None]
    return features


def table_view(c, fit):
    center = np.nanmedian(c[fit], axis=0)
    scale = np.maximum(np.nanstd(c[fit], axis=0), 0.1)
    known = np.isfinite(c)
    return np.column_stack((np.where(known, (c - center) / scale, 0), known.astype(float)))


def standardize(x, mask, fit, floor):
    output = np.zeros_like(x, dtype=np.float32)
    for m in range(2):
        raw = x[fit[mask[fit, m]], m]
        scaler = StandardScaler().fit(raw)
        scaler.scale_ = scaler.scale_.clip(floor)
        output[:, m] = scaler.transform(x[:, m]).clip(-6, 6) * mask[:, m, None]
    return output


def effect(values, mask, y, train):
    width = values.shape[2]
    weights = np.ones((2, width), dtype=np.float32)
    for m in range(2):
        minus = train[(y[train] == 0) & mask[train, m]]
        plus = train[(y[train] == 1) & mask[train, m]]
        if min(len(minus), len(plus)) < 4:
            continue
        a, b = values[minus, m], values[plus, m]
        delta = (a.mean(0) - b.mean(0)) / np.sqrt(0.30 + 0.5 * (a.var(0) + b.var(0)))
        weights[m] = np.sqrt(1 + 2 * np.minimum((delta / 0.30) ** 2, 2.0))
    return weights


def shared_importance(block, present, labels, fit):
    """Shrink each task's standardized effects toward a common disease profile."""
    effects = []
    strengths = []
    for target in labels.T:
        effects.append(effect(block, present, target, fit))
        counts = np.array([((target[fit] == c)[:, None] & present[fit]).sum(0) for c in (0, 1)])
        minority = counts.min(0)
        strengths.append(minority / (minority + 64.0))
    effects = np.asarray(effects)
    strength = np.asarray(strengths, dtype=np.float32)[:, :, None]
    return strength * effects + (1 - strength) * effects.mean(0)


def importance(blocks, real, labels, fit, groups):
    weights = [shared_importance(x, real, labels, fit) for x in blocks]
    # Match [axis, statistic, region, half] in crh_arf_spatial.
    texture = weights[1].reshape(len(labels.T), 2, 3, 3, 90, 2).mean((2, 3, 5))
    local = weights[0][:, :, :360].reshape(len(labels.T), 2, 4, 90).mean(2)
    pooled = (local + texture) / 2
    network = (pooled @ groups / groups.sum(0))[:, :, groups.argmax(1)]
    prior = 0.7 * pooled + 0.3 * network
    weights[0][:, :, :90] = 0.5 * (weights[0][:, :, :90] + prior)
    fine = weights[1].reshape(len(labels.T), 2, 3, 3, 90, 2)
    fine[:] = 0.7 * fine + 0.3 * prior[:, :, None, None, :, None]
    return weights
