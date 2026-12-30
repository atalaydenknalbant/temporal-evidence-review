"""Choose 3 of 6 temporal views without using visual features or labels."""
from itertools import combinations

import numpy as np
import torch

TRIPLES = tuple(combinations(range(6), 3))
OPTIONS = {
    "open8": ("maximum", (0.025,), 0.5),
    "mote8": ("witness", (0.18, 0.30), 8.0),
    "xclip": ("witness", (0.18, 0.30), 8.0),
}


def proposals(original, length):
    """Native views, a gap filler, a full span and a tail span in that order."""
    times = np.asarray(original)
    if times.shape != (3, 8) or times.dtype.kind not in "iu":
        raise ValueError("Expected a 3 by 8 grid of integer frame indices")
    if not isinstance(length, (int, np.integer)) or length < 8:
        raise ValueError("Expected an integer length of at least 8 frames")
    if times.min() < 0 or times.max() >= length:
        raise ValueError("Frame outside the recording")
    times = times.astype(np.int64, copy=False)
    grid = np.arange(length)

    def distances(exclude):
        points = np.unique(np.delete(times, exclude, axis=0))
        at = np.searchsorted(points, grid)
        left = points[np.maximum(at - 1, 0)]
        right = points[np.minimum(at, len(points) - 1)]
        return np.minimum(abs(grid - left), abs(grid - right))

    gaps = [distances(i) for i in range(3)]
    omit = min(range(3), key=lambda i: ((gaps[i] ** 2).sum(), gaps[i].max(), -i))
    gap = gaps[omit]
    fill = []
    for _ in range(8):
        choices = np.flatnonzero(gap == gap.max())
        point = int(choices[len(choices) // 2])
        fill.append(point)
        gap = np.minimum(gap, np.abs(grid - point))
        gap[fill] = -1

    span = min(length - 1, max(7, int(np.median(times[:, -1] - times[:, 0]))))
    full = np.rint(np.linspace(0, length - 1, 8))
    tail = np.rint(np.linspace(length - 1 - span, length - 1, 8))
    return np.vstack([times, np.sort(fill), full, tail]).astype(np.int64)


def select(grids, lengths, model):
    """Return the selected triple for each of N candidate arrays of shape (6,8)."""
    family, lags, tilt = OPTIONS[model]
    times = torch.as_tensor(grids, dtype=torch.float64)
    span = torch.as_tensor(lengths, dtype=torch.float64)
    if times.shape != (len(span), 6, 8) or (span < 8).any():
        raise ValueError("Bad proposal dimensions or recording length")
    fraction = times / (span[:, None, None] - 1)
    ticks = (torch.arange(56, dtype=torch.float64) + 0.5) / 56
    triples = torch.as_tensor(TRIPLES)
    end = fraction[..., None] - ticks
    closest_end = end.abs().amin(2)[:, triples]
    costs = []
    for lag in lags:
        precursor = end + lag
        closest_start = precursor.abs().amin(2)[:, triples]
        if family == "maximum":
            costs.append(closest_end.amin(2).maximum(closest_start.amin(2)))
        else:
            # The 2 cyclic shifts cover all 6 distinct view assignments.
            cross = torch.minimum(
                closest_start.square() + closest_end.roll(1, 2).square(),
                closest_start.square() + closest_end.roll(-1, 2).square(),
            ).amin(2).sqrt()
            earlier = precursor.abs().cummin(2).values[:, :, :-1]
            paired = (earlier.square() + end[:, :, 1:].square()).amin(2).sqrt()
            costs.append(paired[:, triples].amin(2) + cross)
    cost = torch.stack(costs, 2).mean(2) @ (tilt * ticks).softmax(0)
    # Match the deterministic tie rule of the paper.
    return triples[(cost * 1e10).round().argmin(1)]


def plan(original, length, model):
    grid = proposals(original, length)
    chosen = select(grid[None], [length], model)[0].tolist()
    return tuple(chosen), grid[chosen]
