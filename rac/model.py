"""Model specific RAC text banks, feature pooling and final decisions."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from . import consensus, evidence, pooling, schedule

ROOT = Path(__file__).resolve().parent / "banks"
VOCABULARIES = ("ucf101", "hmdb51", "k600_split1", "k600_split2", "k600_split3")
PROFILES = json.loads((ROOT / "profiles.json").read_text(encoding="utf8"))
MODELS = tuple(PROFILES)
# Temperature multiplier, confidence power, anchor bonus, wording and description weights.
RECIPES = {
    "open8": (100.0, 1.0, 0.125, 0.6, 0.2),
    "mote8": (80.0, 0.5, 0.0, 0.4, 0.2),
}


@lru_cache(maxsize=1)
def vector_table(folder=ROOT):
    files = json.loads((folder / "files.json").read_text(encoding="utf8"))
    parts = []
    for name in sorted(files):
        path = folder / name
        if path.parent != folder or hashlib.sha256(path.read_bytes()).hexdigest() != files[name]:
            raise ValueError("Missing or inconsistent text table")
        if path.suffix == ".npy":
            parts.append(np.load(path, allow_pickle=False))
    return np.vstack(parts)


def project(a, b):
    dot = (a * b).sum(-1, keepdim=True)
    length = (b * b).sum(-1, keepdim=True).clamp_min(0.01)
    return (dot / length).clamp(0.0, 1.0) * b


class RAC:
    """Score contextual features with Reciprocal Anchor Consensus."""

    def __init__(self, model, classes, device="cpu"):
        if model not in MODELS or classes not in VOCABULARIES:
            raise ValueError("Unknown model or vocabulary")
        self.model = model
        self.device = torch.device(device)
        self.recipe = PROFILES[model]["recipe"]
        self.threshold = 1.5
        self.settings = RECIPES[self.recipe]
        self.dim = PROFILES[model]["dim"]
        folder = ROOT if model in ("open8", "mote8", "xclip") else ROOT / model
        prefix = f"{model}_{classes}_"
        vectors = vector_table(folder)
        with np.load(folder / "vocabulary.npz", allow_pickle=False) as archive:
            self.names = archive[prefix + "names"].tolist()
            self.words = {
                field: vectors[archive[prefix + field]]
                for field in ("base", "name", "action", "first_real", "first_blank",
                              "second_real", "second_blank")
            }
        if vectors.shape[1] != self.dim:
            raise ValueError("Bank dimension mismatch")
        self.neighbor = consensus.neighbors(self.words["base"])
        self.base = torch.as_tensor(self.words["base"], device=self.device)
        wording = torch.as_tensor(self.words["name"], device=self.device)
        action = torch.as_tensor(self.words["action"], device=self.device)
        x = self.settings[3] * (wording - self.base)
        y = self.settings[4] * (action - self.base)
        shared = 0.5 * (project(x, y) + project(y, x))
        self.enriched = normalize(self.base + x + y + 0.5 * shared, dim=-1)

    def plan(self, original_times, length):
        """Choose views using integer timestamps only. View IDs start at 0."""
        t = np.asarray(original_times)
        if not isinstance(length, (int, np.integer)) or length <= 0:
            raise ValueError("Recording length must be a positive integer")
        if t.shape == (3, 8) and t.dtype.kind == "i" and (t == -1).all():
            if self.model not in ("open8", "mote8"):
                raise ValueError("This checkpoint requires complete timing")
            return (0, 1, 2), t
        return schedule.plan(t, length, self.recipe)

    @torch.inference_mode()
    def score_batch(self, x, t, n):
        """Score planned tensors already on the configured device, in original slot order."""
        if x.ndim != 4 or x.shape[1:] != (3, 8, self.dim) or t.shape != x.shape[:3] or n.shape != (len(x),):
            raise ValueError("Invalid contextual features, timestamps or lengths")
        if not torch.isfinite(x).all() or x.norm(dim=-1).min() < 1e-7:
            raise ValueError("Expected finite nonzero features")
        missing = (t == -1).all((1, 2))
        valid = (t >= 0).all((1, 2)) & (t.amax((1, 2)) < n) & (n >= 8)
        if not (valid | missing).all() or (n < 1).any() or (self.model not in ("open8", "mote8") and missing.any()):
            raise ValueError("Incomplete or out of range clock")
        pooled, scores, nominee, gap = pooling.pool(x, t, self.base, self.settings[:3], return_anchors=True)
        vector = normalize(pooled, dim=-1)
        title = (vector @ self.base.T).argmax(1)
        edited = (vector @ self.enriched.T).argmax(1)
        if missing.any():
            # The paper retained native decisions for clips lacking reliable alignment.
            views = x.mean(2)
            if self.model == "open8":
                native = (views.mean(1) @ self.base.T).argmax(1)
            else:
                view_scores = normalize(views, dim=-1) @ self.base.T
                native = view_scores.softmax(-1).mean(1).argmax(1)
            title = torch.where(missing, native, title)
            edited = torch.where(missing, native, edited)
        a, b = title.cpu().numpy(), edited.cpu().numpy()
        paired = evidence.verify(x, pooled.cpu().numpy(), a, b, self.words)
        proposed = consensus.decide(scores, nominee, gap, title, edited, paired, self.neighbor, self.threshold)
        final = consensus.confirm(x, gap, title, edited, paired, proposed, self.words)
        return np.column_stack((a, b, final))

    def predict(self, features, times, length, original_times):
        """Return columns for title, enriched description and the final decision. Accept 3 or 6 views."""
        x = torch.as_tensor(features, dtype=torch.float32)
        ticks = np.asarray(times)
        native = np.asarray(original_times)
        lengths = np.asarray(length).reshape(-1)
        if x.ndim == 3:
            x, ticks, native = x[None], ticks[None], native[None]
        if (x.ndim != 4 or not len(x) or x.shape[1] not in (3, 6)
                or x.shape[2:] != (8, self.dim) or ticks.shape != tuple(x.shape[:-1])
                or ticks.dtype.kind not in "iu" or native.shape != (len(x), 3, 8)
                or lengths.shape != (len(x),) or lengths.dtype.kind not in "iu"):
            raise ValueError("Expected contextual features, matching frame numbers and lengths")
        indices = []
        planned = []
        for source, count, supplied in zip(native, lengths, ticks, strict=True):
            views, selected = self.plan(source, count)
            keep = list(views) if x.shape[1] == 6 else [0, 1, 2]
            if not np.array_equal(supplied[keep], selected):
                raise ValueError("Supplied times do not match the selected views")
            indices.append(keep)
            planned.append(selected)
        results = []
        for begin in range(0, len(x), 128):
            part = slice(begin, begin + 128)
            rows = torch.arange(len(x[part]), device=x.device)[:, None]
            cols = torch.as_tensor(indices[part], device=x.device)
            samples = x[part][rows, cols].to(self.device)
            t = torch.as_tensor(np.stack(planned[part]), device=self.device, dtype=torch.long)
            n = torch.as_tensor(lengths[part], device=self.device, dtype=torch.long)
            results.append(self.score_batch(samples, t, n))
        return np.concatenate(results)
