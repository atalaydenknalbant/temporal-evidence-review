"""Reciprocal Anchor Consensus (RAC) for closely related action names."""
import numpy as np
import torch


def neighbors(names):
    """Return each unique nearest neighbor in the unit class embedding table."""
    x = np.asarray(names, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Need at least 2 finite class embeddings")
    if not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5):
        raise ValueError("Expected unit class embeddings")
    scores = x @ x.T
    np.fill_diagonal(scores, -np.inf)
    best = scores.argmax(1)
    tied = (scores == scores.max(1, keepdims=True)).sum(1) != 1
    return np.where(tied, -1, best)


def decide(scores, nominee, gap, name, desc, final, neighbor, threshold):
    """Require reciprocal text neighbors, unanimous peers and positive anchor margins."""
    if scores.shape[1:3] != (3, 8) or gap.shape != scores.shape[:3]:
        raise ValueError("Expected 3 views of 8 positions")
    a, e = name.cpu().numpy(), desc.cpu().numpy()
    disputed = (final == e) & (a != e) & (neighbor[a] == e) & (neighbor[e] == a)
    unanimous = (nominee == name[:, None]).all(1) & (gap.amax(2) > 0).all(1)

    def support(ids):
        index = ids[:, None, None, None].expand(-1, 3, 8, 1)
        return scores.gather(-1, index).squeeze(-1)

    margin = support(name) - support(desc)
    strongest = margin.amax((1, 2)).clamp_min(1e-8)
    rival = (-margin.amin((1, 2))).clamp_min(0)
    passes = rival / strongest < threshold
    return np.where(disputed & (passes & unanimous).cpu().numpy(), a, final)


def supported_anchors(features, gaps, name, desc, words, eligible):
    """Both action phrasings must support the name at the same 2 anchors."""
    rows = torch.where(torch.as_tensor(eligible, device=features.device))[0]
    passed = torch.zeros(len(name), dtype=torch.bool, device=features.device)
    if not rows.numel():
        return passed.cpu().numpy()
    idx = gaps[rows].argmax(2)
    pins = features[rows[:, None], torch.arange(3, device=features.device)[None, :], idx]
    pins = torch.nn.functional.normalize(pins.double(), dim=2)

    def lead(key):
        table = torch.as_tensor(words[key], device=features.device)
        difference = table[name[rows]].double() - table[desc[rows]].double()
        return (pins * difference[:, None]).sum(2)

    ok = torch.ones_like(idx, dtype=torch.bool)
    for phrase in ("first", "second"):
        ok &= (lead(phrase + "_real") > 1e-8) & (lead(phrase + "_blank") <= 0)
    passed[rows] = ok.sum(1) >= 2
    return passed.cpu().numpy()


def confirm(features, gaps, name, desc, paired, proposed, words):
    """Confirm an existing RAC switch. Never reopen a paired correction."""
    use = proposed != paired
    supported = supported_anchors(features, gaps, name, desc, words, use)
    return np.where(supported, proposed, paired)
