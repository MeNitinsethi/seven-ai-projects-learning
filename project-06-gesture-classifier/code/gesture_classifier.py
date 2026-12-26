"""Project 6 - Gesture Classifier (landmarks in, gesture out).

Honest scope: there is no camera and no hand-pose estimation model in
this project. The input is a list of 21 hand-landmark (x, y) points -
the output a pose estimator such as a hand tracker would produce -
and the classifier decides which gesture those points form. All
landmarks here are synthetic, generated from a small parametric hand
model written for this project, so the metrics measure the
classification mechanics, not performance on real hands.

Pipeline:
    21 landmarks -> translation / scale / rotation normalisation
                 -> geometric features (finger straightness, joint
                    angles, fingertip distances, normalised points)
                 -> kNN, nearest-centroid and a small MLP (all from
                    scratch) compared on the same held-out set
                 -> confidence + unknown rejection (agreement and
                    distance/probability gates tuned on validation)
                 -> temporal smoothing over a frame sequence

Pure Python standard library. No APIs, no network, no webcam.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

GESTURES = ["fist", "open_palm", "point", "peace", "thumbs_up", "rock_on"]
UNKNOWN = "unknown"

# 21-landmark layout (the convention hand trackers commonly emit):
#   0 wrist
#   1-4 thumb (CMC, MCP, IP, tip)
#   5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky (MCP, PIP, DIP, tip)
FINGERS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
FINGER_ORDER = ["thumb", "index", "middle", "ring", "pinky"]
TIPS = [FINGERS[name][-1] for name in FINGER_ORDER]
BONES = (
    [(0, 1), (1, 2), (2, 3), (3, 4)]
    + [(0, 5), (5, 6), (6, 7), (7, 8)]
    + [(5, 9), (9, 10), (10, 11), (11, 12)]
    + [(9, 13), (13, 14), (14, 15), (15, 16)]
    + [(13, 17), (17, 18), (18, 19), (19, 20), (17, 0)]
)

# ---------------------------------------------------------------------------
# Synthetic hand model
# ---------------------------------------------------------------------------
# Palm anchor points (x, y), y up, wrist at the origin, palm length ~1.
# This is an invented right hand; segment lengths and angles are
# plausible proportions chosen for this project, not measured anatomy.
_MCP = {
    "thumb": (-0.42, 0.30),
    "index": (-0.33, 0.95),
    "middle": (-0.11, 1.02),
    "ring": (0.12, 0.98),
    "pinky": (0.34, 0.88),
}
# Base direction of each finger, degrees from vertical, + = clockwise.
_BASE_ANGLE = {"thumb": -52.0, "index": -8.0, "middle": -2.0,
               "ring": 5.0, "pinky": 13.0}
# Segment lengths (proximal, middle, distal); thumb has 3 points past CMC.
_SEGMENTS = {
    "thumb": (0.30, 0.26, 0.22),
    "index": (0.34, 0.24, 0.18),
    "middle": (0.38, 0.27, 0.19),
    "ring": (0.35, 0.25, 0.18),
    "pinky": (0.27, 0.18, 0.15),
}
# Curl per finger: 0 = straight, 1 = fully folded. Extra spread rotates
# a finger's base direction for gestures like peace / rock-on.
#            thumb index middle ring pinky   spread overrides (degrees)
_POSES = {
    "fist":      ((0.85, 1.0, 1.0, 1.0, 1.0), {}),
    "open_palm": ((0.0, 0.0, 0.0, 0.0, 0.0),
                  {"thumb": -18, "index": -10, "pinky": 12}),
    "point":     ((0.85, 0.0, 1.0, 1.0, 1.0), {}),
    "peace":     ((0.9, 0.0, 0.0, 1.0, 1.0),
                  {"index": -16, "middle": 14}),
    "thumbs_up": ((0.0, 1.0, 1.0, 1.0, 1.0), {"thumb": 34}),
    "rock_on":   ((0.9, 0.0, 1.0, 1.0, 0.0),
                  {"index": -12, "pinky": 16}),
    # Held-out shapes the classifier was never trained on. These must
    # be rejected as unknown, not forced into a known gesture.
    "three_fingers": ((0.9, 0.0, 0.0, 0.0, 1.0), {}),
    "pinky_only":    ((0.9, 1.0, 1.0, 1.0, 0.0), {}),
    "call_me":       ((0.0, 1.0, 1.0, 1.0, 0.0), {"thumb": -10}),
    "l_shape":       ((0.0, 0.0, 1.0, 1.0, 1.0), {"thumb": -6}),
    "middle_only":   ((0.9, 1.0, 0.0, 1.0, 1.0), {}),
    "half_open":     ((0.4, 0.45, 0.45, 0.45, 0.45), {}),
}
UNKNOWN_POSES = [name for name in _POSES if name not in GESTURES]


def _direction(angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    return (math.sin(rad), math.cos(rad))


def canonical_landmarks(pose: str) -> list[tuple[float, float]]:
    """Noise-free landmarks for a named pose, before any transform."""
    curls, spread = _POSES[pose]
    points: list[tuple[float, float]] = [(0.0, 0.0)] * 21
    for finger, curl in zip(FINGER_ORDER, curls):
        base = _MCP[finger]
        angle = _BASE_ANGLE[finger] + spread.get(finger, 0.0)
        if finger == "thumb":
            # The thumb folds across the palm: its direction rotates
            # from up-left toward the right as curl increases.
            angles = [angle + curl * 55, angle + curl * 95,
                      angle + curl * 125]
            start = (-0.18, 0.12)  # CMC sits between wrist and MCP
            points[1] = start
            cursor = start
            for idx, (seg, ang) in enumerate(
                    zip(_SEGMENTS[finger], angles), start=2):
                dx, dy = _direction(ang)
                cursor = (cursor[0] + seg * dx, cursor[1] + seg * dy)
                points[idx] = cursor
            continue
        # Fingers fold back toward the palm in projection: each joint
        # bends the next segment further from the base direction.
        angles = [angle + curl * 35, angle + curl * 105,
                  angle + curl * 170]
        points[FINGERS[finger][0]] = base
        cursor = base
        for idx, (seg, ang) in zip(FINGERS[finger][1:],
                                   zip(_SEGMENTS[finger], angles)):
            dx, dy = _direction(ang)
            cursor = (cursor[0] + seg * dx, cursor[1] + seg * dy)
            points[idx] = cursor
    return points


def sample_landmarks(pose: str, rng: random.Random, *,
                     noise: float = 0.015, max_rotation: float = 50.0,
                     curl_jitter: float = 0.10,
                     mirror: bool = False) -> list[tuple[float, float]]:
    """One synthetic sample: pose variation + global transform + noise.

    Variation is applied where a real hand varies (per-finger curl,
    spread, segment length), then the whole hand is rotated, scaled
    and translated the way a camera framing would, then landmark
    noise is added the way a pose estimator's jitter would.
    """
    curls, spread = _POSES[pose]
    points: list[tuple[float, float]] = [(0.0, 0.0)] * 21
    for finger, curl in zip(FINGER_ORDER, curls):
        c = min(1.0, max(0.0, curl + rng.gauss(0, curl_jitter)))
        angle = (_BASE_ANGLE[finger] + spread.get(finger, 0.0)
                 + rng.gauss(0, 4.0))
        length_scale = rng.uniform(0.92, 1.08)
        segments = [s * length_scale for s in _SEGMENTS[finger]]
        if finger == "thumb":
            angles = [angle + c * 55, angle + c * 95, angle + c * 125]
            start = (-0.18 + rng.gauss(0, 0.01), 0.12 + rng.gauss(0, 0.01))
            points[1] = start
            cursor = start
            for idx, (seg, ang) in enumerate(zip(segments, angles), start=2):
                dx, dy = _direction(ang)
                cursor = (cursor[0] + seg * dx, cursor[1] + seg * dy)
                points[idx] = cursor
            continue
        angles = [angle + c * 35, angle + c * 105, angle + c * 170]
        base = (_MCP[finger][0] + rng.gauss(0, 0.012),
                _MCP[finger][1] + rng.gauss(0, 0.012))
        points[FINGERS[finger][0]] = base
        cursor = base
        for idx, (seg, ang) in zip(FINGERS[finger][1:],
                                   zip(segments, angles)):
            dx, dy = _direction(ang)
            cursor = (cursor[0] + seg * dx, cursor[1] + seg * dy)
            points[idx] = cursor

    rotation = math.radians(rng.uniform(-max_rotation, max_rotation))
    scale = rng.uniform(0.6, 1.8)
    tx, ty = rng.uniform(-2, 2), rng.uniform(-2, 2)
    cos_r, sin_r = math.cos(rotation), math.sin(rotation)
    out = []
    for x, y in points:
        if mirror:
            x = -x
        rx = scale * (x * cos_r - y * sin_r) + tx
        ry = scale * (x * sin_r + y * cos_r) + ty
        out.append((rx + rng.gauss(0, noise * scale),
                    ry + rng.gauss(0, noise * scale)))
    return out


def make_dataset(poses: list[str], per_pose: int, seed: int, **kwargs):
    rng = random.Random(seed)
    data = []
    for pose in poses:
        for _ in range(per_pose):
            data.append((sample_landmarks(pose, rng, **kwargs), pose))
    rng.shuffle(data)
    return data


# ---------------------------------------------------------------------------
# Normalisation and features
# ---------------------------------------------------------------------------

def normalize(points):
    """Centre on the wrist, scale by palm length, rotate palm-up.

    After this, translation, camera distance and in-plane rotation
    are (mostly) removed, so the classifier only sees hand shape.
    Mirror images (left hand) are NOT corrected - that failure is
    measured in the evaluation.
    """
    if len(points) != 21:
        raise ValueError(f"expected 21 landmarks, got {len(points)}")
    wx, wy = points[0]
    centred = [(x - wx, y - wy) for x, y in points]
    mx, my = centred[9]  # middle-finger MCP: the palm axis
    palm = math.hypot(mx, my)
    if palm < 1e-9:
        raise ValueError("degenerate landmarks: wrist equals middle MCP")
    # Rotate so the palm axis points straight up (0, 1).
    cos_r, sin_r = my / palm, mx / palm
    return [((x * cos_r - y * sin_r) / palm,
             (x * sin_r + y * cos_r) / palm) for x, y in centred]


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_cos(a, vertex, b) -> float:
    """Cosine of the joint angle at `vertex` (1 = perfectly straight)."""
    v1 = (a[0] - vertex[0], a[1] - vertex[1])
    v2 = (b[0] - vertex[0], b[1] - vertex[1])
    denom = math.hypot(*v1) * math.hypot(*v2)
    if denom < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / denom))


def extract_features(points) -> list[float]:
    """Geometric features from raw landmarks (normalisation inside)."""
    p = normalize(points)
    features: list[float] = []
    # Normalised coordinates of MCPs and fingertips (wrist is origin).
    for idx in [FINGERS[name][0] for name in FINGER_ORDER] + TIPS:
        features.extend(p[idx])
    # Per-finger straightness: tip-to-base distance over total length.
    for name in FINGER_ORDER:
        chain = FINGERS[name]
        total = sum(_dist(p[a], p[b]) for a, b in zip(chain, chain[1:]))
        features.append(_dist(p[chain[0]], p[chain[-1]]) / total
                        if total > 1e-12 else 0.0)
    # Joint angles (cosine): two inner joints per finger.
    for name in FINGER_ORDER:
        a, b, c, d = FINGERS[name]
        features.append(_angle_cos(p[a], p[b], p[c]))
        features.append(_angle_cos(p[b], p[c], p[d]))
    # Fingertip distance from the wrist.
    for tip in TIPS:
        features.append(_dist(p[0], p[tip]))
    # Pairwise fingertip distances (spread / pinch information).
    for i in range(len(TIPS)):
        for j in range(i + 1, len(TIPS)):
            features.append(_dist(p[TIPS[i]], p[TIPS[j]]))
    # Thumb tip to each finger MCP (thumb-across-palm signal).
    for name in FINGER_ORDER[1:]:
        features.append(_dist(p[4], p[FINGERS[name][0]]))
    return features


# ---------------------------------------------------------------------------
# Classifiers (all from scratch)
# ---------------------------------------------------------------------------

class _Standardizer:
    def fit(self, rows):
        n, dim = len(rows), len(rows[0])
        self.mean = [sum(r[d] for r in rows) / n for d in range(dim)]
        self.std = []
        for d in range(dim):
            var = sum((r[d] - self.mean[d]) ** 2 for r in rows) / n
            self.std.append(math.sqrt(var) or 1.0)
        return self

    def transform(self, row):
        return [(v - m) / s for v, m, s in zip(row, self.mean, self.std)]


def _sq_dist(a, b) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


class KnnClassifier:
    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, rows, labels):
        self.scaler = _Standardizer().fit(rows)
        self.rows = [self.scaler.transform(r) for r in rows]
        self.labels = labels
        return self

    def predict(self, row):
        """Return (label, vote_share, mean_neighbour_distance)."""
        x = self.scaler.transform(row)
        neighbours = sorted(
            ((_sq_dist(x, r), label) for r, label in zip(self.rows, self.labels)),
            key=lambda item: item[0])[:self.k]
        votes: dict[str, float] = {}
        for dist_sq, label in neighbours:
            votes[label] = votes.get(label, 0.0) + 1.0 / (math.sqrt(dist_sq) + 1e-6)
        label = max(votes, key=votes.get)
        share = votes[label] / sum(votes.values())
        mean_dist = sum(math.sqrt(d) for d, _ in neighbours) / len(neighbours)
        return label, share, mean_dist


class CentroidClassifier:
    def fit(self, rows, labels):
        self.scaler = _Standardizer().fit(rows)
        grouped: dict[str, list] = {}
        for row, label in zip(rows, labels):
            grouped.setdefault(label, []).append(self.scaler.transform(row))
        self.centroids = {
            label: [sum(r[d] for r in rs) / len(rs) for d in range(len(rs[0]))]
            for label, rs in grouped.items()
        }
        return self

    def predict(self, row):
        x = self.scaler.transform(row)
        return min(self.centroids,
                   key=lambda label: _sq_dist(x, self.centroids[label]))


class MlpClassifier:
    """One hidden layer, tanh, softmax out, mini-batch SGD by hand."""

    def __init__(self, hidden: int = 20, epochs: int = 70,
                 lr: float = 0.08, seed: int = 7):
        self.hidden, self.epochs, self.lr, self.seed = hidden, epochs, lr, seed

    def fit(self, rows, labels):
        rng = random.Random(self.seed)
        self.scaler = _Standardizer().fit(rows)
        xs = [self.scaler.transform(r) for r in rows]
        self.classes = GESTURES
        dim, hid, out = len(xs[0]), self.hidden, len(self.classes)
        scale1 = math.sqrt(2.0 / dim)
        self.w1 = [[rng.gauss(0, scale1) for _ in range(dim)]
                   for _ in range(hid)]
        self.b1 = [0.0] * hid
        scale2 = math.sqrt(2.0 / hid)
        self.w2 = [[rng.gauss(0, scale2) for _ in range(hid)]
                   for _ in range(out)]
        self.b2 = [0.0] * out
        targets = [self.classes.index(label) for label in labels]
        order = list(range(len(xs)))
        batch = 32
        for _epoch in range(self.epochs):
            rng.shuffle(order)
            for start in range(0, len(order), batch):
                idxs = order[start:start + batch]
                gw1 = [[0.0] * dim for _ in range(hid)]
                gb1 = [0.0] * hid
                gw2 = [[0.0] * hid for _ in range(out)]
                gb2 = [0.0] * out
                for i in idxs:
                    x, target = xs[i], targets[i]
                    hidden = [math.tanh(sum(w * v for w, v in zip(row, x)) + b)
                              for row, b in zip(self.w1, self.b1)]
                    logits = [sum(w * h for w, h in zip(row, hidden)) + b
                              for row, b in zip(self.w2, self.b2)]
                    peak = max(logits)
                    exps = [math.exp(v - peak) for v in logits]
                    total = sum(exps)
                    probs = [e / total for e in exps]
                    delta_out = probs[:]
                    delta_out[target] -= 1.0
                    delta_hid = [0.0] * hid
                    for o in range(out):
                        gb2[o] += delta_out[o]
                        for h in range(hid):
                            gw2[o][h] += delta_out[o] * hidden[h]
                            delta_hid[h] += delta_out[o] * self.w2[o][h]
                    for h in range(hid):
                        dh = delta_hid[h] * (1.0 - hidden[h] ** 2)
                        gb1[h] += dh
                        grow = gw1[h]
                        for d in range(dim):
                            grow[d] += dh * x[d]
                step = self.lr / len(idxs)
                for h in range(hid):
                    self.b1[h] -= step * gb1[h]
                    wrow, grow = self.w1[h], gw1[h]
                    for d in range(dim):
                        wrow[d] -= step * grow[d]
                for o in range(out):
                    self.b2[o] -= step * gb2[o]
                    wrow, grow = self.w2[o], gw2[o]
                    for h in range(hid):
                        wrow[h] -= step * grow[h]
        return self

    def predict_proba(self, row) -> dict[str, float]:
        x = self.scaler.transform(row)
        hidden = [math.tanh(sum(w * v for w, v in zip(r, x)) + b)
                  for r, b in zip(self.w1, self.b1)]
        logits = [sum(w * h for w, h in zip(r, hidden)) + b
                  for r, b in zip(self.w2, self.b2)]
        peak = max(logits)
        exps = [math.exp(v - peak) for v in logits]
        total = sum(exps)
        return {label: e / total for label, e in zip(self.classes, exps)}

    def predict(self, row):
        probs = self.predict_proba(row)
        label = max(probs, key=probs.get)
        return label, probs[label]


class GestureSystem:
    """kNN + MLP agreement with distance/probability rejection gates."""

    def __init__(self):
        self.knn = KnnClassifier(k=5)
        self.centroid = CentroidClassifier()
        self.mlp = MlpClassifier()
        self.max_knn_distance = float("inf")
        self.min_mlp_probability = 0.0

    def fit(self, rows, labels):
        self.knn.fit(rows, labels)
        self.centroid.fit(rows, labels)
        self.mlp.fit(rows, labels)
        return self

    def tune_rejection(self, known_rows, known_labels, unknown_rows):
        """Pick gates on validation data (never on the test set).

        Objective: maximise the balanced score - the mean of the
        known-gesture accepted-and-correct rate and the unknown
        rejection rate. A coverage-first objective was tried first
        and failed honestly: kNN/MLP agreement itself caps known
        coverage near 97%, so no gate could satisfy it and the
        loosest fallback accepted half the unknown poses.
        """
        known = [(self._raw(r), label)
                 for r, label in zip(known_rows, known_labels)]
        unknown = [self._raw(r) for r in unknown_rows]
        best = None
        # Distances live in 54-dim standardised space; known poses
        # sit near 5-7 from their neighbours, unknown poses near 9.
        for max_dist in [5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0]:
            for min_prob in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
                accepted_correct = sum(
                    1 for (label_k, _s, dist, label_m, prob), true in known
                    if label_k == label_m == true and dist <= max_dist
                    and prob >= min_prob)
                rejected = sum(
                    1 for label_k, _s, dist, label_m, prob in unknown
                    if not (label_k == label_m and dist <= max_dist
                            and prob >= min_prob))
                balanced = 0.5 * (accepted_correct / len(known)
                                  + rejected / len(unknown))
                if best is None or balanced > best[0]:
                    best = (balanced, max_dist, min_prob)
        _, self.max_knn_distance, self.min_mlp_probability = best
        return self

    def _raw(self, row):
        label_k, share, dist = self.knn.predict(row)
        label_m, prob = self.mlp.predict(row)
        return label_k, share, dist, label_m, prob

    def predict(self, points) -> dict:
        """Classify raw landmarks; label is UNKNOWN when gates fail."""
        row = extract_features(points)
        label_k, share, dist, label_m, prob = self._raw(row)
        accepted = (label_k == label_m
                    and dist <= self.max_knn_distance
                    and prob >= self.min_mlp_probability)
        if accepted:
            confidence = min(share, prob)
        elif label_k != label_m:
            confidence = 1.0 - max(share, prob)
        else:
            # Both classifiers agree but a gate failed: confidence in
            # the rejection grows with how far past the gate we are.
            confidence = min(1.0, dist / (2.0 * self.max_knn_distance)
                             if dist > self.max_knn_distance
                             else 1.0 - prob)
        return {
            "label": label_k if accepted else UNKNOWN,
            "confidence": round(confidence, 4),
            "knn_label": label_k, "knn_vote_share": round(share, 4),
            "knn_mean_distance": round(dist, 4),
            "mlp_label": label_m, "mlp_probability": round(prob, 4),
            "centroid_label": self.centroid.predict(row),
        }


def smooth_sequence(labels: list[str], window: int = 5) -> list[str]:
    """Majority vote over a trailing window; unknown frames hold state.

    A real gesture stream flickers: single-frame errors and brief
    unknown readings should not flip the output, at the cost of a
    few frames of delay when the gesture genuinely changes.
    """
    out: list[str] = []
    current = UNKNOWN
    for i, _label in enumerate(labels):
        recent = [l for l in labels[max(0, i - window + 1):i + 1]
                  if l != UNKNOWN]
        if recent:
            counts: dict[str, int] = {}
            for item in recent:
                counts[item] = counts.get(item, 0) + 1
            current = max(counts, key=counts.get)
        out.append(current)
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _accuracy(pairs) -> float:
    return sum(1 for pred, true in pairs if pred == true) / len(pairs)


def evaluate(system: GestureSystem) -> dict:
    # Held-out test: stronger noise, wider rotation than training.
    test = make_dataset(GESTURES, 50, seed=2026, noise=0.030,
                        max_rotation=80.0, curl_jitter=0.13)
    test_rows = [extract_features(p) for p, _ in test]
    test_labels = [label for _, label in test]

    knn_pairs = [(system.knn.predict(r)[0], t)
                 for r, t in zip(test_rows, test_labels)]
    centroid_pairs = [(system.centroid.predict(r), t)
                      for r, t in zip(test_rows, test_labels)]
    mlp_pairs = [(system.mlp.predict(r)[0], t)
                 for r, t in zip(test_rows, test_labels)]

    confusion: dict[str, dict[str, int]] = {
        g: {h: 0 for h in GESTURES} for g in GESTURES}
    for pred, true in knn_pairs:
        confusion[true][pred] += 1

    # Final system with rejection gates on known + unknown poses.
    system_results = [system.predict(p)["label"] for p, _ in test]
    known_accepted_correct = sum(
        1 for pred, true in zip(system_results, test_labels) if pred == true)
    known_rejected = sum(1 for pred in system_results if pred == UNKNOWN)
    unknown_test = make_dataset(UNKNOWN_POSES, 25, seed=777,
                                noise=0.030, max_rotation=80.0,
                                curl_jitter=0.13)
    unknown_results = [system.predict(p)["label"] for p, _ in unknown_test]
    unknown_rejected = sum(1 for r in unknown_results if r == UNKNOWN)
    false_accepts: dict[str, int] = {}
    for (_p, pose), pred in zip(unknown_test, unknown_results):
        if pred != UNKNOWN:
            false_accepts[pose] = false_accepts.get(pose, 0) + 1

    # Stress subsets: heavier noise, mirrored (left) hand, and one
    # fingertip collapsed onto its MCP (simulated occlusion).
    heavy = make_dataset(GESTURES, 30, seed=555, noise=0.060,
                         max_rotation=80.0, curl_jitter=0.16)
    heavy_acc = _accuracy([(system.knn.predict(extract_features(p))[0], t)
                           for p, t in heavy])
    mirrored = make_dataset(GESTURES, 30, seed=556, noise=0.030,
                            max_rotation=80.0, curl_jitter=0.13,
                            mirror=True)
    mirrored_acc = _accuracy(
        [(system.knn.predict(extract_features(p))[0], t) for p, t in mirrored])

    def occlude(points, rng):
        pts = list(points)
        finger = rng.choice(FINGER_ORDER)
        chain = FINGERS[finger]
        pts[chain[-1]] = pts[chain[0]]  # tip hidden behind the knuckle
        return pts

    rng = random.Random(557)
    occluded = [(occlude(p, rng), t) for p, t in
                make_dataset(GESTURES, 30, seed=558, noise=0.030,
                             max_rotation=80.0, curl_jitter=0.13)]
    occluded_acc = _accuracy(
        [(system.knn.predict(extract_features(p))[0], t) for p, t in occluded])

    # Temporal smoothing over a scripted stream with transitions and
    # outlier frames.
    rng = random.Random(999)
    stream_labels: list[str] = []
    stream_truth: list[str] = []
    plan = [("open_palm", 30), ("peace", 30), ("fist", 30)]
    previous = None
    for pose, frames in plan:
        for frame in range(frames):
            pts = sample_landmarks(pose, rng, noise=0.030,
                                   max_rotation=60.0, curl_jitter=0.13)
            if previous is not None and frame < 4:
                # Transition: interpolate from the previous pose.
                alpha = (frame + 1) / 5.0
                prev_pts = sample_landmarks(previous, rng, noise=0.030,
                                            max_rotation=60.0,
                                            curl_jitter=0.13)
                pts = [(a[0] + alpha * (b[0] - a[0]),
                        a[1] + alpha * (b[1] - a[1]))
                       for a, b in zip(prev_pts, pts)]
            if rng.random() < 0.05:  # outlier frame
                pts = sample_landmarks(rng.choice(UNKNOWN_POSES), rng,
                                       noise=0.030, max_rotation=60.0)
            stream_labels.append(system.predict(pts)["label"])
            stream_truth.append(pose)
        previous = pose
    smoothed = smooth_sequence(stream_labels, window=5)
    # Score only stable frames (skip the first 6 of each block, where
    # the hand is genuinely between gestures).
    stable = [i for i in range(len(stream_truth)) if i % 30 >= 6]
    raw_acc = sum(1 for i in stable
                  if stream_labels[i] == stream_truth[i]) / len(stable)
    smooth_acc = sum(1 for i in stable
                     if smoothed[i] == stream_truth[i]) / len(stable)
    # Transition delay: frames after a change until output matches.
    delays = []
    for change in (30, 60):
        delay = next((i - change for i in range(change, change + 15)
                      if smoothed[i] == stream_truth[change]), None)
        delays.append(delay)

    # Latency: feature extraction + each classifier, per sample.
    probe_points, _ = test[0]
    probe_row = extract_features(probe_points)

    def latency_ms(fn, repeats=200):
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        return (time.perf_counter() - start) / repeats * 1000.0

    return {
        "test_size": len(test),
        "knn_accuracy": round(_accuracy(knn_pairs), 4),
        "centroid_accuracy": round(_accuracy(centroid_pairs), 4),
        "mlp_accuracy": round(_accuracy(mlp_pairs), 4),
        "knn_confusion_matrix": confusion,
        "system_known_correct_rate": round(
            known_accepted_correct / len(test), 4),
        "system_known_rejected_rate": round(known_rejected / len(test), 4),
        "unknown_test_size": len(unknown_test),
        "unknown_rejection_rate": round(
            unknown_rejected / len(unknown_test), 4),
        "unknown_false_accepts_by_pose": false_accepts,
        "rejection_gates": {
            "max_knn_distance": system.max_knn_distance,
            "min_mlp_probability": system.min_mlp_probability,
        },
        "heavy_noise_knn_accuracy": round(heavy_acc, 4),
        "mirrored_hand_knn_accuracy": round(mirrored_acc, 4),
        "occluded_fingertip_knn_accuracy": round(occluded_acc, 4),
        "temporal": {
            "frames": len(stream_truth),
            "raw_stable_frame_accuracy": round(raw_acc, 4),
            "smoothed_stable_frame_accuracy": round(smooth_acc, 4),
            "transition_delay_frames": delays,
        },
        "latency_ms_per_sample": {
            "feature_extraction": round(
                latency_ms(lambda: extract_features(probe_points)), 3),
            "knn_predict": round(
                latency_ms(lambda: system.knn.predict(probe_row)), 3),
            "centroid_predict": round(
                latency_ms(lambda: system.centroid.predict(probe_row)), 3),
            "mlp_predict": round(
                latency_ms(lambda: system.mlp.predict(probe_row)), 3),
        },
    }


def train_system() -> GestureSystem:
    train = make_dataset(GESTURES, 90, seed=42, noise=0.015,
                         max_rotation=50.0, curl_jitter=0.10)
    rows = [extract_features(p) for p, _ in train]
    labels = [label for _, label in train]
    system = GestureSystem().fit(rows, labels)
    # Validation split (separate seed) tunes the rejection gates.
    val_known = make_dataset(GESTURES, 25, seed=4242, noise=0.030,
                             max_rotation=80.0, curl_jitter=0.13)
    val_unknown = make_dataset(UNKNOWN_POSES, 25, seed=4343, noise=0.030,
                               max_rotation=80.0, curl_jitter=0.13)
    system.tune_rejection(
        [extract_features(p) for p, _ in val_known],
        [label for _, label in val_known],
        [extract_features(p) for p, _ in val_unknown])
    return system


# ---------------------------------------------------------------------------
# SVG visual + demo
# ---------------------------------------------------------------------------

def render_svg(path: Path) -> None:
    """Draw the six canonical skeletons as a labelled grid."""
    cell_w, cell_h, cols = 190, 260, 3
    rows = math.ceil(len(GESTURES) / cols)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{cell_w * cols}" height="{cell_h * rows}" '
        f'viewBox="0 0 {cell_w * cols} {cell_h * rows}">',
        '<rect width="100%" height="100%" fill="#101418"/>',
        '<text x="16" y="26" fill="#e8eef4" font-family="sans-serif" '
        'font-size="15" font-weight="bold">Project 6 - synthetic '
        '21-landmark gestures (canonical poses)</text>',
    ]
    for i, gesture in enumerate(GESTURES):
        cx = (i % cols) * cell_w + cell_w / 2
        cy = (i // cols) * cell_h + cell_h - 42
        scale = 88.0
        pts = [(cx + x * scale, cy - y * scale)
               for x, y in canonical_landmarks(gesture)]
        for a, b in BONES:
            parts.append(
                f'<line x1="{pts[a][0]:.1f}" y1="{pts[a][1]:.1f}" '
                f'x2="{pts[b][0]:.1f}" y2="{pts[b][1]:.1f}" '
                f'stroke="#4cc3ff" stroke-width="3" '
                f'stroke-linecap="round"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" '
                         f'fill="#ffd166"/>')
        parts.append(
            f'<text x="{cx:.0f}" y="{cy + 30:.0f}" fill="#e8eef4" '
            f'font-family="sans-serif" font-size="14" '
            f'text-anchor="middle">{gesture}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    here = Path(__file__).resolve().parent.parent
    outputs = here / "outputs"
    outputs.mkdir(exist_ok=True)

    system = train_system()
    metrics = evaluate(system)
    metrics["scope"] = (
        "Synthetic 21-landmark input only. No camera, no pose "
        "estimation model, no real hands. Metrics measure the "
        "classifier mechanics on generated data.")
    metrics["training"] = {
        "samples_per_gesture": 90, "gestures": GESTURES,
        "feature_count": len(extract_features(canonical_landmarks("fist"))),
    }
    (outputs / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")

    rng = random.Random(1234)
    examples = []
    samples = {}
    for pose in GESTURES + ["call_me", "half_open"]:
        pts = sample_landmarks(pose, rng, noise=0.020,
                               max_rotation=35.0, curl_jitter=0.10)
        samples[pose] = [[round(x, 4), round(y, 4)] for x, y in pts]
        result = system.predict(pts)
        examples.append({"true_pose": pose, **result})
    (outputs / "examples.json").write_text(
        json.dumps({"examples": examples}, indent=2), encoding="utf-8")
    (outputs / "sample-landmarks.json").write_text(
        json.dumps({
            "note": "Synthetic 21-point hand landmarks, one sample per "
                    "pose. Order: wrist, thumb CMC/MCP/IP/tip, then "
                    "index/middle/ring/pinky MCP/PIP/DIP/tip.",
            "landmarks": samples,
        }, indent=2), encoding="utf-8")
    render_svg(outputs / "gestures.svg")

    print("Project 6 - Gesture Classifier (synthetic landmarks, no camera)")
    print(f"  kNN accuracy       {metrics['knn_accuracy']:.4f}")
    print(f"  centroid accuracy  {metrics['centroid_accuracy']:.4f}")
    print(f"  MLP accuracy       {metrics['mlp_accuracy']:.4f}")
    print(f"  unknown rejection  {metrics['unknown_rejection_rate']:.4f}")
    print(f"  mirrored hand      {metrics['mirrored_hand_knn_accuracy']:.4f}")
    print(f"  occluded fingertip "
          f"{metrics['occluded_fingertip_knn_accuracy']:.4f}")
    for example in examples:
        print(f"  {example['true_pose']:<12} -> {example['label']:<12} "
              f"(confidence {example['confidence']})")


if __name__ == "__main__":
    main()
