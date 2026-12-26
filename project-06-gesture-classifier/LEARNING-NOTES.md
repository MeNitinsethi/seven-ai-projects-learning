# Learning notes — Project 6, Gesture Classifier

## The core idea

Split the problem at the landmarks. A hand tracker turns pixels
into 21 points; everything after that is geometry and small-model
classification that can be built, measured, and debugged without a
camera. This project builds only the second half and says so. The
interface is the lesson: `predict(points) -> label | unknown` does
not care whether the points came from a tracker, a file, or a
generator.

## Normalisation is most of the model

Centre on the wrist, scale by palm length (wrist to middle MCP),
rotate the palm axis upright. After those three steps, translation,
camera distance, and in-plane rotation are gone, and even a
nearest-centroid classifier reaches 0.9733. Features then describe
shape, not position: finger straightness (tip-to-base over total
length), joint-angle cosines, fingertip spread. When features
carry the geometry, the classifier can stay small — the MLP
(0.9600) actually loses to kNN (0.9767) and centroid (0.9733)
because there is little boundary left to learn.

What normalisation does not remove is handedness. A mirrored hand
is a different shape in feature space, and the score says so:
0.4500. Invariances you do not build in are failure modes you ship.

## Unknown is a first-class answer

A forced-choice classifier labels every input, including poses it
never saw — `call_me` becomes `thumbs_up` with a straight face.
The system instead requires kNN and MLP to agree, neighbours to
be close (distance ≤ 7.5 in standardised feature space), and MLP
probability ≥ 0.9. That rejects 149/150 unknown poses.

The price is real: 17.7% of genuine gestures are also rejected.
Whether that trade is good depends on the consumer. A frame stream
with temporal smoothing barely notices (stable-frame accuracy
0.8333 raw → 1.0000 smoothed, 5-frame transition delay). A
single-shot trigger would feel every rejection. Report both sides
of the gate or you are marketing, not measuring.

## The objective that failed open

First tuning objective: maximise unknown rejection subject to
≥97% known coverage. It was unsatisfiable — kNN/MLP agreement
alone caps coverage near 97% before any gate — so the code fell
back to the loosest gates and accepted ~50% of unknowns, quietly.
The fix was a balanced objective (mean of known-correct and
unknown-rejection) that always has a meaningful optimum, tuned on
validation data with its own seed. Lesson: check that your
constraint is reachable, and make the fallback loud, not loose.

## Synthetic data honesty

The generator and classifier share assumptions: same finger
proportions, Gaussian jitter, no depth. Test conditions were made
harder than training (noise σ 0.015 → 0.030, rotation ±50° →
±80°) and stress subsets probe specific weaknesses (mirror 0.4500,
occluded fingertip 0.6444, heavy noise 0.8556), but none of this
estimates real-hand accuracy. The confusion that does appear —
fist ↔ thumbs_up, differing only in the thumb — is the kind of
signal synthetic evaluation is actually good for: it shows where
the representation is thin.

## What I would do next, in order

1. Mirror augmentation (or a handedness input) — cheapest fix for
   the worst number.
2. Per-landmark confidence weighting, so an occluded fingertip
   counts less instead of poisoning straightness features.
3. Collect a small real landmark set through an actual tracker
   and re-measure; expect the ranking of classifiers to change.
4. Only then consider motion gestures, which need sequence
   features, not label smoothing.
