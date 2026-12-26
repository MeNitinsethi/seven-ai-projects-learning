import math
import random
import tempfile
import unittest
from pathlib import Path

import gesture_classifier as gc


def transform(points, angle_deg=37.0, scale=2.3, shift=(5.0, -3.0)):
    rad = math.radians(angle_deg)
    return [(scale * (x * math.cos(rad) - y * math.sin(rad)) + shift[0],
             scale * (x * math.sin(rad) + y * math.cos(rad)) + shift[1])
            for x, y in points]


class TestLandmarksAndFeatures(unittest.TestCase):
    def test_canonical_poses_have_21_points(self):
        for pose in gc.GESTURES + gc.UNKNOWN_POSES:
            self.assertEqual(len(gc.canonical_landmarks(pose)), 21)

    def test_normalisation_removes_translation_scale_rotation(self):
        points = gc.canonical_landmarks("peace")
        moved = transform(points)
        for a, b in zip(gc.normalize(points), gc.normalize(moved)):
            self.assertAlmostEqual(a[0], b[0], places=6)
            self.assertAlmostEqual(a[1], b[1], places=6)

    def test_features_are_transform_invariant(self):
        points = gc.canonical_landmarks("rock_on")
        for a, b in zip(gc.extract_features(points),
                        gc.extract_features(transform(points))):
            self.assertAlmostEqual(a, b, places=5)

    def test_feature_count(self):
        features = gc.extract_features(gc.canonical_landmarks("fist"))
        self.assertEqual(len(features), 54)

    def test_open_finger_is_straighter_than_curled(self):
        # Index straightness is feature 20 (thumb) + 1.
        open_features = gc.extract_features(
            gc.canonical_landmarks("open_palm"))
        fist_features = gc.extract_features(gc.canonical_landmarks("fist"))
        self.assertGreater(open_features[21], fist_features[21])
        self.assertGreater(open_features[21], 0.9)
        self.assertLess(fist_features[21], 0.65)

    def test_wrong_landmark_count_rejected(self):
        with self.assertRaises(ValueError):
            gc.normalize([(0.0, 0.0)] * 20)

    def test_degenerate_landmarks_rejected(self):
        with self.assertRaises(ValueError):
            gc.normalize([(1.0, 1.0)] * 21)

    def test_sampling_is_deterministic_per_seed(self):
        a = gc.sample_landmarks("peace", random.Random(3))
        b = gc.sample_landmarks("peace", random.Random(3))
        self.assertEqual(a, b)

    def test_mirror_is_canonicalised_to_same_features(self):
        # Left hand must land in the same feature space as right.
        for gesture in gc.GESTURES:
            points = gc.canonical_landmarks(gesture)
            mirrored = [(-x, y) for x, y in points]
            for a, b in zip(gc.extract_features(points),
                            gc.extract_features(mirrored)):
                self.assertAlmostEqual(a, b, places=6)

    def test_handedness_detection(self):
        for gesture in gc.GESTURES + gc.UNKNOWN_POSES:
            points = gc.canonical_landmarks(gesture)
            self.assertEqual(gc.detect_handedness(points), "right")
            mirrored = [(-x, y) for x, y in points]
            self.assertEqual(gc.detect_handedness(mirrored), "left")
            # Detection survives camera transform + mirroring.
            self.assertEqual(
                gc.detect_handedness(transform(mirrored)), "left")

    def test_handedness_detection_on_noisy_samples(self):
        right = gc.make_dataset(gc.GESTURES, 10, seed=21, noise=0.030,
                                max_rotation=80.0, curl_jitter=0.13)
        left = gc.make_dataset(gc.GESTURES, 10, seed=22, noise=0.030,
                               max_rotation=80.0, curl_jitter=0.13,
                               mirror=True)
        self.assertTrue(all(gc.detect_handedness(p) == "right"
                            for p, _ in right))
        self.assertTrue(all(gc.detect_handedness(p) == "left"
                            for p, _ in left))

    def test_clean_canonical_landmarks_are_not_repaired(self):
        for gesture in gc.GESTURES + gc.UNKNOWN_POSES:
            _p, repaired = gc.repair_occluded(
                gc.normalize(gc.canonical_landmarks(gesture)))
            self.assertEqual(repaired, [])

    def test_occluded_fingertip_is_repaired_closer_to_truth(self):
        for gesture in gc.GESTURES:
            points = gc.canonical_landmarks(gesture)
            truth = gc.normalize(points)
            for finger in gc.FINGER_ORDER:
                for mode in ("knuckle", "joint"):
                    occluded = gc.occlude_fingertip(points, finger, mode)
                    repaired_pts, repaired = gc.repair_occluded(
                        gc.normalize(occluded))
                    self.assertIn(finger, repaired)
                    tip = gc.FINGERS[finger][-1]
                    before = gc._dist(gc.normalize(occluded)[tip],
                                      truth[tip])
                    after = gc._dist(repaired_pts[tip], truth[tip])
                    self.assertLess(after, before)

    def test_occluded_features_match_clean_features_closely(self):
        # Repair should move features most of the way back, not just
        # change them: occluded point gesture, index tip lost.
        points = gc.canonical_landmarks("point")
        clean = gc.extract_features(points)
        occluded = gc.extract_features(
            gc.occlude_fingertip(points, "index"))
        self.assertLess(
            max(abs(a - b) for a, b in zip(clean, occluded)), 0.35)


class TestClassifiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train = gc.make_dataset(gc.GESTURES, 30, seed=11, noise=0.015,
                                max_rotation=50.0, curl_jitter=0.10)
        rows = [gc.extract_features(p) for p, _ in train]
        labels = [label for _, label in train]
        cls.system = gc.GestureSystem()
        cls.system.mlp.epochs = 30  # keep the test suite fast
        cls.system.fit(rows, labels)
        val_known = gc.make_dataset(gc.GESTURES, 15, seed=12, noise=0.030,
                                    max_rotation=80.0, curl_jitter=0.13)
        val_unknown = gc.make_dataset(gc.UNKNOWN_POSES, 15, seed=13,
                                      noise=0.030, max_rotation=80.0,
                                      curl_jitter=0.13)
        cls.system.tune_rejection(
            [gc.extract_features(p) for p, _ in val_known],
            [label for _, label in val_known],
            [gc.extract_features(p) for p, _ in val_unknown])

    def test_canonical_gestures_classified_by_knn(self):
        for gesture in gc.GESTURES:
            row = gc.extract_features(gc.canonical_landmarks(gesture))
            label, share, _dist = self.system.knn.predict(row)
            self.assertEqual(label, gesture)
            self.assertGreater(share, 0.5)

    def test_centroid_and_mlp_agree_on_canonical_open_palm(self):
        row = gc.extract_features(gc.canonical_landmarks("open_palm"))
        self.assertEqual(self.system.centroid.predict(row), "open_palm")
        label, prob = self.system.mlp.predict(row)
        self.assertEqual(label, "open_palm")
        self.assertGreater(prob, 0.5)

    def test_mlp_probabilities_sum_to_one(self):
        row = gc.extract_features(gc.canonical_landmarks("fist"))
        probs = self.system.mlp.predict_proba(row)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertEqual(set(probs), set(gc.GESTURES))

    def test_system_predicts_known_gesture_with_confidence(self):
        result = self.system.predict(gc.canonical_landmarks("peace"))
        self.assertEqual(result["label"], "peace")
        self.assertGreater(result["confidence"], 0.5)

    def test_strict_gates_reject_everything_as_unknown(self):
        system = gc.GestureSystem()
        system.knn, system.centroid, system.mlp = (
            self.system.knn, self.system.centroid, self.system.mlp)
        system.max_knn_distance = 0.1  # impossibly strict
        system.min_mlp_probability = 0.99
        result = system.predict(gc.canonical_landmarks("open_palm"))
        self.assertEqual(result["label"], gc.UNKNOWN)

    def test_mirrored_canonical_gestures_classified_by_knn(self):
        for gesture in gc.GESTURES:
            mirrored = [(-x, y)
                        for x, y in gc.canonical_landmarks(gesture)]
            label, _share, _dist = self.system.knn.predict(
                gc.extract_features(mirrored))
            self.assertEqual(label, gesture)
            result = self.system.predict(mirrored)
            self.assertEqual(result["handedness"], "left")

    def test_occluded_canonical_gestures_classified_by_knn(self):
        # Every gesture with each fingertip collapsed to its
        # knuckle: repair + classifier should recover the label.
        correct = total = 0
        for gesture in gc.GESTURES:
            points = gc.canonical_landmarks(gesture)
            for finger in gc.FINGER_ORDER:
                occluded = gc.occlude_fingertip(points, finger)
                label, _s, _d = self.system.knn.predict(
                    gc.extract_features(occluded))
                total += 1
                correct += label == gesture
        self.assertGreaterEqual(correct / total, 0.9)

    def test_predict_reports_repaired_finger(self):
        occluded = gc.occlude_fingertip(
            gc.canonical_landmarks("peace"), "index")
        result = self.system.predict(occluded)
        self.assertEqual(result["repaired_fingers"], ["index"])
        self.assertEqual(result["label"], "peace")

    def test_held_out_accuracy_is_high_on_synthetic(self):
        test = gc.make_dataset(gc.GESTURES, 20, seed=99, noise=0.030,
                               max_rotation=80.0, curl_jitter=0.13)
        correct = sum(
            1 for points, true in test
            if self.system.knn.predict(
                gc.extract_features(points))[0] == true)
        self.assertGreaterEqual(correct / len(test), 0.90)


class TestTemporalSmoothing(unittest.TestCase):
    def test_single_frame_flicker_is_smoothed(self):
        labels = ["peace"] * 4 + ["fist"] + ["peace"] * 4
        smoothed = gc.smooth_sequence(labels, window=5)
        self.assertEqual(smoothed[-1], "peace")
        self.assertNotIn("fist", smoothed[4:])

    def test_unknown_frames_hold_previous_state(self):
        labels = ["fist", "fist", "unknown", "unknown", "fist"]
        smoothed = gc.smooth_sequence(labels, window=5)
        self.assertEqual(smoothed, ["fist"] * 5)

    def test_genuine_change_eventually_wins(self):
        labels = ["open_palm"] * 5 + ["peace"] * 6
        smoothed = gc.smooth_sequence(labels, window=5)
        self.assertEqual(smoothed[0], "open_palm")
        self.assertEqual(smoothed[-1], "peace")
        # The change is delayed, not instant: that is the trade-off.
        self.assertEqual(smoothed[5], "open_palm")


class TestOutputs(unittest.TestCase):
    def test_svg_contains_all_gesture_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gestures.svg"
            gc.render_svg(path)
            text = path.read_text(encoding="utf-8")
        for gesture in gc.GESTURES:
            self.assertIn(gesture, text)
        self.assertIn("<svg", text)


if __name__ == "__main__":
    unittest.main()
