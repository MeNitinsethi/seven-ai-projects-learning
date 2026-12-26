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

    def test_mirror_changes_features(self):
        # Documented limitation: left-hand mirror is not corrected.
        points = gc.canonical_landmarks("thumbs_up")
        mirrored = [(-x, y) for x, y in points]
        self.assertNotEqual(
            [round(v, 3) for v in gc.extract_features(points)],
            [round(v, 3) for v in gc.extract_features(mirrored)])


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
