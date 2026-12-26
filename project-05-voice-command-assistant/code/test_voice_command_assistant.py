"""Tests for Project 5 — Voice Command Assistant."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from voice_command_assistant import (  # noqa: E402
    COMMAND_TONES,
    VoiceAssistant,
    audio_features,
    classify_command_tone,
    confirmation_tone,
    evaluate_audio,
    evaluate_dialogue,
    evaluate_transcripts,
    parse_transcript,
    read_wav,
    synth_clip,
    voice_activity_segments,
    write_wav,
)


class WavIoTest(unittest.TestCase):
    def test_round_trip(self):
        samples = synth_clip([(0.2, 0.4, 880, 0.5)], total_s=0.9,
                             sample_rate=16000, seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            write_wav(path, samples, 16000)
            read_back, rate = read_wav(path)
        self.assertEqual(rate, 16000)
        self.assertEqual(len(read_back), len(samples))
        self.assertAlmostEqual(max(read_back), max(samples), delta=0.001)


class AudioTest(unittest.TestCase):
    def test_vad_finds_burst(self):
        clip = synth_clip([(0.4, 0.4, 660, 0.5)], seed=1)
        segments = voice_activity_segments(clip, 8000)
        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0][0], 0.4, delta=0.06)
        self.assertAlmostEqual(segments[0][1], 0.8, delta=0.06)

    def test_vad_silence_no_segments(self):
        clip = synth_clip([], noise=0.005, seed=2)
        self.assertEqual(voice_activity_segments(clip, 8000), [])

    def test_vad_quiet_burst_detected(self):
        # Regression: amplitude 0.035 over noise 0.010 was missed by
        # the original 3.5x-floor threshold (all 5 eval cases).
        for seed in range(5):
            clip = synth_clip([(0.4, 0.4, 660, 0.035)], noise=0.010, seed=seed)
            segments = voice_activity_segments(clip, 8000)
            self.assertEqual(len(segments), 1, f"seed {seed}")
            self.assertAlmostEqual(segments[0][0], 0.4, delta=0.06)
            self.assertAlmostEqual(segments[0][1], 0.8, delta=0.06)

    def test_vad_even_quieter_burst_detected(self):
        clip = synth_clip([(0.4, 0.4, 660, 0.02)], noise=0.010, seed=3)
        self.assertEqual(len(voice_activity_segments(clip, 8000)), 1)
        clip = synth_clip([(0.4, 0.4, 660, 0.012)], noise=0.003, seed=3)
        self.assertEqual(len(voice_activity_segments(clip, 8000)), 1)

    def test_vad_silence_no_false_positives_across_noise_levels(self):
        # The lower seed threshold must not wake up on stationary
        # noise at any level: threshold scales with the floor.
        for noise in (0.003, 0.008, 0.02, 0.05):
            for seed in range(3):
                clip = synth_clip([], noise=noise, seed=seed)
                self.assertEqual(
                    voice_activity_segments(clip, 8000), [],
                    f"noise {noise} seed {seed}")

    def test_features_of_tone(self):
        clip = synth_clip([(0.0, 0.6, 880, 0.5)], total_s=0.6, noise=0.0, seed=1)
        features = audio_features(clip, 8000)
        self.assertAlmostEqual(features["duration_s"], 0.6, delta=0.01)
        self.assertAlmostEqual(features["dominant_freq_hz"], 880, delta=15)
        self.assertGreater(features["spectral_purity"], 0.5)
        self.assertGreater(features["zero_crossing_rate_per_s"], 1500)

    def test_each_command_tone_classified(self):
        for label, freq in COMMAND_TONES.items():
            clip = synth_clip([(0.3, 0.4, freq, 0.5)], seed=4)
            self.assertEqual(classify_command_tone(clip, 8000)["label"], label)

    def test_unknown_tone_rejected(self):
        clip = synth_clip([(0.3, 0.4, 770, 0.5)], seed=5)
        self.assertEqual(classify_command_tone(clip, 8000)["label"], "unknown")

    def test_confirmation_tone_is_audible_length(self):
        tone = confirmation_tone(16000)
        self.assertGreater(len(tone) / 16000, 0.3)
        self.assertGreater(max(tone), 0.3)

    def test_audio_evaluation_shape(self):
        metrics = evaluate_audio()
        self.assertEqual(metrics["tone_cases"], 40)
        self.assertGreaterEqual(metrics["tone_classification_accuracy"], 0.95)
        self.assertEqual(metrics["vad_false_positives_on_silence"], 0)
        # Quiet bursts were the documented failure; the hysteresis
        # VAD now detects all 45 bursts on this synthetic set.
        self.assertEqual(metrics["vad_detection_rate"], 1.0)


class TranscriptTest(unittest.TestCase):
    def test_reminder_slots(self):
        parsed = parse_transcript("remind me to call the bank at 7 pm")
        self.assertEqual(parsed["intent"], "set_reminder")
        self.assertEqual(parsed["slots"]["task"], "call the bank")
        self.assertEqual(parsed["slots"]["time_text"], "7 pm")
        self.assertEqual(parsed["status"], "ok")

    def test_timer_number_words(self):
        parsed = parse_transcript("set a timer for five minutes")
        self.assertEqual(parsed["slots"]["duration_seconds"], 300)

    def test_lights_slots(self):
        parsed = parse_transcript("dim the living room lights to 40 percent")
        self.assertEqual(parsed["slots"]["room"], "living room")
        self.assertEqual(parsed["slots"]["state"], "dim")
        self.assertEqual(parsed["slots"]["brightness_percent"], 40)

    def test_risky_needs_confirmation(self):
        parsed = parse_transcript("delete all my notes")
        self.assertEqual(parsed["status"], "confirmation_required")

    def test_ambiguous_reference_clarified(self):
        parsed = parse_transcript("turn it off")
        self.assertEqual(parsed["status"], "clarification")

    def test_unknown_refused(self):
        parsed = parse_transcript("tell me a joke")
        self.assertEqual(parsed["status"], "unknown")

    def test_transcript_evaluation_shape(self):
        metrics = evaluate_transcripts()
        self.assertEqual(metrics["cases"], 30)
        self.assertGreaterEqual(metrics["intent_accuracy"], 0.9)
        self.assertTrue(metrics["failures"])  # failures are reported, not hidden


class DialogueTest(unittest.TestCase):
    def test_confirmation_gate_blocks_until_yes(self):
        assistant = VoiceAssistant()
        assistant.notes = ["keep"]
        first = assistant.handle("delete all my notes")
        self.assertEqual(first["status"], "confirmation_required")
        self.assertEqual(assistant.notes, ["keep"])
        second = assistant.handle("yes")
        self.assertEqual(second["status"], "executed")
        self.assertEqual(assistant.notes, [])

    def test_cancel_keeps_data(self):
        assistant = VoiceAssistant()
        assistant.notes = ["keep"]
        assistant.handle("delete all my notes")
        reply = assistant.handle("no")
        self.assertEqual(reply["status"], "cancelled")
        self.assertEqual(assistant.notes, ["keep"])

    def test_slot_follow_up(self):
        assistant = VoiceAssistant()
        first = assistant.handle("set a timer")
        self.assertEqual(first["status"], "clarification")
        second = assistant.handle("five minutes")
        self.assertEqual(second["status"], "executed")
        self.assertEqual(assistant.timers, [{"duration_seconds": 300}])

    def test_dialogue_evaluation(self):
        metrics = evaluate_dialogue()
        self.assertEqual(metrics["passed"], metrics["scenarios"])


if __name__ == "__main__":
    unittest.main()
