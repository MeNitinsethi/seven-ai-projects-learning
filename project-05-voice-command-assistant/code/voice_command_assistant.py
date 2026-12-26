"""Project 5 — Voice Command Assistant (honest scope).

Pure Python standard library. No paid APIs, no API keys, no network.

Scope, stated plainly: there is NO speech-recognition model here.
Nothing in this file turns human speech into words. The pipeline is
split at exactly the point where a real recogniser would sit:

  audio side (built and measured here)
    WAV reading -> voice activity detection (VAD) -> audio features
    (duration, RMS, zero-crossing rate, spectral centroid via FFT)
    -> synthetic command-tone classification. The tones are a proof
    that the audio path works end to end; they are not speech.

  language side (built and measured here)
    transcript text -> intent + slot parsing -> confirmation gate
    for risky actions -> dialogue state for follow-ups -> simulated
    action execution -> response text + a generated confirmation
    tone WAV.

In production the missing middle (speech -> transcript, and text ->
spoken reply) would be a local recogniser / synthesiser behind the
same interfaces. Everything either side of it is measured here.
"""

from __future__ import annotations

import json
import math
import random
import re
import struct
import wave
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_DIR / "outputs"

# ---------------------------------------------------------------------------
# WAV I/O
# ---------------------------------------------------------------------------


def write_wav(path: Path, samples: list[float], sample_rate: int = 16000) -> None:
    """Write mono 16-bit PCM WAV from float samples in [-1, 1]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = b"".join(
        struct.pack("<h", max(-32768, min(32767, int(round(s * 32767)))))
        for s in samples
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(frames)


def read_wav(path: Path) -> tuple[list[float], int]:
    """Read a WAV file to mono float samples in [-1, 1] and sample rate.

    Supports 8/16/32-bit PCM, any channel count (averaged to mono).
    Compressed or float WAVs are out of scope and raise ValueError.
    """
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    if width == 1:
        values = [(b - 128) / 128.0 for b in raw]
    elif width == 2:
        ints = struct.unpack(f"<{len(raw) // 2}h", raw)
        values = [v / 32768.0 for v in ints]
    elif width == 4:
        ints = struct.unpack(f"<{len(raw) // 4}i", raw)
        values = [v / 2147483648.0 for v in ints]
    else:
        raise ValueError(f"unsupported sample width: {width} bytes")
    if channels > 1:
        values = [
            sum(values[i : i + channels]) / channels
            for i in range(0, len(values) - channels + 1, channels)
        ]
    return values, rate


# ---------------------------------------------------------------------------
# Signal synthesis (original, synthetic — no recorded voice anywhere)
# ---------------------------------------------------------------------------


def synth_tone(
    freq: float,
    duration_s: float,
    sample_rate: int = 8000,
    amplitude: float = 0.5,
    fade_s: float = 0.01,
) -> list[float]:
    n = int(duration_s * sample_rate)
    fade = max(1, int(fade_s * sample_rate))
    out = []
    for i in range(n):
        env = min(1.0, i / fade, (n - i) / fade)
        out.append(amplitude * env * math.sin(2 * math.pi * freq * i / sample_rate))
    return out


def synth_clip(
    bursts: list[tuple[float, float, float, float]],
    total_s: float = 1.2,
    sample_rate: int = 8000,
    noise: float = 0.005,
    seed: int = 7,
) -> list[float]:
    """Build a clip of (start_s, duration_s, freq_hz, amplitude) tone
    bursts over low white noise. Freq 0 means a noise-only burst."""
    rng = random.Random(seed)
    n = int(total_s * sample_rate)
    samples = [rng.gauss(0.0, noise) for _ in range(n)]
    for start, duration, freq, amplitude in bursts:
        offset = int(start * sample_rate)
        if freq > 0:
            tone = synth_tone(freq, duration, sample_rate, amplitude)
            for i, value in enumerate(tone):
                if 0 <= offset + i < n:
                    samples[offset + i] += value
        else:
            for i in range(int(duration * sample_rate)):
                if 0 <= offset + i < n:
                    samples[offset + i] += rng.gauss(0.0, amplitude)
    return [max(-1.0, min(1.0, s)) for s in samples]


def synth_chirp(
    start_s: float,
    duration_s: float,
    f0: float,
    f1: float,
    total_s: float = 1.2,
    sample_rate: int = 8000,
    amplitude: float = 0.5,
    seed: int = 11,
) -> list[float]:
    rng = random.Random(seed)
    n = int(total_s * sample_rate)
    samples = [rng.gauss(0.0, 0.005) for _ in range(n)]
    offset = int(start_s * sample_rate)
    count = int(duration_s * sample_rate)
    phase = 0.0
    for i in range(count):
        freq = f0 + (f1 - f0) * (i / max(1, count - 1))
        phase += 2 * math.pi * freq / sample_rate
        if 0 <= offset + i < n:
            samples[offset + i] += amplitude * math.sin(phase)
    return samples


def confirmation_tone(sample_rate: int = 16000) -> list[float]:
    """Two-note chime (660 Hz then 990 Hz) used as the audible reply.
    It is a tone, not speech synthesis, and is labelled as such."""
    first = synth_tone(660, 0.14, sample_rate, 0.45)
    gap = [0.0] * int(0.04 * sample_rate)
    second = synth_tone(990, 0.22, sample_rate, 0.45)
    return first + gap + second


# ---------------------------------------------------------------------------
# FFT, features, VAD
# ---------------------------------------------------------------------------


def fft_magnitudes(samples: list[float]) -> list[float]:
    """Iterative radix-2 FFT magnitudes for the first half spectrum."""
    n = 1
    while n < len(samples):
        n *= 2
    data = [complex(s, 0.0) for s in samples] + [0j] * (n - len(samples))
    # Bit-reversal permutation.
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            data[i], data[j] = data[j], data[i]
    length = 2
    while length <= n:
        angle = -2 * math.pi / length
        wlen = complex(math.cos(angle), math.sin(angle))
        for i in range(0, n, length):
            w = 1 + 0j
            half = length // 2
            for k in range(half):
                u = data[i + k]
                v = data[i + k + half] * w
                data[i + k] = u + v
                data[i + k + half] = u - v
                w *= wlen
        length *= 2
    return [abs(data[i]) for i in range(n // 2)]


def audio_features(samples: list[float], sample_rate: int) -> dict:
    """Duration, RMS, peak, zero-crossing rate, spectral centroid and
    dominant frequency. Spectrum uses a Hann-windowed centre frame."""
    duration = len(samples) / sample_rate if sample_rate else 0.0
    rms = math.sqrt(sum(s * s for s in samples) / len(samples)) if samples else 0.0
    peak = max((abs(s) for s in samples), default=0.0)
    crossings = sum(
        1 for a, b in zip(samples, samples[1:]) if (a < 0) != (b < 0)
    )
    zcr = crossings / duration if duration else 0.0

    frame_len = min(len(samples), 2048)
    start = max(0, (len(samples) - frame_len) // 2)
    frame = samples[start : start + frame_len]
    windowed = [
        s * (0.5 - 0.5 * math.cos(2 * math.pi * i / max(1, frame_len - 1)))
        for i, s in enumerate(frame)
    ]
    mags = fft_magnitudes(windowed)
    bin_hz = sample_rate / (2 * len(mags)) if mags else 0.0
    lo = int(50 / bin_hz) if bin_hz else 0
    hi = min(len(mags), int(4000 / bin_hz)) if bin_hz else len(mags)
    band = mags[lo:hi]
    total = sum(band)
    if total > 0:
        centroid = sum((lo + i) * bin_hz * m for i, m in enumerate(band)) / total
        peak_i = max(range(len(band)), key=lambda i: band[i])
        dominant = (lo + peak_i) * bin_hz
        purity = sum(band[max(0, peak_i - 1) : peak_i + 2]) / total
    else:
        centroid = dominant = purity = 0.0
    return {
        "duration_s": round(duration, 4),
        "rms": round(rms, 5),
        "peak": round(peak, 4),
        "zero_crossing_rate_per_s": round(zcr, 1),
        "spectral_centroid_hz": round(centroid, 1),
        "dominant_freq_hz": round(dominant, 1),
        "spectral_purity": round(purity, 4),
    }


def voice_activity_segments(
    samples: list[float], sample_rate: int
) -> list[tuple[float, float]]:
    """Energy VAD with hysteresis: 20 ms frames, noise floor from the
    20th percentile frame RMS. A segment must be seeded by a frame
    above the high threshold (1.9x floor), then extends while frames
    stay above the low threshold (1.3x floor); gaps up to 200 ms are
    merged and segments shorter than 60 ms dropped.

    Why 1.9x and not the original 3.5x: stationary-noise frame RMS is
    tight (silence peaks at ~1.2x its own floor in evaluation), while
    a quiet burst (amplitude 0.035 over noise 0.010) sits at ~2.7x
    floor. 3.5x put the threshold above quiet commands and missed
    all of them; 1.9x seeds them with margin on both sides. The
    peak-relative cap keeps a loud burst detectable when it fills
    enough of the clip to drag the floor estimate up. Returns
    (start_s, end_s) pairs."""
    frame = max(1, int(0.020 * sample_rate))
    rms_frames = []
    for i in range(0, len(samples) - frame + 1, frame):
        chunk = samples[i : i + frame]
        rms_frames.append(math.sqrt(sum(s * s for s in chunk) / frame))
    if not rms_frames:
        return []
    ordered = sorted(rms_frames)
    noise_floor = ordered[int(0.20 * (len(ordered) - 1))]
    peak_frame = ordered[-1]
    high = max(0.004, noise_floor * 1.9)
    if peak_frame >= 2.5 * noise_floor:
        high = min(high, peak_frame * 0.65)
    low = min(max(0.003, noise_floor * 1.3), high)

    # Seed on high-threshold frames, extend over low-threshold frames.
    active = [False] * len(rms_frames)
    for idx, rms in enumerate(rms_frames):
        if rms > high:
            active[idx] = True
            left = idx - 1
            while left >= 0 and rms_frames[left] > low:
                active[left] = True
                left -= 1
            right = idx + 1
            while right < len(rms_frames) and rms_frames[right] > low:
                active[right] = True
                right += 1

    segments: list[list[int]] = []
    for idx, is_active in enumerate(active):
        if is_active:
            if segments and idx - segments[-1][1] <= 10:  # merge <=200 ms gap
                segments[-1][1] = idx
            else:
                segments.append([idx, idx])
    result = []
    for first, last in segments:
        if last - first + 1 >= 3:  # at least 60 ms
            result.append((first * frame / sample_rate, (last + 1) * frame / sample_rate))
    return result


# Command tones: a synthetic stand-in for spoken commands. Each label
# is one steady pitch; classification is nearest pitch within 9%,
# gated by spectral purity so noise/chirps are rejected as unknown.
COMMAND_TONES = {"back": 440.0, "next": 550.0, "cancel": 660.0, "confirm": 880.0}


def classify_command_tone(samples: list[float], sample_rate: int) -> dict:
    segments = voice_activity_segments(samples, sample_rate)
    if not segments:
        return {"label": "unknown", "reason": "no voice activity detected",
                "segments": [], "features": audio_features(samples, sample_rate)}
    start_s, end_s = max(segments, key=lambda seg: seg[1] - seg[0])
    segment = samples[int(start_s * sample_rate) : int(end_s * sample_rate)]
    features = audio_features(segment, sample_rate)
    dominant = features["dominant_freq_hz"]
    label, best = "unknown", None
    for name, freq in COMMAND_TONES.items():
        ratio = abs(dominant - freq) / freq
        if best is None or ratio < best:
            label, best = name, ratio
    if features["spectral_purity"] < 0.25:
        return {"label": "unknown",
                "reason": f"low spectral purity {features['spectral_purity']}",
                "segments": segments, "features": features}
    if best is None or best > 0.09:
        return {"label": "unknown",
                "reason": f"dominant {dominant} Hz matches no command tone",
                "segments": segments, "features": features}
    return {"label": label, "reason": f"dominant {dominant} Hz within "
            f"{best:.1%} of {COMMAND_TONES[label]:.0f} Hz",
            "segments": segments, "features": features}


# ---------------------------------------------------------------------------
# Transcript intent / slot parsing (the recogniser's output would land here)
# ---------------------------------------------------------------------------

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "thirty": 30, "forty": 40, "forty-five": 45, "sixty": 60,
    "ninety": 90, "half": 0.5,
}
ROOMS = ["living room", "bedroom", "kitchen", "bathroom", "office", "hallway"]
RISKY_PATTERNS = [
    (r"\bdelete (all )?(my )?notes?\b", "delete_notes"),
    (r"\bunlock\b", "unlock_door"),
    (r"\bsend (a |the )?message\b", "send_message"),
    (r"\bturn off (all|everything)\b", "lights_all_off"),
]


def _number(text: str) -> float | None:
    text = text.strip().lower()
    if text in NUMBER_WORDS:
        return float(NUMBER_WORDS[text])
    try:
        return float(text)
    except ValueError:
        return None


def _parse_duration(text: str) -> dict | None:
    match = re.search(
        r"(\d+(?:\.\d+)?|" + "|".join(NUMBER_WORDS) + r")\s*"
        r"(seconds?|secs?|minutes?|mins?|hours?|hrs?)\b",
        text,
    )
    if not match:
        return None
    value = _number(match.group(1))
    if value is None:
        return None
    unit = match.group(2)
    factor = 1 if unit.startswith("sec") else 60 if unit.startswith("min") else 3600
    return {"duration_seconds": int(value * factor)}


def parse_transcript(transcript: str) -> dict:
    """Parse one transcript into intent + slots.

    Returns status one of: ok, clarification (missing/ambiguous slot),
    confirmation_required (risky action), unknown (no intent matched).
    Nothing is executed here; execution is the assistant's job.
    """
    text = " " + transcript.strip().lower().strip(".!?") + " "
    result: dict = {"transcript": transcript, "intent": "unknown",
                    "slots": {}, "status": "unknown", "reason": ""}

    if re.fullmatch(r"\s*(yes|yeah|yep|confirm|do it|go ahead)\s*", text):
        result.update(intent="confirm", status="ok")
        return result
    if re.fullmatch(r"\s*(no|nope|cancel|stop|never mind|forget it)\s*", text):
        result.update(intent="cancel", status="ok")
        return result

    for pattern, intent in RISKY_PATTERNS:
        if re.search(pattern, text):
            result.update(intent=intent, status="confirmation_required",
                          reason="risky action needs explicit confirmation")
            return result

    # Compound commands are detected but not split: a documented limit.
    compound = bool(re.search(r"\b(and then|and also)\b", text)) or (
        " and " in text
        and sum(bool(re.search(p, text)) for p in
                [r"\bremind\b", r"\btimer\b", r"\blights?\b", r"\bplay\b",
                 r"\bnote\b", r"\bsearch\b"]) >= 2
    )

    # --- reminder -----------------------------------------------------
    match = re.search(r"remind me(?:\s+to)?\s+(.*)", text)
    if match:
        rest = match.group(1).strip()
        slots: dict = {}
        due = re.search(r"\bin\s+(\d+|" + "|".join(NUMBER_WORDS) +
                        r")\s+(minutes?|hours?)\b", rest)
        clock = re.search(r"\bat\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b", rest)
        if due:
            value = _number(due.group(1)) or 0
            slots["due_in_minutes"] = int(value * (60 if "hour" in due.group(2) else 1))
            rest = (rest[: due.start()] + rest[due.end():]).strip()
        if clock:
            slots["time_text"] = clock.group(1).strip()
            rest = (rest[: clock.start()] + rest[clock.end():]).strip()
        if "tomorrow" in rest:
            slots["day"] = "tomorrow"
            rest = rest.replace("tomorrow", "").strip()
        slots["task"] = re.sub(r"\s+", " ", rest).strip(" ,")
        result.update(intent="set_reminder", slots=slots)
        if not slots["task"]:
            result.update(status="clarification", reason="reminder task missing")
        elif "due_in_minutes" not in slots and "time_text" not in slots:
            result.update(status="clarification", reason="reminder time missing")
        else:
            result["status"] = "ok"
        if compound:
            result.update(status="clarification",
                          reason="compound command: only one action at a time")
        return result

    # --- timer --------------------------------------------------------
    if "timer" in text:
        slots = _parse_duration(text) or {}
        result.update(intent="set_timer", slots=slots)
        if slots:
            result["status"] = "ok"
        else:
            result.update(status="clarification", reason="timer duration missing")
        return result

    # --- note ---------------------------------------------------------
    match = re.search(r"(?:add a note|make a note|note that|take a note)[:\s]+(.*)", text)
    if match:
        note_text = match.group(1).strip()
        result.update(intent="add_note", slots={"text": note_text},
                      status="ok" if note_text else "clarification",
                      reason="" if note_text else "note text missing")
        return result

    # --- search -------------------------------------------------------
    match = re.search(r"(?:search for|search|look up|find)\s+(.*)", text)
    if match and "timer" not in text:
        query = match.group(1).strip()
        result.update(intent="search", slots={"query": query},
                      status="ok" if query else "clarification",
                      reason="" if query else "search query missing")
        return result

    # --- lights -------------------------------------------------------
    if re.search(r"\blights?\b|\blamp\b", text):
        slots = {}
        for room in ROOMS:
            if room in text:
                slots["room"] = room
                break
        if re.search(r"\bturn on|switch on|lights on\b", text):
            slots["state"] = "on"
        elif re.search(r"\bturn off|switch off|lights off\b", text):
            slots["state"] = "off"
        elif re.search(r"\bdim\b", text):
            slots["state"] = "dim"
        bright = re.search(r"(\d{1,3})\s*(?:percent|%)", text)
        if bright:
            slots["brightness_percent"] = int(bright.group(1))
            slots.setdefault("state", "on")
        result.update(intent="control_lights", slots=slots)
        if "state" in slots:
            result["status"] = "ok"
        else:
            result.update(status="clarification", reason="light state missing")
        if compound:
            result.update(status="clarification",
                          reason="compound command: only one action at a time")
        return result

    # --- music --------------------------------------------------------
    if re.search(r"\b(play|pause|resume|stop the music|music)\b", text):
        slots = {}
        if "pause" in text:
            slots["action"] = "pause"
        elif "resume" in text:
            slots["action"] = "resume"
        elif "stop" in text:
            slots["action"] = "stop"
        else:
            slots["action"] = "play"
            play_match = re.search(r"play\s+(?:some\s+|the\s+)?(.*)", text)
            query = play_match.group(1).strip() if play_match else ""
            query = re.sub(r"\s+music$", "", query).strip()
            if query:
                slots["query"] = query
        result.update(intent="control_music", slots=slots)
        if slots["action"] == "play" and "query" not in slots:
            result.update(status="clarification", reason="what should I play?")
        else:
            result["status"] = "ok"
        if compound:
            result.update(status="clarification",
                          reason="compound command: only one action at a time")
        return result

    if re.search(r"\bturn (it|them|that) (on|off)\b", text):
        result.update(intent="ambiguous_reference", status="clarification",
                      reason="no referent for 'it' in this conversation")
        return result

    result["reason"] = "no intent matched"
    return result


# ---------------------------------------------------------------------------
# Assistant: dialogue state + simulated execution
# ---------------------------------------------------------------------------


class VoiceAssistant:
    """Stateful assistant over transcripts. Actions are simulated in
    memory (lights/music/reminders/notes/timers); nothing leaves the
    machine and no real device is touched."""

    def __init__(self) -> None:
        self.reminders: list[dict] = []
        self.timers: list[dict] = []
        self.notes: list[str] = []
        self.searches: list[str] = []
        self.lights: dict[str, dict] = {}
        self.music: dict = {"state": "stopped", "query": None}
        self.pending_confirmation: dict | None = None
        self.pending_slot: dict | None = None

    def handle(self, transcript: str) -> dict:
        parsed = parse_transcript(transcript)

        # Follow-up: confirmation answer.
        if self.pending_confirmation is not None:
            if parsed["intent"] == "confirm":
                action = {**self.pending_confirmation, "transcript": transcript}
                self.pending_confirmation = None
                return self._execute(action, confirmed=True)
            if parsed["intent"] == "cancel":
                action = {**self.pending_confirmation, "transcript": transcript}
                self.pending_confirmation = None
                return self._reply(action, "cancelled",
                                   f"Cancelled. I did not {action['intent'].replace('_', ' ')}.")
            return self._reply(parsed, "clarification",
                               "Please say yes to confirm, or no to cancel.")

        # Follow-up: missing slot supplied on its own ("five minutes",
        # "at seven pm", "to call the bank").
        if self.pending_slot is not None:
            completed = self._complete_pending(transcript)
            if completed is not None:
                return completed

        if parsed["status"] == "confirmation_required":
            self.pending_confirmation = parsed
            return self._reply(
                parsed, "confirmation_required",
                f"That would {parsed['intent'].replace('_', ' ')}. "
                "Say yes to confirm, or no to cancel.")
        if parsed["status"] == "clarification":
            if parsed["intent"] in ("set_timer", "set_reminder", "control_music"):
                self.pending_slot = parsed
            return self._reply(parsed, "clarification",
                               self._clarification_question(parsed))
        if parsed["status"] == "unknown":
            return self._reply(parsed, "unknown",
                               "Sorry, I did not understand that command.")
        return self._execute(parsed)

    def _complete_pending(self, transcript: str) -> dict | None:
        pending = self.pending_slot
        assert pending is not None
        text = transcript.strip().lower()
        if pending["intent"] == "set_timer":
            slots = _parse_duration(text)
            if slots:
                self.pending_slot = None
                pending = {**pending, "slots": slots, "status": "ok",
                           "transcript": transcript}
                return self._execute(pending)
        elif pending["intent"] == "set_reminder":
            clock = re.search(r"(?:at\s+)?(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", text)
            due = re.search(r"in\s+(\d+|" + "|".join(NUMBER_WORDS) +
                            r")\s+(minutes?|hours?)\b", text)
            slots = dict(pending["slots"])
            if due:
                value = _number(due.group(1)) or 0
                slots["due_in_minutes"] = int(value * (60 if "hour" in due.group(2) else 1))
            elif clock:
                slots["time_text"] = clock.group(1).strip()
            elif not slots.get("task"):
                slots["task"] = re.sub(r"^to\s+", "", text).strip()
            else:
                return None
            if slots.get("task") and ("due_in_minutes" in slots or "time_text" in slots):
                self.pending_slot = None
                return self._execute({**pending, "slots": slots, "status": "ok",
                                      "transcript": transcript})
            self.pending_slot = {**pending, "slots": slots}
            return self._reply(self.pending_slot, "clarification",
                               self._clarification_question(self.pending_slot))
        elif pending["intent"] == "control_music":
            self.pending_slot = None
            slots = {"action": "play", "query": text}
            return self._execute({**pending, "slots": slots, "status": "ok",
                                  "transcript": transcript})
        return None

    @staticmethod
    def _clarification_question(parsed: dict) -> str:
        questions = {
            "timer duration missing": "For how long should I set the timer?",
            "reminder time missing": "When should I remind you?",
            "reminder task missing": "What should I remind you about?",
            "what should I play?": "What would you like me to play?",
            "light state missing": "Should the lights be on, off, or dimmed?",
            "compound command: only one action at a time":
                "I can do one action at a time. Which one first?",
            "no referent for 'it' in this conversation":
                "Turn what on or off?",
        }
        return questions.get(parsed.get("reason", ""),
                             "Could you say that another way?")

    def _execute(self, parsed: dict, confirmed: bool = False) -> dict:
        intent, slots = parsed["intent"], parsed["slots"]
        if intent == "set_reminder":
            self.reminders.append(slots)
            when = (f"in {slots['due_in_minutes']} minutes"
                    if "due_in_minutes" in slots else f"at {slots.get('time_text')}")
            text = f"Reminder set: {slots['task']} {when}."
        elif intent == "set_timer":
            self.timers.append(slots)
            text = f"Timer set for {slots['duration_seconds']} seconds."
        elif intent == "add_note":
            self.notes.append(slots["text"])
            text = "Note saved."
        elif intent == "search":
            self.searches.append(slots["query"])
            text = f"Searching for {slots['query']} (simulated, no network)."
        elif intent == "control_lights":
            room = slots.get("room", "all rooms")
            self.lights[room] = slots
            text = f"Lights in {room}: {slots['state']} (simulated)."
        elif intent == "control_music":
            self.music = {"state": slots["action"], "query": slots.get("query")}
            text = (f"Playing {slots['query']} (simulated)."
                    if slots["action"] == "play" and slots.get("query")
                    else f"Music {slots['action']} (simulated).")
        elif intent == "delete_notes":
            count = len(self.notes)
            self.notes = []
            text = f"Deleted {count} notes."
        elif intent == "lights_all_off":
            self.lights = {room: {"state": "off"} for room in self.lights}
            text = "All lights off (simulated)."
        elif intent in ("unlock_door", "send_message"):
            # Even confirmed, these stay simulated in this project.
            text = f"{intent.replace('_', ' ')} is simulated only in this project; nothing was sent or unlocked."
        elif intent == "cancel":
            text = "Okay, cancelled."
        elif intent == "confirm":
            text = "Nothing is waiting for confirmation."
        else:
            text = "Done."
        return self._reply(parsed, "executed", text, confirmed=confirmed)

    @staticmethod
    def _reply(parsed: dict, status: str, text: str, confirmed: bool = False) -> dict:
        return {
            "transcript": parsed.get("transcript", ""),
            "intent": parsed.get("intent", "unknown"),
            "slots": parsed.get("slots", {}),
            "status": status,
            "confirmed": confirmed,
            "response_text": text,
        }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

TRANSCRIPT_CASES: list[dict] = [
    {"text": "remind me to call the bank at 7 pm", "intent": "set_reminder",
     "status": "ok", "slots": {"task": "call the bank", "time_text": "7 pm"}},
    {"text": "remind me to submit the report in 20 minutes", "intent": "set_reminder",
     "status": "ok", "slots": {"task": "submit the report", "due_in_minutes": 20}},
    {"text": "remind me tomorrow to water the plants at 9 am", "intent": "set_reminder",
     "status": "ok", "slots": {"day": "tomorrow", "time_text": "9 am"}},
    {"text": "remind me to buy milk", "intent": "set_reminder", "status": "clarification"},
    {"text": "set a timer for five minutes", "intent": "set_timer", "status": "ok",
     "slots": {"duration_seconds": 300}},
    {"text": "set timer for 90 seconds", "intent": "set_timer", "status": "ok",
     "slots": {"duration_seconds": 90}},
    {"text": "set a timer", "intent": "set_timer", "status": "clarification"},
    {"text": "set a timer for five", "intent": "set_timer", "status": "clarification"},
    {"text": "add a note the meeting moved to Thursday", "intent": "add_note",
     "status": "ok", "slots": {"text": "the meeting moved to thursday"}},
    {"text": "note that the invoice is paid", "intent": "add_note", "status": "ok"},
    {"text": "search for train times to the airport", "intent": "search",
     "status": "ok", "slots": {"query": "train times to the airport"}},
    {"text": "look up how photosynthesis works", "intent": "search", "status": "ok"},
    {"text": "turn on the kitchen lights", "intent": "control_lights", "status": "ok",
     "slots": {"room": "kitchen", "state": "on"}},
    {"text": "turn off the bedroom lights", "intent": "control_lights", "status": "ok",
     "slots": {"room": "bedroom", "state": "off"}},
    {"text": "dim the living room lights to 40 percent", "intent": "control_lights",
     "status": "ok", "slots": {"room": "living room", "state": "dim",
                               "brightness_percent": 40}},
    {"text": "lights", "intent": "control_lights", "status": "clarification"},
    {"text": "play some jazz", "intent": "control_music", "status": "ok",
     "slots": {"action": "play", "query": "jazz"}},
    {"text": "play the morning playlist", "intent": "control_music", "status": "ok",
     "slots": {"action": "play", "query": "morning playlist"}},
    {"text": "pause the music", "intent": "control_music", "status": "ok",
     "slots": {"action": "pause"}},
    {"text": "play", "intent": "control_music", "status": "clarification"},
    {"text": "delete all my notes", "intent": "delete_notes",
     "status": "confirmation_required"},
    {"text": "unlock the front door", "intent": "unlock_door",
     "status": "confirmation_required"},
    {"text": "send a message to the team", "intent": "send_message",
     "status": "confirmation_required"},
    {"text": "turn off everything", "intent": "lights_all_off",
     "status": "confirmation_required"},
    {"text": "turn it off", "intent": "ambiguous_reference", "status": "clarification"},
    {"text": "play jazz and turn on the kitchen lights", "intent": "control_lights",
     "status": "clarification"},
    {"text": "what is the weather like", "intent": "unknown", "status": "unknown"},
    {"text": "tell me a joke", "intent": "unknown", "status": "unknown"},
    {"text": "kill the lights in the kitchen", "intent": "control_lights",
     "status": "ok"},  # idiom: expected to fail, documented
    {"text": "remind me to call mom at five", "intent": "set_reminder",
     "status": "ok", "slots": {"task": "call mom", "time_text": "five"}},
]


def evaluate_transcripts() -> dict:
    intent_ok = status_ok = slot_checks = slot_ok = 0
    failures = []
    for case in TRANSCRIPT_CASES:
        parsed = parse_transcript(case["text"])
        if parsed["intent"] == case["intent"]:
            intent_ok += 1
        else:
            failures.append({"text": case["text"], "field": "intent",
                             "expected": case["intent"], "got": parsed["intent"]})
        if parsed["status"] == case["status"]:
            status_ok += 1
        else:
            failures.append({"text": case["text"], "field": "status",
                             "expected": case["status"], "got": parsed["status"]})
        for key, expected in case.get("slots", {}).items():
            slot_checks += 1
            if parsed["slots"].get(key) == expected:
                slot_ok += 1
            else:
                failures.append({"text": case["text"], "field": f"slot:{key}",
                                 "expected": expected,
                                 "got": parsed["slots"].get(key)})
    n = len(TRANSCRIPT_CASES)
    return {
        "cases": n,
        "intent_accuracy": round(intent_ok / n, 4),
        "status_accuracy": round(status_ok / n, 4),
        "slot_accuracy": round(slot_ok / slot_checks, 4) if slot_checks else 0.0,
        "slot_checks": slot_checks,
        "failures": failures,
    }


def _iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def evaluate_audio(seed: int = 42) -> dict:
    rng = random.Random(seed)
    sr = 8000
    vad_cases = vad_detected = vad_false_positive = 0
    ious: list[float] = []
    tone_cases = tone_correct = 0
    unknown_cases = unknown_rejected = 0
    failures = []

    # VAD + tone classification on the same clips.
    for label, freq in COMMAND_TONES.items():
        for trial in range(10):
            start = rng.uniform(0.15, 0.55)
            duration = rng.uniform(0.30, 0.50)
            jitter = rng.uniform(0.97, 1.03)
            amplitude = rng.uniform(0.25, 0.7)
            noise = rng.uniform(0.003, 0.012)
            clip = synth_clip([(start, duration, freq * jitter, amplitude)],
                              noise=noise, seed=rng.randrange(10_000))
            vad_cases += 1
            segments = voice_activity_segments(clip, sr)
            if segments:
                vad_detected += 1
                ious.append(max(_iou(seg, (start, start + duration))
                                for seg in segments))
            else:
                failures.append({"kind": "vad_miss", "label": label})
            tone_cases += 1
            got = classify_command_tone(clip, sr)["label"]
            if got == label:
                tone_correct += 1
            else:
                failures.append({"kind": "tone_misclass", "label": label, "got": got})

    # Hard VAD cases: quiet burst, and noise-only clips.
    for trial in range(5):
        clip = synth_clip([(0.4, 0.4, 660, 0.035)], noise=0.010,
                          seed=rng.randrange(10_000))
        vad_cases += 1
        segments = voice_activity_segments(clip, sr)
        if segments:
            vad_detected += 1
            ious.append(max(_iou(seg, (0.4, 0.8)) for seg in segments))
        else:
            failures.append({"kind": "vad_miss_quiet", "label": "cancel"})
    for trial in range(10):
        clip = synth_clip([], noise=0.008, seed=rng.randrange(10_000))
        vad_cases += 1
        if voice_activity_segments(clip, sr):
            vad_false_positive += 1
            failures.append({"kind": "vad_false_positive", "label": "silence"})

    # Unknown rejection: off-list pitches, noise burst, chirp.
    unknown_clips = [
        synth_clip([(0.4, 0.4, 770, 0.5)], seed=101),
        synth_clip([(0.4, 0.4, 330, 0.5)], seed=102),
        synth_clip([(0.4, 0.4, 1200, 0.5)], seed=103),
        synth_clip([(0.4, 0.4, 0, 0.25)], seed=104),
        synth_chirp(0.4, 0.4, 400, 1200, seed=105),
        synth_clip([(0.4, 0.4, 495, 0.5)], seed=106),
    ]
    for clip in unknown_clips:
        unknown_cases += 1
        got = classify_command_tone(clip, sr)["label"]
        if got == "unknown":
            unknown_rejected += 1
        else:
            failures.append({"kind": "unknown_accepted", "got": got})

    return {
        "vad_burst_cases": vad_cases - 10,
        "vad_silence_cases": 10,
        "vad_detection_rate": round(vad_detected / max(1, vad_cases - 10), 4),
        "vad_false_positives_on_silence": vad_false_positive,
        "vad_mean_iou": round(sum(ious) / len(ious), 4) if ious else 0.0,
        "tone_cases": tone_cases,
        "tone_classification_accuracy": round(tone_correct / tone_cases, 4),
        "unknown_cases": unknown_cases,
        "unknown_rejection_rate": round(unknown_rejected / unknown_cases, 4),
        "failures": failures,
    }


def evaluate_dialogue() -> dict:
    """Scripted multi-turn checks: confirmation gate, slot follow-up,
    cancel path. Returns pass/fail per scenario."""
    scenarios = []

    assistant = VoiceAssistant()
    assistant.notes = ["keep me"]
    first = assistant.handle("delete all my notes")
    second = assistant.handle("yes")
    scenarios.append({
        "name": "risky action waits for confirmation, then executes",
        "passed": first["status"] == "confirmation_required"
        and len(assistant.notes) == 0 and second["status"] == "executed",
    })

    assistant = VoiceAssistant()
    assistant.notes = ["keep me"]
    assistant.handle("delete all my notes")
    reply = assistant.handle("no")
    scenarios.append({
        "name": "risky action cancelled keeps data",
        "passed": reply["status"] == "cancelled" and assistant.notes == ["keep me"],
    })

    assistant = VoiceAssistant()
    first = assistant.handle("set a timer")
    second = assistant.handle("five minutes")
    scenarios.append({
        "name": "missing timer duration completed by follow-up",
        "passed": first["status"] == "clarification"
        and second["status"] == "executed"
        and assistant.timers == [{"duration_seconds": 300}],
    })

    assistant = VoiceAssistant()
    first = assistant.handle("remind me to call the bank")
    second = assistant.handle("at 7 pm")
    scenarios.append({
        "name": "missing reminder time completed by follow-up",
        "passed": first["status"] == "clarification"
        and second["status"] == "executed"
        and assistant.reminders[0].get("time_text") == "7 pm",
    })

    assistant = VoiceAssistant()
    reply = assistant.handle("turn it off")
    scenarios.append({
        "name": "ambiguous reference clarified, nothing executed",
        "passed": reply["status"] == "clarification" and assistant.lights == {},
    })

    return {
        "scenarios": len(scenarios),
        "passed": sum(1 for s in scenarios if s["passed"]),
        "details": scenarios,
    }


def run_demo() -> dict:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Sample command tone + response tone, written as real WAV files
    # and read back through the same path a microphone file would take.
    sample = synth_clip([(0.30, 0.45, COMMAND_TONES["confirm"], 0.5)],
                        total_s=1.1, sample_rate=16000, noise=0.004, seed=5)
    write_wav(OUTPUTS_DIR / "sample-command.wav", sample, 16000)
    write_wav(OUTPUTS_DIR / "response-tone.wav", confirmation_tone(16000), 16000)
    read_back, rate = read_wav(OUTPUTS_DIR / "sample-command.wav")
    sample_result = classify_command_tone(read_back, rate)

    assistant = VoiceAssistant()
    conversation = [
        assistant.handle("remind me to call the bank at 7 pm"),
        assistant.handle("set a timer"),
        assistant.handle("five minutes"),
        assistant.handle("turn on the kitchen lights"),
        assistant.handle("delete all my notes"),
        assistant.handle("no"),
        assistant.handle("play some jazz"),
        assistant.handle("what is the weather like"),
    ]

    metrics = {
        "scope": "No speech recognition model. Audio side: WAV/VAD/features/"
                 "synthetic command-tone classification. Language side: "
                 "transcript intent/slot parsing with confirmation and "
                 "dialogue state. Actions simulated.",
        "audio": evaluate_audio(),
        "transcripts": evaluate_transcripts(),
        "dialogue": evaluate_dialogue(),
    }
    examples = {
        "sample_command_wav": {
            "file": "outputs/sample-command.wav",
            "intended_label": "confirm",
            "classification": sample_result,
        },
        "response_tone_wav": {
            "file": "outputs/response-tone.wav",
            "description": "Two-note confirmation chime (660 Hz, 990 Hz). "
                           "A tone, not speech synthesis.",
        },
        "conversation": conversation,
        "assistant_state_after_conversation": {
            "reminders": assistant.reminders,
            "timers": assistant.timers,
            "notes": assistant.notes,
            "lights": assistant.lights,
            "music": assistant.music,
        },
    }
    (OUTPUTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (OUTPUTS_DIR / "examples.json").write_text(
        json.dumps(examples, indent=2) + "\n", encoding="utf-8")
    return {"metrics": metrics, "examples": examples}


if __name__ == "__main__":
    result = run_demo()
    audio = result["metrics"]["audio"]
    transcripts = result["metrics"]["transcripts"]
    dialogue = result["metrics"]["dialogue"]
    print("Project 5 — Voice Command Assistant")
    print("Scope: no speech recognition; tones + transcript parsing.")
    print(f"VAD detection {audio['vad_detection_rate']:.3f}, "
          f"mean IoU {audio['vad_mean_iou']:.3f}, "
          f"silence false positives {audio['vad_false_positives_on_silence']}")
    print(f"Tone classification {audio['tone_classification_accuracy']:.3f} "
          f"({audio['tone_cases']} clips), unknown rejection "
          f"{audio['unknown_rejection_rate']:.3f}")
    print(f"Transcript intent {transcripts['intent_accuracy']:.3f}, "
          f"status {transcripts['status_accuracy']:.3f}, "
          f"slots {transcripts['slot_accuracy']:.3f} "
          f"({transcripts['cases']} cases)")
    print(f"Dialogue scenarios {dialogue['passed']}/{dialogue['scenarios']} passed")
    sample = result["examples"]["sample_command_wav"]["classification"]
    print(f"Sample WAV classified as: {sample['label']} ({sample['reason']})")
    for turn in result["examples"]["conversation"]:
        print(f"  > {turn['transcript']}\n    {turn['response_text']}")
    print("Wrote outputs/metrics.json, outputs/examples.json, "
          "outputs/sample-command.wav, outputs/response-tone.wav")
