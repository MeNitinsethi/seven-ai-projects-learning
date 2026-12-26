# Project 5 — Voice Command Assistant

A voice assistant pipeline with the hardest part honestly missing:
**there is no speech-recognition model in this project.** Nothing
here turns human speech into words, and nothing speaks replies aloud.
Pure Python standard library. No paid APIs, no API keys, no network,
no recorded voice anywhere — all audio is synthetic.

What is built and measured is everything on both sides of the missing
recogniser:

```text
audio side     WAV file -> voice activity detection -> features
               (duration / RMS / zero-crossing rate / spectral
               centroid via FFT) -> command-tone classification

               [ speech recogniser would sit here — not built ]

language side  transcript -> intent + slots -> confirmation gate
               for risky actions -> dialogue state for follow-ups
               -> simulated action -> response text + confirmation
               tone WAV
```

The command tones (back 440 Hz, next 550 Hz, cancel 660 Hz, confirm
880 Hz) are a synthetic stand-in proving the audio path end to end.
They are not speech, and classifying them says nothing about
recognising words. The response "voice" is a two-note chime
(`outputs/response-tone.wav`), labelled as a tone, not synthesis.

## What it does

- **Reads WAV** (8/16/32-bit PCM, stereo averaged to mono) and
  writes WAV, so `outputs/sample-command.wav` goes through the same
  path a microphone file would.
- **Voice activity detection**: 20 ms energy frames, adaptive
  threshold from the noise floor, gap merging, minimum segment
  length. Returns segment start/end times.
- **Audio features**: duration, RMS, peak, zero-crossing rate,
  spectral centroid and dominant frequency from a Hann-windowed FFT
  (implemented from scratch, radix-2), plus spectral purity.
- **Command-tone classification**: nearest command pitch within 9%,
  gated by spectral purity so noise bursts and chirps are rejected
  as `unknown` instead of guessed.
- **Transcript parsing**: intents for reminder, timer, note, search,
  lights, and music (all simulated), with slots — task, time,
  duration (number words included), room, light state/brightness,
  music action/query.
- **Confirmation gate**: risky actions (delete notes, unlock door,
  send message, turn off everything) never execute on first ask;
  they wait for an explicit yes, and even confirmed unlock/send stay
  simulated in this project.
- **Dialogue state**: missing slots are asked for and completed by
  the next utterance ("set a timer" → "five minutes"); ambiguous
  references ("turn it off") are clarified, not guessed; compound
  commands are detected and refused as one-action-at-a-time.

## Run it

```bash
cd project-05-voice-command-assistant
python3 code/voice_command_assistant.py
python3 -m unittest discover -s code -v
```

The demo regenerates `outputs/metrics.json`, `outputs/examples.json`,
`outputs/sample-command.wav`, and `outputs/response-tone.wav`.

Example conversation (from `outputs/examples.json`):

```text
> remind me to call the bank at 7 pm
  Reminder set: call the bank at 7 pm.
> set a timer
  For how long should I set the timer?
> five minutes
  Timer set for 300 seconds.
> delete all my notes
  That would delete notes. Say yes to confirm, or no to cancel.
> no
  Cancelled. I did not delete notes.
> what is the weather like
  Sorry, I did not understand that command.
```

## Evaluation (measured, not claimed)

Audio: 45 synthetic burst clips (40 command tones with pitch jitter,
varied amplitude/noise/position, plus 5 deliberately quiet bursts),
10 silence clips, 6 unknown sounds. Transcripts: 30 hand-labelled
cases including ambiguous, compound, risky, and out-of-scope
commands. Dialogue: 5 scripted multi-turn scenarios.

| Metric | Result |
|---|---|
| VAD detection rate | **0.8889** (40/45 bursts; all 5 quiet bursts missed) |
| VAD mean segment IoU | **0.9577** |
| VAD false positives on silence | **0/10** |
| Command-tone classification | **1.0000** (40/40) |
| Unknown-sound rejection | **1.0000** (6/6) |
| Transcript intent accuracy | **1.0000** (30/30) |
| Transcript status accuracy | **0.9333** (28/30) |
| Slot accuracy | **0.9167** (22/24 checked slots) |
| Dialogue scenarios | **5/5** |

Read the perfect numbers as ceilings: tones are steady synthetic
pitches in light noise, and transcript cases were written alongside
the parser. They prove the mechanics, not real-world speech or
language robustness.

## What failed

- **Quiet commands are invisible to the VAD.** All 5 quiet bursts
  (amplitude 0.035 over noise 0.010) were missed: the adaptive
  threshold sits above them. Lowering it would trade misses for
  false wake-ups on noise — the classic VAD trade-off, measured
  here instead of hidden.
- **Idioms break the parser.** "Kill the lights in the kitchen"
  gets the right intent but no state slot, so it asks for
  clarification instead of switching off. Keyword parsing has no
  notion of idiom.
- **Word clock times are not parsed.** "Remind me to call mom at
  five" keeps "at five" inside the task text and asks when —
  digits with am/pm work, number-word times do not.
- **Compound commands are refused, not split.** "Play jazz and turn
  on the kitchen lights" is detected and bounced back as
  one-action-at-a-time. Safe, but a real assistant must queue both.
- **Intent accuracy flatters the parser.** Intent was right even on
  the failing cases; status and slot accuracy are where the real
  errors live. Reporting only intent would have hidden them.

## Honest limits

- **No speech recognition, no speech synthesis.** A production
  version needs a local recogniser (and a synthesiser) behind the
  same interfaces; word error rate, accents, and background speech
  are entirely unmeasured here.
- Tone classification is pitch matching on synthetic tones. Real
  speech is broadband, non-stationary, and speaker-dependent;
  spectral purity gating would reject most of it.
- VAD is energy-only: a door slam or TV speech at similar energy
  would pass as "voice activity". No wake-word, no speaker ID.
- The parser is rules over English keywords: no paraphrase depth,
  no other languages, no coreference beyond refusing ambiguity.
- All actions are simulated in memory. Lights, music, search,
  unlock, and send touch no real device, account, or network.
- Latency is not measured end to end because there is no live
  microphone loop; the FFT/feature step itself is milliseconds on
  these clip sizes.

## Interview angle

- *Where does speech recognition fit, and what did you build
  without it?* Everything either side: audio front-end (VAD,
  features) and the dialogue/action layer, with the recogniser as
  a replaceable middle — each side measured separately.
- *How do you stop a voice assistant doing something destructive on
  a mishearing?* Risky intents require explicit confirmation,
  ambiguous references clarify instead of guessing, and unknown
  commands execute nothing.
- *What is your VAD false-accept / false-reject trade-off?*
  Measured: 0/10 silence false positives, but 5/5 quiet bursts
  missed at the current threshold. The knob and its cost are both
  in the metrics.
- *What breaks first with real speech?* The tone classifier
  immediately (it would reject speech as unknown), then idioms and
  paraphrases in the parser, then compound commands.
