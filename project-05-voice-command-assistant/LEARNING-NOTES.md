# Learning notes — Voice Command Assistant

## The core lesson

A voice assistant is three systems wearing one name: an audio
front-end, a recogniser, and a dialogue/action layer. Building the
first and third with the middle explicitly missing taught more than
wiring a cloud speech API would have — every stage got its own
metric, and the boundary where a real recogniser would sit is now a
tested interface instead of a vague hope. It also forced honesty in
the naming: command *tones* and a confirmation *chime*, never
"speech" or "voice replies".

## Design choices and why

- **Synthetic tones as the audio proof.** Steady pitches with jitter,
  varied amplitude, noise, and position exercise WAV I/O, VAD,
  features, and classification with exact ground truth. The cost is
  stated everywhere: this proves plumbing, not speech handling.
- **Energy VAD with an adaptive threshold.** Noise floor from the
  20th-percentile frame RMS, threshold at max(0.020, 3.5× floor),
  200 ms gap merging, 60 ms minimum segment. Simple enough to debug
  frame by frame, and its failure mode (quiet bursts) is measurable.
- **FFT from scratch.** A radix-2 iterative FFT with a Hann window
  gives dominant frequency, spectral centroid, and purity. Writing
  it once removed any doubt about what the features mean; bin
  resolution at 2048 samples / 8 kHz is ~4 Hz, plenty for pitch
  classes 110 Hz apart.
- **Purity gate before pitch matching.** Nearest-pitch alone would
  happily label a chirp or noise burst as the closest command.
  Requiring spectral purity ≥ 0.25 plus pitch within 9% rejected
  all 6 unknown sounds — rejection is a feature, not an error.
- **Status as a first-class parse result.** Every transcript returns
  ok / clarification / confirmation_required / unknown alongside
  intent and slots. That one field is what makes the safety
  behaviour testable: risky and ambiguous inputs have a status that
  cannot execute.
- **Confirmation and slot follow-ups as explicit state.** Pending
  confirmation and pending slot are separate fields with separate
  completion paths, so "yes" after a delete request and "five
  minutes" after a timer question cannot be confused.
- **Simulated execution, always.** Lights, music, search, unlock,
  and send mutate in-memory state only. Even a confirmed unlock
  replies that it is simulated — the project can never be mistaken
  for a device controller.

## What the numbers taught

- VAD detection 0.8889 with mean IoU 0.9577: when the VAD fires, it
  localises well; the misses are entirely the quiet-burst class.
  One threshold controls both numbers, in opposite directions.
- Tone classification 1.0000 and unknown rejection 1.0000 are
  ceilings of synthetic audio. The useful datum is that rejection
  works at all — most toy classifiers never say "unknown".
- Intent accuracy 1.0000 hid the real errors; status 0.9333 and
  slots 0.9167 exposed them (idiom state, word clock time). Metric
  choice is an honesty choice.
- Dialogue 5/5 on scripted scenarios proves the state machine
  paths, not conversational robustness. Unscripted follow-ups
  ("actually make it ten") would break the pending-slot logic.

## What I would do next

1. Drop a local speech recogniser behind the transcript interface
   and re-measure intent/slot accuracy on recognised (errorful)
   transcripts — that is where the parser numbers will fall.
2. Replace the chime with local speech synthesis of the response
   text, and measure end-to-end latency.
3. VAD with a noise-adaptive hangover and a quiet-command test set
   recorded at several distances, to price the threshold properly.
4. Compound-command splitting into an action queue, each action
   still passing the confirmation gate independently.
5. Number-word clock times and a small idiom table, then fresh
   paraphrase cases written *after* the parser to avoid grading
   its own homework.
