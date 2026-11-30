# SignAR

SignAR is a browser-based Filipino Sign Language recognition system. Its vocabulary can include fingerspelling, word signs, whole phrase signs, static signs, and dynamic signs. Camera frames and landmarks are processed locally. The decoder displays labels emitted by a compatible model.

The app is an installable browser experience, not a native Android or iOS application. Accepted labels and configured meanings appear in a two-dimensional card over the camera preview. The current interface does not spatially anchor 3D content. Recognition practice, an FSL fingerspelling alphabet chart, transcript editing, optional speech output, and shared feedback are available. Feedback is stored in Cloudflare D1 and visible to all app users; do not submit personal or sensitive information. Structured lesson mode is not part of this release. Text output is assembled from model-supported labels and is not open-ended FSL translation.

## Current model status

The installed model uses 10 frames of 68 hand-v3 values and recognizes the existing fingerspelling vocabulary. Live tracking and collection use MediaPipe HandLandmarker to follow up to two hands; face detection and body pose tracking are disabled to reduce camera workload. New training records keep the compatible 422-value holistic-v4 frame layout, with face and body slots empty. The interpreter selects features from the version declared by the model, so the installed weights keep working while a compatible candidate is collected, trained, evaluated, and transferred.

The installed weights were evaluated on 992 sample windows: 969 imported-video samples and 23 camera samples. Every label has five-signer coverage; all camera samples are NO SIGN, so live-camera recognition of the letters is unverified. The five signer-held-out folds average 97.85% accuracy. NO SIGN recall is 99.06%, the NO SIGN false-accept rate is 0.47%, and NO SIGN is 21.37% of the dataset. See `model/evaluation.json` for the report. The SignAR standard validation profile requires 90% mean accuracy, 80% recall for every sign label, at most 10% NO SIGN false accepts, at least 90% on stress checks, five signers per label, and at least 10 NO SIGN samples (1% to 25% share). Live-camera samples are optional. These figures describe the installed hand-v3 model and do not validate newly trained candidates or performance on new camera sessions.

## Decoder pipeline

- `src/core/fsl-pipeline.js` retains the 422-value holistic-v4 compatibility layout: 71 values per hand, 33 body landmarks, 48 face points, and four cue-presence flags. New hand-only tracking fills hand values and leaves face/body regions empty; missing regions use explicit sentinel values.
- `src/tracker/mediapipe-tracker.js` uses pinned MediaPipe Tasks Vision HandLandmarker in VIDEO mode, configured for two hands. It tries the GPU delegate and falls back to CPU. Face detection and body pose tracking are disabled.
- `src/interpreter/app.js` keeps a rolling three-second compatible feature window (two seconds for the legacy hand-v3 model), resamples it to the model's expected frames, and benchmarks WebGPU, WebGL, WebAssembly, and CPU on the loaded decoder to select the fastest working backend. Inference is eligible on each incoming 15 fps feature update. The streaming segmenter closes a sign at a stable class change or after a 450 ms pause, including repeated labels after a pause. Label metadata supplies display text and static/dynamic names.
- `src/interpreter/stream-segmenter.js` commits class boundaries into the live transcript. It segments recognized units; it does not translate untrained signs or infer FSL grammar.
- The interpreter reads both holistic-v4-compatible and hand-v3 model contracts. New labels become recognized after a matching candidate is trained, validated, and transferred.
- `?debug=1` enables hand-slot, source, and stage timing telemetry. The export control keeps at most 100 recent live windows for offline replay; this cap is unrelated to training sample requirements.

## Collect and train

The private collector and trainer are in `../SignAR_FSL_Training_Tools_Video_Import_v5/`. Labels can be fingerspelling letters, words, whole phrase signs, or background, with static/dynamic movement and optional display text. Dynamic examples preserve their full movement in ordered 30-frame windows. Samples may come from live hand-only tracking or reviewed imported media; live-camera sample counts are optional and do not affect eligibility. For NO SIGN, collect varied neutral posture and non-sign movement; frames without detected hand landmarks are stored with missing-region flags.

The standard validation profile requires five signers covering each label and at least 10 NO SIGN examples (1% to 25% of the dataset); live-camera samples are optional. `training/train_hand_model.py` learns from ordered compatible feature sequences, calibrates temperature on a held-out signer, runs leave-one-signer-out evaluation, and reports per-class recall, confusion matrix, calibration error, NO SIGN false-accept rate, stress results, and optional camera coverage.

Start the local studio with `start_training_studio.bat`, collect and export the dataset, then use **Train candidate**. The trainer is invoked through `train.ps1`; it writes artifacts only to the private toolkit `trained-model/` folder. Review the evaluation and confirm sign forms before transferring a candidate into `model/`.

Raw videos and signer data should stay in private local storage. The public decoder contains no collector, trainer, simulation, or sample-prediction mode.

## Shared feedback API

Feedback sync uses a Cloudflare Worker and D1. See [`feedback-api/README.md`](./feedback-api/README.md) to create the database, set the GitHub Pages origin, deploy the Worker with Wrangler, and configure its URL in `src/ui/feedback-config.js`. Every visitor can read and submit shared feedback; the Worker intentionally has no anonymous edit or delete endpoint.

## Run locally

Serve this folder over HTTPS or localhost, for example:

```sh
npx serve . -l 8123
```

Open the served page, allow camera access, and select **Start camera**. Use `npm run format:check` to check formatting.
