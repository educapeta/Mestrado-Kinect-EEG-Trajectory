# Texto público do projeto — versão atualizada (02/12/2026)

Texto público: sem dados de participantes, nomes de sessões ou figuras.

## Versão curta (perfil / LinkedIn / GitHub bio)

**In focus: EEG → 3D hand pose for a bionic hand (Master's project)**

I am decoding continuous 3D hand pose (position, orientation and aperture) from
EEG. Motor execution (ME) provides the kinematic labels from multi-view cameras;
motor imagery (MI) is the transfer target. The project is currently in the
acquisition and validation phase — no validated online closed-loop result is
claimed yet.

What is actually in place:

- **Protocol 2.2-pose-4x4x4x2:** 14 s trials (ME 4 s + neutral 4 s pause + MI
  4 s + 2 s post-MI), 4 classes (bottle/ball × left/right), 100 trials/session,
  2 sessions per participant.
- **Raw acquisition:** g.Nautilus 32-channel system (nominal 500 Hz), Kinect v2
  RGB/depth, two auxiliary webcams at ~30 fps, and ESP32 + MPU6050 inertial
  units. Events carry EEG sample indices and monotonic timestamps; clock/sample-
  rate integrity is under investigation.
- **Offline hand ground truth:** multi-view MediaPipe Hands + triangulation;
  stereo calibration RMS on the auxiliary pair is below 1.5 px, with end-to-end
  reprojection and hand identity still being validated.
- **Target architecture:** E2T is the primary reference for EEG → trajectory and
  ME → MI transfer; SAND inspires the full-trajectory and final-pose formulation.
  Neither is implemented/validated in the current protocol yet.
- **Baseline:** FBCSP+LDA left/right classification on the pilot was at chance
  after correcting the effective sample rate. Negative results are recorded, not
  hidden.
- **Legacy:** early SAND/Kalman/priming and online-overlay code exists, but it is
  not part of the current validated pipeline.

## Versão completa (README / portfolio)

# 🧠 EEG → 3D hand pose for a bionic hand

Master's project at PPGNeuro/UFSC. The goal is to decode continuous 3D hand pose
— position, orientation and aperture — from EEG, using motor execution (ME) as
the labeled source and motor imagery (MI) as the transfer target.

## Current status (December 2026)

This is an acquisition-and-validation project, not a finished online BCI. The
current protocol, raw acquisition path and offline pose pipeline are being
validated before any ME→MI or online claim.

## Protocol

- 2.2-pose-4x4x4x2.
- 14 s trials: ME 4 s + neutral pause 4 s + MI 4 s + post-MI pause 2 s.
- 4 classes: bottle/ball × left/right hand (markers 811–814).
- 100 trials per session (4 blocks of 25); 2 sessions per participant.
- Between-block pause is experimenter-controlled.

## Acquisition

- g.Nautilus 32-channel EEG (nominal 500 Hz) with event markers carrying the EEG
  sample index and monotonic time.
- Kinect v2 RGB + depth; two auxiliary webcams recorded at ~30 fps.
- Two ESP32 + MPU6050 inertial units (glove firmware) with versioned firmware.
- Raw videos are stored outside the Git repository; data and videos are not
  duplicated.
- Sample-rate/clock consistency is an active issue: the last raw session implied
  ~116 Hz effective, despite a 500 Hz metadata label. This must be fixed before
  spectral/decoding results are trusted.

## Offline hand ground truth

- MediaPipe Hands in multiple views, triangulation and reprojection QC.
- Stereo calibration RMS on the auxiliary pair: ~1.1–1.3 px.
- Cue-hand 3D coverage in the pilot: ~96% of the ME; end-to-end reprojection and
  geometric hand identity are still under validation.
- The online Kinect overlay is for acquisition/visual QC only; it is not the
  pose ground truth.

## Target model

- **E2T (primary reference):** EEG → hand trajectory, including velocity
  decoding and ME → MI transfer.
- **SAND (incorporated idea):** full-trajectory reconstruction and final-pose
  formulation.
- No SAND-Pose/E2T model is implemented and validated on the current protocol
  yet. Legacy `sand_traj_*` code is a prototype, not a result.

## Baselines and negative results

- FBCSP+LDA left/right on the pilot: chance level after correcting for the
  effective sampling rate.
- Cross-dataset transfer and several regression baselines were also negative and
  are kept in the record.
- These are preliminary, single-session results; they are not evidence that MI
  decoding is impossible.

## Online system

Not validated. Early code for asynchronous SAND inference, Kalman fusion and
video overlay exists, but it is legacy/prototype and is not part of the current
protocol. Do not present it as a working online BCI.

## Engineering

- Hardware-free tests and synthetic-session checks exist.
- Raw acquisition runs in a subprocess; video FPS and camera ordering were fixed.
- Repository hygiene: data in `data/`, outputs in `outputs/`, videos on an
  external disk; no raw data in Git.
