# Polish later

## Players / identity
- [ ] Bystander takes a player id for ~3 s before rejection (bad for live). At assignment time, prefer tracks inside the court lines over edge tracks.
- [ ] Stride-6 (live at ~5 fps) "released" re-associations at FinalF 630, 2490, 2796, 2952 jump 2.5–6 m. Check in overlay; tighten if the cloud GPU can't keep ~15 fps.
- [ ] Hand-label 2–3 min of player identities in CVAT (with partner crossings) to measure IDF1 / ID switches properly.
- [ ] Fine-tune YOLO players on PadelTracker100 boxes (proposal promise; also fixes loose boxes → better AP@0.5).
- [ ] Re-run the 0–15000 identity run end to end (data/run/finalf_0_15000_s3_identity has stale labels from before the near/far colour templates).

## Pose
- [ ] Eval PCK on body joints only + per-joint wrist/elbow, near vs far (--body-only). Decide YOLO-Pose vs ViTPose for near players.

## Speed (for live)
- [ ] Run pose only around ball–player contact.
- [ ] FP16 / TensorRT export; measure on T4.
- [ ] Re-benchmark the full pipeline (with ball) on GPU.
