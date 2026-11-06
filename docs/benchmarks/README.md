# Benchmarks

Speed of the players → pose → court pipeline, measured with `scripts/bench_gpu.py`. Each JSON file here is that script's raw output.

| File | Device | Clip | Frames |
|---|---|---|---|
| `2026-11-06_t4.json` | Tesla T4 (Kaggle) | `2022_BCN_FinalF_1_sample.mp4` | 0–406 |
| `2026-11-05_cpu_i5-1235u.json` | Intel i5-1235U laptop CPU | `tests/data/sample_5s.mp4` (first 150 frames of the same sample) | 0–60 |

Both runs use the default settings: yolo11n at 1280 px for players and yolo11n-pose at 320 px on player crops.

## CPU vs T4

Stage times are ms per processed frame after the first (warm-up) frame. "fps" is processed frames per second for the whole pipeline, including reading the video.

| Device | Stride | Batch | players | pose | court | reading | fps | Peak GPU |
|---|---|---|---|---|---|---|---|---|
| T4 | 1 | 1 | 19.6 | 17.2 | 0.1 | 3.5 | 25.2 | 107 MB |
| T4 | 1 | 8 | 18.6 | 11.2 | 0.0 | 3.7 | 29.9 | 601 MB |
| T4 | 2 | 1 | 20.1 | 17.2 | 0.1 | 2.9 | 24.9 | 107 MB |
| T4 | 2 | 8 | 19.1 | 11.5 | 0.0 | 6.6 | 26.9 | 601 MB |
| T4 | 3 | 1 | 21.4 | 17.3 | 0.1 | 3.5 | 23.9 | 107 MB |
| T4 | 3 | 8 | 19.2 | 11.5 | 0.0 | 9.3 | 25.0 | 601 MB |
| CPU | 1 | 1 | 182.0 | 85.5 | 0.1 | 9.3 | 3.6 | – |
| CPU | 1 | 8 | 195.0 | 92.2 | 0.1 | 9.6 | 3.4 | – |
| CPU | 2 | 1 | 178.0 | 82.7 | 0.1 | 11.9 | 3.7 | – |
| CPU | 2 | 8 | 200.7 | 93.4 | 0.1 | 12.5 | 3.3 | – |
| CPU | 3 | 1 | 175.9 | 81.0 | 0.1 | 14.5 | 3.7 | – |
| CPU | 3 | 8 | 200.1 | 90.4 | 0.1 | 15.3 | 3.3 | – |

- **The T4 is about 7× faster than the CPU** at batch 1 (25 vs 3.6 fps), mostly in player detection: 20 ms vs 180 ms.
- **Batch 8 mainly helps pose on the T4** (17 → 11 ms), and the player stage barely changes. On the CPU, batching is slower. Batch 8 raises peak GPU memory from about 110 MB to about 600 MB, well within a T4's 16 GB.
- **Processed fps hardly depends on the stride,** since each processed frame costs the same. A stride of N gets through the video N times faster. Reading gets a little slower per processed frame at higher strides because skipped frames still have to be demuxed.

## Full-match time estimates

Time to run players + pose + court over a whole match: frames ÷ stride ÷ fps from the table. The matches have 45,934 frames (FinalF_1, 25:31) and 53,953 frames (FinalM_1, 29:58), both at 30 fps. "Speed" is video time processed per second of wall time; 1.0× is real time.

| Device | Stride | Batch | Speed | FinalF_1 | FinalM_1 |
|---|---|---|---|---|---|
| T4 | 1 | 1 | 0.84× | 30 min | 36 min |
| T4 | 1 | 8 | 1.00× | 26 min | 30 min |
| T4 | 2 | 1 | 1.66× | 15 min | 18 min |
| T4 | 2 | 8 | 1.79× | 14 min | 17 min |
| T4 | 3 | 1 | 2.39× | 11 min | 13 min |
| T4 | 3 | 8 | 2.50× | 10 min | 12 min |
| CPU | 1 | 1 | 0.12× | 3.5 h | 4.1 h |
| CPU | 2 | 1 | 0.25× | 1.7 h | 2.0 h |
| CPU | 3 | 1 | 0.37× | 1.1 h | 1.3 h |

These estimates assume the speed measured on the short clips holds for the whole match. They leave out model loading (about 9 s on the T4) and rendering the overlay and court videos, which isn't part of this benchmark. The CPU run used only 60 frames, so its numbers are rougher than the T4's.

The tracker's ID rules are time-based, so strides 1, 2 and 6 find the same scene cuts on FinalF frames 0–3000 (see the `fix/time-based-tracking` PR). Stride 2 is a reasonable default for offline analysis; batch 1 is the frame-by-frame path used live.

## Re-running

```bash
python scripts/bench_gpu.py --video <video> --court <corners.yaml> --device cuda --strides 1,2,3 --batch 1,8
```

By default the whole video is processed (`--end` is the last frame). Copy `bench_results.json` here as `<date>_<device>.json` and add a row above.
