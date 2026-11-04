# PadelTracker100 dataset notes

What is in the dataset, how its labels are structured, and how they map to our [data contract](data_contract.md). Findings come from inspecting the files directly (streamed, without loading the large JSONs fully) on 2026-11-04.

Source: PadelTracker100, Zenodo, doi:10.5281/zenodo.14653705. The dataset lives outside the repo; its location is `dataset_root` in `configs/paths.yaml` (override it in `configs/paths.local.yaml`).

## Summary

- Two matches: the 2022 Barcelona women's final (`FinalF_1`) and men's final (`FinalM_1`), 30 fps, 1920×1080.
- **Ball:** a bbox per frame where the ball is labelled. No visibility flag: a missing annotation means no ball.
- **Pose:** a bbox and 17 COCO keypoints per person per frame, **without player IDs**.
- **Shots:** per-frame shot class labels, **without player IDs or hit frames**, only for the first 20,100 frames (about 11 min) of each match.
- **Not in the dataset:** rallies, rally outcomes, court corners or court coordinates.
- The labels use frame numbers from `file_name` (`frame_000123.PNG` = video frame 123). **Never use `image_id` as the frame number:** it is off by one, and off by 64 after a gap in FinalM.

## Files

| File | Size | Content |
|---|---|---|
| `2022_BCN_FinalF_1.mp4` | 2,766 MB | Women's final |
| `2022_BCN_FinalM_1.mp4` | 4,073 MB | Men's final |
| `2022_BCN_FinalF_1_sample.mp4` | 29 MB | First 407 frames of FinalF_1 |
| `labels/2022_BCN_FinalF_1_ball.json` | 12.3 MB | Ball, COCO detection format |
| `labels/2022_BCN_FinalM_1_ball.json` | 10.1 MB | Ball, COCO detection format |
| `labels/2022_BCN_FinalF_1_pose.json` | 106.6 MB | Players, COCO keypoint format |
| `labels/2022_BCN_FinalM_1_pose.json` | 124.9 MB | Players, COCO keypoint format |
| `labels/2022_BCN_FinalF_1_shots.csv` | 0.46 MB | Shot class per frame |
| `labels/2022_BCN_FinalM_1_shots.csv` | 0.45 MB | Shot class per frame |

The pose JSONs need over 1 GB of RAM to load with `json.load`. Stream them with `ijson` (about 40–50 s per file).

## Videos

Read with cv2 (`CAP_PROP_*`). The frame counts match the label files exactly.

| Video | fps | Resolution | Codec | Frames | Duration |
|---|---|---|---|---|---|
| FinalF_1 | 30 | 1920×1080 | h264 | 45,934 | 1,531 s (25:31) |
| FinalM_1 | 30 | 1920×1080 | h264 | 53,953 | 1,798 s (29:58) |
| FinalF_1_sample | 30 | 1920×1080 | h264 | 407 | 13.6 s |

**The sample clip is frames 0–406 of FinalF_1, with no offset.** Each sample frame best matches the same frame number in the full video (mean pixel difference 0.15–0.32, only re-encoding noise; the FinalM video gives 8.2). There is no separate label file for it: its labels are the FinalF_1 labels for frames 0–406. That makes it a good basis for the tiny test clip in `tests/data/`.

## Frame numbering

- Every label refers to a frame through `file_name` (JSON `images[].file_name`, CSV `file_name`): `frame_NNNNNN.PNG`, where `NNNNNN` is the 0-based video frame number.
- In the JSONs, annotations point to `images[].id`, and **`id` is not the frame number**:
  - FinalF: `id = frame + 1` for all frames.
  - FinalM: `id = frame + 1` for frames 0–324, then `id = frame − 64`. **Frames 325–389 (65 frames) are missing** from every FinalM label file (ball, pose, shots).
- Always map `image_id → file_name → frame number`.

## Ball (`*_ball.json`)

COCO detection format. Top-level keys: `licenses`, `info`, `categories`, `images`, `annotations`.

- **Categories:** 9 are listed (Ball, Wall, shot-event, serve-event, smash-event, forehand-event, backhand-event, other-shot-event, drop-shot-event). **Only category 1 (Ball) is used.** There are no wall or shot-event annotations.
- **Images:** one per frame: `{"id": 1, "width": 1920, "height": 1080, "file_name": "frame_000000.PNG", ...}`. FinalF: 45,934. FinalM: 53,888 (65 missing).
- **Annotations:** one per labelled ball. `bbox` is COCO `[x, y, w, h]` in pixels, about 8×8 px. `attributes.occluded` is always `false`, so there is **no visibility or occlusion information**. `segmentation` is empty and `iscrowd` is 0.

| | FinalF | FinalM |
|---|---|---|
| Ball annotations | 37,905 | 19,386 |
| Frames with a ball | 37,904 of 45,934 (83%) | 19,320 |
| Frame range with labels | 0–45,933 | 12–21,472 only |
| Frames with 2+ balls | 1 | 61 (56 with 2, 5 with 3) |

Example annotations (FinalF, then FinalM):

```json
{"id": 1, "image_id": 1, "category_id": 1, "segmentation": [], "area": 61.13, "bbox": [864.45, 338.02, 7.98, 7.66], "iscrowd": 0, "attributes": {"occluded": false, "rotation": 0.0}}
{"id": 2, "image_id": 2, "category_id": 1, "segmentation": [], "area": 66.17, "bbox": [867.7, 354.29, 8.24, 8.03], "iscrowd": 0, "attributes": {"occluded": false, "rotation": 0.0}}
{"id": 1, "image_id": 13, "category_id": 1, "segmentation": [], "area": 84.0, "bbox": [1074.65, 674.52, 9.15, 9.18], "iscrowd": 0, "attributes": {"occluded": false, "rotation": 0.0}}
```

- **Missing ball:** inside a labelled range, a frame without an annotation means the ball isn't visible. FinalM has **no ball labels after frame 21,472**: those frames are unlabelled, not "ball not visible".
- **Extra balls:** frames with 2–3 balls are probably spare balls on the ground or in a player's hand. We need a rule for which one is the ball in play.

## Pose (`*_pose.json`)

COCO keypoint format. Same top-level keys as the ball files.

- **Categories:** FinalF lists `person` (id 1) and an unused `human` (id 19). FinalM lists only `person`. All annotations use category 1.
- **Annotations:** one per person per frame:
  - `bbox` is COCO `[x, y, w, h]` in pixels;
  - `keypoints` is a flat list of 51 numbers (17 × `x, y, v`);
  - `num_keypoints` is the number of keypoints with `v = 2`;
  - `attributes` holds `occluded` (always false) and `keyframe` (always false).
- **Annotation order:** grouped by ascending `image_id`.

Example annotations (FinalF; keypoints shortened):

```json
{"id": 1, "image_id": 1, "category_id": 1, "bbox": [793.57, 248.02, 46.63, 108.1], "area": 5040.7, "iscrowd": 0, "attributes": {"occluded": false, "keyframe": false}, "keypoints": [823.8, 257.87, 2, 823.95, 254.33, 2, ...], "num_keypoints": 17}
{"id": 2, "image_id": 1, "category_id": 1, "bbox": [1156.16, 322.1, 66.55, 108.29], "area": 7206.7, "iscrowd": 0, "attributes": {"occluded": false, "keyframe": false}, "keypoints": [1199.26, 325.24, 2, 1201.33, 322.1, 2, ...], "num_keypoints": 17}
```

| | FinalF | FinalM |
|---|---|---|
| Person annotations | 183,744 | 215,173 |
| Frames with 4 people | 45,908 | 53,509 |
| Frames with 2 / 3 / 5 people | 0 / 9 / 17 | 8 / 367 / 4 |
| Keypoints with `v = 0` | 71,273 (2.3%) | 95,928 (2.6%) |

### Answers

- **Player bounding boxes:** yes, in pose.json (`bbox`, xywh). There is no separate player file.
- **Player IDs: none.** There is no track, person or instance ID. The order of annotations within a frame is not stable either: it keeps the same people in the same order in only 5% (FinalF) and 11% (FinalM) of consecutive 4-person frames, and it is not sorted by x or y. Stable IDs 1–4 must be created by us, for example by matching bbox centres frame to frame and then using court side.
- **Extra people:** 5-person frames include someone who isn't a player, e.g. a box at the image edge (`[1818, 290, 80, 83]`). They have to be filtered out, for example by keeping only people inside the court.
- **Keypoint format: COCO-17**, in the standard order (nose, left_eye, right_eye, …, right_ankle). The visibility `v` is only ever 0 or 2. **Keypoints with `v = 0` still have coordinates**, which look like annotator guesses, not `0, 0`.
- **FinalM keypoint names are wrong:** the FinalM `categories` list swaps several left/right names (e.g. `right_eye` at index 1), but the data itself is in standard COCO order. I checked how often index 5 is left of index 6, and likewise for the other left/right pairs:

| Index pair | FinalF near | FinalM near | FinalF far | FinalM far |
|---|---|---|---|---|
| Eyes (1, 2) | 60% | 58% | 2% | 5% |
| Shoulders (5, 6) | 80% | 80% | 8% | 12% |
| Hips (11, 12) | 81% | 79% | 8% | 11% |

  Near-side players have their backs to the camera and far-side players face it, so COCO order gives "mostly left" near and "mostly right" far. Both files match. **Ignore FinalM's names and use `schemas.COCO_KEYPOINTS`.**

## Shots (`*_shots.csv`)

Semicolon-separated, one row per frame, header `file_name;has_shot;category`:

```
frame_000000.PNG;1;Serve
frame_000021.PNG;1;Serve
frame_000022.PNG;0;0
```

- `has_shot` is 1 while a shot is happening and 0 otherwise. `category` is the shot class, or `0` when `has_shot` is 0. The two always agree.
- **Only frames 0–20,099 are labelled** in both matches, about 11 of the 25–30 minutes. FinalM also misses frames 325–389, giving 20,035 rows.
- **No player column and no hit frame.** A shot is a run of consecutive frames with the same class, typically 11–15 frames. The contact frame and the hitter are not labelled.

Shots, counted as runs of consecutive same-class frames:

| Class | FinalF | FinalM | Total |
|---|---|---|---|
| Forehand | 152 | 141 | 293 |
| Backhand | 124 | 158 | 282 |
| Smash | 116 | 100 | 216 |
| Serve | 34 | 39 | 73 |
| Other | 34 | 34 | 68 |
| Dropshot | 2 | 3 | 5 |
| **All** | **462** | **475** | **937** |

- The run-based count can merge two back-to-back shots of the same class, so counts may be slightly low. Different-class shots touch with no gap 22 times (FinalF) and 9 times (FinalM).
- Some runs are only 1 frame long.
- **Dropshot has only 5 examples in total.** That is too few to train a class; consider merging it into `other` or reporting it separately.

## Mapping to our data contract

| Our file | Source | Status | What to do |
|---|---|---|---|
| Header (`video`) | Video file | Direct | fps, width, height and n_frames from cv2. |
| `players.json` | pose.json `bbox` | **Convert** | xywh → xyxy. Drop non-players (5-person frames). **Create `player_id` 1–4 ourselves** (tracking + court side). `side` from the bbox foot point (needs the homography). `conf = 1.0` for ground truth. |
| `ball.json` | ball.json `bbox` | **Convert** | Centre = `x + w/2, y + h/2`. A frame with an annotation becomes `visible: true, conf: 1.0, interpolated: false`. A frame without one becomes `visible: false`, with `x, y, conf = null`. Pick one ball when there are 2–3. FinalM after frame 21,472: unlabelled, so leave it out of ball training and evaluation. |
| `pose.json` | pose.json `keypoints` | **Convert** | Flat 51 → 17 × `[x, y, conf]`. `v = 2` → `[x, y, 1.0]`. `v = 0` → `null` (drop the guessed coordinates). Order is already COCO-17. `player_id` must come from the same matching as players.json. |
| `court_coords.json` | — | **Not in dataset** | Click the 4 court corners once per match (fixed camera) and compute the homography. No ground-truth court positions, so this stage can't be evaluated numerically. |
| `shots.json` | shots.csv | **Convert** | `shot_type`: lowercase the class (`Serve` → `serve`, …); all six classes match ours. `start_frame` and `end_frame` come from each run. **`hit_frame` and `player_id` are not labelled:** derive them, e.g. hit frame = the ball's direction change inside the run, and player = the person nearest the ball at that frame. Only frames 0–20,099. |
| `rallies.json` | — | **Not in dataset** | Can be approximated, since each `Serve` run starts a rally (34 + 39 serves). `end_frame`, `end_reason` and `winning_side` are not labelled. |
| `report.json` | — | **Not in dataset** | Our own output; there is nothing to evaluate it against. |

## Implications for training and evaluation

- **Fully labelled range:** only frames 0–20,099 of each match have ball, pose and shot labels together. Use that range for anything that needs all three.
- **Splits:** there are only two matches, so splitting by match means training on one and testing on the other. That also tests generalisation from the women's to the men's final, and vice versa. Splitting by rally inside a match is the other option allowed by our rules. Either way, never split by random frame: consecutive frames are nearly identical.
- **Player IDs** are the main labelling gap. Ground-truth players.json and pose.json for training and evaluation both depend on assigning IDs ourselves.
- **Shot classes are imbalanced:** forehand, backhand and smash dominate, serve and other are small, and dropshot is almost empty.

## Converting to our format

`pipeline/data/padeltracker.py` implements the conversions above. Its docstring has the exact rules: how extra people are dropped, provisional player IDs, the ball choice when there are 2–3 balls, and how hitters are derived. Run it with:

```
python scripts/convert_gt.py --match FinalF_1 --start 0 --end 406 --out data/gt/sample
python scripts/draw_overlay.py --video <video> --gt data/gt/sample --out data/gt/sample/overlay.mp4
```

Output goes to `data/`, which is gitignored. Train/val/test frame ranges are in `configs/splits.yaml`, generated by `python -m pipeline.data.splits`. `tests/data/` holds a 5-second clip with trimmed labels (frames 0–149 of FinalF_1), built by `scripts/make_test_data.py`.
