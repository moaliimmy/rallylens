# Data contract

Every pipeline stage writes one JSON file into the output directory. The next stage reads it. The pydantic models in `pipeline/schemas.py` are the source of truth: stages read and write only through them (`Model.load(path)`, `model.save(path)`), and the FastAPI backend reuses them. If you change this document, change the models in the same commit.

## Conventions

- **Header.** Every file starts with `schema_version` and `video`.
- **Units.** All coordinates are image pixels (origin top-left, x right, y down), except in `court_coords.json`, which uses metres.
- **Missing values are `null`, never `0`.** A `0` always means a real zero. Nullable keys are still always present.
- **Frames.** Frame numbers are always absolute, 0-based video frame numbers, in every file. A file can cover part of a video: per-frame files have exactly one entry per frame from `video.start_frame` to `video.start_frame + n_frames - 1`, in order.
- **Not labelled is not empty.** A per-frame value of `null` (`players`, `poses`, ball `visible`, court `players`) means the frame has no labels or wasn't processed. An empty list or `visible: false` means it was looked at and nothing was there. Ground-truth files need this for frames the dataset doesn't label.
- **Players.** `player_id` (1–4) is a person's **identity** and says their team and role: **1 = team A drive, 2 = team A revés, 3 = team B drive, 4 = team B revés**. Team A is the team on the near side in the first segment (stretch between scene cuts) with enough frames; drive plays mostly on the right half from their own team's view, revés on the left. The same player keeps the same id for the whole video, even when partners cross or teams change ends. `side` (`near`/`far`) is fixed per player within a segment (players can't cross the net) and changes when teams change ends; it is never implied by the id. A player who is not found in a frame is left out of that frame's list. How ids are decided (team from kit colour, role from court position): `pipeline/players/identity.py`.
- **Ground-truth IDs are positional.** PadelTracker100 has no identities, so the GT converter (`pipeline/data/padeltracker.py`) assigns ids by court position (near-left 1, near-right 2, far-left 3, far-right 4). Those ids swap when partners cross and don't meet the definition above. Detection metrics against GT are fine, but **ID metrics (ID changes, identity accuracy) are only valid on hand-labelled identity segments.**
- **Confidence.** `conf` is always in `[0, 1]`.
- **No extra keys.** Unknown keys are rejected.
- **Cross-file checks.** `schemas.validate_match(out_dir)` checks the files in one output directory against each other (see the end of this document).

## Header (all files)

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | string | Contract version, currently `"1.3"` (1.2 added ball.json `events`, 1.3 the `wall` event type). |
| `video.path` | string | Path of the input video. |
| `video.fps` | float | Frames per second. |
| `video.width` | int | Frame width in pixels. |
| `video.height` | int | Frame height in pixels. |
| `video.start_frame` | int | First video frame the file covers (0 for a full video). |
| `video.n_frames` | int | Number of frames the file covers, from `start_frame`. |

## players.json

`frames`: one entry per frame.

| Field | Type | Meaning |
|---|---|---|
| `frame` | int | Frame index. |
| `players` | list \| null | Players detected in this frame (0–4 entries, unique `player_id`); `null` if the frame isn't labelled. |
| `players[].player_id` | int 1–4 | Player identity: 1/2 = team A drive/revés, 3/4 = team B drive/revés; the same for the whole video (positional in converted GT; see Conventions). |
| `players[].bbox` | [x1, y1, x2, y2] | Bounding box corners in pixels (top-left, bottom-right). |
| `players[].conf` | float | Detection confidence. |
| `players[].side` | `"near"` \| `"far"` | Half of the court the player is on in this frame, relative to the camera. |
| `players[].held` | bool | `true` if the tracker lost this player and this is their last known box, carried forward (at most `hold_s`, 1 s by default). Default `false`; always `false` in ground truth. |

## ball.json

`frames`: one entry per frame. `events`: hits and bounces found in the ball trajectory (see below).

| Field | Type | Meaning |
|---|---|---|
| `frame` | int | Frame index. |
| `x`, `y` | float \| null | Ball centre in pixels; `null` when there is no position. |
| `visible` | bool \| null | The ball was found in this frame; `null` if the frame isn't labelled. |
| `conf` | float \| null | Detector confidence; set only when `visible`. |
| `interpolated` | bool | `x`, `y` were filled in by the Kalman filter, not detected. |

The four valid states:

| State | `visible` | `interpolated` | `x`, `y` | `conf` |
|---|---|---|---|---|
| Detected | true | false | set | set |
| Filled in | false | true | set | null |
| Not found | false | false | null | null |
| Not labelled | null | false | null | null |

`events`: a list sorted by `frame` (empty for ground truth, which has no events). Found from the trajectory by `pipeline/ball/events.py` at every sharp change of direction or speed:

- `hit`: a player's wrist (pose) is close to the ball (within 1.2 × half the player's box height) and the ball turns or speeds up. Hits follow the rules of padel: they alternate between the near and far side (the ball crosses the net) and are at least 0.5 s apart; the alternation restarts after a scene cut or 2 s without the ball. The frame is the one with the ball closest to the hitter's wrist (contact).
- `bounce`: no hit, the ball's vertical image velocity turns upward (down → up, or a kink) at an impact, and its point projected through the homography is inside the court.
- `wall`: no hit or bounce, a clear impact with the projected point at or behind a wall (x = 0 / 10 m, y = 0 / 20 m): a rebound off the glass. Low confidence: from one camera, a back-glass rebound and the top of a lob look alike.

| Field | Type | Meaning |
|---|---|---|
| `frame` | int | Frame of the event (inside the file's frame range). |
| `type` | `"hit"` \| `"bounce"` \| `"wall"` | Racket contact, the ball bouncing on the floor, or off the glass. |
| `conf` | float | Confidence of the event. |
| `x`, `y` | float | Ball position at the event, in pixels. |

## pose.json

`frames`: one entry per frame.

| Field | Type | Meaning |
|---|---|---|
| `frame` | int | Frame index. |
| `poses` | list \| null | One entry per player with a pose this frame; `null` if the frame isn't labelled. |
| `poses[].player_id` | int 1–4 | Same identity as in `players.json`. |
| `poses[].keypoints` | list of 17 | COCO-17 keypoints, each `[x, y, conf]` in pixels, or `null` if not detected. |

Keypoint order (COCO-17, also `schemas.COCO_KEYPOINTS`): nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle.

## court_coords.json

Positions on the court, in **metres**. The court is 20 m long and 10 m wide. The camera is assumed to be behind the near baseline. Left and right are as seen in the video.

```
              far baseline
     (0,0) +----------------+ (10,0)        x: across the court, 0 → 10 m, left → right
           |    far side    |               y: along the court,  0 → 20 m, far → near
           |                |
           |================|  net, y = 10
           |                |
           |   near side    |
    (0,20) +----------------+ (10,20)
              near baseline
                 camera
```

The origin is the far-left corner. `y` grows towards the camera, the same direction as image `y`, so a top-down plot is oriented like the video.

| Field | Type | Meaning |
|---|---|---|
| `homography` | 3×3 floats | Matrix H that maps image pixels `[u, v, 1]` to court metres `[x, y, 1]` (up to scale). |
| `image_corners` | 4 × [x, y] | Clicked court corners in pixels, ordered far-left, far-right, near-right, near-left. They map to (0,0), (10,0), (10,20), (0,20). |
| `frames` | list | One entry per frame. |
| `frames[].frame` | int | Frame index. |
| `frames[].players` | list \| null | Foot positions of the players present this frame; `null` if the frame wasn't processed (e.g. skipped with `--stride`). |
| `frames[].players[].player_id` | int 1–4 | Player identity. |
| `frames[].players[].x`, `y` | float | Foot position in metres (bottom-centre of the bbox, projected through H). |
| `frames[].players[].held` | bool | Copied from players.json: a held (last known) position, not a new observation. |
| `frames[].ball` | {x, y} \| null | Ball position in metres; `null` when ball.json has no position. |

The ball's pixel position is projected onto the ground plane. While the ball is in the air this is only an approximation. Positions can fall slightly outside 0–10 × 0–20.

## shots.json

`shots`: a list of shot events (not per frame), with unique `shot_id`.

| Field | Type | Meaning |
|---|---|---|
| `shot_id` | int | Unique shot id. |
| `player_id` | int 1–4 \| null | Player who hit the shot; `null` if unknown. |
| `hit_frame` | int \| null | Frame of racket–ball contact; `null` if unknown. |
| `start_frame` | int | First frame of the stroke (`<= hit_frame` when that is set). |
| `end_frame` | int | Last frame of the stroke (`>= start_frame`, and `>= hit_frame` when set). |
| `shot_type` | string | One of `forehand`, `backhand`, `smash`, `serve`, `dropshot`, `other`. |
| `conf` | float | Classifier confidence for `shot_type` (1.0 for ground truth). |
| `original_label` | string \| null | Ground truth only: the dataset's own label, e.g. `"Dropshot"` for a shot stored as `other`; `null` for predictions. |

## rallies.json

`rallies`: a list of rallies, with unique `rally_id`.

| Field | Type | Meaning |
|---|---|---|
| `rally_id` | int | Unique rally id. |
| `start_frame` | int | First frame of the rally. |
| `end_frame` | int | Last frame of the rally (`>= start_frame`). |
| `server_id` | int 1–4 \| null | Player who served; `null` if unknown. |
| `shot_ids` | list of int | Shots in this rally, in order (ids from shots.json). |
| `end_reason` | string \| null | How the rally ended (values below); `null` if unknown. |
| `winning_side` | `"near"` \| `"far"` \| null | Side of the court that won the rally; `null` if unknown. |

`end_reason` values:

| Value | Meaning |
|---|---|
| `winner` | A legal shot the opponents could not reach or return. |
| `error` | A player missed or mishit the ball, in a way not covered by the values below. |
| `net` | The ball went into the net. |
| `out` | The ball went out, or hit a wall or fence before bouncing in the court. |
| `double_bounce` | The ball bounced twice on one side before being returned. |
| `fault` | The serve was a fault. |
| `other` | Any other ending, e.g. the ball hit a player. |

## report.json

| Field | Type | Meaning |
|---|---|---|
| `players` | list | Stats per player, unique `player_id`. |
| `players[].player_id` | int 1–4 | Player identity. |
| `players[].shot_counts` | {shot_type: int} | Number of shots of each type. |
| `players[].distance_m` | float \| null | Total distance covered in metres. |
| `players[].mean_position` | {x, y} \| null | Average court position in metres. |
| `players[].net_time_pct` | float 0–100 \| null | % of the player's court_coords frames within 3 m of the net (7 m ≤ y ≤ 13 m); `null` if the player has none. |
| `insights` | list | Tactical insights (target: 3–5). |
| `insights[].text` | string | One-sentence insight shown to the user. |
| `insights[].metric` | string | Name of the metric behind it, e.g. `"smash_rate"`. |
| `insights[].value` | float | Value of that metric. |
| `insights[].evidence_rally_ids` | list of int | Rallies that show the insight (ids from rallies.json). |

## Cross-file checks

`validate_match(out_dir)` in `pipeline/schemas.py` loads every stage file that exists in `out_dir`. Files that haven't been written yet are skipped. It raises `ValueError` listing every problem it finds, and otherwise returns the loaded files keyed by file name. It checks that:

- each file matches its model, which includes every `player_id` (and `server_id`) being 1–4;
- all files have the same `video` header;
- every `shot_ids` entry in rallies.json exists in shots.json. If rallies.json exists, shots.json must exist too;
- every `evidence_rally_ids` entry in report.json exists in rallies.json. If report.json exists, rallies.json must exist too.
