import yaml

from pipeline.config import CONFIG_DIR
from pipeline.data.splits import GAP_FRAMES, all_splits, cross_match_split, time_block_split


def test_time_blocks_ordered_with_gaps() -> None:
    blocks = time_block_split(0, 20_099)
    train, val, test = blocks["train"], blocks["val"], blocks["test"]
    assert train[0] == 0 and test[1] == 20_099
    assert val[0] - train[1] - 1 == GAP_FRAMES
    assert test[0] - val[1] - 1 == GAP_FRAMES
    sizes = {name: end - start + 1 for name, (start, end) in blocks.items()}
    total = sum(sizes.values())
    assert abs(sizes["train"] / total - 0.70) < 0.01
    assert abs(sizes["val"] / total - 0.15) < 0.01
    assert abs(sizes["test"] / total - 0.15) < 0.01


def test_cross_match_never_mixes_matches() -> None:
    split = cross_match_split("FinalF_1", "FinalM_1")
    assert set(split["train"]) == set(split["val"]) == {"FinalF_1"}
    assert set(split["test"]) == {"FinalM_1"}
    assert split["val"]["FinalF_1"][0] - split["train"]["FinalF_1"][1] - 1 == GAP_FRAMES


def test_committed_splits_file_is_up_to_date() -> None:
    committed = yaml.safe_load((CONFIG_DIR / "splits.yaml").read_text(encoding="utf-8"))
    assert committed == all_splits()


def test_train_extra_after_test_with_gap() -> None:
    splits = all_splits()
    for match, last_ball in (("FinalF_1", 45_933), ("FinalM_1", 21_472)):
        blocks = splits["time_block"][match]
        assert blocks["train_extra"] == [blocks["test"][1] + 1 + GAP_FRAMES, last_ball]
    cross = splits["cross_match"]["FinalF_1_to_FinalM_1"]
    assert set(cross["train_extra"]) == {"FinalF_1"}  # never the test match
