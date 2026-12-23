import pytest

from spleenseg.splits import assert_no_leakage, load_split, make_split, save_split

IDS = [f"spleen_{i}" for i in range(41)]


def test_sizes_and_partition():
    split = make_split(IDS, seed=42, n_val=6, n_test=6)
    assert (len(split["train"]), len(split["val"]), len(split["test"])) == (29, 6, 6)
    assert sorted(split["train"] + split["val"] + split["test"]) == sorted(IDS)


def test_splits_are_disjoint():
    split = make_split(IDS, seed=1)
    train, val, test = map(set, (split["train"], split["val"], split["test"]))
    assert not (train & val) and not (train & test) and not (val & test)


def test_seed_controls_split():
    assert make_split(IDS, 7) == make_split(list(reversed(IDS)), 7)
    assert make_split(IDS, 7)["test"] != make_split(IDS, 8)["test"]


def test_roundtrip(tmp_path):
    split = make_split(IDS, 3)
    save_split(split, tmp_path / "splits.json")
    assert load_split(tmp_path / "splits.json") == split


def test_leakage_is_detected(tmp_path):
    split = make_split(IDS, 3)
    leaky = dict(split, val=split["val"][:-1] + [split["train"][0]])
    with pytest.raises(ValueError):
        assert_no_leakage(leaky)
    with pytest.raises(ValueError):
        save_split(leaky, tmp_path / "bad.json")


def test_duplicates_are_detected():
    split = make_split(IDS, 3)
    with pytest.raises(ValueError):
        assert_no_leakage(dict(split, test=split["test"] + split["test"][:1]))


def test_too_small_dataset_is_rejected():
    with pytest.raises(ValueError):
        make_split(IDS[:10], 0, n_val=5, n_test=5)
