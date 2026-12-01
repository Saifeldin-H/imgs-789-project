import pytest

from uncertainty_seg.data.split import SplitError, make_grouped_split, make_split, split_csv_text

IDS = [f"ISIC_{i:07d}" for i in range(2594)]


def _counts(a):
    return {p: sum(1 for v in a.values() if v == p) for p in ("train", "val", "test")}


def test_plain_split_sizes_union_and_repeat():
    a = make_split(list(reversed(IDS)))
    assert _counts(a) == {"train": 1500, "val": 547, "test": 547}
    assert set(a) == set(IDS)  # union = all IDs, and each ID has one partition (dict keys)
    assert split_csv_text(a) == split_csv_text(make_split(IDS))
    assert split_csv_text(a).startswith("image_id,partition\nISIC_0000000,")


def test_plain_split_follows_seed_42_permutation():
    import numpy as np
    perm = np.random.default_rng(42).permutation(2594)
    a = make_split(IDS)
    assert a[IDS[perm[0]]] == "train" and a[IDS[perm[1499]]] == "train"
    assert a[IDS[perm[1500]]] == "val" and a[IDS[perm[2046]]] == "val"
    assert a[IDS[perm[2047]]] == "test"


def test_grouped_split_keeps_groups_together_and_sizes_exact():
    # (a) 40 groups of 2-5 images
    lesion = {}
    k = 0
    for g in range(40):
        for _ in range(2 + g % 4):
            lesion[IDS[k * 7 % 2594]] = f"IL_{g}"
            k += 1
    a = make_grouped_split(IDS, lesion)
    assert _counts(a) == {"train": 1500, "val": 547, "test": 547}
    for g in set(lesion.values()):
        assert len({a[i] for i, v in lesion.items() if v == g}) == 1
    assert split_csv_text(a) == split_csv_text(make_grouped_split(IDS, lesion))


def test_all_singletons_equal_plain_split():
    # (b)
    assert split_csv_text(make_grouped_split(IDS, {})) == split_csv_text(make_split(IDS))
    distinct = {i: f"IL_{n}" for n, i in enumerate(IDS)}
    assert split_csv_text(make_grouped_split(IDS, distinct)) == split_csv_text(make_split(IDS))


def test_group_that_fits_nowhere_raises():
    # (c) 3 groups of 600 images on 1,800 IDs; sizes sum to the ID count
    ids = IDS[:1800]
    lesion = {i: f"IL_{n // 600}" for n, i in enumerate(ids)}
    with pytest.raises(SplitError):
        make_grouped_split(ids, lesion, sizes=(1200, 300, 300))


def test_sizes_must_sum_to_id_count():
    with pytest.raises(ValueError):
        make_split(IDS[:100])
