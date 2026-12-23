import numpy as np

from lodestone.gt_check import compare


def exact(base: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    d = ((query[:, None, :].astype(np.float64) - base[None, :, :]) ** 2).sum(axis=2)
    return np.argsort(d, axis=1, kind="stable")[:, :k].astype(np.int32)


def test_identical_lists_agree() -> None:
    rng = np.random.default_rng(0)
    base = rng.standard_normal((200, 8)).astype(np.float32)
    query = rng.standard_normal((10, 8)).astype(np.float32)
    gt = exact(base, query, 5)
    r = compare(base, query, gt, gt.copy(), "l2", 5)
    assert r["identical_lists"] == 10
    assert r["real_disagreements"] == 0


def test_tie_at_the_cut_off_is_not_a_disagreement() -> None:
    rng = np.random.default_rng(1)
    base = rng.standard_normal((50, 4)).astype(np.float32)
    query = rng.standard_normal((1, 4)).astype(np.float32)
    gt = exact(base, query, 3)
    base = np.vstack([base, base[gt[0, 2]]])  # a duplicate of the 3rd neighbour, id 50
    theirs = gt.copy()
    theirs[0, 2] = 50
    r = compare(base, query, gt, theirs, "l2", 3)
    assert r["differ_only_by_near_ties_at_k"] == 1
    assert r["real_disagreements"] == 0


def test_a_wrong_neighbour_is_reported() -> None:
    rng = np.random.default_rng(2)
    base = rng.standard_normal((100, 4)).astype(np.float32)
    query = rng.standard_normal((1, 4)).astype(np.float32)
    gt = exact(base, query, 3)
    far = exact(base, query, 100)[0, -1]
    theirs = gt.copy()
    theirs[0, 1] = far
    r = compare(base, query, gt, theirs, "l2", 3)
    assert r["real_disagreements"] == 1
    assert r["disagreeing_queries"][0]["query"] == 0


def test_tied_neighbours_in_another_order_agree() -> None:
    rng = np.random.default_rng(3)
    base = rng.standard_normal((30, 4)).astype(np.float32)
    query = rng.standard_normal((1, 4)).astype(np.float32)
    gt = exact(base, query, 4)
    base = np.vstack([base, base[gt[0, 1]]])  # id 30 ties with the 2nd neighbour
    ours = exact(base, query, 4)  # stable sort: the 2nd neighbour, then id 30
    theirs = ours.copy()
    theirs[0, [1, 2]] = theirs[0, [2, 1]]
    r = compare(base, query, ours, theirs, "cosine", 4)
    assert r["same_neighbours_tied_ones_in_another_order"] == 1
    assert r["real_disagreements"] == 0


def test_same_neighbours_in_the_wrong_order_disagree() -> None:
    rng = np.random.default_rng(4)
    base = rng.standard_normal((30, 4)).astype(np.float32)
    query = rng.standard_normal((1, 4)).astype(np.float32)
    gt = exact(base, query, 4)
    r = compare(base, query, gt, gt[:, ::-1].copy(), "l2", 4)
    assert r["real_disagreements"] == 1
    assert r["disagreeing_queries"][0]["rank"] in (0, 3)
