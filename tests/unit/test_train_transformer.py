import numpy as np

from src.models.train_transformer import batches_by_length, select_lots


def test_select_lots():
    assert select_lots(3, "cumulative", 2) == [1, 2, 3]
    assert select_lots(3, "window", 2) == [2, 3]
    assert select_lots(1, "window", 2) == [1]


def test_batches_couvrent_tout_une_fois():
    lengths = np.random.default_rng(0).integers(5, 300, size=1000)
    batches = batches_by_length(lengths, 32, np.random.default_rng(1))
    tous = np.concatenate(batches)
    assert sorted(tous.tolist()) == list(range(1000))
    assert max(len(b) for b in batches) <= 32


def test_batches_regroupent_les_longueurs():
    lengths = np.random.default_rng(0).integers(5, 300, size=3200)
    batches = batches_by_length(lengths, 32, np.random.default_rng(1))
    ecart_moyen = np.mean([lengths[b].max() - lengths[b].min() for b in batches])
    assert ecart_moyen < 30
