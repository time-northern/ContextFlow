import numpy as np
import pytest

from openpi.training.demo_frame_sampling import ktv_candidate_indices
from openpi.training.demo_frame_sampling import ktv_kmeans_indices
from openpi.training.demo_frame_sampling import uniform_frame_indices


def test_uniform_indices_match_contextflow_and_first_half():
    for length in range(8, 500):
        np.testing.assert_array_equal(uniform_frame_indices(length, 8), np.linspace(0, length - 1, 8, dtype=int))
    np.testing.assert_array_equal(uniform_frame_indices(17, 8, first_half=True), np.arange(8))
    with pytest.raises(ValueError, match="first half has 7 frames out of 15"):
        uniform_frame_indices(15, 8, first_half=True)


def test_ktv_uses_original_indices_and_cluster_members(monkeypatch):
    cluster = pytest.importorskip("sklearn.cluster")

    class Clusters:
        def __init__(self, **settings):
            assert settings == {"n_clusters": 2, "random_state": 0, "init": "k-means++", "n_init": 10}

        def fit(self, _features):
            self.labels_ = np.array([0, 1, 0, 1])
            self.cluster_centers_ = np.array([[0.0], [0.0]])
            return self

    monkeypatch.setattr(cluster, "KMeans", Clusters)
    indices, supplements = ktv_kmeans_indices(np.array([[0.0], [1.0], [0.0], [2.0]]), np.array([0, 5, 11, 17]), 2)
    assert indices == [0, 5]
    assert supplements == []


def test_ktv_degenerate_features_are_filled_deterministically():
    exceptions = pytest.importorskip("sklearn.exceptions")
    np.testing.assert_array_equal(ktv_candidate_indices(31, 8, None), np.arange(31))
    candidates = ktv_candidate_indices(31, 8, 16)
    assert len(candidates) == 16
    assert candidates[-1] == 30
    with pytest.warns(exceptions.ConvergenceWarning):
        indices, supplements = ktv_kmeans_indices(np.zeros((len(candidates), 3)), candidates, 8)

    assert indices == [0, 6, 10, 14, 18, 22, 26, 30]
    assert supplements == [30, 14, 22, 6, 10, 18, 26]
