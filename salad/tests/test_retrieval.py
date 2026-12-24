import numpy as np
import torch
import torch.nn.functional as F

from salad.dataset.places import RetrievalSet
from salad.model.encoder import EncoderFeatures
from salad.retrieval import baseline_descriptors, evaluate_set, recalls, search
from salad.model.head import SaladConfig, SaladHead


def test_chunked_search_is_exact():
    generator = torch.Generator().manual_seed(0)
    database = F.normalize(torch.randn(1000, 32, generator=generator), dim=1)
    queries = F.normalize(torch.randn(70, 32, generator=generator), dim=1)
    expected = (queries @ database.T).topk(10, dim=1).indices
    assert torch.equal(search(queries, database, 10, torch.device("cpu"), chunk=64), expected)
    assert search(queries, database[:5], 10, torch.device("cpu"), chunk=3).shape == (70, 5)


def test_recalls_on_controlled_ranking():
    predictions = torch.tensor([[3, 1, 2], [0, 4, 5], [7, 8, 9]])
    positives = [np.array([3]), np.array([5, 6]), np.array([1])]
    assert recalls(predictions, positives, ks=(1, 2, 3)) == {1: 1 / 3, 2: 1 / 3, 3: 2 / 3}


def test_evaluate_set_ranks_same_place_first():
    """Each place's images share a feature pattern: every method should retrieve the query's place."""
    generator = torch.Generator().manual_seed(1)
    places = F.normalize(torch.randn(6, 1, 768, generator=generator), dim=2) * 30
    labels = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1]  # 12 database images, then 2 queries
    patch_tokens = places[labels].expand(-1, 20, -1) + torch.randn(len(labels), 20, 768, generator=generator)
    class_token = places[labels, 0] + torch.randn(len(labels), 768, generator=generator)
    paths = [f"image_{i}" for i in range(len(labels))]
    retrieval_set = RetrievalSet("synthetic", paths[:12], paths[12:], [np.array([0, 6]), np.array([1, 7])])

    def features_of(requested, timing):
        assert requested == paths
        for start in range(0, len(paths), 5):
            yield EncoderFeatures(patch_tokens[start : start + 5], class_token[start : start + 5])

    head = SaladHead(SaladConfig(num_clusters=4, cluster_dim=8, token_dim=8)).eval()
    rows = evaluate_set(retrieval_set, features_of, {"salad": head}, True, torch.device("cpu"), "fp32")
    assert [row["method"] for row in rows] == ["class_token", "mean_patch", "class_mean_patch", "salad"]
    assert all(row["R@1"] == 100.0 for row in rows[:3])
    assert rows[3]["dimension"] == 40 and rows[3]["bytes_per_image_fp32"] == 160


def test_baselines_are_unit_vectors():
    descriptors = baseline_descriptors(EncoderFeatures(torch.randn(3, 10, 768), torch.randn(3, 768)))
    assert descriptors["class_mean_patch"].shape == (3, 1536)
    for descriptor in descriptors.values():
        torch.testing.assert_close(descriptor.norm(dim=1), torch.ones(3))
