import numpy as np

from earthnet_knowledge.knowledge_agent import Event, event_text, most_similar
from earthnet_knowledge.ollama_client import cosine


def test_cosine_identity_and_orthogonal():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    assert cosine(a, a) > 0.999
    assert abs(cosine(a, b)) < 1e-6


def test_event_text_mentions_key_fields():
    e = Event(id="ab", mag=6.0, geohash="66jd2", evidence=2, num_observations=4,
              origin_time="2026-01-01T00:00:00Z")
    t = event_text(e)
    assert "6.0" in t and "consensus" in t and "66jd2" in t

    official = Event("cd", 5.0, "abcde", 1, 1, "2026-01-01")
    assert "official feed" in event_text(official)


def test_most_similar_ranks_by_cosine():
    events = [Event(str(i), 5.0, "x", 1, 1, "t") for i in range(3)]
    q = np.array([1.0, 0.0])
    index = [np.array([1.0, 0.0]), np.array([0.9, 0.1]), np.array([0.0, 1.0])]
    ranked = most_similar(q, index, events, k=2)
    assert len(ranked) == 2
    assert ranked[0][0] >= ranked[1][0]  # sorted descending
    assert ranked[0][1].id == "0"  # the most aligned vector wins
