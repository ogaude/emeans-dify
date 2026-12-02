import numpy as np
from faiss.contrib.e_means import NumpyEmeans


def test_spherical_assign_returns_similarity_and_labels(clustered):
    x = clustered(300, 16, 6, seed=3)
    em = NumpyEmeans(16, 6, nepochs=5, seed=1234, spherical=True, unused_threshold=0.1)
    em.train(x)
    sims, labels = em.assign(x)
    c = np.asarray(em.centroids, dtype=np.float32)
    scores = x @ c.T
    assert sims.shape == (300,) and labels.shape == (300,)
    assert (sims > 0).all()
    assert np.allclose(sims, scores.max(1), atol=1e-5)
    assert (labels == scores.argmax(1)).all()
