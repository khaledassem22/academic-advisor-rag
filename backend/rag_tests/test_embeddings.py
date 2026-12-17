"""Tests for multilingual embedding generation (Arabic + English)."""

import numpy as np

from rag.embeddings import embed_query, embed_texts


def test_embeddings_shape_and_normalization():
    vecs = embed_texts([
        "ما هي متطلبات دخول مادة Deep Learning؟",
        "What are the prerequisites for Machine Learning?",
    ])
    assert vecs.shape == (2, 384)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_cross_lingual_semantic_similarity():
    passages = [
        "AI424 Deep Learning | Credit Hours: 3 | Pre-Requisites: AI216 Machine Learning",
        "مواصلات عامة وكافيتريات وحدائق وأنشطة رياضية وترفيهية بالجامعة",
    ]
    p_vecs = embed_texts(passages)
    q_ar = embed_query("ما هي متطلبات دخول مادة Deep Learning؟")
    q_en = embed_query("What are the prerequisites for Deep Learning?")

    scores_ar = p_vecs @ q_ar
    scores_en = p_vecs @ q_en

    assert scores_ar[0] > scores_ar[1]
    assert scores_en[0] > scores_en[1]
