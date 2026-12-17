"""Oracle is confined to assertions; the graph fitter never receives it."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.geometry_alignment import (GraphCorpus, build_cooccurrence, export_mapping,
    fit_graph_alignment, sentence_vectors)


def test_asymmetric_directed_hidden_permutation_is_recovered_without_anchors():
    rng = np.random.default_rng(1729)
    source = rng.uniform(.1, 2.0, (24, 24)) * (rng.random((24, 24)) < .35)
    np.fill_diagonal(source, 0)
    hidden = rng.permutation(24)
    target = source[np.ix_(hidden, hidden)]
    # The hidden permutation is not a fit argument or a global fit dependency.
    fitted = fit_graph_alignment(source, target, dimension=8, seed=6)
    accuracy = np.mean(fitted.target_to_source == hidden)
    assert accuracy > .95 and accuracy > 1 / 24
    assert fitted.residual_history[-1] < 1e-12
    assert all(after <= before for before, after in zip(fitted.residual_history, fitted.residual_history[1:]))
    assert not fitted.diagnostics['uses_token_id_anchors']


def test_symmetric_graph_is_explicitly_unidentifiable():
    graph = np.ones((16,16)) - np.eye(16)
    first = fit_graph_alignment(graph, graph, seed=11)
    second = fit_graph_alignment(graph, graph, seed=12)
    assert first.diagnostics['fully_exchangeable_graphs']
    assert 'not identifiable' in first.diagnostics['identifiability']
    assert first.residual_history[-1] < 1e-12
    assert second.residual_history[-1] < 1e-12
    # The fitter does not smuggle in identity as a tie-breaking alignment prior.
    assert not np.array_equal(first.target_to_source, np.arange(16))
    assert not np.array_equal(first.target_to_source, second.target_to_source)


def test_training_ids_do_not_anchor_mapping_and_shared_sentence_vectors_match(tmp_path):
    rng = np.random.default_rng(99)
    n = 12
    source_ids = np.arange(100, 100+n)
    target_ids = np.arange(200, 200+n)
    hidden = rng.permutation(n)
    source_graph = rng.uniform(.1, 1, (n,n))
    source_graph = (source_graph + source_graph.T) / 2
    target_graph = source_graph[np.ix_(hidden, hidden)]
    fitted = fit_graph_alignment(source_graph, target_graph, dimension=8)
    source_df = np.arange(1, n+1)
    source = GraphCorpus(source_ids, source_df, source_df, 50, source_graph, source_graph, 0, 0, {})
    target = GraphCorpus(target_ids, source_df[hidden], source_df[hidden], 50, target_graph, target_graph, 0, 0, {})
    inverse = np.argsort(hidden)
    source_sequence = [[2, int(source_ids[i]), int(source_ids[(i+3)%n]), 3] for i in range(n)]
    target_sequence = [[2, int(target_ids[inverse[i]]), int(target_ids[inverse[(i+3)%n]]), 3] for i in range(n)]
    en = sentence_vectors(source_sequence, source, fitted, 'source')
    de = sentence_vectors(target_sequence, target, fitted, 'target')
    np.testing.assert_allclose(en, de, atol=1e-10)
    mapping = export_mapping(source, target, fitted)
    assert all(mapping[str(int(target_ids[j]))] == int(source_ids[hidden[j]]) for j in range(n))
    assert all(mapping[str(i)] == i for i in range(4))
    unmatched, diagnostics = sentence_vectors([[99999]], target, fitted, 'target', True)
    assert not unmatched.any() and diagnostics['all_oov_sentences'] == 1


def test_monolingual_counts_preserve_positions_and_source_hash(tmp_path):
    source = tmp_path / 'train.jsonl'
    source.write_text('\n'.join(json.dumps({'input_ids':seq}) for seq in
        [[2,10,99,11,3], [2,10,10,11,11,3], [2,10,11,3]]), encoding='utf-8')
    corpus = build_cooccurrence(source, max_vocab=2, window=1, weighting='counts')
    index = {int(token):i for i,token in enumerate(corpus.token_ids)}
    # The OOV 99 keeps 10 and 11 apart in the first sentence.
    assert corpus.cooccurrence[index[10], index[11]] == 2
    assert corpus.documents == 3 and corpus.source['sha256']
    assert set(corpus.token_ids) == {10,11}
    assert corpus.retained_tokens == 8 and corpus.total_content_tokens == 9


def test_invalid_or_mismatched_graphs_are_rejected():
    with pytest.raises(ValueError, match='all-zero'):
        fit_graph_alignment(np.zeros((3,3)), np.zeros((3,3)))
    with pytest.raises(ValueError, match='equal'):
        fit_graph_alignment(np.ones((3,3)), np.ones((4,4)))
    with pytest.raises(ValueError, match='finite'):
        fit_graph_alignment(np.full((3,3), np.nan), np.ones((3,3)))
