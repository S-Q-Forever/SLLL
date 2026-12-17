"""Unsupervised token-graph alignment from independent monolingual corpora.

The fitter accepts adjacency matrices only: no token IDs, bilingual anchors,
evaluation pairs, or hidden permutation. Its permutation-invariant signatures
initialize a linear assignment; graph-neighborhood assignments refine it only
when they reduce the graph discrepancy. Exact graph isomorphism is a diagnostic,
not an assumption that English and German BPE co-occurrence graphs satisfy.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


SPECIAL_IDS = frozenset((0, 1, 2, 3))
ROOT = Path(__file__).resolve().parents[1]


@dataclass
class GraphCorpus:
    token_ids: np.ndarray
    token_counts: np.ndarray
    document_counts: np.ndarray
    documents: int
    cooccurrence: np.ndarray
    graph: np.ndarray
    retained_tokens: int
    total_content_tokens: int
    source: dict


@dataclass
class GraphAlignment:
    target_to_source: np.ndarray  # Graph node indices, not vocabulary IDs.
    source_vectors: np.ndarray
    residual_history: list
    diagnostics: dict
    parameters: dict


def file_identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def read_sequences(path):
    """Read only input_ids; IDs/text/oracle fields are never used by training."""
    sequences = []
    with Path(path).open(encoding='utf-8-sig') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            tokens = row.get('input_ids') if isinstance(row, dict) else None
            if not isinstance(tokens, list) or not tokens or any(type(x) is not int or x < 0 for x in tokens):
                raise ValueError(f'{path}:{line_number}: expected nonempty nonnegative integer input_ids')
            content = [x for x in tokens if x not in SPECIAL_IDS]
            if not content:
                raise ValueError(f'{path}:{line_number}: no content tokens')
            sequences.append(content)
    if not sequences:
        raise ValueError(f'{path}: empty dataset')
    return sequences


def ppmi(counts):
    """Positive pointwise mutual information, computed from training counts."""
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[0] != counts.shape[1] or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('Co-occurrences must be a finite nonnegative square matrix')
    total = counts.sum()
    if total <= 0:
        raise ValueError('No within-window co-occurrences among retained tokens')
    denominator = counts.sum(1)[:, None] * counts.sum(0)[None, :]
    positive = (counts > 0) & (denominator > 0)
    result = np.zeros_like(counts)
    result[positive] = np.maximum(0, np.log(counts[positive] * total / denominator[positive]))
    return result


def build_cooccurrence(path, max_vocab=256, window=4, min_count=1,
                       weighting='ppmi', directed=False):
    """Select each vocabulary independently by monolingual frequency.

    Windows retain original positions; removing out-of-vocabulary tokens never
    creates artificial adjacency. Symmetric graphs count both edge directions.
    Directed graphs count only left-to-right edges.
    """
    if max_vocab < 2 or window < 1 or min_count < 1:
        raise ValueError('max_vocab >= 2, window >= 1 and min_count >= 1 are required')
    sequences = read_sequences(path)
    counts = Counter(token for seq in sequences for token in seq)
    # ID order resolves within-language frequency ties only, never cross-language alignment.
    selected = sorted((token for token, count in counts.items() if count >= min_count),
                      key=lambda token: (-counts[token], token))[:max_vocab]
    if len(selected) < 2:
        raise ValueError('Training corpus needs at least two retained content tokens')
    index = {token: i for i, token in enumerate(selected)}
    matrix = np.zeros((len(selected), len(selected)), dtype=np.float64)
    documents = np.zeros(len(selected), dtype=np.int64)
    for seq in sequences:
        for token in set(seq):
            if token in index:
                documents[index[token]] += 1
        for position, token in enumerate(seq):
            source = index.get(token)
            if source is None:
                continue
            for distance in range(1, min(window, len(seq) - position - 1) + 1):
                target = index.get(seq[position + distance])
                if target is not None:
                    matrix[source, target] += 1.0 / distance
                    if not directed:
                        matrix[target, source] += 1.0 / distance
    if weighting == 'ppmi':
        graph = ppmi(matrix)
    elif weighting == 'counts':
        graph = matrix.copy()
    elif weighting == 'log_counts':
        graph = np.log1p(matrix)
    else:
        raise ValueError(f'Unknown graph weighting: {weighting}')
    if np.linalg.norm(graph) == 0:
        raise ValueError('Graph has no nonzero signal for the requested weighting')
    return GraphCorpus(np.asarray(selected, dtype=np.int64),
                       np.asarray([counts[token] for token in selected], dtype=np.int64),
                       documents, len(sequences), matrix, graph,
                       sum(counts[token] for token in selected), sum(counts.values()),
                       file_identity(path))


def _normalize_graph(graph):
    graph = np.asarray(graph, dtype=np.float64)
    if graph.ndim != 2 or graph.shape[0] != graph.shape[1] or len(graph) < 2:
        raise ValueError('Graph must be a square matrix with at least two nodes')
    if not np.isfinite(graph).all() or (graph < 0).any():
        raise ValueError('Graph must be finite and nonnegative')
    norm = np.linalg.norm(graph)
    if norm == 0:
        raise ValueError('An all-zero graph carries no alignment signal')
    return graph / norm


def invariant_signatures(graph, quantiles=64):
    """Node features invariant to a simultaneous row/column permutation.

    Sorted outgoing/incoming edge profiles retain weighted neighborhoods.
    Weighted degree propagation and short random-walk return probabilities add
    information about topology without sharing any node identifiers.
    """
    n = len(graph)
    probabilities = np.linspace(0, 1, min(n, quantiles))
    outgoing = np.quantile(graph, probabilities, axis=1).T
    incoming = np.quantile(graph, probabilities, axis=0).T
    degree_out, degree_in = graph.sum(1), graph.sum(0)
    transition = np.divide(graph, degree_out[:, None], out=np.zeros_like(graph), where=degree_out[:, None] > 0)
    reverse = np.divide(graph.T, degree_in[:, None], out=np.zeros_like(graph), where=degree_in[:, None] > 0)
    features = [outgoing, incoming, degree_out[:, None], degree_in[:, None],
                np.diag(graph)[:, None], (graph @ degree_out)[:, None],
                (graph.T @ degree_in)[:, None]]
    forward_power, reverse_power = transition.copy(), reverse.copy()
    for _ in range(2, 5):
        forward_power = forward_power @ transition
        reverse_power = reverse_power @ reverse
        features.extend((np.diag(forward_power)[:, None], np.diag(reverse_power)[:, None]))
    return np.concatenate(features, axis=1)


def _assignment(cost, rng):
    # Index equality is never preferred: exact numerical ties receive seeded noise.
    scale = max(float(np.max(np.abs(cost))), 1.0)
    rows, cols = linear_sum_assignment(cost + rng.uniform(0, 1e-12 * scale, cost.shape))
    mapping = np.empty(len(rows), dtype=np.int64)
    mapping[rows] = cols
    return mapping


def graph_residual(source, target, target_to_source):
    return float(np.linalg.norm(source[np.ix_(target_to_source, target_to_source)] - target))


def _fully_exchangeable(graph):
    diagonal = np.diag(graph)
    outside = graph[~np.eye(len(graph), dtype=bool)]
    return bool(np.allclose(diagonal, diagonal[0], atol=1e-12, rtol=1e-10) and
                np.allclose(outside, outside[0], atol=1e-12, rtol=1e-10))


def spectral_vectors(source, dimension=64):
    if dimension < 1:
        raise ValueError('Embedding dimension must be positive')
    # A common source coordinate system is used for both sides after matching.
    values, vectors = np.linalg.eigh((source + source.T) / 2)
    order = np.argsort(np.abs(values))[::-1][:min(dimension, len(values))]
    result = vectors[:, order] * np.sqrt(np.abs(values[order]))
    norm = np.linalg.norm(result, axis=1, keepdims=True)
    return np.divide(result, norm, out=np.zeros_like(result), where=norm > 0)


def fit_graph_alignment(source_graph, target_graph, dimension=64, iterations=20,
                        restarts=1, seed=42, quantiles=64):
    """Fit target-node -> source-node bijection with no cross-language inputs."""
    source, target = _normalize_graph(source_graph), _normalize_graph(target_graph)
    if source.shape != target.shape:
        raise ValueError('This bijective baseline requires equal retained vocabulary sizes')
    if iterations < 0 or restarts < 1 or quantiles < 1:
        raise ValueError('iterations >= 0, restarts >= 1 and quantiles >= 1 are required')
    a, b = invariant_signatures(source, quantiles), invariant_signatures(target, quantiles)
    stacked = np.concatenate([a, b])
    spread = stacked.std(0)
    spread[spread < 1e-12] = 1
    a, b = a / spread, b / spread
    signature_cost = cdist(b, a, 'sqeuclidean') / a.shape[1]
    rng = np.random.default_rng(seed)
    best_mapping, best_history = None, None
    restart_scores = []
    for restart in range(restarts):
        # First solution comes only from invariant profiles. Additional restarts
        # perturb their costs, providing exploration without ID-based anchors.
        cost = signature_cost.copy()
        if restart:
            positive = cost[cost > 1e-12]
            noise = float(np.median(positive)) if positive.size else 1.0
            cost += rng.uniform(0, .1 * noise, cost.shape)
        mapping = _assignment(cost, rng)
        history = [graph_residual(source, target, mapping)]
        for _ in range(iterations):
            if history[-1] < 1e-12:
                break
            # Target rows/columns are compared with source neighborhoods ordered
            # by the current assignment; Hungarian proposals remain bijections.
            neighbor_cost = (cdist(target, source[:, mapping], 'sqeuclidean') +
                             cdist(target.T, source[mapping, :].T, 'sqeuclidean'))
            neighbor_scale = max(float(neighbor_cost.mean()), 1e-12)
            signature_scale = max(float(signature_cost.mean()), 1e-12)
            proposals = []
            for strength in (0.0, .05, .25):
                proposal = _assignment(neighbor_cost / neighbor_scale +
                                       strength * signature_cost / signature_scale, rng)
                proposals.append((graph_residual(source, target, proposal), proposal))
            score, proposal = min(proposals, key=lambda item: item[0])
            if score >= history[-1] - 1e-12:
                break
            mapping, history = proposal, history + [score]
        restart_scores.append(history[-1])
        if best_history is None or history[-1] < best_history[-1]:
            best_mapping, best_history = mapping.copy(), history
    fully_symmetric = _fully_exchangeable(source) and _fully_exchangeable(target)
    diagnostics = {
        'nodes': len(source), 'normalized_frobenius_residual': best_history[-1],
        'restart_final_residuals': restart_scores,
        'source_signature_unique_rows': int(len(np.unique(np.round(a, 10), axis=0))),
        'target_signature_unique_rows': int(len(np.unique(np.round(b, 10), axis=0))),
        'fully_exchangeable_graphs': fully_symmetric,
        'identifiability': ('not identifiable: every node permutation has the same graph evidence'
                            if fully_symmetric else 'not certified; graph automorphisms or non-isomorphism may remain'),
        'selection_criterion': 'minimum training graph residual only',
        'uses_token_id_anchors': False, 'uses_bilingual_pairs_or_oracle': False,
    }
    parameters = {'dimension': dimension, 'iterations': iterations, 'restarts': restarts,
                  'seed': seed, 'signature_quantiles': quantiles}
    return GraphAlignment(best_mapping, spectral_vectors(source, dimension), best_history,
                          diagnostics, parameters)


def sentence_vectors(sequences, corpus, alignment, side='source', return_diagnostics=False):
    """IDF weighted token averages in a shared coordinate system.

    All vocabulary/IDF/geometry comes from training. Unmatched IDs are skipped,
    never treated as same-ID cross-language anchors. All-OOV sentences return
    zero vectors and are explicitly counted in the optional diagnostics.
    """
    if side not in ('source', 'target'):
        raise ValueError('side must be source or target')
    index = {int(token): i for i, token in enumerate(corpus.token_ids)}
    token_vectors = alignment.source_vectors
    if side == 'target':
        token_vectors = token_vectors[alignment.target_to_source]
    if len(token_vectors) != len(corpus.token_ids):
        raise ValueError('Corpus vocabulary does not match the fitted alignment')
    idf = np.log((1 + corpus.documents) / (1 + corpus.document_counts)) + 1
    vectors = np.zeros((len(sequences), token_vectors.shape[1]), dtype=np.float64)
    oov, content, empty = 0, 0, 0
    for row, sequence in enumerate(sequences):
        indices = []
        for token in sequence:
            if type(token) not in (int, np.int32, np.int64) or token < 0:
                raise ValueError('Sentence tokens must be nonnegative integers')
            if token in SPECIAL_IDS:
                continue
            content += 1
            if token in index:
                indices.append(index[token])
            else:
                oov += 1
        if indices:
            weights = idf[indices]
            vectors[row] = (token_vectors[indices] * weights[:, None]).sum(0) / weights.sum()
        else:
            empty += 1
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    diagnostics = {'sentences': len(sequences), 'all_oov_sentences': empty,
                   'content_tokens': content, 'oov_tokens': oov,
                   'oov_rate': oov / content if content else 0.0}
    return (vectors, diagnostics) if return_diagnostics else vectors


def export_mapping(source, target, alignment):
    mapping = {str(token): token for token in sorted(SPECIAL_IDS)}
    mapping.update({str(int(target.token_ids[j])): int(source.token_ids[i])
                    for j, i in enumerate(alignment.target_to_source)})
    return mapping


def _path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-train', required=True)
    parser.add_argument('--target-train', required=True)
    parser.add_argument('--out-prefix', required=True)
    parser.add_argument('--vocab-size', type=int, default=256)
    parser.add_argument('--window', type=int, default=4)
    parser.add_argument('--min-count', type=int, default=1)
    parser.add_argument('--weighting', choices=['ppmi', 'counts', 'log_counts'], default='ppmi')
    parser.add_argument('--directed', action='store_true')
    parser.add_argument('--dimension', type=int, default=64)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--restarts', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--source-eval', help='Optional input_ids JSONL for inference only')
    parser.add_argument('--target-eval', help='Optional input_ids JSONL for inference only')
    args = parser.parse_args()
    prefix = _path(args.out_prefix)
    json_path, npz_path = Path(str(prefix) + '.json'), Path(str(prefix) + '.npz')
    if json_path.exists() or npz_path.exists():
        raise FileExistsError('Output prefix already exists; select a new prefix')
    train_paths = [_path(args.source_train), _path(args.target_train)]
    corpora = [build_cooccurrence(path, args.vocab_size, args.window, args.min_count,
                                 args.weighting, args.directed) for path in train_paths]
    if len(corpora[0].token_ids) != len(corpora[1].token_ids):
        common_size = min(len(corpus.token_ids) for corpus in corpora)
        corpora = [build_cooccurrence(path, common_size, args.window, args.min_count,
                                     args.weighting, args.directed) for path in train_paths]
    source, target = corpora
    alignment = fit_graph_alignment(source.graph, target.graph, args.dimension,
                                    args.iterations, args.restarts, args.seed)
    result = {'method': 'monolingual_graph_signatures_hungarian_refinement_v1',
              'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'target_to_source': export_mapping(source, target, alignment),
              'source_token_ids': source.token_ids.tolist(), 'target_token_ids': target.token_ids.tolist(),
              'graph_index_target_to_source': alignment.target_to_source.tolist(),
              'residual_history': alignment.residual_history, 'diagnostics': alignment.diagnostics,
              'parameters': {**alignment.parameters, 'vocab_size_requested': args.vocab_size,
                             'window': args.window, 'weighting': args.weighting,
                             'directed': args.directed, 'min_count': args.min_count},
              'training_sources': {'source': source.source, 'target': target.source},
              'source_hashes': {'english_train': source.source['sha256'],
                                'german_train': target.source['sha256']},
              'source_code': file_identity(__file__),
              'coverage': {side: {'retained_tokens': corpus.retained_tokens,
                                   'total_content_tokens': corpus.total_content_tokens,
                                   'fraction': corpus.retained_tokens / corpus.total_content_tokens}
                           for side, corpus in zip(('source', 'target'), corpora)},
              'unmapped_policy': 'no mapping; sentence inference skips OOV, never copies equal token IDs',
              'special_token_policy': '0=PAD,1=MASK,2=BOS,3=EOS copied by format convention, excluded from fitting',
              'limitations': ['BPE vocabularies need not have a semantic bijection.',
                              'Graph residual measures structural agreement, not translation accuracy.',
                              'Symmetric graphs cannot identify a unique permutation.']}
    arrays = {'source_token_ids': source.token_ids, 'target_token_ids': target.token_ids,
              'source_token_vectors': alignment.source_vectors,
              'target_token_vectors': alignment.source_vectors[alignment.target_to_source],
              'target_to_source_indices': alignment.target_to_source}
    for side, corpus, evaluation_path in zip(('source', 'target'), corpora, (args.source_eval, args.target_eval)):
        if evaluation_path:
            evaluation_path = _path(evaluation_path)
            sequences = read_sequences(evaluation_path)
            arrays[side + '_sentence_vectors'], diagnostics = sentence_vectors(
                sequences, corpus, alignment, side, return_diagnostics=True)
            result.setdefault('inference', {})[side] = {'file': file_identity(evaluation_path), **diagnostics,
                                                        'row_order': 'original input file order'}
    prefix.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation preserves all prior experiment evidence.
    with npz_path.open('xb') as handle:
        np.savez_compressed(handle, **arrays)
    with json_path.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'alignment': str(json_path), 'vectors': str(npz_path),
                      'residual': alignment.residual_history[-1], 'nodes': len(source.token_ids)}))


if __name__ == '__main__':
    main()
