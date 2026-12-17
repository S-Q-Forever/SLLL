"""Frozen sentence pooling for external monolingual embeddings.

Case normalization is entirely within each language. The alignment process
receives anonymous names and never sees these strings. Original external rows
are in descending frequency order, so the first row for a lowercase key is
the highest-frequency available spelling. No evaluation statistics are fit.
"""
import numpy as np
from research.word_geometry import tokenize


CASE_POLICY = ('Lowercase each language independently; when multiple original lexemes collapse '
               'to one key, retain the earliest external row (highest source frequency).')


def case_lookup(word_info):
    lookup = {}
    for i, word in enumerate(word_info['words']):
        lookup.setdefault(word.lower(), i)
    return lookup


def describe_case_policy(word_info):
    words = word_info['words']
    lookup = case_lookup(word_info)
    return {'case_policy': CASE_POLICY, 'external_word_rows': len(words),
            'nonlowercase_word_rows': sum(word != word.lower() for word in words),
            'distinct_lowercase_keys': len(lookup), 'case_collapsed_rows': len(words) - len(lookup)}


def encode_sentences(texts, word_info, vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(word_info['words']) or not np.isfinite(vectors).all():
        raise ValueError('Vector rows must match original external lexemes and be finite')
    weights = np.asarray(word_info['idf'], dtype=np.float32)
    if weights.shape != (len(vectors),) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Require one finite positive frozen IDF per vector row')
    lookup = case_lookup(word_info)
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    output = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
    known = total = empty = 0
    for i, text in enumerate(texts):
        tokens = tokenize(text); total += len(tokens)
        rows = [lookup[token] for token in tokens if token in lookup]
        known += len(rows)
        if rows:
            output[i] = (unit[rows] * weights[rows, None]).sum(axis=0) / weights[rows].sum()
        else:
            empty += 1
    output /= np.maximum(np.linalg.norm(output, axis=1, keepdims=True), 1e-12)
    return output, {**describe_case_policy(word_info), 'known_tokens': known, 'total_tokens': total,
                    'token_coverage': known / max(total, 1), 'all_oov_sentences': empty}
