"""Research candidate: train-only geometry mapping followed by tied input modules.

This is a controlled architecture change, not the protocol-v2 baseline. German
content IDs are relabeled through an independently estimated bijection. Its
input embeddings and private input encoder are tied to English; the private
extractors/transformers/decoders stay modality-specific. No oracle is read.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import train_v51 as baseline
from slll.model_v51 import V51


def read_mapping(path, data_dir, vocab):
    record = json.loads(path.read_text(encoding='utf-8'))
    mapping = {int(k): int(v) for k, v in record['target_to_source'].items()}
    if any(mapping.get(k, k) != k for k in range(4)):
        raise ValueError('Special tokens must stay unchanged')
    content = set(range(4, vocab))
    if {k for k in mapping if k >= 4} != content or {mapping[k] for k in content} != content:
        raise ValueError('This candidate requires a complete content-token bijection')
    for language, prefix in [('english', 'en'), ('german', 'de')]:
        actual = baseline.fingerprint(data_dir / f'{prefix}_train.jsonl')['sha256']
        if record.get('source_hashes', {}).get(language + '_train') != actual:
            raise ValueError('Alignment was not fitted on the declared training corpus')
    return {**{k:k for k in range(4)}, **mapping}


@contextmanager
def candidate_implementation(mapping, alignment_path, tie_input=True):
    original_load, original_model, original_fingerprint = baseline.load, baseline.V51, baseline.fingerprint
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    alignment_hash = hashlib.sha256(alignment_path.read_bytes()).hexdigest()

    class CanonicalV51(V51):
        def __init__(self, cfg):
            super().__init__(cfg)
            if cfg.vocabs['english'] != cfg.vocabs['german']:
                raise ValueError('Canonical candidate requires equal vocabulary sizes')
            if tie_input:
                self.emb['german'] = self.emb['english']
                self.enc['german'] = self.enc['english']

    def mapped_load(modality, *args, **kwargs):
        rows = original_load(modality, *args, **kwargs)
        return [[mapping[token] for token in row] for row in rows] if modality == 'german' else rows

    def fingerprint(path):
        result = original_fingerprint(path)
        if Path(path).resolve() == Path(baseline.__file__).resolve():
            result['research_candidate'] = {'method':'train_geometry_canonicalization',
                'wrapper_sha256':source_hash, 'alignment_sha256':alignment_hash,
                'alignment_path':str(alignment_path), 'tie_input':tie_input}
        return result

    baseline.load, baseline.V51, baseline.fingerprint = mapped_load, CanonicalV51, fingerprint
    try:
        yield
    finally:
        baseline.load, baseline.V51, baseline.fingerprint = original_load, original_model, original_fingerprint


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--alignment', type=Path, required=True)
    parser.add_argument('--untied', action='store_true', help='Relabel-only ablation; independent input encoders/embeddings')
    research, remainder = parser.parse_known_args(argv)
    args = baseline.parser().parse_args(remainder)
    if args.task != 'en_de':
        raise ValueError('This research candidate supports en_de only')
    data = (args.data_dir if args.data_dir.is_absolute() else ROOT / args.data_dir).resolve()
    alignment = (research.alignment if research.alignment.is_absolute() else ROOT / research.alignment).resolve()
    if args.english_vocab != args.german_vocab:
        raise ValueError('Canonical mapping requires equal vocabulary sizes')
    mapping = read_mapping(alignment, data, args.german_vocab)
    with candidate_implementation(mapping, alignment, tie_input=not research.untied):
        return baseline.run(args)


if __name__ == '__main__':
    main()
