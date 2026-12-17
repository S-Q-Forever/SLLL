"""Stream ordered input_ids JSONL shards into V51 token/offset mmap storage.

Example: --inputs data/en_train.jsonl --out data/mmap/en_train.mmap.json
         --vocab-size 8192
The trainer selects this descriptor with --data-format mmap --data-dir data.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slll.token_dataset import file_identity, pack_jsonl


def resolve(path):
    return (path if path.is_absolute() else ROOT / path).resolve()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs', nargs='+', type=Path, required=True,
                    help='JSONL shards in preserved concatenation order; each row needs input_ids')
    ap.add_argument('--out', type=Path, required=True, help='New *.mmap.json completion manifest')
    ap.add_argument('--vocab-size', type=int, required=True)
    args = ap.parse_args(argv)
    out = resolve(args.out)
    manifest = pack_jsonl([resolve(p) for p in args.inputs], out, args.vocab_size)
    print(json.dumps({'output': file_identity(out), 'rows': manifest['rows'],
                      'token_count': manifest['token_count'], 'format': manifest['format']}))


if __name__ == '__main__':
    main()
