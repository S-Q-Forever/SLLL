"""Versioned, read-only token/offset storage without changing sample order.

Packing streams JSONL shards in the supplied order. Loading always verifies the
descriptor and both binary components; no persistent verification cache exists.
Source JSONL hashes describe lineage, while binary hashes identify runtime data.
"""
from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
import operator
from pathlib import Path

import numpy as np

FORMAT = 'v51-token-mmap-v1'
TOKEN_DTYPE = np.dtype('<u4')
OFFSET_DTYPE = np.dtype('<u8')


def file_identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def _canonical_ids(ids, vocab_size, location):
    # Same validation and trailing-PAD removal as the original JSONL loader.
    if not isinstance(ids, list) or len(ids) < 2:
        raise ValueError(f'{location}: input_ids must contain BOS/EOS')
    if any(type(x) is not int or x < 0 or x >= vocab_size for x in ids):
        raise ValueError(f'{location}: token outside vocabulary')
    trailing = 0
    while ids and ids[-1] == 0:
        ids.pop()
        trailing += 1
    if len(ids) < 2 or ids[0] != 2 or ids[-1] != 3 or any(x < 4 for x in ids[1:-1]):
        raise ValueError(f'{location}: expected BOS, content IDs >=4, EOS')
    return ids, trailing


def pack_jsonl(inputs, out, vocab_size, buffer_rows=8192):
    """Create a manifest last; refuse existing outputs, retaining failed partials."""
    if type(vocab_size) is not int or not 5 <= vocab_size <= 2**32:
        raise ValueError('vocab_size must fit uint32 and contain special/content IDs')
    if type(buffer_rows) is not int or buffer_rows < 1:
        raise ValueError('buffer_rows must be positive')
    inputs = [Path(p).resolve() for p in inputs]
    if not inputs or len(set(inputs)) != len(inputs):
        raise ValueError('Supply a nonempty ordered list of distinct JSONL shards')
    out = Path(out).resolve()
    tokens_path = out.with_name(out.stem + '.tokens.bin')
    offsets_path = out.with_name(out.stem + '.offsets.bin')
    if any(p.exists() for p in (out, tokens_path, offsets_path)):
        raise FileExistsError('Refusing to overwrite mmap dataset or partial components')
    if any(not p.is_file() for p in inputs):
        raise FileNotFoundError('All input JSONL shards must exist')
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = token_count = trailing_pad_count = 0
    min_length = None
    max_length = max_token_id = 0
    sources, token_buffer, offset_buffer = [], [], []
    with tokens_path.open('xb') as token_file, offsets_path.open('xb') as offset_file:
        offset_file.write(np.asarray([0], dtype=OFFSET_DTYPE).tobytes())
        def flush():
            if token_buffer:
                token_file.write(np.asarray(token_buffer, dtype=TOKEN_DTYPE).tobytes())
                offset_file.write(np.asarray(offset_buffer, dtype=OFFSET_DTYPE).tobytes())
                token_buffer.clear()
                offset_buffer.clear()
        for path in inputs:
            before = path.stat()
            digest, size, source_rows = hashlib.sha256(), 0, 0
            with path.open('rb') as stream:
                for line_number, raw in enumerate(stream, 1):
                    digest.update(raw)
                    size += len(raw)
                    row = json.loads(raw.decode('utf-8-sig' if line_number == 1 else 'utf-8'))
                    if not isinstance(row, dict):
                        raise ValueError(f'{path}:{line_number}: expected JSON object')
                    ids, removed = _canonical_ids(row.get('input_ids'), vocab_size, f'{path}:{line_number}')
                    rows += 1
                    source_rows += 1
                    token_count += len(ids)
                    trailing_pad_count += removed
                    min_length = len(ids) if min_length is None else min(min_length, len(ids))
                    max_length = max(max_length, len(ids))
                    max_token_id = max(max_token_id, max(ids))
                    token_buffer.extend(ids)
                    offset_buffer.append(token_count)
                    if len(offset_buffer) >= buffer_rows:
                        flush()
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or size != before.st_size:
                raise ValueError(f'Input changed during packing: {path}')
            sources.append({'path': str(path), 'bytes': size, 'sha256': digest.hexdigest(), 'rows': source_rows})
        flush()
    if not rows:
        raise ValueError('Empty dataset; no completion manifest was written')
    def component(path, dtype):
        item = file_identity(path)
        return {'file': path.name, 'bytes': item['bytes'], 'sha256': item['sha256'], 'dtype': dtype.str}
    manifest = {
        'format': FORMAT, 'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'rows': rows, 'token_count': token_count, 'vocab_size': vocab_size,
        'min_stored_length': min_length, 'max_stored_length': max_length, 'max_token_id': max_token_id,
        'tokens': component(tokens_path, TOKEN_DTYPE), 'offsets': component(offsets_path, OFFSET_DTYPE),
        'sources': sources,
        'canonicalization': {'trailing_pad_tokens_removed': trailing_pad_count,
                             'pack_truncation': False, 'source_shard_order_preserved': True,
                             'runtime_truncation': 'same as JSONL: first max_length-1 IDs followed by EOS'},
        'builder': file_identity(__file__),
    }
    with out.open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return manifest


class MMapTokenDataset(Sequence):
    """List-compatible integer rows; only requested rows become Python objects."""
    def __init__(self, path, max_length=256, vocab=None):
        self.path = Path(path).resolve()
        self._tokens = self._offsets = None
        if type(max_length) is not int or max_length < 3:
            raise ValueError('max_length must be at least 3')
        self.max_length = max_length
        descriptor_identity = file_identity(self.path)
        manifest = json.loads(self.path.read_text(encoding='utf-8'))
        self.manifest = manifest
        if manifest.get('format') != FORMAT or manifest.get('schema_version') != 1:
            raise ValueError('Unsupported mmap dataset format/version')
        self.rows, self.token_count = manifest.get('rows'), manifest.get('token_count')
        if (type(self.rows) is not int or self.rows < 1 or type(self.token_count) is not int
                or self.token_count < 2 * self.rows):
            raise ValueError('Invalid mmap row/token counts')
        self.vocab = manifest.get('vocab_size')
        if type(self.vocab) is not int or not 5 <= self.vocab <= 2**32:
            raise ValueError('Invalid mmap vocabulary size')
        if vocab is not None and self.vocab != vocab:
            raise ValueError('Mmap vocabulary size differs from requested model vocabulary')
        components = {}
        for name, dtype, count in [('tokens', TOKEN_DTYPE, self.token_count),
                                   ('offsets', OFFSET_DTYPE, self.rows + 1)]:
            spec = manifest.get(name, {})
            filename = spec.get('file')
            if not isinstance(filename, str) or Path(filename).name != filename or filename in {'.', '..'}:
                raise ValueError('Mmap component must be a filename beside its descriptor')
            if spec.get('dtype') != dtype.str or spec.get('bytes') != count * dtype.itemsize:
                raise ValueError(f'Invalid mmap {name} dtype/size metadata')
            actual = file_identity(self.path.parent / filename)
            if actual['bytes'] != spec['bytes'] or actual['sha256'] != spec.get('sha256'):
                raise ValueError(f'Mmap {name} SHA256/size mismatch')
            components[name] = actual
        try:
            self._tokens = np.memmap(components['tokens']['path'], dtype=TOKEN_DTYPE, mode='r', shape=(self.token_count,))
            self._offsets = np.memmap(components['offsets']['path'], dtype=OFFSET_DTYPE, mode='r', shape=(self.rows + 1,))
            self._validate_layout()
        except BaseException:
            self.close()
            raise
        if file_identity(self.path) != descriptor_identity:
            self.close()
            raise ValueError('Mmap descriptor changed during loading')
        sources = manifest.get('sources', [])
        if not isinstance(sources, list) or not sources:
            self.close()
            raise ValueError('Mmap source lineage is missing')
        for source in sources:
            if (not isinstance(source, dict) or not isinstance(source.get('path'), str)
                    or type(source.get('bytes')) is not int or source['bytes'] < 0
                    or not isinstance(source.get('sha256'), str) or len(source['sha256']) != 64):
                self.close()
                raise ValueError('Invalid mmap source lineage')
        # Preserve the existing single-JSONL training->tokenizer identity chain.
        anchor = ({k: sources[0][k] for k in ('path', 'bytes', 'sha256')}
                  if len(sources) == 1 else descriptor_identity.copy())
        self.data_fingerprint = {**anchor, 'source_identity_only': len(sources) == 1,
            'storage': {'format': FORMAT, 'manifest': descriptor_identity, 'components': components},
            'source_jsonl_rehashed_at_runtime': False}

    def _validate_layout(self):
        if int(self._offsets[0]) != 0 or int(self._offsets[-1]) != self.token_count:
            raise ValueError('Mmap offsets must span the complete token array')
        minimum, maximum = None, 0
        for start in range(0, self.rows, 262144):
            offsets = self._offsets[start:min(start + 262144, self.rows) + 1]
            lengths = offsets[1:] - offsets[:-1]
            if np.any(offsets[1:] < offsets[:-1]) or np.any(lengths < 2) or np.any(offsets > self.token_count):
                raise ValueError('Invalid/nonmonotonic mmap offsets')
            low, high = int(lengths.min()), int(lengths.max())
            minimum = low if minimum is None else min(minimum, low)
            maximum = max(maximum, high)
            if np.any(self._tokens[offsets[:-1]] != 2) or np.any(self._tokens[offsets[1:] - 1] != 3):
                raise ValueError('Mmap rows must begin with BOS and end with EOS')
        bos = eos = largest = 0
        for start in range(0, self.token_count, 1048576):
            chunk = self._tokens[start:start + 1048576]
            if np.any(chunk < 2) or np.any(chunk >= self.vocab):
                raise ValueError('Mmap token outside canonical vocabulary')
            bos += int(np.count_nonzero(chunk == 2))
            eos += int(np.count_nonzero(chunk == 3))
            largest = max(largest, int(chunk.max()))
        if bos != self.rows or eos != self.rows:
            raise ValueError('Mmap content contains special BOS/EOS IDs')
        if (minimum != self.manifest.get('min_stored_length') or maximum != self.manifest.get('max_stored_length')
                or largest != self.manifest.get('max_token_id')):
            raise ValueError('Mmap token/length statistics disagree with stored data')

    def __len__(self):
        return self.rows

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.rows))]
        index = operator.index(index)
        if index < 0:
            index += self.rows
        if not 0 <= index < self.rows:
            raise IndexError('mmap row index out of range')
        start, stop = int(self._offsets[index]), int(self._offsets[index + 1])
        if stop - start > self.max_length:
            return self._tokens[start:start + self.max_length - 1].tolist() + [3]
        return self._tokens[start:stop].tolist()

    def close(self):
        for name in ('_tokens', '_offsets'):
            array = getattr(self, name, None)
            if array is not None:
                array._mmap.close()
                setattr(self, name, None)

    def __del__(self):
        self.close()
