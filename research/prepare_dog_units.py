"""Validate existing Dog-HuBERT units and export opaque integer sequences.

No encoder is run here. Activity/environment labels stay in a separate sidecar;
they are not translations and never determine the training tokens.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import wave

ROOT = Path(__file__).resolve().parents[1]


def identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def validate_units(row, codebook_size=250):
    """Return validated RLE units, durations in frames, and original frames."""
    if not isinstance(row, dict):
        raise ValueError("Each input row must be an object")
    tokens, runs, raw = (row.get(key) for key in ("tokens", "run_lengths", "raw_tokens"))
    if any(not isinstance(value, list) or not value for value in (tokens, runs, raw)):
        raise ValueError("tokens, run_lengths and raw_tokens must be nonempty lists")
    if len(tokens) != len(runs):
        raise ValueError("RLE token/run count mismatch")
    if any(type(value) is not int or not 0 <= value < codebook_size
           for value in tokens + raw):
        raise ValueError("Unit IDs must be integers inside the single codebook")
    if any(type(value) is not int or value < 1 for value in runs):
        raise ValueError("Run lengths must be positive integers")
    if sum(runs) != len(raw):
        raise ValueError("Run lengths do not cover the original frames")
    if any(left == right for left, right in zip(tokens, tokens[1:])):
        raise ValueError("Adjacent equal tokens violate the RLE contract")
    offset = 0
    for token, length in zip(tokens, runs):
        if any(value != token for value in raw[offset:offset + length]):
            raise ValueError("RLE expansion differs from raw_tokens")
        offset += length
    return tokens, runs, raw


def prepare(train, valid, out, tokenizer_script=None, encoder=None, quantizer=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    sources = {"train": Path(train), "valid": Path(valid)}
    records, statistics, hashes = {}, {}, {}
    for split, path in sources.items():
        records[split], hashes[split] = [], set()
        counts = Counter()
        samples = set()
        activities, environments = Counter(), Counter()
        with path.open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                row = json.loads(line)
                tokens, runs, raw = validate_units(row)
                sample = row.get("sample_id")
                if not isinstance(sample, str) or not sample.strip() or sample in samples:
                    raise ValueError(f"Invalid/duplicate sample_id at {split}:{line_number}")
                if row.get("split") != split:
                    raise ValueError(f"Split field mismatch at {split}:{line_number}")
                samples.add(sample)
                audio_value = row.get("audio_path")
                if not isinstance(audio_value, str) or not audio_value:
                    raise ValueError("Missing audio_path")
                audio = identity(audio_value)
                with wave.open(audio["path"], "rb") as wav:
                    rate, frames = wav.getframerate(), wav.getnframes()
                    channels, sample_width = wav.getnchannels(), wav.getsampwidth()
                if rate != 16000 or channels != 1 or sample_width != 2 or frames <= 0:
                    raise ValueError("Expected nonempty 16 kHz mono 16-bit WAV")
                expected_frames = max(0, 1 + (frames - 400) // 320)
                if len(raw) != expected_frames:
                    raise ValueError("Acoustic frame count does not match WAV length / Dog-HuBERT convolution")
                hashes[split].add(audio["sha256"])
                starts, frame = [], 0
                for run in runs:
                    starts.append(frame)
                    frame += run
                records[split].append({
                    "input_ids": [2] + [value + 4 for value in tokens] + [3],
                    "provenance": {
                        "sequence_id": f"{split}:{sample}", "source_id": audio["sha256"],
                        "modality": "dog_audio", "input_kind": "precomputed_acoustic_units",
                        "unit_family": "Dog-HuBERT-layer11-kmeans250", "codebook": 0,
                        "audio": audio, "duration_seconds": frames / rate,
                        "sample_rate": rate, "raw_frame_count": len(raw),
                        "frame_stride_samples": 320, "frame_start_indices": starts,
                        "receptive_field_samples": 400,
                        "run_lengths": runs, "group_id": None,
                    },
                    "labels": {"sequence_id": f"{split}:{sample}",
                               "activity": row.get("activity"),
                               "environment": row.get("environment")},
                })
                counts.update({"sequences": 1, "raw_frames": len(raw),
                               "rle_units": len(tokens), "audio_samples": frames})
                activities[str(row.get("activity"))] += 1
                environments[str(row.get("environment"))] += 1
        if not records[split]:
            raise ValueError(f"Empty {split} corpus")
        statistics[split] = {**counts, "duration_seconds": counts["audio_samples"] / 16000,
                             "unique_audio_sha256": len(hashes[split]),
                             "activities": dict(activities), "environments": dict(environments)}
    overlap = hashes["train"] & hashes["valid"]
    if overlap:
        raise ValueError(f"Exact audio overlap across splits: {len(overlap)}")
    out.mkdir(parents=True)
    for split, rows in records.items():
        for suffix, field in (("train", "input_ids"), ("provenance", "provenance"),
                              ("labels", "labels")):
            name = f"{split}.jsonl" if suffix == "train" else f"{split}.{suffix}.jsonl"
            with (out / name).open("w", encoding="utf-8") as stream:
                for row in rows:
                    value = {"input_ids": row[field]} if field == "input_ids" else row[field]
                    stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    manifest = {
        "schema_version": 1, "status": "prepared_not_semantically_aligned",
        "source_files": {key: identity(path) for key, path in sources.items()},
        "adapter": identity(__file__), "statistics": statistics,
        "encoding": {"codebook_size": 250, "codebooks": 1, "id_offset": 4,
                     "bos": 2, "eos": 3, "unit_family": "Dog-HuBERT-layer11-kmeans250",
                     "temporal_stride_ms": 20, "rle": True,
                     "receptive_field_samples": 400,
                     "timing_note": "Frame indices/stride only; no word boundaries or exact phonetic timestamps inferred."},
        "provenance_assets": {key: identity(path) for key, path in
                              (("tokenizer_script", tokenizer_script), ("encoder", encoder),
                               ("quantizer", quantizer)) if path is not None},
        "tokenization_reexecuted": False,
        "exact_audio_train_valid_overlap": 0,
        "strict_generalization_evaluation_ready": False,
        "missing_group_metadata": ["dog_id", "original_recording_id", "session_id"],
        "limitations": [
            "Existing split is preserved; disjoint audio hashes do not establish disjoint dogs or recordings.",
            "Activity/environment are contextual labels, not human translations of acoustic units.",
            "Pretrained acoustic model is an additional resource; training overlap is unverified.",
            "Human speech/background content has not been annotated or excluded.",
        ],
    }
    manifest["outputs"] = {path.name: identity(path) for path in sorted(out.glob("*.jsonl"))}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="D:/SLLL_V3/data/barkopedia/train.jsonl")
    parser.add_argument("--valid", default="D:/SLLL_V3/data/barkopedia/valid.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokenizer-script")
    parser.add_argument("--encoder")
    parser.add_argument("--quantizer")
    args = parser.parse_args()
    result = prepare(args.train, args.valid, args.out, args.tokenizer_script, args.encoder, args.quantizer)
    print(json.dumps({"statistics": result["statistics"], "status": result["status"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
