"""Merge observed OBIMD SubLabel identities using supplied monolingual Label classes.

This is a stronger expert-information condition than the SubLabel pilot. No
modern-reference file is accepted or opened. Existing fragment boundaries and
BOS/EOS positions are retained exactly; target text and its IDs are reused.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random


def identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def merge_sequences(rows, source_sidecar, seed=2042):
    """Pure transform: each output row corresponds to exactly one input fragment."""
    sequences, source_counts = [], Counter()
    for row_number, row in enumerate(rows, 1):
        ids = row.get("input_ids") if isinstance(row, dict) else None
        if (not isinstance(ids, list) or len(ids) < 3
                or any(type(token) is not int for token in ids)
                or ids[0] != 2 or ids[-1] != 3
                or any(token < 4 for token in ids[1:-1])):
            raise ValueError(f"Row {row_number}: expected BOS=2, content IDs >=4, EOS=3")
        sequences.append(ids)
        source_counts.update(ids[1:-1])
    if not sequences:
        raise ValueError("Empty source corpus")
    old_to_main, members = {}, defaultdict(set)
    for token in source_counts:
        entry = source_sidecar.get(str(token))
        if not isinstance(entry, dict):
            raise ValueError(f"Source token {token} has no sidecar entry")
        main, sub, mains = entry.get("main_uid"), entry.get("sub_uid"), entry.get("main_uids")
        if (not isinstance(main, str) or not main or main != main.strip()
                or not isinstance(sub, str) or not sub or sub != sub.strip()
                or mains != [main]):
            raise ValueError(f"Source token {token} lacks one consistent observed main UID")
        old_to_main[token] = main
        members[main].add(sub)
    # IDs are chosen entirely within the source side, without target/reference access.
    mains = sorted(members)
    shuffled_ids = list(range(4, len(mains) + 4))
    random.Random(seed).shuffle(shuffled_ids)
    main_to_id = dict(zip(mains, shuffled_ids))
    output = [{"input_ids": [2] + [main_to_id[old_to_main[token]] for token in ids[1:-1]] + [3]}
              for ids in sequences]
    merged_counts = Counter()
    for token, count in source_counts.items():
        merged_counts[main_to_id[old_to_main[token]]] += count
    sidecar = {str(main_to_id[main]): {"sub_uid": main, "main_uid": main, "main_uids": [main]}
               for main in mains}
    lengths = Counter(len(ids) - 2 for ids in sequences)
    summary = {
        "rows_before": len(sequences), "rows_after": len(output),
        "content_tokens_before": sum(source_counts.values()),
        "content_tokens_after": sum(merged_counts.values()),
        "vocabulary_before": len(source_counts), "vocabulary_after": len(merged_counts),
        "types_at_least_20_before": sum(count >= 20 for count in source_counts.values()),
        "types_at_least_20_after": sum(count >= 20 for count in merged_counts.values()),
        "main_classes_with_multiple_observed_sub_uids": sum(len(group) > 1 for group in members.values()),
        "sub_uid_count_per_main_histogram": dict(sorted(Counter(map(len, members.values())).items())),
        "unchanged_fragment_content_length_histogram": dict(sorted(lengths.items())),
        "token_counts_before": {str(token): count for token, count in sorted(source_counts.items())},
        "token_counts_after": {str(token): count for token, count in sorted(merged_counts.items())},
        "old_source_token_to_main_token": {str(token): main_to_id[main] for token, main in sorted(old_to_main.items())},
    }
    assert summary["content_tokens_before"] == summary["content_tokens_after"]
    assert all(len(before) == len(after["input_ids"]) for before, after in zip(sequences, output))
    return output, sidecar, summary


def prepare(source_train, source_sidecar, target_train, target_sidecar, output):
    paths = [Path(path).resolve() for path in (source_train, source_sidecar, target_train, target_sidecar)]
    source_train, source_sidecar, target_train, target_sidecar = paths
    with source_train.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    mapped, source_info, summary = merge_sequences(rows, read_json(source_sidecar)["source"])
    # Target symbols are copied only for later scoring; they never enter the transform.
    target_info = read_json(target_sidecar)["target"]
    if not isinstance(target_info, dict) or not target_info:
        raise ValueError("Target sidecar must contain the reused target vocabulary")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    with (output / "source_train.jsonl").open("x", encoding="utf-8") as stream:
        for row in mapped:
            stream.write(json.dumps(row) + "\n")
    (output / "sidecar.json").write_text(json.dumps({"source": source_info, "target": target_info},
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "status": "complete",
        "diagnostic": "observed_monolingual_OBIMD_main_class_merge",
        "stronger_information_condition": True,
        "expert_information": "OBIMD Label main classes merge observed SubLabel variants; this adds monolingual expert class equivalence beyond the SubLabel pilot.",
        "modern_reference_file_read": False, "cross_side_dictionary_used": False,
        "source_id_assignment": {"seed": 2042, "method": "sorted observed main UIDs, independently shuffled consecutive IDs starting at 4"},
        "context_policy": "One output row per input fragment, same content length and BOS/EOS; no concatenation, deletion or contexts across existing gaps.",
        "source_training_unit": "observed main UID",
        "sidecar_compatibility": "sub_uid equals main_uid for the existing evaluator; these are main classes, not original SubLabel variants.",
        "target_training_reused_without_change": identity(target_train),
        "inputs": {name: identity(path) for name, path in zip(
            ["source_train", "source_sidecar", "target_train", "target_sidecar"], paths)},
        "builder": identity(__file__), "counts": summary,
        "outputs": {name: identity(output / name) for name in ["source_train.jsonl", "sidecar.json"]},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source_train", "source_sidecar", "target_train", "target_sidecar", "out"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.source_train, args.source_sidecar, args.target_train, args.target_sidecar, args.out)
    print(json.dumps({key: value for key, value in manifest["counts"].items()
        if key not in {"token_counts_before", "token_counts_after", "old_source_token_to_main_token"}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
