"""Prepare unpaired OBIMD SubLabel sequences and the fixed Shijing text corpus.

The builder never opens the modern-reading reference file. SubLabel identity
is preserved; Label observations are exported only to a scoring sidecar.
Every discontinuity ends a sequence before cooccurrence can be computed.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "research" / "oracle_20261214"


def identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def split_inscription_group(characters):
    """Return eligible contiguous character-record fragments and cleaning counts."""
    counts = Counter()
    if not isinstance(characters, list):
        counts["invalid_character_list_groups"] += 1
        return [], counts
    counts["selected_group_characters_seen"] += len(characters)
    if not characters:
        counts["empty_character_list_groups"] += 1
        return [], counts
    orders = []
    for character in characters:
        if not isinstance(character, dict):
            counts["nondict_character_entries"] += 1
            continue
        order = character.get("OrderNumber")
        if type(order) is not int or order < 0:
            counts["invalid_order_entries"] += 1
        else:
            orders.append(order)
    if counts["nondict_character_entries"] or counts["invalid_order_entries"]:
        counts["invalid_order_groups_skipped"] += 1
        return [], counts
    if len(orders) != len(set(orders)):
        counts["duplicate_order_groups_skipped"] += 1
        counts["duplicate_order_entries"] += len(orders) - len(set(orders))
        return [], counts
    ordered = sorted(characters, key=lambda character: character["OrderNumber"])
    counts["groups_with_nonzero_start_order"] += int(ordered[0]["OrderNumber"] != 0)
    fragments, current, previous = [], [], None

    def flush():
        nonlocal current
        if len(current) >= 2:
            fragments.append(current)
            counts["retained_fragments"] += 1
            counts["retained_content_tokens"] += len(current)
        elif current:
            counts["singleton_fragments_dropped"] += 1
        current = []

    for character in ordered:
        order = character["OrderNumber"]
        if previous is not None and order != previous + 1:
            counts["order_gap_boundaries"] += 1
            counts["missing_order_positions"] += order - previous - 1
            flush()
        previous = order
        seat = character.get("SeatFont")
        sub = character.get("SubLabel")
        valid_seat = type(seat) is int and seat == 0
        valid_sub = isinstance(sub, str) and bool(sub.strip()) and sub == sub.strip()
        if not valid_seat:
            counts["seatfont_boundary_positions"] += 1
            if type(seat) is not int:
                counts["seatfont_field_anomalies"] += 1
        if not valid_sub:
            counts["empty_or_invalid_sublabel_boundary_positions"] += 1
            if sub is not None and not isinstance(sub, str):
                counts["sublabel_type_anomalies"] += 1
            if isinstance(sub, str) and sub != sub.strip():
                counts["sublabel_whitespace_anomalies"] += 1
        if not valid_seat or not valid_sub:
            counts["excluded_character_positions"] += 1
            flush()
            continue
        # Label and Mark never determine token identity or adjacency.
        current.append(character)
    flush()
    counts["valid_order_groups_processed"] += 1
    return fragments, counts


def extract_oracle(records):
    if not isinstance(records, list):
        raise ValueError("OBIMD input must be a list of records")
    counts, categories = Counter(records_total=len(records)), Counter()
    seen_names, duplicate_names = set(), []
    sequences, labels = [], defaultdict(set)
    for record in records:
        if not isinstance(record, dict):
            counts["nondict_records_skipped"] += 1
            continue
        name = record.get("RubbingName")
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            counts["invalid_rubbing_name_records_skipped"] += 1
            continue
        if name in seen_names:
            counts["duplicate_rubbing_name_records_skipped"] += 1
            if len(duplicate_names) < 20:
                duplicate_names.append(name)
            continue
        seen_names.add(name)
        groups = record.get("RecordUtilSentenceGroupVoList")
        if not isinstance(groups, list):
            counts["invalid_group_list_records_skipped"] += 1
            continue
        counts["unique_records_processed"] += 1
        retained_for_record = 0
        for group in groups:
            counts["groups_seen"] += 1
            if not isinstance(group, dict):
                counts["nondict_groups_skipped"] += 1
                continue
            category = group.get("GroupCategory")
            categories[str(category)] += 1
            if not isinstance(category, str):
                counts["invalid_category_groups_skipped"] += 1
                continue
            if not category.startswith("InscriptionSentence"):
                counts["non_inscription_groups_excluded"] += 1
                continue
            counts["inscription_groups_selected"] += 1
            fragments, group_counts = split_inscription_group(group.get("RecordUtilOracleCharVoList"))
            counts.update(group_counts)
            for fragment in fragments:
                tokens = []
                for character in fragment:
                    sub = character["SubLabel"]
                    tokens.append(sub)
                    observed = character.get("Label")
                    if isinstance(observed, str) and observed.strip() and observed == observed.strip():
                        labels[sub].add(observed)
                    else:
                        counts["missing_or_invalid_observed_label_positions"] += 1
                    labels.setdefault(sub, set())
                sequences.append(tokens)
                retained_for_record += 1
        counts["records_with_retained_fragments"] += int(retained_for_record > 0)
    counts["unique_rubbing_names_seen"] = len(seen_names)
    return sequences, labels, {"counts": dict(counts), "group_categories": dict(categories),
                               "duplicate_rubbing_names_first20": duplicate_names}


def is_cjk(character):
    code = ord(character)
    return (0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF
            or 0x20000 <= code <= 0x2EE5F or 0x2F800 <= code <= 0x2FA1F or 0x30000 <= code <= 0x323AF)


def split_classical_paragraph(text):
    """Any punctuation, whitespace or non-CJK symbol breaks the context."""
    fragments, current = [], []
    for character in text:
        if is_cjk(character):
            current.append(character)
        else:
            if current:
                fragments.append(current)
            current = []
    if current:
        fragments.append(current)
    return fragments


def extract_classical(records):
    if not isinstance(records, list):
        raise ValueError("Shijing must be a list of poems with content lists")
    sequences, counts = [], Counter(poems_total=len(records))
    for poem in records:
        if not isinstance(poem, dict):
            counts["nondict_poems_skipped"] += 1
            continue
        content = poem.get("content")
        if not isinstance(content, list):
            counts["invalid_content_poems_skipped"] += 1
            continue
        counts["poems_processed"] += 1
        for paragraph in content:
            if not isinstance(paragraph, str):
                counts["nonstring_content_items_skipped"] += 1
                continue
            counts["paragraphs_seen"] += 1
            counts["body_codepoints_seen"] += len(paragraph)
            counts["cjk_codepoints_seen"] += sum(map(is_cjk, paragraph))
            counts["noncjk_boundary_codepoints"] += sum(not is_cjk(char) for char in paragraph)
            for fragment in split_classical_paragraph(paragraph):
                if len(fragment) >= 2:
                    sequences.append(fragment)
                    counts["retained_fragments"] += 1
                    counts["retained_content_tokens"] += len(fragment)
                else:
                    counts["singleton_fragments_dropped"] += 1
    return sequences, {"counts": dict(counts)}


def anonymous_ids(tokens, seed):
    symbols = sorted(set(tokens))
    ids = list(range(4, len(symbols) + 4))
    random.Random(seed).shuffle(ids)
    return dict(zip(symbols, ids))


def corpus_summary(sequences, mapping):
    frequency = Counter(mapping[token] for sequence in sequences for token in sequence)
    lengths = Counter(map(len, sequences))
    return {"rows": len(sequences), "content_tokens": sum(frequency.values()), "vocabulary_size": len(mapping),
            "minimum_content_length": min(lengths) if lengths else None,
            "maximum_content_length": max(lengths) if lengths else None,
            "mean_content_length": sum(length * count for length, count in lengths.items()) / max(1, len(sequences)),
            "length_histogram": {str(length): count for length, count in sorted(lengths.items())},
            "token_frequencies": {str(token): count for token, count in sorted(frequency.items())},
            "repeated_sequence_rows": len(sequences) - len({tuple(sequence) for sequence in sequences})}


def write_training(path, sequences, mapping):
    with path.open("x", encoding="utf-8") as stream:
        for sequence in sequences:
            stream.write(json.dumps({"input_ids": [2] + [mapping[token] for token in sequence] + [3]}) + "\n")


def prepare(raw_dir, output):
    raw_dir, output = Path(raw_dir).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite a prepared corpus: {output}")
    oracle_path, classical_path = raw_dir / "obimd_data.json", raw_dir / "classical_shijing.json"
    # Deliberately exactly two input files: no reference table or alternate books.
    oracle_records = json.loads(oracle_path.read_text(encoding="utf-8-sig"))
    classical_records = json.loads(classical_path.read_text(encoding="utf-8-sig"))
    if len(classical_records) != 305:
        raise ValueError("The predeclared primary Shijing resource must contain 305 poems")
    oracle, labels, oracle_cleaning = extract_oracle(oracle_records)
    classical, classical_cleaning = extract_classical(classical_records)
    if not oracle or not classical:
        raise ValueError("Both corpora must contain eligible multi-token fragments")
    source_map = anonymous_ids((token for sequence in oracle for token in sequence), 42)
    target_map = anonymous_ids((token for sequence in classical for token in sequence), 43)
    source_sidecar = {}
    for sub, token in source_map.items():
        main_uids = sorted(labels[sub])
        source_sidecar[str(token)] = {"sub_uid": sub, "main_uid": main_uids[0] if len(main_uids) == 1 else None,
                                    "main_uids": main_uids}
    sidecar = {"source": source_sidecar,
               "target": {str(token): {"character": char} for char, token in target_map.items()}}
    summary_source, summary_target = corpus_summary(oracle, source_map), corpus_summary(classical, target_map)
    output.mkdir(parents=True)
    write_training(output / "oracle_train.jsonl", oracle, source_map)
    write_training(output / "classical_train.jsonl", classical, target_map)
    with (output / "sidecar.json").open("x", encoding="utf-8") as stream:
        json.dump(sidecar, stream, ensure_ascii=False, indent=2)
    manifest = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {"oracle": identity(oracle_path), "classical_primary": identity(classical_path)},
        "builder": identity(Path(__file__)), "source": summary_source, "target": summary_target,
        "oracle_cleaning": oracle_cleaning, "classical_cleaning": classical_cleaning,
        "sidecar_diagnostics": {"source_classes_multiple_observed_main_uids": sum(len(values) > 1 for values in labels.values()),
                                "source_classes_no_observed_main_uid": sum(len(values) == 0 for values in labels.values()),
                                "source_classes_single_main_uid": sum(len(values) == 1 for values in labels.values())},
        "protocol": {
            "source_identity": "SubLabel exactly; never merge by observed Label or modern reading",
            "source_records": "first occurrence of each nonempty RubbingName only; later duplicates skipped",
            "source_groups": "GroupCategory starts with InscriptionSentence; each selected group processed once",
            "source_order": "nonnegative integer OrderNumber, sorted; duplicate or invalid order skips entire group",
            "context_boundaries": "new record/group, any OrderNumber gap, SeatFont!=0 or invalid SeatFont, empty/invalid SubLabel",
            "unknown_policy": "distinct valid SubLabels remain distinct; missing identity ends the context and is never a shared UNK token",
            "target_identity": "CJK character as stored, with no simplified/traditional normalization",
            "classical_primary": "all 305 Shijing content fields only; title/chapter/section/translation excluded",
            "classical_boundaries": "each content list item and every non-CJK codepoint end a sequence",
            "minimum_content_length": 2, "training_format": "one fragment per JSONL row; only input_ids; BOS2/content IDs>=4/EOS3",
            "anonymous_ids": {"source_seed": 42, "target_seed": 43, "start_id": 4,
                              "separate_namespaces": True, "numeric_ID_equality_is_not_an_alignment_seed": True},
            "repeated_sentences": "retained as attested corpus frequency; only duplicate records are removed",
            "scoring_sidecar": "source sub_uid/main_uid/main_uids and target character; not an input to the integer-only fitter",
            "ambiguous_label_policy": "main_uid=null for zero or multiple observed main_uids; scorer excludes ambiguity",
            "modern_reference_file_read": False, "alternate_lunyu_mengzi_read_or_used": False,
            "parallel_training_or_cross_script_dictionary_used": False,
        },
        "outputs": {name: identity(output / name) for name in ("oracle_train.jsonl", "classical_train.jsonl", "sidecar.json")},
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_ROOT / "raw")
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT / "prepared")
    args = parser.parse_args(argv)
    result = prepare(args.raw_dir, args.out)
    print(json.dumps({"out": str(args.out.resolve()), "source": {key: result["source"][key] for key in ("rows", "content_tokens", "vocabulary_size")},
                      "target": {key: result["target"][key] for key in ("rows", "content_tokens", "vocabulary_size")},
                      "sidecar_diagnostics": result["sidecar_diagnostics"]}), flush=True)


if __name__ == "__main__":
    main()
