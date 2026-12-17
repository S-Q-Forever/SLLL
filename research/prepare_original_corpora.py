"""Prepare independent Leipzig news corpora and fresh per-language V51 BPEs.

No paired rows, dictionaries, embeddings, or pretrained tokenizer are loaded.
Existing held-out texts are used only for exclusion. URL groups do not cross
new splits. Latin-script filtering is measurable, not a language-purity claim.
"""
from __future__ import annotations
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_key] = "4"
import argparse
from array import array
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import tarfile
import unicodedata
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

ROOT = Path(__file__).resolve().parents[1]
SPECIALS = ["<pad>", "<mask>", "<bos>", "<eos>", "<unk>"]
URL = re.compile(r"https?://\S+|www\.\S+")
HTML = re.compile(r"<[^>]+>")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
DIGITS = re.compile(r"\d+(?:[.,:/-]\d+)*")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def identity(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def normalization_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def legacy_clean(text):
    return re.sub(r"\s+", " ", CONTROL.sub(" ", HTML.sub(" ", URL.sub(" ", text)))).strip()


def clean_text(text):
    text = unicodedata.normalize("NFC", legacy_clean(text))
    if not 10 <= len(text) <= 500:
        return None, "length_outside_10_500"
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 5:
        return None, "fewer_than_5_letters"
    latin = sum("LATIN" in unicodedata.name(char, "") for char in letters)
    if latin / len(letters) < .95:
        return None, "latin_letter_fraction_below_0.95"
    return text, None


@dataclass(slots=True)
class Record:
    sid: int
    text: str
    exact: str
    norm: str
    template: str | None
    group: str = ""


def parse_source_links(path):
    """Leipzig inv_so columns are SOURCE_ID, SENTENCE_ID (not the reverse)."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 2:
                raise ValueError(f"{path}:{number}: expected source_id<TAB>sentence_id")
            try:
                source, sentence = map(int, fields)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: noninteger source link") from exc
            if source <= 0 or sentence <= 0:
                raise ValueError(f"{path}:{number}: source IDs must be positive")
            yield source, sentence


def canonical_url(value):
    parts = urlsplit(value.strip())
    query = [(key, val) for key, val in parse_qsl(parts.query, keep_blank_values=True)
             if not key.casefold().startswith("utm_") and key.casefold() not in {"fbclid", "gclid"}]
    return urlunsplit((parts.scheme.casefold(), parts.netloc.casefold(), parts.path,
                      urlencode(query), ""))


def read_sources(path):
    sources = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 2:
                raise ValueError(f"Malformed source row in {path}")
            source = int(fields[0])
            if source in sources or source <= 0:
                raise ValueError("Duplicate/invalid source ID")
            sources[source] = canonical_url(fields[1])
    return sources


def extract_package(raw, package):
    directory = raw / package
    needed = {package + "-" + suffix + ".txt" for suffix in ("sentences", "sources", "inv_so", "meta")}
    directory.mkdir(exist_ok=True)
    with tarfile.open(raw / (package + ".tar.gz"), "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if name not in needed:
                continue
            if not member.isfile():
                raise ValueError("Expected regular corpus files")
            target = directory / name
            if target.exists():
                if target.stat().st_size != member.size:
                    raise ValueError(f"Incomplete preexisting extraction: {target}")
                needed.remove(name)
                continue
            with archive.extractfile(member) as source, target.open("xb") as destination:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    destination.write(block)
            needed.remove(name)
    if needed:
        raise ValueError(f"Archive missing expected files: {needed}")
    return directory


def file_language(path):
    name = path.name.casefold()
    if "eng_latn" in name:
        return "en"
    if "deu_latn" in name:
        return "de"
    # Joint-tokenizer legacy filenames identify the language after the pair.
    match = re.search(r"(?:en_de|en_fr|en_zh)_(en|de)_(?:valid|val|test)", name)
    if match:
        return match.group(1)
    match = re.match(r"(en|de)_(?:valid|val|test)", name)
    if match:
        return match.group(1)
    if "english" in (part.casefold() for part in path.parts):
        return "en"
    if "german" in (part.casefold() for part in path.parts):
        return "de"
    return None


def collect_exclusions(project_roots):
    exclusions = {lang: {"exact": set(), "norm": set()} for lang in ("en", "de")}
    audit = []
    seen = set()
    for project in project_roots:
        for directory in (project / "data", project / "eval_data"):
            if not directory.is_dir():
                continue
            for path in sorted(directory.rglob("*")):
                if not path.is_file() or path.suffix not in {".txt", ".jsonl"}:
                    continue
                name = path.name.casefold()
                if not (re.search(r"(?:^|[_\-.])(valid|val|test)(?:[_\-.]|$)", name) or name.startswith("flores")):
                    continue
                lang = file_language(path)
                if lang is None or path.resolve() in seen:
                    continue
                seen.add(path.resolve())
                counts = Counter()
                with path.open(encoding="utf-8-sig") as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        counts["rows"] += 1
                        if path.suffix == ".txt":
                            row = {"text": line.strip()}
                        else:
                            row = json.loads(line)
                        if isinstance(row, dict) and isinstance(row.get("text_sha256"), str):
                            value = row["text_sha256"]
                            if not re.fullmatch("[0-9a-f]{64}", value):
                                raise ValueError("Malformed heldout text hash")
                            exclusions[lang]["exact"].add(value)
                            counts["hashes"] += 1
                        if isinstance(row, dict) and isinstance(row.get("text"), str):
                            text = row["text"].strip()
                            for value in {text, legacy_clean(text), unicodedata.normalize("NFC", legacy_clean(text))}:
                                exclusions[lang]["exact"].add(digest(value))
                                exclusions[lang]["norm"].add(normalization_key(value))
                            counts["texts"] += 1
                audit.append({"language": lang, **identity(path), **counts,
                              "purpose": "exclusion only; pair IDs and alignment ignored"})
    if any(not values["norm"] for values in exclusions.values()):
        raise ValueError("Expected original heldout text exclusions for both languages")
    return exclusions, audit


def legacy_blocked_urls(legacy, language, exclusions):
    iso = {"en": "eng", "de": "deu"}[language]
    package = iso + "_news_2023_100K"
    directory = legacy / "data" / "raw" / iso / package
    sources = read_sources(directory / (package + "-sources.txt"))
    blocked_ids = set()
    with (directory / (package + "-sentences.txt")).open(encoding="utf-8-sig") as stream:
        for line in stream:
            sid, text = line.rstrip("\r\n").split("\t", 1)
            text = legacy_clean(text)
            if digest(text) in exclusions["exact"] or normalization_key(text) in exclusions["norm"]:
                blocked_ids.add(int(sid))
    blocked_urls = {sources[source] for source, sid in parse_source_links(directory / (package + "-inv_so.txt"))
                    if sid in blocked_ids}
    return blocked_urls, {"heldout_legacy_sentence_ids": len(blocked_ids), "blocked_source_urls": len(blocked_urls)}


def read_corpus(directory, exclusions):
    package = directory.name
    records, counts = [], Counter()
    seen_exact, seen_norm, sids = set(), set(), set()
    with (directory / (package + "-sentences.txt")).open(encoding="utf-8-sig") as stream:
        for line in stream:
            counts["raw_rows"] += 1
            sid, text = line.rstrip("\r\n").split("\t", 1)
            sid = int(sid)
            if sid <= 0 or sid in sids:
                raise ValueError("Invalid or duplicate raw sentence ID")
            sids.add(sid)
            text, reason = clean_text(text)
            if reason:
                counts[reason] += 1
                continue
            exact, norm = digest(text), normalization_key(text)
            if exact in exclusions["exact"] or norm in exclusions["norm"]:
                counts["locked_heldout_text_excluded"] += 1
                continue
            if exact in seen_exact:
                counts["exact_duplicates"] += 1
                continue
            if norm in seen_norm:
                counts["normalized_duplicates"] += 1
                continue
            seen_exact.add(exact); seen_norm.add(norm)
            template = DIGITS.sub("<num>", norm) if DIGITS.search(norm) else None
            records.append(Record(sid, text, exact, norm, template))
    counts["retained_before_cross_language_and_url_checks"] = len(records)
    return records, dict(counts)


def remove_cross_language_shared(corpora):
    if set(corpora) != {"en", "de"}:
        raise ValueError("Expected independently collected English and German corpora")
    shared = {row.norm for row in corpora["en"]} & {row.norm for row in corpora["de"]}
    templates = {row.template for row in corpora["en"] if row.template is not None} & {
        row.template for row in corpora["de"] if row.template is not None}
    output, counts = {}, {}
    for lang, rows in corpora.items():
        output[lang] = [row for row in rows if row.norm not in shared and row.template not in templates]
        counts[lang] = len(rows) - len(output[lang])
    return output, {"shared_normalized_strings": len(shared), "shared_numeric_templates": len(templates),
                    "removed_rows": counts, "use": "surface exclusion only, never translation pairs or anchors"}


def group_sources(records, directory, blocked_urls):
    """Union all sentences connected by any canonical source URL."""
    parent = array("i", range(len(records)))
    keys = ["z:" + row.exact for row in records]
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            if a > b:
                a, b = b, a
            parent[b] = a
            keys[a] = min(keys[a], keys[b])
    package = directory.name
    sources = read_sources(directory / (package + "-sources.txt"))
    row_index = {row.sid: index for index, row in enumerate(records)}
    normalized_index = {row.norm: index for index, row in enumerate(records)}
    # Deduplication must not discard provenance. Every raw occurrence of a
    # retained normalized sentence contributes source URLs, including aliases
    # removed before splitting. Do not reapply script/length filters to aliases.
    alias_rows = 0
    with (directory / (package + "-sentences.txt")).open(encoding="utf-8-sig") as stream:
        for line in stream:
            sid, text = line.rstrip("\r\n").split("\t", 1)
            sid = int(sid)
            key = normalization_key(unicodedata.normalize("NFC", legacy_clean(text)))
            index = normalized_index.get(key)
            if index is not None:
                alias_rows += int(sid not in row_index)
                row_index[sid] = index
    first_by_url, blocked, linked = {}, set(), set()
    for source, sid in parse_source_links(directory / (package + "-inv_so.txt")):
        if source not in sources:
            raise ValueError("inv_so references nonexistent source ID; check column order")
        index = row_index.get(sid)
        if index is None:
            continue
        url = sources[source]
        linked.add(index)
        root = find(index)
        keys[root] = min(keys[root], "u:" + digest(url))
        if url in first_by_url:
            union(index, first_by_url[url])
        else:
            first_by_url[url] = index
        if url in blocked_urls:
            blocked.add(index)
    blocked_roots = {find(index) for index in blocked}
    output = []
    for index, row in enumerate(records):
        root = find(index)
        if root not in blocked_roots:
            row.group = digest(keys[root])
            output.append(row)
    return output, {"canonical_source_urls": len(first_by_url), "rows_with_source_link": len(linked),
        "duplicate_normalized_source_alias_rows_attached": alias_rows,
        "rows_without_source_link": len(records) - len(linked),
        "locked_heldout_url_component_rows_excluded": len(records) - len(output),
        "source_components": len({row.group for row in output}),
        "inv_so_column_order": ["source_id", "sentence_id"],
        "url_normalization": "lowercase scheme/host; remove fragment and utm_*/fbclid/gclid query keys"}


def split_grouped(records, train_count, valid_count, test_count, seed):
    if any(type(n) is not int or n < 1 for n in (train_count, valid_count, test_count)):
        raise ValueError("Positive exact split quotas required")
    groups = {}
    for row in records:
        if not row.group:
            raise ValueError("Each record needs a source group before splitting")
        groups.setdefault(row.group, []).append(row)
    available = sorted(groups, key=lambda group: digest(f"{seed}|{group}"))
    result = {}
    for split, count in (("valid", valid_count), ("test", test_count), ("train", train_count)):
        selected, remaining, unused = [], count, []
        for group in available:
            values = groups[group]
            if len(values) <= remaining:
                selected.extend(values)
                remaining -= len(values)
            else:
                unused.append(group)
        if remaining:
            raise ValueError(f"Cannot meet {split} quota with intact groups: missing {remaining}")
        random.Random(f"{seed}|{split}").shuffle(selected)
        result[split] = selected
        available = unused
    return result


def build_tokenizer(texts):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, decoders, trainers
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=8192, min_frequency=2,
        special_tokens=SPECIALS, show_progress=False)
    tokenizer.train_from_iterator((text.strip() for text in texts), trainer=trainer)
    if [tokenizer.token_to_id(token) for token in SPECIALS] != list(range(5)):
        raise ValueError("Unexpected V51 special-token IDs")
    return tokenizer


def write_language(language, splits, out, seed, corpus_audit, inputs):
    data, tokenizers = out / "data", out / "tokenizers"
    data.mkdir(exist_ok=True); tokenizers.mkdir(exist_ok=True)
    tok_path = tokenizers / (language + "_bpe8192.json")
    if tok_path.exists() or any(data.glob(language + "_*")):
        raise FileExistsError(f"Refusing to overwrite existing {language} outputs")
    print(json.dumps({"event": "bpe_training", "language": language, "train_rows": len(splits["train"])}), flush=True)
    tokenizer = build_tokenizer(row.text for row in splits["train"])
    tokenizer.save(str(tok_path))
    if tokenizer.get_vocab_size() != 8192:
        raise ValueError("Expected full 8192 vocabulary at the requested corpus scale")
    statistics, files = {}, {}
    for split in ("train", "valid", "test"):
        text_path, json_path = data / f"{language}_{split}.txt", data / f"{language}_{split}.jsonl"
        counts = Counter(); rows = splits[split]
        with text_path.open("x", encoding="utf-8") as text_file, json_path.open("x", encoding="utf-8") as json_file:
            for start in range(0, len(rows), 1024):
                batch = rows[start:start + 1024]
                encodings = tokenizer.encode_batch([row.text for row in batch], add_special_tokens=False)
                for row, encoding in zip(batch, encodings):
                    ids = encoding.ids
                    if not ids or any(token < 4 for token in ids):
                        raise ValueError("Invalid content token or embedded special token")
                    counts["full_bpe_content_tokens"] += len(ids)
                    counts["truncated_rows"] += int(len(ids) > 250)
                    ids = ids[:250]
                    counts["model_content_tokens"] += len(ids)
                    counts["unk_content_tokens"] += ids.count(4)
                    counts["characters"] += len(row.text)
                    counts["whitespace_token_estimate"] += len(row.text.split())
                    value = {"input_ids": [2] + ids + [3], "text_sha256": row.exact,
                             "source_group_id": row.group}
                    if split != "train":
                        value["text"] = row.text
                    text_file.write(row.text + "\n")
                    json_file.write(json.dumps(value, ensure_ascii=False) + "\n")
        statistics[split] = {"rows": len(rows), "source_groups": len({row.group for row in rows}), **counts}
        files[text_path.name], files[json_path.name] = identity(text_path), identity(json_path)
    checks = {}
    for index, a in enumerate(("train", "valid", "test")):
        for b in ("train", "valid", "test")[index + 1:]:
            checks[a + "_" + b] = {"exact": len({r.exact for r in splits[a]} & {r.exact for r in splits[b]}),
                "normalized": len({r.norm for r in splits[a]} & {r.norm for r in splits[b]}),
                "source_group": len({r.group for r in splits[a]} & {r.group for r in splits[b]})}
    if any(value for check in checks.values() for value in check.values()):
        raise ValueError("Internal split overlap")
    sample_path = data / (language + "_language_sample.jsonl")
    sample_seed = seed + 99
    with sample_path.open("x", encoding="utf-8") as stream:
        for row in random.Random(sample_seed).sample(splits["train"], min(32, len(splits["train"]))):
            stream.write(json.dumps({"text": row.text, "text_sha256": row.exact,
                "declared_source_language": language, "sample_seed": sample_seed}, ensure_ascii=False) + "\n")
    files[sample_path.name] = identity(sample_path)
    manifest = {"schema_version": 1, "status": "frozen_ready", "language": language,
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": seed,
        "builder": identity(__file__), "source_inputs": inputs, "corpus_preparation": corpus_audit,
        "statistics": statistics, "split_overlap": checks, "tokenizer": identity(tok_path),
        "bpe": {"algorithm": "BPE", "normalizer": "NFC", "pre_tokenizer": "ByteLevel add_prefix_space=False",
            "decoder": "ByteLevel", "vocab_size": 8192, "min_frequency": 2, "special_tokens": SPECIALS,
            "initial_alphabet_added": False, "fit_data": "this language's new train text only",
            "pretrained_assets_loaded": False, "max_model_content_tokens": 250},
        "information_conditions": {"parallel_training": False, "dictionary": False, "external_pretraining": False,
            "independent_language_sampling": True, "language_purity_verified": False,
            "language_purity_limit": "Declared Leipzig language plus Latin-script threshold; foreign-language Latin sentences and translated news reuse may remain."},
        "outputs": files}
    path = data / (language + "_manifest.json")
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "language_frozen", "language": language, "manifest": str(path),
                      "statistics": statistics}), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "research/restart_original_20261214")
    parser.add_argument("--legacy-root", type=Path, default=Path("D:/SLLL"))
    parser.add_argument("--train-count", type=int, default=500000)
    parser.add_argument("--valid-count", type=int, default=5000)
    parser.add_argument("--test-count", type=int, default=5000)
    args = parser.parse_args(); out = args.root.resolve(); raw = out / "raw"
    if (out / "data").exists() or (out / "tokenizers").exists():
        raise FileExistsError("New preparation output directories must not exist")
    roots = sorted(path for path in args.legacy_root.parent.glob("SLLL*") if path.is_dir())
    exclusions, exclusion_audit = collect_exclusions(roots)
    corpora, reports, directories = {}, {}, {}
    for lang, iso in (("en", "eng"), ("de", "deu")):
        directory = extract_package(raw, iso + "_news_2023_1M")
        directories[lang] = directory
        corpora[lang], reports[lang] = read_corpus(directory, exclusions[lang])
        print(json.dumps({"event": "read_corpus", "language": lang, "counts": reports[lang]}), flush=True)
    corpora, shared = remove_cross_language_shared(corpora)
    for lang in ("en", "de"):
        blocked, report = legacy_blocked_urls(args.legacy_root, lang, exclusions[lang])
        corpora[lang], groups = group_sources(corpora[lang], directories[lang], blocked)
        reports[lang].update({"legacy_url_exclusion": report, "source_grouping": groups,
                              "remaining_candidates": len(corpora[lang])})
    selected = {lang: split_grouped(corpora[lang], args.train_count, args.valid_count, args.test_count,
                                    {"en": 2026121401, "de": 2026121402}[lang]) for lang in ("en", "de")}
    # Release unselected candidate text before BPE training.
    del corpora
    report = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "preparing", "original_local_scale": "100000 raw news sentences per language; no preexisting 1M corpus found",
        "download": json.loads((raw / "download_manifest.json").read_text(encoding="utf-8")),
        "exclusion_inputs": exclusion_audit, "cross_language_surface_exclusion": shared,
        "corpora": reports, "script_filter": {"min_latin_fraction_among_letters": .95, "min_letters": 5},
        "languages": {}, "near_duplicate_paraphrase_detection": False}
    audit_path = out / "data_audit.json"
    audit_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for lang in ("en", "de"):
        directory = directories[lang]
        manifest = write_language(lang, selected[lang], out, {"en": 2026121401, "de": 2026121402}[lang],
            reports[lang], {p.name: identity(p) for p in sorted(directory.glob("*.txt"))})
        report["languages"][lang] = {"manifest": identity(out / "data" / (lang + "_manifest.json")),
                                     "statistics": manifest["statistics"]}
        audit_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        del selected[lang]
    report["status"] = "frozen_ready"
    audit_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
