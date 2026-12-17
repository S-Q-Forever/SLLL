"""Stream WMT News Crawl document TSVs into isolated monolingual corpora.

Two complete gzip passes deliberately preserve heldout flags across document
aliases before sentence deduplication. No paired text, lexicon or pretrained
component is used. The retained SQLite database is the provenance sidecar.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import unicodedata

os.environ["RAYON_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from research.prepare_original_corpora import (  # frozen cleaning/tokenizer convention
    SPECIALS, clean_text, file_language, identity, legacy_clean, normalization_key,
)

SPLITS = ("train", "valid", "test")
BITS = {"train": 1, "valid": 2, "test": 4}
SEEDS = {"en": 2026121403, "de": 2026121404}


def sha(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def seeded_rank(digest: bytes, seed: int, purpose: str) -> bytes:
    return hashlib.sha256(f"{seed}:{purpose}:".encode("ascii") + digest).digest()[:16]


def document_split(digest: bytes, seed: int) -> str:
    # Uniform hash buckets, independent of date, input order and other language.
    bucket = int.from_bytes(seeded_rank(digest, seed, "document_partition"), "big") % 100
    return "train" if bucket < 98 else ("valid" if bucket == 98 else "test")


def document_month(date: str):
    """Parse known source date formats; never label an arbitrary prefix a month."""
    formats = ((r"\d{8}", "%Y%m%d"), (r"\d{4}-\d{2}-\d{2}", "%Y-%m-%d"))
    for pattern, fmt in formats:
        if re.fullmatch(pattern, date):
            try:
                return datetime.strptime(date, fmt).strftime("%Y-%m")
            except ValueError:
                return None
    return None


def iter_documents(archive: Path, on_rejected=None):
    """Strict decoding; empty full documents may only be skipped with an auditor."""
    if archive.suffix != ".gz" or archive.name.endswith(".part"):
        raise ValueError("Only complete .gz archives are accepted; never .part")
    with gzip.open(archive, "rt", encoding="utf-8", errors="strict", newline="") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 3 or not fields[0].strip():
                raise ValueError(f"Malformed three-column document TSV at row {line_number}")
            try:
                split_text, full_text = [base64.b64decode(field, validate=True).decode("utf-8", errors="strict")
                                         for field in fields[1:]]
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"Invalid base64/UTF-8 at document row {line_number}") from exc
            # Preserve LF/CRLF boundaries. Unicode NEL/paragraph characters are
            # content, not permission to invent additional sentence boundaries.
            sentences = split_text.split("\n")
            if sentences and not sentences[-1]:
                sentences.pop()
            sentences = [s.removesuffix("\r") for s in sentences]
            full_norm = normalization_key(full_text)
            if not full_norm:
                if on_rejected is None:
                    raise ValueError(f"Empty full document at row {line_number}; an audit callback is required to skip it")
                reason = ("full_document_empty" if not full_text else
                          "full_document_whitespace_only" if not full_text.strip() else
                          "full_document_normalizes_empty")
                on_rejected({"raw_row": line_number, "date": fields[0].strip(), "reason": reason,
                    "split_sentence_count": len(sentences),
                    "split_text_chars": len(split_text), "full_text_chars": len(full_text),
                    "split_text_utf8_bytes": len(split_text.encode("utf-8")),
                    "full_text_utf8_bytes": len(full_text.encode("utf-8")),
                    "split_nonblank": bool(split_text.strip()),
                    "raw_line_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest()})
                continue
            yield line_number, fields[0].strip(), sha(full_norm), sentences


def default_exclusion_files(language: str, project: Path = PROJECT):
    """Only each language's heldout files; pairing IDs are never read or used."""
    roots = [project / "data", project / "research/restart_original_20261214/data",
             project.parent / "SLLL/data", project.parent / "SLLL/eval_data"]
    found = set()
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in {".txt", ".jsonl"} and file_language(path) == language:
                if re.search(r"(?:^|[_\-.])(valid|val|test)(?:[_\-.]|$)", path.name.lower()) or path.name.lower().startswith("flores"):
                    found.add(path.resolve())
    return sorted(found)


def collect_exclusions(paths):
    excluded = {"exact": set(), "norm": set()}
    audit = []
    for path in sorted({Path(p).resolve() for p in paths}):
        counts = Counter()
        with path.open(encoding="utf-8-sig", errors="strict") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line) if path.suffix == ".jsonl" else {"text": line.rstrip("\r\n")}
                if not isinstance(row, dict):
                    raise ValueError(f"Heldout record is not an object: {path}")
                counts["rows"] += 1
                if "text_sha256" in row:
                    value = row["text_sha256"]
                    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
                        raise ValueError(f"Invalid heldout hash: {path}")
                    excluded["exact"].add(bytes.fromhex(value)); counts["provided_hashes"] += 1
                if isinstance(row.get("text"), str):
                    text = row["text"]
                    for variant in {text, text.strip(), legacy_clean(text), unicodedata.normalize("NFC", legacy_clean(text))}:
                        excluded["exact"].add(sha(variant))
                        excluded["norm"].add(sha(normalization_key(variant)))
                    counts["texts"] += 1
        audit.append({**identity(path), **counts, "purpose": "own-language text/hash exclusion only; no pair IDs"})
    return excluded, audit


def is_heldout(text: str, excluded) -> bool:
    # Check before the quality filter, including aliases that would be rejected.
    for variant in {text, text.strip(), legacy_clean(text), unicodedata.normalize("NFC", legacy_clean(text))}:
        if sha(variant) in excluded["exact"] or sha(normalization_key(variant)) in excluded["norm"]:
            return True
    return False


def create_database(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite provenance database: {path}")
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-65536")
    db.execute("PRAGMA threads=4")
    db.executescript("""
      CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
      CREATE TABLE documents (
        id INTEGER PRIMARY KEY, doc_hash BLOB NOT NULL UNIQUE,
        first_row INTEGER NOT NULL, date TEXT NOT NULL, partition TEXT NOT NULL,
        heldout INTEGER NOT NULL, aliases INTEGER NOT NULL DEFAULT 1);
      CREATE TABLE sentences (
        norm_hash BLOB PRIMARY KEY, text TEXT NOT NULL, exact_hash BLOB NOT NULL,
        partition_mask INTEGER NOT NULL, rank BLOB NOT NULL,
        document_id INTEGER NOT NULL, sentence_number INTEGER NOT NULL,
        occurrences INTEGER NOT NULL DEFAULT 1) WITHOUT ROWID;
      CREATE TABLE selected (
        norm_hash BLOB PRIMARY KEY, split TEXT NOT NULL, output_row INTEGER NOT NULL
      ) WITHOUT ROWID;
      CREATE TABLE rejected_documents (
        raw_row INTEGER PRIMARY KEY, date TEXT NOT NULL, reason TEXT NOT NULL,
        metadata_json TEXT NOT NULL);
    """)
    return db


def put_metadata(db, key, value):
    db.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, json.dumps(value, ensure_ascii=False)))
    db.commit()


def progress(event, **values):
    print(json.dumps({"event": event, **values}), flush=True)


def scan_archive(archive: Path, db, excluded, seed: int, progress_every=100000):
    counts = Counter()
    first_dates = Counter()
    unparsed_date_samples = []
    def record_date(row, date):
        month = document_month(date)
        if month is not None:
            first_dates[month] += 1
        else:
            counts["unparsed_date_rows"] += 1
            if len(unparsed_date_samples) < 32:
                unparsed_date_samples.append({"raw_row": row, "date": date})
    def maintenance(row, event):
        if row % 10000 == 0:
            db.commit()
        if progress_every and row % progress_every == 0:
            progress(event, **counts)
    def reject_first_pass(item):
        db.execute("INSERT INTO rejected_documents VALUES (?,?,?,?)",
                   (item["raw_row"], item["date"], item["reason"], json.dumps(item, ensure_ascii=False)))
        counts["raw_documents"] += 1
        counts["raw_sentence_boundaries"] += item["split_sentence_count"]
        counts["rejected_document_rows"] += 1
        counts["rejected_" + item["reason"]] += 1
        record_date(item["raw_row"], item["date"])
        maintenance(item["raw_row"], "document_scan")
    def reject_second_pass(item):
        stored = db.execute("SELECT metadata_json FROM rejected_documents WHERE raw_row=?",
                            (item["raw_row"],)).fetchone()
        if stored is None or json.loads(stored[0]) != item:
            raise AssertionError("Rejected document identity changed between archive passes")
        counts["rejected_document_rows_pass2"] += 1
        maintenance(item["raw_row"], "sentence_scan")
    for row, date, doc_hash, sentences in iter_documents(archive, on_rejected=reject_first_pass):
        heldout = any(is_heldout(text, excluded) for text in sentences)
        partition = document_split(doc_hash, seed)
        db.execute("""INSERT INTO documents(doc_hash,first_row,date,partition,heldout)
          VALUES (?,?,?,?,?) ON CONFLICT(doc_hash) DO UPDATE SET
          heldout=MAX(documents.heldout,excluded.heldout), aliases=documents.aliases+1""",
                   (doc_hash, row, date, partition, int(heldout)))
        counts["raw_documents"] += 1
        counts["valid_full_document_rows"] += 1
        counts["raw_sentence_boundaries"] += len(sentences)
        counts["raw_documents_with_heldout"] += int(heldout)
        record_date(row, date)
        maintenance(row, "document_scan")
    db.commit()
    counts["unique_documents"] = db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    counts["duplicate_document_aliases"] = counts["valid_full_document_rows"] - counts["unique_documents"]
    counts["heldout_document_groups"] = db.execute("SELECT COUNT(*) FROM documents WHERE heldout=1").fetchone()[0]
    progress("document_scan_complete", **counts)
    # Do not insert sentences until heldout propagation across all aliases ends.
    for row, date, doc_hash, sentences in iter_documents(archive, on_rejected=reject_second_pass):
        document_id, first_row, partition, heldout = db.execute(
            "SELECT id,first_row,partition,heldout FROM documents WHERE doc_hash=?", (doc_hash,)).fetchone()
        if row == first_row and not heldout:
            counts["eligible_unique_documents"] += 1
            for sentence_number, raw_text in enumerate(sentences, 1):
                text, reason = clean_text(raw_text)
                if reason:
                    counts["rejected_" + reason] += 1
                    continue
                norm_hash = sha(normalization_key(text))
                # Defensive equality check also catches a heldout cleaning alias.
                if sha(text) in excluded["exact"] or norm_hash in excluded["norm"]:
                    raise AssertionError("Pass-one heldout detection missed a cleaned sentence")
                db.execute("""INSERT INTO sentences VALUES (?,?,?,?,?,?,?,1)
                  ON CONFLICT(norm_hash) DO UPDATE SET
                  partition_mask=(sentences.partition_mask | excluded.partition_mask),
                  occurrences=sentences.occurrences+1""",
                           (norm_hash, text, sha(text), BITS[partition],
                            seeded_rank(norm_hash, seed, "sentence_selection"), document_id, sentence_number))
                counts["accepted_sentence_occurrences"] += 1
        # Maintenance follows every raw document, including aliases and heldout rows.
        maintenance(row, "sentence_scan")
    db.commit()
    if counts["rejected_document_rows"] != counts["rejected_document_rows_pass2"]:
        raise AssertionError("Rejected document counts changed between archive passes")
    counts["unique_cleaned_sentences"] = db.execute("SELECT COUNT(*) FROM sentences").fetchone()[0]
    counts["cross_partition_norm_sentences_excluded"] = db.execute(
        "SELECT COUNT(*) FROM sentences WHERE partition_mask NOT IN (1,2,4)").fetchone()[0]
    counts["within_partition_duplicate_occurrences"] = db.execute(
        "SELECT COALESCE(SUM(occurrences-1),0) FROM sentences WHERE partition_mask IN (1,2,4)").fetchone()[0]
    result = {"counts": dict(counts), "archive_document_month_histogram": dict(sorted(first_dates.items())),
              "archive_unparsed_date_samples": unparsed_date_samples,
              "date_month_policy": "Parse YYYYMMDD or YYYY-MM-DD; invalid/other dates counted separately, never sliced into a month",
              "rejected_document_audit": {"table": "rejected_documents", "key": "raw_row",
                  "policy": "Only strictly decoded documents whose full text normalizes empty are discarded in their entirety; no split-text fallback identity",
                  "rows": counts["rejected_document_rows"],
                  "raw_documents_includes_rejected_rows": True,
                  "heldout_detection_scope": "valid_full_document_rows; rejected rows never enter any split"},
              "complete_archive_passes": 2, "heldout_alias_propagation": True}
    put_metadata(db, "scan", result)
    progress("sentence_scan_complete", **counts)
    return result


def select_sentences(db, targets):
    if db.execute("SELECT COUNT(*) FROM selected").fetchone()[0]:
        raise ValueError("Sentence selection already exists")
    db.execute("CREATE INDEX IF NOT EXISTS sentence_partition_rank ON sentences(partition_mask,rank,norm_hash)")
    available, chosen = {}, {}
    for split in SPLITS:
        count = int(targets[split])
        if count < 0:
            raise ValueError("Negative target count")
        available[split] = db.execute("SELECT COUNT(*) FROM sentences WHERE partition_mask=?", (BITS[split],)).fetchone()[0]
        db.execute("""INSERT INTO selected(norm_hash,split,output_row)
          SELECT norm_hash,?,ROW_NUMBER() OVER (ORDER BY rank,norm_hash)
          FROM sentences WHERE partition_mask=? ORDER BY rank,norm_hash LIMIT ?""",
                   (split, BITS[split], count))
        chosen[split] = min(available[split], count)
    db.execute("CREATE UNIQUE INDEX selected_order ON selected(split,output_row)")
    db.commit()
    result = {"requested": targets, "eligible_available": available, "selected": chosen,
              "shortfall": {s: max(0, targets[s] - chosen[s]) for s in SPLITS},
              "targets_met": all(chosen[s] == targets[s] for s in SPLITS),
              "policy": "smallest independent seed-derived normalized-content ranks after complete archive scans"}
    put_metadata(db, "selection", result)
    return result


def selected_rows(db, split):
    return db.execute("""SELECT q.output_row,s.text,s.exact_hash,s.norm_hash,d.doc_hash,d.first_row,
      s.sentence_number,d.date FROM selected q JOIN sentences s USING(norm_hash)
      JOIN documents d ON s.document_id=d.id WHERE q.split=? ORDER BY q.output_row""", (split,))


def split_checks(db):
    checks = {}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            # Norm is a global primary key. Exact text necessarily has the same norm.
            exact = db.execute("""SELECT COUNT(*) FROM
              (SELECT s.exact_hash FROM selected q JOIN sentences s USING(norm_hash) WHERE q.split=?
               INTERSECT SELECT s.exact_hash FROM selected q JOIN sentences s USING(norm_hash) WHERE q.split=?)""",
                               (left, right)).fetchone()[0]
            docs = db.execute("""SELECT COUNT(*) FROM
              (SELECT s.document_id FROM selected q JOIN sentences s USING(norm_hash) WHERE q.split=?
               INTERSECT SELECT s.document_id FROM selected q JOIN sentences s USING(norm_hash) WHERE q.split=?)""",
                              (left, right)).fetchone()[0]
            checks[left + "_" + right] = {"exact": exact, "normalized": 0, "source_group": docs}
    invalid = db.execute("""SELECT COUNT(*) FROM selected q JOIN sentences s USING(norm_hash)
      JOIN documents d ON s.document_id=d.id WHERE d.heldout!=0 OR d.partition!=q.split OR
      s.partition_mask != CASE q.split WHEN 'train' THEN 1 WHEN 'valid' THEN 2 ELSE 4 END""").fetchone()[0]
    if invalid or any(v for c in checks.values() for v in c.values()):
        raise AssertionError("Selected corpus violates document/sentence isolation")
    return checks


def batched(iterator, size):
    iterator = iter(iterator)
    while batch := list(itertools.islice(iterator, size)):
        yield batch


def export_language(db, db_path: Path, out: Path, language: str, context, vocab_size=8192, batch_size=1024):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, decoders, trainers
    data, tok_dir = out / "data", out / "tokenizers"
    data.mkdir(parents=True, exist_ok=True); tok_dir.mkdir(parents=True, exist_ok=True)
    tok_path = tok_dir / f"{language}_bpe8192.json"
    if tok_path.exists() or any(data.glob(language + "_*")):
        raise FileExistsError(f"Refusing to overwrite {language} corpus/tokenizer outputs")
    selection = json.loads(db.execute("SELECT value FROM metadata WHERE key='selection'").fetchone()[0])
    if not selection["selected"]["train"]:
        raise ValueError("Cannot fit a tokenizer without training sentences")
    checks = split_checks(db)
    files = {}
    for split in SPLITS:
        path = data / f"{language}_{split}.txt"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in selected_rows(db, split):
                stream.write(row[1] + "\n")
        files[path.name] = identity(path)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIALS, show_progress=False)
    progress("bpe_training", language=language, train_rows=selection["selected"]["train"])
    with (data / f"{language}_train.txt").open(encoding="utf-8") as stream:
        tokenizer.train_from_iterator(batched((line.rstrip("\r\n") for line in stream), batch_size), trainer=trainer,
                                      length=selection["selected"]["train"])
    if [tokenizer.token_to_id(t) for t in SPECIALS] != list(range(5)):
        raise AssertionError("V51 special-token IDs changed")
    if tokenizer.get_vocab_size() != vocab_size:
        raise ValueError(f"Tokenizer vocabulary {tokenizer.get_vocab_size()} does not reach requested {vocab_size}")
    tokenizer.save(str(tok_path))
    statistics = {}
    for split in SPLITS:
        counts = Counter({"rows": 0, "full_bpe_content_tokens": 0, "model_content_tokens": 0,
                          "truncated_rows": 0, "truncated_content_tokens": 0, "unk_content_tokens": 0,
                          "full_unk_content_tokens": 0, "characters": 0, "whitespace_token_estimate": 0})
        path = data / f"{language}_{split}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for batch in batched(selected_rows(db, split), batch_size):
                encodings = tokenizer.encode_batch([r[1] for r in batch], add_special_tokens=False)
                for row, encoding in zip(batch, encodings):
                    full_ids = encoding.ids
                    if not full_ids or any(t < 4 for t in full_ids):
                        raise ValueError("Empty content or embedded reserved special token")
                    content = full_ids[:250]
                    value = {"input_ids": [2] + content + [3]}
                    if split != "train":
                        value.update(text=row[1], text_sha256=row[2].hex(), source_group_id=row[4].hex(),
                                     source_row=row[5], source_sentence=row[6], source_date=row[7])
                    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts.update(rows=1, full_bpe_content_tokens=len(full_ids), model_content_tokens=len(content),
                                  truncated_rows=int(len(full_ids) > 250), truncated_content_tokens=max(0, len(full_ids)-250),
                                  unk_content_tokens=content.count(4), full_unk_content_tokens=full_ids.count(4),
                                  characters=len(row[1]), whitespace_token_estimate=len(row[1].split()))
                if counts["rows"] % 100352 == 0:
                    progress("tokenizing", language=language, split=split, rows=counts["rows"])
        counts["source_groups"] = db.execute("""SELECT COUNT(DISTINCT s.document_id)
          FROM selected q JOIN sentences s USING(norm_hash) WHERE q.split=?""", (split,)).fetchone()[0]
        statistics[split] = dict(counts)
        files[path.name] = identity(path)
    # Fixed content-rank sample, not a new test-guided language filter.
    sample_path = data / f"{language}_language_sample.jsonl"
    with sample_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in itertools.islice(selected_rows(db, "train"), 32):
            stream.write(json.dumps({"text": row[1], "text_sha256": row[2].hex(),
                                    "declared_source_language": language,
                                    "intended_review": "assistant/model-assisted inspection, not human annotation"}, ensure_ascii=False) + "\n")
    files[sample_path.name] = identity(sample_path)
    db.commit()
    manifest = {"schema_version": 2, "status": "frozen_ready", "created_utc": datetime.now(timezone.utc).isoformat(),
                "language": language, "seed": context["seed"], "builder": context["builder"],
                "cleaning_dependency": context["cleaning_dependency"], "source_inputs": context["source_inputs"],
                "exclusions": context["exclusions"], "corpus_preparation": context["scan"],
                "selection": selection, "statistics": statistics, "split_overlap": checks,
                "tokenizer": identity(tok_path), "outputs": files, "provenance_database": identity(db_path),
                "provenance_query": "selected.split + selected.output_row (1-based) -> sentences via norm_hash -> documents via document_id",
                "bpe": {"algorithm": "BPE", "normalizer": "NFC", "pre_tokenizer": "ByteLevel add_prefix_space=False",
                        "decoder": "ByteLevel", "vocab_size": vocab_size, "min_frequency": 2, "special_tokens": SPECIALS,
                        "initial_alphabet_added": False, "fit_data": "this language's selected train text only",
                        "pretrained_assets_loaded": False, "max_model_content_tokens": 250},
                "information_conditions": {"parallel_training": False, "dictionary": False, "external_pretraining": False,
                    "independent_language_sampling": True, "language_purity_verified": False,
                    "language_purity_limit": "Source-declared language and Latin-script threshold only; same-script foreign language and news translation reuse may remain.",
                    "url_host_isolation_verified": False, "url_host_limit": "The source provides dates and document text, not source URLs or host IDs.",
                    "near_duplicate_isolation_verified": False, "cross_language_text_overlap_removed": False,
                    "document_group": "NFKC + casefold + whitespace normalized complete unsplit document hash",
                    "sentence_group": "legacy cleaned NFC text, then NFKC + casefold + whitespace normalized SHA256",
                    "sentence_context": "Original sentence-split column boundaries; no generated or translated text"}}
    manifest_path = data / f"{language}_manifest.json"
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2); stream.write("\n")
    progress("language_frozen", language=language, manifest=str(manifest_path), selection=selection, statistics=statistics)
    return manifest


def verify_download(archive: Path, receipt_path: Path):
    if archive.suffix != ".gz" or not archive.is_file():
        raise ValueError("A completed .gz archive is required")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    if receipt.get("status") != "complete":
        raise ValueError("Download receipt is not complete")
    if Path(receipt.get("target", "")).resolve() != archive.resolve():
        raise ValueError("Download receipt points at another archive")
    actual = identity(archive)
    if receipt.get("sha256") != actual["sha256"] or receipt.get("bytes") != actual["bytes"]:
        raise ValueError("Archive SHA256/size differs from completed receipt")
    sources = {"archive": actual, "download_receipt": identity(receipt_path)}
    for name in ("NEWS_CRAWL_README.txt", "README_source.json"):
        if (archive.parent / name).is_file():
            sources[name] = identity(archive.parent / name)
    return sources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=("en", "de"), required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--download-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PROJECT / "research/scale_monolingual_20261214")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train-count", type=int, default=10000000)
    parser.add_argument("--valid-count", type=int, default=5000)
    parser.add_argument("--test-count", type=int, default=5000)
    parser.add_argument("--phase", choices=("all", "scan", "export"), default="all")
    parser.add_argument("--additional-heldout-text", "--exclude", dest="additional_heldout_text",
                        type=Path, action="append", default=[],
                        help="Repeat for additional own-language evaluation text/JSONL; exclusion only, no labels")
    args = parser.parse_args(argv)
    seed = args.seed if args.seed is not None else SEEDS[args.language]
    source_inputs = verify_download(args.archive, args.download_manifest)
    source_stat = (args.archive.stat().st_size, args.archive.stat().st_mtime_ns)
    db_path = args.out / "provenance" / f"{args.language}_corpus.sqlite"
    targets = {s: getattr(args, s + "_count") for s in SPLITS}
    if any(n < 0 for n in targets.values()) or not targets["train"]:
        raise ValueError("Train count must be positive; heldout counts nonnegative")
    if args.phase == "export":
        if not db_path.is_file():
            raise FileNotFoundError(db_path)
        db = sqlite3.connect(db_path)
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA cache_size=-65536")
        db.execute("PRAGMA threads=4")
        context_row = db.execute("SELECT value FROM metadata WHERE key='context'").fetchone()
        if not context_row:
            raise ValueError("Scan was not completed; cannot export partial provenance")
        context = json.loads(context_row[0])
        if context["source_inputs"] != source_inputs or context["seed"] != seed or context["targets"] != targets:
            raise ValueError("Export arguments/source identity differ from frozen scan")
        if context["builder"]["sha256"] != identity(__file__)["sha256"]:
            raise ValueError("Builder changed after scan; preserve its version before exporting")
        if context["cleaning_dependency"]["sha256"] != identity(PROJECT / "research/prepare_original_corpora.py")["sha256"]:
            raise ValueError("Cleaning dependency changed after scan")
        current_exclusion_files = [identity(path) for path in sorted({p.resolve() for p in
            default_exclusion_files(args.language) + args.additional_heldout_text})]
        frozen_exclusion_files = [{key: item[key] for key in ("path", "bytes", "sha256")}
                                  for item in context["exclusions"]["files"]]
        if current_exclusion_files != frozen_exclusion_files:
            raise ValueError("Heldout exclusion inputs differ from frozen scan; cannot add exclusions during export")
    else:
        paths = default_exclusion_files(args.language) + args.additional_heldout_text
        excluded, exclusion_audit = collect_exclusions(paths)
        if not excluded["norm"]:
            raise ValueError("No own-language heldout texts found; refusing unprotected corpus build")
        db = create_database(db_path)
        context = {"seed": seed, "targets": targets, "builder": identity(__file__),
                   "cleaning_dependency": identity(PROJECT / "research/prepare_original_corpora.py"),
                   "source_inputs": source_inputs,
                   "exclusions": {"files": exclusion_audit, "unique_exact_hashes": len(excluded["exact"]),
                                  "unique_normalized_hashes": len(excluded["norm"]),
                                  "policy": "An alias containing any heldout sentence excludes its complete document group"}}
        context["scan"] = scan_archive(args.archive, db, excluded, seed)
        select_sentences(db, targets)
        put_metadata(db, "context", context)
    if source_stat != (args.archive.stat().st_size, args.archive.stat().st_mtime_ns):
        raise ValueError("Source archive changed during build")
    if args.phase != "scan":
        export_language(db, db_path, args.out, args.language, context)
    db.close()


if __name__ == "__main__":
    main()
