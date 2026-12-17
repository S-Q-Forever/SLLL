"""CPU regressions for streaming WMT document isolation and provenance."""
import base64
import gzip
import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import prepare_scale_corpora as prep


def b64(text):
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def archive(tmp_path, rows, name="news.gz"):
    path = tmp_path / name
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as stream:
        for date, sentences, full in rows:
            stream.write(f"{date}\t{b64(chr(10).join(sentences))}\t{b64(full)}\n")
    return path


def full_for(partition, seed=123, label="Document"):
    for i in range(10000):
        text = f"{label} contains original news article number {i}."
        if prep.document_split(prep.sha(prep.normalization_key(text)), seed) == partition:
            return text
    raise AssertionError("Could not find fixture hash partition")


def empty_exclusions():
    return {"exact": set(), "norm": set()}


def scan(tmp_path, rows, excluded=None, seed=123):
    path = archive(tmp_path, rows)
    db = prep.create_database(tmp_path / "corpus.sqlite")
    result = prep.scan_archive(path, db, excluded or empty_exclusions(), seed, progress_every=0)
    return db, path, result


@pytest.mark.parametrize("bad", ["not three fields\n", "2023-01-01\t!!!\tYWJj\n",
                                      "2023-01-01\t/w==\tYWJj\n", "2023-01-01\tYWJj\t\n"])
def test_strict_tsv_base64_utf8_and_empty_document_fail(tmp_path, bad):
    path = tmp_path / "broken.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(bad)
    with pytest.raises(ValueError):
        list(prep.iter_documents(path))


def test_part_archive_is_never_opened(tmp_path):
    path = tmp_path / "news.gz.part"
    path.write_bytes(b"still writing")
    with pytest.raises(ValueError, match="complete"):
        list(prep.iter_documents(path))


def test_original_sentence_boundaries_and_complete_document_identity(tmp_path):
    full = "Original article has one sentence. It has another one."
    path = archive(tmp_path, [("2023-12-31", ["Original article has one sentence.", "It has another one."], full)])
    rows = list(prep.iter_documents(path))
    assert rows == [(1, "2023-12-31", prep.sha(prep.normalization_key(full)),
                     ["Original article has one sentence.", "It has another one."])]


def test_late_document_alias_heldout_flag_excludes_earlier_representative(tmp_path):
    full = full_for("train")
    old_text = "A reserved validation sentence from before."
    excluded = {"exact": {prep.sha(old_text)}, "norm": {prep.sha(prep.normalization_key(old_text))}}
    db, _, audit = scan(tmp_path, [
        ("2023-01-01", ["A tempting training sentence from the first alias."], full),
        ("2023-12-31", [old_text], "  " + full.upper() + "  "),
        ("2023-12-31", ["An unrelated training sentence remains eligible."], full_for("train", label="Other")),
    ], excluded)
    assert audit["counts"]["duplicate_document_aliases"] == 1
    assert audit["counts"]["heldout_document_groups"] == 1
    assert db.execute("SELECT COUNT(*) FROM sentences").fetchone()[0] == 1
    assert "unrelated" in db.execute("SELECT text FROM sentences").fetchone()[0]


@pytest.mark.parametrize("boundary_kind", ["alias", "heldout", "empty_full"])
def test_pass_two_commits_and_reports_even_when_boundary_document_is_skipped(tmp_path, monkeypatch, boundary_kind):
    text = "The first eligible document contributes this original sentence."
    full = full_for("train")
    repeated = ("2023-01-01", [text], full)
    rows = [repeated] * 10000
    excluded = empty_exclusions()
    if boundary_kind == "heldout":
        reserved = "The last document contains a reserved evaluation sentence."
        rows[-1] = ("2023-12-31", [reserved], full_for("train", label="Heldout"))
        excluded = {"exact": {prep.sha(reserved)}, "norm": {prep.sha(prep.normalization_key(reserved))}}
    elif boundary_kind == "empty_full":
        rows[-1] = ("20231231", ["The split text cannot supply a replacement complete document identity."], " ")
    path = archive(tmp_path, rows)
    actual = prep.create_database(tmp_path / "maintenance.sqlite")
    events = []
    class TracedConnection:
        def __getattr__(self, name):
            return getattr(actual, name)
        def commit(self):
            events.append("commit")
            actual.commit()
    monkeypatch.setattr(prep, "progress", lambda event, **values: events.append(event))
    audit = prep.scan_archive(path, TracedConnection(), excluded, 123, progress_every=10000)
    after_first_pass = events.index("document_scan_complete") + 1
    assert events[after_first_pass:after_first_pass + 2] == ["commit", "sentence_scan"]
    assert audit["counts"]["accepted_sentence_occurrences"] == 1
    assert audit["counts"]["eligible_unique_documents"] == 1
    prep.select_sentences(actual, dict(train=10, valid=0, test=0))
    assert [row[1] for row in prep.selected_rows(actual, "train")] == [text]
    assert all(not any(check.values()) for check in prep.split_checks(actual).values())
    actual.close()


def test_empty_full_documents_are_audited_and_entire_split_text_is_discarded(tmp_path):
    rejected_split = ["This plausible sentence must not survive a missing full document.",
                      "A second sentence is discarded with its incomplete document."]
    kept = "An independent valid document contributes this eligible sentence."
    db, path, audit = scan(tmp_path, [
        ("20230608", rejected_split, " "),
        ("20230609", [], ""),
        ("2023-06-10", [kept], full_for("train")),
    ])
    entries = list(db.execute("SELECT raw_row,date,reason,metadata_json FROM rejected_documents ORDER BY raw_row"))
    assert [(r[0], r[1], r[2]) for r in entries] == [
        (1, "20230608", "full_document_whitespace_only"),
        (2, "20230609", "full_document_empty")]
    item = json.loads(entries[0][3])
    assert item["split_sentence_count"] == 2 and item["split_nonblank"]
    assert item["full_text_chars"] == item["full_text_utf8_bytes"] == 1
    with gzip.open(path, "rb") as stream:
        assert item["raw_line_sha256"] == prep.hashlib.sha256(next(stream)).hexdigest()
    counts = audit["counts"]
    assert counts["raw_documents"] == 3 and counts["valid_full_document_rows"] == 1
    assert counts["rejected_document_rows"] == counts["rejected_document_rows_pass2"] == 2
    assert counts["duplicate_document_aliases"] == 0
    assert audit["archive_document_month_histogram"] == {"2023-06": 3}
    assert db.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
    assert [r[0] for r in db.execute("SELECT text FROM sentences")] == [kept]
    prep.select_sentences(db, dict(train=10, valid=0, test=0))
    assert [r[1] for r in prep.selected_rows(db, "train")] == [kept]
    db.close()


@pytest.mark.parametrize("bad", ["not three fields\n", "20230608\t!!!\tYWJj\n", "20230608\t/w==\tYWJj\n"])
def test_empty_document_auditor_does_not_swallow_tsv_base64_or_utf8_corruption(tmp_path, bad):
    path = tmp_path / "corrupt.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(bad)
    rejected = []
    with pytest.raises(ValueError):
        list(prep.iter_documents(path, on_rejected=rejected.append))
    assert not rejected


def test_empty_document_auditor_does_not_swallow_gzip_crc_corruption(tmp_path):
    path = archive(tmp_path, [("20230608", ["A sentence with a valid complete document."], "A valid full document.")])
    data = bytearray(path.read_bytes())
    data[-8] ^= 1  # Corrupt the gzip CRC, keeping the compressed payload readable.
    path.write_bytes(data)
    with pytest.raises(gzip.BadGzipFile):
        list(prep.iter_documents(path, on_rejected=lambda item: None))


@pytest.mark.parametrize("date,month", [("20230608", "2023-06"), ("2023-06-08", "2023-06"),
                                       ("20230230", None), ("2023-13-01", None), ("202306", None)])
def test_document_month_parses_dates_without_ambiguous_prefixes(date, month):
    assert prep.document_month(date) == month


def test_unparsed_dates_are_separate_metadata_not_fabricated_months(tmp_path):
    db, _, audit = scan(tmp_path, [
        ("20230102", ["The January document contributes one original sentence."], full_for("train")),
        ("20231231", ["The December document contributes another original sentence."], full_for("train", label="December")),
        ("unknown-date", ["This source has no parseable date but keeps its original text."], full_for("train", label="Unknown")),
    ])
    assert audit["archive_document_month_histogram"] == {"2023-01": 1, "2023-12": 1}
    assert audit["counts"]["unparsed_date_rows"] == 1
    assert audit["archive_unparsed_date_samples"] == [{"raw_row": 3, "date": "unknown-date"}]
    assert db.execute("SELECT COUNT(*) FROM sentences").fetchone()[0] == 3
    db.close()


def test_heldout_checked_before_quality_filter_excludes_whole_document(tmp_path):
    heldout = "x y"
    excluded = {"exact": set(), "norm": {prep.sha(prep.normalization_key(heldout))}}
    db, _, audit = scan(tmp_path, [("2023-01-01", [heldout, "This long training sentence must also be excluded."], full_for("train"))], excluded)
    assert audit["counts"]["heldout_document_groups"] == 1
    assert db.execute("SELECT COUNT(*) FROM sentences").fetchone()[0] == 0


def test_cross_partition_normalized_duplicates_excluded_from_every_split(tmp_path):
    shared = "The SAME normalized sentence appears across splits."
    db, _, audit = scan(tmp_path, [
        ("2023-01-01", [shared, "This training sentence occurs twice."], full_for("train")),
        ("2023-05-01", [shared.lower(), "This validation sentence stays separate."], full_for("valid")),
        ("2023-10-01", [shared.upper(), "This testing sentence stays separate."], full_for("test")),
        ("2023-12-31", ["This training sentence occurs twice."], full_for("train", label="Other")),
    ])
    assert audit["counts"]["cross_partition_norm_sentences_excluded"] == 1
    assert audit["counts"]["within_partition_duplicate_occurrences"] == 1
    result = prep.select_sentences(db, dict(train=20, valid=20, test=20))
    assert result["selected"] == dict(train=1, valid=1, test=1)
    assert not result["targets_met"]
    assert result["shortfall"] == dict(train=19, valid=19, test=19)
    assert all("normalized sentence" not in row[1].lower() for split in prep.SPLITS for row in prep.selected_rows(db, split))
    assert all(not any(check.values()) for check in prep.split_checks(db).values())


def test_selection_scans_late_dates_and_uses_seed_rank_not_prefix(tmp_path):
    candidates = [f"Candidate sentence number {i} is original enough." for i in range(30)]
    ordered = sorted(candidates, key=lambda t: prep.seeded_rank(prep.sha(prep.normalization_key(t)), 123, "sentence_selection"), reverse=True)
    db, _, audit = scan(tmp_path, [
        ("2023-01-01", ordered[:-1], full_for("train")),
        ("2023-12-31", ordered[-1:], full_for("train", label="December")),
    ])
    result = prep.select_sentences(db, dict(train=1, valid=0, test=0))
    assert result["targets_met"]
    assert list(prep.selected_rows(db, "train"))[0][1] == ordered[-1]
    assert audit["archive_document_month_histogram"] == {"2023-01": 1, "2023-12": 1}


def test_language_seeds_produce_independent_partition_and_sampling_ranks():
    digests = [prep.sha(f"Document number {i}") for i in range(1000)]
    assert any(prep.document_split(h, prep.SEEDS["en"]) != prep.document_split(h, prep.SEEDS["de"]) for h in digests)
    assert prep.seeded_rank(digests[0], prep.SEEDS["en"], "sentence_selection") != prep.seeded_rank(digests[0], prep.SEEDS["de"], "sentence_selection")
    assert all(prep.document_split(h, 123) == prep.document_split(h, 123) for h in digests)


def test_exclusion_collection_uses_text_and_hash_not_pair_ids(tmp_path):
    text = "  Ｔｈｅ\tolder heldout sentence has a URL https://example.test  "
    path = tmp_path / "en_valid.jsonl"
    path.write_text(json.dumps({"id": 9999, "text": text, "text_sha256": prep.sha(text).hex()}) + "\n", encoding="utf-8")
    excluded, audit = prep.collect_exclusions([path])
    assert prep.is_heldout("The older heldout sentence has a URL", excluded)
    assert prep.sha("9999") not in excluded["exact"]
    assert audit[0]["rows"] == 1 and audit[0]["texts"] == 1


def test_default_exclusions_never_load_other_language_or_training(tmp_path):
    project = tmp_path / "V51"
    directory = project / "data/processed"
    directory.mkdir(parents=True)
    for name in ("en_train.jsonl", "de_valid.jsonl", "en_valid.jsonl", "en_test.jsonl"):
        (directory / name).write_text("{}\n", encoding="utf-8")
    assert {p.name for p in prep.default_exclusion_files("en", project)} == {"en_valid.jsonl", "en_test.jsonl"}


def test_complete_download_receipt_identity_required(tmp_path):
    path = archive(tmp_path, [("2023-01-01", ["A complete sentence is available."], "A complete article is available.")])
    receipt = tmp_path / "download.json"
    info = prep.identity(path)
    value = dict(status="complete", target=str(path), sha256=info["sha256"], bytes=info["bytes"])
    receipt.write_text(json.dumps(value), encoding="utf-8")
    assert prep.verify_download(path, receipt)["archive"] == info
    value["status"] = "downloading"
    receipt.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="not complete"):
        prep.verify_download(path, receipt)
    value["status"] = "complete"; value["sha256"] = "0" * 64
    receipt.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        prep.verify_download(path, receipt)


def test_streaming_export_train_only_bpe_caps_unk_and_source_sidecar(tmp_path):
    from tokenizers import Tokenizer
    sentences = [f"A small original sentence about books and tables number {i}." for i in range(40)]
    db, path, scan_audit = scan(tmp_path, [
        ("2023-01-01", sentences, full_for("train")),
        ("2023-06-01", ["Z" * 400], full_for("valid")),
        ("2023-12-31", ["An independently held testing sentence remains available."], full_for("test")),
    ])
    prep.select_sentences(db, dict(train=40, valid=1, test=1))
    context = dict(seed=123, builder=prep.identity(prep.__file__), cleaning_dependency={},
                   source_inputs={"archive": prep.identity(path)}, exclusions={}, scan=scan_audit)
    out = tmp_path / "output"
    manifest = prep.export_language(db, tmp_path / "corpus.sqlite", out, "en", context, vocab_size=64, batch_size=7)
    tok = Tokenizer.from_file(str(out / "tokenizers/en_bpe8192.json"))
    assert tok.token_to_id("Z") is None  # Heldout-only letter did not enter fit.
    assert manifest["statistics"]["valid"]["truncated_rows"] == 1
    assert manifest["statistics"]["valid"]["model_content_tokens"] == 250
    assert manifest["statistics"]["valid"]["unk_content_tokens"] == 250
    assert manifest["statistics"]["valid"]["full_unk_content_tokens"] == 400
    rows = [json.loads(line) for line in (out / "data/en_train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 40 and all(set(r) == {"input_ids"} for r in rows)
    for record, source in zip(rows, prep.selected_rows(db, "train")):
        assert record["input_ids"] == [2] + tok.encode(source[1], add_special_tokens=False).ids[:250] + [3]
        assert source[2] == prep.sha(source[1])
        assert source[5] == 1 and source[6] > 0 and source[7] == "2023-01-01"
    valid = json.loads((out / "data/en_valid.jsonl").read_text(encoding="utf-8"))
    assert valid["text"] == "Z" * 400 and valid["source_row"] == 2
    assert manifest["provenance_database"]["sha256"] == prep.identity(tmp_path / "corpus.sqlite")["sha256"]
    assert manifest["outputs"]["en_train.jsonl"] == prep.identity(out / "data/en_train.jsonl")
    with pytest.raises(FileExistsError):
        prep.export_language(db, tmp_path / "corpus.sqlite", out, "en", context, vocab_size=64)


def test_database_and_selection_cannot_silently_overwrite(tmp_path):
    path = tmp_path / "corpus.sqlite"
    db = prep.create_database(path)
    with pytest.raises(FileExistsError):
        prep.create_database(path)
    db.close()


def test_unicode_content_does_not_invent_sentence_boundaries(tmp_path):
    text = "Original sentence contains\u0085an unusual separator."
    path = archive(tmp_path, [("2023-01-01", [text], text)])
    assert list(prep.iter_documents(path))[0][3] == [text]


def test_cli_scan_then_export_honors_additional_evaluation_exclusions(tmp_path, monkeypatch):
    sentences = [f"A small original sentence about books and tables number {i}." for i in range(40)]
    heldout = "This new evaluation sentence must never enter training."
    path = archive(tmp_path, [
        ("2023-01-01", sentences, full_for("train")),
        ("2023-03-01", [heldout, "The rest of this document must be removed too."], full_for("train", label="Excluded")),
        ("2023-06-01", ["A separate validation sentence is used here."], full_for("valid")),
        ("2023-12-31", ["A separate test sentence is used here."], full_for("test")),
    ])
    receipt = tmp_path / "download.json"
    info = prep.identity(path)
    receipt.write_text(json.dumps(dict(status="complete", target=str(path), sha256=info["sha256"], bytes=info["bytes"])), encoding="utf-8")
    extra = tmp_path / "evaluation_exclusion.txt"
    extra.write_text(heldout + "\n", encoding="utf-8")
    monkeypatch.setattr(prep, "default_exclusion_files", lambda language: [])
    real_export = prep.export_language
    monkeypatch.setattr(prep, "export_language", lambda *a, **kw: real_export(*a, **kw, vocab_size=64))
    out = tmp_path / "out"
    common = ["--language", "en", "--archive", str(path), "--download-manifest", str(receipt),
              "--out", str(out), "--seed", "123", "--train-count", "40", "--valid-count", "1", "--test-count", "1",
              "--additional-heldout-text", str(extra)]
    prep.main(common + ["--phase", "scan"])
    assert not (out / "data").exists()
    prep.main(common + ["--phase", "export"])
    manifest = json.loads((out / "data/en_manifest.json").read_text(encoding="utf-8"))
    assert manifest["selection"]["targets_met"]
    assert manifest["corpus_preparation"]["counts"]["heldout_document_groups"] == 1
    assert manifest["exclusions"]["files"][0]["sha256"] == prep.identity(extra)["sha256"]
    assert heldout not in (out / "data/en_train.txt").read_text(encoding="utf-8")
