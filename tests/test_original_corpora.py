"""Small CPU regressions for corpus isolation, grouping and tokenizer contracts."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import prepare_original_corpora as prep


def record(sid, text, *, template=None, group=None):
    return prep.Record(sid=sid, text=text,
        exact=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        norm=prep.normalization_key(text), template=template,
        group=group or f"document-{sid}")


def test_normalization_catches_compatibility_case_and_whitespace_variants():
    assert prep.normalization_key("  ＳＴＲＡＳＳＥ\tStraße\nCafe\u0301  ") == "strasse strasse café"
    assert prep.normalization_key("News 123") != prep.normalization_key("News 456")


def test_cleaning_removes_markup_urls_controls_without_losing_body():
    text, reason = prep.clean_text("  A <b>clear</b> German sentence\x00 is at https://example.com/page today.  ")
    assert reason is None and text is not None
    assert "clear" in text and "German" in text and "today" in text
    assert not any(part in text for part in ["<b>", "</b>", "https://", "example.com", "\x00"])
    assert prep.clean_text("Übergrößen ändern häufig ihre äußere Gestalt.")[1] is None


@pytest.mark.parametrize("text,accepted", [
    ("abcdefghi", False), ("abcdefghij", True),
    ("a" * 500, True), ("a" * 501, False),
    ("12345 67890 abc!", False),
    ("a" * 19 + "界", True), ("a" * 18 + "界", False),
    ("这是一个完整的中文新闻句子。", False),
])
def test_cleaning_length_alphabet_count_and_latin_ratio_boundaries(text, accepted):
    cleaned, reason = prep.clean_text(text)
    if accepted:
        assert cleaned is not None and reason is None
    else:
        assert cleaned is None and reason


def test_cross_language_shared_and_numeric_templates_remove_both_sides_only():
    template = "prices increased by <num> percent today."
    corpora = {
        "en": [record(1, "The SAME news item."),
               record(2, "Prices increased by 123 percent today.", template=template),
               record(3, "English article without duplicate."),
               record(4, "Only repeated within English."),
               record(5, "Only repeated within English.")],
        "de": [record(11, "  the same NEWS item.  "),
               record(12, "Prices increased by 456 percent today.", template=template),
               record(13, "Ein deutscher Artikel bleibt erhalten.")],
    }
    retained, report = prep.remove_cross_language_shared(corpora)
    assert {row.sid for row in retained["en"]} == {3, 4, 5}
    assert {row.sid for row in retained["de"]} == {13}
    assert isinstance(report, dict)


def test_grouped_split_hits_exact_quotas_without_splitting_or_oversized_groups():
    rows = []
    sid = 1
    for name, count in [("large", 9), ("pair-a", 2), ("pair-b", 2), ("pair-c", 2),
                        ("single-a", 1), ("single-b", 1), ("single-c", 1)]:
        for _ in range(count):
            rows.append(record(sid, f"Original article sample number {sid}.", group=name))
            sid += 1
    splits = prep.split_grouped(rows, train_count=5, valid_count=2, test_count=2, seed=42)
    assert {key: len(value) for key, value in splits.items()} == {"train": 5, "valid": 2, "test": 2}
    groups = defaultdict(set)
    all_ids = []
    for split, entries in splits.items():
        for item in entries:
            groups[item.group].add(split)
            all_ids.append(item.sid)
    assert "large" not in groups
    assert all(len(assigned) == 1 for assigned in groups.values())
    assert len(all_ids) == len(set(all_ids)) == 9
    repeated = prep.split_grouped(rows, train_count=5, valid_count=2, test_count=2, seed=42)
    assert {key: [r.sid for r in value] for key, value in repeated.items()} == {
        key: [r.sid for r in value] for key, value in splits.items()}


def test_grouped_split_rejects_shortage_instead_of_silently_short_splits():
    rows = [record(i, f"Only one inseparable source group {i}.", group="one-source") for i in range(1, 5)]
    with pytest.raises(ValueError):
        prep.split_grouped(rows, train_count=2, valid_count=1, test_count=1, seed=42)


def test_inv_so_column_order_is_source_then_sentence_and_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "inv_so.txt"
    path.write_text("97100\t100000\n\n2\t50000\n2\t3\n", encoding="utf-8")
    assert list(prep.parse_source_links(path)) == [(97100, 100000), (2, 50000), (2, 3)]


@pytest.mark.parametrize("line", ["1\n", "1\t2\t3\n", "source\t2\n", "1\t2.0\n", "0\t1\n", "1\t-2\n"])
def test_inv_so_rejects_malformed_links(tmp_path, line):
    path = tmp_path / "bad_inv_so.txt"
    path.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError):
        list(prep.parse_source_links(path))


def test_tokenizer_train_only_special_ids_and_unicode_roundtrip():
    # No held-out text is supplied. Accented German appears in train; Cyrillic does not.
    texts = ["Die Straße ist groß. English words remain independent."] * 5
    tokenizer = prep.build_tokenizer(texts)
    assert [tokenizer.token_to_id(token) for token in ["<pad>", "<mask>", "<bos>", "<eos>", "<unk>"]] == list(range(5))
    assert tokenizer.get_vocab_size() <= 8192
    state = json.loads(tokenizer.to_str())
    assert state["normalizer"] == {"type": "NFC"}
    assert state["pre_tokenizer"]["type"] == "ByteLevel"
    assert state["pre_tokenizer"]["add_prefix_space"] is False
    assert state["pre_tokenizer"]["use_regex"] is True
    assert state["decoder"]["type"] == "ByteLevel"
    assert state["post_processor"] is None
    assert state["padding"] is None and state["truncation"] is None
    assert state["model"]["type"] == "BPE" and state["model"]["unk_token"] == "<unk>"
    assert state["model"]["byte_fallback"] is False
    value = texts[0]
    ids = tokenizer.encode(value, add_special_tokens=False).ids
    assert not ({0, 1, 2, 3, 4} & set(ids))
    assert tokenizer.decode(ids) == value
    assert 4 in tokenizer.encode("Ж", add_special_tokens=False).ids


def test_read_corpus_excludes_heldout_and_deduplicates_normalized_text(tmp_path):
    directory = tmp_path / "eng_news_fixture"
    directory.mkdir()
    path = directory / (directory.name + "-sentences.txt")
    heldout = "This is a locked heldout sentence."
    lines = [(1, heldout), (2, "  THIS IS A LOCKED HELDOUT SENTENCE.  "),
             (3, "A unique English article today."),
             (4, "A unique English article today."),
             (5, "A UNIQUE ENGLISH ARTICLE TODAY."),
             (6, "Sales increased by 123 percent today."),
             (7, "这个句子不是所需的拉丁字母文本。")]
    path.write_text("".join(f"{sid}\t{text}\n" for sid, text in lines), encoding="utf-8")
    rows, _ = prep.read_corpus(directory, {"exact": set(), "norm": {prep.normalization_key(heldout)}})
    assert [row.sid for row in rows] == [3, 6]
    assert rows[0].template is None
    assert rows[1].template == "sales increased by <num> percent today."
    assert rows[0].exact == hashlib.sha256(rows[0].text.encode("utf-8")).hexdigest()


def test_source_components_use_transitive_url_links_and_propagate_blocking(tmp_path):
    directory = tmp_path / "eng_news_fixture"
    directory.mkdir()
    (directory / (directory.name + "-sentences.txt")).write_text(
        "".join(f"{i}\tUnique source sentence number {i}.\n" for i in [10, 20, 30, 40, 50]),
        encoding="utf-8")
    (directory / (directory.name + "-sources.txt")).write_text(
        "1\thttps://EXAMPLE.com/a?utm_source=x#part\t2023-01-01\n"
        "2\thttps://example.com/a\t2023-01-02\n"
        "3\thttps://example.com/b?gclid=tracking\t2023-01-03\n"
        "4\thttps://example.com/c\t2023-01-04\n", encoding="utf-8")
    # Row 20 links URL a and URL b; all three rows must remain one component.
    (directory / (directory.name + "-inv_so.txt")).write_text(
        "1\t10\n2\t20\n3\t20\n3\t30\n4\t40\n", encoding="utf-8")
    def rows():
        return [record(i, f"Unique source sentence number {i}.") for i in [10, 20, 30, 40, 50]]
    result, _ = prep.group_sources(rows(), directory, set())
    groups = {r.sid: r.group for r in result}
    assert groups[10] == groups[20] == groups[30]
    assert len({groups[10], groups[40], groups[50]}) == 3
    blocked, _ = prep.group_sources(rows(), directory, {"https://example.com/b"})
    assert {r.sid for r in blocked} == {40, 50}


def test_source_component_rejects_nonexistent_source_identifier(tmp_path):
    directory = tmp_path / "eng_news_fixture"
    directory.mkdir()
    (directory / (directory.name + "-sentences.txt")).write_text(
        "10\tAn ordinary English source sentence.\n", encoding="utf-8")
    (directory / (directory.name + "-sources.txt")).write_text("1\thttps://example.com/a\t2023-01-01\n", encoding="utf-8")
    (directory / (directory.name + "-inv_so.txt")).write_text("99\t10\n", encoding="utf-8")
    with pytest.raises(ValueError):
        prep.group_sources([record(10, "An ordinary English source sentence.")], directory, set())


@pytest.mark.parametrize("alias", ["Hello world.", "HELLO WORLD.", "Ｈｅｌｌｏ world.", "ℌello world."])
def test_dedup_alias_keeps_source_provenance_and_blocks_entire_component(tmp_path, alias):
    directory = tmp_path / "eng_news_fixture"
    directory.mkdir()
    other = "A separate article remains connected."
    unrelated = "An unrelated source stays available."
    (directory / (directory.name + "-sentences.txt")).write_text(
        f"1\tHello world.\n2\t{alias}\n3\t{other}\n4\t{unrelated}\n", encoding="utf-8")
    (directory / (directory.name + "-sources.txt")).write_text(
        "1\thttps://example.com/a\t2023-01-01\n"
        "2\thttps://example.com/b\t2023-01-02\n"
        "3\thttps://example.com/c\t2023-01-03\n", encoding="utf-8")
    (directory / (directory.name + "-inv_so.txt")).write_text(
        "1\t1\n2\t2\n2\t3\n3\t4\n", encoding="utf-8")
    # sid 2 was removed by deduplication or filtering before source grouping.
    # Its URL B must still attach to the surviving normalized sentence sid 1.
    def retained():
        return [record(1, "Hello world."), record(3, other), record(4, unrelated)]
    assert prep.normalization_key(alias) == prep.normalization_key("Hello world.")
    if alias.startswith("ℌ"):
        assert prep.clean_text(alias)[0] is None  # Non-Latin letter ratio must NOT discard provenance.
    grouped, audit = prep.group_sources(retained(), directory, set())
    groups = {row.sid: row.group for row in grouped}
    assert groups[1] == groups[3] and groups[1] != groups[4]
    assert audit["duplicate_normalized_source_alias_rows_attached"] == 1
    blocked, _ = prep.group_sources(retained(), directory, {"https://example.com/b"})
    assert [row.sid for row in blocked] == [4]
