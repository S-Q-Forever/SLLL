"""Regression tests for boundaries and independent anonymous vocabularies."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import prepare_oracle_pilot as prep


def character(order, sub, seat=0, label="main"):
    return {"OrderNumber": order, "SubLabel": sub, "SeatFont": seat, "Label": label, "Mark": -1}


def test_gaps_occlusion_and_missing_ids_never_create_false_neighbors():
    chars = [character(12, "last-b"), character(0, "a"), character(1, "b"),
             character(3, "c"), character(4, "d"), character(5, "hidden", seat=1),
             character(6, "e"), character(7, "f"), character(8, None),
             character(9, "singleton"), character(11, "last-a")]
    fragments, counts = prep.split_inscription_group(chars)
    tokens = [[entry["SubLabel"] for entry in fragment] for fragment in fragments]
    assert tokens == [["a", "b"], ["c", "d"], ["e", "f"], ["last-a", "last-b"]]
    assert counts["order_gap_boundaries"] == 2
    assert counts["singleton_fragments_dropped"] == 1
    assert prep.split_inscription_group([character(0, "a"), character(0, "b")])[0] == []
    assert prep.split_inscription_group([character(-1, "a"), character(0, "b")])[0] == []


def test_duplicate_records_and_label_aliases_do_not_merge_sublabels():
    groups = [{"GroupCategory": "InscriptionSentence1", "RecordUtilOracleCharVoList":
               [character(0, "sub-a", label="same-main"), character(1, "sub-b", label="same-main")]}]
    records = [{"RubbingName": "R1", "RecordUtilSentenceGroupVoList": groups}] * 2
    sequences, labels, audit = prep.extract_oracle(records)
    assert sequences == [["sub-a", "sub-b"]]
    assert set(labels) == {"sub-a", "sub-b"}
    assert audit["counts"]["duplicate_rubbing_name_records_skipped"] == 1
    symbols = [f"symbol-{index}" for index in range(64)]
    a, b = prep.anonymous_ids(symbols, 42), prep.anonymous_ids(symbols, 43)
    assert a != b and set(a.values()) == set(b.values()) == set(range(4, 68))
    assert sum(a[symbol] == b[symbol] for symbol in symbols) < 5
    # Numeric ranges overlap deliberately; IDs belong to separate namespaces,
    # so equality of integers is never a cross-script seed or shared class.


def test_classical_only_body_and_every_noncjk_is_a_boundary():
    texts, audit = prep.extract_classical([{"title": "不得进入", "translate": "也不能用", "header": "标题",
                                           "content": ["甲乙，丙丁。戊X己庚", "辛壬\n癸子"]}])
    assert texts == [list("甲乙"), list("丙丁"), list("己庚"), list("辛壬"), list("癸子")]
    assert audit["counts"]["singleton_fragments_dropped"] == 1
    assert not any("不" in sequence for sequence in texts)
