"""Synthetic experiment integrity and scoring checks, using CPU only."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import synthetic_grounding as synthetic
from slll.model_v51 import Config, V51
from scripts.train_v51 import load


@pytest.fixture(autouse=True)
def single_cpu_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def bundle(tmp_path):
    directory = tmp_path / "asymmetric"
    synthetic.generate_bundle(directory, "asymmetric", seed=23, train_rows=128,
                              valid_rows=32, eval_rows=24, length=12)
    return directory


def test_grammar_identifiability_and_iid_symmetry():
    asymmetric = synthetic.transition_matrix("asymmetric", 23)
    iid = synthetic.transition_matrix("iid", 23)
    assert np.allclose(asymmetric.sum(1), 1)
    assert np.all(asymmetric > 0)
    assert len(set(asymmetric.diagonal())) == 64
    assert not np.allclose(asymmetric, asymmetric.T)
    permutation = np.random.default_rng(7).permutation(64)
    assert np.array_equal(iid, iid[permutation][:, permutation])


def test_training_is_unpaired_and_heldout_is_disjoint(bundle):
    report = synthetic.audit_bundle(bundle)
    assert report["passed"] and report["latent_train_eval_overlap"] == 0
    assert report["monolingual_train_valid_sentences"] == 320
    assert report["heldout_pairs"] == 24
    for prefix, modality in (("en", "english"), ("de", "german")):
        rows = synthetic.evaluation.read_jsonl(bundle / "processed" / f"{prefix}_train.jsonl")
        assert all(set(row) == {"input_ids"} for row in rows)
        assert len(load(modality, "train", bundle / "processed", max_length=14, vocab=68)) == 128
    en = synthetic.evaluation.read_jsonl(bundle / "evaluation" / "en_heldout.jsonl")
    de = synthetic.evaluation.read_jsonl(bundle / "evaluation" / "de_heldout.jsonl")
    assert [row["id"] for row in en] != [row["id"] for row in de]
    oracle = json.loads((bundle / "oracle_only" / "hidden_mapping.json").read_text(encoding="utf-8"))
    assert all(a != b for a, b in zip(oracle["latent_to_token"]["english"], oracle["latent_to_token"]["german"]))


@pytest.mark.parametrize("grammar", ["asymmetric", "iid"])
def test_oracle_and_collapsed_embeddings_with_randomized_candidates(tmp_path, grammar):
    directory = tmp_path / grammar
    synthetic.generate_bundle(directory, grammar, seed=17, train_rows=32, valid_rows=8, eval_rows=16, length=12)
    result = synthetic.evaluate_bundle(directory)
    for direction in ("en_to_de", "de_to_en"):
        assert result["mapping_oracle"][direction]["R@1"] == 1.0
    assert "shared" not in result
    query_ids = [f"pair{i}" for i in range(16)]
    candidates = query_ids[::-1]
    collapsed = synthetic.retrieval_with_ids(torch.zeros(16, 8), torch.zeros(16, 8), query_ids, candidates, reorder_seed=97)
    assert collapsed["R@1"] == 1 / 16
    assert collapsed["candidate_ids"] != query_ids
    assert collapsed["candidate_ids"] != candidates
    # Exact semantic vectors, deliberately independent row orders, remain perfect.
    perfect = synthetic.retrieval_with_ids(torch.eye(16), torch.eye(16).flip(0), query_ids, candidates, reorder_seed=98)
    assert perfect["R@1"] == 1.0


def test_evaluation_uses_existing_model_helpers_and_token_map(bundle, tmp_path):
    cfg = Config(d=8, heads=2, enc_layers=1, shared_layers=1, private_layers=1,
                 decoder_layers=1, dropout=0, vocabs={"english": 68, "german": 68},
                 max_len=14, encoder_position="sinusoidal")
    model = V51(cfg)
    checkpoint = tmp_path / "model.pt"
    torch.save({"model": model.state_dict(), "model_config": asdict(cfg), "step": 0}, checkpoint)
    source_hashes = {f"{modality}_train": synthetic.evaluation.file_identity(bundle / "processed" / f"{prefix}_train.jsonl")["sha256"]
                     for modality, prefix in (("english", "en"), ("german", "de"))}
    mapping_file = tmp_path / "test_identity_map.json"
    mapping_payload = {"target_to_source": {str(token): token for token in range(4, 68)},
                       "source_hashes": source_hashes, "method": "unit-test identity mapping, not a learned result"}
    mapping_file.write_text(json.dumps(mapping_payload), encoding="utf-8")
    result = synthetic.evaluate_bundle(bundle, checkpoint, batch_size=7, token_map=mapping_file)
    for branch in ("shared", "private", "both"):
        for direction in ("en_to_de", "de_to_en"):
            assert result[branch][direction]["n"] == 24
            assert 0 <= result[branch][direction]["R@1"] <= 1
    assert result["token_map"]["sha256"] == synthetic.evaluation.file_identity(mapping_file)["sha256"]
    assert result["mapping_oracle"]["en_to_de"]["R@1"] == 1
    mapping_payload["source_hashes"]["german_train"] = "wrong"
    mapping_file.write_text(json.dumps(mapping_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="source hashes"):
        synthetic.load_token_map(mapping_file, bundle)


def test_existing_dataset_and_modified_inputs_are_rejected(bundle):
    with pytest.raises(FileExistsError):
        synthetic.generate_bundle(bundle, "asymmetric")
    train_path = bundle / "processed" / "en_train.jsonl"
    train_path.write_text(train_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        synthetic.audit_bundle(bundle)
