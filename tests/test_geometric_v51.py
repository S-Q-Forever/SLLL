"""CPU equivalence, serialization and training-signal tests for the candidate."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import geometric_v51 as geometry
from research.external_pooling import encode_sentences
from scripts.train_v51 import pad


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def resources():
    rng = np.random.default_rng(13)
    words = {"english": ["cat", "CAT", "dog", "quiet", "runs", "the", "outside", "."],
             "german": ["katze", "KATZE", "hund", "ruhig", "rennt", "die", "draussen", "."]}
    vectors = {language: rng.normal(size=(len(vocabulary), 8)).astype(np.float32)
               for language, vocabulary in words.items()}
    info = {language: {"words": vocabulary, "idf": [1, 7, 2, 3, 4, 1.5, 2.5, 5]}
            for language, vocabulary in words.items()}
    return vectors, info


def build(resources, **kwargs):
    vectors, info = resources
    return geometry.build_geometric_model(vectors, info, heads=2, max_len=6, dropout=0.1, **kwargs)


def test_identity_path_retains_three_queries_and_private_modules(resources):
    model = build(resources).eval()
    assert model.enc["english"] is model.enc["german"]
    assert model.emb["english"] is not model.emb["german"]
    assert set(model.q_priv) == {"english", "german"}
    assert model.q_shared.requires_grad and all(value.requires_grad for value in model.q_priv.values())
    assert model.priv["english"] is not model.priv["german"]
    assert model.dec["english"] is not model.dec["german"]
    assert all(not embedding.weight.requires_grad for embedding in model.emb.values())
    ids = torch.tensor([[2, 4, 6, 3, 0], [2, 8, 9, 10, 3]])
    for language in geometry.LANGUAGES:
        expected = model.emb[language](ids)
        torch.testing.assert_close(model.shared_states(language, ids), expected, rtol=0, atol=0)
        torch.testing.assert_close(model.encode(language, ids, ids.eq(0))["s"], expected, rtol=0, atol=0)
        assert model.emb[language].weight[:4].count_nonzero() == 0


@pytest.mark.parametrize("language", ["english", "german"])
def test_frozen_idf_pooling_equals_raw_aligned_baseline_including_long_oov_case(resources, language):
    vectors, info = resources
    model = build(resources)
    words = info[language]["words"]
    texts = [f"{words[0].upper()} {words[2]} {words[4]}", "unseen-only-token",
             " ".join(words[::2] * 9), f"{words[0]} {words[0]} {words[5]}"]
    expected, expected_stats = encode_sentences(texts, info[language], vectors[language])
    actual, stats = geometry.encode_texts(model, texts, language, batch_size=2)
    assert model.training  # inference helper must restore caller mode
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=3e-7)
    assert stats["known_tokens"] == expected_stats["known_tokens"]
    assert stats["all_oov_sentences"] == 1
    assert stats["truncated_known_tokens"] == 0
    sequences, train_stats = geometry.texts_to_sequences(model, texts, language)
    assert sequences[1] == [2, 3]
    assert len(sequences[2]) == model.cfg.max_len
    assert train_stats["truncated_known_tokens"] > 0
    assert sequences[0][1] == 4  # first lowercase collision wins, never the CAT row


def test_preservation_loss_clean_teacher_and_trainable_residuals(resources):
    model = build(resources).train()
    # Mixed nested modes must survive, rather than being reset by model.train().
    model.shared.net.layers[0].dropout1.eval()
    modes = {module: module.training for module in model.modules()}
    ids, _ = pad([[2, 4, 6, 3], [2, 9, 10, 3]])
    rng = torch.get_rng_state().clone()
    assert geometry.preservation_loss(model, "english", ids).item() < 1e-12
    assert torch.equal(rng, torch.get_rng_state())
    assert all(module.training == mode for module, mode in modes.items())
    with torch.no_grad():
        model.shared_extract.proj.weight[0, 1] += 0.2
    penalty = geometry.preservation_loss(model, "english", ids)
    assert penalty.item() > 0
    penalty.backward()
    assert model.shared_extract.proj.weight.grad.abs().sum() > 0
    assert model.emb["english"].weight.grad is None
    assert all(module.training == mode for module, mode in modes.items())
    model.zero_grad(set_to_none=True)
    assert geometry.preservation_loss(model, "english", torch.tensor([[2, 3]])).item() == 0
    with pytest.raises(ValueError, match="nonempty padding"):
        geometry.preservation_loss(model, "english", torch.zeros(1, 3, dtype=torch.long))
    assert all(module.training == mode for module, mode in modes.items())


def test_monolingual_objective_uses_clean_preservation_and_freezes_embeddings(resources):
    model = build(resources).eval()
    clean, _ = pad([[2, 4, 6, 3], [2, 9, 10, 3]])
    masked = clean.clone()
    masked[:, 1] = 1
    labels = torch.full_like(clean, -100)
    labels[:, 1] = clean[:, 1]
    shared_rows = torch.tensor([True, False])
    loss, terms = geometry.monolingual_objective(model, "english", clean, masked, labels,
                                                shared_rows, geometry_weight=10)
    assert torch.isfinite(loss)
    assert terms["geometry"].item() < 1e-12  # masked zero input is not used as teacher/output
    torch.testing.assert_close(loss, terms["normal"] + .5 * terms["shared"] + .5 * terms["mlm"] + 10 * terms["geometry"])
    before = model.emb["english"].weight.detach().clone()
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-4)
    loss.backward()
    assert model.dec["english"].head.weight.grad is not None
    assert model.shared.net.layers[0].linear2.weight.grad is not None
    optimizer.step()
    assert torch.equal(before, model.emb["english"].weight)


def test_snapshot_roundtrip_and_tied_weight_conflict_rejection(resources, tmp_path):
    model = build(resources).eval()
    path = tmp_path / "candidate.pt"
    geometry.save_snapshot(path, model, step=3, training_state={"geometry_weight": 10})
    restored, payload = geometry.load_snapshot(path)
    assert restored.enc["english"] is restored.enc["german"]
    assert restored.cfg.encoder_position == "none"
    assert payload["step"] == 3 and payload["training_state"]["geometry_weight"] == 10
    a, _ = geometry.encode_texts(model, ["cat dog", "quiet runs"], "english")
    b, _ = geometry.encode_texts(restored, ["cat dog", "quiet runs"], "english")
    np.testing.assert_array_equal(a, b)
    with pytest.raises(FileExistsError):
        geometry.save_snapshot(path, model)
    # A corrupt file must not silently let the second language overwrite the tied encoder.
    payload["model"]["enc.german.net.layers.0.linear2.weight"] = payload["model"]["enc.german.net.layers.0.linear2.weight"].clone() + 1
    corrupt = tmp_path / "corrupt.pt"
    torch.save(payload, corrupt)
    with pytest.raises(ValueError, match="conflicting"):
        geometry.load_snapshot(corrupt)


def test_alignment_resource_loader_keeps_frozen_source_identity(resources, tmp_path):
    vectors, info = resources
    for language, prefix in geometry.PREFIXES.items():
        np.save(tmp_path / f"{prefix}.npy", vectors[language], allow_pickle=False)
        (tmp_path / f"{prefix}.words.json").write_text(json.dumps(info[language]), encoding="utf-8")
    (tmp_path / "manifest.json").write_text('{"status":"complete"}', encoding="utf-8")
    model = geometry.build_from_alignment(tmp_path, heads=2, max_len=6)
    assert model.cfg.d == 8 and model.cfg.vocabs == {"english": 12, "german": 12}
    assert model.sources["english"]["vectors"]["sha256"] == geometry.file_identity(tmp_path / "en.npy")["sha256"]


def test_exact_old_contract_is_loadable_and_evaluation_preserves_recorded_method(resources, tmp_path):
    from research import evaluate_geometric_v51 as evaluator
    model = build(resources)
    snapshot = tmp_path / "new.pt"
    geometry.save_snapshot(snapshot, model)
    payload = torch.load(snapshot, map_location="cpu", weights_only=False)
    assert payload["method"] == geometry.METHOD and geometry.METHOD != geometry.OLD_METHOD
    payload["method"] = geometry.OLD_METHOD.copy()
    old = tmp_path / "old.pt"
    torch.save(payload, old)
    _, loaded = geometry.load_snapshot(old)
    assert loaded["method"] == geometry.OLD_METHOD
    for prefix, texts in (("en", ["cat dog", "quiet outside"]), ("de", ["katze hund", "ruhig draussen"])):
        (tmp_path / f"{prefix}.jsonl").write_text(
            "".join(json.dumps({"id": index, "text": text}) + "\n" for index, text in enumerate(texts)), encoding="utf-8")
    args = evaluator.parser().parse_args([
        "--ckpt", str(old), "--en-data", str(tmp_path / "en.jsonl"), "--de-data", str(tmp_path / "de.jsonl"),
        "--out", str(tmp_path / "old_evaluation.json"), "--device", "cpu"])
    result = evaluator.evaluate(args)
    assert result["method"] == geometry.OLD_METHOD
    payload["method"] = {**geometry.OLD_METHOD, "unknown_relaxation": True}
    invalid = tmp_path / "invalid.pt"
    torch.save(payload, invalid)
    with pytest.raises(ValueError, match="contract"):
        geometry.load_snapshot(invalid)
