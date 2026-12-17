"""Tiny CPU checks for scale MLM assets, targets, controls and confidence intervals."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import evaluate_scale_mlm as ev
from slll.model_v51 import Config, V51
from slll.token_dataset import pack_jsonl


def cfg(position="sinusoidal"):
    return Config(d=8, heads=2, enc_layers=1, shared_layers=1, private_layers=1,
                  decoder_layers=1, dropout=0, vocabs={"english": 16}, max_len=16,
                  encoder_position=position)


def records():
    result = ev.fixed_masks([[2, 5, 6, 7, 8, 9, 10, 11, 12, 3], [2, 6, 7, 8, 9, 3], [2, 8, 9, 10, 3]])
    for i, item in enumerate(result):
        item.update(sample_id=str(i), document_id="article_a" if i < 2 else "article_b")
    return result


def test_shuffle_preserves_mask_targets_specials_bag_and_global_rng():
    source = records()
    before = json.dumps(source, sort_keys=True)
    python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
    shuffled = ev.shuffle_visible(source)
    assert json.dumps(source, sort_keys=True) == before
    assert any(a["masked_ids"] != b["masked_ids"] for a, b in zip(source, shuffled))
    for a, b in zip(source, shuffled):
        assert a["targets"] == b["targets"]
        assert Counter(a["masked_ids"]) == Counter(b["masked_ids"])
        assert [(i, t) for i, t in enumerate(a["masked_ids"]) if t < 4] == [(i, t) for i, t in enumerate(b["masked_ids"]) if t < 4]
    assert random.getstate() == python_rng
    assert np.array_equal(np.random.get_state()[1], numpy_rng[1])
    assert torch.equal(torch.get_rng_state(), torch_rng)
    assert ev.shuffle_visible(source) == shuffled


def test_no_position_encoder_has_same_mask_scores_after_visible_permutation():
    torch.set_num_threads(4)
    model = V51(cfg("none"))
    model.train()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    def no_decoder(*args, **kwargs):
        raise AssertionError("Decoder must not be called")
    model.dec["english"].forward = no_decoder
    source = records()
    normal = ev.score_model(model, "english", source, 2)
    shuffled = ev.score_model(model, "english", ev.shuffle_visible(source), 2)
    assert normal["summary"]["token_CE"] == pytest.approx(shuffled["summary"]["token_CE"], abs=1e-6)
    assert model.training
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())


def test_per_sentence_mlm_statistics_aggregate_and_are_batch_invariant():
    model = V51(cfg()).eval()
    a = ev.score_model(model, "english", records(), 1)
    b = ev.score_model(model, "english", records(), 3)
    assert a["summary"]["targets"] == sum(sum(t != -100 for t in r["targets"]) for r in records())
    assert a["summary"]["nll_sum"] == pytest.approx(b["summary"]["nll_sum"], abs=2e-6)
    assert a["summary"]["top5_correct"] >= a["summary"]["top1_correct"]
    for left, right in zip(a["records"], b["records"]):
        assert left["nll_sum"] == pytest.approx(right["nll_sum"], abs=2e-6)


def test_bootstrap_cluster_weighting_direction_and_reproducibility():
    source = records()
    normal = [{"index": i, "nll_sum": 3 * n, "targets": n} for i, n in enumerate([1, 3, 2])]
    baseline = [{**r, "nll_sum": r["nll_sum"] + 2 * r["targets"]} for r in normal]
    result = ev.paired_bootstrap(normal, baseline, source)
    assert result["estimate"] == 2 and result["ci95_percentile"] == [2, 2]
    assert result["unit"] == "document_cluster" and result["groups"] == 2
    assert result["seed"] == 2026121409 and result["replicates"] == 2000
    assert result == ev.paired_bootstrap(normal, baseline, source)
    source[0]["document_id"] = None
    assert ev.paired_bootstrap(normal, baseline, source)["unit"] == "sentence"
    baseline[0]["targets"] += 1
    with pytest.raises(ValueError, match="target counts"):
        ev.paired_bootstrap(normal, baseline, source)


def test_unigram_mmap_and_jsonl_runtime_truncation_match(tmp_path):
    train = tmp_path / "en_train.jsonl"
    rows = [[2, 4, 5, 6, 7, 8, 9, 3], [2, 5, 5, 3], [2, 6, 7, 3, 0, 0]]
    train.write_text("".join(json.dumps({"input_ids": r}) + "\n" for r in rows), encoding="utf-8")
    descriptor = tmp_path / "en_train.mmap.json"
    pack_jsonl([train], descriptor, 16)
    a = ev.load_unigram(train, tmp_path / "json_counts.json", 16, 5)
    b = ev.load_unigram(descriptor, tmp_path / "mmap_counts.json", 16, 5)
    assert a["counts"] == b["counts"]
    assert b["counts"][4:10] == [1, 3, 2, 1, 0, 0]
    assert b["training_content_tokens"] == 7
    assert b["runtime_truncation"]["rows"] == 1 and b["runtime_truncation"]["removed_content_tokens"] == 3
    # The same source+runtime contract allows reuse across equivalent storage.
    assert ev.load_unigram(descriptor, tmp_path / "json_counts.json", 16, 5)["counts"] == a["counts"]
    with pytest.raises(ValueError, match="contract differs"):
        ev.load_unigram(descriptor, tmp_path / "mmap_counts.json", 16, 6)


def test_invalid_cached_counts_rejected(tmp_path):
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({"input_ids": [2, 5, 6, 3]}) + "\n", encoding="utf-8")
    path = tmp_path / "cache.json"
    result = ev.load_unigram(train, path, 16, 16)
    result["counts"][0] = 1
    path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="cached unigram"):
        ev.load_unigram(train, path, 16, 16)


def test_unigram_top1_top5_and_add_one_nll():
    saved = {"counts": [0, 0, 0, 0, 0, 9, 4, 3, 2, 1]}
    source = [{"index": 0, "targets": [-100, 5, 4, 9, -100]}]
    scores = ev.score_unigram(saved, source)
    assert scores["summary"]["top1_correct"] == 1
    assert scores["summary"]["top5_correct"] == 2
    assert scores["summary"]["targets"] == 3
    assert scores["summary"]["nll_sum"] == pytest.approx(-np.log(10 / 25) - np.log(1 / 25) - np.log(2 / 25))


@pytest.fixture
def assets(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    words = ["<pad>", "<mask>", "<bos>", "<eos>", "<unk>", "alpha", "beta", "gamma", "delta",
             "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda"]
    tokenizer = Tokenizer(models.WordLevel(dict(zip(words, range(16))), unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_path = tmp_path / "en_bpe8192.json"
    tokenizer.save(str(tok_path))
    train = tmp_path / "en_train.jsonl"
    valid = tmp_path / "en_valid.jsonl"
    texts = ["alpha beta gamma delta epsilon", "gamma delta beta alpha", "epsilon zeta eta theta iota kappa"]
    data = []
    for i, text in enumerate(texts):
        data.append({"text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                     "source_group_id": "one" if i < 2 else "two",
                     "input_ids": [2] + tokenizer.encode(text).ids + [3]})
    train.write_text("".join(json.dumps({"input_ids": r["input_ids"]}) + "\n" for r in data), encoding="utf-8")
    valid.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
    manifest_path = tmp_path / "en_manifest.json"
    manifest = {"language": "en", "outputs": {"en_train.jsonl": ev.fingerprint(train), "en_valid.jsonl": ev.fingerprint(valid)},
                "tokenizer": ev.fingerprint(tok_path), "bpe": {"max_model_content_tokens": 250}}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    config = cfg()
    model = V51(config)
    checkpoint = tmp_path / "final.pt"
    contract = {"model_config": asdict(config), "run_config": {"active_languages": ["english"]},
                "data_fingerprints": {"english": {"train": ev.fingerprint(train)}}}
    payload = {"model_config": asdict(config), "model": model.state_dict(), "step": 20,
               "extra": {"training_state": {"contract": contract, "content_tokens_by_modality": {"english": 100}}}}
    torch.save(payload, checkpoint)
    return SimpleNamespace(checkpoint=checkpoint, tokenizer=tok_path, train=train, valid=valid,
                           manifest=manifest_path, payload=payload, directory=tmp_path)


def test_asset_chain_accepts_only_active_monolingual_checkpoint(assets):
    result = ev.verify_assets(assets.checkpoint, "english", assets.manifest, assets.tokenizer, assets.valid, "valid")
    assert result["active_languages"] == ["english"] and result["verified"]
    assert result["training_content_tokens"] == 100
    assets.payload["extra"]["training_state"]["content_tokens_by_modality"]["english"] = 0
    torch.save(assets.payload, assets.checkpoint)
    with pytest.raises(ValueError, match="positive training exposure"):
        ev.verify_assets(assets.checkpoint, "english", assets.manifest, assets.tokenizer)


def test_asset_chain_rejects_same_size_wrong_tokenizer(assets):
    value = json.loads(assets.tokenizer.read_text(encoding="utf-8"))
    value["model"]["vocab"]["alpha"], value["model"]["vocab"]["beta"] = 6, 5
    assets.tokenizer.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="Tokenizer SHA256"):
        ev.verify_assets(assets.checkpoint, "english", assets.manifest, assets.tokenizer)


def test_asset_chain_rejects_wrong_train_or_eval_hash(assets):
    value = json.loads(assets.manifest.read_text(encoding="utf-8"))
    value["outputs"]["en_train.jsonl"]["sha256"] = "0" * 64
    assets.manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="training source SHA256"):
        ev.verify_assets(assets.checkpoint, "english", assets.manifest, assets.tokenizer)
    value["outputs"]["en_train.jsonl"] = ev.fingerprint(assets.train)
    assets.manifest.write_text(json.dumps(value), encoding="utf-8")
    assets.valid.write_text(assets.valid.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Evaluation file differs"):
        ev.verify_assets(assets.checkpoint, "english", assets.manifest, assets.tokenizer, assets.valid, "valid")


def test_records_verify_reencoding_and_runtime_truncation(assets):
    rows = ev.evaluation_records(assets.valid, assets.tokenizer, 16, 5, 250, 3)
    assert len(rows) == 3 and all(len(r["masked_ids"]) == 5 for r in rows)
    value = [json.loads(line) for line in assets.valid.read_text(encoding="utf-8").splitlines()]
    value[0]["input_ids"][1] = 15
    assets.valid.write_text("".join(json.dumps(r) + "\n" for r in value), encoding="utf-8")
    with pytest.raises(ValueError, match="re-encoding"):
        ev.evaluation_records(assets.valid, assets.tokenizer, 16, 16, 250, 3)


def test_small_complete_cpu_evaluation_has_shared_targets_ci_and_no_overwrite(assets):
    output = assets.directory / "mlm.json"
    args = SimpleNamespace(ckpt=str(assets.checkpoint), train=str(assets.train), eval_data=str(assets.valid),
                           data_manifest=str(assets.manifest), tokenizer=str(assets.tokenizer), out=str(output),
                           lang="english", split="valid", device="cpu", limit=3, bs=2, max_seconds=30,
                           unigram_cache=None, random_baseline=True)
    before_rng = torch.get_rng_state().clone()
    result = ev.evaluate(args)
    assert torch.equal(before_rng, torch.get_rng_state())
    assert output.is_file() and result["decoder_called"] is False and result["weights_updated"] is False
    assert result["conditions"]["normal"]["summary"]["targets"] == result["baselines"]["unigram"]["summary"]["targets"]
    assert result["paired_comparisons"]["shuffle_minus_normal"]["unit"] == "document_cluster"
    assert set(result["baselines"]) == {"unigram", "random_seed42"}
    assert result["paired_comparisons"]["unigram_minus_normal"]["seed"] == 2026121409
    assert result["runtime"]["device"] == "cpu" and result["runtime"]["elapsed_seconds"] > 0
    with pytest.raises(FileExistsError):
        ev.evaluate(args)
