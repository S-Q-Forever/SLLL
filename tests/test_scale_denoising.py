"""Tiny CPU end-to-end checks of masked-only free denoising generation."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from research import evaluate_scale_denoising as denoise
from research.evaluate_original_mlm import fixed_masks
from test_scale_mlm import assets  # Reuse only synthetic local CPU fixture.


def arguments(assets, output):
    return ["--checkpoint", str(assets.checkpoint), "--manifest", str(assets.manifest),
            "--tokenizer", str(assets.tokenizer), "--input", str(assets.valid),
            "--out", str(output), "--language", "english", "--split", "valid",
            "--limit", "2", "--device", "cpu", "--max-seconds", "30"]


def prepared_fixture_rows(assets, max_len=16):
    tokenizer = denoise.load_tokenizer(assets.tokenizer, 16)
    source = denoise.read_rows(assets.valid, 2)
    return source, denoise.prepare_rows(source, tokenizer, max_len)


def test_prepared_rows_use_original_masks_and_runtime_truncation(assets):
    source, prepared = prepared_fixture_rows(assets, max_len=5)
    runtime_ids = [row["input_ids"][:4] + [3] for row in source]
    expected = fixed_masks(runtime_ids)
    assert len(prepared) == 2
    for row, target in zip(prepared, expected):
        assert row["masked_ids"] == target["masked_ids"]
        assert row["labels"] == target["targets"]
        assert row["seed"] == target["seed"]
        assert row["truncated"] and row["model_content_tokens"] == 3
        assert all(row["masked_ids"][position] == 1 for position in row["positions"])
        assert row["masked_ids"][0] == 2 and row["masked_ids"][-1] == 3


def test_prepare_rejects_token_ids_that_do_not_reencode_from_text(assets):
    tokenizer = denoise.load_tokenizer(assets.tokenizer, 16)
    source = denoise.read_rows(assets.valid, 2)
    original = copy.deepcopy(source)
    source[0]["input_ids"][1] = 15
    with pytest.raises(ValueError, match="frozen tokenizer"):
        denoise.prepare_rows(source, tokenizer, 16)
    # Failure must not edit the second row or reinterpret gold as model input.
    assert source[1] == original[1]


def test_two_rows_both_routes_only_receive_masked_source_and_bos_prompt(assets, monkeypatch):
    _, prepared = prepared_fixture_rows(assets)
    expected_sources = [row["masked_ids"] for row in prepared]
    real_load = denoise.load_original
    real_generate = denoise.generate_sample
    calls, holders = [], {}
    # Thread-pool setup is a process-wide CLI concern; the separate subprocess
    # regression below exercises it unchanged. This in-process spy may run
    # after other torch tests have already fixed the interop pool.
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda count: None)

    def observed_load(*args, **kwargs):
        model, info = real_load(*args, **kwargs)
        holders["model"] = model
        holders["before"] = {k: v.clone() for k, v in model.state_dict().items()}
        return model, info

    def observed_generate(model, source_language, target_language, source_ids, *, mode, prompt, max_new_tokens):
        index = len(calls) // 2
        assert source_language == target_language == "english"
        assert mode == ("normal" if len(calls) % 2 == 0 else "shared")
        assert source_ids == expected_sources[index]
        assert prompt == [2]  # No correct-prefix or reference argument exists.
        assert source_ids != prepared[index]["input_ids"]
        assert max_new_tokens == 255
        encoder_inputs, decoder_inputs, private_inputs = [], [], []
        original_encode = model.encode

        def observed_encode(language, ids, padding):
            encoder_inputs.append(ids.detach().cpu().tolist())
            return original_encode(language, ids, padding)

        model.encode = observed_encode
        decoder_handle = model.dec["english"].register_forward_pre_hook(
            lambda module, inputs: decoder_inputs.append(inputs[0].detach().cpu().tolist()))
        merge_handle = model.merge["english"].register_forward_pre_hook(
            lambda module, inputs: private_inputs.append(inputs[1].detach().clone()))
        try:
            result = real_generate(model, source_language, target_language, source_ids,
                                   mode=mode, prompt=prompt, max_new_tokens=max_new_tokens)
        finally:
            model.encode = original_encode
            decoder_handle.remove(); merge_handle.remove()
        assert encoder_inputs == [[expected_sources[index]]]
        assert decoder_inputs and decoder_inputs[0] == [[2]]
        for step, inputs in enumerate(decoder_inputs):
            assert inputs == [[2] + result["generated_ids"][:step]]
        assert len(private_inputs) == 1
        null_private = model.null_p["english"].expand_as(private_inputs[0])
        if mode == "shared":
            assert torch.equal(private_inputs[0], null_private)
        else:
            assert not torch.equal(private_inputs[0], null_private)
        assert not any(parameter.grad is not None for parameter in model.parameters())
        calls.append((index, mode))
        return result

    monkeypatch.setattr(denoise, "load_original", observed_load)
    monkeypatch.setattr(denoise, "generate_sample", observed_generate)
    output = assets.directory / "denoising_spy.json"
    denoise.main(arguments(assets, output))
    result = json.loads(output.read_text(encoding="utf-8"))
    assert calls == [(0, "normal"), (0, "shared"), (1, "normal"), (1, "shared")]
    assert result["status"] == "complete" and len(result["records"]) == 4
    assert result["protocol"]["decoder_prompt_ids"] == [2]
    assert result["protocol"]["gold_prefix_or_reference_used_by_generation"] is False
    assert result["protocol"]["weights_updated"] is False
    for mode in ("normal", "shared"):
        assert result["summary_by_mode"][mode]["generations"] == 2
    for left, right in zip(result["records"][::2], result["records"][1::2]):
        assert left["masked_ids"] == right["masked_ids"]
        assert left["labels"] == right["labels"]
        assert left["generation"]["prompt_ids"] == right["generation"]["prompt_ids"] == [2]
    assert all(torch.equal(value, holders["model"].state_dict()[key])
               for key, value in holders["before"].items())


def test_real_tiny_cpu_cli_completes_two_rows_without_process_patches(assets):
    output = assets.directory / "denoising_cli.json"
    command = [sys.executable, "-m", "research.evaluate_scale_denoising", *arguments(assets, output)]
    completed = subprocess.run(command, cwd=str(Path(__file__).resolve().parents[1]),
                               capture_output=True, text=True, timeout=45)
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["status"] == "complete" and len(result["records"]) == 4
    assert result["verified_assets"]["active_languages"] == ["english"]
    assert {r["mode"] for r in result["records"]} == {"normal", "shared"}
    assert all(r["generation"]["prompt_ids"] == [2] for r in result["records"])
    assert all(r["generation"]["effective_max_new_tokens"] == 15 for r in result["records"])
    assert not (output.with_suffix(".json.tmp")).exists()


def test_existing_output_is_preserved_before_any_model_call(assets, monkeypatch):
    output = assets.directory / "already.json"
    output.write_text("existing evidence", encoding="utf-8")
    def forbidden(*args, **kwargs):
        raise AssertionError("Existing evidence must be rejected before loading model")
    monkeypatch.setattr(denoise, "load_original", forbidden)
    with pytest.raises(FileExistsError):
        denoise.main(arguments(assets, output))
    assert output.read_text(encoding="utf-8") == "existing evidence"


def test_generation_failure_preserves_incomplete_receipt(assets, monkeypatch):
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda count: None)
    def exhausted(*args, **kwargs):
        raise TimeoutError("fixture stopped before any generation")
    monkeypatch.setattr(denoise, "generate_sample", exhausted)
    output = assets.directory / "incomplete.json"
    with pytest.raises(TimeoutError, match="fixture stopped"):
        denoise.main(arguments(assets, output))
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["status"] == "incomplete"
    assert result["records"] == []
    assert result["error"].startswith("TimeoutError:")
    assert all(s["generations"] == 0 for s in result["summary_by_mode"].values())
