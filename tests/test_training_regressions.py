"""CPU-only regressions for corruption, route weighting and exact continuation."""
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import train_v51 as train


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_masks_only_content_and_handles_short_sequences():
    for ids in ([2, 4, 3, 0, 0], [2, 3, 0], [2, 4, 5, 6, 7, 3, 0], [2] + list(range(4, 24)) + [3, 0]):
        source = torch.tensor(ids)
        for seed in range(12):
            masked, labels = train.mk(source, random.Random(seed))
            active = labels.ne(-100)
            assert torch.equal(masked[source.lt(4)], source[source.lt(4)])
            assert not active[source.lt(4)].any()
            assert torch.equal(labels[active], source[active])
            content_count = int(source.ge(4).sum())
            assert int(active.sum()) == (max(1, int(content_count * .15)) if content_count else 0)


def test_empty_mlm_is_finite_differentiable_zero():
    logits = torch.randn(2, 4, 12, requires_grad=True)
    loss = train.masked_mlm_loss(logits, torch.full((2, 4), -100))
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.count_nonzero() == 0


def test_route_weights_retain_frequency_and_ignore_padding():
    targets = torch.tensor([[4, 3, 0], [5, 6, 3], [7, 3, 0], [8, 3, 0]])
    logits = torch.zeros(4, 3, 12, requires_grad=True)
    for route in ([False] * 4, [True] * 4, [True, False, False, False], [True, True, True, False]):
        rows = torch.tensor(route)
        normal, shared = train.routing_losses(logits, logits[rows], targets, rows)
        token_total = targets.ne(0).sum()
        expected_normal = torch.log(torch.tensor(12.0)) * targets[~rows].ne(0).sum() / token_total
        expected_shared = torch.log(torch.tensor(12.0)) * targets[rows].ne(0).sum() / token_total
        torch.testing.assert_close(normal, expected_normal)
        torch.testing.assert_close(shared, expected_shared)
        padded_logits = torch.cat((logits, torch.randn(4, 5, 12)), dim=1)
        padded_targets = torch.cat((targets, torch.zeros(4, 5, dtype=torch.long)), dim=1)
        n2, s2 = train.routing_losses(padded_logits, padded_logits[rows], padded_targets, rows)
        torch.testing.assert_close(normal, n2)
        torch.testing.assert_close(shared, s2)


def test_sampler_retains_tail_and_supports_small_datasets():
    data = list(range(5))
    epoch = [train.get(data, step, 2, 42) for step in range(3)]
    assert sorted(sum(epoch, [])) == data
    assert list(map(len, epoch)) == [2, 2, 1]
    assert train.get([42], 90, 8, 42) == [42]
    assert train.get(data, 7, 2, 42) == train.get(data, 7, 2, 42)


@pytest.fixture
def tiny_data(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    for language in ("en", "de"):
        for split in ("train", "valid"):
            rows = [[2, 4, 3], [2, 5, 6, 7, 3], [2, 8, 9, 3]]
            (folder / f"{language}_{split}.jsonl").write_text(
                "".join(json.dumps({"input_ids": row}) + "\n" for row in rows), encoding="utf-8")
    return folder


def options(data, out, *extra):
    return train.parser().parse_args([
        "--out", str(out), "--data-dir", str(data), "--task", "en_de",
        "--device", "cpu", "--precision", "fp32", "--steps", "4", "--bs", "2",
        "--d", "8", "--heads", "2", "--enc-layers", "1", "--shared-layers", "1",
        "--private-layers", "1", "--decoder-layers", "1", "--english-vocab", "12",
        "--german-vocab", "12", "--dropout", "0.2", "--save-every", "2",
        "--log-every", "1", "--eval-limit", "3", *extra])


def assert_nested_exact(first, second):
    if isinstance(first, torch.Tensor):
        assert torch.equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_nested_exact(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        assert len(first) == len(second)
        for left, right in zip(first, second):
            assert_nested_exact(left, right)
    else:
        assert first == second


def test_cpu_exact_resume_preserves_weights_optimizer_schedule_and_counts(tiny_data, tmp_path):
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    train.run(options(tiny_data, full))
    train.run(options(tiny_data, resumed, "--stop-after", "2"))
    assert not (resumed / "final.pt").exists()
    train.run(options(tiny_data, resumed, "--resume"))
    a = torch.load(full / "final.pt", map_location="cpu", weights_only=False)
    b = torch.load(resumed / "final.pt", map_location="cpu", weights_only=False)
    for key in ("model", "optimizer", "scheduler", "model_config"):
        assert_nested_exact(a[key], b[key])
    assert_nested_exact(a["extra"]["training_state"], b["extra"]["training_state"])
    assert_nested_exact(a["extra"]["scaler"], b["extra"]["scaler"])
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"])
    assert a["step"] == b["step"] == 4
    assert a["extra"]["content_tokens"] == 2 * 2 * (1 + 3 + 2)
    assert not (resumed / ".training.lock").exists()


def test_run_safety_and_resume_contract(tiny_data, tmp_path):
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="no restart"):
        train.run(options(tiny_data, out, "--resume"))
    assert not out.exists()
    train.run(options(tiny_data, out, "--stop-after", "1"))
    checkpoint_hash = train.fingerprint(out / "last.pt")["sha256"]
    with pytest.raises(ValueError, match="overwrite"):
        train.run(options(tiny_data, out))
    with pytest.raises(ValueError, match="manifest"):
        train.run(options(tiny_data, out, "--resume", "--steps", "5"))
    changed = tiny_data / "en_train.jsonl"
    changed.write_text(changed.read_text(encoding="utf-8").replace("4", "10"), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        train.run(options(tiny_data, out, "--resume"))
    assert train.fingerprint(out / "last.pt")["sha256"] == checkpoint_hash


def test_legacy_or_incomplete_resume_is_rejected():
    with pytest.raises(ValueError, match="Legacy/incomplete"):
        train.validate_resume_payload({"extra": {}, "step": 1500}, {})


def test_completed_checkpoint_can_finalize_after_write_failure(tiny_data, tmp_path):
    out = tmp_path / 'complete'
    train.run(options(tiny_data, out, '--max-length', '16'))
    original = torch.load(out / 'final.pt', weights_only=False)
    assert original['model_config']['max_len'] == 16
    (out / 'final.pt').unlink()
    result = train.run(options(tiny_data, out, '--max-length', '16', '--resume'))
    assert result['event'] == 'finalized_complete_checkpoint'
    recovered = torch.load(out / 'final.pt', weights_only=False)
    assert_nested_exact(original['model'], recovered['model'])
    with pytest.raises(ValueError, match='already complete'):
        train.run(options(tiny_data, out, '--max-length', '16', '--resume'))


def test_project_cuda_lock_and_relative_paths(tiny_data, tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'R', tmp_path)
    lock = tmp_path / '.cuda-training.lock'
    lock.write_text('existing owner', encoding='utf-8')
    args = options(tiny_data, Path('new_run'), '--device', 'cuda')
    with pytest.raises(ValueError, match='Another CUDA training run'):
        train.run(args)
    assert args.out == tmp_path / 'new_run'
    assert lock.read_text(encoding='utf-8') == 'existing owner'
    assert not (args.out / '.training.lock').exists()


def test_checkpoint_counter_and_scheduler_tampering_is_rejected(tiny_data, tmp_path):
    out = tmp_path / "run"
    train.run(options(tiny_data, out, "--stop-after", "1"))
    checkpoint = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    contract = checkpoint["extra"]["training_state"]["contract"]
    for target in ("content", "sampler", "scheduler", "scaler"):
        changed = deepcopy(checkpoint)
        if target == "content":
            changed["extra"]["training_state"]["content_tokens"] += 1
        elif target == "sampler":
            changed["extra"]["training_state"]["sampler_step"] += 1
        elif target == "scheduler":
            changed["scheduler"]["last_epoch"] += 1
        else:
            del changed["extra"]["scaler"]
        with pytest.raises(ValueError):
            train.validate_resume_payload(changed, contract)


def test_data_validation_and_eos_preserving_truncation(tiny_data):
    rows = train.load("english", "train", tiny_data, max_length=3, vocab=12)
    assert rows == [[2, 4, 3], [2, 5, 3], [2, 8, 3]]
    (tiny_data / "en_train.jsonl").write_text('{"input_ids":[2,4,0,5,3]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="expected BOS"):
        train.load("english", "train", tiny_data)


def test_bf16_context_actually_casts_cpu_operations():
    with train.autocast_context(torch.device("cpu"), "bf16"):
        value = torch.ones(4, 4) @ torch.ones(4, 4)
    assert value.dtype == torch.bfloat16


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_actual_cpu_cli(tiny_data, tmp_path, precision):
    out = tmp_path / precision
    command = [sys.executable, str(Path(train.__file__).resolve()), "--out", str(out),
               "--data-dir", str(tiny_data), "--device", "cpu", "--precision", precision,
               "--steps", "1", "--bs", "2", "--d", "8", "--heads", "2",
               "--enc-layers", "1", "--shared-layers", "1", "--private-layers", "1",
               "--decoder-layers", "1", "--english-vocab", "12", "--german-vocab", "12",
               "--save-every", "1", "--eval-limit", "3"]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=60,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
                                 "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    if precision == "bf16":
        assert result.returncode != 0
        assert "CPU training requires fp32" in result.stderr
        assert not (out / "last.pt").exists()
        return
    assert result.returncode == 0, result.stdout + result.stderr
    payload = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    assert payload["step"] == 1
    assert payload["extra"]["training_state"]["contract"]["run_config"]["precision"] == precision
