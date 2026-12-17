"""Fixed-mask monolingual MLM diagnostics with visible-context permutation.

This measures masked-token prediction through the native embedding, positional
encoding, encoder and MLM head. No decoder, update, dictionary or pretrained
component is used. Comparators share the exact tokenizer and target masks.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.evaluate_original_mlm import (
    MASK_SEED, budget, fixed_masks, mask_identity, mlm_logits, sequences,
)
from scripts.train_v51 import fingerprint, pad
from slll.model_v51 import Config, V51
from slll.token_dataset import MMapTokenDataset

LANGUAGES = {"english": "en", "german": "de"}
SHUFFLE_SEED = 2026121408
BOOTSTRAP_SEED = 2026121409
BOOTSTRAP_REPLICATES = 2000
COUNT_POLICY = "All training rows after original max_len truncation; content IDs >=4 only; add-one over IDs 4..vocab-1"


def verify_assets(checkpoint, language, manifest_path, tokenizer_path, eval_path=None, split=None):
    """Verify one active language; return JSON metadata, never require a bilingual run."""
    from tokenizers import Tokenizer
    if language not in LANGUAGES:
        raise ValueError("Expected english or german")
    checkpoint = Path(checkpoint).resolve()
    checkpoint_identity = fingerprint(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("snapshot_kind") is not None or not isinstance(payload.get("model_config"), dict):
        raise ValueError("Require an original V51 checkpoint with explicit model_config")
    state = payload.get("extra", {}).get("training_state", {})
    contract = state.get("contract", {})
    if contract.get("model_config") != payload["model_config"]:
        raise ValueError("Checkpoint training contract/model_config differs or is absent")
    active = contract.get("run_config", {}).get("active_languages", [])
    exposure = state.get("content_tokens_by_modality", {}).get(language)
    if language not in active or type(exposure) is not int or exposure <= 0:
        raise ValueError("Requested monolingual branch was not active with positive training exposure")
    cfg = Config(**payload["model_config"])
    if language not in cfg.vocabs:
        raise ValueError("Requested language is missing from checkpoint model_config")
    trained = contract.get("data_fingerprints", {}).get(language, {}).get("train", {})
    if not isinstance(trained.get("path"), str) or not isinstance(trained.get("sha256"), str):
        raise ValueError("Missing checkpoint training source fingerprint")
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    short = LANGUAGES[language]
    declared_train = manifest.get("outputs", {}).get(Path(trained["path"]).name, {})
    if (manifest.get("language") != short or declared_train.get("sha256") != trained["sha256"]
            or declared_train.get("bytes") != trained.get("bytes")):
        raise ValueError("Data manifest does not match checkpoint training source SHA256/size/language")
    tokenizer_identity = fingerprint(tokenizer_path)
    if tokenizer_identity["sha256"] != manifest.get("tokenizer", {}).get("sha256"):
        raise ValueError("Tokenizer SHA256 differs from the checkpoint's training data manifest")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if (tokenizer.get_vocab_size() != cfg.vocabs[language] or
            [tokenizer.token_to_id(t) for t in ("<pad>", "<mask>", "<bos>", "<eos>", "<unk>")] != list(range(5))):
        raise ValueError("Tokenizer vocabulary/special IDs differ from checkpoint")
    verified_eval = None
    if eval_path is not None:
        if split not in ("valid", "test"):
            raise ValueError("Specify valid/test for an evaluation file")
        verified_eval = fingerprint(eval_path)
        expected_eval = manifest.get("outputs", {}).get(f"{short}_{split}.jsonl", {})
        if any(verified_eval[key] != expected_eval.get(key) for key in ("sha256", "bytes")):
            raise ValueError("Evaluation file differs from data manifest split SHA256/size")
    if fingerprint(checkpoint) != checkpoint_identity:
        raise ValueError("Checkpoint changed during asset verification")
    return {"verified": True, "language": language, "active_languages": active,
            "checkpoint": checkpoint_identity, "checkpoint_step": payload.get("step"),
            "model_config": asdict(cfg), "training_content_tokens": exposure,
            "checkpoint_train_fingerprint": trained, "data_manifest": fingerprint(manifest_path),
            "tokenizer": tokenizer_identity, "evaluation": verified_eval,
            "dataset_content_cap": manifest.get("bpe", {}).get("max_model_content_tokens", 250),
            "training_corpus_rehashed_during_asset_verification": False,
            "verification_chain": "checkpoint training JSONL SHA256/size -> data manifest -> tokenizer SHA256; evaluation split SHA256/size"}


def shuffle_visible(records, seed=SHUFFLE_SEED):
    """Preserve targets, special positions and the complete visible-token bag."""
    output = []
    for record in records:
        ids = list(record["masked_ids"])
        positions = [i for i, token in enumerate(ids) if token >= 4]
        values = [ids[i] for i in positions]
        random.Random(seed + record["index"]).shuffle(values)
        for position, token in zip(positions, values):
            ids[position] = token
        output.append({**record, "masked_ids": ids, "targets": list(record["targets"]),
                       "shuffle_seed": seed + record["index"]})
    return output


def evaluation_records(path, tokenizer_path, vocab, max_len, content_cap, limit):
    from tokenizers import Tokenizer
    if limit < 1 or max_len < 3 or type(content_cap) is not int or content_cap < 1:
        raise ValueError("Invalid limit or token-length contract")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    metadata = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("text"), str):
                raise ValueError("Evaluation rows must retain text for tokenizer identity checks")
            expected = [2] + tokenizer.encode(row["text"], add_special_tokens=False).ids[:content_cap] + [3]
            supplied = list(row.get("input_ids", []))
            while supplied and supplied[-1] == 0:
                supplied.pop()
            if supplied != expected:
                raise ValueError("Evaluation text re-encoding differs from stored input_ids")
            text_hash = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            if row.get("text_sha256", text_hash) != text_hash:
                raise ValueError("Evaluation text SHA256 differs from declared sample identity")
            group = row.get("source_group_id")
            if group is None or group == "":
                group = row.get("doc_id")
            metadata.append({"sample_id": text_hash,
                             "document_id": str(group) if type(group) in (str, int) and str(group) else None})
            if len(metadata) == limit:
                break
    if len(metadata) != limit:
        raise ValueError(f"Expected exactly {limit} evaluation rows, found {len(metadata)}")
    records = fixed_masks(sequences(path, vocab, max_len, limit))
    for record, meta in zip(records, metadata):
        record.update(meta)
    return records


def summarize_rows(rows):
    tokens = sum(r["targets"] for r in rows)
    if tokens < 1:
        raise ValueError("No masked targets")
    nll = sum(r["nll_sum"] for r in rows)
    top1 = sum(r["top1_correct"] for r in rows)
    top5 = sum(r["top5_correct"] for r in rows)
    ce = nll / tokens
    return {"rows": len(rows), "targets": tokens, "nll_sum": nll,
            "token_CE": ce, "PPL": math.exp(ce) if ce < 700 else None,
            "top1_correct": top1, "top1_accuracy": top1 / tokens,
            "top5_correct": top5, "top5_accuracy": top5 / tokens}


def score_model(model, language, records, batch_size, deadline=float("inf")):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    output = []
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(records), batch_size):
                budget(deadline)
                part = records[start:start + batch_size]
                ids, _ = pad([r["masked_ids"] for r in part])
                targets = torch.full_like(ids, -100)
                for i, record in enumerate(part):
                    targets[i, :len(record["targets"])] = torch.tensor(record["targets"])
                targets = targets.to(device)
                logits = mlm_logits(model, language, ids.to(device))
                active = targets.ne(-100)
                locations = active.nonzero(as_tuple=True)[0]
                truth = targets[active]
                selected = logits[active].float()
                nll = F.cross_entropy(selected, truth, reduction="none")
                guesses = selected.topk(min(5, selected.shape[-1]), dim=-1).indices
                parts = torch.zeros((len(part), 4), device=device, dtype=torch.float64)
                parts[:, 0].index_add_(0, locations, nll.double())
                parts[:, 1].index_add_(0, locations, guesses[:, 0].eq(truth).double())
                parts[:, 2].index_add_(0, locations, guesses.eq(truth[:, None]).any(-1).double())
                parts[:, 3].index_add_(0, locations, torch.ones_like(nll, dtype=torch.float64))
                for record, values in zip(part, parts.cpu().tolist()):
                    output.append({"index": record["index"], "sample_id": record.get("sample_id"),
                                   "nll_sum": values[0], "top1_correct": int(values[1]),
                                   "top5_correct": int(values[2]), "targets": int(values[3])})
    finally:
        model.train(was_training)
    return {"summary": summarize_rows(output), "records": output}


def load_unigram(train_path, cache_path, vocab_size, max_len, deadline=float("inf")):
    """Reusable original-format cache; validate mmap storage before trusting lineage."""
    if type(vocab_size) is not int or vocab_size < 5 or type(max_len) is not int or max_len < 3:
        raise ValueError("Invalid unigram vocabulary or runtime max_len")
    train_path, cache_path = Path(train_path).resolve(), Path(cache_path).resolve()
    dataset = None
    storage = None
    try:
        if train_path.name.endswith(".mmap.json"):
            dataset = MMapTokenDataset(train_path, max_length=max_len, vocab=vocab_size)
            anchor = dataset.data_fingerprint
            if not anchor.get("source_identity_only"):
                raise ValueError("Expected single-JSONL lineage for the monolingual data manifest")
            if dataset.manifest["min_stored_length"] < 3:
                raise ValueError("Unigram rows require nonempty content, consistently with JSONL")
            train_identity = {k: anchor[k] for k in ("path", "bytes", "sha256")}
            storage = anchor["storage"]
        else:
            train_identity = fingerprint(train_path)
        contract = {"train": train_identity, "vocab_size": vocab_size, "max_len": max_len,
                    "count_policy": COUNT_POLICY}
        if cache_path.exists():
            saved = json.loads(cache_path.read_text(encoding="utf-8"))
            counts = saved.get("counts")
            if saved.get("contract") != contract:
                raise ValueError("Existing unigram cache contract differs")
            if (not isinstance(counts, list) or len(counts) != vocab_size or any(type(n) is not int or n < 0 for n in counts)
                    or any(counts[:4]) or sum(counts) != saved.get("training_content_tokens")
                    or type(saved.get("training_rows")) is not int or saved["training_rows"] < 1):
                raise ValueError("Invalid cached unigram counts")
            saved["runtime_storage_verified_this_call"] = storage
            saved["training_jsonl_rehashed_this_call"] = dataset is None
            return saved
        counts = np.zeros(vocab_size, dtype=np.int64)
        truncated_rows = removed_tokens = 0
        if dataset is not None:
            # The dataset loader already validates BOS/EOS, bounds and full hashes.
            for start in range(0, dataset.token_count, 1048576):
                budget(deadline)
                chunk = np.asarray(dataset._tokens[start:start + 1048576], dtype=np.int64)
                counts += np.bincount(chunk, minlength=vocab_size)
            counts[:4] = 0
            for first in range(0, len(dataset), 262144):
                budget(deadline)
                offsets = dataset._offsets[first:min(first + 262144, len(dataset)) + 1]
                long_rows = np.flatnonzero(offsets[1:] - offsets[:-1] > max_len)
                for index in long_rows:
                    start, stop = int(offsets[index]), int(offsets[index + 1])
                    tail = np.asarray(dataset._tokens[start + max_len - 1:stop - 1], dtype=np.int64)
                    counts -= np.bincount(tail, minlength=vocab_size)
                    truncated_rows += 1; removed_tokens += len(tail)
            row_count = len(dataset)
        else:
            row_count = 0
            for row_count, ids in enumerate(sequences(train_path, vocab_size, max_len), 1):
                counts += np.bincount(np.asarray(ids[1:-1], dtype=np.int64), minlength=vocab_size)
                if row_count % 10000 == 0:
                    budget(deadline)
        if not row_count or int(counts.sum()) <= 0 or np.any(counts < 0):
            raise ValueError("Empty or inconsistent training content counts")
        saved = {"schema_version": 2, "contract": contract, "training_rows": row_count,
                 "training_content_tokens": int(counts.sum()), "counts": counts.tolist(),
                 "verified_runtime_storage": storage,
                 "runtime_truncation": {"rows": truncated_rows if dataset is not None else None,
                                        "removed_content_tokens": removed_tokens if dataset is not None else None,
                                        "counts_follow_runtime_max_len": True}}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("x", encoding="utf-8") as stream:
            json.dump(saved, stream, ensure_ascii=False, indent=2); stream.write("\n")
        saved["runtime_storage_verified_this_call"] = storage
        saved["training_jsonl_rehashed_this_call"] = dataset is None
        return saved
    finally:
        if dataset is not None:
            dataset.close()


def score_unigram(saved, records):
    counts = np.asarray(saved["counts"], dtype=np.int64)
    denominator = int(counts.sum()) + len(counts) - 4
    top = sorted(range(4, len(counts)), key=lambda token: (-int(counts[token]), token))[:5]
    rows = []
    for record in records:
        truth = [token for token in record["targets"] if token != -100]
        rows.append({"index": record["index"], "sample_id": record.get("sample_id"),
                     "nll_sum": sum(-math.log((int(counts[t]) + 1) / denominator) for t in truth),
                     "targets": len(truth), "top1_correct": sum(t == top[0] for t in truth),
                     "top5_correct": sum(t in top for t in truth)})
    return {"summary": summarize_rows(rows), "records": rows, "top5_token_ids": top,
            "tie_policy": "descending training count, then ascending token ID",
            "smoothing": "add one over content IDs 4..vocab_size-1", "evaluation_only": True}


def paired_bootstrap(normal, comparator, records, seed=BOOTSTRAP_SEED, replicates=BOOTSTRAP_REPLICATES):
    if len(normal) != len(comparator) or len(normal) != len(records) or replicates < 1:
        raise ValueError("Paired bootstrap inputs must have identical nonempty rows")
    complete_doc_ids = bool(records) and all(isinstance(r.get("document_id"), str) and r["document_id"] for r in records)
    grouped = {}
    for i, (a, b, record) in enumerate(zip(normal, comparator, records)):
        if a["index"] != b["index"] or a["index"] != record["index"] or a["targets"] != b["targets"]:
            raise ValueError("Paired bootstrap row IDs or target counts differ")
        key = record["document_id"] if complete_doc_ids else str(i)
        value = grouped.setdefault(key, [0., 0.])
        value[0] += b["nll_sum"] - a["nll_sum"]
        value[1] += a["targets"]
    values = np.asarray(list(grouped.values()), dtype=np.float64)
    if not len(values) or values[:, 1].sum() <= 0:
        raise ValueError("No paired targets for bootstrap")
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, replicates, 128):
        draws = rng.integers(0, len(values), size=(min(128, replicates - start), len(values)))
        totals = values[draws].sum(axis=1)
        samples.extend((totals[:, 0] / totals[:, 1]).tolist())
    return {"metric": "comparator_minus_normal_token_CE_nats", "positive_means": "normal model has lower NLL",
            "estimate": float(values[:, 0].sum() / values[:, 1].sum()),
            "ci95_percentile": np.percentile(samples, [2.5, 97.5]).tolist(),
            "unit": "document_cluster" if complete_doc_ids else "sentence",
            "groups": len(values), "rows": len(records), "replicates": replicates, "seed": seed,
            "token_weighting": "Within each resample, summed paired NLL differences divided by summed masked targets"}


def evaluate(args):
    started = time.monotonic()
    deadline = started + args.max_seconds
    if min(args.limit, args.bs, args.max_seconds) <= 0 or not math.isfinite(args.max_seconds):
        raise ValueError("limit, bs and max-seconds must be positive")
    torch.set_num_threads(4)
    output = Path(args.out).resolve()
    if output.exists():
        raise FileExistsError("Refusing to overwrite previous MLM evidence")
    assets = verify_assets(args.ckpt, args.lang, args.data_manifest, args.tokenizer, args.eval_data, args.split)
    cfg = Config(**assets["model_config"])
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if fingerprint(args.ckpt) != assets["checkpoint"]:
        raise ValueError("Checkpoint changed while loading model")
    with torch.random.fork_rng(devices=[]):
        model = V51(cfg)
    model.load_state_dict(payload["model"], strict=True)
    del payload
    model.to(args.device).eval()
    records = evaluation_records(args.eval_data, args.tokenizer, cfg.vocabs[args.lang], cfg.max_len,
                                 assets["dataset_content_cap"], args.limit)
    shuffled = shuffle_visible(records)
    cache_path = Path(args.unigram_cache).resolve() if args.unigram_cache else output.parent / f"unigram_{LANGUAGES[args.lang]}_max{cfg.max_len}.json"
    frequencies = load_unigram(args.train, cache_path, cfg.vocabs[args.lang], cfg.max_len, deadline)
    expected_train = assets["checkpoint_train_fingerprint"]
    if any(frequencies["contract"]["train"][key] != expected_train[key] for key in ("sha256", "bytes")):
        raise ValueError("Unigram training source differs from checkpoint training source")
    unigram = score_unigram(frequencies, records)
    normal = score_model(model, args.lang, records, args.bs, deadline)
    order_control = score_model(model, args.lang, shuffled, args.bs, deadline)
    baselines = {"unigram": unigram}
    if args.random_baseline:
        del model
        with torch.random.fork_rng(devices=[]):
            # Seed only the CPU constructor. torch.manual_seed also mutates
            # CUDA generators, which are outside this CPU-only RNG fork.
            torch.random.default_generator.manual_seed(42)
            random_model = V51(cfg).to(args.device).eval()
        baselines["random_seed42"] = score_model(random_model, args.lang, records, args.bs, deadline)
        del random_model
    comparisons = {"unigram_minus_normal": paired_bootstrap(normal["records"], unigram["records"], records),
                   "shuffle_minus_normal": paired_bootstrap(normal["records"], order_control["records"], records)}
    if "random_seed42" in baselines:
        comparisons["random_minus_normal"] = paired_bootstrap(normal["records"], baselines["random_seed42"]["records"], records)
    if args.device == "cuda":
        torch.cuda.synchronize()
    budget(deadline)
    result = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "language": args.lang,
        "split": args.split, "verified_assets": assets,
        "inputs": {"evaluation": fingerprint(args.eval_data), "unigram_cache": fingerprint(cache_path),
                   "unigram_training": frequencies["contract"]["train"],
                   "unigram_runtime_storage": frequencies["runtime_storage_verified_this_call"],
                   "unigram_training_jsonl_rehashed_this_call": frequencies["training_jsonl_rehashed_this_call"]},
        "masking": {"algorithm": "Original train_v51.mk independently before padding", "seed": MASK_SEED,
                    "rows": len(records), "requested_rows": args.limit,
                    "normal_mask_and_targets_sha256": mask_identity(records),
                    "shuffled_mask_and_targets_sha256": mask_identity(shuffled),
                    "records": records, "shuffled_records": shuffled},
        "shuffle": {"seed": SHUFFLE_SEED, "policy": "Only visible content IDs >=4 are permuted; targets, MASK/BOS/EOS/PAD positions, length and token bag unchanged",
                    "changed_rows": sum(a["masked_ids"] != b["masked_ids"] for a, b in zip(records, shuffled))},
        "conditions": {"normal": normal, "visible_content_shuffle": order_control}, "baselines": baselines,
        "paired_comparisons": comparisons,
        "relative_CE_to_unigram": normal["summary"]["token_CE"] / unigram["summary"]["token_CE"],
        "source_files": {"evaluator": fingerprint(__file__), "original_mlm_helpers": fingerprint(ROOT / "research/evaluate_original_mlm.py"),
                         "mask_implementation": fingerprint(ROOT / "scripts/train_v51.py"), "model": fingerprint(ROOT / "slll/model_v51.py"),
                         "mmap_implementation": fingerprint(ROOT / "slll/token_dataset.py")},
        "runtime": {"device": args.device, "torch": str(torch.__version__), "threads": torch.get_num_threads(),
                    "batch_size": args.bs, "elapsed_seconds": time.monotonic() - started,
                    "timing_scope": "Asset verification, unigram preparation, inference, bootstrap and fingerprints; excludes final JSON serialization/write"},
        "decoder_called": False, "weights_updated": False, "external_models_loaded": False, "paired_references_used": False,
        "limitations": ["Masked-token prediction and word-order sensitivity only; neither is a translation score or universal competence threshold.",
                        "The same fixed targets are used for every comparator; original mk may score UNK=4.",
                        "Training unigram counts are an evaluation baseline, not a model input.",
                        "Bootstrap resamples documents when every row has a document identity, otherwise sentences; near-duplicate documents may remain."]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ckpt", "train", "eval-data", "data-manifest", "tokenizer", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--lang", choices=tuple(LANGUAGES), required=True)
    p.add_argument("--split", choices=("valid", "test"), required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--limit", type=int, default=5000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--max-seconds", type=float, default=1200)
    p.add_argument("--unigram-cache")
    p.add_argument("--random-baseline", action="store_true")
    return p


if __name__ == "__main__":
    result = evaluate(parser().parse_args())
    print(json.dumps({"normal": result["conditions"]["normal"]["summary"],
                      "paired_comparisons": result["paired_comparisons"], "runtime": result["runtime"]}))
