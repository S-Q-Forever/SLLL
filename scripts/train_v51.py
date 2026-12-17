"""Unpaired V5.1 training with an explicit, versioned exact-resume contract.

Protocol v2 corrects padding/masking and routing-loss normalization. Original
encoder positions (none) are the default; sinusoidal positions are explicit.
Historical weights can be evaluated but are not exact-resumable
under the corrected protocol. Shared reconstruction and MLM weights stay 0.5.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
import numpy as np
import torch
import torch.nn.functional as F
from slll.model_v51 import Config, V51
from slll.checkpoint import atomic_save, load_checkpoint, save_checkpoint
from slll.token_dataset import MMapTokenDataset

PROTOCOL_VERSION = 2
SHARED_WEIGHT = MLM_WEIGHT = 0.5
PREFIXES = {"english": "en", "german": "de", "dog": "dog"}


def data_path(modality, split, data_dir=None, data_format='jsonl', mmap_dir=None):
    base = Path(data_dir) if data_dir is not None else R / "data" / "processed"
    if data_format not in ('jsonl', 'mmap'):
        raise ValueError('Unknown data format')
    suffix = 'jsonl'
    if data_format == 'mmap':
        base = Path(mmap_dir) if mmap_dir is not None else base / 'mmap'
        suffix = 'mmap.json'
    path = base / f"{PREFIXES[modality]}_{split}.{suffix}"
    if not path.exists() and split == "valid":
        path = base / f"{PREFIXES[modality]}_val.{suffix}"
    return path


def load(modality, split, data_dir=None, max_length=256, vocab=None, data_format='jsonl', mmap_dir=None):
    path = data_path(modality, split, data_dir, data_format, mmap_dir)
    if data_format == 'mmap':
        return MMapTokenDataset(path, max_length=max_length, vocab=vocab)
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            ids = json.loads(line).get("input_ids")
            if not isinstance(ids, list) or len(ids) < 2:
                raise ValueError(f"{path}:{line_number}: input_ids must contain BOS/EOS")
            if any(type(x) is not int or x < 0 or (vocab is not None and x >= vocab) for x in ids):
                raise ValueError(f"{path}:{line_number}: token outside vocabulary")
            while ids and ids[-1] == 0:
                ids.pop()
            if len(ids) < 2 or ids[0] != 2 or ids[-1] != 3 or any(x < 4 for x in ids[1:-1]):
                raise ValueError(f"{path}:{line_number}: expected BOS, content IDs >=4, EOS")
            if len(ids) > max_length:
                ids = ids[:max_length - 1] + [3]
            rows.append(ids)
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def pad(sequences):
    if not sequences or any(len(row) < 2 for row in sequences):
        raise ValueError("Each batch needs nonempty BOS/EOS sequences")
    width = max(map(len, sequences))
    ids = torch.zeros((len(sequences), width), dtype=torch.long)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for index, row in enumerate(sequences):
        ids[index, :len(row)] = torch.as_tensor(row)
        valid[index, :len(row)] = ids[index, :len(row)].ne(0)
    return ids, valid


def mk(ids, rng):
    """Mask ~15% of real content positions, with spans up to length three."""
    masked = ids.clone()
    labels = torch.full_like(ids, -100)
    positions = ids.ge(4).nonzero(as_tuple=True)[0].tolist()
    if not positions:
        return masked, labels
    target = max(1, int(len(positions) * 0.15))
    candidates = positions.copy()
    rng.shuffle(candidates)
    allowed, selected = set(positions), set()
    for start in candidates:
        for position in range(start, start + 3):
            if position in allowed:
                selected.add(position)
            if len(selected) == target:
                break
        if len(selected) == target:
            break
    chosen = sorted(selected)
    labels[chosen] = ids[chosen]
    masked[chosen] = 1
    return masked, labels


def get(dataset, step, bs, seed):
    """Deterministic epoch shuffling, retaining the final partial batch."""
    if not dataset or bs < 1 or step < 0:
        raise ValueError("Nonempty data, positive batch size and nonnegative step required")
    epoch, batch = divmod(step, math.ceil(len(dataset) / bs))
    generator = torch.Generator().manual_seed(seed * 100000 + epoch)
    indices = torch.randperm(len(dataset), generator=generator)[batch * bs:(batch + 1) * bs]
    return [dataset[i] for i in indices.tolist()]


class EpochBatchSampler:
    """Cache one epoch's exact get() permutation; resume remains step-derived."""
    def __init__(self, dataset, bs, seed):
        if not dataset or bs < 1:
            raise ValueError("Nonempty data and positive batch size required")
        self.dataset, self.bs, self.seed = dataset, bs, seed
        self.epoch, self.indices = None, None

    def get(self, step):
        if step < 0:
            raise ValueError("Nonnegative sampler step required")
        epoch, batch = divmod(step, math.ceil(len(self.dataset) / self.bs))
        if epoch != self.epoch:
            generator = torch.Generator().manual_seed(self.seed * 100000 + epoch)
            self.indices = torch.randperm(len(self.dataset), generator=generator)
            self.epoch = epoch
        indices = self.indices[batch * self.bs:(batch + 1) * self.bs]
        return [self.dataset[i] for i in indices.tolist()]


def masked_mlm_loss(logits, targets):
    active = targets.ne(-100)
    if not active.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[active].float(), targets[active], reduction="mean")


def routing_losses(normal_logits, shared_logits, targets, shared_rows):
    """Normalize both routes by ALL valid batch targets, preserving route frequency.

    shared_logits contains only rows selected by shared_rows. Group-specific
    denominators would cancel the intended dropout-probability weighting.
    """
    valid = targets.ne(0)
    denominator = valid.sum().clamp_min(1)
    ce = F.cross_entropy(normal_logits.float().flatten(0, 1), targets.flatten(),
                         ignore_index=0, reduction="none").view_as(targets)
    normal = (ce * (~shared_rows)[:, None] * valid).sum() / denominator
    shared = normal_logits.sum() * 0.0
    if shared_rows.any():
        shared = F.cross_entropy(shared_logits.float().flatten(0, 1), targets[shared_rows].flatten(),
                                 ignore_index=0, reduction="sum") / denominator
    return normal, shared


def autocast_context(device, precision):
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type,
                          dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def ev(model, data, mod, bs=32, device=None, precision="fp32", limit=256):
    device = device or next(model.parameters()).device
    previous_mode = model.training
    model.eval()
    totals = {"normal": 0.0, "shared": 0.0, "private": 0.0}
    count = correct = 0
    try:
        with torch.no_grad():
            for offset in range(0, min(len(data), limit), bs):
                ids, valid = pad(data[offset:min(offset + bs, limit)])
                ids, valid = ids.to(device), valid.to(device)
                rng = random.Random(123 + offset)
                masked = torch.stack([mk(row, rng)[0] for row in ids])
                targets = ids[:, 1:]
                count += int(targets.ne(0).sum())
                with autocast_context(device, precision):
                    for mode in totals:
                        logits = model(mod, masked, ids[:, :-1], ~valid, mode)["logits"]
                        totals[mode] += float(F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                                                              ignore_index=0, reduction="sum"))
                        if mode == "normal":
                            correct += int(((logits.argmax(-1) == targets) & targets.ne(0)).sum())
    finally:
        model.train(previous_mode)
    if not count:
        raise ValueError("Validation requires at least one target token")
    return {"nll": totals["normal"] / count, "shared_nll": totals["shared"] / count,
            "private_nll": totals["private"] / count, "acc": correct / count, "tokens": count}


def fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def validate_resume_payload(checkpoint, contract):
    state = checkpoint.get("extra", {}).get("training_state")
    if not isinstance(state, dict) or state.get("schema_version") != PROTOCOL_VERSION:
        raise ValueError("Legacy/incomplete checkpoint: exact resume requires protocol-v2 training_state; "
                         "keep historical weights for evaluation and start a distinct new run")
    if state.get("contract") != contract:
        raise ValueError("Resume contract mismatch: model, data fingerprints, total steps, device, precision "
                         "and optimization settings must match the saved run")
    required = ("model", "model_config", "optimizer", "scheduler", "rng", "step")
    if any(key not in checkpoint or checkpoint[key] is None for key in required):
        raise ValueError("Incomplete checkpoint: missing model/config, optimizer, scheduler or RNG state")
    if checkpoint["model_config"] != contract["model_config"]:
        raise ValueError("Checkpoint model_config differs from the resume contract")
    if "scaler" not in checkpoint["extra"]:
        raise ValueError("Incomplete checkpoint: missing scaler state")
    step = checkpoint["step"]
    if type(step) is not int or step < 0 or step > contract["run_config"]["steps"]:
        raise ValueError("Invalid checkpoint step")
    if state.get("sampler_step") != step or state.get("optimizer_updates") != step:
        raise ValueError("Checkpoint step, sampler and optimizer update counters disagree")
    counts = state.get("content_tokens_by_modality", {})
    if set(counts) != set(contract["model_config"]["vocabs"]) or any(type(v) is not int or v < 0 for v in counts.values()):
        raise ValueError("Invalid per-modality content token counters")
    if state.get("content_tokens") != sum(counts.values()):
        raise ValueError("Checkpoint content token counters disagree")
    if checkpoint["scheduler"].get("total_steps") != contract["run_config"]["scheduler"]["total_steps"]:
        raise ValueError("Checkpoint scheduler total_steps mismatch")
    if checkpoint["scheduler"].get("last_epoch") != step:
        raise ValueError("Checkpoint scheduler position does not match completed updates")
    return state


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task", choices=("en_de", "en_dog"), default="en_de")
    ap.add_argument("--encoder-position", choices=("none", "sinusoidal"), default="none")
    ap.add_argument("--train-language", choices=("both", "english", "german"), default="both",
                    help="For en_de, select loss/data/evaluation languages while retaining the complete two-branch model")
    ap.add_argument("--data-dir", type=Path, default=R / "data" / "processed")
    ap.add_argument("--data-format", choices=('jsonl', 'mmap'), default='jsonl')
    ap.add_argument("--mmap-dir", type=Path, help='Mmap descriptor directory; defaults to <data-dir>/mmap')
    for name, default in (("steps", 1500), ("bs", 8), ("seed", 42), ("save-every", 250),
                          ("log-every", 20), ("eval-limit", 256), ("d", 256), ("heads", 8),
                          ("enc-layers", 4), ("shared-layers", 6), ("private-layers", 4),
                          ("decoder-layers", 4), ("max-length", 256), ("english-vocab", 8192),
                          ("german-vocab", 8192), ("dog-vocab", 256)):
        ap.add_argument(f"--{name}", type=int, default=default)
    for name, default in (("p", 0.4), ("dropout", 0.1), ("lr", 2e-4), ("weight-decay", 0.01)):
        ap.add_argument(f"--{name}", type=float, default=default)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-after", type=int, help="Stop at this absolute step, preserving the original --steps schedule")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--fill-uninitialized-memory", action=argparse.BooleanOptionalAction, default=True,
                    help="Fill uninitialized allocations for safety; disable only for validated initialized-input paths. Deterministic algorithms remain enabled.")
    return ap


def _run_locked(args):
    for name in ("steps", "bs", "save_every", "log_every", "eval_limit", "d", "heads",
                 "enc_layers", "shared_layers", "private_layers", "decoder_layers"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.d % args.heads or not 0 <= args.p <= 1 or not 0 <= args.dropout < 1:
        raise ValueError("d must divide by heads; p must be [0,1], dropout [0,1)")
    if (not 3 <= args.max_length <= 256 or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0 or not 0 <= args.seed < 2**32):
        raise ValueError("Require max-length 3..256, positive lr, nonnegative weight-decay and seed")
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        raise ValueError("--stop-after must be within 1..--steps")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if device.type == "cpu" and args.precision != "fp32":
        raise ValueError("CPU training requires fp32: this platform cannot reliably run mixed-precision backward; use --precision fp32 or a CUDA device")
    if device.type == "cuda" and args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support BF16")
    out = args.out.resolve()
    if args.resume:
        if not (out / "last.pt").is_file() or not (out / "run_manifest.json").is_file():
            raise ValueError("--resume requires existing last.pt and run_manifest.json; no restart was performed")
    elif out.exists() and any(path.name != ".training.lock" for path in out.iterdir()):
        raise ValueError(f"Refusing to overwrite nonempty run directory: {out}; choose a new --out or explicit --resume")
    mods = ["english", "german"] if args.task == "en_de" else ["english", "dog"]
    if args.train_language != "both" and args.task != "en_de":
        raise ValueError("Single-language training requires --task en_de and retains both original branches")
    if args.train_language not in ("both", "english", "german"):
        raise ValueError("Unknown training language")
    active_mods = mods if args.train_language == "both" else [args.train_language]
    vocabs = {mod: getattr(args, f"{mod}_vocab") for mod in mods}
    if any(v < 5 for v in vocabs.values()):
        raise ValueError("Vocabularies must include special IDs and at least one content ID")
    cfg = Config(d=args.d, heads=args.heads, enc_layers=args.enc_layers,
                 shared_layers=args.shared_layers, private_layers=args.private_layers,
                 decoder_layers=args.decoder_layers, dropout=args.dropout, vocabs=vocabs,
                 encoder_position=args.encoder_position, max_len=args.max_length)
    data = {mod: {split: load(mod, split, args.data_dir, args.max_length, vocabs[mod],
                             args.data_format, args.mmap_dir)
                  for split in ("train", "valid")} for mod in active_mods}
    hashes = {mod: {split: (data[mod][split].data_fingerprint if args.data_format == 'mmap'
                           else fingerprint(data_path(mod, split, args.data_dir)))
                    for split in ("train", "valid")} for mod in active_mods}
    schedule = {"name": "OneCycleLR", "total_steps": args.steps + 2,
                "pct_start": max(0.05, 2 / (args.steps + 2))}
    run_config = {key: getattr(args, key) for key in ("task", "steps", "bs", "seed", "p", "max_length",
                  "lr", "weight_decay", "save_every", "log_every", "eval_limit", "precision",
                  "fill_uninitialized_memory")}
    run_config.update(device=str(device), scheduler=schedule, shared_weight=SHARED_WEIGHT, mlm_weight=MLM_WEIGHT)
    run_config.update(train_language=args.train_language, active_languages=active_mods,
                      encoder_position=args.encoder_position,
                      data_format=args.data_format,
                      sampler="epoch_cache_exact_legacy_get_indices")
    contract = {"protocol_version": PROTOCOL_VERSION, "model_config": asdict(cfg),
                "run_config": run_config, "data_fingerprints": hashes,
                "code_fingerprints": {name: fingerprint(R / name) for name in
                                      ("scripts/train_v51.py", "slll/model_v51.py", "slll/checkpoint.py", "slll/token_dataset.py")},
                "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "python": sys.version.split()[0],
                            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                            "cuda_version": torch.version.cuda,
                            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}}
    resume_state = None
    if args.resume:
        manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("contract") != contract:
            raise ValueError("Run manifest does not match requested resume configuration/data/runtime")
        checkpoint = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        resume_state = validate_resume_payload(checkpoint, contract)
        start = checkpoint["step"]
        if start >= args.steps:
            if (out / 'final.pt').exists():
                raise ValueError("Run is already complete; increasing --steps is a new run, not exact resume")
            atomic_save(checkpoint, out / 'final.pt')
            return {'step': start, 'out': str(out), 'event': 'finalized_complete_checkpoint'}
        del checkpoint
        if args.stop_after is not None and args.stop_after <= start:
            raise ValueError("--stop-after must be later than the resumed step")
    else:
        start = 0
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = args.fill_uninitialized_memory
    torch.backends.cudnn.benchmark = False
    model = V51(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr,
                                                   total_steps=schedule["total_steps"], pct_start=schedule["pct_start"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.precision == "fp16")
    counters = dict.fromkeys(mods, 0)
    if resume_state is not None:
        loaded = load_checkpoint(out / "last.pt", model, optimizer, scheduler, map_location="cpu")
        scaler.load_state_dict(loaded["extra"]["scaler"])
        counters.update(resume_state["content_tokens_by_modality"])
        del loaded
    if not args.resume:
        manifest = {"contract": contract, "data_rows": {m: {s: len(rows) for s, rows in splits.items()}
                                                       for m, splits in data.items()},
                    "protocol_changes": ["content-only span masking at 15%", "routes normalized by all valid target tokens",
                                         "shared and MLM weights remain 0.5", "independent modality shuffles with retained tails",
                                         f"encoder_position={args.encoder_position}; original architecture uses none",
                                         "explicit real autocast", "strict full-state resume",
                                         "active-language selection retains all model branches and queries"]}
        with (out / "run_manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
    started = time.monotonic()
    stop = args.stop_after or args.steps
    samplers = {mod: EpochBatchSampler(data[mod]["train"], args.bs, args.seed + mods.index(mod) * 1009)
                for mod in active_mods}
    with (out / "train.jsonl").open("a", encoding="utf-8") as log:
        if args.resume:
            log.write(json.dumps({"event": "resume", "from_step": start, "content_tokens": sum(counters.values())}) + "\n")
            log.flush()
        for step in range(start + 1, stop + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.zeros((), device=device)
            terms, routes = {}, {}
            for mod_index, mod in enumerate(mods):
                if mod not in active_mods:
                    continue
                seq = samplers[mod].get(step - 1)
                ids, valid = pad(seq)
                counters[mod] += int(ids.ge(4).sum())
                rng = random.Random(args.seed * 100000 + step * 17 + mod_index)
                pairs = [mk(row, rng) for row in ids]
                masked, labels = [torch.stack(values) for values in zip(*pairs)]
                # Prepare identical integer masks on CPU, avoiding per-row CUDA sync/kernels.
                ids, valid = ids.to(device), valid.to(device)
                masked, labels = masked.to(device), labels.to(device)
                route_rng = random.Random(args.seed * 100000 + step * 31 + mod_index)
                shared_rows = torch.tensor([route_rng.random() < args.p for _ in seq], device=device)
                targets = ids[:, 1:]
                with autocast_context(device, args.precision):
                    normal = model(mod, masked, ids[:, :-1], ~valid, "normal")
                    shared_logits = None
                    if shared_rows.any():
                        shared_logits = model(mod, masked[shared_rows], ids[shared_rows, :-1],
                                              ~valid[shared_rows], "shared")["logits"]
                    normal_loss, shared_loss = routing_losses(normal["logits"], shared_logits, targets, shared_rows)
                    mlm_loss = masked_mlm_loss(normal["mlm"], labels)
                    loss = loss + normal_loss + SHARED_WEIGHT * shared_loss + MLM_WEIGHT * mlm_loss
                terms[mod] = {"normal": float(normal_loss.detach()), "shared": float(shared_loss.detach()),
                              "mlm": float(mlm_loss.detach())}
                routes[mod] = {"shared_rows": int(shared_rows.sum()), "normal_rows": int((~shared_rows).sum()),
                               "target_tokens": int(targets.ne(0).sum()), "masked_tokens": int(labels.ne(-100).sum())}
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}; last checkpoint remains unchanged")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if step % args.log_every == 0 or step == stop:
                record = {"event": "train", "step": step, "resumed_from": start, "loss": float(loss.detach()),
                          "gn": float(grad_norm), "content_tokens": sum(counters.values()),
                          "content_tokens_by_modality": counters.copy(), "terms": terms, "modes": routes,
                          "sec": time.monotonic() - started, "lr": scheduler.get_last_lr()}
                print(json.dumps(record), flush=True)
                log.write(json.dumps(record) + "\n")
                log.flush()
            if step % args.save_every == 0 or step == stop:
                validation = {mod: ev(model, data[mod]["valid"], mod, args.bs, device, args.precision, args.eval_limit)
                              for mod in active_mods} if step % args.save_every == 0 else None
                state = {"schema_version": PROTOCOL_VERSION, "contract": contract, "sampler_step": step,
                         "optimizer_updates": step, "content_tokens": sum(counters.values()),
                         "content_tokens_by_modality": counters.copy()}
                extra = {"config": run_config, "training_state": state, "scaler": scaler.state_dict(),
                         "content_tokens": sum(counters.values()), "val": validation}
                save_checkpoint(out / "last.pt", model, optimizer, scheduler, step=step, extra=extra)
                if step == args.steps:
                    save_checkpoint(out / "final.pt", model, optimizer, scheduler, step=step, extra=extra)
    return {"step": stop, "content_tokens": sum(counters.values()), "out": str(out)}


def run(args):
    """Serialize the entire run, including reading any resume checkpoint."""
    args.out = (args.out if args.out.is_absolute() else R / args.out).resolve()
    args.data_dir = (args.data_dir if args.data_dir.is_absolute() else R / args.data_dir).resolve()
    if args.mmap_dir is not None:
        args.mmap_dir = (args.mmap_dir if args.mmap_dir.is_absolute() else R / args.mmap_dir).resolve()
        if args.data_format != 'mmap':
            raise ValueError('--mmap-dir requires --data-format mmap')
    if args.precision not in ('fp32', 'bf16'):
        raise ValueError('Supported training precision is fp32 or bf16')
    out = args.out.resolve()
    if args.resume:
        if not (out / "last.pt").is_file() or not (out / "run_manifest.json").is_file():
            raise ValueError("--resume requires existing last.pt and run_manifest.json; no restart was performed")
    elif out.exists() and any(out.iterdir()):
        raise ValueError(f"Refusing to overwrite nonempty run directory: {out}; choose a new --out or explicit --resume")
    out.mkdir(parents=True, exist_ok=True)
    lock_path = out / ".training.lock"
    try:
        with lock_path.open("x", encoding="utf-8") as stream:
            stream.write(str(os.getpid()))
    except FileExistsError as exc:
        raise ValueError(f"Training lock exists: {lock_path}; confirm the previous process stopped before recovery") from exc
    cuda_lock = R / '.cuda-training.lock'
    acquired_cuda = False
    previous_fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        needs_cuda = args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())
        if needs_cuda:
            try:
                with cuda_lock.open('x', encoding='utf-8') as stream:
                    stream.write(json.dumps({'pid': os.getpid(), 'out': str(out)}))
                acquired_cuda = True
            except FileExistsError as exc:
                raise ValueError(f'Another CUDA training run holds {cuda_lock}; wait for it to finish') from exc
        return _run_locked(args)
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = previous_fill
        if acquired_cuda:
            cuda_lock.unlink()
        lock_path.unlink()


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    try:
        return run(args)
    except (ValueError, FileNotFoundError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
