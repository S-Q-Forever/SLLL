"""Frozen shared-branch sentence retrieval for geometry-initialized V5.1.

Explicit pair IDs are scoring labels only. The model encodes each language's
text separately, using the frozen monolingual lookup and IDF. Candidate sets
remain fixed and candidate rows are independently reordered in each direction.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_v51 import align_pairs, file_identity, read_jsonl, resolve_path, write_result
from research.geometric_v51 import METHOD, build_from_alignment, encode_texts, load_snapshot
from research.synthetic_grounding import score_both


def tie_statistics(english, german):
    """Diagnostic only: no score adjustment or candidate selection."""
    english = F.normalize(english.float(), dim=-1)
    german = F.normalize(german.float(), dim=-1)
    similarity = english @ german.T
    output = {}
    for direction, matrix, queries, candidates in (
            ("en_to_de", similarity, english, german),
            ("de_to_en", similarity.T, german, english)):
        counts = matrix.eq(matrix.max(1, keepdim=True).values).sum(1)
        output[direction] = {
            "top1_exact_tied_queries": int(counts.gt(1).sum()),
            "maximum_top1_tie_size": int(counts.max()),
            "zero_norm_queries": int(queries.norm(dim=1).eq(0).sum()),
            "zero_norm_candidates": int(candidates.norm(dim=1).eq(0).sum()),
        }
    output["definition"] = "Exact float32 top-score equality; ranking resolves ties stably after the recorded random candidate permutation"
    return output


def evaluate(args):
    if args.batch_size < 1 or not 0 <= args.candidate_seed < 2**32 - 1:
        raise ValueError("batch-size must be positive; candidate-seed must fit uint32 with room for seed+1")
    source, target, output = [resolve_path(value) for value in (args.en_data, args.de_data, args.out)]
    if output.exists():
        raise FileExistsError(f"Refusing to replace evaluation evidence: {output}")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU/CUDA inference is supported")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; use --device cpu")
    if args.checkpoint is not None:
        checkpoint = resolve_path(args.checkpoint)
        model, snapshot = load_snapshot(checkpoint, device=device)
        recorded_method = snapshot["method"]
        identity = file_identity(checkpoint)
        origin = {"mode": "saved_geometric_snapshot", "step": snapshot.get("step"),
                  "training_state": snapshot.get("training_state", {}),
                  "initialization_seed": snapshot.get("initialization_seed")}
        del snapshot  # release optimizer/checkpoint tensors before inference
    else:
        directory = resolve_path(args.alignment_dir)
        model = build_from_alignment(directory).to(device).eval()
        recorded_method = METHOD
        identity = file_identity(directory / "manifest.json")
        origin = {"mode": "identity_initialized_from_alignment", "step": 0,
                  "initialization_seed": model.initialization_seed}
    english, german, pair_ids, pair_key = align_pairs(read_jsonl(source), read_jsonl(target))
    for language, rows in (("English", english), ("German", german)):
        if any(not isinstance(row.get("text"), str) or not row["text"].strip() for row in rows):
            raise ValueError(f"{language} paired rows need nonempty text")
    embedded, coverage = [], {}
    for language, short, rows in (("english", "en", english), ("german", "de", german)):
        values, stats = encode_texts(model, [row["text"] for row in rows], language,
                                    batch_size=args.batch_size, device=device, branch="shared")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite shared sentence embeddings")
        embedded.append(torch.from_numpy(values))
        coverage[short] = stats
    cosine = score_both(embedded[0], embedded[1], pair_ids, pair_ids, args.batch_size, args.candidate_seed)
    result = {
        "model": identity, "checkpoint": identity if args.checkpoint is not None else None,
        "model_origin": origin, "model_config": asdict(model.cfg), "method": recorded_method,
        "source": file_identity(source), "target": file_identity(target),
        "source_resources": model.sources,
        "evaluation_source": file_identity(Path(__file__)),
        "helper_sources": {name: file_identity(ROOT / name) for name in (
            "research/geometric_v51.py", "research/external_pooling.py", "research/synthetic_grounding.py",
            "research/word_geometry.py", "scripts/eval_v51.py", "slll/model_v51.py")},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_count": len(pair_ids), "pair_id_key": pair_key,
        "candidate_protocol": "all supplied paired IDs; independent candidate reorder per direction, stable tie ranking; no ID is encoded",
        "candidate_reorder_seeds": {"en_to_de": args.candidate_seed, "de_to_en": args.candidate_seed + 1},
        "duplicate_text_rows": {"en": len(english) - len({row["text"] for row in english}),
                                "de": len(german) - len({row["text"] for row in german})},
        "shared_word_forms_used": False, "paired_training": False,
        "external_mono_pretraining": True, "external_pretraining_evaluation_text_exclusion_verified": False,
        "pooling": "geometric shared output: token L2, frozen IDF content mean, sentence L2; long inputs chunked without token truncation",
        "shared": {"cosine": cosine, "coverage": coverage, "ties": tie_statistics(*embedded)},
        "runtime": {"device": str(device), "batch_size": args.batch_size, "torch": str(torch.__version__),
                    "numpy": np.__version__, "inference_autocast": False},
    }
    write_result(output, result)
    return result


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    model = ap.add_mutually_exclusive_group(required=True)
    model.add_argument("--ckpt", "--snapshot", "--checkpoint", dest="checkpoint", type=Path)
    model.add_argument("--alignment-dir", type=Path)
    ap.add_argument("--en-data", type=Path, required=True)
    ap.add_argument("--de-data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda", help="cpu, cuda, or cuda:N")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--candidate-seed", type=int, default=42)
    return ap


def main(argv=None):
    ap = parser()
    try:
        result = evaluate(ap.parse_args(argv))
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        ap.error(str(exc))
    print(json.dumps({"shared": {"cosine": {direction: result["shared"]["cosine"][direction]["R@1"]
                                             for direction in ("en_to_de", "de_to_en")}},
                      "candidate_count": result["candidate_count"]}), flush=True)
    return result


if __name__ == "__main__":
    main()
