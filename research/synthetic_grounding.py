"""Known-factor substitution experiment; not an English/German benchmark.

Two independent monolingual corpora use separate hidden permutations of 64
latent content symbols. No paired examples or dictionary enter train_v51.
Paired heldout examples and the mapping oracle are used only by this evaluator.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

R = Path(__file__).resolve().parents[1]
CAMPAIGN = R / "research" / "campaign_20261214"
sys.path.insert(0, str(R))
from scripts import eval_v51 as evaluation

SYMBOLS = 64
VOCAB_SIZE = SYMBOLS + 4
SCHEMA = 1


def random_stream(seed, grammar, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, {"asymmetric": 0, "iid": 1}[grammar], stream]))


def transition_matrix(grammar, seed=42):
    if grammar == "iid":
        return np.full((SYMBOLS, SYMBOLS), 1 / SYMBOLS)
    if grammar != "asymmetric":
        raise ValueError("grammar must be asymmetric or iid")
    rng = random_stream(seed, grammar, 1)
    # All diagonal entries are distinct. Any permutation preserving this matrix
    # must fix every diagonal entry, so its only symbol automorphism is identity.
    # Directed preferred successors give additional asymmetric cooccurrences.
    diagonal = rng.permutation(np.linspace(0.06, 0.69, SYMBOLS))
    transition = np.zeros((SYMBOLS, SYMBOLS))
    for state in range(SYMBOLS):
        successors = [index for index in range(SYMBOLS) if index != state]
        preferred = rng.choice(successors, 3, replace=False)
        off = np.full(SYMBOLS, 0.12 / (SYMBOLS - 1))
        off[state] = 0
        off[preferred] += np.array([0.44, 0.28, 0.16])
        transition[state] = (1 - diagonal[state]) * off
        transition[state, state] = diagonal[state]
    assert np.allclose(transition.sum(1), 1)
    assert len(np.unique(transition.diagonal())) == SYMBOLS
    assert not np.allclose(transition, transition.T)
    return transition


def sample_sequences(rng, count, length, transition, grammar):
    if grammar == "iid":
        return rng.integers(0, SYMBOLS, size=(count, length))
    output = np.empty((count, length), dtype=np.int64)
    output[:, 0] = rng.integers(0, SYMBOLS, size=count)
    cdf = transition.cumsum(1)
    cdf[:, -1] = 1.0
    for position in range(1, length):
        uniforms = rng.random(count)
        output[:, position] = (uniforms[:, None] > cdf[output[:, position - 1]]).sum(1)
    return output


def unique_samples(rng, count, length, transition, grammar, seen):
    samples, attempts = [], 0
    while len(samples) < count:
        size = min(4096, max(32, count - len(samples)))
        for row in sample_sequences(rng, size, length, transition, grammar):
            key = tuple(row.tolist())
            attempts += 1
            if key not in seen:
                seen.add(key)
                samples.append(key)
            if len(samples) == count:
                break
        if attempts > max(10000, count * 100):
            raise RuntimeError("Too many duplicate samples; increase sequence length")
    return samples, attempts - count


def hidden_permutations(seed, grammar):
    rng = random_stream(seed, grammar, 2)
    english = rng.permutation(SYMBOLS) + 4
    # Remove same-ID symbol matches, so shared numeric token IDs give no anchors.
    for _ in range(1000):
        german = rng.permutation(SYMBOLS) + 4
        if np.all(english != german):
            return {"english": english.tolist(), "german": german.tolist()}
    raise RuntimeError("Could not sample disjoint language codebooks")


def encode(sequence, permutation):
    return [2] + [permutation[symbol] for symbol in sequence] + [3]


def decode(sequence, permutation):
    inverse = {token: index for index, token in enumerate(permutation)}
    evaluation.validate_sequence(sequence, VOCAB_SIZE)
    return tuple(inverse[token] for token in sequence[1:-1])


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_bundle(directory, grammar, seed=42, train_rows=8192, valid_rows=512,
                    eval_rows=256, length=16):
    """Generate independently drawn corpora conditioned on sentence disjointness."""
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError(f"Refusing to replace existing synthetic bundle: {directory}")
    if min(train_rows, valid_rows, eval_rows) < 1 or not 4 <= length <= 254 or not 0 <= seed < 2**32:
        raise ValueError("Positive split sizes, content length 4..254 and uint32 seed required")
    transition = transition_matrix(grammar, seed)
    permutations = hidden_permutations(seed, grammar)
    seen = set()
    heldout, rejected = unique_samples(random_stream(seed, grammar, 3), eval_rows, length,
                                       transition, grammar, seen)
    rejection_counts = {"heldout": rejected}
    id_rng = random_stream(seed, grammar, 4)
    pair_ids = [f"pair-{value:016x}" for value in id_rng.choice(np.iinfo(np.int64).max, eval_rows, replace=False)]
    corpora = {}
    for modality_index, (modality, prefix) in enumerate((("english", "en"), ("german", "de"))):
        for split_index, (split, count) in enumerate((("train", train_rows), ("valid", valid_rows))):
            latent, rejected = unique_samples(random_stream(seed, grammar, 10 + 2 * modality_index + split_index),
                                              count, length, transition, grammar, seen)
            rejection_counts[f"{prefix}_{split}"] = rejected
            corpora[f"processed/{prefix}_{split}.jsonl"] = [
                {"input_ids": encode(sequence, permutations[modality])} for sequence in latent]
        order = random_stream(seed, grammar, 20 + modality_index).permutation(eval_rows)
        corpora[f"evaluation/{prefix}_heldout.jsonl"] = [
            {"id": pair_ids[index], "input_ids": encode(heldout[index], permutations[modality])}
            for index in order]
    # Both latent disjointness and surface disjointness are checked before writing.
    train_surface = {tuple(row["input_ids"]) for name, rows in corpora.items() if name.startswith("processed/") for row in rows}
    eval_surface = {tuple(row["input_ids"]) for name, rows in corpora.items() if name.startswith("evaluation/") for row in rows}
    if train_surface & eval_surface:
        raise RuntimeError("Accidental cross-language surface collision; choose a different dataset seed")
    directory.mkdir(parents=True)
    for subdirectory in ("processed", "evaluation", "oracle_only"):
        (directory / subdirectory).mkdir()
    for name, rows in corpora.items():
        write_jsonl(directory / name, rows)
    oracle = {"scope": "generation/audit/scoring only; never consumed by the trainer",
              "latent_to_token": permutations, "transition_matrix": transition.tolist()}
    evaluation.write_result(directory / "oracle_only" / "hidden_mapping.json", oracle)
    manifest = {
        "schema_version": SCHEMA, "experiment": "known-factor synthetic substitution; not natural-language translation",
        "grammar": grammar, "generation_seed": seed, "symbols": SYMBOLS, "vocab_size": VOCAB_SIZE,
        "content_length": length, "train_rows_per_language": train_rows, "valid_rows_per_language": valid_rows,
        "heldout_pairs": eval_rows, "candidate_reorder_seed": seed + 100000,
        "training_access": "processed/* only: input_ids only, no pair IDs, dictionaries or latent labels",
        "sampling": "independent RNG streams per language/split; rejection enforces global latent sentence disjointness",
        "deduplication": "all train/valid sentences and heldout latent pairs distinct; each language heldout independently shuffled",
        "identifiability": ("population identifiable up to the fixed symbol identity: all self-transition probabilities distinct; finite-data learning not guaranteed"
                            if grammar == "asymmetric" else "non-identifiable: uniform iid law invariant under every symbol permutation"),
        "rejected_duplicates": rejection_counts,
        "files": {name: evaluation.file_identity(directory / name) for name in sorted(corpora)},
        "oracle_file": evaluation.file_identity(directory / "oracle_only" / "hidden_mapping.json"),
        "generator": evaluation.file_identity(Path(__file__)),
    }
    evaluation.write_result(directory / "dataset_manifest.json", manifest)
    return manifest


def audit_bundle(directory):
    """Read-only integrity audit; oracle decoding is never passed to training."""
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA or manifest.get("symbols") != SYMBOLS:
        raise ValueError("Unsupported synthetic schema")
    oracle_path = directory / "oracle_only" / "hidden_mapping.json"
    if evaluation.file_identity(oracle_path)["sha256"] != manifest["oracle_file"]["sha256"]:
        raise ValueError("Oracle hash mismatch")
    permutations = json.loads(oracle_path.read_text(encoding="utf-8"))["latent_to_token"]
    all_train, all_surface_train, all_surface_eval, paired = set(), set(), set(), {}
    for name, identity in manifest["files"].items():
        path = directory / name
        if evaluation.file_identity(path)["sha256"] != identity["sha256"]:
            raise ValueError(f"Dataset hash mismatch: {name}")
        rows = evaluation.read_jsonl(path)
        modality = "english" if path.name.startswith("en_") else "german"
        latent = [decode(row["input_ids"], permutations[modality]) for row in rows]
        if any(len(sequence) != manifest["content_length"] for sequence in latent) or len(set(latent)) != len(latent):
            raise ValueError(f"Wrong content length or duplicate sentence: {name}")
        if name.startswith("processed/"):
            if any(set(row) != {"input_ids"} for row in rows):
                raise ValueError("Training/validation files must contain input_ids only")
            if all_train.intersection(latent):
                raise ValueError("Latent sentence repeated across monolingual training/validation corpora")
            all_train.update(latent)
            all_surface_train.update(tuple(row["input_ids"]) for row in rows)
        else:
            ids = [row.get("id") for row in rows]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate heldout pair IDs")
            paired[modality] = dict(zip(ids, latent))
            all_surface_eval.update(tuple(row["input_ids"]) for row in rows)
    if paired["english"] != paired["german"] or len(paired["english"]) != manifest["heldout_pairs"]:
        raise ValueError("Heldout pairs disagree or count differs from manifest")
    if all_train.intersection(paired["english"].values()):
        raise ValueError("Heldout latent sentence seen in training")
    if all_surface_train.intersection(all_surface_eval):
        raise ValueError("Heldout surface sentence seen in training")
    return {"passed": True, "grammar": manifest["grammar"], "monolingual_train_valid_sentences": len(all_train),
            "heldout_pairs": len(paired["english"]), "latent_train_eval_overlap": 0,
            "training_contains_pair_ids_or_mapping": False}


@torch.inference_mode()
def retrieval_with_ids(queries, candidates, query_ids, candidate_ids, batch_size=32, reorder_seed=42):
    """Score against independently reordered fixed candidates, using IDs only as gold."""
    if (queries.ndim != 2 or candidates.ndim != 2 or queries.shape[1] != candidates.shape[1]
            or len(queries) != len(query_ids) or len(candidates) != len(candidate_ids) or batch_size < 1):
        raise ValueError("Embedding sizes and IDs do not match")
    if (len(set(query_ids)) != len(query_ids) or len(set(candidate_ids)) != len(candidate_ids)
            or set(query_ids) != set(candidate_ids) or not query_ids):
        raise ValueError("Expected equal nonempty sets of unique pair IDs")
    if not torch.isfinite(queries).all() or not torch.isfinite(candidates).all():
        raise ValueError("Nonfinite retrieval embeddings")
    order = np.random.default_rng(reorder_seed).permutation(len(candidate_ids)).tolist()
    candidate_ids = [candidate_ids[index] for index in order]
    candidates = F.normalize(candidates[order].float(), dim=-1)
    queries = F.normalize(queries.float(), dim=-1)
    by_id = {key: index for index, key in enumerate(candidate_ids)}
    ranks, predictions = [], []
    for start in range(0, len(queries), batch_size):
        similarities = queries[start:start + batch_size] @ candidates.T
        rankings = similarities.argsort(dim=1, descending=True, stable=True)
        targets = torch.tensor([by_id[key] for key in query_ids[start:start + batch_size]], device=rankings.device)
        batch_ranks = (rankings == targets[:, None]).long().argmax(1).tolist()
        for offset, rank in enumerate(batch_ranks):
            index, top = start + offset, int(rankings[offset, 0])
            ranks.append(rank)
            predictions.append({"pair_id": query_ids[index], "rank": rank + 1,
                                "top1_pair_id": candidate_ids[top],
                                "paired_cosine": float(similarities[offset, targets[offset]])})
    return {**evaluation.metrics(ranks), "per_sample": predictions, "candidate_ids": candidate_ids,
            "candidate_reorder_seed": reorder_seed}


def score_both(english, german, english_ids, german_ids, batch_size, seed):
    return {"en_to_de": retrieval_with_ids(english, german, english_ids, german_ids, batch_size, seed),
            "de_to_en": retrieval_with_ids(german, english, german_ids, english_ids, batch_size, seed + 1)}


def oracle_embeddings(rows, permutation):
    sequences = [decode(row["input_ids"], permutation) for row in rows]
    # Positional one-hot representations give equal vectors iff sentences match.
    return F.one_hot(torch.tensor(sequences), num_classes=SYMBOLS).float().flatten(1)


def load_token_map(path, directory):
    """Accept a bijection with hashes of the two actual monolingual train files."""
    path, directory = Path(path).resolve(), Path(directory).resolve()
    if path.is_relative_to(directory / "oracle_only"):
        raise ValueError("Oracle files cannot be supplied as learned token maps")
    payload = json.loads(path.read_text(encoding="utf-8"))
    sources = payload.get("source_hashes", {})
    for modality, prefix in (("english", "en"), ("german", "de")):
        expected = evaluation.file_identity(directory / "processed" / f"{prefix}_train.jsonl")["sha256"]
        if sources.get(f"{modality}_train") != expected:
            raise ValueError("Token-map source hashes must match both monolingual training files")
    raw = payload.get("target_to_source")
    if not isinstance(raw, dict):
        raise ValueError("Token map requires target_to_source dictionary")
    if any(not str(key).isdigit() or type(value) is not int for key, value in raw.items()):
        raise ValueError("Token-map keys and values must be integer token IDs")
    mapping = {int(key): value for key, value in raw.items()}
    content = set(range(4, VOCAB_SIZE))
    if (set(mapping) - set(range(VOCAB_SIZE)) or set(mapping) & content != content
            or {mapping[token] for token in content} != content
            or any(mapping.get(token, token) != token for token in range(4))):
        raise ValueError("Token map must be a content-token bijection preserving special IDs 0..3")
    mapping.update({token: token for token in range(4)})
    return mapping, {**evaluation.file_identity(path), "source_hash_check": "matched both training files",
                     "method": payload.get("method", "unspecified")}


def evaluate_model(model, directory, device="cpu", batch_size=32, token_map=None):
    """Reusable branch scoring for an already constructed baseline/candidate model."""
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "dataset_manifest.json").read_text(encoding="utf-8"))
    en_rows = evaluation.read_jsonl(directory / "evaluation" / "en_heldout.jsonl")
    de_rows = evaluation.read_jsonl(directory / "evaluation" / "de_heldout.jsonl")
    en_ids, de_ids = [row["id"] for row in en_rows], [row["id"] for row in de_rows]
    en_sequences, de_sequences = [row["input_ids"] for row in en_rows], [row["input_ids"] for row in de_rows]
    if model.cfg.vocabs != {"english": VOCAB_SIZE, "german": VOCAB_SIZE}:
        raise ValueError("Synthetic evaluation requires 68-token vocabularies in both languages")
    if model.cfg.max_len < manifest["content_length"] + 2:
        raise ValueError("Checkpoint max_len would truncate synthetic heldout sequences")
    result = {"audit": audit_bundle(directory), "token_map": None}
    if token_map is not None:
        mapping, identity = load_token_map(token_map, directory)
        de_sequences = [[mapping[token] for token in sequence] for sequence in de_sequences]
        result["token_map"] = identity
    model = model.to(device).eval()
    en_shared, en_private = evaluation.encode_pooled(model, "english", en_sequences, batch_size, device)
    de_shared, de_private = evaluation.encode_pooled(model, "german", de_sequences, batch_size, device)
    for name, english, german in (
            ("shared", en_shared, de_shared), ("private", en_private, de_private),
            ("both", torch.cat((en_shared, en_private), -1), torch.cat((de_shared, de_private), -1))):
        result[name] = score_both(english, german, en_ids, de_ids, batch_size, manifest["candidate_reorder_seed"])
    return result


def evaluate_bundle(directory, checkpoint=None, device="cpu", batch_size=32, random_init=False, seed=42, token_map=None):
    directory = Path(directory).resolve()
    audit = audit_bundle(directory)
    manifest_path = directory / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    en_rows = evaluation.read_jsonl(directory / "evaluation" / "en_heldout.jsonl")
    de_rows = evaluation.read_jsonl(directory / "evaluation" / "de_heldout.jsonl")
    en_ids, de_ids = [row["id"] for row in en_rows], [row["id"] for row in de_rows]
    candidates_seed = manifest["candidate_reorder_seed"]
    result = {"experiment": manifest["experiment"], "grammar": manifest["grammar"],
              "audit": audit, "random_init": random_init, "evaluation_seed": seed,
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": evaluation.file_identity(manifest_path), "chance_R@1": 1 / len(en_ids),
              "candidate_protocol": "full fixed heldout set, independently permuted candidates in each direction; pair IDs are scoring labels only"}
    if checkpoint is not None:
        model, metadata = evaluation.load_model(checkpoint, "en_de", device, random_init, seed)
        result.update(checkpoint=evaluation.file_identity(checkpoint), model=metadata)
        result.update(evaluate_model(model, directory, device, batch_size, token_map))
    elif token_map is not None:
        raise ValueError("--token-map requires a checkpoint/model; it is not an oracle input")
    oracle = json.loads((directory / "oracle_only" / "hidden_mapping.json").read_text(encoding="utf-8"))
    mappings = oracle["latent_to_token"]
    result["mapping_oracle"] = {"scope": "known substitution mapping and positional one-hot scoring upper bound; not learned",
                                **score_both(oracle_embeddings(en_rows, mappings["english"]),
                                             oracle_embeddings(de_rows, mappings["german"]),
                                             en_ids, de_ids, batch_size, candidates_seed)}
    return result


def campaign_output(path):
    path = evaluation.resolve_path(path)
    if not path.is_relative_to(CAMPAIGN.resolve()):
        raise ValueError(f"Experiment outputs must remain under {CAMPAIGN}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--root", default=str(CAMPAIGN / "synthetic"))
    generate.add_argument("--grammar", choices=("asymmetric", "iid", "both"), default="both")
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--train-rows", type=int, default=8192)
    generate.add_argument("--valid-rows", type=int, default=512)
    generate.add_argument("--eval-rows", type=int, default=256)
    generate.add_argument("--length", type=int, default=16)
    check = sub.add_parser("check")
    check.add_argument("--data", required=True)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--ckpt")
    evaluate.add_argument("--token-map", help="German content-token to English content-token map with monolingual source hashes")
    evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    evaluate.add_argument("--batch-size", type=int, default=32)
    evaluate.add_argument("--random", action="store_true")
    evaluate.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            root = campaign_output(args.root)
            grammars = ("asymmetric", "iid") if args.grammar == "both" else (args.grammar,)
            for grammar in grammars:
                generate_bundle(root / grammar, grammar, args.seed, args.train_rows, args.valid_rows, args.eval_rows, args.length)
                print(json.dumps({"path": str(root / grammar), **audit_bundle(root / grammar)}), flush=True)
        elif args.command == "check":
            print(json.dumps(audit_bundle(evaluation.resolve_path(args.data))), flush=True)
        else:
            result = evaluate_bundle(evaluation.resolve_path(args.data), evaluation.resolve_path(args.ckpt) if args.ckpt else None,
                                     args.device, args.batch_size, args.random, args.seed,
                                     evaluation.resolve_path(args.token_map) if args.token_map else None)
            evaluation.write_result(campaign_output(args.out), result)
            print(json.dumps({name: {direction: result[name][direction]["R@1"] for direction in ("en_to_de", "de_to_en")}
                              for name in ("shared", "private", "both", "mapping_oracle") if name in result}), flush=True)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
