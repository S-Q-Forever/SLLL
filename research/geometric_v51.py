"""Geometry-initialized V5.1: preserve an independently estimated common space.

Alignment is supplied by monolingual geometry/unsupervised VecMap, not learned
by the shared query. The shared path is identity-initialized; the private
extractors, private Transformers, merging modules and decoders remain present.
This is a deliberate no-encoder-position diagnostic, not a word-order model.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slll.model_v51 import Config, V51
from slll.checkpoint import atomic_save, capture_rng
from scripts.train_v51 import masked_mlm_loss, routing_losses
from research.external_pooling import case_lookup, describe_case_policy
from research.word_geometry import tokenize

SNAPSHOT_KIND = "geometric_v51_identity_shared_v1"
LANGUAGES = ("english", "german")
PREFIXES = {"english": "en", "german": "de"}
OLD_METHOD = {
    "candidate": SNAPSHOT_KIND,
    "alignment_origin": "independent monolingual external vectors aligned using anonymous unsupervised geometry",
    "alignment_was_learned_by_query": False,
    "input_embeddings": "separate frozen vocabularies; unit-normalized aligned vectors at row+4; special IDs 0..3 are zero",
    "input_encoder": "one tied encoder instance for English and German; encoder_position=none",
    "identity_initialization": "encoder/shared attention out_proj and FF linear2 outputs zero; final Stack norms Identity; SharedExtractor proj=2I, gate final layer zero, ctx final layer zero, norm Identity",
    "retained_modules": "shared query, both private queries, shared/private extractors and Transformers, merge modules, causal decoders and MLM heads",
    "pooling": "within-language lowercase lookup; first source row for case collisions; exclude special/PAD; unit-normalize each shared token, frozen IDF mean, sentence L2",
    "preservation": "separate CLEAN-input shared forward versus frozen clean input embedding; unit-normalize both; sum squared differences over dimensions then mean over content tokens only",
    "masked_training": "reconstruction and MLM use masked encoder inputs; masked zero vectors are not preservation teachers",
    "loss_weights": "normal reconstruction 1, shared reconstruction 0.5, MLM 0.5; geometry weight required explicitly from caller",
    "interpretation_limit": "retention of a supplied unsupervised geometric alignment, not evidence that the original query mechanism discovered it",
}
METHOD = {
    **OLD_METHOD,
    "preservation": "separate deterministic CLEAN-input shared forward with dropout disabled only along the preservation branch, gradients enabled, and every prior module mode restored; versus frozen clean input embedding; unit-normalize both; sum squared differences over dimensions then mean over content tokens only",
}


def canonical_language(language):
    language = {"en": "english", "de": "german"}.get(language, language)
    if language not in LANGUAGES:
        raise ValueError("This candidate supports English and German only")
    return language


def canonical_mapping(values):
    output = {canonical_language(key): value for key, value in values.items()}
    if set(output) != set(LANGUAGES) or len(values) != 2:
        raise ValueError("Supply exactly one English and one German resource")
    return output


def file_identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def validate_word_info(info, count):
    words, weights = info.get("words"), np.asarray(info.get("idf"), dtype=np.float32)
    if (not isinstance(words, list) or len(words) != count or len(set(words)) != count
            or any(not isinstance(word, str) or not word for word in words)):
        raise ValueError("Need one unique, nonempty lexeme per vector row")
    if weights.shape != (count,) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Need one finite positive frozen IDF per vector row")
    return {"words": words.copy(), "idf": weights.tolist()}


def zero_residual_outputs(stack):
    with torch.no_grad():
        for layer in stack.net.layers:
            layer.self_attn.out_proj.weight.zero_()
            layer.self_attn.out_proj.bias.zero_()
            layer.linear2.weight.zero_()
            layer.linear2.bias.zero_()


class GeometricV51(V51):
    def __init__(self, cfg, word_info, sources=None):
        if set(cfg.vocabs) != set(LANGUAGES) or cfg.encoder_position != "none":
            raise ValueError("GeometricV51 requires English/German and encoder_position=none")
        super().__init__(cfg)
        self.enc["german"] = self.enc["english"]
        self.enc["english"].norm = nn.Identity()
        self.shared.norm = nn.Identity()
        self.shared_extract.norm = nn.Identity()
        word_info = canonical_mapping(word_info)
        self.word_info = {language: validate_word_info(word_info[language], cfg.vocabs[language] - 4)
                          for language in LANGUAGES}
        self.lookups = {language: case_lookup(self.word_info[language]) for language in LANGUAGES}
        self.sources = sources or {}
        for language in LANGUAGES:
            weights = [0.0] * 4 + self.word_info[language]["idf"]
            self.register_buffer(f"frozen_idf_{language}", torch.tensor(weights, dtype=torch.float32))
            self.emb[language].weight.requires_grad_(False)

    def idf(self, language):
        return getattr(self, f"frozen_idf_{canonical_language(language)}")

    def initialize_geometry(self, vectors):
        vectors = canonical_mapping(vectors)
        with torch.no_grad():
            for language in LANGUAGES:
                rows = np.asarray(vectors[language], dtype=np.float32)
                expected = (self.cfg.vocabs[language] - 4, self.cfg.d)
                if rows.shape != expected or not np.isfinite(rows).all():
                    raise ValueError(f"{language}: expected finite vectors of shape {expected}")
                unit = rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
                self.emb[language].weight.zero_()
                self.emb[language].weight[4:].copy_(torch.from_numpy(unit))
            zero_residual_outputs(self.enc["english"])
            zero_residual_outputs(self.shared)
            self.shared_extract.proj.weight.copy_(2 * torch.eye(self.cfg.d))
            self.shared_extract.proj.bias.zero_()
            self.shared_extract.gate[-1].weight.zero_()
            self.shared_extract.gate[-1].bias.zero_()
            self.shared_extract.ctx[-1].weight.zero_()
            self.shared_extract.ctx[-1].bias.zero_()
        return self

    def shared_states(self, modality, ids, pad=None):
        """Shared-only computation without allocating private/decoder activations."""
        modality = canonical_language(modality)
        if ids.ndim != 2 or ids.shape[0] < 1 or not 0 < ids.shape[1] <= self.cfg.max_len:
            raise ValueError("Invalid input shape/length")
        pad = ids.eq(0) if pad is None else pad
        if pad.shape != ids.shape or pad.dtype != torch.bool or pad.all(1).any():
            raise ValueError("Expected a valid nonempty padding mask")
        hidden = self.enc[modality](self.emb[modality](ids), pad)
        return self.shared(self.shared_extract(hidden, self.q_shared), pad)


def build_geometric_model(vectors, word_info, *, heads=6, enc_layers=1, shared_layers=1,
                          private_layers=1, decoder_layers=1, dropout=0.1, max_len=128,
                          seed=42, sources=None):
    vectors, word_info = canonical_mapping(vectors), canonical_mapping(word_info)
    matrices = {language: np.asarray(vectors[language], dtype=np.float32) for language in LANGUAGES}
    if any(matrix.ndim != 2 for matrix in matrices.values()):
        raise ValueError("Expected matrices of word vectors")
    dimensions = matrices["english"].shape[1]
    if matrices["german"].shape[1] != dimensions:
        raise ValueError("Aligned vector dimensions must match")
    cfg = Config(d=dimensions, heads=heads, enc_layers=enc_layers, shared_layers=shared_layers,
                 private_layers=private_layers, decoder_layers=decoder_layers, dropout=dropout,
                 max_len=max_len, encoder_position="none",
                 vocabs={language: len(matrices[language]) + 4 for language in LANGUAGES})
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        model = GeometricV51(cfg, word_info, sources).initialize_geometry(matrices)
    model.initialization_seed = seed
    return model


def build_from_alignment(directory, *, heads=6, enc_layers=1, shared_layers=1, private_layers=1,
                         decoder_layers=1, dropout=0.1, max_len=128, seed=42):
    directory = Path(directory).resolve()
    vectors, word_info, sources = {}, {}, {}
    for language in LANGUAGES:
        prefix = PREFIXES[language]
        vector_path, info_path = directory / f"{prefix}.npy", directory / f"{prefix}.words.json"
        vectors[language] = np.load(vector_path, mmap_mode="r", allow_pickle=False)
        word_info[language] = json.loads(info_path.read_text(encoding="utf-8"))
        sources[language] = {"vectors": file_identity(vector_path), "word_info": file_identity(info_path)}
    manifest = directory / "manifest.json"
    if manifest.exists():
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if record.get("status") != "complete":
            raise ValueError("Alignment manifest is not complete")
        sources["alignment_manifest"] = file_identity(manifest)
    return build_geometric_model(vectors, word_info, heads=heads, enc_layers=enc_layers,
        shared_layers=shared_layers, private_layers=private_layers, decoder_layers=decoder_layers,
        dropout=dropout, max_len=max_len, seed=seed, sources=sources)


def known_rows(model, texts, modality):
    modality = canonical_language(modality)
    lookup = model.lookups[modality]
    rows, total, known, empty = [], 0, 0, 0
    for text in texts:
        tokens = tokenize(text)
        total += len(tokens)
        selected = [lookup[token] for token in tokens if token in lookup]
        known += len(selected)
        empty += int(not selected)
        rows.append(selected)
    return rows, {**describe_case_policy(model.word_info[modality]), "known_tokens": known,
                  "total_tokens": total, "token_coverage": known / max(total, 1), "all_oov_sentences": empty}


def texts_to_sequences(model, texts, modality, max_length=None):
    maximum = model.cfg.max_len if max_length is None else max_length
    if not 3 <= maximum <= model.cfg.max_len:
        raise ValueError("max_length must be 3..model.cfg.max_len")
    rows, coverage = known_rows(model, texts, modality)
    coverage["truncated_known_tokens"] = sum(max(0, len(row) - (maximum - 2)) for row in rows)
    return [[2] + [index + 4 for index in row[:maximum - 2]] + [3] for row in rows], coverage


@torch.inference_mode()
def encode_texts(model, texts, modality, *, batch_size=32, device=None, branch="shared"):
    """Pool every known token, chunking long inputs rather than truncating them."""
    if branch not in {"shared", "private", "both"} or batch_size < 1:
        raise ValueError("Expected shared/private/both and a positive batch size")
    modality = canonical_language(modality)
    texts = list(texts)
    rows, coverage = known_rows(model, texts, modality)
    width = model.cfg.d * (2 if branch == "both" else 1)
    sums = np.zeros((len(texts), width), dtype=np.float32)
    weight_sums = np.zeros(len(texts), dtype=np.float32)
    device = next(model.parameters()).device if device is None else torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", next(model.parameters()).device.index)
    if next(model.parameters()).device != device:
        raise ValueError("Move the model to the requested device before encoding")
    chunks = [(index, [2] + [row + 4 for row in selected[start:start + model.cfg.max_len - 2]] + [3])
              for index, selected in enumerate(rows) for start in range(0, len(selected), model.cfg.max_len - 2)]
    previous_mode = model.training
    model.eval()
    try:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            length = max(len(sequence) for _, sequence in batch)
            ids = torch.zeros((len(batch), length), dtype=torch.long, device=device)
            for index, (_, sequence) in enumerate(batch):
                ids[index, :len(sequence)] = torch.tensor(sequence, device=device)
            if branch == "shared":
                states = model.shared_states(modality, ids)
            else:
                encoded = model.encode(modality, ids, ids.eq(0))
                states = encoded["p"] if branch == "private" else torch.cat((encoded["s"], encoded["p"]), -1)
            unit = F.normalize(states.float(), dim=-1, eps=1e-12)
            weights = model.idf(modality)[ids] * ids.ge(4)
            weighted = (unit * weights.unsqueeze(-1)).sum(1).cpu().numpy()
            totals = weights.sum(1).cpu().numpy()
            for local_index, (sentence_index, _) in enumerate(batch):
                sums[sentence_index] += weighted[local_index]
                weight_sums[sentence_index] += totals[local_index]
    finally:
        model.train(previous_mode)
    sums /= np.maximum(weight_sums[:, None], 1e-12)
    sums /= np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)
    coverage.update(chunks=len(chunks), truncated_known_tokens=0,
                    pooling="content token L2 -> frozen IDF mean -> sentence L2", branch=branch)
    return sums, coverage


def preservation_loss(model, modality, clean_ids):
    """Deterministic CLEAN-input squared L2 with gradients, without dropout noise.

    Only the encoder/extractor/shared modules used by this branch temporarily
    change mode. Direct per-module restoration preserves mixed train/eval
    settings, including tied modules; normal masked training remains unchanged.
    """
    modality = canonical_language(modality)
    content = clean_ids.ge(4)
    modes = {module: module.training
             for branch in (model.enc[modality], model.shared_extract, model.shared)
             for module in branch.modules()}
    try:
        for module in modes:
            module.training = False
        states = model.shared_states(modality, clean_ids)
    finally:
        for module, training in modes.items():
            module.training = training
    if not content.any():
        return states.sum() * 0.0
    with torch.no_grad():
        teacher = model.emb[modality](clean_ids).float()
    squared_l2 = (F.normalize(states.float(), dim=-1, eps=1e-12)
                  - F.normalize(teacher, dim=-1, eps=1e-12)).square().sum(-1)
    return squared_l2[content].mean()


def monolingual_objective(model, modality, clean_ids, masked_ids, mlm_targets, shared_rows, *, geometry_weight):
    if not np.isfinite(geometry_weight) or geometry_weight < 0:
        raise ValueError("Supply a finite nonnegative geometry_weight explicitly")
    modality = canonical_language(modality)
    if masked_ids.shape != clean_ids.shape or mlm_targets.shape != clean_ids.shape:
        raise ValueError("Clean, masked and MLM target shapes must match")
    if shared_rows.shape != (len(clean_ids),) or shared_rows.dtype != torch.bool:
        raise ValueError("shared_rows must be one boolean per sentence")
    if not torch.equal(masked_ids.eq(0), clean_ids.eq(0)):
        raise ValueError("Encoder corruption must preserve padding")
    pad = clean_ids.eq(0)
    normal = model(modality, masked_ids, clean_ids[:, :-1], pad, "normal")
    shared_logits = None
    if shared_rows.any():
        shared_logits = model(modality, masked_ids[shared_rows], clean_ids[shared_rows, :-1],
                              pad[shared_rows], "shared")["logits"]
    recon, shared = routing_losses(normal["logits"], shared_logits, clean_ids[:, 1:], shared_rows)
    mlm = masked_mlm_loss(normal["mlm"], mlm_targets)
    geometry = preservation_loss(model, modality, clean_ids) if geometry_weight else normal["s"].sum() * 0
    loss = recon + 0.5 * shared + 0.5 * mlm + geometry_weight * geometry
    return loss, {"normal": recon, "shared": shared, "mlm": mlm, "geometry": geometry}


def save_snapshot(path, model, *, step=0, optimizer=None, training_state=None, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Snapshot already exists: {path}")
    if not isinstance(model, GeometricV51) or model.enc["english"] is not model.enc["german"]:
        raise ValueError("Expected GeometricV51 with a tied input encoder")
    if any(model.emb[language].weight.requires_grad for language in LANGUAGES):
        raise ValueError("GeometricV51 input embeddings must remain frozen")
    payload = {"snapshot_kind": SNAPSHOT_KIND, "snapshot_version": 1, "model": model.state_dict(),
               "model_config": asdict(model.cfg), "method": METHOD, "word_info": model.word_info,
               "source_files": model.sources, "initialization_seed": getattr(model, "initialization_seed", None),
               "step": step, "optimizer": optimizer.state_dict() if optimizer is not None else None,
               "training_state": training_state or {}, "rng": capture_rng(),
               "implementation": file_identity(Path(__file__))}
    atomic_save(payload, path)


def load_snapshot(path, *, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("snapshot_kind") != SNAPSHOT_KIND or payload.get("snapshot_version") != 1:
        raise ValueError("Not a compatible geometric V5.1 snapshot; use its own loader")
    if payload.get("method") not in (METHOD, OLD_METHOD):
        raise ValueError("Snapshot initialization/pooling contract does not match this implementation")
    weights = payload["model"]
    for key, value in weights.items():
        if key.startswith("enc.english."):
            twin = key.replace("enc.english.", "enc.german.", 1)
            if twin not in weights or not torch.equal(value, weights[twin]):
                raise ValueError("Snapshot contains conflicting weights for the tied encoder")
    with torch.random.fork_rng(devices=[]):
        model = GeometricV51(Config(**payload["model_config"]), payload["word_info"], payload["source_files"])
    model.load_state_dict(weights, strict=True)
    for language in LANGUAGES:
        expected = torch.tensor([0.0] * 4 + model.word_info[language]["idf"], dtype=torch.float32)
        if not torch.equal(model.idf(language), expected):
            raise ValueError("Snapshot IDF buffer disagrees with its frozen word metadata")
        if model.emb[language].weight[:4].count_nonzero():
            raise ValueError("Special input vectors must remain zero")
    model.initialization_seed = payload.get("initialization_seed")
    return model.to(device).eval(), payload
