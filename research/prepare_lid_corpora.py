"""Authorized local LID filtering, with original text/partition/rank lineage.

The pretrained classifier only decides corpus membership. It is never imported
by the V51 trainer, and its outputs never enter model input JSONL records.
"""
from __future__ import annotations
import argparse
import base64
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import prepare_scale_corpora as original
from research.prepare_scale_corpora import (BITS, SPLITS, SPECIALS, batched, identity,
    normalization_key, sha, progress, put_metadata, selected_rows, split_checks)

BASE = ROOT/'research/scale_monolingual_20261214'
DEST = BASE/'lid_clean_v1'
MODEL = DEST/'tooling/lid.176.bin'
MODEL_SHA = '7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e'
DOC_THRESHOLD = .90
SENTENCE_THRESHOLD = .95
MODEL_OBJECT = None

def load_identifier(model_path=MODEL):
    global MODEL_OBJECT
    sys.path.insert(0, str(DEST/'tooling/python'))
    import fasttext
    MODEL_OBJECT = fasttext.load_model(str(model_path))

def lid_input(text):
    return ' '.join(unicodedata.normalize('NFC', text).replace('\x00', ' ').split())

def classify(texts):
    inputs = [lid_input(text) for text in texts]
    nonempty = [i for i,text in enumerate(inputs) if text]
    output = [('empty', 0., sha(text)) for text in inputs]
    if nonempty:
        labels, scores = MODEL_OBJECT.predict([inputs[i] for i in nonempty], k=1)
        for i, names, values in zip(nonempty, labels, scores):
            if len(names) != 1 or len(values) != 1:
                raise ValueError('Expected exactly one classifier prediction')
            output[i] = (names[0].removeprefix('__label__'), float(values[0]), sha(inputs[i]))
    return output

def accepted(label, score, language, threshold):
    # fastText adds a small epsilon; reported scores can be slightly above 1.
    return label == language and math.isfinite(score) and threshold <= score <= 1.001

def bounded_predictions(pool, batches, slots=8):
    """Bound in-flight texts, retain source/rank order even across workers."""
    pending = deque()
    iterator = iter(batches)
    exhausted = False
    while pending or not exhausted:
        while not exhausted and len(pending) < slots:
            try:
                rows, texts = next(iterator)
            except StopIteration:
                exhausted = True
                break
            pending.append((rows, pool.submit(classify, texts)))
        if pending:
            rows, future = pending.popleft()
            predictions = future.result()
            if len(rows) != len(predictions):
                raise AssertionError('Prediction batch misalignment')
            yield rows, predictions

def open_source(language):
    path = BASE/'provenance'/f'{language}_corpus.sqlite'
    db = sqlite3.connect(path.as_uri()+'?mode=ro', uri=True)
    db.execute('PRAGMA query_only=ON')
    db.execute('PRAGMA cache_size=-131072')
    return db

def create_derived(language):
    path = DEST/'provenance'/f'{language}_corpus.sqlite'
    db = original.create_database(path)
    db.execute('PRAGMA cache_size=-262144')
    db.executescript('''
      CREATE TABLE document_lid (
        document_id INTEGER PRIMARY KEY, label TEXT NOT NULL, score REAL NOT NULL,
        accepted INTEGER NOT NULL, input_sha BLOB NOT NULL);
      CREATE TABLE sentence_lid (norm_hash BLOB PRIMARY KEY, score REAL NOT NULL) WITHOUT ROWID;
      CREATE TABLE rejected_sentences (
        norm_hash BLOB PRIMARY KEY, label TEXT NOT NULL, score REAL NOT NULL,
        partition TEXT NOT NULL) WITHOUT ROWID;
    ''')
    return db, path

def document_batches(source, archive, audit, batch_size=256):
    """Match the first representative of every original document by row + hash."""
    documents = iter(source.execute('SELECT id,doc_hash,first_row,date,partition,heldout,aliases FROM documents ORDER BY id'))
    current = next(documents, None)
    rows, texts = [], []
    with gzip.open(archive, 'rt', encoding='utf-8', errors='strict', newline='') as stream:
        for number, line in enumerate(stream, 1):
            audit['raw_rows_read'] += 1
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) != 3:
                raise ValueError('Malformed source TSV')
            # Full gzip read validates its CRC. Only original representative rows
            # need decoding again; the original complete scan validated aliases.
            if current is None or number != current[2]:
                continue
            full = base64.b64decode(fields[2], validate=True).decode('utf-8', errors='strict')
            if sha(normalization_key(full)) != current[1] or fields[0].strip() != current[3]:
                raise ValueError('Original representative document identity changed')
            audit['representatives_matched'] += 1
            if not current[5]:
                rows.append(current); texts.append(full)
                if len(rows) == batch_size:
                    yield rows, texts
                    rows, texts = [], []
            else:
                audit['original_heldout_documents_not_classified'] += 1
            current = next(documents, None)
    if current is not None:
        raise AssertionError('Archive ended before an original representative')
    if rows:
        yield rows, texts

def document_stage(language, workers):
    source = open_source(language)
    original_manifest = json.loads((BASE/'data'/f'{language}_manifest.json').read_text(encoding='utf-8'))
    source_db = Path(original_manifest['provenance_database']['path'])
    if identity(source_db) != original_manifest['provenance_database']:
        raise ValueError('Original provenance database changed')
    receipt = json.loads((BASE/'raw'/f'{language}_download.json').read_text(encoding='utf-8'))
    archive = Path(receipt['target'])
    if identity(archive)['sha256'] != receipt['sha256']:
        raise ValueError('Original archive changed')
    db, path = create_derived(language)
    for batch in batched(source.execute('SELECT * FROM documents ORDER BY id'), 4096):
        db.executemany('INSERT INTO documents VALUES (?,?,?,?,?,?,?)', batch)
    db.commit()
    counts = Counter()
    labels, rejection_examples = Counter(), []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, initializer=load_identifier) as pool:
        batches = document_batches(source, archive, counts)
        for rows, predictions in bounded_predictions(pool, batches, slots=workers*2):
            values = []
            for row, (label, score, input_sha) in zip(rows, predictions):
                keep = accepted(label, score, language, DOC_THRESHOLD)
                values.append((row[0], label, score, int(keep), input_sha))
                counts['classified_documents'] += 1
                counts['accepted_documents' if keep else 'rejected_documents'] += 1
                labels[label] += 1
                if not keep and len(rejection_examples) < 32:
                    rejection_examples.append({'document_id':row[0], 'source_row':row[2], 'label':label, 'score':score})
            db.executemany('INSERT INTO document_lid VALUES (?,?,?,?,?)', values)
            db.commit()
            if counts['classified_documents'] % 25600 == 0:
                progress('document_lid', language=language, **counts, seconds=round(time.monotonic()-started,2))
    original_count = source.execute('SELECT COUNT(*) FROM documents').fetchone()[0]
    if counts['representatives_matched'] != original_count:
        raise AssertionError('Representative coverage mismatch')
    result = {'status':'complete','counts':dict(counts),'predicted_labels':dict(labels),
              'rejection_examples':rejection_examples,'seconds':time.monotonic()-started,
              'original_manifest':identity(BASE/'data'/f'{language}_manifest.json')}
    put_metadata(db, 'document_filter', result)
    put_metadata(db, 'context', {
        'seed':original_manifest['seed'], 'builder':identity(__file__),
        'export_dependency':identity(original.__file__),
        'cleaning_dependency':original_manifest['cleaning_dependency'],
        'source_inputs':original_manifest['source_inputs'], 'exclusions':original_manifest['exclusions'],
        'scan':original_manifest['corpus_preparation'], 'parent_manifest':identity(BASE/'data'/f'{language}_manifest.json'),
        'language_filter':{'model':identity(MODEL), 'download_receipt':identity(DEST/'tooling/model_download.json'),
            'policy':identity(DEST/'filter_policy.json'), 'document_threshold':DOC_THRESHOLD,
            'sentence_threshold':SENTENCE_THRESHOLD, 'document_filter':result,
            'scope':'Local text membership only; classifier scores/labels/vectors are not training input'}})
    db.close(); source.close()
    progress('document_lid_complete', language=language, **result)

def source_sentence_batches(source, split, flags, counters, batch_size=4096):
    query = '''SELECT norm_hash,text,exact_hash,partition_mask,rank,document_id,sentence_number,occurrences
               FROM sentences WHERE partition_mask=? ORDER BY rank,norm_hash'''
    rows = []
    for row in source.execute(query, (BITS[split],)):
        counters['candidate_rows_read'] += 1
        if not flags[row[5]]:
            counters['rejected_by_document_gate'] += 1
            continue
        rows.append(row)
        if len(rows) == batch_size:
            yield rows, [r[1] for r in rows]
            rows = []
    if rows:
        yield rows, [r[1] for r in rows]

def consume_selection(db, rows, predictions, language, split, count, target, counts):
    """Insert a rank-ordered prefix; stop exactly at the frozen target."""
    sentences, selected, scores, rejected = [], [], [], []
    for row, (label, score, _) in zip(rows, predictions):
        if count == target:
            break
        counts['sentence_predictions_considered'] += 1
        if accepted(label, score, language, SENTENCE_THRESHOLD):
            count += 1
            sentences.append(row)
            selected.append((row[0], split, count))
            scores.append((row[0], score))
            counts['selected'] += 1
        else:
            rejected.append((row[0], label, score, split))
            counts['rejected_by_sentence_gate'] += 1
            counts['rejected_label_'+label] += 1
    db.executemany('INSERT INTO sentences VALUES (?,?,?,?,?,?,?,?)', sentences)
    db.executemany('INSERT INTO selected VALUES (?,?,?)', selected)
    db.executemany('INSERT INTO sentence_lid VALUES (?,?)', scores)
    db.executemany('INSERT INTO rejected_sentences VALUES (?,?,?,?)', rejected)
    return count

def selection_stage(language, workers, targets=None):
    targets = targets or {'train':10000000,'valid':5000,'test':5000}
    source = open_source(language)
    path = DEST/'provenance'/f'{language}_corpus.sqlite'
    db = sqlite3.connect(path)
    db.execute('PRAGMA cache_size=-262144'); db.execute('PRAGMA synchronous=NORMAL')
    if db.execute('SELECT COUNT(*) FROM selected').fetchone()[0]:
        raise ValueError('Selection already started; preserve incomplete artifacts instead of overwriting')
    context = json.loads(db.execute("SELECT value FROM metadata WHERE key='context'").fetchone()[0])
    if context['builder'] != identity(__file__):
        raise ValueError('Builder changed between stages')
    maximum = db.execute('SELECT MAX(id) FROM documents').fetchone()[0]
    flags = bytearray(maximum+1)
    for docid, in db.execute('SELECT document_id FROM document_lid WHERE accepted=1'):
        flags[docid] = 1
    reports, chosen = {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=load_identifier) as pool:
        for split, target in targets.items():
            counters = Counter(); count = 0; start = time.monotonic()
            batches = source_sentence_batches(source, split, flags, counters)
            predictions = bounded_predictions(pool, batches, slots=workers*2)
            for rows, labels in predictions:
                before = count
                count = consume_selection(db, rows, labels, language, split, count, target, counters)
                db.commit()
                if count//100000 != before//100000:
                    progress('lid_selection',language=language,split=split,selected=count,seconds=round(time.monotonic()-start,2))
                if count == target:
                    break
            predictions.close()
            if count != target:
                raise ValueError(f'Insufficient accepted {language}/{split}: {count} < {target}')
            chosen[split] = count
            reports[split] = {**dict(counters),'seconds':time.monotonic()-start,
                              'scope':'Rank prefix only; read-ahead may exceed considered predictions. Remaining source candidates were not sentence-classified.'}
    db.execute('CREATE UNIQUE INDEX selected_order ON selected(split,output_row)')
    selection = {'requested':targets,'selected':chosen,'shortfall':{s:targets[s]-chosen[s] for s in targets},
        'targets_met':True,'eligible_available':None,
        'policy':'Smallest original independent content ranks passing document and sentence LID; no benchmark scores used',
        'full_remaining_pool_sentence_classified':False,'scanned_prefix':reports}
    put_metadata(db,'selection',selection)
    context['language_filter']['selection'] = selection
    put_metadata(db,'context',context)
    db.close();source.close()
    progress('lid_selection_complete',language=language,selection=selection)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--language',choices=('en','de'),required=True)
    parser.add_argument('--phase',choices=('documents','select','export'),required=True)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args(argv)
    authorization = json.loads((BASE/'contract.json').read_text(encoding='utf-8')).get('data_cleaning_authorization',{})
    if authorization.get('user_text') != '允许' or authorization.get('V51_external_pretrained_initialization_allowed') is not False:
        raise ValueError('Missing explicit filter-only authorization')
    if identity(MODEL)['sha256'] != MODEL_SHA:
        raise ValueError('LID model identity changed')
    if args.workers < 1 or args.workers > 8:
        raise ValueError('Require 1..8 bounded workers')
    if args.phase == 'documents':
        document_stage(args.language,args.workers)
    elif args.phase == 'select':
        selection_stage(args.language,args.workers)
    else:
        path = DEST/'provenance'/f'{args.language}_corpus.sqlite'
        db = sqlite3.connect(path)
        db.execute('PRAGMA query_only=ON');db.execute('PRAGMA cache_size=-262144');db.execute('PRAGMA temp_store=FILE')
        context = json.loads(db.execute("SELECT value FROM metadata WHERE key='context'").fetchone()[0])
        if context['builder'] != identity(__file__) or context['export_dependency'] != identity(original.__file__):
            raise ValueError('Frozen builder changed')
        export_language(db,path,DEST,args.language,context)
        db.close()

# export_language below deliberately retains the original BPE/input conventions.
# Only its provenance and the pre-export language acceptance audit are extended.

def export_language(db, db_path: Path, out: Path, language: str, context, vocab_size=8192, batch_size=1024):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, decoders, trainers
    data, tok_dir = out / "data", out / "tokenizers"
    data.mkdir(parents=True, exist_ok=True); tok_dir.mkdir(parents=True, exist_ok=True)
    tok_path = tok_dir / f"{language}_bpe8192.json"
    if tok_path.exists() or any(data.glob(language + "_*")):
        raise FileExistsError(f"Refusing to overwrite {language} corpus/tokenizer outputs")
    selection = json.loads(db.execute("SELECT value FROM metadata WHERE key='selection'").fetchone()[0])
    if not selection["selected"]["train"]:
        raise ValueError("Cannot fit a tokenizer without training sentences")
    invalid = db.execute("""SELECT COUNT(*) FROM selected q
      JOIN sentences s USING(norm_hash) JOIN documents d ON s.document_id=d.id
      LEFT JOIN document_lid dl ON dl.document_id=d.id
      LEFT JOIN sentence_lid sl USING(norm_hash)
      WHERE dl.accepted IS NOT 1 OR dl.label!=? OR dl.score<? OR sl.score IS NULL OR sl.score<?""",
      (language, DOC_THRESHOLD, SENTENCE_THRESHOLD)).fetchone()[0]
    if invalid:
        raise AssertionError('Selected corpus violates its frozen language gate')
    checks = split_checks(db)
    files = {}
    for split in SPLITS:
        path = data / f"{language}_{split}.txt"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in selected_rows(db, split):
                stream.write(row[1] + "\n")
        files[path.name] = identity(path)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIALS, show_progress=False)
    progress("bpe_training", language=language, train_rows=selection["selected"]["train"])
    with (data / f"{language}_train.txt").open(encoding="utf-8") as stream:
        tokenizer.train_from_iterator(batched((line.rstrip("\r\n") for line in stream), batch_size), trainer=trainer,
                                      length=selection["selected"]["train"])
    if [tokenizer.token_to_id(t) for t in SPECIALS] != list(range(5)):
        raise AssertionError("V51 special-token IDs changed")
    if tokenizer.get_vocab_size() != vocab_size:
        raise ValueError(f"Tokenizer vocabulary {tokenizer.get_vocab_size()} does not reach requested {vocab_size}")
    tokenizer.save(str(tok_path))
    statistics = {}
    for split in SPLITS:
        counts = Counter({"rows": 0, "full_bpe_content_tokens": 0, "model_content_tokens": 0,
                          "truncated_rows": 0, "truncated_content_tokens": 0, "unk_content_tokens": 0,
                          "full_unk_content_tokens": 0, "characters": 0, "whitespace_token_estimate": 0})
        path = data / f"{language}_{split}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for batch in batched(selected_rows(db, split), batch_size):
                encodings = tokenizer.encode_batch([r[1] for r in batch], add_special_tokens=False)
                for row, encoding in zip(batch, encodings):
                    full_ids = encoding.ids
                    if not full_ids or any(t < 4 for t in full_ids):
                        raise ValueError("Empty content or embedded reserved special token")
                    content = full_ids[:250]
                    value = {"input_ids": [2] + content + [3]}
                    if split != "train":
                        value.update(text=row[1], text_sha256=row[2].hex(), source_group_id=row[4].hex(),
                                     source_row=row[5], source_sentence=row[6], source_date=row[7])
                    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts.update(rows=1, full_bpe_content_tokens=len(full_ids), model_content_tokens=len(content),
                                  truncated_rows=int(len(full_ids) > 250), truncated_content_tokens=max(0, len(full_ids)-250),
                                  unk_content_tokens=content.count(4), full_unk_content_tokens=full_ids.count(4),
                                  characters=len(row[1]), whitespace_token_estimate=len(row[1].split()))
                if counts["rows"] % 100352 == 0:
                    progress("tokenizing", language=language, split=split, rows=counts["rows"])
        counts["source_groups"] = db.execute("""SELECT COUNT(DISTINCT s.document_id)
          FROM selected q JOIN sentences s USING(norm_hash) WHERE q.split=?""", (split,)).fetchone()[0]
        statistics[split] = dict(counts)
        files[path.name] = identity(path)
    # Fixed content-rank sample, not a new test-guided language filter.
    sample_path = data / f"{language}_language_sample.jsonl"
    with sample_path.open("x", encoding="utf-8", newline="\n") as stream:
        # First 64 plus a fixed independent row sample, frozen before LID results.
        count = selection["selected"]["train"]
        rng = random.Random(2026121501 if language == "en" else 2026121502)
        numbers = sorted(set(range(1,min(64,count)+1)) | set(rng.sample(range(1,count+1),min(64,count))))
        for number in numbers:
            row = db.execute("""SELECT s.text,s.exact_hash,d.doc_hash FROM selected q
              JOIN sentences s USING(norm_hash) JOIN documents d ON s.document_id=d.id
              WHERE q.split='train' AND q.output_row=?""", (number,)).fetchone()
            stream.write(json.dumps({"output_row": number, "text": row[0], "text_sha256": row[1].hex(),
                                    "source_group_id": row[2].hex(), "declared_source_language": language,
                                    "intended_review": "assistant/model-assisted inspection, not human annotation"}, ensure_ascii=False) + "\n")
    files[sample_path.name] = identity(sample_path)
    db.commit()
    manifest = {"schema_version": 2, "status": "frozen_ready", "created_utc": datetime.now(timezone.utc).isoformat(),
                "language": language, "seed": context["seed"], "builder": context["builder"],
                "cleaning_dependency": context["cleaning_dependency"], "source_inputs": context["source_inputs"],
                "exclusions": context["exclusions"], "corpus_preparation": context["scan"],
                "corpus_preparation_scope": "Frozen parent corpus before LID; derived membership and counts are in language_filter and selection",
                "parent_manifest": context["parent_manifest"], "export_dependency": context["export_dependency"],
                "language_filter": context["language_filter"],
                "selection": selection, "statistics": statistics, "split_overlap": checks,
                "tokenizer": identity(tok_path), "outputs": files, "provenance_database": identity(db_path),
                "provenance_query": "selected.split + selected.output_row (1-based) -> sentences via norm_hash -> documents via document_id",
                "bpe": {"algorithm": "BPE", "normalizer": "NFC", "pre_tokenizer": "ByteLevel add_prefix_space=False",
                        "decoder": "ByteLevel", "vocab_size": vocab_size, "min_frequency": 2, "special_tokens": SPECIALS,
                        "initial_alphabet_added": False, "fit_data": "this language's selected train text only",
                        "pretrained_assets_loaded": False, "max_model_content_tokens": 250},
                "information_conditions": {"parallel_training": False, "dictionary": False, "external_pretraining": False,
                    "external_pretraining_scope": "V51 model parameter initialization only",
                    "pipeline_uses_external_pretrained_information": True,
                    "data_filter_pretrained_LID": True, "LID_outputs_in_training_inputs": False,
                    "independent_language_sampling": True, "language_purity_verified": False,
                    "language_purity_limit": "Full-document and per-selected-sentence fastText LID gates applied. Classifier confidence is not calibrated purity; residual errors, quotations and news translation reuse may remain.",
                    "url_host_isolation_verified": False, "url_host_limit": "The source provides dates and document text, not source URLs or host IDs.",
                    "near_duplicate_isolation_verified": False, "cross_language_text_overlap_removed": False,
                    "document_group": "NFKC + casefold + whitespace normalized complete unsplit document hash",
                    "sentence_group": "legacy cleaned NFC text, then NFKC + casefold + whitespace normalized SHA256",
                    "sentence_context": "Original sentence-split column boundaries; no generated or translated text"}}
    manifest_path = data / f"{language}_manifest.json"
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2); stream.write("\n")
    progress("language_frozen", language=language, manifest=str(manifest_path), selection=selection, statistics=statistics)
    return manifest


if __name__ == "__main__":
    main()
