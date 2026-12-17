import base64
from collections import Counter
from concurrent.futures import Future
import gzip
import sqlite3
import pytest
from research import prepare_lid_corpora as lid

def source_db():
    db=sqlite3.connect(':memory:')
    db.executescript('''CREATE TABLE documents(id INTEGER PRIMARY KEY,doc_hash BLOB,first_row INTEGER,date TEXT,partition TEXT,heldout INTEGER,aliases INTEGER);
    CREATE TABLE sentences(norm_hash BLOB PRIMARY KEY,text TEXT,exact_hash BLOB,partition_mask INTEGER,rank BLOB,document_id INTEGER,sentence_number INTEGER,occurrences INTEGER);
    CREATE TABLE selected(norm_hash BLOB PRIMARY KEY,split TEXT,output_row INTEGER);
    CREATE TABLE sentence_lid(norm_hash BLOB PRIMARY KEY,score REAL);
    CREATE TABLE rejected_sentences(norm_hash BLOB PRIMARY KEY,label TEXT,score REAL,partition TEXT);''')
    return db

def row(text,index,doc=1,mask=1):
    return (lid.sha(text),text,lid.sha(text),mask,index.to_bytes(16,'big'),doc,index,1)

def test_filter_rejects_other_language_uncertain_and_nonfinite():
    assert lid.accepted('en',.95,'en',.95)
    assert lid.accepted('de',1.00002,'de',.95)
    for label,score in [('pt',.999),('en',.949),('en',float('nan')),('en',float('inf'))]:
        assert not lid.accepted(label,score,'en',.95)
    assert lid.lid_input(' A\n\x00b\u00a0c ') == 'A b c'

def test_whole_document_rejection_prevents_english_quote_rescue():
    db=source_db()
    db.executemany('INSERT INTO sentences VALUES (?,?,?,?,?,?,?,?)',
                   [row('English quotation in a foreign article.',1,1),row('A genuine English article sentence.',2,2)])
    counts=Counter()
    batches=list(lid.source_sentence_batches(db,'train',bytearray([0,0,1]),counts,batch_size=1))
    assert len(batches)==1 and batches[0][0][0][5]==2
    assert counts['rejected_by_document_gate']==1

def test_rank_prefix_selection_is_exact_and_keeps_scores_outside_inputs():
    db=source_db();counts=Counter()
    rows=[row(f'Sentence {i}.',i) for i in range(1,6)]
    preds=[('en',.99,b''),('pt',.999,b''),('en',.90,b''),('en',.98,b''),('en',.99,b'')]
    assert lid.consume_selection(db,rows,preds,'en','train',0,2,counts)==2
    assert db.execute('SELECT output_row FROM selected ORDER BY output_row').fetchall()==[(1,),(2,)]
    assert db.execute('SELECT text FROM sentences ORDER BY rank').fetchall()==[('Sentence 1.',),('Sentence 4.',)]
    assert db.execute('SELECT COUNT(*) FROM rejected_sentences').fetchone()[0]==2
    assert counts['sentence_predictions_considered']==4

def test_original_cross_partition_duplicates_stay_excluded():
    db=source_db();db.executemany('INSERT INTO sentences VALUES (?,?,?,?,?,?,?,?)',
        [row('Across partitions.',1,1,3),row('Train only.',2,1,1)])
    batch=list(lid.source_sentence_batches(db,'train',bytearray([0,1]),Counter()))
    assert [r[1] for r in batch[0][0]]==['Train only.']

def test_document_representatives_aliases_and_heldout(tmp_path):
    db=source_db(); texts=['English article.', 'Protected heldout article.']
    db.executemany('INSERT INTO documents VALUES (?,?,?,?,?,?,?)',
        [(1,lid.sha(lid.normalization_key(texts[0])),1,'20230101','train',0,2),
         (2,lid.sha(lid.normalization_key(texts[1])),3,'20230102','valid',1,1)])
    archive=tmp_path/'raw.gz'
    with gzip.open(archive,'wt',encoding='utf-8') as f:
        for text,date in [(texts[0],'20230101'),(texts[0],'20230101'),(texts[1],'20230102')]:
            data=base64.b64encode(text.encode()).decode()
            f.write(f'{date}\t{data}\t{data}\n')
    audit=Counter();batches=list(lid.document_batches(db,archive,audit,batch_size=1))
    assert len(batches)==1 and batches[0][1]==[texts[0]]
    assert audit=={'raw_rows_read':3,'representatives_matched':2,'original_heldout_documents_not_classified':1}
    db.execute('UPDATE documents SET doc_hash=? WHERE id=1',(b'bad',))
    with pytest.raises(ValueError,match='identity changed'):
        list(lid.document_batches(db,archive,Counter()))

def test_bounded_predictions_preserves_order():
    class Pool:
        def submit(self,fn,texts):
            f=Future();f.set_result([('en',.99,lid.sha(t)) for t in texts]);return f
    batches=[([i],[str(i)]) for i in range(12)]
    results=list(lid.bounded_predictions(Pool(),batches,slots=3))
    assert [rows[0] for rows,preds in results]==list(range(12))

def test_export_rejects_missing_or_failed_language_evidence(tmp_path):
    db=source_db()
    db.executescript('''CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);
    CREATE TABLE document_lid(document_id INTEGER PRIMARY KEY,label TEXT,score REAL,accepted INTEGER,input_sha BLOB);''')
    import json
    db.execute('INSERT INTO metadata VALUES (?,?)',('selection',json.dumps({'selected':{'train':1}})))
    db.execute('INSERT INTO documents VALUES (?,?,?,?,?,?,?)',(1,b'd',1,'20230101','train',0,1))
    r=row('This is the selected sentence.',1)
    db.execute('INSERT INTO sentences VALUES (?,?,?,?,?,?,?,?)',r)
    db.execute('INSERT INTO selected VALUES (?,?,?)',(r[0],'train',1))
    with pytest.raises(AssertionError,match='language gate'):
        lid.export_language(db,tmp_path/'provenance.sqlite',tmp_path,'en',{})

def test_successful_export_refits_bpe_and_separates_lid_metadata(tmp_path):
    import json
    path=tmp_path/'provenance.sqlite'
    db=lid.original.create_database(path)
    db.executescript('''CREATE TABLE document_lid(document_id INTEGER PRIMARY KEY,label TEXT,score REAL,accepted INTEGER,input_sha BLOB);
    CREATE TABLE sentence_lid(norm_hash BLOB PRIMARY KEY,score REAL);''')
    targets={'train':200,'valid':2,'test':2}
    for doc,(split,count) in enumerate(targets.items(),1):
        db.execute('INSERT INTO documents VALUES (?,?,?,?,?,?,?)',(doc,lid.sha(split),doc,'20230101',split,0,1))
        db.execute('INSERT INTO document_lid VALUES (?,?,?,?,?)',(doc,'en',.99,1,b'input'))
        for index in range(1,count+1):
            r=row(f'This English sentence describes the natural world with several words for {split} number {index}.',index,doc,lid.BITS[split])
            db.execute('INSERT INTO sentences VALUES (?,?,?,?,?,?,?,?)',r)
            db.execute('INSERT INTO selected VALUES (?,?,?)',(r[0],split,index))
            db.execute('INSERT INTO sentence_lid VALUES (?,?)',(r[0],.99))
    db.execute('CREATE UNIQUE INDEX selected_order ON selected(split,output_row)')
    lid.put_metadata(db,'selection',{'selected':targets})
    context={'seed':42,'builder':{},'cleaning_dependency':{},'source_inputs':{},'exclusions':{},'scan':{},
             'parent_manifest':{},'export_dependency':{},'language_filter':{'test_fixture':True}}
    manifest=lid.export_language(db,path,tmp_path,'en',context,vocab_size=64)
    assert manifest['bpe']['vocab_size']==64 and manifest['bpe']['pretrained_assets_loaded'] is False
    assert manifest['information_conditions']['pipeline_uses_external_pretrained_information'] is True
    assert manifest['information_conditions']['LID_outputs_in_training_inputs'] is False
    assert manifest['information_conditions']['external_pretraining'] is False
    assert manifest['split_overlap']['train_valid']=={'exact':0,'normalized':0,'source_group':0}
    for line in (tmp_path/'data/en_train.jsonl').read_text(encoding='utf-8').splitlines():
        assert set(json.loads(line))=={'input_ids'}
    assert manifest['statistics']['train']['rows']==200
