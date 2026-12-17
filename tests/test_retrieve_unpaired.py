import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.retrieve_unpaired import retrieve


def test_uses_vector_geometry_not_cross_language_spelling_or_id():
    en={'words':['cat','dog'],'idf':[1.,1.]}
    de={'words':['hund','katze'],'idf':[1.,1.]}
    ev=np.eye(2,dtype=np.float32);dv=ev[[1,0]]
    candidates=[{'id':91,'text':'Hund'},{'id':3,'text':'Katze'}]
    result=retrieve('cat',candidates,en,de,ev,dv,2)
    assert result['matches'][0]['id']==3
    assert result['matches'][0]['cosine']==1
    with pytest.raises(ValueError,match='no words'):
        retrieve('unseen',candidates,en,de,ev,dv)
