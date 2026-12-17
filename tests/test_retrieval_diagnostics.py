from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.retrieval_diagnostics import csls_scores,center_and_normalize,direction_diagnostics


def test_csls_exact_density_formula_and_direction_symmetry():
    scores=np.arange(144,dtype=float).reshape(12,12)/144
    expected=2*scores-np.sort(scores,axis=1)[:,-10:].mean(1)[:,None]-np.sort(scores,axis=0)[-10:].mean(0)[None,:]
    np.testing.assert_allclose(csls_scores(scores),expected)
    np.testing.assert_allclose(csls_scores(scores.T),csls_scores(scores).T)


def test_centering_uses_supplied_training_mean_and_preserves_empty_input():
    vectors=np.array([[1.,0],[0,0],[0,1.]])
    result=center_and_normalize(vectors,np.array([.5,0]))
    np.testing.assert_allclose(result[0],[1,0])
    np.testing.assert_allclose(result[1],[0,0])
    np.testing.assert_allclose(result[2],[-1/np.sqrt(5),2/np.sqrt(5)])


def test_hub_counts_reflect_duplicate_nearest_neighbors():
    scores=np.array([[.9,.1,.2],[.8,.2,.1],[.7,.1,.3]])
    result=direction_diagnostics(scores,scores,[1,2,3])
    assert result['hubness']['max_hits_one_candidate']==3
    assert result['hubness']['distinct_top1_candidates']==1
    assert result['hubness']['duplicate_top1_hits']==2
    assert result['hubness']['top1_hhi']==1
