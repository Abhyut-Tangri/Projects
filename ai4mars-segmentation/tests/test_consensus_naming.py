import numpy as np
import pytest

from ai4mars.consensus import ConsensusConfig, vote_consensus
from ai4mars.naming import parse_image_name, parse_mask_name

F = 255


def m(*rows):
    return np.array(rows, dtype=np.uint8)


def test_majority_wins_and_dtype_shape():
    masks = [m([0, 1]), m([0, 1]), m([0, 2])]
    out, info = vote_consensus(masks)
    assert out.dtype == np.uint8 and out.shape == (1, 2)
    assert out.tolist() == [[0, 1]]
    assert info["n_labelers"] == 3


def test_unlabeled_is_not_a_vote():
    # 3 labelers, only 2 labeled pixel 0 -> below min_voters=3 -> ignore
    out, _ = vote_consensus([m([0]), m([0]), m([F])])
    assert out.tolist() == [[F]]
    out, _ = vote_consensus([m([0]), m([0]), m([F])], ConsensusConfig(min_voters=2))
    assert out.tolist() == [[0]]


def test_all_ignored_returns_all_255():
    out, info = vote_consensus([m([F, F], [F, F])] * 4)
    assert (out == F).all() and info["n_labeled"] == 0


def test_exact_tie_prefers_hazard_when_threshold_allows():
    lenient = ConsensusConfig(min_voters=3, min_fraction=0.5)
    out, _ = vote_consensus([m([0]), m([0]), m([2]), m([2])], lenient)
    assert out.tolist() == [[2]]
    out, _ = vote_consensus([m([0]), m([0]), m([3]), m([3])], lenient)
    assert out.tolist() == [[3]]


def test_default_two_thirds_rule():
    # 2-2 tie is below 2/3 -> ignore under the default
    out, _ = vote_consensus([m([0]), m([0]), m([2]), m([2])])
    assert out.tolist() == [[F]]
    # 2 of 3 meets 2/3 exactly (no float round-up to 3)
    out, _ = vote_consensus([m([1]), m([1]), m([0])])
    assert out.tolist() == [[1]]
    # 4 of 6 also meets 2/3
    out, _ = vote_consensus([m([1])] * 4 + [m([0])] * 2)
    assert out.tolist() == [[1]]


def test_low_agreement_becomes_ignore():
    # 1-1-1 split among 3 voters, fraction 1/3 < 0.5 -> ignore
    out, _ = vote_consensus([m([0]), m([1]), m([2])])
    assert out.tolist() == [[F]]


def test_invalid_values_treated_as_unlabeled():
    out, _ = vote_consensus([m([7]), m([7]), m([7])])
    assert out.tolist() == [[F]]


def test_errors():
    with pytest.raises(ValueError):
        vote_consensus([])
    with pytest.raises(ValueError):
        vote_consensus([m([0]), m([0, 0])])
    with pytest.raises(ValueError):
        vote_consensus([np.zeros((2, 2, 2), np.uint8)])


def test_parse_mask_names():
    n = parse_mask_name("NLB_449613294EDR_F0300938NCAM00354M1_12925_T0_SOL587_6a8e79019f5b3f3f2a7a.png")
    assert (n.key, n.sequence_id, n.sol) == ("NLB_449613294EDR_F0300938NCAM00354M1", "F0300938NCAM00354", 587)
    t = parse_mask_name("x/NLA_409036068EDR_F0051606NCAM00348M1_15041_T0_1830233.png")
    assert t.sol is None and t.sequence_id == "F0051606NCAM00348" and t.labeler == "1830233"
    assert parse_image_name("NLB_449613294EDR_F0300938NCAM00354M1.JPG").sequence_id == "F0300938NCAM00354"


def test_unparseable_raises_with_name():
    with pytest.raises(ValueError, match="bad_name"):
        parse_mask_name("bad_name.png")


def test_parse_ccam_and_aut_variants():
    a = parse_mask_name("NLB_567578974EDR_F0671762CCAM01913M1_12925_T0_SOL1916_2112048.png")
    assert a.sequence_id == "F0671762CCAM01913" and a.sol == 1916
    b = parse_mask_name("NLA_397682534EDR_F0020000AUT_04096M1_12925_T0_SOL2_d224c8ce4569edbab170.png")
    assert b.sequence_id == "F0020000AUT_04096" and b.sol == 2
    t = parse_mask_name("NLB_542738036EDR_F0612232CCAM15903M1_15042_T0_2115985.png")
    assert t.sol is None
