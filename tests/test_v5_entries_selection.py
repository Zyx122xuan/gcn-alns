from scripts.v5_entries_report import choose


def test_threshold_and_unrounded():
    out=choose({"P1":.799999,"P2":.8,"P3":1.},{"P1":100.,"P2":200.00001,"P3":200.00002})
    assert out["eligible"]==["P2","P3"] and out["selected"]=="P2"


def test_simplest_only_after_tie():
    s={"P1":1.5,"P2":1.35,"P3":1.4}
    assert choose(s,{"P1":10.,"P2":10.,"P3":10.})["selected"]=="P1"
    assert choose(s,{"P1":10.1,"P2":10.,"P3":10.})["selected"]=="P2"
