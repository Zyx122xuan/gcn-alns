"""Rerun the unchanged H replay and K checks in a new output directory."""
from results.k_dev import frozen
from results.k2_dev.main import D
from unittest.mock import patch


def check():
    with patch.object(frozen,"OUT",D/"replay"):
        frozen.verify()


if __name__=="__main__":
    output = D/"replay"
    output.mkdir(exist_ok=False)
    frozen.replay.OUT = output
    frozen.replay.main()
    check()
