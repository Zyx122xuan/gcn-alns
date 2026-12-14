"""Golden bytes from commit 21770469, before real-data integration."""
import os

from gcnalns.config import load_config
from gcnalns.data.instance_builder import generate_instances
from gcnalns.utils.provenance import content_hash, file_hash


def test_default_synthetic_batch_bytes(tmp_path):
    paths = generate_instances(load_config(), tmp_path)
    expected = {
        "\r\n": "85af6ee255a3fe6effea588963ec6f0e6cdb817e12496fde5b737c005a14e18a",
        "\n": "cb808f628f8f1ca237b036254f0a118c86fb5e69e405543d771a4670b59a674b",
    }
    assert len(paths) == 15
    assert content_hash({p.name: file_hash(p) for p in paths}) == expected[os.linesep]
