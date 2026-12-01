import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "AerialVG"))


@pytest.fixture(scope="session")
def cfg():
    from rpds.common import load_config

    return load_config()


@pytest.fixture(scope="session")
def tokenizer():
    """The exact BERT WordPiece tokenizer the model uses (offline)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer

    root = os.path.expanduser(
        "~/.cache/huggingface/hub/models--google-bert--bert-base-uncased/snapshots"
    )
    path = os.path.join(root, sorted(os.listdir(root))[0])
    return AutoTokenizer.from_pretrained(path)


# The upstream repository at commit 60e6511 ships tests/test_sample_selector.py
# which imports ``rpds.data.sample_selector`` - a module that is not part of the
# published tree.  It therefore fails at collection on a clean checkout and is
# unrelated to R0.1, so it is skipped here rather than modified.
collect_ignore = ["test_sample_selector.py"]
