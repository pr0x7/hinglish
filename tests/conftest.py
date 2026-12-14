from __future__ import annotations

import pytest

from helpers import make_model, make_tokenizer


@pytest.fixture
def tiny_tokenizer(tmp_path):
    return make_tokenizer(tmp_path)


@pytest.fixture
def tiny_model():
    return make_model()
