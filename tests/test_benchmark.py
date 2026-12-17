"""Each benchmark must build with no problems: valid structure, single-row answers,
verdicts consistent with significance tests, and every trap condition met.
Frozen benchmarks must be byte-identical to their freeze record."""
import json
from collections import Counter

import pytest

from aianalyst.benchmark import build_ground_truth as bgt

SYN = bgt.DATASETS["synthetic"]
RET = bgt.DATASETS["retail"]


def _built(ds):
    if not ds.db.exists():
        pytest.skip(f"{ds.name} DB missing")
    if not ds.questions.exists():
        pytest.skip(f"{ds.name} questions not written yet")
    return bgt.build(ds)


@pytest.fixture(scope="module", params=["synthetic", "retail"])
def built(request):
    ds = bgt.DATASETS[request.param]
    return ds, *_built(ds)


def test_dataset_is_seed_42():
    manifest = json.loads(SYN.manifest.read_text(encoding="utf-8"))
    assert manifest["config"]["seed"] == 42


def test_no_problems(built):
    _, _, problems = built
    assert problems == []


def test_category_counts(built):
    ds, records, _ = built
    assert Counter(r["category"] for r in records) == ds.expected_counts


def test_every_question_has_key_figures(built):
    _, records, _ = built
    assert all(r["key_figures"] for r in records)


def test_synthetic_traps_cover_planted_effects():
    records, _ = _built(SYN)
    trap_effects = Counter(r["effect"] for r in records if r["category"] == "trap")
    assert set(trap_effects) == {"E1", "E3", "E4", "E5", "E6", "E7"}
    assert all(n >= 3 for n in trap_effects.values())
    assert {"E2", "E8"} <= {r["effect"] for r in records}


def test_retail_traps_cover_natural_issues():
    records, _ = _built(RET)
    assert {r["effect"] for r in records if r["category"] == "trap"} == {"R1", "R2", "R3", "R4", "R5"}


def test_total_traps_is_30():
    n = sum(1 for ds in (SYN, RET) for r in _built(ds)[0] if r["category"] == "trap")
    assert n == 30


@pytest.mark.parametrize("name", ["synthetic", "retail"])
def test_frozen_files_unchanged(name):
    """After freezing, the questions, ground truth and dataset must not change."""
    ds = bgt.DATASETS[name]
    if not ds.freeze.exists():
        pytest.skip(f"{name} benchmark not frozen yet")
    frozen = json.loads(ds.freeze.read_text(encoding="utf-8"))
    assert bgt._sha256(ds.questions) == frozen["questions_sha256"], "questions changed after freeze"
    assert bgt._sha256(ds.out) == frozen["ground_truth_sha256"], "ground truth changed after freeze"
    assert bgt._sha256(ds.manifest) == frozen["dataset_manifest_sha256"], "dataset changed after freeze"


@pytest.mark.parametrize("name", ["synthetic", "retail"])
def test_frozen_answers_still_reproduce(name):
    """Recomputing the answers now must give the frozen answers. This also catches
    changes to business rules in code (e.g. RETAIL_VIEWS), which no file hash covers."""
    ds = bgt.DATASETS[name]
    if not ds.freeze.exists():
        pytest.skip(f"{name} benchmark not frozen yet")
    records, problems = _built(ds)
    assert problems == []
    frozen = json.loads(ds.out.read_text(encoding="utf-8"))["questions"]
    assert json.loads(json.dumps(records, default=str)) == frozen
