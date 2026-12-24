import pytest

from ledgercat.synth import generate


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    meta = generate(d, seed=7)
    return d, meta


@pytest.fixture(scope="session")
def demo_run(dataset, tmp_path_factory):
    from ledgercat.pipeline import run_demo
    data_dir, _ = dataset
    out = tmp_path_factory.mktemp("out")
    metrics = run_demo(data_dir, out, threshold=0.6)
    return out, metrics
