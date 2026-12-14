import pytest

from agent.data_gen import GenConfig, generate
from agent.store import load_dataset

SMALL = GenConfig(n_users=400, n_merchants=80, fraud_events=45, seed=3)


@pytest.fixture(scope="session")
def raw():
    return generate(SMALL)


@pytest.fixture(scope="session")
def data():
    """A small scored dataset, built in memory (no cache files written)."""
    return load_dataset(cache=False, config=SMALL)
