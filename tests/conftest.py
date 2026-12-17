"""Pytest configuration."""

import random

import numpy
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--slow",
        action="store_true",
        default=False,
        help="Run every test, even slow ones.",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: Mark a test or option as slow to run")
    config.addinivalue_line(
        "markers", "dependencies: Mark a test that needs optional dependencies"
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--slow"):
        # --slow given in cli: do not skip slow tests
        return
    skip_slow = pytest.mark.skip(reason="skipped, --slow not selected")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture(autouse=True)
def _fixed_random_inputs():
    """Seed the random generators before each test, so every run uses the same inputs."""
    random.seed(0)
    numpy.random.seed(0)


@pytest.fixture(scope="session", autouse=True)
def _run_from_tests_directory():
    """Run the suite from the tests directory.

    The chemistry tests migrated from tequila address their fixtures with paths
    relative to the tests directory (e.g. "data/h2.xyz") and also write
    scratch files there. CI already does `cd tests` before calling pytest; this
    keeps `pytest tests/` from the repository root working as well.
    """
    import os

    previous = os.getcwd()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    try:
        yield
    finally:
        os.chdir(previous)


@pytest.fixture(params=["pyscf", "psi4", "nwchem"])
def chemistry_backend(request):
    """Run the test with every quantum chemistry backend that computes molecules from a geometry and a basis set."""
    from sunrise.molecules.qubit_base import INSTALLED_QCHEMISTRY_BACKENDS

    if request.param not in INSTALLED_QCHEMISTRY_BACKENDS:
        pytest.skip(f"{request.param} not found")
    return request.param
