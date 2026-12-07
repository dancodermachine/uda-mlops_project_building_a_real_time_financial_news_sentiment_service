import os
import sys
from collections.abc import Iterator

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

import pytest
from fastapi.testclient import TestClient

from app.main import app

_exit_status = int(pytest.ExitCode.OK)


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    """
    Provide one TestClient shared across the entire test session.

    The app's lifespan runs once, so FinBERT is loaded once and kept for all
    tests, avoiding repeated load/unload cycles that cause out-of-memory
    errors on CI runners.

    Yields
    ------
    TestClient
        Client for sending requests to the API with the model loaded.
    """
    with TestClient(app) as c:
        yield c


def pytest_sessionfinish(session: pytest.Session, exitstatus: int | pytest.ExitCode) -> None:
    """
    Save pytest's result so it can be used after pytest prints its summary.

    PyTorch's cleanup calls back into the import system after Python has
    already begun finalizing it, causing a fatal SIGSEGV. The hard exit happens
    in ``pytest_unconfigure`` so test failure details are printed first.

    Parameters
    ----------
    session : pytest.Session
        The finished test session (required by the pytest hook signature).
    exitstatus : int or pytest.ExitCode
        Status code pytest would exit with.
    """
    global _exit_status
    _exit_status = int(exitstatus)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config: pytest.Config) -> None:
    """Exit before interpreter teardown, after pytest has reported results."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_exit_status)
