import os
import sys
from collections.abc import Iterator

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

import pytest
from fastapi.testclient import TestClient

from app.main import app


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
    Exit immediately after the test session, skipping interpreter teardown.

    PyTorch's cleanup calls back into the import system after Python has
    already begun finalizing it, causing a fatal SIGSEGV that makes CI report
    failure even when all tests pass. ``os._exit()`` hard-exits with the real
    pytest status code before that teardown path is reached.

    Parameters
    ----------
    session : pytest.Session
        The finished test session (required by the pytest hook signature).
    exitstatus : int or pytest.ExitCode
        Status code pytest would exit with.
    """
    os._exit(int(exitstatus))
