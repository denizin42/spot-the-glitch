"""Pytest configuration for Spot the Glitch scaffolded student exercises."""

from typing import Generator

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register --xfail-todo and --strict-todo CLI flags."""
    parser.addoption(
        "--xfail-todo",
        action="store_true",
        default=False,
        help="Mark unimplemented NotImplementedError('TODO ...') stubs as XFAIL (used in pre-commit/CI).",
    )
    parser.addoption(
        "--strict-todo",
        action="store_true",
        default=False,
        help="Fail tests that hit unimplemented NotImplementedError('TODO ...') stubs (default in IDE Test Explorer).",
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, None]:
    """Convert unhandled NotImplementedError('TODO ...') into XFAIL only when --xfail-todo is passed."""
    outcome = yield
    report: pytest.TestReport = outcome.get_result()

    if call.when == "call" and call.excinfo is not None:
        if item.config.getoption("--xfail-todo") and not item.config.getoption("--strict-todo"):
            exc = call.excinfo.value
            if isinstance(exc, NotImplementedError) and "TODO" in str(exc):
                report.outcome = "skipped"
                report.wasxfail = str(exc)
