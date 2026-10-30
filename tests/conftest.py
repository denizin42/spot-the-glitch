"""Pytest configuration for Spot the Glitch scaffolded student exercises."""

from typing import Generator

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register --strict-todo CLI flag to treat TODO stubs as hard test failures."""
    parser.addoption(
        "--strict-todo",
        action="store_true",
        default=False,
        help="Fail tests that hit unimplemented NotImplementedError('TODO ...') stubs instead of marking them XFAIL.",
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, None]:
    """Convert unhandled NotImplementedError('TODO ...') into XFAIL unless --strict-todo is set."""
    outcome = yield
    report: pytest.TestReport = outcome.get_result()

    if call.when == "call" and call.excinfo is not None:
        if not item.config.getoption("--strict-todo"):
            exc = call.excinfo.value
            if isinstance(exc, NotImplementedError) and "TODO" in str(exc):
                report.outcome = "skipped"
                report.wasxfail = str(exc)
