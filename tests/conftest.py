"""Pytest configuration and fixtures."""

import pytest
from pathlib import Path


def pytest_addoption(parser):
    """Add custom pytest options."""
    parser.addoption(
        "--use-fallback",
        action="store_true",
        default=False,
        help="Use rule-based fallback when trained models are not available"
    )


@pytest.fixture
def use_fallback(request):
    """Check if fallback mode is enabled via CLI."""
    return request.config.getoption("--use-fallback", default=False)
