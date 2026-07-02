"""
Tests for utility functions.
"""

from src.utils.helpers import timer
from src.utils.logger import get_logger


def test_timer_decorator():
    """Test that the timer decorator works without modifying the return value."""

    @timer
    def dummy_function():
        return True

    assert dummy_function() is True


def test_logger():
    """Test that logger creation works."""
    logger = get_logger("test_logger")
    assert logger.name == "test_logger"
    assert len(logger.handlers) > 0
