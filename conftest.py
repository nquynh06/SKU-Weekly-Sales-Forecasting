"""Bound CPU usage for PyTorch tests, including the legacy TabM test module."""
import pytest


@pytest.fixture(scope="session", autouse=True)
def torch_test_threads():
    try:
        import torch
    except ImportError:
        yield
        return
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)
