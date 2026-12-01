import pytest


def pytest_addoption(parser):
    parser.addoption("--datasets", action="store_true",
                     help="also test against public datasets (downloads them on first use)")


def pytest_configure(config):
    config.addinivalue_line("markers", "datasets: needs public datasets; run with --datasets")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--datasets"):
        for item in items:
            if "datasets" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="needs --datasets"))
