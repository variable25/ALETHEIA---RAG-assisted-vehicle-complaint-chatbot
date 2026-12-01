import aletheia_api


def test_package_imports() -> None:
    assert aletheia_api.__version__ == "0.1.0"
