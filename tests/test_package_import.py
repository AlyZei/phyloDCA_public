"""Import-level smoke tests: catch broken imports before they reach PyPI."""


def test_import_utils():
    import utils  # noqa: F401


def test_import_cli():
    from utils import cli

    assert callable(cli.main)
    assert callable(cli.build_parser)


def test_import_utils_without_jax():
    """utils.allThingsFelsenstein needs jax; `import utils` must succeed even if jax is absent."""
    import subprocess
    import sys

    blocker = (
        "import sys, importlib.abc\n"
        "class _BlockJax(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'jax' or name.startswith('jax.'):\n"
        "            raise ImportError('jax intentionally blocked for this test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockJax())\n"
        "import utils\n"
        "print('import utils OK without jax')\n"
    )
    result = subprocess.run([sys.executable, "-c", blocker], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
