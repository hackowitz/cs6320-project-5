"""Locate the project's data directories regardless of where pytest was started.

The notebook runs with proj5_code/ as the working directory; `pytest proj5_unit_tests`
from the repo root does not. Resolving the paths from this file's own location means the
tests behave the same either way, and a missing directory produces a clear message
instead of a chain of swallowed exceptions.
"""
import pathlib

# proj5_unit_tests/ -> repo root
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / 'data'
TEST_DATA_DIR = REPO_ROOT / 'proj5_unit_tests' / 'data'


def data_dir() -> str:
  if not (DATA_DIR / 'train').is_dir():
    raise FileNotFoundError(
        'Could not find the dataset at {}. Unzip the data into the repo root so that '
        'data/train/ and data/test/ exist.'.format(DATA_DIR))
  return str(DATA_DIR) + '/'


def fixture_path(name: str) -> str:
  path = TEST_DATA_DIR / name
  if not path.is_file():
    raise FileNotFoundError('Missing unit-test fixture: {}'.format(path))
  return str(path)
