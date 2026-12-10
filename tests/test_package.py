import subprocess
import sys
from importlib.metadata import version
from importlib.resources import files

import pytest

import CwnSenseTagger
from CwnSenseTagger.model import load_gloss_dict


def test_import_is_light() -> None:
    """``import CwnSenseTagger`` must not import torch, transformers or CwnGraph.

    CwnGraph's import creates ~/.cwn_graph and may hit the network.
    """
    code = (
        "import sys, CwnSenseTagger; "
        "heavy = {'torch', 'transformers', 'CwnGraph'} & set(sys.modules); "
        "print(sorted(heavy))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_version_matches_metadata() -> None:
    assert CwnSenseTagger.__version__ == version("CwnSenseTagger")


def test_public_names_resolve() -> None:
    for name in CwnSenseTagger.__all__:
        assert getattr(CwnSenseTagger, name) is not None


def test_unknown_attribute() -> None:
    with pytest.raises(AttributeError, match="does_not_exist"):
        CwnSenseTagger.does_not_exist  # noqa: B018


def test_package_data_is_installed() -> None:
    root = files("CwnSenseTagger")
    assert root.joinpath("py.typed").is_file()
    assert {"location", "organization", "human"} <= set(load_gloss_dict())
