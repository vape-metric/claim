"""The fork's helper modules as score_frame reads them, each loaded from its file under a
name of its own: the fork's top-level names utils and model are common, and in a host
process another package can hold them (the CUTLASS DSL puts a regular package utils on
sys.path, which wins over the fork's namespace package utils wherever it sits)."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

BACKEND = Path(__file__).parent


def own_module(name: str, path: Path) -> ModuleType:
    """The fork's module at path, loaded under name; a package's __init__.py keeps its
    relative imports.

    Args:
        name: Name the module is loaded under.
        path: Its file.
    """
    package = [str(path.parent)] if path.name == "__init__.py" else None
    spec = spec_from_file_location(name, path, submodule_search_locations=package)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


LOSSES = own_module("claim_loss_utils", BACKEND / "utils" / "loss_utils.py")
INTENSITIES = own_module("claim_intensity_utils", BACKEND / "utils" / "intensity_utils.py")
MODELS = own_module("claim_model", BACKEND / "model" / "__init__.py")
