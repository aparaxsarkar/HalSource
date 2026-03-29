"""Registry mapping noise type names to injector classes."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pipeline import BaseNoiseInjector

_REGISTRY: dict[str, type] = {}


def register(name: str):
    def decorator(cls):
        _REGISTRY[name] = cls
        return cls
    return decorator


def get_noise_injector(name: str, config: dict) -> "BaseNoiseInjector":
    if name not in _REGISTRY:
        raise ValueError(f"Unknown noise type: {name!r}. Available: {list(_REGISTRY)}")
    return _REGISTRY[name](config)


# Import all injectors to trigger registration
from . import entity_swap  # noqa: F401, E402
from . import date_corruption  # noqa: F401, E402
from . import citation_corruption  # noqa: F401, E402
from . import near_duplicate_contradiction  # noqa: F401, E402
from . import boilerplate_dilution  # noqa: F401, E402
