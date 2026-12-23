"""This repo's tasks. mjlab imports this package (entry point in pyproject.toml), which registers them."""

from .getup.config import k1  # noqa: F401
from .play_football.config import k1 as _football_k1  # noqa: F401
from .receiving.config import k1 as _receiving_k1  # noqa: F401
from .velocity.config import g1  # noqa: F401
