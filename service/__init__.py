"""The process wrapper around `api`: one world, served over HTTP, ticking on its own (#36).

Stage 2 of §3.1. One process, one world, no accounts. `python -m service` runs it.
"""

from service.saver import Saver
from service.server import Service
from service.state import Founding, keep_timeline, open_timeline, open_world, save_world

__all__ = [
    "Founding",
    "Saver",
    "Service",
    "keep_timeline",
    "open_timeline",
    "open_world",
    "save_world",
]
