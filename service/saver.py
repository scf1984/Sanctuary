"""Saving a served world as it runs, so a crash costs an interval and not the whole world (#366).

A graceful stop snapshots the world (§3.2). A killed process, a closed terminal or a restarted
machine never gets to, and the snapshot is the only copy of a world there is.

**On a thread of its own, not in the ticker.** An unwatched world wakes hourly (§2.4), so a fence
built just before the player closes the page would stay unsaved for up to an hour. Naming a species
passes no tick at all.

**Under the service's lock**, so what is written is a world at a tick boundary, which is the only
place one may be read (§2.3).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

import api
from service.state import save_world


class Saver:
    """Saves `session` into `state` every `interval` seconds of real time, if it has changed.

    lock: the service's, held for each save. One took 17 ms at 5,496 animals (#366).
    interval: seconds between saves, and so the most a crash can cost. Positive.
    report: told in a line when a save fails. The world keeps running and the next interval tries
        again, because a disk that is full for a minute is no reason to stop a world.
    """

    def __init__(
        self,
        session: api.Session,
        lock: threading.Lock,
        state: Path,
        interval: float,
        report: Callable[[str], None],
    ) -> None:
        if not interval > 0:
            raise ValueError(f"the seconds between saves must be positive, got {interval}")
        self._session = session
        self._lock = lock
        self._state = state
        self._interval = interval
        self._report = report
        self._saved: Optional[tuple[object, ...]] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def save_if_changed(self) -> bool:
        """Save the world unless it is as it was last saved. Returns whether it saved.

        Never saves a world whose tick raised (#333): it may be half-written, and the last good
        snapshot stands.
        """
        with self._lock:
            status = self._session.status()
            # Everything a snapshot holds moves with the tick, except the player's species names.
            standing = (status.tick, tuple(s.name for s in self._session.species()))
            if status.failure is not None or standing == self._saved:
                return False
            save_world(self._session, self._state)
            self._saved = standing
            return True

    def start(self) -> None:
        self._thread = threading.Thread(target=self._save_forever, name="saver", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop saving, waiting for a save in progress."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _save_forever(self) -> None:
        while not self._stop.wait(timeout=self._interval):
            try:
                self.save_if_changed()
            except Exception as error:  # noqa: BLE001 - reported, and tried again: see `report`
                self._report(
                    f"could not save the world ({type(error).__name__}: {error}); "
                    f"trying again in {self._interval:g} seconds"
                )
