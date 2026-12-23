"""Running a phase on a resource that exists only while the machine is idle.

`run_gated` starts the resource (a llama-server) once the idle gate opens, lets a worker use it,
and stops it when the user returns, then waits for idle again. The pipeline in `run` is its
only caller; the module is separate to keep `run` a manageable size.
"""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from emperor.data.teacher import TeacherSetupError
from emperor.device_loss import DEVICE_LOST, is_device_lost
from emperor.pipeline.idle import IdleGate, wait_until_idle

log = logging.getLogger("emperor.pipeline")


class GateWatcher:
    """`should_stop` for workers: true when quitting or when the gate says the user is back.

    The gate is polled at most every `interval` seconds, because it shells out to nvidia-smi.
    """

    def __init__(
        self,
        gate: IdleGate,
        quit_flag: Callable[[], bool],
        interval: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        """Watch `gate`, polling it at most every `interval` seconds, and `quit_flag` for a stop."""
        self.gate = gate
        self.quit_flag = quit_flag
        self.interval = interval
        self.clock = clock
        self.reason = ""
        self._last = -1e9
        self._stop = False

    def __call__(self) -> bool:
        """Whether workers should stop: a stop was requested or the user is back at the machine."""
        if self.quit_flag():
            self.reason = "stop requested"
            return True
        if self._stop:
            return True
        now = self.clock()
        if now - self._last >= self.interval:
            self._last = now
            status = self.gate.can_continue()
            if not status.ok:
                self.reason = status.reason
                self._stop = True
        return self._stop


def _monitor(watcher, resource, stop, finished: threading.Event, seconds: float) -> None:
    while not finished.wait(seconds):
        if watcher():
            stop(resource)
            return


PROGRESS_KEYS = ("accepted", "rejected", "judged")  # what generation and judging count


def made_progress(result: dict) -> bool:
    """Whether a stopped worker finished any item before it stopped."""
    return any(int(result.get(key) or 0) > 0 for key in PROGRESS_KEYS)


@dataclass(frozen=True)
class ServerSpec:
    """A llama-server to run for a phase: its model, port, context and launch options."""

    gguf: Path
    port: int
    context: int
    parallel: int | None = None
    extra_args: list[str] | None = None
    vram_margin_mib: int = 1536


@dataclass(frozen=True)
class GatedResource:
    """A resource that exists only while the machine is idle: how to start and stop it.

    `lost` tells whether the last one started lost the graphics device; a worker only sees its
    connection close, while the resource's own log names the cause.
    """

    start: Callable[[], object]
    stop: Callable[[object], None]
    lost: Callable[[], bool] = lambda: False


@dataclass(frozen=True)
class Pacing:
    """How a gated phase waits, watches and gives up."""

    poll_seconds: float = 30.0
    sleep: Callable[[float], None] = time.sleep
    max_failures: int = 3
    watch_interval: float = 10.0
    monitor_seconds: float | None = None


DEFAULT_PACING = Pacing()


def run_gated(
    *,
    gate: IdleGate,
    quit_flag: Callable[[], bool],
    resource: GatedResource,
    work: Callable[[object, Callable[[], bool]], dict],
    pacing: Pacing = DEFAULT_PACING,
    name: str = "phase",
) -> dict:
    """Run `work` on a resource that exists only while the machine is idle.

    Waits for the start condition, starts the resource, and lets `work(resource, should_stop)`
    run until it reports `stopped: False` (finished). When the user returns, `should_stop`
    turns true, the worker returns `stopped: True`, the resource is stopped and the loop waits
    for idle again. Repeated failures with the gate still open end the phase as failed. A lost
    graphics device ends it at once (`reason: device_lost`), whatever got done before: nothing
    is started on the card again.
    """
    start, stop, resource_lost = resource.start, resource.stop, resource.lost
    poll_seconds, sleep, max_failures = pacing.poll_seconds, pacing.sleep, pacing.max_failures
    watch_interval, monitor_seconds = pacing.watch_interval, pacing.monitor_seconds
    pauses, failures, result = 0, 0, {}
    while True:
        if not wait_until_idle(
            gate, poll_seconds=poll_seconds, should_quit=quit_flag, sleep=sleep, log=log.info
        ):
            return {"status": "quit", "pauses": pauses}
        watcher = GateWatcher(gate, quit_flag, watch_interval)
        resource = None
        try:
            resource = start()
            finished = threading.Event()
            if monitor_seconds:
                # Stop the resource as soon as the user returns, so a long request in flight
                # does not hold the GPU until it finishes.
                threading.Thread(
                    target=_monitor,
                    args=(watcher, resource, stop, finished, monitor_seconds),
                    daemon=True,
                ).start()
            result = work(resource, watcher)
        except TeacherSetupError as error:  # retrying cannot help: stop the phase now
            log.error("%s: %s", name, error)
            return {"status": "failed", "error": str(error), "pauses": pauses}
        except Exception as error:  # a crashed server or worker: retry while the gate allows
            log.exception("%s: %s", name, error)
            result = {"stopped": True, "error": str(error)}
        finally:
            if resource is not None:
                finished.set()
                stop(resource)
        if result.get("stopped") and (is_device_lost(result.get("error")) or resource_lost()):
            log.error("%s: the graphics device was lost; not starting again", name)
            return {
                "status": "failed",
                "reason": DEVICE_LOST,
                "error": result.get("error") or "the graphics device was lost",
                "pauses": pauses,
            }
        if not result.get("stopped"):
            return {
                "status": "done",
                "pauses": pauses,
                **{k: v for k, v in result.items() if k != "stopped"},
            }
        if quit_flag():
            return {"status": "quit", "pauses": pauses}
        if watcher.reason:
            pauses += 1
            log.info("%s paused: %s", name, watcher.reason)
        else:
            # A server that dies after hours of useful work is not a repeated failure: only
            # consecutive starts that got nothing done count toward the limit.
            if made_progress(result):
                failures = 0
            failures += 1
            log.warning(
                "%s failed (%s); attempt %d of %d",
                name,
                result.get("error"),
                failures,
                max_failures,
            )
            if failures >= max_failures:
                return {"status": "failed", "error": result.get("error"), "pauses": pauses}
