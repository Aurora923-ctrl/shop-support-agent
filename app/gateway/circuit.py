"""Per-upstream circuit breakers with bounded half-open probes."""
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass

from app.gateway.metrics import metrics

logger = logging.getLogger(__name__)


class CircuitOpenError(Exception):
    """Raised before network I/O when an upstream circuit is open."""

    def __init__(self, purpose: str, origin: str, retry_after: float):
        self.purpose = purpose
        self.origin = origin
        self.retry_after = max(0.0, retry_after)
        super().__init__(
            f"circuit open for {purpose} upstream {origin}; "
            f"retry in {self.retry_after:.1f}s"
        )


def find_circuit_open_error(error: BaseException) -> CircuitOpenError | None:
    """Find a circuit rejection wrapped by SDK exceptions."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, CircuitOpenError):
            return current
        for chained in (current.__cause__, current.__context__):
            if chained is not None:
                pending.append(chained)
    return None


def raise_if_circuit_open(error: BaseException) -> None:
    circuit_error = find_circuit_open_error(error)
    if circuit_error is not None:
        raise circuit_error from error


@dataclass(frozen=True)
class CircuitConfig:
    window_size: int = 20
    min_calls: int = 8
    failure_threshold: float = 0.5
    reset_timeout: float = 15.0
    half_open_max_calls: int = 2
    half_open_successes: int = 2


@dataclass
class CircuitPermit:
    _breaker: "CircuitBreaker"
    _probe: bool
    _generation: int
    _settled: bool = False

    def success(self) -> None:
        self._finish(True)

    def failure(self) -> None:
        self._finish(False)

    def release(self) -> None:
        """Release an unused probe permit, such as when the caller is cancelled."""
        self._finish(None)

    def _finish(self, outcome: bool | None) -> None:
        if self._settled:
            return
        self._settled = True
        self._breaker._finish(self._probe, self._generation, outcome)


class CircuitBreaker:
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half-open"

    def __init__(self, purpose: str, origin: str,
                 config: CircuitConfig | None = None):
        self.purpose = purpose
        self.origin = origin
        self.config = config or CircuitConfig()
        self._lock = threading.Lock()
        self._state = self.CLOSED
        self._opened_at = 0.0
        self._generation = 0
        self._results: deque[bool] = deque(maxlen=self.config.window_size)
        self._probe_inflight = 0
        self._probe_successes = 0

    @property
    def state(self) -> str:
        with self._lock:
            self._refresh_state(time.monotonic())
            return self._state

    def acquire(self) -> CircuitPermit:
        now = time.monotonic()
        with self._lock:
            self._refresh_state(now)
            if self._state == self.OPEN:
                raise CircuitOpenError(
                    self.purpose, self.origin,
                    self.config.reset_timeout - (now - self._opened_at),
                )
            if self._state == self.HALF_OPEN:
                if self._probe_inflight >= self.config.half_open_max_calls:
                    raise CircuitOpenError(self.purpose, self.origin, 0.0)
                self._probe_inflight += 1
                return CircuitPermit(self, True, self._generation)
            return CircuitPermit(self, False, self._generation)

    def _refresh_state(self, now: float) -> None:
        if (self._state == self.OPEN
                and now - self._opened_at >= self.config.reset_timeout):
            self._state = self.HALF_OPEN
            self._generation += 1
            self._probe_inflight = 0
            self._probe_successes = 0

    def _finish(self, probe: bool, generation: int,
                outcome: bool | None) -> None:
        with self._lock:
            if generation != self._generation:
                return
            if probe:
                self._probe_inflight = max(0, self._probe_inflight - 1)
                if outcome is None:
                    return
                if outcome is False:
                    self._open(time.monotonic())
                    return
                self._probe_successes += 1
                if self._probe_successes >= self.config.half_open_successes:
                    self._state = self.CLOSED
                    self._generation += 1
                    self._results.clear()
                return

            if self._state != self.CLOSED or outcome is None:
                return
            self._results.append(outcome)
            if len(self._results) < self.config.min_calls:
                return
            failures = sum(not result for result in self._results)
            if failures / len(self._results) >= self.config.failure_threshold:
                self._open(time.monotonic())

    def _open(self, now: float) -> None:
        self._state = self.OPEN
        self._opened_at = now
        self._generation += 1
        self._probe_inflight = 0
        self._probe_successes = 0
        self._results.clear()
        metrics.increment(f"{self.purpose}.circuit_open")


class CircuitRegistry:
    """Process-local breaker registry, partitioned by purpose and upstream origin."""

    def __init__(self, config: CircuitConfig | None = None):
        self._lock = threading.Lock()
        self._breakers: dict[tuple[str, str], CircuitBreaker] = {}
        self.config = config

    def get(self, purpose: str, origin: str) -> CircuitBreaker:
        key = (purpose, origin)
        with self._lock:
            breaker = self._breakers.get(key)
            if breaker is None:
                breaker = CircuitBreaker(purpose, origin, self.config)
                self._breakers[key] = breaker
            return breaker

    def reset(self) -> None:
        with self._lock:
            self._breakers.clear()


circuits = CircuitRegistry()
