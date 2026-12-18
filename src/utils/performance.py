"""
Performance utilities for benchmarking and optimization.
"""

import asyncio
import functools
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, TypeVar
import statistics


T = TypeVar("T")


# =============================================================================
# Timing Utilities
# =============================================================================

@dataclass
class TimingResult:
    """Result of a timing measurement."""

    name: str
    duration_ms: float
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)


class Timer:
    """
    Context manager for timing code blocks.

    Usage:
        with Timer("operation") as t:
            # code to time
        print(f"Took {t.duration_ms}ms")
    """

    def __init__(self, name: str = "unnamed"):
        self.name = name
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None

    def __enter__(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        self.end_time = time.perf_counter()

    @property
    def duration_seconds(self) -> float:
        """Get duration in seconds."""
        if self.start_time is None or self.end_time is None:
            return 0.0
        return self.end_time - self.start_time

    @property
    def duration_ms(self) -> float:
        """Get duration in milliseconds."""
        return self.duration_seconds * 1000

    def to_result(self) -> TimingResult:
        """Convert to TimingResult."""
        return TimingResult(
            name=self.name,
            duration_ms=self.duration_ms,
        )


def timed(func: Callable[..., T]) -> Callable[..., T]:
    """
    Decorator to time function execution.

    Usage:
        @timed
        def my_function():
            pass
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> T:
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            duration = (time.perf_counter() - start) * 1000
            print(f"{func.__name__} took {duration:.2f}ms")

    return wrapper


def async_timed(func: Callable[..., T]) -> Callable[..., T]:
    """
    Decorator to time async function execution.

    Usage:
        @async_timed
        async def my_async_function():
            pass
    """
    @functools.wraps(func)
    async def wrapper(*args, **kwargs) -> T:
        start = time.perf_counter()
        try:
            return await func(*args, **kwargs)
        finally:
            duration = (time.perf_counter() - start) * 1000
            print(f"{func.__name__} took {duration:.2f}ms")

    return wrapper


# =============================================================================
# Benchmarking
# =============================================================================

@dataclass
class BenchmarkResult:
    """Result of a benchmark run."""

    name: str
    iterations: int
    total_time_ms: float
    min_time_ms: float
    max_time_ms: float
    mean_time_ms: float
    median_time_ms: float
    std_dev_ms: float
    percentile_95_ms: float
    percentile_99_ms: float
    throughput_ops_sec: float

    def __str__(self) -> str:
        return (
            f"Benchmark: {self.name}\n"
            f"  Iterations: {self.iterations}\n"
            f"  Total time: {self.total_time_ms:.2f}ms\n"
            f"  Min: {self.min_time_ms:.2f}ms\n"
            f"  Max: {self.max_time_ms:.2f}ms\n"
            f"  Mean: {self.mean_time_ms:.2f}ms\n"
            f"  Median: {self.median_time_ms:.2f}ms\n"
            f"  Std Dev: {self.std_dev_ms:.2f}ms\n"
            f"  P95: {self.percentile_95_ms:.2f}ms\n"
            f"  P99: {self.percentile_99_ms:.2f}ms\n"
            f"  Throughput: {self.throughput_ops_sec:.2f} ops/sec"
        )


class Benchmark:
    """
    Benchmark runner for measuring function performance.

    Usage:
        benchmark = Benchmark("my_operation")
        result = benchmark.run(my_function, iterations=1000)
        print(result)
    """

    def __init__(self, name: str):
        self.name = name
        self.timings: List[float] = []

    def run(
        self,
        func: Callable[[], Any],
        iterations: int = 100,
        warmup: int = 10,
    ) -> BenchmarkResult:
        """
        Run benchmark for a synchronous function.

        Args:
            func: Function to benchmark
            iterations: Number of iterations
            warmup: Number of warmup iterations (not counted)

        Returns:
            BenchmarkResult with statistics
        """
        # Warmup
        for _ in range(warmup):
            func()

        # Benchmark
        self.timings = []
        for _ in range(iterations):
            start = time.perf_counter()
            func()
            end = time.perf_counter()
            self.timings.append((end - start) * 1000)  # ms

        return self._calculate_result(iterations)

    async def run_async(
        self,
        func: Callable[[], Any],
        iterations: int = 100,
        warmup: int = 10,
    ) -> BenchmarkResult:
        """
        Run benchmark for an async function.

        Args:
            func: Async function to benchmark
            iterations: Number of iterations
            warmup: Number of warmup iterations

        Returns:
            BenchmarkResult with statistics
        """
        # Warmup
        for _ in range(warmup):
            await func()

        # Benchmark
        self.timings = []
        for _ in range(iterations):
            start = time.perf_counter()
            await func()
            end = time.perf_counter()
            self.timings.append((end - start) * 1000)

        return self._calculate_result(iterations)

    def _calculate_result(self, iterations: int) -> BenchmarkResult:
        """Calculate benchmark statistics."""
        sorted_timings = sorted(self.timings)

        return BenchmarkResult(
            name=self.name,
            iterations=iterations,
            total_time_ms=sum(self.timings),
            min_time_ms=min(self.timings),
            max_time_ms=max(self.timings),
            mean_time_ms=statistics.mean(self.timings),
            median_time_ms=statistics.median(self.timings),
            std_dev_ms=statistics.stdev(self.timings) if len(self.timings) > 1 else 0,
            percentile_95_ms=sorted_timings[int(len(sorted_timings) * 0.95)],
            percentile_99_ms=sorted_timings[int(len(sorted_timings) * 0.99)],
            throughput_ops_sec=iterations / (sum(self.timings) / 1000),
        )


# =============================================================================
# Profiling
# =============================================================================

class ProfilerContext:
    """
    Simple profiler for tracking nested timings.

    Usage:
        profiler = ProfilerContext()

        with profiler.section("outer"):
            with profiler.section("inner"):
                pass

        print(profiler.report())
    """

    def __init__(self):
        self.sections: Dict[str, List[float]] = {}
        self._stack: List[tuple[str, float]] = []

    @contextmanager
    def section(self, name: str):
        """Context manager for profiling a section."""
        start = time.perf_counter()
        self._stack.append((name, start))
        try:
            yield
        finally:
            end = time.perf_counter()
            duration_ms = (end - start) * 1000

            if name not in self.sections:
                self.sections[name] = []
            self.sections[name].append(duration_ms)

            self._stack.pop()

    def report(self) -> str:
        """Generate profiling report."""
        lines = ["Profiling Report", "=" * 50]

        for name, timings in sorted(self.sections.items()):
            count = len(timings)
            total = sum(timings)
            mean = total / count
            lines.append(f"{name}:")
            lines.append(f"  Count: {count}")
            lines.append(f"  Total: {total:.2f}ms")
            lines.append(f"  Mean: {mean:.2f}ms")

            if count > 1:
                lines.append(f"  Min: {min(timings):.2f}ms")
                lines.append(f"  Max: {max(timings):.2f}ms")

        return "\n".join(lines)

    def reset(self):
        """Reset profiler data."""
        self.sections.clear()
        self._stack.clear()


# =============================================================================
# Memory Utilities
# =============================================================================

def get_object_size(obj: Any) -> int:
    """
    Get approximate size of an object in bytes.

    Note: This is approximate and may not account for shared references.
    """
    import sys

    seen = set()

    def size_of(o: Any) -> int:
        obj_id = id(o)
        if obj_id in seen:
            return 0
        seen.add(obj_id)

        size = sys.getsizeof(o)

        if isinstance(o, dict):
            size += sum(size_of(k) + size_of(v) for k, v in o.items())
        elif isinstance(o, (list, tuple, set, frozenset)):
            size += sum(size_of(item) for item in o)
        elif hasattr(o, "__dict__"):
            size += size_of(o.__dict__)

        return size

    return size_of(obj)


def format_bytes(size: int) -> str:
    """Format bytes as human-readable string."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} PB"


# =============================================================================
# Concurrency Utilities
# =============================================================================

async def run_concurrent(
    func: Callable[..., Any],
    args_list: List[tuple],
    max_concurrency: int = 10,
) -> List[Any]:
    """
    Run function concurrently with limited concurrency.

    Args:
        func: Async function to run
        args_list: List of argument tuples
        max_concurrency: Maximum concurrent executions

    Returns:
        List of results
    """
    semaphore = asyncio.Semaphore(max_concurrency)

    async def limited_func(*args):
        async with semaphore:
            return await func(*args)

    tasks = [limited_func(*args) for args in args_list]
    return await asyncio.gather(*tasks)


async def measure_throughput(
    func: Callable[[], Any],
    duration_seconds: float = 10.0,
) -> float:
    """
    Measure throughput of an async function.

    Args:
        func: Async function to measure
        duration_seconds: How long to run

    Returns:
        Operations per second
    """
    count = 0
    start = time.perf_counter()
    end_time = start + duration_seconds

    while time.perf_counter() < end_time:
        await func()
        count += 1

    actual_duration = time.perf_counter() - start
    return count / actual_duration


# =============================================================================
# Cache Utilities
# =============================================================================

def lru_cache_with_ttl(maxsize: int = 128, ttl_seconds: float = 300):
    """
    LRU cache decorator with TTL (time-to-live).

    Args:
        maxsize: Maximum cache size
        ttl_seconds: Time-to-live in seconds
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        cache: Dict[tuple, tuple[T, float]] = {}
        lock = asyncio.Lock() if asyncio.iscoroutinefunction(func) else None

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            key = (args, tuple(sorted(kwargs.items())))
            now = time.time()

            # Check cache
            if key in cache:
                value, timestamp = cache[key]
                if now - timestamp < ttl_seconds:
                    return value

            # Compute value
            value = func(*args, **kwargs)
            cache[key] = (value, now)

            # Evict oldest if over capacity
            if len(cache) > maxsize:
                oldest_key = min(cache.keys(), key=lambda k: cache[k][1])
                del cache[oldest_key]

            return value

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            key = (args, tuple(sorted(kwargs.items())))
            now = time.time()

            async with lock:
                # Check cache
                if key in cache:
                    value, timestamp = cache[key]
                    if now - timestamp < ttl_seconds:
                        return value

            # Compute value (outside lock)
            value = await func(*args, **kwargs)

            async with lock:
                cache[key] = (value, now)

                # Evict oldest if over capacity
                if len(cache) > maxsize:
                    oldest_key = min(cache.keys(), key=lambda k: cache[k][1])
                    del cache[oldest_key]

            return value

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator
