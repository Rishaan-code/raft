"""
benchmarks/bench.py

Performance benchmarks for the Raft implementation.

Run with: python -m benchmarks.bench
"""

import time
import statistics
from raft import Cluster


def bench_election_latency(n_trials: int = 50) -> dict:
    """Measure ticks to elect a leader in a fresh cluster."""
    latencies = []
    for seed in range(n_trials):
        c = Cluster.make(size=5, seed=seed)
        for tick in range(1000):
            c.tick()
            if c.leader() is not None:
                latencies.append(tick + 1)
                break
    return {
        "benchmark":   "election_latency_ticks",
        "n_trials":    n_trials,
        "p50":         statistics.median(latencies),
        "p95":         sorted(latencies)[int(len(latencies) * 0.95)],
        "min":         min(latencies),
        "max":         max(latencies),
        "mean":        statistics.mean(latencies),
    }


def bench_throughput(n_commands: int = 500) -> dict:
    """Measure commands committed per second (wall clock)."""
    c = Cluster.make(size=5, seed=42)
    c.wait_for_leader()

    start = time.perf_counter()
    for i in range(n_commands):
        c.submit({"op": "set", "key": f"k{i}", "value": i})
        c.tick(10)
    c.tick(300)
    elapsed = time.perf_counter() - start

    committed = c.committed_count()
    return {
        "benchmark":       "throughput",
        "n_commands":      n_commands,
        "committed":       committed,
        "elapsed_s":       elapsed,
        "commits_per_sec": committed / elapsed if elapsed > 0 else 0,
        "ticks_per_sec":   c.clock / elapsed,
    }


def bench_replication_latency(n_trials: int = 100) -> dict:
    """Measure ticks from submit to commit."""
    c = Cluster.make(size=5, seed=42)
    c.wait_for_leader()
    latencies = []
    for i in range(n_trials):
        before = c.committed_count()
        c.submit({"op": "set", "key": f"k{i}", "value": i})
        for tick_count in range(500):
            c.tick()
            if c.committed_count() > before:
                latencies.append(tick_count + 1)
                break
    return {
        "benchmark": "replication_latency_ticks",
        "n_trials":  n_trials,
        "p50":       statistics.median(latencies) if latencies else 0,
        "p95":       sorted(latencies)[int(len(latencies)*0.95)] if latencies else 0,
        "min":       min(latencies) if latencies else 0,
        "max":       max(latencies) if latencies else 0,
        "mean":      statistics.mean(latencies) if latencies else 0,
    }


def bench_recovery_after_crash(n_trials: int = 30) -> dict:
    """Measure ticks to elect a new leader after leader crash."""
    latencies = []
    for seed in range(n_trials):
        c = Cluster.make(size=5, seed=seed)
        leader = c.wait_for_leader(500)
        if leader is None:
            continue
        c.crash(leader)
        for tick_count in range(1000):
            c.tick()
            if c.leader() is not None:
                latencies.append(tick_count + 1)
                break
    return {
        "benchmark": "recovery_latency_ticks",
        "n_trials":  n_trials,
        "p50":       statistics.median(latencies) if latencies else 0,
        "p95":       sorted(latencies)[int(len(latencies)*0.95)] if latencies else 0,
        "min":       min(latencies) if latencies else 0,
        "max":       max(latencies) if latencies else 0,
        "mean":      statistics.mean(latencies) if latencies else 0,
    }


def bench_partition_recovery(n_trials: int = 20) -> dict:
    """Measure ticks to converge after healing a partition."""
    convergence_times = []
    for seed in range(n_trials):
        c = Cluster.make(size=5, seed=seed)
        c.wait_for_leader()
        ids = sorted(c.nodes.keys())
        c.partition(ids[:2], ids[2:])
        c.tick(400)
        c.heal_partition()
        for tick_count in range(1000):
            c.tick()
            if c.logs_consistent() and c.leader() is not None:
                convergence_times.append(tick_count + 1)
                break
    return {
        "benchmark":   "partition_recovery_ticks",
        "n_trials":    n_trials,
        "p50":         statistics.median(convergence_times) if convergence_times else 0,
        "p95":         sorted(convergence_times)[int(len(convergence_times)*0.95)] if convergence_times else 0,
        "mean":        statistics.mean(convergence_times) if convergence_times else 0,
    }


def format_result(r: dict) -> str:
    lines = [f"\n  {'─'*46}", f"  {r['benchmark']}"]
    for k, v in r.items():
        if k == "benchmark":
            continue
        if isinstance(v, float):
            if "per_sec" in k:
                lines.append(f"    {k:<30} {v:>10,.0f}")
            elif "elapsed" in k:
                lines.append(f"    {k:<30} {v:>10.3f} s")
            else:
                lines.append(f"    {k:<30} {v:>10.1f} ticks")
        elif isinstance(v, int):
            lines.append(f"    {k:<30} {v:>10,}")
    return "\n".join(lines)


if __name__ == "__main__":
    print("\n" + "═"*50)
    print("  Raft Consensus — Performance Benchmarks")
    print("═"*50)
    for bench in [
        bench_election_latency,
        bench_throughput,
        bench_replication_latency,
        bench_recovery_after_crash,
        bench_partition_recovery,
    ]:
        print(format_result(bench()))
    print("\n" + "═"*50 + "\n")
