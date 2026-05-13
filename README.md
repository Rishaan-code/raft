# raft

A from-scratch implementation of the Raft distributed consensus algorithm in Python.

I built this after reading the Raft paper and wanting to actually understand how distributed systems agree on things when nodes crash and networks partition. The paper makes it sound simple but getting it right is genuinely tricky — especially around the edge cases like what happens when a leader crashes halfway through replicating a log entry, or when a network partition heals and two nodes have diverged logs.

40 tests passing including property-based tests with Hypothesis that prove the core safety invariants hold under randomized fault injection. The whole thing runs as a deterministic simulation so tests are reproducible and fast.

---

## what raft does

Raft is a consensus algorithm — it lets a cluster of nodes agree on a sequence of values (a replicated log) even when some nodes crash or the network drops/reorders messages. The two guarantees it provides:

**Safety**: at most one leader per term, committed entries are never lost  
**Liveness**: the system makes progress as long as a majority of nodes are up

A 5-node cluster can lose 2 nodes and keep working. It can survive a network partition that splits it 2/3 as long as the 3-node side has quorum.

---

## the interesting parts

### deterministic simulation

Instead of running real threads with real timeouts, the whole cluster is a deterministic state machine driven by logical ticks. Every source of non-determinism is controlled:
- message delivery order (the simulator chooses it)
- timeouts (we advance the clock manually)
- node crashes (we stop calling on_tick for that node)
- network partitions (we drop messages between partitioned sets)

This makes the tests actually useful. You can write a test like "crash the leader exactly 10 ticks after it replicates to 2 of 4 followers, verify the new leader has the right log" and it runs identically every time.

### randomized election timeouts

Each node picks a random timeout between 150-300 ticks before starting an election. This is why Raft doesn't have split votes in practice — with high probability one node wakes up before all the others, gets votes while everyone else is still sleeping, and wins before anyone else starts a competing election. If you use fixed timeouts you get a livelock where everyone starts an election simultaneously and nobody wins.

### FOK-style correctness for log replication

The trickiest part of Raft is the rule in §5.4.2: a leader can only commit entries from its **current** term by counting replicas. It can never directly commit entries from a previous term, even if they're replicated on a majority. This sounds weird but it closes a safety hole where a new leader might overwrite entries that a previous leader thought were committed. I have a specific test for this.

### fast log backup

When a follower rejects an AppendEntries (log inconsistency), naive Raft decrements nextIndex by 1 and retries. That's O(n) round trips for a log that diverged way back. The fast backup optimization: the follower sends back the conflicting term and the first index with that term, letting the leader skip over the whole conflicting section in one shot.

---

## numbers

```
Benchmark                      Result
──────────────────────────────────────────────
Election latency (p50)         172 ticks
Election latency (p95)         250 ticks
Replication latency (p50)      1.5 ticks
Recovery after crash (p50)     192 ticks
Partition recovery (p50)       16 ticks
Throughput                     5,858 commits/sec
──────────────────────────────────────────────
(ticks are logical clock units, not wall-clock ms)
```

---

## quickstart

```bash
pip install -r requirements.txt
```

```python
from raft import Cluster

# spin up a 5-node cluster
cluster = Cluster.make(size=5, seed=42)

# wait for leader election
leader = cluster.wait_for_leader()
print(cluster.display())

# submit commands
cluster.submit({"op": "set", "key": "x", "value": 42})
cluster.tick(200)

# verify everyone agrees
assert cluster.logs_consistent()
assert cluster.state_machines_consistent()
print(f"committed: {cluster.committed_count()}")
```

```
──────────────────────────────────────────────────────────
  Cluster (tick=312)
──────────────────────────────────────────────────────────
  Node 0: FOLLOWER   term=1    log=1    commit=1
  Node 1: FOLLOWER   term=1    log=1    commit=1
  Node 2: LEADER     term=1    log=1    commit=1    ← LEADER
  Node 3: FOLLOWER   term=1    log=1    commit=1
  Node 4: FOLLOWER   term=1    log=1    commit=1
──────────────────────────────────────────────────────────
```

---

## fault injection

```python
from raft import Cluster, FaultInjector

cluster = Cluster.make(size=5, seed=42)
fi      = FaultInjector(cluster)

# crash the leader mid-replication
result = fi.leader_crash_during_replication(n_commands=5)
print(result)
# {'original_leader': 2, 'new_leader': 4, 'consistent': True, 'one_leader': True}

# split cluster 2/3, verify no split brain
result = fi.symmetric_partition(duration_ticks=300)
print(result)
# {'majority_leaders': [4], 'minority_leaders': [], 'consistent': True, ...}
```

---

## tests

```bash
pytest tests/ -v          # 40 tests
python -m benchmarks.bench
```

Tests are organized into:
- **Basic correctness**: election, replication, commit
- **Fault tolerance**: crashes, restarts, minority failures
- **Network partitions**: split brain, partition heal, isolated nodes
- **Safety invariants**: log matching, leader completeness, state machine safety
- **Property-based**: Hypothesis testing invariants across random seeds, sizes, fault patterns

---

## structure

```
raft/
├── raft/
│   ├── types.py       # LogEntry, RPC types, PersistentState, ClusterConfig
│   ├── node.py        # RaftNode — the full protocol in one file
│   └── simulation.py  # Cluster, NetworkConfig, FaultInjector
├── tests/
│   └── test_raft.py   # 40 tests
├── benchmarks/
│   └── bench.py
└── README.md
```

---

## safety invariants the tests prove

1. **at most one leader per term** — checked every 50 ticks during property-based tests  
2. **committed entries never lost** — crash minority, verify commit_index only increases  
3. **log consistency** — all nodes agree on every committed entry at every index  
4. **state machine safety** — same entries → same state machine output on all nodes  
5. **term monotonicity** — terms only increase, never decrease  

---

## references

- Ongaro & Ousterhout, ["In Search of an Understandable Consensus Algorithm"](https://raft.github.io/raft.pdf) (2014) — the original paper, section references in the code match this
- [The Raft visualization](https://raft.github.io) — really helpful for building intuition
- Lamport, "Time, Clocks, and the Ordering of Events in a Distributed System" (1978) — background on logical clocks
