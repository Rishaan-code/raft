# raft

built this after reading the Raft paper and realizing I didn't actually understand how distributed systems stay consistent when things break. like I understood the high level concept but not the actual mechanics -- what happens when a leader crashes right in the middle of sending a log entry to followers? what happens when a network partition heals and two sides have different logs? I wanted to know so I just implemented it.

40 tests pass including property-based tests with Hypothesis that prove the safety invariants hold under randomized crashes and partitions. runs as a deterministic simulation so tests are fast and reproducible.

---

## what raft actually does

Raft lets a cluster of nodes agree on a sequence of values even when nodes crash or messages get dropped/reordered. two guarantees:

**safety** -- at most one leader per term, committed entries are never lost  
**liveness** -- cluster makes progress as long as a majority of nodes are alive

so in a 5-node cluster you can lose 2 nodes and it keeps working. you can have a network partition that splits it 2 vs 3, the side with 3 (quorum) keeps going, the side with 2 stalls.

---

## stuff I found interesting while building this

### running it as a simulation instead of real threads

biggest design decision early on. instead of spinning up real goroutines/threads with real network sockets and actual timeouts, I made the whole thing a deterministic state machine driven by logical ticks. every source of non-determinism is under my control:

- when messages get delivered (I choose the order)
- when timeouts fire (I advance the clock)
- which nodes are alive (I stop ticking crashed nodes)
- which messages get dropped (partition = drop messages between groups)

this makes the tests actually meaningful. I can write "crash the leader exactly 10 ticks after it starts replicating, verify the new leader has the correct log" and it runs the same way every single time. you can't do that with real threads.

### why election timeouts are randomized

each node picks a random timeout between 150-300 ticks before it tries to start an election. this is what prevents split votes -- with high probability one node wakes up before everyone else, collects votes while the others are still waiting, and wins before anyone else starts a competing election. if you use a fixed timeout everyone starts an election at the same time, nobody gets a majority, and you livelock forever. simple idea but it's what makes Raft actually work in practice.

### the §5.4.2 rule is the trickiest part

a leader can only commit entries from its **current** term by counting replicas. it can never directly commit an entry from a previous term even if that entry is already on a majority of nodes. this sounds overly conservative but it closes a real safety hole -- without this rule a new leader could overwrite entries that an old leader thought were committed. took me a while to really get why this was necessary. there's a specific test for it.

### fast log backup

when a follower rejects AppendEntries because its log doesn't match, naive Raft backs up one index at a time. that's O(n) round trips if the logs diverged a long time ago. the optimization: the follower includes the conflicting term and the first index with that term in its reply, so the leader can skip over the entire conflicting section in one round trip.

---

## numbers

```
benchmark                      result
──────────────────────────────────────────────
election latency (p50)         172 ticks
election latency (p95)         250 ticks
replication latency (p50)      1.5 ticks
recovery after crash (p50)     192 ticks
partition recovery (p50)       16 ticks
throughput                     5,858 commits/sec
──────────────────────────────────────────────
ticks are logical clock units not wall-clock time
```

---

## quickstart

```bash
pip install -r requirements.txt
```

```python
from raft import Cluster

cluster = Cluster.make(size=5, seed=42)
leader  = cluster.wait_for_leader()
print(cluster.display())

cluster.submit({"op": "set", "key": "x", "value": 42})
cluster.tick(200)

assert cluster.logs_consistent()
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

# crash the leader while it's replicating
result = fi.leader_crash_during_replication(n_commands=5)
# {'original_leader': 2, 'new_leader': 4, 'consistent': True}

# split the cluster 2/3, verify no split brain
result = fi.symmetric_partition(duration_ticks=300)
# {'majority_leaders': [4], 'minority_leaders': [], 'consistent': True}
```

---

## tests

```bash
pytest tests/ -v          # 40 tests
python -m benchmarks.bench
```

- basic correctness: election, replication, commit
- fault tolerance: crashes, restarts, minority failures
- network partitions: split brain, partition heal, isolated nodes
- safety invariants: log matching, leader completeness, state machine safety
- property-based: Hypothesis over random seeds, cluster sizes, fault patterns

---

## structure

```
raft/
├── raft/
│   ├── types.py       # LogEntry, RPC args/replies, state types
│   ├── node.py        # the full Raft protocol
│   └── simulation.py  # Cluster, NetworkConfig, FaultInjector
├── tests/
│   └── test_raft.py   # 40 tests
├── benchmarks/
│   └── bench.py
└── README.md
```

---

## safety properties the tests check

1. at most one leader per term -- checked every 50 ticks across thousands of random scenarios
2. committed entries never lost -- crash minority nodes, verify commit_index never goes backward
3. log consistency -- all nodes agree on every committed entry at every index
4. state machine safety -- same log entries produce same state on all nodes
5. term monotonicity -- terms only go up, never down

---

## references

- Ongaro & Ousterhout, ["In Search of an Understandable Consensus Algorithm"](https://raft.github.io/raft.pdf) -- the paper, section numbers in the code reference this
- [raft.github.io](https://raft.github.io) -- the visualization actually helped a lot for building intuition
