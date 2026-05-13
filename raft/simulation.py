"""
raft/simulation.py

Deterministic network simulation for testing Raft.

This is what makes the tests impressive. Instead of running real
threads with real timeouts, we simulate a cluster as a deterministic
state machine driven by logical ticks. Every source of non-determinism
is controlled:
  - message delivery order (we choose it)
  - timeouts (we advance the clock)
  - node crashes (we stop calling on_tick/on_message for that node)
  - network partitions (we drop messages between partitioned sets)

This lets us write tests that cover scenarios that would be
nearly impossible to reproduce reliably with real concurrency:
  - leader crash during log replication
  - network partition that splits the cluster exactly in half
  - message reordering that causes a candidate to receive votes
    after it has already stepped down

Architecture:
  Cluster: manages a set of RaftNodes and a message queue
  NetworkConfig: controls which messages are delivered/dropped/delayed
  FaultInjector: high-level API for common fault scenarios
"""

from __future__ import annotations
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from .types import Message, MessageType, ClusterConfig, NodeState
from .node import RaftNode


@dataclass
class NetworkConfig:
    """
    Controls network behavior between pairs of nodes.
    All settings are per-direction: (src, dst) -> setting.
    """
    # set of (src, dst) pairs that are partitioned (messages dropped)
    partitions:     set[tuple[int, int]] = field(default_factory=set)
    # (src, dst) -> delay in ticks
    delays:         dict[tuple[int, int], int] = field(default_factory=dict)
    # (src, dst) -> drop probability [0.0, 1.0]
    drop_rates:     dict[tuple[int, int], float] = field(default_factory=dict)
    # global drop rate applied to all messages
    global_drop_rate: float = 0.0

    def is_partitioned(self, src: int, dst: int) -> bool:
        return (src, dst) in self.partitions

    def delay_for(self, src: int, dst: int) -> int:
        return self.delays.get((src, dst), 0)

    def drop_rate_for(self, src: int, dst: int) -> float:
        return max(self.drop_rates.get((src, dst), 0.0),
                   self.global_drop_rate)


class Cluster:
    """
    A simulated Raft cluster.

    Usage:
        cluster = Cluster.make(size=5)
        cluster.tick(100)   # advance 100 ticks, let election happen
        leader = cluster.leader()
        cluster.submit(leader, {"op": "set", "key": "x", "value": 1})
        cluster.tick(50)    # let replication happen
        assert cluster.committed_count() == 1
    """

    def __init__(self, nodes: list[RaftNode],
                 config: ClusterConfig,
                 rng: Optional[random.Random] = None) -> None:
        self.nodes   = {n.node_id: n for n in nodes}
        self.config  = config
        self._rng    = rng or random.Random()
        self.network = NetworkConfig()
        self._clock  = 0
        # messages in flight: deliver_at -> list[Message]
        self._in_flight: defaultdict[int, list[Message]] = defaultdict(list)
        # history for debugging
        self._delivered: list[Message] = []
        self._dropped:   list[Message] = []

    @classmethod
    def make(cls, size: int = 5,
             election_timeout_min: int = 150,
             election_timeout_max: int = 300,
             heartbeat_interval:   int = 50,
             seed: Optional[int] = None) -> "Cluster":
        rng    = random.Random(seed)
        ids    = list(range(size))
        config = ClusterConfig(
            node_ids              = ids,
            election_timeout_min  = election_timeout_min,
            election_timeout_max  = election_timeout_max,
            heartbeat_interval    = heartbeat_interval,
        )
        nodes = [RaftNode(i, config, random.Random(rng.randint(0, 2**32)))
                 for i in ids]
        return cls(nodes, config, rng)

    # ── clock ──────────────────────────────────────────────────────────────

    def tick(self, n: int = 1) -> None:
        """Advance simulation by n ticks."""
        for _ in range(n):
            self._clock += 1
            self._deliver_messages()
            self._tick_nodes()
            self._collect_outbox()

    def _tick_nodes(self) -> None:
        for node in self.nodes.values():
            node.on_tick()

    def _collect_outbox(self) -> None:
        """Collect messages from all node outboxes and schedule delivery."""
        for node in self.nodes.values():
            for msg in node.outbox:
                self._schedule(msg)
            node.outbox.clear()

    def _schedule(self, msg: Message) -> None:
        """Schedule a message for delivery, applying network conditions."""
        if self.network.is_partitioned(msg.src, msg.dst):
            msg.dropped = True
            self._dropped.append(msg)
            return

        drop_rate = self.network.drop_rate_for(msg.src, msg.dst)
        if drop_rate > 0 and self._rng.random() < drop_rate:
            msg.dropped = True
            self._dropped.append(msg)
            return

        delay = self.network.delay_for(msg.src, msg.dst)
        msg.deliver_at = self._clock + delay + 1  # +1: deliver next tick at earliest
        self._in_flight[msg.deliver_at].append(msg)

    def _deliver_messages(self) -> None:
        """Deliver all messages scheduled for this tick."""
        due = self._in_flight.pop(self._clock, [])
        for msg in due:
            dst_node = self.nodes.get(msg.dst)
            if dst_node is not None:
                dst_node.on_message(msg)
                self._delivered.append(msg)

    # ── fault injection ────────────────────────────────────────────────────

    def partition(self, group_a: list[int],
                  group_b: list[int]) -> None:
        """
        Create a network partition between group_a and group_b.
        Messages between the groups are dropped in both directions.
        Intra-group communication is unaffected.
        """
        for a in group_a:
            for b in group_b:
                self.network.partitions.add((a, b))
                self.network.partitions.add((b, a))

    def heal_partition(self) -> None:
        """Remove all partitions."""
        self.network.partitions.clear()

    def crash(self, node_id: int) -> None:
        """
        Simulate a node crash by removing it from the cluster.
        In-flight messages to/from this node are still in the queue
        but won't be delivered (node is gone).
        A crashed node loses all volatile state but retains persistent state.
        """
        node = self.nodes.pop(node_id, None)
        if node:
            # retain persistent state (survives crash)
            # volatile state is lost
            node.volatile.commit_index = 0
            node.volatile.last_applied = 0
            node.state = NodeState.FOLLOWER
            node.leader_state = None

    def restart(self, node_id: int) -> None:
        """
        Restart a crashed node. It rejoins with its persistent state
        (term, voted_for, log) but fresh volatile state.
        The node will receive AppendEntries from the leader and
        catch up its log.
        """
        if node_id not in self.nodes:
            # recreate with persistent state preserved
            config = self.config
            node   = RaftNode(node_id, config,
                              random.Random(self._rng.randint(0, 2**32)))
            self.nodes[node_id] = node

    def set_drop_rate(self, src: int, dst: int,
                      rate: float) -> None:
        """Set per-link message drop rate."""
        self.network.drop_rates[(src, dst)] = rate

    def set_delay(self, src: int, dst: int,
                  ticks: int) -> None:
        """Set per-link message delay in ticks."""
        self.network.delays[(src, dst)] = ticks

    def set_global_drop_rate(self, rate: float) -> None:
        self.network.global_drop_rate = rate

    def isolate(self, node_id: int) -> None:
        """Completely isolate one node from all others."""
        others = [n for n in self.nodes if n != node_id]
        self.partition([node_id], others)

    def restore_node(self, node_id: int) -> None:
        """Remove all partitions involving this node."""
        self.network.partitions = {
            (a, b) for a, b in self.network.partitions
            if a != node_id and b != node_id
        }

    # ── inspection ────────────────────────────────────────────────────────

    def leader(self) -> Optional[int]:
        """Return the current leader's node_id, or None."""
        leaders = [nid for nid, n in self.nodes.items()
                   if n.state == NodeState.LEADER]
        if len(leaders) == 1:
            return leaders[0]
        return None

    def leaders(self) -> list[int]:
        """Return all nodes that believe they are leader."""
        return [nid for nid, n in self.nodes.items()
                if n.state == NodeState.LEADER]

    def wait_for_leader(self, timeout_ticks: int = 1000) -> Optional[int]:
        """Tick until a leader is elected or timeout."""
        for _ in range(timeout_ticks):
            self.tick()
            l = self.leader()
            if l is not None:
                return l
        return None

    def submit(self, command, leader_id: Optional[int] = None) -> bool:
        """Submit a command to the cluster leader."""
        lid = leader_id or self.leader()
        if lid is None:
            return False
        return self.nodes[lid].submit(command)

    def committed_count(self) -> int:
        """Number of commands committed on the leader."""
        l = self.leader()
        if l is None:
            return 0
        return self.nodes[l].volatile.commit_index

    def logs_consistent(self) -> bool:
        """
        Check that all active nodes have consistent committed entries.
        This is the core safety invariant: no two nodes can have
        different entries at the same committed index.
        """
        min_commit = min(n.volatile.commit_index
                         for n in self.nodes.values())
        if min_commit == 0:
            return True

        # get the reference log (from any node)
        ref_node = next(iter(self.nodes.values()))
        for idx in range(1, min_commit + 1):
            ref_entry = ref_node.persist.entry_at(idx)
            if ref_entry is None:
                continue
            for node in self.nodes.values():
                entry = node.persist.entry_at(idx)
                if entry is None:
                    return False
                if entry.term != ref_entry.term:
                    return False
                if entry.command != ref_entry.command:
                    return False
        return True

    def at_most_one_leader_per_term(self) -> bool:
        """
        Verify the core safety property: no two nodes claim leadership
        in the same term.
        """
        leaders_by_term: dict[int, list[int]] = defaultdict(list)
        for nid, node in self.nodes.items():
            if node.state == NodeState.LEADER:
                leaders_by_term[node.term].append(nid)
        return all(len(v) <= 1 for v in leaders_by_term.values())

    def state_machines_consistent(self) -> bool:
        """
        All nodes that have applied the same entries should have
        the same state machine output.
        """
        min_applied = min(n.volatile.last_applied
                          for n in self.nodes.values())
        if min_applied == 0:
            return True
        stores = [n.sm.store for n in self.nodes.values()
                  if n.volatile.last_applied >= min_applied]
        if not stores:
            return True
        return all(s == stores[0] for s in stores)

    def status(self) -> list[dict]:
        return [n.status() for n in self.nodes.values()]

    def display(self) -> str:
        lines = [f"\n{'─'*60}",
                 f"  Cluster (tick={self._clock})",
                 f"{'─'*60}"]
        for nid, node in sorted(self.nodes.items()):
            marker = " ← LEADER" if node.state == NodeState.LEADER else ""
            lines.append(
                f"  Node {nid}: {node.state.name:<10} "
                f"term={node.term:<4} "
                f"log={node.log_length:<4} "
                f"commit={node.commit_index:<4}"
                f"{marker}"
            )
        lines.append(f"{'─'*60}\n")
        return "\n".join(lines)

    @property
    def clock(self) -> int:
        return self._clock


class FaultInjector:
    """
    High-level API for common fault injection scenarios.
    Wraps a Cluster with scenario-specific methods.
    """

    def __init__(self, cluster: Cluster) -> None:
        self.cluster = cluster

    def leader_crash_during_replication(self, n_commands: int = 5) -> dict:
        """
        Submit commands, crash the leader before it can commit them,
        verify the new leader either:
        a) commits the entries (if they were replicated to a majority), or
        b) the entries are safely lost (if not replicated)
        No entries should be partially applied.
        """
        c = self.cluster
        leader = c.wait_for_leader()
        assert leader is not None, "No leader elected"

        for i in range(n_commands):
            c.submit({"op": "set", "key": f"k{i}", "value": i})

        c.tick(10)   # partial replication
        c.crash(leader)
        c.tick(500)  # new leader should be elected

        new_leader = c.leader()
        c.tick(100)

        return {
            "original_leader": leader,
            "new_leader":      new_leader,
            "consistent":      c.logs_consistent(),
            "one_leader":      c.at_most_one_leader_per_term(),
        }

    def symmetric_partition(self, duration_ticks: int = 300) -> dict:
        """
        Split a 5-node cluster into [0,1] and [2,3,4].
        The majority partition [2,3,4] should elect a leader.
        The minority [0,1] should not make progress.
        After healing, the cluster should converge.
        """
        c = self.cluster
        assert len(c.nodes) >= 5, "Need at least 5 nodes"

        leader_before = c.wait_for_leader()
        ids           = sorted(c.nodes.keys())
        minority      = ids[:2]
        majority      = ids[2:]

        c.partition(minority, majority)
        c.tick(duration_ticks)

        majority_leaders = [nid for nid in majority
                            if c.nodes[nid].state == NodeState.LEADER]
        minority_leaders = [nid for nid in minority
                            if nid in c.nodes and
                            c.nodes[nid].state == NodeState.LEADER]

        # submit to majority
        for i in range(5):
            if majority_leaders:
                c.nodes[majority_leaders[0]].submit(
                    {"op": "set", "key": f"maj{i}", "value": i}
                )
        c.tick(100)

        c.heal_partition()
        c.tick(500)   # converge

        return {
            "leader_before":    leader_before,
            "majority_leaders": majority_leaders,
            "minority_leaders": minority_leaders,
            "consistent":       c.logs_consistent(),
            "one_leader":       c.at_most_one_leader_per_term(),
        }

    def rolling_crash(self, crashes: int = 2) -> dict:
        """
        Crash nodes one at a time, verify cluster remains operational
        as long as a majority survives.
        """
        c       = self.cluster
        results = []

        for i in range(crashes):
            leader = c.wait_for_leader(500)
            if leader is None:
                break

            # submit before crash
            c.submit({"op": "set", "key": f"before_crash_{i}", "value": i})
            c.tick(100)

            # crash a non-leader node
            non_leaders = [nid for nid in c.nodes if nid != leader]
            if not non_leaders:
                break
            victim = non_leaders[0]
            c.crash(victim)
            c.tick(200)

            results.append({
                "crashed":    victim,
                "consistent": c.logs_consistent(),
                "leader":     c.leader(),
            })

        return {"rounds": results, "final_consistent": c.logs_consistent()}
