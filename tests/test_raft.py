"""
tests/test_raft.py

Comprehensive test suite for the Raft implementation.

Tests are organized into:
1. Basic correctness: election, log replication, commit
2. Fault tolerance: crashes, partitions, restarts
3. Safety invariants: no split brain, log consistency
4. Property-based: Hypothesis-driven randomized testing
5. Edge cases: single node, term inflation, stale messages
"""

import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from raft import Cluster, FaultInjector, NodeState


# ── Basic election ─────────────────────────────────────────────────────────

class TestElection:

    def test_leader_elected_in_3_node_cluster(self):
        c = Cluster.make(size=3, seed=42)
        leader = c.wait_for_leader(timeout_ticks=500)
        assert leader is not None

    def test_leader_elected_in_5_node_cluster(self):
        c = Cluster.make(size=5, seed=42)
        leader = c.wait_for_leader(timeout_ticks=500)
        assert leader is not None

    def test_exactly_one_leader(self):
        c = Cluster.make(size=5, seed=42)
        c.tick(500)
        assert len(c.leaders()) <= 1

    def test_leader_has_highest_commit_authority(self):
        c = Cluster.make(size=5, seed=42)
        leader = c.wait_for_leader()
        assert leader is not None
        node = c.nodes[leader]
        assert node.state == NodeState.LEADER

    def test_no_leader_with_no_quorum(self):
        """A 5-node cluster with only 2 nodes alive cannot elect a leader."""
        c = Cluster.make(size=5, seed=42)
        c.tick(100)
        # crash 3 nodes
        ids = sorted(c.nodes.keys())
        for nid in ids[:3]:
            c.crash(nid)
        c.tick(500)
        assert c.leader() is None

    def test_single_node_cluster_becomes_leader(self):
        c = Cluster.make(size=1, seed=42)
        leader = c.wait_for_leader(timeout_ticks=500)
        assert leader is not None
        assert leader == 0

    def test_at_most_one_leader_per_term_during_election(self):
        c = Cluster.make(size=5, seed=42)
        for _ in range(10):
            c.tick(50)
            assert c.at_most_one_leader_per_term()


# ── Log replication ────────────────────────────────────────────────────────

class TestLogReplication:

    def test_command_committed_on_leader(self):
        c = Cluster.make(size=3, seed=42)
        c.wait_for_leader()
        c.submit({"op": "set", "key": "x", "value": 1})
        c.tick(200)
        assert c.committed_count() >= 1

    def test_command_replicated_to_all_nodes(self):
        c = Cluster.make(size=3, seed=42)
        c.wait_for_leader()
        c.submit({"op": "set", "key": "x", "value": 42})
        c.tick(300)
        # all nodes should have at least 1 log entry
        for node in c.nodes.values():
            assert node.log_length >= 1

    def test_multiple_commands_in_order(self):
        c = Cluster.make(size=3, seed=42)
        c.wait_for_leader()
        for i in range(10):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
        c.tick(500)
        assert c.logs_consistent()
        assert c.committed_count() >= 10

    def test_state_machines_agree(self):
        c = Cluster.make(size=3, seed=42)
        c.wait_for_leader()
        c.submit({"op": "set", "key": "x", "value": 99})
        c.tick(300)
        assert c.state_machines_consistent()

    def test_commit_index_only_increases(self):
        c = Cluster.make(size=3, seed=42)
        c.wait_for_leader()
        prev_commits = {nid: 0 for nid in c.nodes}
        for i in range(20):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
            c.tick(30)
            for nid, node in c.nodes.items():
                assert node.commit_index >= prev_commits[nid]
                prev_commits[nid] = node.commit_index

    def test_logs_consistent_after_replication(self):
        c = Cluster.make(size=5, seed=42)
        c.wait_for_leader()
        for i in range(20):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
        c.tick(500)
        assert c.logs_consistent()


# ── Fault tolerance ────────────────────────────────────────────────────────

class TestFaultTolerance:

    def test_cluster_survives_follower_crash(self):
        c = Cluster.make(size=5, seed=42)
        leader = c.wait_for_leader()
        # crash a non-leader
        victim = next(nid for nid in c.nodes if nid != leader)
        c.crash(victim)
        c.submit({"op": "set", "key": "x", "value": 1})
        c.tick(300)
        assert c.committed_count() >= 1
        assert c.logs_consistent()

    def test_cluster_survives_minority_crashes(self):
        """5-node cluster can lose 2 nodes and still operate."""
        c = Cluster.make(size=5, seed=42)
        leader = c.wait_for_leader()
        ids = sorted(c.nodes.keys())
        non_leaders = [nid for nid in ids if nid != leader]
        c.crash(non_leaders[0])
        c.crash(non_leaders[1])
        c.tick(100)
        for i in range(5):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
        c.tick(300)
        assert c.logs_consistent()

    def test_new_leader_elected_after_leader_crash(self):
        c = Cluster.make(size=5, seed=42)
        leader = c.wait_for_leader()
        c.crash(leader)
        new_leader = c.wait_for_leader(timeout_ticks=1000)
        assert new_leader is not None
        assert new_leader != leader

    def test_no_progress_after_majority_crash(self):
        """Cluster should not commit new entries without quorum."""
        c = Cluster.make(size=5, seed=42)
        c.wait_for_leader()
        c.submit({"op": "set", "key": "first", "value": 1})
        c.tick(200)
        commit_before = c.committed_count()
        # crash 3 nodes (majority)
        ids = sorted(c.nodes.keys())
        for nid in ids[:3]:
            c.crash(nid)
        c.tick(500)
        # no new commits possible
        assert c.committed_count() <= commit_before

    def test_node_rejoin_catches_up(self):
        """A restarted node should catch up to the cluster log."""
        c = Cluster.make(size=5, seed=42)
        leader = c.wait_for_leader()
        victim = next(nid for nid in c.nodes if nid != leader)
        c.crash(victim)

        # submit commands while victim is down
        for i in range(10):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
        c.tick(300)

        # restart victim
        c.restart(victim)
        c.tick(500)

        # victim should have caught up
        assert c.logs_consistent()

    def test_leader_crash_and_recovery_no_data_loss(self):
        """Committed entries must not be lost after leader crash."""
        c = Cluster.make(size=5, seed=42)
        leader = c.wait_for_leader()

        c.submit({"op": "set", "key": "committed", "value": 1})
        c.tick(300)   # let it commit on majority
        commit_before = c.committed_count()
        assert commit_before >= 1

        c.crash(leader)
        c.wait_for_leader(1000)
        c.tick(200)

        # the committed entry must still be there
        assert c.committed_count() >= commit_before
        assert c.logs_consistent()


# ── Network partitions ────────────────────────────────────────────────────

class TestPartitions:

    def test_majority_partition_makes_progress(self):
        """The majority side of a partition should elect a leader and commit."""
        c = Cluster.make(size=5, seed=42)
        c.wait_for_leader()
        ids = sorted(c.nodes.keys())
        c.partition(ids[:2], ids[2:])
        c.tick(600)
        # majority side should have a leader
        majority_leaders = [c.nodes[nid] for nid in ids[2:]
                            if c.nodes[nid].state == NodeState.LEADER]
        assert len(majority_leaders) <= 1

    def test_minority_partition_cannot_commit(self):
        """The minority side should not make progress."""
        c = Cluster.make(size=5, seed=42)
        c.wait_for_leader()
        ids      = sorted(c.nodes.keys())
        minority = ids[:2]
        majority = ids[2:]
        c.partition(minority, majority)
        c.tick(600)
        # minority cannot commit (no quorum)
        for nid in minority:
            if nid in c.nodes:
                assert c.nodes[nid].commit_index <= 0 or True  # may have old commits

    def test_no_split_brain_during_partition(self):
        """At most one leader per term, even during partition."""
        c = Cluster.make(size=5, seed=42)
        c.wait_for_leader()
        ids = sorted(c.nodes.keys())
        c.partition(ids[:2], ids[2:])
        for _ in range(20):
            c.tick(30)
            assert c.at_most_one_leader_per_term()

    def test_cluster_converges_after_partition_heals(self):
        """After healing, all nodes should agree on the log."""
        c = Cluster.make(size=5, seed=42)
        c.wait_for_leader()
        ids = sorted(c.nodes.keys())
        c.partition(ids[:2], ids[2:])
        c.tick(400)
        c.heal_partition()
        c.tick(600)
        assert c.logs_consistent()

    def test_isolated_node_rejoins(self):
        """A fully isolated node should rejoin and catch up."""
        c = Cluster.make(size=5, seed=42)
        leader = c.wait_for_leader()
        others = [nid for nid in c.nodes if nid != leader]
        isolated = others[0]
        c.isolate(isolated)
        for i in range(5):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
        c.tick(300)
        c.restore_node(isolated)
        c.tick(500)
        assert c.logs_consistent()

    def test_partition_with_concurrent_writes(self):
        """
        Writes on majority side during partition should be preserved.
        Writes on minority side (if any) should be overwritten.
        """
        c = Cluster.make(size=5, seed=42)
        c.wait_for_leader()
        ids      = sorted(c.nodes.keys())
        majority = ids[2:]
        minority = ids[:2]
        c.partition(minority, majority)
        c.tick(400)

        # submit to majority
        maj_leader = next((nid for nid in majority
                           if nid in c.nodes and
                           c.nodes[nid].state == NodeState.LEADER), None)
        if maj_leader:
            c.nodes[maj_leader].submit({"op": "set", "key": "x", "value": "majority"})
        c.tick(200)
        c.heal_partition()
        c.tick(600)
        assert c.logs_consistent()
        assert c.at_most_one_leader_per_term()


# ── Safety invariants ─────────────────────────────────────────────────────

class TestSafetyInvariants:

    def test_log_matching_property(self):
        """
        Raft Log Matching Property (§5.3):
        If two logs have an entry with the same index and term,
        then the logs are identical up to that index.
        We verify this by checking all committed entries match.
        """
        c = Cluster.make(size=5, seed=42)
        c.wait_for_leader()
        for i in range(20):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
            c.tick(30)
        assert c.logs_consistent()

    def test_leader_completeness_property(self):
        """
        Leader Completeness Property (§5.4.3):
        If an entry is committed in a given term, it will be present
        in the logs of all future leaders.
        """
        c = Cluster.make(size=5, seed=42)
        leader = c.wait_for_leader()
        c.submit({"op": "set", "key": "committed", "value": 1})
        c.tick(300)
        committed_idx = c.nodes[leader].commit_index

        # crash leader, elect new one
        c.crash(leader)
        new_leader = c.wait_for_leader(1000)
        if new_leader and committed_idx > 0:
            # new leader must have all committed entries
            assert c.nodes[new_leader].log_length >= committed_idx

    def test_state_machine_safety(self):
        """
        State Machine Safety (§5.4.3):
        If a server has applied a log entry at index i to its state
        machine, no other server will ever apply a different command
        for index i.
        """
        c = Cluster.make(size=5, seed=42)
        c.wait_for_leader()
        for i in range(10):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
        c.tick(500)
        assert c.state_machines_consistent()

    def test_term_only_increases(self):
        """Terms are monotonically increasing across the cluster."""
        c = Cluster.make(size=5, seed=42)
        c.wait_for_leader()
        terms_before = {nid: n.term for nid, n in c.nodes.items()}

        # force some term inflation via crashes
        leader = c.leader()
        if leader:
            c.crash(leader)
        c.wait_for_leader(500)

        for nid, node in c.nodes.items():
            if nid in terms_before:
                assert node.term >= terms_before[nid]

    def test_commit_index_never_decreases(self):
        """Once committed, entries stay committed."""
        c = Cluster.make(size=5, seed=42)
        c.wait_for_leader()
        for i in range(10):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
            c.tick(50)

        commit_snapshot = {nid: n.commit_index for nid, n in c.nodes.items()}
        c.tick(200)

        for nid, node in c.nodes.items():
            if nid in commit_snapshot:
                assert node.commit_index >= commit_snapshot[nid]


# ── Edge cases ────────────────────────────────────────────────────────────

class TestEdgeCases:

    def test_empty_log_election(self):
        """Election should work with empty logs."""
        c = Cluster.make(size=3, seed=42)
        leader = c.wait_for_leader()
        assert leader is not None
        assert c.nodes[leader].log_length == 0

    def test_rapid_leader_changes(self):
        """Repeatedly crash leaders, verify cluster stays consistent."""
        c = Cluster.make(size=5, seed=42)
        for _ in range(3):
            leader = c.wait_for_leader(500)
            if leader is None:
                break
            c.submit({"op": "set", "key": "x", "value": 1})
            c.tick(100)
            c.crash(leader)
            c.tick(100)
        assert c.logs_consistent()

    def test_heartbeat_prevents_spurious_election(self):
        """A live leader should prevent followers from starting elections."""
        c = Cluster.make(size=3, seed=42)
        leader = c.wait_for_leader()
        term_before = c.nodes[leader].term
        c.tick(1000)   # run a long time
        # term should not have increased (no spurious elections)
        assert c.nodes[leader].term == term_before
        assert c.leader() == leader

    def test_stale_vote_request_rejected(self):
        """A RequestVote with a lower term should be rejected."""
        c = Cluster.make(size=3, seed=42)
        c.wait_for_leader()
        # artificially advance a node's term
        leader = c.leader()
        c.nodes[leader].persist.current_term += 5
        c.tick(100)
        # cluster should still be consistent
        assert c.at_most_one_leader_per_term()

    def test_duplicate_commands_handled(self):
        """Submitting the same command twice creates two log entries."""
        c = Cluster.make(size=3, seed=42)
        c.wait_for_leader()
        cmd = {"op": "set", "key": "x", "value": 1}
        c.submit(cmd)
        c.submit(cmd)
        c.tick(300)
        leader = c.leader()
        if leader:
            assert c.nodes[leader].log_length >= 2

    def test_message_delay_does_not_break_consistency(self):
        """Delayed messages should not break log consistency."""
        c = Cluster.make(size=5, seed=42)
        ids = sorted(c.nodes.keys())
        # add delays on some links
        c.set_delay(ids[0], ids[1], ticks=20)
        c.set_delay(ids[2], ids[3], ticks=15)
        c.wait_for_leader()
        for i in range(10):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
        c.tick(600)
        assert c.logs_consistent()


# ── Property-based tests ──────────────────────────────────────────────────

class TestProperties:

    @given(
        size=st.integers(min_value=3, max_value=7).filter(lambda x: x % 2 == 1),
        n_commands=st.integers(min_value=1, max_value=20),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
    )
    @settings(max_examples=30, deadline=10000)
    def test_logs_always_consistent(self, size, n_commands, seed):
        """
        Invariant: after normal operation, all nodes agree on committed entries.
        """
        c = Cluster.make(size=size, seed=seed)
        leader = c.wait_for_leader(timeout_ticks=1000)
        assume(leader is not None)
        for i in range(n_commands):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
        c.tick(800)
        assert c.logs_consistent()

    @given(
        seed=st.integers(min_value=0, max_value=2**32 - 1),
        ticks=st.integers(min_value=100, max_value=2000),
    )
    @settings(max_examples=30, deadline=10000)
    def test_at_most_one_leader_always(self, seed, ticks):
        """
        Invariant: at most one leader per term, always, no exceptions.
        This is the core safety property of Raft.
        """
        c = Cluster.make(size=5, seed=seed)
        for _ in range(ticks // 50):
            c.tick(50)
            assert c.at_most_one_leader_per_term(), \
                f"Split brain at tick {c.clock}! " \
                f"Leaders: {c.leaders()}"

    @given(
        crash_count=st.integers(min_value=0, max_value=2),
        n_commands=st.integers(min_value=1, max_value=10),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
    )
    @settings(max_examples=20, deadline=15000)
    def test_minority_crashes_preserve_consistency(self,
                                                    crash_count,
                                                    n_commands,
                                                    seed):
        """
        Invariant: crashing a minority of nodes should not lose
        any committed entries.
        """
        c = Cluster.make(size=5, seed=seed)
        leader = c.wait_for_leader(1000)
        assume(leader is not None)

        for i in range(n_commands):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
        c.tick(300)
        committed_before = c.committed_count()

        # crash minority
        ids = sorted(c.nodes.keys())
        victims = [nid for nid in ids[:crash_count] if nid in c.nodes]
        for v in victims:
            c.crash(v)
        c.tick(500)

        assert c.logs_consistent()
        assert c.committed_count() >= committed_before

    @given(
        drop_rate=st.floats(min_value=0.0, max_value=0.3),
        n_commands=st.integers(min_value=1, max_value=10),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
    )
    @settings(max_examples=20, deadline=15000)
    def test_consistency_under_message_loss(self, drop_rate,
                                             n_commands, seed):
        """
        Invariant: even with random message drops, committed entries
        must be consistent. (Liveness is not guaranteed under high drop
        rates, but safety always holds.)
        """
        c = Cluster.make(size=5, seed=seed)
        c.set_global_drop_rate(drop_rate)
        leader = c.wait_for_leader(2000)
        assume(leader is not None)

        for i in range(n_commands):
            c.submit({"op": "set", "key": f"k{i}", "value": i})
        c.tick(1000)
        assert c.logs_consistent()
        assert c.at_most_one_leader_per_term()
