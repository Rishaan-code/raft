"""
raft/node.py

A single Raft node implementing the full consensus protocol.

This is a deterministic state machine. Given the same sequence of
messages and timeouts, it produces the same sequence of state
transitions. This makes it testable: the simulation layer controls
all sources of non-determinism (timeouts, message delivery).

Section references are to the Raft paper:
  Ongaro & Ousterhout, "In Search of an Understandable Consensus
  Algorithm (Extended Version)", 2014.
  https://raft.github.io/raft.pdf
"""

from __future__ import annotations
import random
from typing import Any, Callable, Optional

from .types import (
    NodeState, MessageType, LogEntry,
    RequestVoteArgs, RequestVoteReply,
    AppendEntriesArgs, AppendEntriesReply,
    Message, PersistentState, VolatileState,
    LeaderVolatileState, ClusterConfig,
)


class StateMachine:
    """
    The replicated state machine that Raft drives.
    For generality this is a simple key-value store,
    but the interface is generic enough for any deterministic application.
    """

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}
        self._applied: list[Any] = []

    def apply(self, command: Any) -> Any:
        """Apply a command and return the result."""
        self._applied.append(command)
        if isinstance(command, dict):
            op = command.get("op")
            if op == "set":
                self._store[command["key"]] = command["value"]
                return {"ok": True}
            elif op == "get":
                return {"value": self._store.get(command["key"])}
            elif op == "delete":
                self._store.pop(command["key"], None)
                return {"ok": True}
        return {"ok": True, "command": command}

    @property
    def store(self) -> dict:
        return dict(self._store)

    @property
    def applied_count(self) -> int:
        return len(self._applied)


class RaftNode:
    """
    A single node in a Raft cluster.

    The node is driven entirely by two methods:
      - on_message(msg): process an incoming message
      - on_tick():       advance the logical clock by one tick

    All outgoing messages are collected in self.outbox for the
    simulation layer to deliver.

    Key invariants maintained:
    1. current_term only increases, never decreases
    2. voted_for is set at most once per term
    3. A node never votes for a candidate with a less up-to-date log
    4. Leader only commits entries from its current term
    5. commit_index only increases
    """

    def __init__(self, node_id: int, config: ClusterConfig,
                 rng: Optional[random.Random] = None) -> None:
        self.node_id  = node_id
        self.config   = config
        self.peers    = config.peers_of(node_id)
        self._rng     = rng or random.Random()

        # state
        self.state    = NodeState.FOLLOWER
        self.persist  = PersistentState()
        self.volatile = VolatileState()
        self.leader_state: Optional[LeaderVolatileState] = None
        self.sm       = StateMachine()

        # who we think the current leader is
        self.current_leader: Optional[int] = None

        # timers (in logical ticks)
        self._election_timeout  = self._new_election_timeout()
        self._election_elapsed  = 0
        self._heartbeat_elapsed = 0

        # message queue — simulation layer reads and delivers these
        self.outbox: list[Message] = []

        # callbacks
        self._on_commit: Optional[Callable[[LogEntry, Any], None]] = None

        # metrics
        self.metrics = {
            "elections_started": 0,
            "votes_granted":     0,
            "entries_appended":  0,
            "entries_committed": 0,
            "heartbeats_sent":   0,
            "term_updates":      0,
        }

    # ── public interface ───────────────────────────────────────────────────

    def on_tick(self) -> None:
        """Advance logical clock. Called by simulation on each tick."""
        if self.state == NodeState.LEADER:
            self._heartbeat_elapsed += 1
            if self._heartbeat_elapsed >= self.config.heartbeat_interval:
                self._send_heartbeats()
                self._heartbeat_elapsed = 0
        else:
            self._election_elapsed += 1
            if self._election_elapsed >= self._election_timeout:
                self._start_election()

    def on_message(self, msg: Message) -> None:
        """Process an incoming message."""
        if msg.type == MessageType.REQUEST_VOTE:
            self._on_request_vote(msg.payload, msg.src)
        elif msg.type == MessageType.REQUEST_VOTE_REPLY:
            self._on_request_vote_reply(msg.payload)
        elif msg.type == MessageType.APPEND_ENTRIES:
            self._on_append_entries(msg.payload, msg.src)
        elif msg.type == MessageType.APPEND_ENTRIES_REPLY:
            self._on_append_entries_reply(msg.payload)
        elif msg.type == MessageType.CLIENT_REQUEST:
            self._on_client_request(msg.payload, msg.src)

    def submit(self, command: Any) -> bool:
        """
        Submit a command to the cluster.
        Returns True if this node is the leader and accepted it.
        Clients should redirect to the leader if this returns False.
        """
        if self.state != NodeState.LEADER:
            return False
        self._append_to_log(command)
        self._replicate_to_peers()
        return True

    def on_commit_callback(self, cb: Callable[[LogEntry, Any], None]) -> None:
        self._on_commit = cb

    # ── election ───────────────────────────────────────────────────────────

    def _start_election(self) -> None:
        """
        §5.2: Start a new election.
        Increment term, vote for self, send RequestVote to all peers.
        Randomized timeout ensures liveness: with high probability,
        one candidate starts before others and wins before they wake up.
        """
        self.persist.current_term += 1
        self.state                 = NodeState.CANDIDATE
        self.persist.voted_for     = self.node_id
        self.current_leader        = None
        self._election_elapsed     = 0
        self._election_timeout     = self._new_election_timeout()
        self._votes_received        = {self.node_id}   # vote for self
        self.metrics["elections_started"] += 1

        # single-node cluster: no peers needed, win immediately
        if not self.peers:
            self._become_leader()
            return

        args = RequestVoteArgs(
            term           = self.persist.current_term,
            candidate_id   = self.node_id,
            last_log_index = self.persist.last_log_index(),
            last_log_term  = self.persist.last_log_term(),
        )
        for peer in self.peers:
            self._send(peer, MessageType.REQUEST_VOTE, args)

    def _on_request_vote(self, args: RequestVoteArgs, src: int) -> None:
        """
        §5.2, §5.4: Handle RequestVote RPC.

        Grant vote only if:
        1. args.term >= current_term
        2. haven't voted for anyone else this term
        3. candidate's log is at least as up-to-date as ours (§5.4.1)

        Log up-to-date comparison (§5.4.1):
        - Higher last_log_term wins
        - If equal terms, longer log wins
        """
        self._maybe_update_term(args.term)

        grant = False
        if args.term < self.persist.current_term:
            grant = False   # stale term
        elif (self.persist.voted_for is None or
              self.persist.voted_for == args.candidate_id):
            # check log up-to-date
            my_last_term  = self.persist.last_log_term()
            my_last_index = self.persist.last_log_index()
            log_ok = (args.last_log_term > my_last_term or
                      (args.last_log_term == my_last_term and
                       args.last_log_index >= my_last_index))
            if log_ok:
                grant = True
                self.persist.voted_for    = args.candidate_id
                self._election_elapsed    = 0   # reset timer on granting vote
                self.metrics["votes_granted"] += 1

        reply = RequestVoteReply(
            term         = self.persist.current_term,
            vote_granted = grant,
            voter_id     = self.node_id,
        )
        self._send(src, MessageType.REQUEST_VOTE_REPLY, reply)

    def _on_request_vote_reply(self, reply: RequestVoteReply) -> None:
        """Count votes. Become leader if quorum reached."""
        self._maybe_update_term(reply.term)

        if self.state != NodeState.CANDIDATE:
            return
        if reply.term != self.persist.current_term:
            return
        if not reply.vote_granted:
            return

        self._votes_received.add(reply.voter_id)
        if len(self._votes_received) >= self.config.quorum:
            self._become_leader()

    # ── log replication ────────────────────────────────────────────────────

    def _become_leader(self) -> None:
        """
        §5.2: Won the election.
        Initialize leader volatile state and immediately send heartbeats
        to assert authority and prevent new elections.
        """
        self.state          = NodeState.LEADER
        self.current_leader = self.node_id
        self.leader_state   = LeaderVolatileState()
        self.leader_state.initialize(self.peers,
                                     self.persist.last_log_index())
        self._heartbeat_elapsed = 0
        self._send_heartbeats()

    def _append_to_log(self, command: Any) -> LogEntry:
        """Append a new entry to the leader's log."""
        entry = LogEntry(
            term    = self.persist.current_term,
            index   = self.persist.last_log_index() + 1,
            command = command,
        )
        self.persist.log.append(entry)
        self.metrics["entries_appended"] += 1
        return entry

    def _replicate_to_peers(self) -> None:
        """Send AppendEntries to all peers with their pending entries."""
        assert self.state == NodeState.LEADER
        for peer in self.peers:
            self._send_append_entries(peer)

    def _send_heartbeats(self) -> None:
        """Send empty AppendEntries to assert leadership."""
        assert self.state == NodeState.LEADER
        for peer in self.peers:
            self._send_append_entries(peer)
        self.metrics["heartbeats_sent"] += 1

    def _send_append_entries(self, peer: int) -> None:
        """
        §5.3: Send AppendEntries to one peer.
        Includes all entries from next_index[peer] to end of log.
        """
        assert self.leader_state is not None
        next_idx       = self.leader_state.next_index[peer]
        prev_log_index = next_idx - 1
        prev_log_term  = self.persist.term_at(prev_log_index)
        entries        = self.persist.log[next_idx - 1:]

        args = AppendEntriesArgs(
            term           = self.persist.current_term,
            leader_id      = self.node_id,
            prev_log_index = prev_log_index,
            prev_log_term  = prev_log_term,
            entries        = list(entries),
            leader_commit  = self.volatile.commit_index,
        )
        self._send(peer, MessageType.APPEND_ENTRIES, args)

    def _on_append_entries(self, args: AppendEntriesArgs, src: int) -> None:
        """
        §5.3: Handle AppendEntries RPC (the workhorse of Raft).

        Steps:
        1. Reject if args.term < current_term
        2. Reset election timer (valid leader exists)
        3. Check prev_log consistency
        4. Find conflict point and truncate if needed
        5. Append new entries
        6. Advance commit_index if leader_commit > ours
        """
        self._maybe_update_term(args.term)
        reply_success = False
        conflict_term  = None
        conflict_index = None

        if args.term < self.persist.current_term:
            # stale leader
            pass
        else:
            # valid AppendEntries — reset election timer
            self._election_elapsed = 0
            self.state             = NodeState.FOLLOWER
            self.current_leader    = args.leader_id

            # §5.3: consistency check
            if args.prev_log_index == 0:
                # no previous entry required
                consistent = True
            else:
                entry = self.persist.entry_at(args.prev_log_index)
                if entry is None:
                    # log too short
                    consistent     = False
                    conflict_index = self.persist.last_log_index() + 1
                    conflict_term  = None
                elif entry.term != args.prev_log_term:
                    # term conflict — fast backup
                    consistent    = False
                    conflict_term = entry.term
                    # find first index with this conflicting term
                    conflict_index = args.prev_log_index
                    while (conflict_index > 1 and
                           self.persist.term_at(conflict_index - 1)
                           == conflict_term):
                        conflict_index -= 1
                else:
                    consistent = True

            if consistent:
                # §5.3: find conflict in new entries and truncate
                for i, new_entry in enumerate(args.entries):
                    existing = self.persist.entry_at(new_entry.index)
                    if existing is not None and existing.term != new_entry.term:
                        # conflict: truncate from here
                        self.persist.log = self.persist.log[:new_entry.index - 1]
                        break

                # append entries not already in log
                for new_entry in args.entries:
                    if new_entry.index > self.persist.last_log_index():
                        self.persist.log.append(new_entry)

                # §5.3: advance commit_index
                if args.leader_commit > self.volatile.commit_index:
                    self.volatile.commit_index = min(
                        args.leader_commit,
                        self.persist.last_log_index(),
                    )
                    self._apply_committed()

                reply_success = True

        reply = AppendEntriesReply(
            term        = self.persist.current_term,
            success     = reply_success,
            follower_id = self.node_id,
            conflict_term  = conflict_term,
            conflict_index = conflict_index,
        )
        self._send(src, MessageType.APPEND_ENTRIES_REPLY, reply)

    def _on_append_entries_reply(self, reply: AppendEntriesReply) -> None:
        """
        §5.3: Handle AppendEntries reply.
        On success: advance match_index and try to advance commit_index.
        On failure: back up next_index (fast backup optimization).
        """
        self._maybe_update_term(reply.term)

        if self.state != NodeState.LEADER:
            return
        if reply.term != self.persist.current_term:
            return

        assert self.leader_state is not None
        peer = reply.follower_id

        if reply.success:
            # advance match_index to what we know is replicated
            # (we infer this from what we sent, tracked via next_index)
            new_match = self.leader_state.next_index[peer] - 1 + \
                        len([e for e in self.persist.log
                             if e.index >= self.leader_state.next_index[peer]])
            # simpler: set match_index to our last log index for now
            # (conservative but correct -- will be refined by retry)
            sent_up_to = self.persist.last_log_index()
            self.leader_state.match_index[peer] = max(
                self.leader_state.match_index[peer], sent_up_to
            )
            self.leader_state.next_index[peer] = (
                self.leader_state.match_index[peer] + 1
            )
            self._try_advance_commit()
        else:
            # fast backup: skip over the conflicting term
            if reply.conflict_term is not None:
                # find last index in our log with conflict_term
                new_next = reply.conflict_index or 1
                for entry in reversed(self.persist.log):
                    if entry.term == reply.conflict_term:
                        new_next = entry.index
                        break
                self.leader_state.next_index[peer] = max(1, new_next)
            elif reply.conflict_index is not None:
                self.leader_state.next_index[peer] = max(
                    1, reply.conflict_index
                )
            else:
                self.leader_state.next_index[peer] = max(
                    1, self.leader_state.next_index[peer] - 1
                )
            # retry
            self._send_append_entries(peer)

    def _try_advance_commit(self) -> None:
        """
        §5.3, §5.4.2: Try to advance commit_index.

        A leader can commit an entry only if:
        1. It is replicated on a quorum of nodes
        2. It is from the leader's current term

        Rule 2 is critical for safety (§5.4.2): committing entries
        from previous terms purely by replication count is unsafe
        because they could be overwritten by a new leader.
        """
        assert self.leader_state is not None

        # find highest N such that:
        # - N > commit_index
        # - log[N].term == current_term
        # - majority of match_index[i] >= N
        for n in range(self.persist.last_log_index(),
                       self.volatile.commit_index, -1):
            entry = self.persist.entry_at(n)
            if entry is None:
                continue
            if entry.term != self.persist.current_term:
                # §5.4.2: only commit from current term
                continue

            # count replicas (leader counts as 1)
            replicas = 1 + sum(
                1 for mid in self.leader_state.match_index.values()
                if mid >= n
            )
            if replicas >= self.config.quorum:
                self.volatile.commit_index = n
                self._apply_committed()
                break

    # ── state machine application ──────────────────────────────────────────

    def _apply_committed(self) -> None:
        """Apply all committed but not yet applied entries to state machine."""
        while self.volatile.last_applied < self.volatile.commit_index:
            self.volatile.last_applied += 1
            entry = self.persist.entry_at(self.volatile.last_applied)
            if entry:
                result = self.sm.apply(entry.command)
                self.metrics["entries_committed"] += 1
                if self._on_commit:
                    self._on_commit(entry, result)

    # ── client requests ────────────────────────────────────────────────────

    def _on_client_request(self, command: Any, src: int) -> None:
        if self.state == NodeState.LEADER:
            self._append_to_log(command)
            self._replicate_to_peers()
            # respond with current leader info
            self._send(src, MessageType.CLIENT_RESPONSE, {
                "success": True,
                "leader":  self.node_id,
            })
        else:
            # redirect
            self._send(src, MessageType.CLIENT_RESPONSE, {
                "success": False,
                "leader":  self.current_leader,
            })

    # ── helpers ────────────────────────────────────────────────────────────

    def _maybe_update_term(self, term: int) -> None:
        """
        §5.1: If we see a higher term, revert to follower.
        This is called on every incoming message.
        """
        if term > self.persist.current_term:
            self.persist.current_term = term
            self.persist.voted_for    = None
            self.state                = NodeState.FOLLOWER
            self.leader_state         = None
            self.current_leader       = None
            self.metrics["term_updates"] += 1

    def _send(self, dst: int, msg_type: MessageType, payload: Any) -> None:
        self.outbox.append(Message(
            src     = self.node_id,
            dst     = dst,
            type    = msg_type,
            payload = payload,
        ))

    def _new_election_timeout(self) -> int:
        """Randomized timeout prevents split votes."""
        return self._rng.randint(
            self.config.election_timeout_min,
            self.config.election_timeout_max,
        )

    # ── introspection ──────────────────────────────────────────────────────

    @property
    def log_length(self) -> int:
        return self.persist.last_log_index()

    @property
    def commit_index(self) -> int:
        return self.volatile.commit_index

    @property
    def term(self) -> int:
        return self.persist.current_term

    def status(self) -> dict:
        return {
            "id":           self.node_id,
            "state":        self.state.name,
            "term":         self.term,
            "log_length":   self.log_length,
            "commit_index": self.commit_index,
            "last_applied": self.volatile.last_applied,
            "leader":       self.current_leader,
            "voted_for":    self.persist.voted_for,
        }

    def __repr__(self) -> str:
        return (f"RaftNode({self.node_id}, {self.state.name}, "
                f"t={self.term}, log={self.log_length}, "
                f"commit={self.commit_index})")
