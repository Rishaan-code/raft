"""
raft/types.py

Core types for the Raft consensus implementation.

Raft guarantees two properties:
  Safety:   at most one leader per term, committed entries never lost
  Liveness: the system makes progress as long as a majority of nodes are up

All state is explicitly modeled here. Nothing is hidden in implicit mutable
globals -- every piece of Raft state has a named field with a clear invariant.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Optional


class NodeState(Enum):
    FOLLOWER  = auto()
    CANDIDATE = auto()
    LEADER    = auto()


class MessageType(Enum):
    # core Raft RPCs
    REQUEST_VOTE         = auto()
    REQUEST_VOTE_REPLY   = auto()
    APPEND_ENTRIES       = auto()
    APPEND_ENTRIES_REPLY = auto()
    # client interaction
    CLIENT_REQUEST       = auto()
    CLIENT_RESPONSE      = auto()
    # internal
    TICK                 = auto()   # logical clock tick
    TIMEOUT              = auto()   # election or heartbeat timeout fired


@dataclass
class LogEntry:
    """
    A single entry in the replicated log.
    term: the leader's term when this entry was created
    index: 1-based position in the log (Raft convention)
    command: the state machine command (any serializable value)
    """
    term:    int
    index:   int
    command: Any

    def __repr__(self) -> str:
        return f"LogEntry(t={self.term}, i={self.index}, cmd={self.command!r})"


@dataclass
class RequestVoteArgs:
    term:           int    # candidate's current term
    candidate_id:   int    # candidate requesting vote
    last_log_index: int    # index of candidate's last log entry
    last_log_term:  int    # term of candidate's last log entry


@dataclass
class RequestVoteReply:
    term:         int    # current term, so candidate can update itself
    vote_granted: bool
    voter_id:     int    # for debugging


@dataclass
class AppendEntriesArgs:
    term:          int              # leader's term
    leader_id:     int
    prev_log_index: int             # index of entry just before new ones
    prev_log_term:  int             # term of prev_log_index entry
    entries:       list[LogEntry]   # empty for heartbeat
    leader_commit: int              # leader's commit index


@dataclass
class AppendEntriesReply:
    term:        int    # current term so leader can update itself
    success:     bool
    follower_id: int
    # optimization: fast log backup
    # if success=False, follower sends back the conflict info so the
    # leader can skip entries rather than decrementing nextIndex one by one
    conflict_term:  Optional[int] = None
    conflict_index: Optional[int] = None


@dataclass
class Message:
    """
    A message in flight between two nodes.
    The simulation layer can delay, drop, or reorder these.
    """
    src:     int
    dst:     int
    type:    MessageType
    payload: Any
    # simulation metadata
    deliver_at: int = 0   # logical tick to deliver (0 = immediate)
    dropped:    bool = False

    def __repr__(self) -> str:
        return (f"Message({self.src}->{self.dst} "
                f"{self.type.name} @t={self.deliver_at})")


@dataclass
class PersistentState:
    """
    State that must be written to stable storage before responding to RPCs.
    Raft's correctness depends on these surviving crashes.
    """
    current_term: int = 0
    voted_for:    Optional[int] = None
    log:          list[LogEntry] = field(default_factory=list)

    def last_log_index(self) -> int:
        return len(self.log)

    def last_log_term(self) -> int:
        return self.log[-1].term if self.log else 0

    def entry_at(self, index: int) -> Optional[LogEntry]:
        """1-based index lookup."""
        if index < 1 or index > len(self.log):
            return None
        return self.log[index - 1]

    def term_at(self, index: int) -> int:
        entry = self.entry_at(index)
        return entry.term if entry else 0


@dataclass
class VolatileState:
    """
    State that can be reconstructed after a crash.
    commit_index and last_applied are re-derived from the log on recovery.
    """
    commit_index: int = 0   # highest log index known to be committed
    last_applied: int = 0   # highest log index applied to state machine


@dataclass
class LeaderVolatileState:
    """
    State only valid while this node is leader.
    Reinitialized on every election win.

    next_index[i]:  next log index to send to server i
    match_index[i]: highest log index known to be replicated on server i
    """
    next_index:  dict[int, int] = field(default_factory=dict)
    match_index: dict[int, int] = field(default_factory=dict)

    def initialize(self, peers: list[int], last_log_index: int) -> None:
        for peer in peers:
            self.next_index[peer]  = last_log_index + 1
            self.match_index[peer] = 0


@dataclass
class ClusterConfig:
    """
    Static cluster configuration.
    In production Raft this would support joint consensus for membership changes.
    Here we use a fixed configuration.
    """
    node_ids:              list[int]
    election_timeout_min:  int = 150    # ticks
    election_timeout_max:  int = 300    # ticks
    heartbeat_interval:    int = 50     # ticks

    @property
    def size(self) -> int:
        return len(self.node_ids)

    @property
    def quorum(self) -> int:
        return self.size // 2 + 1

    def peers_of(self, node_id: int) -> list[int]:
        return [n for n in self.node_ids if n != node_id]
