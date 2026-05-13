"""
raft — A from-scratch Raft consensus implementation.

Components:
    RaftNode    — single node implementing the full Raft protocol
    Cluster     — deterministic simulation of a multi-node cluster
    FaultInjector — high-level fault injection scenarios

Quick start:
    from raft import Cluster

    cluster = Cluster.make(size=5, seed=42)
    leader  = cluster.wait_for_leader()
    cluster.submit({"op": "set", "key": "x", "value": 42})
    cluster.tick(200)
    print(cluster.display())
    assert cluster.logs_consistent()
"""

from .types import (
    NodeState, MessageType, LogEntry,
    RequestVoteArgs, RequestVoteReply,
    AppendEntriesArgs, AppendEntriesReply,
    Message, PersistentState, VolatileState,
    LeaderVolatileState, ClusterConfig,
)
from .node import RaftNode, StateMachine
from .simulation import Cluster, NetworkConfig, FaultInjector

__all__ = [
    "NodeState", "MessageType", "LogEntry",
    "RequestVoteArgs", "RequestVoteReply",
    "AppendEntriesArgs", "AppendEntriesReply",
    "Message", "PersistentState", "VolatileState",
    "LeaderVolatileState", "ClusterConfig",
    "RaftNode", "StateMachine",
    "Cluster", "NetworkConfig", "FaultInjector",
]
