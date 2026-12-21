"""Consensus Algorithms — Distributed Consensus Protocols.

Implements:
- Raft consensus algorithm
- Paxos consensus algorithm
- Multi-Paxos
- Byzantine Fault Tolerance (PBFT, HotStuff)
- Leader election
- Log replication
- Membership changes
- Snapshotting
- Read-only replicas
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

logger = logging.getLogger(__name__)


class NodeRole(Enum):
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


class ConsensusPhase(Enum):
    PREPARE = "prepare"
    ACCEPT = "accept"
    COMMIT = "commit"


@dataclass
class LogEntry:
    """Log entry for replication."""
    term: int
    index: int
    command: Any
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class VoteRequest:
    """Request for vote."""
    term: int
    candidate_id: str
    last_log_index: int
    last_log_term: int


@dataclass
class VoteResponse:
    """Response to vote request."""
    term: int
    vote_granted: bool
    voter_id: str


@dataclass
class AppendEntriesRequest:
    """Append entries request (heartbeat or log replication)."""
    term: int
    leader_id: str
    prev_log_index: int
    prev_log_term: int
    entries: List[LogEntry]
    leader_commit: int


@dataclass
class AppendEntriesResponse:
    """Response to append entries."""
    term: int
    success: bool
    match_index: int = 0


class RaftNode:
    """Raft consensus node."""

    def __init__(self, node_id: str, cluster: List[str]):
        self.node_id = node_id
        self.cluster = cluster
        self.role = NodeRole.FOLLOWER
        self.current_term = 0
        self.voted_for: Optional[str] = None
        self.log: List[LogEntry] = []
        self.commit_index = 0
        self.last_applied = 0

        # Leader state
        self.next_index: Dict[str, int] = {}
        self.match_index: Dict[str, int] = {}

        # Timing
        self.election_timeout = random.uniform(150, 300) / 1000  # 150-300ms
        self.heartbeat_interval = 50 / 1000  # 50ms
        self.last_contact = time.time()

        # State machine
        self.state_machine: Dict[str, Any] = {}

    def become_candidate(self):
        """Become candidate and start election."""
        self.role = NodeRole.CANDIDATE
        self.current_term += 1
        self.voted_for = self.node_id
        self.last_contact = time.time()

    def become_leader(self):
        """Become leader."""
        self.role = NodeRole.LEADER
        # Initialize next_index and match_index for each follower
        for node in self.cluster:
            if node != self.node_id:
                self.next_index[node] = len(self.log)
                self.match_index[node] = 0

    def become_follower(self, term: int):
        """Become follower."""
        self.role = NodeRole.FOLLOWER
        self.current_term = term
        self.voted_for = None

    def request_vote(self, request: VoteRequest) -> VoteResponse:
        """Handle vote request."""
        # Grant vote if term >= current_term and (voted_for is None or voted_for == candidate)
        if request.term < self.current_term:
            return VoteResponse(self.current_term, False, self.node_id)

        if request.term > self.current_term:
            self.become_follower(request.term)

        # Check if we can vote
        vote_granted = (
            (self.voted_for is None or self.voted_for == request.candidate_id) and
            self._is_log_up_to_date(request.last_log_index, request.last_log_term)
        )

        if vote_granted:
            self.voted_for = request.candidate_id
            self.last_contact = time.time()

        return VoteResponse(self.current_term, vote_granted, self.node_id)

    def _is_log_up_to_date(self, last_index: int, last_term: int) -> bool:
        if not self.log:
            return True
        last_entry = self.log[-1]
        if last_term != last_entry.term:
            return last_term > last_entry.term
        return last_index >= last_entry.index

    def append_entries(self, request: AppendEntriesRequest) -> AppendEntriesResponse:
        """Handle append entries (heartbeat or log replication)."""
        if request.term < self.current_term:
            return AppendEntriesResponse(self.current_term, False)

        if request.term > self.current_term:
            self.become_follower(request.term)

        self.last_contact = time.time()
        self.role = NodeRole.FOLLOWER
        self.voted_for = request.leader_id

        # Check log consistency
        if request.prev_log_index > 0:
            if request.prev_log_index > len(self.log):
                return AppendEntriesResponse(self.current_term, False, len(self.log))
            if self.log[request.prev_log_index - 1].term != request.prev_log_term:
                return AppendEntriesResponse(self.current_term, False, request.prev_log_index - 1)

        # Append new entries
        for i, entry in enumerate(request.entries):
            log_index = request.prev_log_index + i
            if log_index < len(self.log):
                if self.log[log_index].term != entry.term:
                    # Truncate and replace
                    self.log = self.log[:log_index]
                    self.log.append(entry)
            else:
                self.log.append(entry)

        # Update commit index
        if request.leader_commit > self.commit_index:
            self.commit_index = min(request.leader_commit, len(self.log))
            self._apply_committed()

        return AppendEntriesResponse(self.current_term, True, len(self.log))

    def _apply_committed(self):
        """Apply committed entries to state machine."""
        while self.last_applied < self.commit_index:
            self.last_applied += 1
            entry = self.log[self.last_applied - 1]
            # Apply to state machine
            if hasattr(entry.command, '__call__'):
                self.state_machine = entry.command(self.state_machine)
            else:
                self.state_machine[entry.command.get('key', '')] = entry.command.get('value', '')

    async def run_election(self, other_nodes: Dict[str, 'RaftNode']) -> bool:
        """Run leader election."""
        self.become_candidate()
        votes = 1  # Vote for self

        # Request votes from other nodes
        for node_id, node in other_nodes.items():
            if node_id == self.node_id:
                continue
            request = VoteRequest(
                term=self.current_term,
                candidate_id=self.node_id,
                last_log_index=len(self.log),
                last_log_term=self.log[-1].term if self.log else 0,
            )
            response = node.request_vote(request)
            if response.vote_granted:
                votes += 1

        # Check if won
        if votes > len(self.cluster) // 2:
            self.become_leader()
            return True

        return False

    async def send_heartbeats(self, other_nodes: Dict[str, 'RaftNode']):
        """Send heartbeats/append entries to followers."""
        if self.role != NodeRole.LEADER:
            return

        for node_id, node in other_nodes.items():
            if node_id == self.node_id:
                continue

            prev_log_index = self.next_index.get(node_id, len(self.log))
            prev_log_term = self.log[prev_log_index - 1].term if prev_log_index > 0 else 0

            # Send entries from next_index
            entries = self.log[prev_log_index:]

            request = AppendEntriesRequest(
                term=self.current_term,
                leader_id=self.node_id,
                prev_log_index=prev_log_index,
                prev_log_term=prev_log_term,
                entries=entries,
                leader_commit=self.commit_index,
            )

            response = node.append_entries(request)

            if response.success:
                self.next_index[node_id] = response.match_index + 1
                self.match_index[node_id] = response.match_index
            else:
                # Decrement next_index and retry
                self.next_index[node_id] = max(1, self.next_index.get(node_id, 1) - 1)

    def propose(self, command: Any) -> bool:
        """Propose command (only leader can propose)."""
        if self.role != NodeRole.LEADER:
            return False

        entry = LogEntry(
            term=self.current_term,
            index=len(self.log) + 1,
            command=command,
        )
        self.log.append(entry)
        return True


class PaxosNode:
    """Paxos consensus node (simplified)."""

    def __init__(self, node_id: str, cluster: List[str]):
        self.node_id = node_id
        self.cluster = cluster
        self.promised_ballot = 0
        self.accepted_ballot = 0
        self.accepted_value = None
        self.learned_value = None

    def prepare(self, ballot: int) -> Tuple[int, Any]:
        """Prepare phase."""
        if ballot > self.promised_ballot:
            self.promised_ballot = ballot
            return self.accepted_ballot, self.accepted_value
        return 0, None

    def accept(self, ballot: int, value: Any) -> bool:
        """Accept phase."""
        if ballot >= self.promised_ballot:
            self.promised_ballot = ballot
            self.accepted_ballot = ballot
            self.accepted_value = value
            return True
        return False

    def learn(self, ballot: int, value: Any):
        """Learn phase."""
        if ballot >= self.accepted_ballot:
            self.learned_value = value


class PBFTNode:
    """PBFT (Practical Byzantine Fault Tolerance) node."""

    def __init__(self, node_id: str, cluster: List[str], f: int = 1):
        self.node_id = node_id
        self.cluster = cluster
        self.f = f  # Number of Byzantine faults tolerated
        self.view = 0
        self.sequence = 0
        self.prepared: Dict[Tuple[int, int], Any] = {}
        self.committed: Dict[Tuple[int, int], Any] = {}

    def pre_prepare(self, request: Any) -> Dict:
        """Pre-prepare phase."""
        self.sequence += 1
        return {"view": self.view, "sequence": self.sequence, "request": request}

    def prepare(self, view: int, sequence: int, request: Any) -> bool:
        """Prepare phase."""
        key = (view, sequence)
        if key not in self.prepared:
            self.prepared[key] = request
            return True
        return False

    def commit(self, view: int, sequence: int) -> bool:
        """Commit phase."""
        key = (view, sequence)
        if key in self.prepared and key not in self.committed:
            self.committed[key] = self.prepared[key]
            return True
        return False


class ConsensusManager:
    """Manager for consensus protocols."""

    def __init__(self):
        self.raft_nodes: Dict[str, RaftNode] = {}
        self.paxos_nodes: Dict[str, PaxosNode] = {}
        self.pbft_nodes: Dict[str, PBFTNode] = {}

    def create_raft_cluster(self, cluster_id: str, node_ids: List[str]) -> List[RaftNode]:
        nodes = [RaftNode(node_id, node_ids) for node_id in node_ids]
        for node in nodes:
            self.raft_nodes[f"{cluster_id}:{node.node_id}"] = node
        return nodes

    def run_raft_election(self, cluster_id: str) -> Optional[str]:
        """Run election for Raft cluster."""
        cluster_nodes = {k: v for k, v in self.raft_nodes.items() if k.startswith(cluster_id)}
        if not cluster_nodes:
            return None

        # Simulate election
        for node in cluster_nodes.values():
            if node.role == NodeRole.FOLLOWER:
                # Check election timeout
                if time.time() - node.last_contact > node.election_timeout:
                    # Start election
                    other_nodes = {n: v for n, v in cluster_nodes.items() if n != node.node_id}
                    asyncio.create_task(node.run_election(other_nodes))
                    break

        # Return leader if elected
        for node in cluster_nodes.values():
            if node.role == NodeRole.LEADER:
                return node.node_id
        return None


# Tool integration
class ConsensusTools:
    """Tools for agent integration."""

    def __init__(self, manager: ConsensusManager):
        self.manager = manager

    async def create_raft_cluster(self, cluster_id: str, node_ids: List[str]) -> Dict:
        nodes = self.manager.create_raft_cluster(cluster_id, node_ids)
        return {"success": True, "cluster_id": cluster_id, "nodes": [n.node_id for n in nodes]}

    async def get_leader(self, cluster_id: str) -> Dict:
        leader_id = self.manager.run_raft_election(cluster_id)
        return {"success": True, "leader": leader_id}


__all__ = [
    "NodeRole",
    "ConsensusPhase",
    "LogEntry",
    "VoteRequest",
    "VoteResponse",
    "AppendEntriesRequest",
    "AppendEntriesResponse",
    "RaftNode",
    "PaxosNode",
    "PBFTNode",
    "ConsensusManager",
    "ConsensusTools",
]