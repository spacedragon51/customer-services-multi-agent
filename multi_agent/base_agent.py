"""Base agent interface for multi-agent system."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum


class AgentRole(Enum):
    TIER1_FAQ = "tier1_faq"
    TIER2_TECHNICAL = "tier2_technical"
    TIER3_ESCALATION = "tier3_escalation"
    LLM_ASSISTANT = "llm_assistant"
    RL_AGENT = "rl_agent"


class AgentStatus(Enum):
    IDLE = "idle"
    PROCESSING = "processing"
    NEEDS_HELP = "needs_help"
    ESCALATED = "escalated"
    COMPLETED = "completed"


@dataclass
class AgentMessage:
    """Message between agents."""
    sender: str
    receiver: str
    message_type: str  # 'request', 'response', 'escalate', 'handoff'
    content: Dict[str, Any]
    priority: int = 1
    timestamp: float = field(default_factory=lambda: __import__('time').time())


@dataclass
class AgentCapability:
    """What an agent can do."""
    can_handle_difficulty: range = field(default_factory=lambda: range(1, 6))
    specialties: list = field(default_factory=list)
    max_wait_time: int = 60
    avg_response_time: float = 0.0


class BaseAgent(ABC):
    """Abstract base class for all agents."""
    
    def __init__(self, agent_id: str, role: AgentRole):
        self.agent_id = agent_id
        self.role = role
        self.status = AgentStatus.IDLE
        self.capabilities = AgentCapability()
        self.messages_sent = 0
        self.messages_received = 0
        self.total_reward = 0.0
        self.tickets_handled = 0
        
    @abstractmethod
    def decide(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Decide what action to take."""
        pass
    
    def can_handle(self, ticket_difficulty: int, ticket_type: str) -> bool:
        """Check if agent can handle this ticket."""
        return ticket_difficulty in self.capabilities.can_handle_difficulty
    
    def send_message(self, receiver: str, msg_type: str, content: Dict) -> AgentMessage:
        """Send message to another agent."""
        self.messages_sent += 1
        return AgentMessage(
            sender=self.agent_id,
            receiver=receiver,
            message_type=msg_type,
            content=content
        )
    
    def receive_message(self, message: AgentMessage):
        """Process received message."""
        self.messages_received += 1
        
    def update_reward(self, reward: float):
        """Update agent's cumulative reward."""
        self.total_reward += reward
        
    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics."""
        return {
            "agent_id": self.agent_id,
            "role": self.role.value,
            "status": self.status.value,
            "tickets_handled": self.tickets_handled,
            "total_reward": self.total_reward,
            "messages_sent": self.messages_sent,
            "messages_received": self.messages_received
        }