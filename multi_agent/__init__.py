"""Multi-agent system for customer service.

This package provides a complete multi-agent framework with:
- Specialized agents (Tier1, Tier2, LLM)
- Agent coordination and handoff protocols
- Performance tracking and metrics
"""

from multi_agent.base_agent import BaseAgent, AgentRole, AgentStatus, AgentMessage
from multi_agent.coordinator import MultiAgentCoordinator, HandoffRecord
from multi_agent.agents import tier1_agent, tier2_agent, llm_agent

__all__ = [
    # Base classes
    "BaseAgent",
    "AgentRole",
    "AgentStatus", 
    "AgentMessage",
    
    # Coordinator
    "MultiAgentCoordinator",
    "HandoffRecord",
    
    # Agents
    "tier1_agent",
    "tier2_agent",
    "llm_agent",
]

__version__ = "2.0.0"
__author__ = "Your Name"
__description__ = "Multi-agent customer service system for Meta Hackathon"