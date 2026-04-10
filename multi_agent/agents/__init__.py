"""Specialized agents for customer service.

Available agents:
- Tier1Agent: Handles simple FAQ queries (difficulty 1-2)
- Tier2Agent: Handles technical and medium queries (difficulty 2-4)
- LLMAgent: GPT-4 powered assistant for complex queries (difficulty 1-5)
"""

from multi_agent.agents.tier1_agent import Tier1Agent
from multi_agent.agents.tier2_agent import Tier2Agent
from multi_agent.agents.llm_agent import LLMAgent

__all__ = [
    "Tier1Agent",
    "Tier2Agent",
    "LLMAgent",
]

# Agent capabilities mapping
AGENT_CAPABILITIES = {
    "tier1": {
        "name": "Tier 1 - FAQ Specialist",
        "difficulty_range": (1, 2),
        "specialties": ["faq", "password", "hours", "returns"],
        "avg_response_time": 1.5
    },
    "tier2": {
        "name": "Tier 2 - Technical Specialist",
        "difficulty_range": (2, 4),
        "specialties": ["technical", "billing", "order", "account"],
        "avg_response_time": 3.0
    },
    "llm": {
        "name": "LLM Assistant",
        "difficulty_range": (1, 5),
        "specialties": ["general", "complex", "sentiment"],
        "avg_response_time": 2.0
    }
}