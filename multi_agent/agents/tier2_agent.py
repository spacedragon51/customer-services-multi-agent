"""Tier 2 Agent - Handles technical and medium-difficulty queries."""

from multi_agent.base_agent import BaseAgent, AgentRole, AgentStatus
from typing import Dict, Any
import random


class Tier2Agent(BaseAgent):
    """Second-line support agent for technical issues."""
    
    def __init__(self, agent_id: str = "tier2"):
        super().__init__(agent_id, AgentRole.TIER2_TECHNICAL)
        self.capabilities.can_handle_difficulty = range(2, 5)  # Difficulty 2-4
        self.capabilities.specialties = ["technical", "billing", "account", "order"]
        
    def decide(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Decide action for technical tickets.
        """
        difficulty = observation.get("query_difficulty", 3)
        query_text = observation.get("query_text", "").lower()
        steps_taken = observation.get("steps_taken", 0)
        
        # Check if we need to escalate further
        if difficulty >= 5:
            self.status = AgentStatus.NEEDS_HELP
            return {
                "action_type": 2,  # Escalate
                "response_text": "This complex issue requires manager approval. Escalating to Tier 3.",
                "confidence": 0.9,
                "needs_escalation": True,
                "suggested_agent": "tier3"
            }
        
        # Request more info if needed
        if steps_taken == 0 and difficulty >= 3:
            return {
                "action_type": 3,  # Request info
                "response_text": self._request_info(query_text),
                "confidence": 0.8,
                "needs_escalation": False
            }
        
        # Attempt resolution
        return {
            "action_type": 0,  # Reply
            "response_text": self._resolve_issue(query_text),
            "confidence": 0.85,
            "needs_escalation": False
        }
    
    def _request_info(self, query: str) -> str:
        """Generate info request based on query."""
        if "order" in query:
            return "Could you please provide your order number so I can look into this?"
        elif "account" in query:
            return "Please provide your account email address to help me locate your account."
        elif "billing" in query or "charge" in query:
            return "I need the transaction ID and date of the charge to investigate this."
        else:
            return "Could you provide more specific details about the issue you're experiencing?"
    
    def _resolve_issue(self, query: str) -> str:
        """Generate resolution response."""
        if "order" in query and "not arrived" in query:
            return "I've checked your order status. It shows as shipped with tracking #SHIP123. Expected delivery within 2-3 business days."
        elif "damaged" in query:
            return "I apologize for the damaged item. I've initiated a replacement order that will ship within 24 hours."
        elif "charged twice" in query:
            return "I see a duplicate charge on your account. I've processed a refund for the extra charge. It will reflect in 3-5 business days."
        else:
            return "I've reviewed your issue and initiated the necessary steps to resolve it. You'll receive an update within 24 hours."