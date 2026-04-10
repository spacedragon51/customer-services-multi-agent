"""Tier 1 Agent - Handles simple FAQ queries."""

from multi_agent.base_agent import BaseAgent, AgentRole, AgentStatus
from typing import Dict, Any
import random


class Tier1Agent(BaseAgent):
    """First-line support agent for basic queries."""
    
    def __init__(self, agent_id: str = "tier1"):
        super().__init__(agent_id, AgentRole.TIER1_FAQ)
        self.capabilities.can_handle_difficulty = range(1, 3)  # Difficulty 1-2
        self.capabilities.specialties = ["faq", "password", "hours", "returns"]
        self.confidence_threshold = 0.7
        
    def decide(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Decide action based on ticket difficulty and type.
        
        Returns:
            Dict with action_type, response_text, confidence
        """
        difficulty = observation.get("query_difficulty", 1)
        query_text = observation.get("query_text", "").lower()
        
        # Check if we can handle this
        if difficulty > 2:
            self.status = AgentStatus.NEEDS_HELP
            return {
                "action_type": 2,  # Escalate
                "response_text": f"This query (difficulty {difficulty}) requires specialist assistance. Escalating to Tier 2.",
                "confidence": 0.3,
                "needs_escalation": True,
                "suggested_agent": "tier2"
            }
        
        # Calculate confidence based on query content
        confidence = self._calculate_confidence(query_text)
        
        if confidence >= self.confidence_threshold:
            self.status = AgentStatus.PROCESSING
            return {
                "action_type": 0,  # Reply
                "response_text": self._generate_response(query_text),
                "confidence": confidence,
                "needs_escalation": False
            }
        else:
            self.status = AgentStatus.NEEDS_HELP
            return {
                "action_type": 3,  # Request info
                "response_text": "Could you please provide more details about your issue?",
                "confidence": confidence,
                "needs_escalation": False
            }
    
    def _calculate_confidence(self, query: str) -> float:
        """Calculate confidence in handling the query."""
        keywords = {
            "hours": 0.9, "timing": 0.8, "open": 0.7,
            "password": 0.95, "reset": 0.9, "login": 0.85,
            "return": 0.85, "refund": 0.8, "exchange": 0.75,
            "invoice": 0.8, "bill": 0.75, "receipt": 0.8
        }
        
        confidence = 0.3  # Base confidence
        for word, weight in keywords.items():
            if word in query:
                confidence = max(confidence, weight)
        
        return min(0.95, confidence + random.uniform(-0.1, 0.1))
    
    def _generate_response(self, query: str) -> str:
        """Generate response based on query type."""
        if "hour" in query or "timing" in query:
            return "Our business hours are Monday-Friday 9am-6pm, Saturday 10am-4pm, closed Sunday."
        elif "password" in query or "reset" in query:
            return "To reset your password, click 'Forgot Password' on the login page. A reset link will be sent to your email."
        elif "return" in query or "refund" in query:
            return "We accept returns within 30 days of purchase. Please visit our returns portal to initiate a return."
        else:
            return "Thank you for contacting support. How can I assist you today?"