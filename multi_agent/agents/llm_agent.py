"""LLM-powered agent using OpenAI API for intelligent responses."""

from multi_agent.base_agent import BaseAgent, AgentRole
from typing import Dict, Any, Optional
import os
import json


class LLMAgent(BaseAgent):
    """Agent powered by GPT-4 for sophisticated responses."""
    
    def __init__(self, agent_id: str = "llm_assistant"):
        super().__init__(agent_id, AgentRole.LLM_ASSISTANT)
        self.capabilities.can_handle_difficulty = range(1, 6)
        self.client = None
        self._init_openai()
    
    def _init_openai(self):
        """Initialize OpenAI client if API key available."""
        try:
            from openai import OpenAI
            api_key = os.environ.get("OPENAI_API_KEY")
            if api_key:
                self.client = OpenAI(api_key=api_key)
                print("✓ LLM Agent initialized with OpenAI")
        except ImportError:
            print("⚠️ OpenAI not available, LLM Agent using fallback")
    
    def decide(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Use LLM to decide action and generate response.
        """
        if self.client:
            return self._llm_decision(observation)
        else:
            return self._fallback_decision(observation)
    
    def _llm_decision(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Use GPT-4 for intelligent decision making."""
        
        prompt = f"""
You are a customer service AI agent. Analyze this ticket and decide the next action.

Ticket:
- Query: {observation.get('query_text', '')}
- Difficulty: {observation.get('query_difficulty', 1)}/5
- Sentiment: {observation.get('sentiment', 0)} (-1=negative, 1=positive)
- Steps taken: {observation.get('steps_taken', 0)}
- Conversation history: {observation.get('conversation_history', [])}

Actions:
0 = Reply with answer
1 = Mark as resolved
2 = Escalate to human
3 = Request more information

Rules:
- If sentiment < -0.5 and difficulty > 3, escalate
- If steps_taken > 3, try to resolve
- Be empathetic and professional

Respond with JSON: {{"action": 0-3, "response": "your response", "confidence": 0-1}}
"""
        
        try:
            response = self.client.chat.completions.create( # pyright: ignore[reportOptionalMemberAccess]
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=150
            )
            
            result = json.loads(response.choices[0].message.content) # pyright: ignore[reportArgumentType]
            
            return {
                "action_type": result.get("action", 0),
                "response_text": result.get("response", "Thank you for your patience."),
                "confidence": result.get("confidence", 0.8),
                "needs_escalation": result.get("action") == 2
            }
            
        except Exception as e:
            print(f"LLM error: {e}")
            return self._fallback_decision(observation)
    
    def _fallback_decision(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback when LLM unavailable."""
        difficulty = observation.get("query_difficulty", 1)
        sentiment = observation.get("sentiment", 0)
        
        if sentiment < -0.5 and difficulty > 3:
            return {
                "action_type": 2,
                "response_text": "I'm escalating this to a senior support agent who can better assist you.",
                "confidence": 0.9,
                "needs_escalation": True
            }
        elif difficulty <= 2:
            return {
                "action_type": 0,
                "response_text": "Thank you for reaching out. Our team is looking into this for you.",
                "confidence": 0.7,
                "needs_escalation": False
            }
        else:
            return {
                "action_type": 3,
                "response_text": "To better assist you, could you provide more details about your issue?",
                "confidence": 0.6,
                "needs_escalation": False
            }