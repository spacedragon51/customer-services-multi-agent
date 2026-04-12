"""LLM-powered agent using the hackathon's LiteLLM proxy."""

import os
import json
from typing import Dict, Any

# Import the required OpenAI client
try:
    from openai import OpenAI
except ImportError:
    print("OpenAI library not installed. Please run: pip install openai")
    OpenAI = None

from multi_agent.base_agent import BaseAgent, AgentRole


class LLMAgent(BaseAgent):
    """
    LLM agent that MUST use the hackathon's provided API proxy.
    
    CRITICAL: This agent uses the API_BASE_URL and API_KEY environment
    variables injected by the validator. DO NOT hardcode API keys or
    use a different provider.
    """
    
    def __init__(self, agent_id: str = "llm_assistant"):
        super().__init__(agent_id, AgentRole.LLM_ASSISTANT)
        self.capabilities.can_handle_difficulty = range(1, 6)
        self.client = None
        self._init_client()
    
    def _init_client(self):
        """
        Initialize the OpenAI client using the hackathon's environment variables.
        
        The validator injects:
        - API_BASE_URL: The proxy endpoint (e.g., https://llm-proxy.example.com)
        - API_KEY: The API key for the proxy
        """
        # These are the exact environment variable names the validator uses
        base_url = os.environ.get("API_BASE_URL")
        api_key = os.environ.get("API_KEY")
        
        if base_url and api_key and OpenAI:
            self.client = OpenAI(
                base_url=base_url,
                api_key=api_key
            )
            print(f"✓ LLM Agent initialized with hackathon proxy: {base_url}")
        else:
            print("⚠️ LLM Agent: API_BASE_URL or API_KEY not found. Using fallback.")
            print("   (This is expected during local testing, but must work in production)")
            self.client = None
    
    def decide(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Decide action using the hackathon's LLM proxy.
        """
        if self.client:
            return self._llm_decision(observation)
        else:
            return self._fallback_decision(observation)
    
    def _llm_decision(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Use the LLM proxy for intelligent decision making."""
        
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
                model="gpt-3.5-turbo",  # The proxy will map this to the correct model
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
            print(f"LLM proxy error: {e}")
            return self._fallback_decision(observation)
    
    def _fallback_decision(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback when the LLM proxy is unavailable."""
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
