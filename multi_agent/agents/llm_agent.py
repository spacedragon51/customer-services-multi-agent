"""LLM-powered agent using the hackathon's LiteLLM proxy."""

import os
import json
from typing import Dict, Any, Optional

try:
    from openai import OpenAI
except ImportError:
    print("OpenAI library not installed")
    OpenAI = None

from multi_agent.base_agent import BaseAgent, AgentRole


class LLMAgent(BaseAgent):
    
    def __init__(self, agent_id: str = "llm_assistant"):
        super().__init__(agent_id, AgentRole.LLM_ASSISTANT)
        self.capabilities.can_handle_difficulty = range(1, 6)
        self._client = None
        self._initialization_error = None
    
    def _get_client(self):
        """Lazy initialization of OpenAI client - only when needed."""
        
        if self._client is not None:
            return self._client
        
        if self._initialization_error:
            return None
        
        try:
            base_url = os.environ.get("API_BASE_URL")
            api_key = os.environ.get("API_KEY")
            
            if base_url and api_key and OpenAI:
                self._client = OpenAI(
                    base_url=base_url,
                    api_key=api_key
                )
                print(f"✓ LLM Agent initialized with hackathon proxy", flush=True)
            else:
                missing = []
                if not base_url:
                    missing.append("API_BASE_URL")
                if not api_key:
                    missing.append("API_KEY")
                if not OpenAI:
                    missing.append("OpenAI library")
                
                self._initialization_error = f"Missing: {', '.join(missing)}"
                print(f"⚠️ LLM Agent not initialized: {self._initialization_error}", flush=True)
                return None
                
        except Exception as e:
            self._initialization_error = str(e)
            print(f"❌ Failed to initialize LLM client: {e}", flush=True)
            return None
        
        return self._client
    
    def decide(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Decide action using LLM proxy (returns dict)."""
        
        client = self._get_client()
        
        if client:
            return self._llm_decision(observation, client)
        else:
            return self._fallback_decision(observation)
    
    def act(self, observation):
        """
        Act method for compatibility with inference.py.
        Returns CustomerAction object directly.
        """
        # Convert observation to dict if needed
        if hasattr(observation, 'ticket_id'):
            obs_dict = {
                "ticket_id": observation.ticket_id,
                "query_text": observation.query_text,
                "query_difficulty": observation.query_difficulty,
                "sentiment": observation.sentiment,
                "steps_taken": observation.steps_taken,
                "conversation_history": observation.conversation_history
            }
        else:
            obs_dict = observation
        
        decision = self.decide(obs_dict)
        
        from src.models import CustomerAction
        return CustomerAction(
            action_type=decision.get("action_type", 0),
            response_text=decision.get("response_text", "")
        )
    
    def _llm_decision(self, observation: Dict[str, Any], client) -> Dict[str, Any]:
        """Use LLM proxy for decision."""
        
        prompt = f"""
You are a customer service AI agent. Analyze this ticket and decide the next action.

Ticket:
- Query: {observation.get('query_text', '')}
- Difficulty: {observation.get('query_difficulty', 1)}/5
- Sentiment: {observation.get('sentiment', 0)}
- Steps taken: {observation.get('steps_taken', 0)}

Actions:
0 = Reply with answer
1 = Mark as resolved
2 = Escalate to human
3 = Request more information

Respond with JSON: {{"action": 0-3, "response": "your response"}}
"""
        
        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=100
            )
            
            result = json.loads(response.choices[0].message.content)
            
            return {
                "action_type": result.get("action", 0),
                "response_text": result.get("response", "Thank you for your patience."),
                "confidence": 0.8,
                "needs_escalation": result.get("action") == 2
            }
            
        except Exception as e:
            print(f"❌ LLM proxy error: {e}", flush=True)
            return self._fallback_decision(observation)
    
    def _fallback_decision(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback decision."""
        difficulty = observation.get("query_difficulty", 1)
        
        if difficulty >= 4:
            return {"action_type": 2, "response_text": "Escalating to human.", "confidence": 0.9, "needs_escalation": True}
        elif difficulty >= 2:
            return {"action_type": 3, "response_text": "Could you provide more details?", "confidence": 0.7, "needs_escalation": False}
        else:
            return {"action_type": 0, "response_text": "Here's the information you requested.", "confidence": 0.8, "needs_escalation": False}
