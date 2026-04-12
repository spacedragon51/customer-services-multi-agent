"""LLM-powered agent using the hackathon's LiteLLM proxy."""

import os
import json
from typing import Dict, Any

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
        self.client = None
        self._init_client()
    
    def _init_client(self):
        """Initialize client using hackathon environment variables."""
        
        # Print all environment variables for debugging (starts with API_)
        print("DEBUG: Checking environment variables...", flush=True)
        for key, value in os.environ.items():
            if key.startswith("API_"):
                print(f"DEBUG: {key} = {value[:20]}..." if len(value) > 20 else f"DEBUG: {key} = {value}", flush=True)
        
        base_url = os.environ["API_BASE_URL"] 
        api_key = os.environ["API_KEY"]
        
        print(f"DEBUG: API_BASE_URL = {base_url}", flush=True)
        print(f"DEBUG: API_KEY present = {bool(api_key)}", flush=True)
        
        if base_url and api_key and OpenAI:
            try:
                self.client = OpenAI(
                    base_url=base_url,
                    api_key=api_key
                )
                print(f"✓ LLM Agent initialized with hackathon proxy", flush=True)
                
                # Test the connection with a simple call
                try:
                    test_response = self.client.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[{"role": "user", "content": "Say OK"}],
                        max_tokens=5
                    )
                    print(f"✓ LLM proxy connection test passed", flush=True)
                except Exception as e:
                    print(f"⚠️ LLM proxy test failed: {e}", flush=True)
                    
            except Exception as e:
                print(f"❌ Failed to initialize LLM client: {e}", flush=True)
                self.client = None
        else:
            print("⚠️ LLM Agent: API_BASE_URL or API_KEY not found", flush=True)
            print(f"   API_BASE_URL: {'set' if base_url else 'NOT SET'}", flush=True)
            print(f"   API_KEY: {'set' if api_key else 'NOT SET'}", flush=True)
            print(f"   OpenAI available: {bool(OpenAI)}", flush=True)
            self.client = None
    
    def decide(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Decide action using LLM proxy."""
        
        print(f"DEBUG: LLM Agent decide() called", flush=True)
        
        if self.client:
            print(f"DEBUG: Using LLM proxy for decision", flush=True)
            return self._llm_decision(observation)
        else:
            print(f"DEBUG: Using fallback decision (no LLM client)", flush=True)
            return self._fallback_decision(observation)
    
    def _llm_decision(self, observation: Dict[str, Any]) -> Dict[str, Any]:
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
            print(f"DEBUG: Calling LLM proxy...", flush=True)
            
            response = self.client.chat.completions.create( # pyright: ignore[reportOptionalMemberAccess]
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=100
            )
            
            print(f"DEBUG: LLM proxy responded", flush=True)
            
            result = json.loads(response.choices[0].message.content) # pyright: ignore[reportArgumentType]
            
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
