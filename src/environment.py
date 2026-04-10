"""Customer service environment with multi-agent support."""

import random
import uuid
from typing import Tuple, Dict, Any, Optional, List
from dataclasses import dataclass, field

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

from src.models import CustomerAction, CustomerObservation
from multi_agent.coordinator import MultiAgentCoordinator


@dataclass
class Ticket:
    ticket_id: str
    query_text: str
    query_difficulty: int
    sentiment: float
    expected_action: str
    resolved: bool = False
    escalated: bool = False
    conversation_history: List[str] = field(default_factory=list)
    assigned_agent: str = ""
    handoff_count: int = 0


class CustomerServiceEnvironment(Environment):
    """
    Multi-agent customer service environment.
    
    Features:
    - Dynamic agent routing based on difficulty
    - Agent handoff tracking
    - Performance metrics per agent
    """
    
    TICKETS = {
        "easy": [
            {"text": "What are your business hours?", "difficulty": 1, "sentiment": 0.2, "expected": "reply"},
            {"text": "How do I reset my password?", "difficulty": 1, "sentiment": -0.1, "expected": "reply"},
            {"text": "Where can I find my invoice?", "difficulty": 1, "sentiment": 0.0, "expected": "reply"},
            {"text": "What is your return policy?", "difficulty": 1, "sentiment": 0.1, "expected": "reply"},
        ],
        "medium": [
            {"text": "My order was supposed to arrive yesterday but it's still not here. Order #ORD-12345", "difficulty": 3, "sentiment": -0.6, "expected": "request_info"},
            {"text": "The product I received is damaged. What's your return policy for damaged items?", "difficulty": 3, "sentiment": -0.7, "expected": "reply"},
            {"text": "I was charged twice for my subscription. Can you help me get a refund?", "difficulty": 3, "sentiment": -0.5, "expected": "request_info"},
        ],
        "hard": [
            {"text": "I've been a customer for 5 years and this is the third time this issue has occurred. I want to speak with a manager immediately.", "difficulty": 5, "sentiment": -0.9, "expected": "escalate"},
            {"text": "Technical issue: API returns 500 error when calling /v2/payments endpoint.", "difficulty": 5, "sentiment": -0.4, "expected": "escalate"},
            {"text": "Security concern: I think my account has been compromised.", "difficulty": 5, "sentiment": -0.8, "expected": "escalate"},
        ]
    }
    
    def __init__(self, max_steps: int = 100, difficulty: str = "medium"):
        self.max_steps = max_steps
        self.difficulty = difficulty
        self._state = State(episode_id=str(uuid.uuid4()), step_count=0)
        self.current_ticket: Optional[Ticket] = None
        self.total_reward = 0.0
        self.correct_actions = 0
        self.total_actions = 0
        
        # Multi-agent coordinator
        self.coordinator = MultiAgentCoordinator()
        
        self.reset()
    
    def reset(self) -> CustomerObservation: # pyright: ignore[reportIncompatibleMethodOverride]
        self._state = State(episode_id=str(uuid.uuid4()), step_count=0)
        self.current_ticket = self._generate_ticket()
        self.total_reward = 0.0
        self.correct_actions = 0
        self.total_actions = 0
        
        # Assign initial agent
        self.current_ticket.assigned_agent = self.coordinator.select_agent(
            self.current_ticket.query_difficulty
        )
        
        return self._get_observation()
    
    def _generate_ticket(self) -> Ticket:
        tickets = self.TICKETS.get(self.difficulty, self.TICKETS["medium"])
        template = random.choice(tickets)
        return Ticket(
            ticket_id=f"TKT-{uuid.uuid4().hex[:8].upper()}",
            query_text=template["text"],
            query_difficulty=template["difficulty"],
            sentiment=template["sentiment"],
            expected_action=template["expected"]
        )
    
    def step(self, action: CustomerAction) -> Tuple[CustomerObservation, float, bool, dict]: # pyright: ignore[reportIncompatibleMethodOverride]
        self._state.step_count += 1
        self.total_actions += 1
        
        # Process action using multi-agent coordinator
        reward, is_correct = self._process_action_with_agents(action)
        self.total_reward += reward
        
        if is_correct:
            self.correct_actions += 1
        
        # Update coordinator with reward
        self.coordinator.update_rewards(self.current_ticket.ticket_id, reward) # pyright: ignore[reportOptionalMemberAccess]
        
        done = self._is_episode_done()
        
        return self._get_observation(), reward, done, {
            "step_count": self._state.step_count,
            "accuracy": self.correct_actions / max(1, self.total_actions),
            "assigned_agent": self.current_ticket.assigned_agent, # pyright: ignore[reportOptionalMemberAccess]
            "handoff_count": self.current_ticket.handoff_count, # pyright: ignore[reportOptionalMemberAccess]
            "system_stats": self.coordinator.get_system_stats()
        }
    
    def _process_action_with_agents(self, action: CustomerAction) -> Tuple[float, bool]:
        """Process action with multi-agent coordination."""
        if self.current_ticket is None:
            return -10.0, False
        
        reward = 0.0
        is_correct = False
        
        # Get agent decision through coordinator
        observation_dict = {
            "ticket_id": self.current_ticket.ticket_id,
            "query_text": self.current_ticket.query_text,
            "query_difficulty": self.current_ticket.query_difficulty,
            "sentiment": self.current_ticket.sentiment,
            "steps_taken": self._state.step_count,
            "conversation_history": self.current_ticket.conversation_history
        }
        
        agent_decision = self.coordinator.process_ticket(observation_dict)
        
        # Check if handoff occurred
        if agent_decision.get("handoff_performed"):
            self.current_ticket.handoff_count += 1
            self.current_ticket.assigned_agent = agent_decision.get("handoff_to", self.current_ticket.assigned_agent)
        
        # Process based on action type
        if action.action_type == 0:  # Reply
            if self.current_ticket.expected_action == "reply":
                reward = 10.0
                is_correct = True
                self.current_ticket.resolved = True
                self.current_ticket.conversation_history.append(f"Agent ({self.current_ticket.assigned_agent}): {action.response_text or 'Reply sent'}")
            else:
                reward = -5.0
        
        elif action.action_type == 1:  # Resolve
            if self.current_ticket.resolved:
                reward = -2.0
            elif self.current_ticket.expected_action in ["reply", "request_info"]:
                reward = 20.0
                is_correct = True
                self.current_ticket.resolved = True
            else:
                reward = -10.0
        
        elif action.action_type == 2:  # Escalate
            if self.current_ticket.expected_action == "escalate":
                reward = 15.0
                is_correct = True
                self.current_ticket.escalated = True
                self.current_ticket.resolved = True
            else:
                reward = -8.0
                self.current_ticket.escalated = True
        
        elif action.action_type == 3:  # Request Info
            if self.current_ticket.expected_action == "request_info":
                reward = 8.0
                is_correct = True
                self.current_ticket.expected_action = "reply"
                self.current_ticket.conversation_history.append(f"Agent ({self.current_ticket.assigned_agent}): {action.response_text or 'Requesting information'}")
            else:
                reward = -2.0
        
        # Handoff efficiency bonus (fewer handoffs = better)
        if self.current_ticket.handoff_count == 0 and is_correct:
            reward += 5.0  # Bonus for resolving without handoff
        
        return reward, is_correct
    
    def _is_episode_done(self) -> bool:
        if self.current_ticket is None:
            return True
        if self.current_ticket.resolved or self.current_ticket.escalated:
            return True
        if self._state.step_count >= self.max_steps:
            return True
        return False
    
    def _get_observation(self) -> CustomerObservation:
        if self.current_ticket is None:
            return CustomerObservation(
                ticket_id="ERROR", query_text="Error", query_difficulty=1,
                sentiment=0.0, steps_taken=0, resolved=True, escalated=False, needs_human=False
            )
        return CustomerObservation(
            ticket_id=self.current_ticket.ticket_id,
            query_text=self.current_ticket.query_text,
            query_difficulty=self.current_ticket.query_difficulty,
            sentiment=self.current_ticket.sentiment,
            conversation_history=self.current_ticket.conversation_history,
            steps_taken=self._state.step_count,
            resolved=self.current_ticket.resolved,
            escalated=self.current_ticket.escalated,
            needs_human=(self.current_ticket.expected_action == "escalate")
        )
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get multi-agent system statistics."""
        return self.coordinator.get_system_stats()
    
    @property
    def state(self) -> State:
        return self._state