"""Multi-agent coordinator that manages all agents and handles handoffs."""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
import time

from multi_agent.base_agent import BaseAgent, AgentMessage, AgentStatus, AgentRole
from multi_agent.agents.tier1_agent import Tier1Agent
from multi_agent.agents.tier2_agent import Tier2Agent
from multi_agent.agents.llm_agent import LLMAgent


@dataclass
class HandoffRecord:
    """Record of agent handoff."""
    ticket_id: str
    from_agent: str
    to_agent: str
    reason: str
    timestamp: float
    resolution_time: float = 0.0


class MultiAgentCoordinator:
    """
    Coordinates multiple customer service agents.
    
    Features:
    - Dynamic agent selection based on ticket difficulty
    - Smooth handoffs between agents
    - Performance tracking per agent
    - Load balancing
    """
    
    def __init__(self):
        self.agents: Dict[str, BaseAgent] = {}
        self.handoff_history: List[HandoffRecord] = []
        self.current_assignments: Dict[str, str] = {}  # ticket_id -> agent_id
        self.escalation_rules = {
            1: "tier1",   # Difficulty 1 -> Tier 1
            2: "tier1",   # Difficulty 2 -> Tier 1
            3: "tier2",   # Difficulty 3 -> Tier 2
            4: "tier2",   # Difficulty 4 -> Tier 2
            5: "tier3"    # Difficulty 5 -> Tier 3
        }
        
        self._initialize_agents()
    
    def _initialize_agents(self):
        """Create all agent instances."""
        self.agents["tier1"] = Tier1Agent()
        self.agents["tier2"] = Tier2Agent()
        self.agents["llm"] = LLMAgent()
        
        print(f"✓ Initialized {len(self.agents)} agents")
        for agent_id, agent in self.agents.items():
            print(f"  - {agent_id}: {agent.role.value}")
    
    def select_agent(self, ticket_difficulty: int, ticket_type: str = "") -> str:
        """
        Select the best agent for a ticket.
        
        Uses:
        - Difficulty-based routing
        - Agent availability
        - Specialization matching
        """
        # Primary routing by difficulty
        primary_agent = self.escalation_rules.get(ticket_difficulty, "tier2")
        
        # Check if primary agent is overloaded
        agent = self.agents.get(primary_agent)
        if agent and agent.status == AgentStatus.PROCESSING:
            # Try alternative
            if ticket_difficulty <= 2:
                return "llm"  # LLM can handle easy queries
            elif ticket_difficulty >= 4:
                return "tier2"  # Tier 2 for hard queries
        
        return primary_agent
    
    def process_ticket(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a ticket through the multi-agent system.
        
        Returns:
            Dict with action, response, handoff info
        """
        ticket_id = observation.get("ticket_id", "unknown")
        difficulty = observation.get("query_difficulty", 1)
        
        # Select appropriate agent
        assigned_agent_id = self.select_agent(difficulty)
        self.current_assignments[ticket_id] = assigned_agent_id
        agent = self.agents.get(assigned_agent_id)
        
        if not agent:
            # Fallback to tier2
            agent = self.agents.get("tier2")
        
        # Get agent decision
        decision = agent.decide(observation) # pyright: ignore[reportOptionalMemberAccess]
        
        # Check if escalation needed
        if decision.get("needs_escalation"):
            suggested = decision.get("suggested_agent", "tier2")
            handoff = self._handoff_ticket(ticket_id, assigned_agent_id, suggested, decision.get("response_text", ""))
            
            # Use the suggested agent instead
            new_agent = self.agents.get(suggested, agent)
            decision = new_agent.decide(observation) # pyright: ignore[reportOptionalMemberAccess]
            decision["handoff_performed"] = True
            decision["handoff_from"] = assigned_agent_id
            decision["handoff_to"] = suggested
        
        # Update agent stats
        agent.tickets_handled += 1 # pyright: ignore[reportOptionalMemberAccess]
        
        return decision
    
    def _handoff_ticket(self, ticket_id: str, from_agent: str, to_agent: str, reason: str):
        """Record a ticket handoff between agents."""
        handoff = HandoffRecord(
            ticket_id=ticket_id,
            from_agent=from_agent,
            to_agent=to_agent,
            reason=reason,
            timestamp=time.time()
        )
        self.handoff_history.append(handoff)
        
        # Update agent statuses
        if from_agent in self.agents:
            self.agents[from_agent].status = AgentStatus.IDLE
        if to_agent in self.agents:
            self.agents[to_agent].status = AgentStatus.PROCESSING
        
        return handoff
    
    def update_rewards(self, ticket_id: str, reward: float):
        """Distribute rewards to agents involved in a ticket."""
        agent_id = self.current_assignments.get(ticket_id)
        if agent_id and agent_id in self.agents:
            self.agents[agent_id].update_reward(reward)
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get comprehensive system statistics."""
        agent_stats = {}
        total_tickets = 0
        total_reward = 0.0
        
        for agent_id, agent in self.agents.items():
            stats = agent.get_stats()
            agent_stats[agent_id] = stats
            total_tickets += stats["tickets_handled"]
            total_reward += stats["total_reward"]
        
        return {
            "agents": agent_stats,
            "total_tickets_handled": total_tickets,
            "total_system_reward": total_reward,
            "handoffs_performed": len(self.handoff_history),
            "active_assignments": len(self.current_assignments)
        }
    
    def get_agent_performance(self) -> Dict[str, float]:
        """Get performance metrics per agent."""
        performance = {}
        for agent_id, agent in self.agents.items():
            if agent.tickets_handled > 0:
                performance[agent_id] = agent.total_reward / agent.tickets_handled
            else:
                performance[agent_id] = 0.0
        return performance