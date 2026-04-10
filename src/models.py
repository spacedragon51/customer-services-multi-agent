"""Pydantic models for Action and Observation."""

from pydantic import Field
from typing import List, Optional
from openenv.core.env_server.types import Action, Observation


class CustomerAction(Action):
    action_type: int = Field(ge=0, le=3, description="0=Reply,1=Resolve,2=Escalate,3=RequestInfo")
    response_text: Optional[str] = Field(default=None)


class CustomerObservation(Observation):
    ticket_id: str
    query_text: str
    query_difficulty: int = Field(ge=1, le=5)
    sentiment: float = Field(ge=-1.0, le=1.0)
    conversation_history: List[str] = Field(default_factory=list)
    steps_taken: int = Field(default=0)
    resolved: bool = Field(default=False)
    escalated: bool = Field(default=False)
    needs_human: bool = Field(default=False)
    customer_satisfaction: Optional[float] = Field(default=None)