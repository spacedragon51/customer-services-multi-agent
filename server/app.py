"""FastAPI server for Multi-Agent Customer Service System."""

import sys
import os
from typing import Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.environment import CustomerServiceEnvironment
from src.models import CustomerAction

# Create FastAPI app
app = FastAPI(
    title="Multi-Agent Customer Service System",
    description="OpenEnv-compatible multi-agent environment for Meta Hackathon",
    version="2.0.0"
)

# Add CORS middleware for dashboard access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store environment instances
_active_envs: Dict[str, CustomerServiceEnvironment] = {}


def get_env(session_id: str = "default") -> CustomerServiceEnvironment:
    """Get or create environment instance."""
    if session_id not in _active_envs:
        _active_envs[session_id] = CustomerServiceEnvironment()
    return _active_envs[session_id]


# ========== ROOT ENDPOINTS ==========

@app.get("/")
async def root():
    """Root endpoint - API information."""
    return {
        "service": "Multi-Agent Customer Service System",
        "version": "2.0.0",
        "status": "running",
        "endpoints": {
            "health": "GET /health",
            "reset": "POST /reset",
            "step": "POST /step",
            "docs": "GET /docs"
        },
        "agents": ["tier1", "tier2", "llm"],
        "features": ["multi-agent", "handoff", "llm-integration"]
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "service": "multi-agent-customer-service",
        "agents_available": len(_active_envs),
        "version": "2.0.0"
    }


@app.get("/status")
async def system_status():
    """Get system status including agent stats."""
    if "default" in _active_envs:
        stats = _active_envs["default"].get_system_stats()
        return {
            "status": "healthy",
            "stats": stats
        }
    return {
        "status": "idle",
        "message": "No active environment"
    }


# ========== OPENENV ENDPOINTS ==========

@app.post("/reset")
async def reset_endpoint(session_id: str = "default"):
    """Reset the environment."""
    try:
        env = get_env(session_id)
        obs = env.reset()
        
        return {
            "ticket_id": obs.ticket_id,
            "query_text": obs.query_text,
            "query_difficulty": obs.query_difficulty,
            "sentiment": obs.sentiment,
            "conversation_history": obs.conversation_history,
            "steps_taken": obs.steps_taken,
            "resolved": obs.resolved,
            "escalated": obs.escalated,
            "needs_human": obs.needs_human,
            "assigned_agent": getattr(env.current_ticket, 'assigned_agent', 'unknown') if env.current_ticket else 'none'
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step")
async def step_endpoint(action: dict, session_id: str = "default"):
    """Execute a step in the environment."""
    try:
        env = get_env(session_id)
        customer_action = CustomerAction(**action)
        obs, reward, done, info = env.step(customer_action)
        
        return {
            "observation": {
                "ticket_id": obs.ticket_id,
                "query_text": obs.query_text,
                "query_difficulty": obs.query_difficulty,
                "sentiment": obs.sentiment,
                "conversation_history": obs.conversation_history,
                "steps_taken": obs.steps_taken,
                "resolved": obs.resolved,
                "escalated": obs.escalated,
                "needs_human": obs.needs_human
            },
            "reward": reward,
            "done": done,
            "info": info
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def get_metrics(session_id: str = "default"):
    """Get environment metrics."""
    try:
        env = get_env(session_id)
        return env.get_metrics() # pyright: ignore[reportAttributeAccessIssue]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/reset")
async def delete_session(session_id: str = "default"):
    """Delete a session."""
    if session_id in _active_envs:
        del _active_envs[session_id]
        return {"status": "ok", "message": f"Session {session_id} deleted"}
    return {"status": "not_found", "message": f"Session {session_id} not found"}


# ========== MAIN ENTRY POINT ==========

def main():
    """Main entry point for OpenEnv."""
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=7860,
        log_level="info"
    )


if __name__ == "__main__":
    main()