import os
import sys
import json
from typing import Dict, Any
from multi_agent.agents.llm_agent import LLMAgent
# Ensure stdout prints immediately (no buffering)
sys.stdout.reconfigure(line_buffering=True) # pyright: ignore[reportAttributeAccessIssue]

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.environment import CustomerServiceEnvironment
from src.models import CustomerAction


class SimpleAgent:
    """Simple rule-based agent for demonstration."""
    
    def __init__(self):
        self.name = "RuleBasedAgent"
    
    def act(self, observation) -> CustomerAction:
        """Decide action based on observation."""
        
        # Check if needs human escalation
        if hasattr(observation, 'needs_human') and observation.needs_human:
            return CustomerAction(
                action_type=2,  # Escalate
                response_text="Escalating to human support."
            )
        
        # Check difficulty
        difficulty = getattr(observation, 'query_difficulty', 1)
        
        # Hard difficulty - escalate
        if difficulty >= 4:
            return CustomerAction(
                action_type=2,  # Escalate
                response_text="Complex issue requires human intervention."
            )
        
        # Medium difficulty - request info first
        if difficulty >= 2:
            steps = getattr(observation, 'steps_taken', 0)
            if steps == 0:
                return CustomerAction(
                    action_type=3,  # Request Info
                    response_text="Could you please provide more details?"
                )
            else:
                return CustomerAction(
                    action_type=0,  # Reply
                    response_text="Based on the information provided, here's how we can help."
                )
        
        # Easy difficulty - direct reply
        return CustomerAction(
            action_type=0,  # Reply
            response_text="Thank you for contacting support. Here's the information you requested."
        )


def run_episode(env, agent, task_name: str, max_steps: int = 50) -> Dict[str, Any]:
    """Run a single episode and print structured output."""
    
    print(f"[START] task={task_name}", flush=True)
    
    obs = env.reset()
    total_reward = 0.0
    steps = 0
    
    for step in range(max_steps):
        action = agent.act(obs)
        obs, reward, done, info = env.step(action)
        total_reward += reward
        steps += 1
        
        # Print step output (required format)
        print(f"[STEP] step={step + 1} reward={reward:.4f}", flush=True)
        
        if done:
            break
    
    # Calculate score (0.0 to 1.0)
    # Simple scoring: based on resolution and reward
    score = 0.5  # Base score
    
    if obs.resolved:
        score += 0.3
    if obs.escalated:
        score += 0.1
    if total_reward > 0:
        score += min(0.2, total_reward / 100)
    
    score = min(1.0, max(0.0, score))
    
    # Print end output (required format)
    print(f"[END] task={task_name} score={score:.4f} steps={steps}", flush=True)
    
    return {
        "task": task_name,
        "score": score,
        "steps": steps,
        "total_reward": total_reward,
        "resolved": obs.resolved,
        "escalated": obs.escalated
    }


def main():
    """Main inference function with structured output."""
    
    print("#" * 60, flush=True)
    print("# META OPENENV HACKATHON - INFERENCE DEMO", flush=True)
    print("# Multi-Agent Customer Service System", flush=True)
    print("#" * 60, flush=True)
    
    agent = LLMAgent()
    results = []
    
    # Run tasks for each difficulty level
    tasks = [
        ("easy", CustomerServiceEnvironment(max_steps=50, difficulty="easy")),
        ("medium", CustomerServiceEnvironment(max_steps=50, difficulty="medium")),
        ("hard", CustomerServiceEnvironment(max_steps=50, difficulty="hard"))
    ]
    
    for task_name, env in tasks:
        print(f"\n# Running {task_name.upper()} task...", flush=True)
        result = run_episode(env, agent, task_name)
        results.append(result)
    
    # Print summary
    print("\n" + "#" * 60, flush=True)
    print("# SUMMARY", flush=True)
    print("#" * 60, flush=True)
    
    total_score = 0.0
    for result in results:
        print(f"# {result['task'].upper()}: score={result['score']:.4f}, steps={result['steps']}, resolved={result['resolved']}", flush=True)
        total_score += result['score']
    
    overall_score = total_score / len(results)
    print(f"\n# OVERALL SCORE: {overall_score:.4f}", flush=True)
    print("#" * 60, flush=True)
    
    # Save results for reference (not parsed by validator)
    with open("inference_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    return results


if __name__ == "__main__":
    main()
