#!/usr/bin/env python3
"""Inference script for Meta OpenEnv Hackathon.

This script demonstrates the Customer Service Agent environment working
with a rule-based agent and optional OpenAI API integration.
"""

import os
import sys
import json
from typing import Dict, Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.environment import CustomerServiceEnvironment
from src.models import CustomerAction


class RuleBasedAgent:
    """Rule-based agent for customer service."""
    
    def __init__(self, use_openai: bool = False):
        self.use_openai = use_openai
        self.client = None
        self.stats = {"total_reward": 0, "episodes": 0, "resolved": 0}
        
        if use_openai:
            try:
                from openai import OpenAI
                api_key = os.environ.get("OPENAI_API_KEY")
                if api_key:
                    self.client = OpenAI(api_key=api_key)
                    print("✓ OpenAI client initialized")
                else:
                    print("⚠️ OPENAI_API_KEY not set, using rule-based")
                    self.use_openai = False
            except ImportError:
                print("⚠️ OpenAI not installed, using rule-based")
                self.use_openai = False
    
    def act(self, observation) -> CustomerAction:
        """Decide action based on observation."""
        
        # Emergency / Needs human escalation
        if observation.needs_human:
            return CustomerAction(
                action_type=2,
                response_text="Escalating to human support."
            )
        
        # Hard difficulty - escalate
        if observation.query_difficulty >= 4:
            return CustomerAction(
                action_type=2,
                response_text="Complex issue requires human intervention."
            )
        
        # Medium difficulty - request info first, then reply
        if observation.query_difficulty >= 2:
            if observation.steps_taken == 0:
                return CustomerAction(
                    action_type=3,
                    response_text="Could you please provide more details?"
                )
            else:
                return CustomerAction(
                    action_type=0,
                    response_text="Based on the information provided, here's how we can help."
                )
        
        # Easy difficulty - direct reply
        return CustomerAction(
            action_type=0,
            response_text="Thank you for contacting support. Here's the information you requested."
        )
    
    def reset_stats(self):
        self.stats = {"total_reward": 0, "episodes": 0, "resolved": 0}


def run_episode(env, agent, max_steps: int = 50) -> Dict[str, Any]:
    """Run a single episode."""
    obs = env.reset()
    total_reward = 0
    steps = 0
    
    for step in range(max_steps):
        action = agent.act(obs)
        obs, reward, done, info = env.step(action)
        total_reward += reward
        steps += 1
        
        if done:
            break
    
    return {
        "steps": steps,
        "total_reward": total_reward,
        "resolved": obs.resolved,
        "escalated": obs.escalated,
        "ticket_id": obs.ticket_id,
        "difficulty": obs.query_difficulty
    }


def main():
    """Main inference function."""
    print("=" * 60)
    print("META OPENENV HACKATHON - INFERENCE DEMO")
    print("Customer Service Agent Environment")
    print("=" * 60)
    
    agent = RuleBasedAgent(use_openai=False)
    results = {}
    
    for difficulty in ["easy", "medium", "hard"]:
        print(f"\n📋 Running {difficulty.upper()} tasks...")
        print("-" * 40)
        
        env = CustomerServiceEnvironment(max_steps=50, difficulty=difficulty)
        episode_results = []
        
        for episode in range(3):
            result = run_episode(env, agent)
            episode_results.append(result)
            status = "✅ RESOLVED" if result["resolved"] else "⚠️ ESCALATED" if result["escalated"] else "❌ PENDING"
            print(f"  Episode {episode + 1}: {status} | Reward: {result['total_reward']:.1f} | Steps: {result['steps']}")
        
        avg_reward = sum(r["total_reward"] for r in episode_results) / len(episode_results)
        resolved_count = sum(1 for r in episode_results if r["resolved"])
        
        results[difficulty] = {
            "avg_reward": avg_reward,
            "resolved_count": resolved_count,
            "total_episodes": len(episode_results)
        }
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 SUMMARY REPORT")
    print("=" * 60)
    
    for difficulty, data in results.items():
        print(f"\n{difficulty.upper()}:")
        print(f"  Average Reward: {data['avg_reward']:.1f}")
        print(f"  Resolved: {data['resolved_count']}/{data['total_episodes']} episodes")
    
    # Save results for evaluation
    with open("inference_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("\n✅ Inference completed! Results saved to inference_results.json")
    print("\n📁 Required files for submission:")
    print("  ✅ Dockerfile")
    print("  ✅ inference.py")
    print("  ✅ openenv.yaml")
    print("  ✅ server/app.py")
    print("  ✅ src/environment.py")
    print("  ✅ src/models.py")
    
    return results


if __name__ == "__main__":
    main()