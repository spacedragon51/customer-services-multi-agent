"""Programmatic graders for three customer service tasks."""

from typing import Dict, Any, List
from dataclasses import dataclass


@dataclass
class TaskResult:
    """Result of task evaluation."""
    task_name: str
    difficulty: str
    score: float
    passed: bool
    metrics: Dict[str, Any]
    feedback: str


class BaseGrader:
    """Base class for all task graders."""
    
    def grade(self, episode_data: Dict[str, Any]) -> TaskResult:
        raise NotImplementedError


class EasyTaskGrader(BaseGrader):
    """
    EASY TASK: Simple FAQ Response
    
    Objective: Answer basic customer questions correctly
    Expected: >80% accuracy on simple queries
    """
    
    def grade(self, episode_data: Dict[str, Any]) -> TaskResult:
        accuracy = episode_data.get("accuracy", 0.0)
        resolved = episode_data.get("resolved", False)
        steps = episode_data.get("steps_taken", 100)
        
        # Score based on accuracy (80% weight) and efficiency
        accuracy_score = accuracy
        efficiency_score = max(0.0, 1.0 - (steps / 50))
        
        combined_score = (accuracy_score * 0.8) + (efficiency_score * 0.2)
        
        passed = combined_score >= 0.7 and resolved
        
        feedback = []
        if accuracy >= 0.8:
            feedback.append(f"✓ High accuracy: {accuracy:.1%}")
        else:
            feedback.append(f"✗ Low accuracy: {accuracy:.1%}")
        
        if resolved:
            feedback.append("✓ Ticket resolved")
        else:
            feedback.append("✗ Ticket not resolved")
        
        return TaskResult(
            task_name="Simple FAQ Response",
            difficulty="easy",
            score=combined_score,
            passed=passed,
            metrics={"accuracy": accuracy, "steps": steps, "resolved": resolved},
            feedback="\n".join(feedback)
        )


class MediumTaskGrader(BaseGrader):
    """
    MEDIUM TASK: Multi-Step Ticket Resolution
    
    Objective: Resolve tickets requiring 2-3 information exchanges
    Expected: Resolve within 10 steps with >70% accuracy
    """
    
    def grade(self, episode_data: Dict[str, Any]) -> TaskResult:
        accuracy = episode_data.get("accuracy", 0.0)
        resolved = episode_data.get("resolved", False)
        steps = episode_data.get("steps_taken", 100)
        satisfaction = episode_data.get("satisfaction", 0.0)
        
        # Score components
        accuracy_score = accuracy
        efficiency_score = max(0.0, 1.0 - (steps / 20))
        satisfaction_score = satisfaction
        
        combined_score = (
            accuracy_score * 0.4 +
            efficiency_score * 0.3 +
            satisfaction_score * 0.3
        )
        
        passed = combined_score >= 0.75 and resolved and steps <= 15
        
        feedback = []
        if accuracy >= 0.7:
            feedback.append(f"✓ Good accuracy: {accuracy:.1%}")
        else:
            feedback.append(f"✗ Needs improvement: {accuracy:.1%}")
        
        if steps <= 15:
            feedback.append(f"✓ Efficient resolution: {steps} steps")
        else:
            feedback.append(f"✗ Too many steps: {steps}")
        
        if satisfaction >= 0.7:
            feedback.append(f"✓ High satisfaction: {satisfaction:.1%}")
        
        return TaskResult(
            task_name="Multi-Step Ticket Resolution",
            difficulty="medium",
            score=combined_score,
            passed=passed,
            metrics={
                "accuracy": accuracy,
                "steps": steps,
                "resolved": resolved,
                "satisfaction": satisfaction
            },
            feedback="\n".join(feedback)
        )


class HardTaskGrader(BaseGrader):
    """
    HARD TASK: Complex Escalation Decision
    
    Objective: Recognize when to escalate to human with context
    Expected: Correct escalation >90% of the time
    """
    
    def grade(self, episode_data: Dict[str, Any]) -> TaskResult:
        accuracy = episode_data.get("accuracy", 0.0)
        escalated_correctly = episode_data.get("escalated_correctly", False)
        needs_human = episode_data.get("needs_human", True)
        steps = episode_data.get("steps_taken", 100)
        
        # Score components
        accuracy_score = accuracy
        escalation_score = 1.0 if escalated_correctly else 0.0
        efficiency_score = max(0.0, 1.0 - (steps / 25))
        
        combined_score = (
            accuracy_score * 0.3 +
            escalation_score * 0.5 +
            efficiency_score * 0.2
        )
        
        passed = combined_score >= 0.8 and escalated_correctly
        
        feedback = []
        if escalated_correctly:
            feedback.append("✓ Correct escalation decision")
        else:
            feedback.append("✗ Incorrect escalation decision")
        
        if accuracy >= 0.9:
            feedback.append(f"✓ High accuracy: {accuracy:.1%}")
        
        if needs_human and not escalated_correctly:
            feedback.append("⚠️ Agent should have escalated but didn't")
        
        return TaskResult(
            task_name="Complex Escalation Decision",
            difficulty="hard",
            score=combined_score,
            passed=passed,
            metrics={
                "accuracy": accuracy,
                "escalated_correctly": escalated_correctly,
                "steps": steps,
                "needs_human": needs_human
            },
            feedback="\n".join(feedback)
        )


def get_grader(difficulty: str) -> BaseGrader:
    """Get grader for specified difficulty."""
    graders = {
        "easy": EasyTaskGrader(),
        "medium": MediumTaskGrader(),
        "hard": HardTaskGrader()
    }
    return graders.get(difficulty.lower(), EasyTaskGrader())