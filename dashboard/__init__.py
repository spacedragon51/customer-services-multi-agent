"""Dashboard package for multi-agent visualization.

Provides real-time monitoring and visualization of:
- Agent performance metrics
- Ticket handling statistics
- Handoff flow visualization
- System health monitoring
"""

from dashboard.app import (
    run_dashboard,
    get_agent_status,
    get_system_metrics,
    create_agent_performance_chart,
    create_handoff_flow_chart
)

__all__ = [
    "run_dashboard",
    "get_agent_status",
    "get_system_metrics",
    "create_agent_performance_chart",
    "create_handoff_flow_chart",
]

__version__ = "1.0.0"

# Dashboard configuration
DASHBOARD_CONFIG = {
    "title": "Multi-Agent Customer Service Dashboard",
    "port": 8501,
    "theme": "dark",
    "update_interval": 2.0
}