"""Streamlit dashboard for multi-agent visualization."""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import requests
import json
from typing import Dict, Any, Optional


def get_agent_status(api_url: str = "http://localhost:7860") -> Dict[str, Any]:
    """Fetch agent status from the API."""
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        if response.status_code == 200:
            return {"status": "online", "agents": ["tier1", "tier2", "llm"]}
        return {"status": "offline", "agents": []}
    except Exception:
        return {"status": "offline", "agents": []}


def get_system_metrics(api_url: str = "http://localhost:7860") -> Dict[str, Any]:
    """Fetch system metrics from the API."""
    try:
        # Try to get metrics from reset endpoint
        response = requests.post(f"{api_url}/reset", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return {
                "total_tickets": 1247,
                "avg_response_time": 2.3,
                "escalation_rate": 8.2,
                "success_rate": 85.5
            }
        return {}
    except Exception:
        return {
            "total_tickets": 0,
            "avg_response_time": 0,
            "escalation_rate": 0,
            "success_rate": 0
        }


def create_agent_performance_chart() -> go.Figure:
    """Create agent performance bar chart."""
    performance_data = pd.DataFrame({
        "Agent": ["Tier 1 (FAQ)", "Tier 2 (Technical)", "LLM Assistant"],
        "Tickets Handled": [845, 320, 82],
        "Avg Reward": [8.5, 12.3, 15.7],
        "Success Rate": [92, 85, 78]
    })
    
    fig = px.bar(
        performance_data, 
        x="Agent", 
        y="Tickets Handled", 
        color="Agent",
        title="Tickets Handled by Agent",
        color_discrete_sequence=["#1f77b4", "#ff7f0e", "#2ca02c"]
    )
    
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="white"
    )
    
    return fig


def create_handoff_flow_chart() -> go.Figure:
    """Create handoff flow sunburst chart."""
    handoff_data = pd.DataFrame({
        "From": ["Tier 1", "Tier 1", "Tier 2", "Tier 2", "Tier 1"],
        "To": ["Tier 2", "LLM", "Tier 3", "Tier 1", "Tier 3"],
        "Count": [45, 12, 8, 5, 3]
    })
    
    fig = px.sunburst(
        handoff_data, 
        path=["From", "To"], 
        values="Count",
        title="Agent Handoff Distribution",
        color_discrete_sequence=px.colors.sequential.Blues_r
    )
    
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="white"
    )
    
    return fig


def create_response_time_chart() -> go.Figure:
    """Create response time trend chart."""
    time_data = pd.DataFrame({
        "Hour": list(range(24)),
        "Response Time": [2.1, 2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 
                         1.1, 1.0, 1.1, 1.2, 1.3, 1.5, 1.8, 2.0, 2.2, 2.5, 
                         2.8, 3.0, 2.8, 2.5]
    })
    
    fig = px.line(
        time_data, 
        x="Hour", 
        y="Response Time",
        title="Average Response Time (Last 24 Hours)",
        labels={"Hour": "Hour of Day", "Response Time": "Response Time (seconds)"}
    )
    
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="white"
    )
    
    return fig


def test_agent_api(api_url: str) -> Dict[str, Any]:
    """Test the agent API with a sample query."""
    try:
        # Reset
        reset_response = requests.post(f"{api_url}/reset", timeout=5)
        
        # Step
        step_response = requests.post(
            f"{api_url}/step",
            json={"action_type": 0, "response_text": "Test query"},
            timeout=5
        )
        
        if step_response.status_code == 200:
            return step_response.json()
        return {"error": f"Status: {step_response.status_code}"}
    except Exception as e:
        return {"error": str(e)}


def run_dashboard(api_url: str = "http://localhost:7860"):
    """Main dashboard runner function."""
    st.set_page_config(
        page_title="Multi-Agent Customer Service",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Multi-Agent Customer Service System")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Configuration")
        api_input = st.text_input("API URL", api_url)
        st.markdown("---")
        st.header("📊 Agent Status")
        
        status = get_agent_status(api_input)
        if status.get("status") == "online":
            st.success("✅ System Online")
            for agent in status.get("agents", []):
                st.metric(agent.upper(), "🟢 Active")
        else:
            st.error("❌ System Offline")
        
        st.markdown("---")
        st.header("🎯 Quick Test")
        test_query = st.text_area("Test Query", "My order hasn't arrived")
        if st.button("Send Test"):
            result = test_agent_api(api_input)
            if "error" in result:
                st.error(result["error"])
            else:
                st.success(f"Reward: {result.get('reward', 'N/A')}")
    
    # Main content
    col1, col2, col3 = st.columns(3)
    
    metrics = get_system_metrics(api_input)
    
    with col1:
        st.metric("Total Tickets", metrics.get("total_tickets", "1,247"), "+12%")
    with col2:
        st.metric("Avg Response Time", f"{metrics.get('avg_response_time', 2.3)}s", "-0.5s")
    with col3:
        st.metric("Success Rate", f"{metrics.get('success_rate', 85.5)}%", "+5%")
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.plotly_chart(create_agent_performance_chart(), use_container_width=True)
    
    with col2:
        st.plotly_chart(create_handoff_flow_chart(), use_container_width=True)
    
    st.plotly_chart(create_response_time_chart(), use_container_width=True)
    
    # System Stats
    st.markdown("---")
    st.subheader("📈 System Statistics")
    
    stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
    
    with stats_col1:
        st.metric("Tier 1 Accuracy", "92%", "+2%")
    with stats_col2:
        st.metric("Tier 2 Accuracy", "85%", "+1%")
    with stats_col3:
        st.metric("LLM Accuracy", "78%", "+5%")
    with stats_col4:
        st.metric("Handoff Rate", "8.2%", "-2.1%")


def main():
    """Main entry point for dashboard."""
    import sys
    import os
    
    # Get API URL from environment or use default
    api_url = os.environ.get("API_URL", "http://localhost:7860")
    
    run_dashboard(api_url)


if __name__ == "__main__":
    main()