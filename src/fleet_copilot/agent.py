"""Stateful agent and human-in-the-loop workflows."""
import json
import time

from langchain.agents import create_agent
from langchain_core.tools import ToolException
from langchain_google_genai import ChatGoogleGenerativeAI

from fleet_copilot.config import get_settings
from fleet_copilot.schemas import DisruptionAssessment, RecommendedAction, RiskLevel, TelemetryEvent
from fleet_copilot.tools import calculate_osrm_route, fetch_current_weather


SYSTEM_PROMPT = """You are an Autonomous Fleet & Route Disruption Copilot.
For every vehicle telemetry event, execute this workflow in order:
1. Call `fetch_current_weather` for the vehicle's current coordinates.
2. Call `calculate_osrm_route` between the current coordinates and destination.
3. Call `lookup_fleet_sop` with a query describing the cargo type and observed weather conditions.
4. Apply the retrieved SOP rules strictly:
   - If the SOP requires human approval (e.g., HIGH/CRITICAL risk, Hazmat in storm, or Pharma reroute),
     call `request_dispatch_approval` BEFORE generating your final `DisruptionAssessment`.
   - If the tool returns a human rejection or approval note, reflect it in your final `reasoning`.
   - If an external weather/routing tool fails after retries, do NOT guess—escalate to `request_dispatch_approval`.
"""


def build_dispatch_agent():
    """Builds a stateful agent for dispatching vehicles."""
    settings = get_settings()

    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        api_key=settings.google_api_key,
        temperature=0.0,
    )

    return create_agent(
        model=llm,
        tools=[],
        system_prompt=SYSTEM_PROMPT,
        response_format=DisruptionAssessment,
    )


def _invoke_with_retry(tool, arguments: dict) -> dict:
    for attempt in range(3):
        try:
            return tool.invoke(arguments)
        except (ConnectionError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(0.5 * (2 ** attempt))


def evaluate_telemetry_event(event: TelemetryEvent) -> dict:
    """Runs the full agent loop and returns both the structured assessment and raw message trace."""
    lookup = "weather"
    try:
        weather = _invoke_with_retry(fetch_current_weather, {
            "latitude": event.latitude,
            "longitude": event.longitude,
        })
        lookup = "route"
        route = _invoke_with_retry(calculate_osrm_route, {
            "origin_lat": event.latitude,
            "origin_lon": event.longitude,
            "dest_lat": event.destination_coords[0],
            "dest_lon": event.destination_coords[1],
        })
    except (ConnectionError, TimeoutError, ToolException):
        return {
            "assessment": DisruptionAssessment(
                vehicle_id=event.vehicle_id,
                risk_level=RiskLevel.HIGH,
                recommended_action=RecommendedAction.IMMEDIATE_STOP,
                requires_human_approval=True,
                reasoning=f"The {lookup} lookup failed, creating a telemetry blind spot; human review is required.",
                estimated_delay_minutes=None,
            ),
            "messages": [],
        }

    user_message = (
        f"Evaluate active unit {event.vehicle_id}:\n"
        f"- Current Position: ({event.latitude}, {event.longitude})\n"
        f"- Destination: ({event.destination_coords[0]}, {event.destination_coords[1]})\n"
        f"- Current Speed: {event.speed_kmh} km/h\n"
        f"- Cargo Type: {event.cargo_type}\n"
        f"- Current Weather: {json.dumps(weather)}\n"
        f"- Route: {json.dumps(route)}"
    )

    agent = build_dispatch_agent()
    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    return {
        "assessment": result["structured_response"],
        "messages": result["messages"],
    }
