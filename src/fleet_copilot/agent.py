"""Stateful agent and human-in-the-loop workflows."""
from langchain.agents import create_agent
from langchain.agents.middleware import ToolRetryMiddleware
from langchain_google_genai import ChatGoogleGenerativeAI

from fleet_copilot.config import get_settings
from fleet_copilot.schemas import DisruptionAssessment, TelemetryEvent
from fleet_copilot.tools import calculate_osrm_route, fetch_current_weather


SYSTEM_PROMPT = """You are an Autonomous Fleet & Route Disruption Copilot.
When given a vehicle telemetry event:
1. Always call `fetch_current_weather` using the vehicle's current coordinates.
2. Always call `calculate_osrm_route` using the vehicle's current coordinates and destination coordinates.
3. Synthesize both results to produce a `DisruptionAssessment`.

Operational Safety Rules:
- Wind > 60 km/h or precipitation > 15 mm with 'Perishable Pharma' or 'Hazmat' cargo MUST be classified as HIGH or CRITICAL risk with `requires_human_approval=True`.
- If a tool reports a network outage after retries, do NOT guess weather or ETA—escalate `requires_human_approval=True` and note the telemetry blind spot in `reasoning`.
"""


def build_dispatch_agent():
    """Builds a stateful agent for dispatching vehicles."""
    settings = get_settings()

    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        api_key=settings.google_api_key,
        temperature=0.0,
    )

    retry_middleware = ToolRetryMiddleware(
        max_retries=2,
        retry_on=(ConnectionError, TimeoutError),
        backoff_factor=2.0,
        initial_delay=0.5,
        jitter=True,
        on_failure="continue",
    )

    return create_agent(
        model=llm,
        tools=[fetch_current_weather, calculate_osrm_route],
        system_prompt=SYSTEM_PROMPT,
        middleware=[retry_middleware],
        response_format=DisruptionAssessment,
    )


def evaluate_telemetry_event(event: TelemetryEvent) -> dict:
    """Runs the full agent loop and returns both the structured assessment and raw message trace."""
    agent = build_dispatch_agent()

    user_message = (
        f"Evaluate active unit {event.vehicle_id}:\n"
        f"- Current Position: ({event.latitude}, {event.longitude})\n"
        f"- Destination: ({event.destination_coords[0]}, {event.destination_coords[1]})\n"
        f"- Current Speed: {event.speed_kmh} km/h\n"
        f"- Cargo Type: {event.cargo_type}"
    )

    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    return {
        "assessment": result["structured_response"],
        "messages": result["messages"],
    }
