"""Stateful agent and human-in-the-loop workflows."""
from functools import lru_cache
from threading import Lock

from langchain.agents import create_agent
from langchain.agents.middleware import ToolRetryMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from psycopg_pool import ConnectionPool

from fleet_copilot.config import get_settings
from fleet_copilot.schemas import DisruptionAssessment, RecommendedAction, RiskLevel, TelemetryEvent
from fleet_copilot.tools import calculate_osrm_route, fetch_current_weather, request_dispatch_approval
from fleet_copilot.retriever import lookup_fleet_sop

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

_CHECKPOINTER_LOCK = Lock()


@lru_cache(maxsize=1)
def _create_checkpointer(database_url: str) -> PostgresSaver:
    pool = ConnectionPool(
        conninfo=database_url,
        kwargs={"autocommit": True, "prepare_threshold": 0},
        min_size=1,
        open=True,
    )
    try:
        with pool.connection() as conn:
            conn.execute("SELECT pg_advisory_lock(1737742012)")
            try:
                PostgresSaver(conn).setup()
            finally:
                conn.execute("SELECT pg_advisory_unlock(1737742012)")
    except Exception:
        pool.close()
        raise
    return PostgresSaver(pool)


def _get_checkpointer(database_url: str | None) -> PostgresSaver:
    if not database_url:
        raise ValueError("CHECKPOINT_DATABASE_URL is required for dispatch checkpoints")
    with _CHECKPOINTER_LOCK:
        return _create_checkpointer(database_url)


def _validate_workflow(result: dict) -> None:
    """Reject assessments unsupported by this event's completed tool trace."""
    messages = result["messages"]
    start = next(
        (i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage)),
        None,
    )
    if start is None:
        raise ValueError("Incomplete dispatch workflow: missing telemetry message")

    required = ("fetch_current_weather", "calculate_osrm_route", "lookup_fleet_sop")
    step = 0
    failed_lookup = False
    failed_required_lookup = False
    approval_recorded = False
    pending = {}
    final_state = None
    final_has_tool_calls = False

    for message in messages[start + 1:]:
        if isinstance(message, AIMessage):
            final_state = (step, failed_lookup, approval_recorded, failed_required_lookup)
            final_has_tool_calls = any(
                call["name"] in (*required, "request_dispatch_approval")
                for call in message.tool_calls
            )
            pending = {
                call["id"]: (
                    call["name"],
                    step < len(required) and call["name"] == required[step],
                    step == len(required) or failed_required_lookup,
                )
                for call in message.tool_calls
            }
        elif isinstance(message, ToolMessage) and message.tool_call_id in pending:
            name, expected, approval_allowed = pending.pop(message.tool_call_id)
            if expected and step < len(required) and name == required[step] and message.status == "success":
                step += 1
            elif name in required[:2] and message.status == "error":
                failed_lookup = True
                failed_required_lookup |= expected
                approval_recorded = False
            elif name == "request_dispatch_approval" and approval_allowed and message.status == "success":
                approval_recorded = True

    if final_state is None or final_has_tool_calls:
        raise ValueError("Incomplete dispatch workflow: missing final response")
    step, failed_lookup, approval_recorded, failed_required_lookup = final_state
    if step != len(required) and not (failed_required_lookup and approval_recorded):
        raise ValueError("Incomplete dispatch workflow: required tool sequence not completed")
    if (failed_lookup or result["structured_response"].requires_human_approval) and not approval_recorded:
        raise ValueError("Incomplete dispatch workflow: dispatcher approval not recorded")


def _validate_approval_postcondition(
    assessment: DisruptionAssessment,
    messages: list,
    required: bool,
) -> None:
    if not required:
        return

    if not assessment.requires_human_approval:
        raise ValueError("This assessment requires human approval.")

    if not any(
        getattr(message, "name", None) == "request_dispatch_approval"
        and getattr(message, "status", None) == "success"
        for message in messages
    ):
        raise ValueError("A completed dispatch approval is required before returning this assessment.")


def build_dispatch_agent():
    """Builds a stateful agent for dispatching vehicles."""
    settings = get_settings()

    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        api_key=settings.google_api_key,
        temperature=0.0,
    )

    # Retry transient network/timeout errors with exponential backoff + jitter.
    # If retries are exhausted, on_failure="continue" sends the error text to the LLM
    # so it can apply our fallback escalation rule instead of crashing.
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
        tools=[fetch_current_weather,
               calculate_osrm_route,
               lookup_fleet_sop,
               request_dispatch_approval
               ],
        system_prompt=SYSTEM_PROMPT,
        middleware=[retry_middleware],
        response_format=DisruptionAssessment,
        checkpointer=_get_checkpointer(settings.checkpoint_database_url),
    )


def evaluate_telemetry_event(event: TelemetryEvent, thread_id: str) -> dict:
    """Starts an agent evaluation under a specific thread_id.
    Returns either:
    - {"status": "interrupted", "interrupt_payload": ..., "thread_id": ...} if waiting for human sign-off
    - {"status": "completed", "assessment": DisruptionAssessment, "messages": ...} if finished autonomously
    """
    agent = build_dispatch_agent()
    config = {"configurable": {"thread_id": thread_id}}

    user_message = (
        f"Evaluate active unit {event.vehicle_id}:\n"
        f"- Current Position: ({event.latitude}, {event.longitude})\n"
        f"- Destination: ({event.destination_coords[0]}, {event.destination_coords[1]})\n"
        f"- Current Speed: {event.speed_kmh} km/h\n"
        f"- Cargo Type: {event.cargo_type}"
    )

    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]}, config=config)

    if "__interrupt__" in result and result["__interrupt__"]:
        return {
            "status": "interrupted",
            "thread_id": thread_id,
            "interrupt_payload": result["__interrupt__"][0].value,
        }

    assessment = result["structured_response"]
    cargo_type = event.cargo_type.casefold()
    approval_required = (
        assessment.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
        or assessment.requires_human_approval
        or (
            assessment.recommended_action == RecommendedAction.REROUTE_REQUIRED
            and ("hazmat" in cargo_type or "pharma" in cargo_type)
        )
    )
    _validate_approval_postcondition(assessment, result["messages"], approval_required)
    _validate_workflow(result)
    return {
        "status": "completed",
        "thread_id": thread_id,
        "assessment": assessment,
        "messages": result["messages"],
    }


def resume_dispatch_approval(thread_id: str, approved: bool, dispatcher_note: str = "") -> dict:
    """Resumes a paused thread after a human dispatcher approves or rejects the action."""
    agent = build_dispatch_agent()
    config = {"configurable": {"thread_id": thread_id}}

    result = agent.invoke(
        Command(resume={"approved": approved, "note": dispatcher_note}),
        config=config,
    )

    if "__interrupt__" in result and result["__interrupt__"]:
        return {
            "status": "interrupted",
            "thread_id": thread_id,
            "interrupt_payload": result["__interrupt__"][0].value,
        }

    _validate_workflow(result)
    assessment = result["structured_response"]
    _validate_approval_postcondition(assessment, result["messages"], required=True)
    return {
        "status": "completed",
        "thread_id": thread_id,
        "assessment": assessment,
        "messages": result["messages"],
    }
