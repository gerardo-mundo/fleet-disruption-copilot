import os
from unittest.mock import MagicMock, patch
from uuid import uuid4

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import ToolException
from langgraph.checkpoint.memory import MemorySaver
from pydantic import Field

from fleet_copilot.agent import (
    _create_checkpointer,
    _get_checkpointer,
    build_dispatch_agent,
    evaluate_telemetry_event,
    resume_dispatch_approval,
)
from fleet_copilot.config import get_settings
from fleet_copilot.schemas import DisruptionAssessment, RecommendedAction, RiskLevel, TelemetryEvent
from fleet_copilot.tools import calculate_osrm_route, fetch_current_weather


@pytest.fixture
def tool_settings(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("CHECKPOINT_DATABASE_URL", "postgresql://localhost/test")
    saver = MemorySaver()
    monkeypatch.setattr("fleet_copilot.agent._get_checkpointer", lambda url: saver)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def event():
    return TelemetryEvent(
        vehicle_id="TRK-001",
        latitude=29.7604,
        longitude=-95.3698,
        speed_kmh=62.0,
        cargo_type="General Freight",
        destination_coords=(29.4241, -98.4936),
    )


thread_id = f"hazmat-weather-{uuid4()}"


def workflow_messages(names, *, failed=()):
    messages = [HumanMessage(content="Evaluate telemetry")]
    for index, name in enumerate(names):
        call_id = str(index)
        messages.extend([
            tool_call(name, {}, call_id),
            ToolMessage(content="result", tool_call_id=call_id, name=name,
                        status="error" if name in failed else "success"),
        ])
    messages.append(AIMessage(content="Assessment"))
    return messages


WORKFLOW = ["fetch_current_weather", "calculate_osrm_route", "lookup_fleet_sop"]


def test_osrm_swaps_lat_lon_to_lon_lat(tool_settings):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "code": "Ok",
        "routes": [{"distance": 62500.0, "duration": 3600.0}],
    }
    mock_response.raise_for_status.return_value = None

    with patch("httpx.Client.get", return_value=mock_response) as mock_get:
        result = calculate_osrm_route.invoke(
            {
                "origin_lat": 16.7370,
                "origin_lon": -92.6376,
                "dest_lat": 16.7516,
                "dest_lon": -93.1030,
            }
        )

    called_url = mock_get.call_args[0][0]
    assert "-92.6376,16.737;-93.103,16.7516" in called_url
    assert result == {"distance_km": 62.5, "baseline_duration_minutes": 60.0}


def test_weather_tool_raises_connection_error_on_timeout(tool_settings):
    with patch("httpx.Client.get", side_effect=httpx.ConnectTimeout("timed out")):
        with pytest.raises(ConnectionError, match="Open-Meteo network failure"):
            fetch_current_weather.invoke({"latitude": 29.7604, "longitude": -95.3698})


def test_evaluate_passes_telemetry_to_agent(event):
    assessment = DisruptionAssessment(
        vehicle_id=event.vehicle_id,
        risk_level=RiskLevel.LOW,
        recommended_action=RecommendedAction.CONTINUE_ROUTE,
        requires_human_approval=False,
        reasoning="Conditions are normal.",
        estimated_delay_minutes=0,
    )
    agent = MagicMock()
    messages = workflow_messages(WORKFLOW)
    agent.invoke.return_value = {"structured_response": assessment, "messages": messages}
    with patch("fleet_copilot.agent.build_dispatch_agent", return_value=agent) as build:
        output = evaluate_telemetry_event(event, thread_id=thread_id)

    build.assert_called_once()
    message = agent.invoke.call_args.args[0]["messages"][0]["content"]
    assert event.vehicle_id in message
    assert event.cargo_type in message
    assert agent.invoke.call_args.kwargs["config"] == {"configurable": {"thread_id": thread_id}}
    assert output == {
        "status": "completed",
        "thread_id": thread_id,
        "assessment": assessment,
        "messages": messages,
    }


@pytest.mark.parametrize("names", [
    [],
    WORKFLOW[:1],
    [WORKFLOW[1], WORKFLOW[0], WORKFLOW[2]],
    WORKFLOW[:2],
])
@pytest.mark.parametrize("resume", [False, True])
def test_incomplete_workflow_is_rejected(event, names, resume):
    assessment = DisruptionAssessment(
        vehicle_id=event.vehicle_id, risk_level="LOW", recommended_action="CONTINUE_ROUTE",
        requires_human_approval=False, reasoning="Normal.", estimated_delay_minutes=0,
    )
    agent = MagicMock()
    agent.invoke.return_value = {"structured_response": assessment, "messages": workflow_messages(names)}
    with patch("fleet_copilot.agent.build_dispatch_agent", return_value=agent):
        with pytest.raises(ValueError, match="required tool sequence"):
            if resume:
                resume_dispatch_approval(thread_id, approved=True)
            else:
                evaluate_telemetry_event(event, thread_id)


@pytest.mark.parametrize("names,failed,approval_required,valid", [
    (WORKFLOW, (), True, False),
    (WORKFLOW + ["request_dispatch_approval"], (), True, True),
    (WORKFLOW[:1] + ["request_dispatch_approval"], (WORKFLOW[0],), False, True),
    (WORKFLOW[:1], (WORKFLOW[0],), False, False),
    (WORKFLOW[:2] + ["request_dispatch_approval"], (WORKFLOW[1],), False, True),
    (["request_dispatch_approval"] + WORKFLOW, (), True, False),
])
def test_completion_requires_ordered_trace_and_approval(event, names, failed, approval_required, valid):
    assessment = DisruptionAssessment(
        vehicle_id=event.vehicle_id, risk_level="LOW", recommended_action="CONTINUE_ROUTE",
        requires_human_approval=approval_required, reasoning="Assessment.", estimated_delay_minutes=0,
    )
    agent = MagicMock()
    agent.invoke.return_value = {
        "structured_response": assessment,
        "messages": workflow_messages(names, failed=failed),
    }
    with patch("fleet_copilot.agent.build_dispatch_agent", return_value=agent):
        if valid:
            assert evaluate_telemetry_event(event, thread_id)["status"] == "completed"
        else:
            with pytest.raises(ValueError, match="Incomplete dispatch workflow"):
                resume_dispatch_approval(thread_id, approved=True)


def test_previous_event_trace_cannot_satisfy_current_event(event):
    assessment = DisruptionAssessment(
        vehicle_id=event.vehicle_id, risk_level="LOW", recommended_action="CONTINUE_ROUTE",
        requires_human_approval=False, reasoning="Normal.", estimated_delay_minutes=0,
    )
    agent = MagicMock()
    agent.invoke.return_value = {
        "structured_response": assessment,
        "messages": workflow_messages(WORKFLOW) + workflow_messages([]),
    }
    with patch("fleet_copilot.agent.build_dispatch_agent", return_value=agent):
        with pytest.raises(ValueError, match="required tool sequence"):
            evaluate_telemetry_event(event, thread_id)


@pytest.mark.parametrize("names", [
    ["fetch_current_weather", "calculate_osrm_route"],
    ["fetch_current_weather", "fetch_current_weather"],
    ["fetch_current_weather", "request_dispatch_approval"],
])
def test_parallel_calls_cannot_satisfy_sequential_steps(event, names):
    assessment = DisruptionAssessment(
        vehicle_id=event.vehicle_id, risk_level="LOW", recommended_action="CONTINUE_ROUTE",
        requires_human_approval=False, reasoning="Normal.", estimated_delay_minutes=0,
    )
    calls = [{"name": name, "args": {}, "id": str(i)} for i, name in enumerate(names)]
    messages = [
        HumanMessage(content="Evaluate telemetry"),
        AIMessage(content="", tool_calls=calls),
        *[ToolMessage(content="result", tool_call_id=call["id"]) for call in calls],
        *workflow_messages(["lookup_fleet_sop"])[1:],
    ]
    agent = MagicMock()
    agent.invoke.return_value = {"structured_response": assessment, "messages": messages}
    with patch("fleet_copilot.agent.build_dispatch_agent", return_value=agent):
        with pytest.raises(ValueError, match="required tool sequence"):
            evaluate_telemetry_event(event, thread_id)


def test_final_response_cannot_share_a_batch_with_workflow_tools(event):
    assessment = DisruptionAssessment(
        vehicle_id=event.vehicle_id, risk_level="LOW", recommended_action="CONTINUE_ROUTE",
        requires_human_approval=False, reasoning="Normal.", estimated_delay_minutes=0,
    )
    messages = workflow_messages(WORKFLOW)[:-1]
    messages.append(AIMessage(content="", tool_calls=[
        {"name": "DisruptionAssessment", "args": {}, "id": "assessment"},
        {"name": "fetch_current_weather", "args": {}, "id": "weather-again"},
    ]))
    agent = MagicMock()
    agent.invoke.return_value = {"structured_response": assessment, "messages": messages}
    with patch("fleet_copilot.agent.build_dispatch_agent", return_value=agent):
        with pytest.raises(ValueError, match="missing final response"):
            evaluate_telemetry_event(event, thread_id)


def test_evaluate_rejects_sensitive_reroute_without_recorded_approval(event):
    event.cargo_type = "Perishable Pharma"
    assessment = DisruptionAssessment(
        vehicle_id=event.vehicle_id,
        risk_level=RiskLevel.MEDIUM,
        recommended_action=RecommendedAction.REROUTE_REQUIRED,
        requires_human_approval=False,
        reasoning="The route should be changed.",
        estimated_delay_minutes=30,
    )
    agent = MagicMock()
    agent.invoke.return_value = {"structured_response": assessment, "messages": []}

    with (
        patch("fleet_copilot.agent.build_dispatch_agent", return_value=agent),
        pytest.raises(ValueError, match="requires human approval"),
    ):
        evaluate_telemetry_event(event, thread_id=thread_id)


def test_evaluate_requires_recorded_approval_for_sensitive_reroute(event):
    event.cargo_type = "Hazmat"
    assessment = DisruptionAssessment(
        vehicle_id=event.vehicle_id,
        risk_level=RiskLevel.MEDIUM,
        recommended_action=RecommendedAction.REROUTE_REQUIRED,
        requires_human_approval=True,
        reasoning="The route should be changed after dispatcher review.",
        estimated_delay_minutes=30,
    )
    agent = MagicMock()
    agent.invoke.return_value = {
        "structured_response": assessment,
        "messages": workflow_messages(WORKFLOW + ["request_dispatch_approval"]),
    }

    with patch("fleet_copilot.agent.build_dispatch_agent", return_value=agent):
        output = evaluate_telemetry_event(event, thread_id=thread_id)

    assert output["assessment"] is assessment


def test_evaluate_rejects_approval_flag_without_recorded_approval(event):
    assessment = DisruptionAssessment(
        vehicle_id=event.vehicle_id,
        risk_level=RiskLevel.HIGH,
        recommended_action=RecommendedAction.REDUCE_SPEED,
        requires_human_approval=True,
        reasoning="High risk conditions require dispatcher review.",
        estimated_delay_minutes=15,
    )
    agent = MagicMock()
    agent.invoke.return_value = {"structured_response": assessment, "messages": []}

    with (
        patch("fleet_copilot.agent.build_dispatch_agent", return_value=agent),
        pytest.raises(ValueError, match="completed dispatch approval"),
    ):
        evaluate_telemetry_event(event, thread_id=thread_id)


def test_dispatch_agent_exposes_workflow_tools(tool_settings):
    with (
        patch("fleet_copilot.agent.ChatGoogleGenerativeAI"),
        patch("fleet_copilot.agent.create_agent") as create,
    ):
        build_dispatch_agent()

    assert {tool.name for tool in create.call_args.kwargs["tools"]} == {
        "fetch_current_weather",
        "calculate_osrm_route",
        "lookup_fleet_sop",
        "request_dispatch_approval",
    }


def test_dispatch_checkpointer_requires_database():
    with pytest.raises(ValueError, match="CHECKPOINT_DATABASE_URL"):
        _get_checkpointer(None)


def test_dispatch_checkpointer_closes_pool_on_setup_failure():
    pool = MagicMock()
    _create_checkpointer.cache_clear()
    try:
        with (
            patch("fleet_copilot.agent.ConnectionPool", return_value=pool),
            patch("fleet_copilot.agent.PostgresSaver") as saver,
            pytest.raises(RuntimeError, match="setup failed"),
        ):
            saver.return_value.setup.side_effect = RuntimeError("setup failed")
            _get_checkpointer("postgresql://localhost/test")
        pool.close.assert_called_once()
    finally:
        _create_checkpointer.cache_clear()


class RecordingChatModel(FakeMessagesListChatModel):
    seen_messages: list[list[BaseMessage]] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen_messages.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def tool_call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.mark.parametrize("approved", [True, False])
def test_agent_validates_trace_after_real_interrupt_and_resume(tool_settings, event, approved):
    model = RecordingChatModel(responses=[
        tool_call("fetch_current_weather", {"latitude": event.latitude, "longitude": event.longitude}, "weather"),
        tool_call("calculate_osrm_route", {
            "origin_lat": event.latitude, "origin_lon": event.longitude,
            "dest_lat": event.destination_coords[0], "dest_lon": event.destination_coords[1],
        }, "route"),
        tool_call("lookup_fleet_sop", {"query": "general freight weather"}, "sop"),
        tool_call("request_dispatch_approval", {
            "vehicle_id": event.vehicle_id, "reason": "High risk.", "proposed_action": "IMMEDIATE_STOP",
            "estimated_delay_minutes": 0,
        }, "approval"),
        tool_call("DisruptionAssessment", {
            "vehicle_id": event.vehicle_id, "risk_level": "HIGH", "recommended_action": "IMMEDIATE_STOP",
            "requires_human_approval": True, "reasoning": "Dispatcher decision recorded.",
            "estimated_delay_minutes": 0,
        }, "assessment"),
    ])
    current_thread = str(uuid4())
    with (
        patch("fleet_copilot.agent.ChatGoogleGenerativeAI", return_value=model),
        patch("fleet_copilot.agent.fetch_current_weather.func", new=lambda **kwargs: {"condition_summary": "Storm"}),
        patch("fleet_copilot.agent.calculate_osrm_route.func", new=lambda **kwargs: {"distance_km": 10}),
        patch("fleet_copilot.agent.lookup_fleet_sop.func", new=lambda **kwargs: "Stop"),
    ):
        assert evaluate_telemetry_event(event, current_thread)["status"] == "interrupted"
        result = resume_dispatch_approval(current_thread, approved=approved, dispatcher_note="Decision")

    assert result["status"] == "completed"
    assert result["assessment"].requires_human_approval is True


@pytest.mark.skipif(
    not os.environ.get("TEST_CHECKPOINT_DATABASE_URL"),
    reason="TEST_CHECKPOINT_DATABASE_URL is not configured",
)
def test_dispatch_checkpoint_survives_new_database_connection(tool_settings, event, monkeypatch):
    database_url = os.environ["TEST_CHECKPOINT_DATABASE_URL"]
    monkeypatch.setenv("CHECKPOINT_DATABASE_URL", database_url)
    monkeypatch.setattr("fleet_copilot.agent._get_checkpointer", _get_checkpointer)
    get_settings.cache_clear()
    _create_checkpointer.cache_clear()
    model = RecordingChatModel(responses=[
        tool_call("fetch_current_weather", {"latitude": event.latitude, "longitude": event.longitude}, "weather"),
        tool_call("calculate_osrm_route", {
            "origin_lat": event.latitude, "origin_lon": event.longitude,
            "dest_lat": event.destination_coords[0], "dest_lon": event.destination_coords[1],
        }, "route"),
        tool_call("lookup_fleet_sop", {"query": "general freight weather"}, "sop"),
        tool_call("request_dispatch_approval", {
            "vehicle_id": event.vehicle_id, "reason": "High risk.", "proposed_action": "IMMEDIATE_STOP",
            "estimated_delay_minutes": 0,
        }, "approval"),
        tool_call("DisruptionAssessment", {
            "vehicle_id": event.vehicle_id, "risk_level": "HIGH", "recommended_action": "IMMEDIATE_STOP",
            "requires_human_approval": True, "reasoning": "Dispatcher decision recorded.",
            "estimated_delay_minutes": 0,
        }, "assessment"),
    ])
    current_thread = str(uuid4())
    saver = None
    try:
        with (
            patch("fleet_copilot.agent.ChatGoogleGenerativeAI", return_value=model),
            patch("fleet_copilot.agent.fetch_current_weather.func", new=lambda **kwargs: {"condition_summary": "Storm"}),
            patch("fleet_copilot.agent.calculate_osrm_route.func", new=lambda **kwargs: {"distance_km": 10}),
            patch("fleet_copilot.agent.lookup_fleet_sop.func", new=lambda **kwargs: "Stop"),
        ):
            saver = _get_checkpointer(database_url)
            assert evaluate_telemetry_event(event, current_thread)["status"] == "interrupted"
            saver.conn.close()
            _create_checkpointer.cache_clear()
            saver = _get_checkpointer(database_url)
            assert resume_dispatch_approval(current_thread, approved=True)["status"] == "completed"
    finally:
        if saver is not None and not saver.conn.closed:
            saver.delete_thread(current_thread)
            saver.conn.close()
        _create_checkpointer.cache_clear()


def test_agent_can_resume_after_exhausted_weather_lookup(tool_settings, event):
    model = RecordingChatModel(responses=[
        tool_call("fetch_current_weather", {"latitude": event.latitude, "longitude": event.longitude}, "weather"),
        tool_call("request_dispatch_approval", {
            "vehicle_id": event.vehicle_id, "reason": "Weather unavailable.", "proposed_action": "IMMEDIATE_STOP",
            "estimated_delay_minutes": 0,
        }, "approval"),
        tool_call("DisruptionAssessment", {
            "vehicle_id": event.vehicle_id, "risk_level": "LOW", "recommended_action": "IMMEDIATE_STOP",
            "requires_human_approval": True, "reasoning": "Dispatcher decision recorded.",
            "estimated_delay_minutes": 0,
        }, "assessment"),
    ])

    def failed_weather(**kwargs):
        raise ConnectionError("network unavailable")

    current_thread = str(uuid4())
    with (
        patch("fleet_copilot.agent.ChatGoogleGenerativeAI", return_value=model),
        patch("fleet_copilot.agent.fetch_current_weather.func", new=failed_weather),
        patch("langchain.agents.middleware.tool_retry.time.sleep"),
    ):
        assert evaluate_telemetry_event(event, current_thread)["status"] == "interrupted"
        assert resume_dispatch_approval(current_thread, approved=False)["status"] == "completed"


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("fetch_current_weather", {"latitude": 29.7604, "longitude": -95.3698}),
        ("calculate_osrm_route", {
            "origin_lat": 29.7604, "origin_lon": -95.3698,
            "dest_lat": 29.4241, "dest_lon": -98.4936,
        }),
    ],
)
@pytest.mark.parametrize("exhausted", [False, True])
def test_agent_retries_lookup_and_escalates_when_exhausted(tool_settings, event, tool_name, arguments, exhausted):
    first_response = tool_call(tool_name, arguments, "lookup")
    if exhausted:
        next_response = tool_call("request_dispatch_approval", {
            "vehicle_id": event.vehicle_id,
            "reason": "Lookup failed after retries.",
            "proposed_action": "IMMEDIATE_STOP",
            "estimated_delay_minutes": 0,
        }, "approval")
        lookup = MagicMock(side_effect=ConnectionError("network unavailable"))
    else:
        next_response = tool_call("DisruptionAssessment", {
            "vehicle_id": event.vehicle_id,
            "risk_level": "LOW",
            "recommended_action": "CONTINUE_ROUTE",
            "requires_human_approval": False,
            "reasoning": "Conditions are normal.",
            "estimated_delay_minutes": 0,
        }, "assessment")
        lookup = MagicMock(side_effect=[TimeoutError("timeout"), {"result": "available"}])

    weather_args = {"latitude": event.latitude, "longitude": event.longitude}
    route_args = {
        "origin_lat": event.latitude, "origin_lon": event.longitude,
        "dest_lat": event.destination_coords[0], "dest_lon": event.destination_coords[1],
    }
    responses = []
    if tool_name == "calculate_osrm_route":
        responses.append(tool_call("fetch_current_weather", weather_args, "weather"))
    responses.append(first_response)
    if not exhausted:
        if tool_name == "fetch_current_weather":
            responses.append(tool_call("calculate_osrm_route", route_args, "route"))
        responses.append(tool_call("lookup_fleet_sop", {"query": "general freight weather"}, "sop"))
    responses.append(next_response)
    model = RecordingChatModel(responses=responses)
    target = f"fleet_copilot.agent.{tool_name}.func"

    def mock_lookup(**kwargs):
        return lookup(**kwargs)

    with (
        patch("fleet_copilot.agent.ChatGoogleGenerativeAI", return_value=model),
        patch("fleet_copilot.agent.fetch_current_weather.func", new=lambda **kwargs: {"condition_summary": "Clear"}),
        patch("fleet_copilot.agent.calculate_osrm_route.func", new=lambda **kwargs: {"distance_km": 10}),
        patch("fleet_copilot.agent.lookup_fleet_sop.func", new=lambda **kwargs: "General freight SOP"),
        patch(target, new=mock_lookup),
        patch("langchain.agents.middleware.tool_retry.time.sleep") as sleep,
    ):
        output = evaluate_telemetry_event(event, thread_id=str(uuid4()))

    assert lookup.call_count == (3 if exhausted else 2)
    assert sleep.call_count == (2 if exhausted else 1)
    tool_messages = [
        message for message in model.seen_messages[-1]
        if isinstance(message, ToolMessage) and message.tool_call_id == "lookup"
    ]
    assert len(tool_messages) == 1
    if exhausted:
        assert tool_messages[0].status == "error"
        assert "network unavailable" in tool_messages[0].content
        assert output["status"] == "interrupted"
        assert output["interrupt_payload"]["vehicle_id"] == event.vehicle_id
    else:
        assert tool_messages[0].status == "success"
        assert output["status"] == "completed"
        assert isinstance(output["assessment"], DisruptionAssessment)


def test_agent_does_not_retry_non_transient_tool_errors(tool_settings, event):
    model = RecordingChatModel(responses=[
        tool_call("fetch_current_weather", {"latitude": event.latitude, "longitude": event.longitude}, "weather"),
    ])
    lookup = MagicMock(side_effect=ToolException("bad response"))

    def mock_lookup(**kwargs):
        return lookup(**kwargs)

    with (
        patch("fleet_copilot.agent.ChatGoogleGenerativeAI", return_value=model),
        patch("fleet_copilot.agent.fetch_current_weather.func", new=mock_lookup),
        patch("langchain.agents.middleware.tool_retry.time.sleep") as sleep,
        pytest.raises(ToolException, match="bad response"),
    ):
        evaluate_telemetry_event(event, thread_id=str(uuid4()))

    assert lookup.call_count == 1
    sleep.assert_not_called()


@pytest.mark.integration
def test_live_agent_route_evaluation():
    event = TelemetryEvent(
        vehicle_id="TRK-001",
        latitude=29.7604,
        longitude=-95.3698,
        speed_kmh=62.0,
        cargo_type="General Freight",
        destination_coords=(29.4241, -98.4936),
    )
    output = evaluate_telemetry_event(event, thread_id=thread_id)

    assert isinstance(output["assessment"], DisruptionAssessment)
