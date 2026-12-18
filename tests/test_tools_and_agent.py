from unittest.mock import MagicMock, patch
import httpx
import pytest
from langchain_core.tools import ToolException

from fleet_copilot.agent import build_dispatch_agent, evaluate_telemetry_event
from fleet_copilot.config import get_settings
from fleet_copilot.schemas import DisruptionAssessment, RecommendedAction, RiskLevel, TelemetryEvent
from fleet_copilot.tools import calculate_osrm_route, fetch_current_weather


@pytest.fixture
def tool_settings(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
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


def test_evaluate_calls_both_tools_before_agent(event):
    assessment = DisruptionAssessment(
        vehicle_id=event.vehicle_id,
        risk_level=RiskLevel.LOW,
        recommended_action=RecommendedAction.CONTINUE_ROUTE,
        requires_human_approval=False,
        reasoning="Conditions are normal.",
        estimated_delay_minutes=0,
    )
    agent = MagicMock()
    agent.invoke.return_value = {"structured_response": assessment, "messages": ["trace"]}
    with (
        patch("fleet_copilot.agent.fetch_current_weather") as weather,
        patch("fleet_copilot.agent.calculate_osrm_route") as route,
        patch("fleet_copilot.agent.build_dispatch_agent", return_value=agent) as build,
    ):
        weather.invoke.return_value = {"wind_speed_kmh": 20}
        route.invoke.return_value = {"baseline_duration_minutes": 60}
        output = evaluate_telemetry_event(event)

    weather.invoke.assert_called_once_with({"latitude": event.latitude, "longitude": event.longitude})
    route.invoke.assert_called_once_with({
        "origin_lat": event.latitude,
        "origin_lon": event.longitude,
        "dest_lat": event.destination_coords[0],
        "dest_lon": event.destination_coords[1],
    })
    build.assert_called_once()
    message = agent.invoke.call_args.args[0]["messages"][0]["content"]
    assert '"wind_speed_kmh": 20' in message
    assert '"baseline_duration_minutes": 60' in message
    assert output == {"assessment": assessment, "messages": ["trace"]}


def test_dispatch_agent_does_not_expose_lookup_tools(tool_settings):
    with (
        patch("fleet_copilot.agent.ChatGoogleGenerativeAI"),
        patch("fleet_copilot.agent.create_agent") as create,
    ):
        build_dispatch_agent()

    assert create.call_args.kwargs["tools"] == []


def test_evaluate_retries_transient_failure_before_invoking_agent(event):
    with (
        patch("fleet_copilot.agent.fetch_current_weather") as weather,
        patch("fleet_copilot.agent.calculate_osrm_route") as route,
        patch("fleet_copilot.agent.time.sleep") as sleep,
        patch("fleet_copilot.agent.build_dispatch_agent") as build,
    ):
        weather.invoke.side_effect = [TimeoutError("timeout"), {"wind_speed_kmh": 20}]
        route.invoke.return_value = {"baseline_duration_minutes": 60}

        def build_after_lookups():
            assert weather.invoke.call_count == 2
            route.invoke.assert_called_once()
            return MagicMock(invoke=MagicMock(return_value={"structured_response": "assessment", "messages": []}))

        build.side_effect = build_after_lookups
        output = evaluate_telemetry_event(event)

    sleep.assert_called_once_with(0.5)
    assert output["assessment"] == "assessment"


@pytest.mark.parametrize("failed_lookup", ["weather", "route"])
def test_evaluate_escalates_after_network_retries(event, failed_lookup):
    with (
        patch("fleet_copilot.agent.fetch_current_weather") as weather,
        patch("fleet_copilot.agent.calculate_osrm_route") as route,
        patch("fleet_copilot.agent.time.sleep") as sleep,
        patch("fleet_copilot.agent.build_dispatch_agent") as build,
    ):
        weather.invoke.return_value = {"wind_speed_kmh": 20}
        route.invoke.return_value = {"baseline_duration_minutes": 60}
        failed_tool = weather.invoke if failed_lookup == "weather" else route.invoke
        failed_tool.side_effect = ConnectionError("network unavailable")
        output = evaluate_telemetry_event(event)

    assert failed_tool.call_count == 3
    assert sleep.call_count == 2
    if failed_lookup == "weather":
        route.invoke.assert_not_called()
    build.assert_not_called()
    assessment = output["assessment"]
    assert assessment.risk_level == RiskLevel.HIGH
    assert assessment.recommended_action == RecommendedAction.IMMEDIATE_STOP
    assert assessment.requires_human_approval is True
    assert failed_lookup in assessment.reasoning
    assert "blind spot" in assessment.reasoning
    assert assessment.estimated_delay_minutes is None
    assert output["messages"] == []


def test_evaluate_escalates_on_tool_error_without_retry(event):
    with (
        patch("fleet_copilot.agent.fetch_current_weather") as weather,
        patch("fleet_copilot.agent.build_dispatch_agent") as build,
    ):
        weather.invoke.side_effect = ToolException("bad response")
        output = evaluate_telemetry_event(event)

    weather.invoke.assert_called_once()
    build.assert_not_called()
    assert output["assessment"].requires_human_approval is True
    assert output["assessment"].estimated_delay_minutes is None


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

    output = evaluate_telemetry_event(event)

    assert isinstance(output["assessment"], DisruptionAssessment)
