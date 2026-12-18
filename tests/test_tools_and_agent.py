from unittest.mock import MagicMock, patch
import httpx
import pytest

from fleet_copilot.agent import evaluate_telemetry_event
from fleet_copilot.schemas import DisruptionAssessment, TelemetryEvent
from fleet_copilot.tools import calculate_osrm_route, fetch_current_weather


def test_osrm_swaps_lat_lon_to_lon_lat():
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


def test_weather_tool_raises_connection_error_on_timeout():
    with patch("httpx.Client.get", side_effect=httpx.ConnectTimeout("timed out")):
        with pytest.raises(ConnectionError, match="Open-Meteo network failure"):
            fetch_current_weather.invoke({"latitude": 29.7604, "longitude": -95.3698})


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
