from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from fleet_copilot import retriever
from fleet_copilot.agent import evaluate_telemetry_event, resume_dispatch_approval
from fleet_copilot.schemas import DisruptionAssessment, TelemetryEvent


def test_sop_retrieval_indexes_and_searches_documents(monkeypatch, tmp_path):
    sop = tmp_path / "sop.md"
    sop.write_text("# Fleet SOP\n\n## Hazmat\nStop during thunderstorms.\n", encoding="utf-8")
    monkeypatch.setattr(retriever, "SOP_PATH", sop)
    monkeypatch.setattr(retriever, "get_settings", lambda: SimpleNamespace(google_api_key="test-key"))
    monkeypatch.setattr(
        retriever,
        "GoogleGenerativeAIEmbeddings",
        lambda **kwargs: DeterministicFakeEmbedding(size=8),
    )
    retriever._get_vector_store.cache_clear()
    try:
        result = retriever.lookup_fleet_sop.invoke({"query": "Hazmat thunderstorm"})
    finally:
        retriever._get_vector_store.cache_clear()

    assert "Stop during thunderstorms." in result


@pytest.mark.integration
def test_hazmat_severe_weather_dispatch_approval():
    event = TelemetryEvent(
        vehicle_id="TRK-909",
        latitude=29.7604,
        longitude=-95.3698,
        speed_kmh=62.0,
        cargo_type="Hazmat",
        destination_coords=(29.4241, -98.4936),
    )
    thread_id = f"hazmat-weather-{uuid4()}"
    weather = {
        "wind_speed_kmh": 70.0,
        "precipitation_mm": 20.0,
        "weather_code": 95,
        "condition_summary": "Thunderstorm",
    }
    weather_calls = []

    def mock_weather(latitude, longitude):
        weather_calls.append((latitude, longitude))
        return weather

    with patch("fleet_copilot.agent.fetch_current_weather.func", new=mock_weather):
        result = evaluate_telemetry_event(event, thread_id=thread_id)

        assert result["status"] == "interrupted"
        assert "TRK-909" in str(result["interrupt_payload"])
        assert weather_calls == [(event.latitude, event.longitude)]

        resumed = resume_dispatch_approval(
            thread_id=thread_id,
            approved=True,
            dispatcher_note="Approved controlled reroute after reviewing the storm conditions.",
        )

    assert resumed["status"] == "completed"
    assert isinstance(resumed["assessment"], DisruptionAssessment)
