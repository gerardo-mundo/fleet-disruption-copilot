"""Tests for LCEL pipelines."""

import pytest
from langchain_core.runnables import RunnableLambda

from fleet_copilot.chains import build_risk_assessment_chain
from fleet_copilot.schemas import (
    DisruptionAssessment,
    RecommendedAction,
    RiskLevel,
    TelemetryEvent,
    WeatherSnapshot,
)


def test_build_risk_assessment_chain_parses_structured_llm_output_without_network(monkeypatch: pytest.MonkeyPatch):
    class FakeChatGoogleGenerativeAI:
        def __init__(self, *args, **kwargs):
            pass

        def with_structured_output(self, schema):
            payload = {
                "vehicle_id": "TRK-001",
                "risk_level": "HIGH",
                "recommended_action": "REROUTE_REQUIRED",
                "requires_human_approval": True,
                "reasoning": "Severe crosswinds and heavy rain for sensitive cargo.",
                "estimated_delay_minutes": 55,
            }
            return RunnableLambda(lambda _: schema.model_validate(payload))

    monkeypatch.setattr("fleet_copilot.chains.ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    chain = build_risk_assessment_chain()
    result = chain.invoke({"telemetry_json": "{}", "weather_json": "{}"})

    assert isinstance(result, DisruptionAssessment)
    assert result.risk_level == RiskLevel.HIGH
    assert result.recommended_action == RecommendedAction.REROUTE_REQUIRED
    assert result.requires_human_approval is True


def build_risk_assessment_chain_flags_severe_pharma_storm_for_human_approval():
    telemetry = TelemetryEvent(
        vehicle_id="PHARMA-77",
        latitude=29.7604,
        longitude=-95.3698,
        speed_kmh=62.0,
        cargo_type="Perishable Pharma",
        destination_coords=(29.4241, -98.4936),
    )
    weather = WeatherSnapshot(
        temperature_c=17.0,
        precipitation_mm=28.0,
        wind_speed_kmh=92.0,
        weather_code="SEVERE_STORM",
        condition_summary="Severe thunderstorm with strong gusts and heavy rain",
    )

    chain = build_risk_assessment_chain()
    result = chain.invoke(
        {
            "telemetry_json": telemetry.model_dump_json(),
            "weather_json": weather.model_dump_json(),
        }
    )

    allowed_risk_levels = {RiskLevel.HIGH}
    if hasattr(RiskLevel, "CRITICAL"):
        allowed_risk_levels.add(getattr(RiskLevel, "CRITICAL"))

    assert result.risk_level in allowed_risk_levels
    assert result.requires_human_approval is True


build_risk_assessment_chain_parses_structured_llm_output_without_network.__test__ = True
build_risk_assessment_chain_flags_severe_pharma_storm_for_human_approval.__test__ = True
build_risk_assessment_chain_flags_severe_pharma_storm_for_human_approval = pytest.mark.integration(
    build_risk_assessment_chain_flags_severe_pharma_storm_for_human_approval
)
