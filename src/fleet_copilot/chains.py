"""LCEL pipelines."""
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from fleet_copilot.config import get_settings
from fleet_copilot.schemas import (
    DisruptionAssessment,
    TelemetryEvent,
    WeatherSnapshot
)


def build_risk_assessment_chain():
    settings = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.google_api_key,
        temperature=0.0,
        max_retries=2
    )

    structured_llm = llm.with_structured_output(DisruptionAssessment)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an autonomous fleet dispatch risk analyzer. "
                "Evaluate vehicle telemetry against current weather conditions. "
                "Enforce strict safety rules: wind > 60 km/h or heavy precipitation (> 15 mm) "
                "with Perishable Pharma or Hazmat requires HIGH/CRITICAL risk and human approval.",
            ),
            (
                "human",
                "Analyze the following operational snapshot:\n"
                "Telemetry: {telemetry_json}\n"
                "Weather: {weather_json}",
            ),
        ]
    )

    return prompt | structured_llm


def assess_disruption(telemetry: TelemetryEvent, weather: WeatherSnapshot) -> DisruptionAssessment:
    """Assess the risk of disruption based on telemetry and weather data."""
    chain = build_risk_assessment_chain()
    return chain.invoke({
        "telemetry_json": telemetry.model_dump_json(),
        "weather_json": weather.model_dump_json()
    })
