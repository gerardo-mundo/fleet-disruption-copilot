"""Domain models and structured LLM outputs."""
from pydantic import BaseModel, Field, ValidationInfo, field_validator
from enum import Enum


class RiskLevel(str, Enum):
    """Risk levels for fleet disruption."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RecommendedAction(str, Enum):
    """Recommended actions for fleet disruption."""

    CONTINUE_ROUTE = "CONTINUE_ROUTE"
    REDUCE_SPEED = "REDUCE_SPEED"
    REROUTE_REQUIRED = "REROUTE_REQUIRED"
    IMMEDIATE_STOP = "IMMEDIATE_STOP"


class TelemetryEvent(BaseModel):
    """Telemetry event data model."""

    vehicle_id: str = Field(..., description="Unique identifier for the vehicle.")
    latitude: float = Field(..., description="Latitude of the vehicle's location.")
    longitude: float = Field(..., description="Longitude of the vehicle's location.")
    speed_kmh: float = Field(..., description="Speed of the vehicle in km/h.")
    cargo_type: str = Field(..., description="e.g., Perishable Pharma, General Freight, Hazmat")
    destination_coords: tuple[float, float] = Field(..., description="(lat, lon) of destination")


class WeatherSnapshot(BaseModel):
    """Weather snapshot data model."""

    temperature_c: float
    precipitation_mm: float
    wind_speed_kmh: float
    weather_code: str
    condition_summary: str


class DisruptionAssessment(BaseModel):
    """Disruption assessment data model."""

    vehicle_id: str
    risk_level: RiskLevel
    recommended_action: RecommendedAction
    requires_human_approval: bool = Field(..., description="Must be True if risk_level is HIGH or CRITICAL, or if rerouting Hazmat/Pharma.")
    reasoning: str = Field(..., max_length=400, description="Explanation of the assessment and recommended action.")
    estimated_delay_minutes: int | None = Field(..., ge=0, description="Estimated delay, or null when unavailable.")

    @field_validator("requires_human_approval")
    @classmethod
    def require_approval_for_high_risk(cls, value: bool, info: ValidationInfo) -> bool:
        return value or info.data.get("risk_level") in (RiskLevel.HIGH, RiskLevel.CRITICAL)
