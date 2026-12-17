"""Routing and weather API tools."""
import httpx
from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, Field

from fleet_copilot.config import get_settings


# 1. Strict Input Schemas (Compiled into JSON Schema for the LLM)
class WeatherLookupInput(BaseModel):
    latitude: float = Field(..., ge=-90, le=90, description="Current GPS latitude in decimal degrees.")
    longitude: float = Field(..., ge=-180, le=180, description="Current GPS longitude in decimal degrees.")


class RouteEstimateInput(BaseModel):
    origin_lat: float = Field(..., ge=-90, le=90, description="Vehicle current latitude.")
    origin_lon: float = Field(..., ge=-180, le=180, description="Vehicle current longitude.")
    dest_lat: float = Field(..., ge=-90, le=90, description="Destination latitude.")
    dest_lon: float = Field(..., ge=-180, le=180, description="Destination longitude.")


# 2. WMO Weather Code Mapper (Translates raw numeric codes into semantic text for the LLM)
WMO_CODE_MAP: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    51: "Light drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    75: "Heavy snow",
    80: "Rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
}


@tool("fetch_current_weather", args_schema=WeatherLookupInput)
def fetch_current_weather(latitude: float, longitude: float) -> dict:
    """Fetch real-time temperature, wind speed, precipitation, and weather condition at GPS coordinates.

    Call this tool first whenever evaluating route safety for a vehicle's current position.
    Returns temperature_c, wind_speed_kmh, precipitation_mm, weather_code, and condition_summary.
    """
    settings = get_settings()
    url = f"{settings.open_meteo_base_url}/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,precipitation,weather_code,wind_speed_10m",
        "wind_speed_unit": "kmh",
    }

    try:
        with httpx.Client(timeout=8.0) as client:
            response = client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        raise ToolException(f"Open-Meteo HTTP {exc.response.status_code}: {exc.response.text[:120]}") from exc
    except httpx.RequestError as exc:
        # Network/timeout errors will be intercepted by ToolRetryMiddleware
        raise ConnectionError(f"Open-Meteo network failure: {exc}") from exc

    current = data.get("current")
    if not current:
        raise ToolException("Open-Meteo response missing 'current' weather block.")

    code = int(current.get("weather_code", -1))
    return {
        "temperature_c": float(current["temperature_2m"]),
        "wind_speed_kmh": float(current["wind_speed_10m"]),
        "precipitation_mm": float(current["precipitation"]),
        "weather_code": code,
        "condition_summary": WMO_CODE_MAP.get(code, f"Weather code {code}"),
    }


@tool("calculate_osrm_route", args_schema=RouteEstimateInput)
def calculate_osrm_route(
    origin_lat: float,
    origin_lon: float,
    dest_lat: float,
    dest_lon: float,
) -> dict:
    """Calculate driving distance (km) and baseline ETA (minutes) between origin and destination coordinates.

    Call this tool to determine remaining travel time and distance before estimating weather-induced delays.
    """
    settings = get_settings()
    # CRITICAL: OSRM expects {longitude},{latitude} pairs separated by a semicolon
    coordinates = f"{origin_lon},{origin_lat};{dest_lon},{dest_lat}"
    url = f"{settings.osrm_base_url}/route/v1/driving/{coordinates}"
    params = {"overview": "false"}

    try:
        with httpx.Client(timeout=8.0) as client:
            response = client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        raise ToolException(f"OSRM HTTP {exc.response.status_code}") from exc
    except httpx.RequestError as exc:
        raise ConnectionError(f"OSRM network failure: {exc}") from exc

    if data.get("code") != "Ok" or not data.get("routes"):
        raise ToolException(f"OSRM could not find a drivable route (status={data.get('code')}).")

    primary_route = data["routes"][0]
    distance_km = round(primary_route["distance"] / 1000.0, 2)
    duration_minutes = round(primary_route["duration"] / 60.0, 1)

    return {
        "distance_km": distance_km,
        "baseline_duration_minutes": duration_minutes,
    }
