"""Tests for domain models."""

import pytest

from fleet_copilot.schemas import DisruptionAssessment


@pytest.mark.parametrize(
    ("risk_level", "approval", "expected"),
    [
        ("LOW", False, False),
        ("LOW", True, True),
        ("MEDIUM", False, False),
        ("MEDIUM", True, True),
        ("HIGH", False, True),
        ("HIGH", True, True),
        ("CRITICAL", False, True),
        ("CRITICAL", True, True),
    ],
)
def test_approval_for_risk_level(risk_level, approval, expected):
    assessment = DisruptionAssessment.model_validate(
        {
            "vehicle_id": "TRK-001",
            "risk_level": risk_level,
            "recommended_action": "CONTINUE_ROUTE",
            "requires_human_approval": approval,
            "reasoning": "Assessment.",
            "estimated_delay_minutes": 0,
        }
    )

    assert assessment.requires_human_approval is expected
