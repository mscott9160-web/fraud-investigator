from fraud_investigator.baseline.rules import decide


def stats(**overrides: object) -> dict[str, object]:
    baseline: dict[str, object] = {
        "insufficient_history": False,
        "amount_z_score": 0.1,
        "velocity_1h": 0,
        "new_device": False,
        "new_email": False,
        "new_address": False,
    }
    return baseline | overrides


def test_rules_escalate_insufficient_history_even_at_low_score() -> None:
    result = decide(0.01, 0.44, stats(insufficient_history=True))

    assert result["decision"] == "ESCALATE"


def test_rules_escalate_high_score() -> None:
    result = decide(0.44, 0.44, stats())

    assert result["decision"] == "ESCALATE"


def test_rules_escalate_gray_zone_with_two_anomaly_signals() -> None:
    result = decide(0.3, 0.44, stats(amount_z_score=3.0, new_device=True))

    assert result["decision"] == "ESCALATE"


def test_rules_clear_low_risk_case() -> None:
    result = decide(0.1, 0.44, stats())

    assert result["decision"] == "CLEAR"
