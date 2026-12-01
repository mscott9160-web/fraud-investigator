"""Rules-only implementation of the documented fraud decision policy."""


def decide(score: float, threshold: float, stats: dict[str, object]) -> dict[str, object]:
    """Return a deterministic CLEAR or ESCALATE decision from model score and comparison stats."""
    if stats["insufficient_history"]:
        return result("ESCALATE", "insufficient account history")
    if score >= threshold:
        return result("ESCALATE", "score meets the high-risk threshold")

    gray_zone = score >= threshold / 2
    anomaly_signals = sum(
        [
            abs(stats["amount_z_score"] or 0) >= 2,
            stats["velocity_1h"] >= 3,
            stats["new_device"] is True,
            stats["new_email"] is True,
            stats["new_address"] is True,
        ]
    )
    if gray_zone and anomaly_signals >= 2:
        return result("ESCALATE", f"gray-zone score with {anomaly_signals} anomaly signals")
    return result("CLEAR", "score and comparison statistics do not trigger escalation")


def result(decision: str, reason: str) -> dict[str, str]:
    """Return the stable rules-only output shape."""
    return {"decision": decision, "reason": reason}
