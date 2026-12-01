import numpy as np

from fraud_investigator.tools.score import contribution_drivers


def test_contribution_drivers_returns_five_strongest_non_bias_features() -> None:
    features = ["A", "B", "C", "D", "E", "F"]
    contributions = np.array([0.1, -0.9, 0.3, -0.2, 0.7, 0.4, 2.0])

    result = contribution_drivers(features, contributions)

    assert [driver["feature"] for driver in result] == ["B", "E", "F", "C", "D"]
    assert all(driver["feature"] != "bias" for driver in result)
