from fraud_investigator.model.train import select_threshold


def test_select_threshold_uses_validation_precision_constraint() -> None:
    labels = [1, 1, 0, 0]
    scores = [0.9, 0.8, 0.7, 0.1]

    threshold = select_threshold(labels, scores, min_precision=0.8)

    assert threshold == 0.8


def test_select_threshold_uses_default_when_precision_cannot_be_met() -> None:
    labels = [1, 0, 0]
    scores = [0.9, 0.8, 0.7]

    assert select_threshold(labels, scores, min_precision=1.1) == 0.5
