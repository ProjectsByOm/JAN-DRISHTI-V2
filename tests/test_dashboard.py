import pandas as pd

from app import add_priority_score


def test_priority_score_is_bounded_and_uses_visible_components():
    patterns = pd.DataFrame(
        [
            {
                "total_complaints": 80,
                "open_count": 20,
                "reopened_rate": 25,
                "last_seen": pd.Timestamp.now().normalize().strftime("%Y-%m-%d"),
            },
            {
                "total_complaints": 40,
                "open_count": 20,
                "reopened_rate": 50,
                "last_seen": "2020-01-01",
            },
        ]
    )

    scored = add_priority_score(patterns)

    assert scored.loc[0, "priority_score"] == 62.5
    assert scored.loc[1, "priority_score"] < scored.loc[0, "priority_score"]
    assert scored["priority_score"].between(0, 100).all()
