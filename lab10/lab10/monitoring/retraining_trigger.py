"""Implements the "3 consecutive drift-alert days" half of retraining_policy.md
as actual, testable logic (not just prose), and demonstrates it on a mock
7-day history: 2 scattered alerts (should NOT trigger) followed by 3 alerts
in a row (SHOULD trigger).
"""


def consecutive_alert_streak(daily_alerts):
    """Length of the current trailing run of True values."""
    streak = 0
    for alert in reversed(daily_alerts):
        if alert:
            streak += 1
        else:
            break
    return streak


def should_retrain(daily_alerts, streak_threshold=3):
    return consecutive_alert_streak(daily_alerts) >= streak_threshold


def demo():
    scenarios = {
        "scattered_alerts (days: T,F,T,F,F,F,F)": [True, False, True, False, False, False, False],
        "building_streak (days: F,F,F,F,T,T,T)": [False, False, False, False, True, True, True],
        "broken_streak (days: T,T,F,T,T,F,F)": [True, True, False, True, True, False, False],
    }
    for name, history in scenarios.items():
        streak = consecutive_alert_streak(history)
        trigger = should_retrain(history)
        print(f"{name}: trailing streak={streak}  retrain_triggered={trigger}")


if __name__ == "__main__":
    demo()
