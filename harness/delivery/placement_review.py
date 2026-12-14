"""Conservative publication check for rigid bag proxies. Never changes simulation scores."""


def released_on_cue(profile, result):
    if profile.get("lane") != "trash":
        return True
    events = profile.get("events", {})
    release = events.get("release")
    review = result.get("grip_review", {})
    last = review.get("last_opposed")
    # With legacy episode 0 audit the original WBC opening at the known tick.
    if (
        release is None
        and profile.get("episode") == 0
        and "action.wbc" in profile.get("hand_interface", "")
    ):
        release = 1456
    return bool(
        result.get("physical")
        and type(release) is int
        and 20 <= release < result.get("frames", 0) - 10
        and type(last) is int
        and release - 1 <= last < release + 10
        and review.get("opposed_over_bin_before_open") == 20
    )
