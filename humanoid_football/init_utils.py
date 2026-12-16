"""Helpers for starting a stage from another run's weights (`train.py --init`)."""

COUNT_CAP = 100_000         # samples the old observation stats are worth after a restart
NEW_SLOT_VARIANCE = 0.1     # about the spread of a +-0.5 order


def soften_stats(vecnorm, slots, count_cap=COUNT_CAP):
    """Make the old observation statistics adapt fast to the new stage.

    The walker never saw a sideways order (its slot was always 0, variance
    ~0), so a new value there would be scaled by a tiny number. The slot gets a
    normal spread, and the sample count is capped so new data takes over in
    a few updates instead of being drowned by 80M old samples.
    """
    stats = vecnorm.obs_rms
    for slot in slots:
        stats.mean[slot] = 0.0
        stats.var[slot] = NEW_SLOT_VARIANCE
    stats.count = min(stats.count, count_cap)
