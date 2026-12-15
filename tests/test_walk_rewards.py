"""Speed-command walking rewards (recipe from mjlab's G1 walking task, 2026)."""
import numpy as np
import pytest

from humanoid_football import walk_rewards as wr


def test_perfect_speed_pays_full_and_half_a_metre_off_pays_little():
    assert wr.track(0.0, 0.25) == 1.0
    assert wr.track(0.5 ** 2, 0.25) == pytest.approx(np.exp(-1.0))


def test_standing_still_does_not_pay_when_told_to_walk():
    walk = wr.speed_reward((1.0, 0.0), 0.0, (1.0, 0.0), 0.0)
    stand = wr.speed_reward((0.0, 0.0), 0.0, (1.0, 0.0), 0.0)
    assert walk == pytest.approx(wr.LIN_WEIGHT + wr.ANG_WEIGHT)
    assert stand < 0.6 * walk      # still gets the turn-rate half


def test_standing_pays_fully_when_told_to_stand():
    still = wr.speed_reward((0.0, 0.0), 0.0, (0.0, 0.0), 0.0)
    assert still == pytest.approx(wr.LIN_WEIGHT + wr.ANG_WEIGHT)


def test_sideways_drift_counts_as_speed_error():
    straight = wr.speed_reward((1.0, 0.0), 0.0, (1.0, 0.0), 0.0)
    drift = wr.speed_reward((1.0, 0.5), 0.0, (1.0, 0.0), 0.0)
    assert drift < straight


def test_upright_reward_falls_with_tilt():
    assert wr.upright_reward(1.0) == pytest.approx(wr.UPRIGHT_WEIGHT)
    assert wr.upright_reward(np.cos(np.radians(30))) < 0.5 * wr.UPRIGHT_WEIGHT
    assert wr.upright_reward(np.cos(np.radians(70))) < 0.05


NAMES = ["waist_y", "shoulder_y_l", "hip_y_l", "knee_y_l", "ankle_x_l"]


def test_pose_reward_is_full_at_default_pose_and_drops_when_far():
    q = np.zeros(len(NAMES))
    stand = wr.pose_std(NAMES, walking=False)
    assert wr.pose_reward(q, q, stand) == pytest.approx(wr.POSE_WEIGHT)
    assert wr.pose_reward(q + 0.3, q, stand) < 0.01


def test_walking_lets_legs_bend_a_lot_but_keeps_the_trunk_and_ankle_roll_tight():
    std = dict(zip(NAMES, wr.pose_std(NAMES, walking=True)))
    assert std["knee_y_l"] > 3 * std["waist_y"]
    assert std["hip_y_l"] > 3 * std["ankle_x_l"]
    assert (wr.pose_std(NAMES, walking=False) == wr.POSE_STD_STAND).all()


def test_swinging_the_body_around_costs_points():
    assert wr.body_rate_penalty([0.0, 0.0]) == 0.0
    assert wr.body_rate_penalty([2.0, 0.0]) > 0.0


def test_clearance_wants_a_swinging_foot_at_target_height():
    fast = np.array([1.0, 1.0])
    at_target = wr.clearance_penalty(np.full(2, wr.CLEARANCE), fast)
    on_floor = wr.clearance_penalty(np.zeros(2), fast)
    assert at_target == 0.0
    assert on_floor > 0.0


def test_clearance_ignores_feet_that_are_not_moving():
    assert wr.clearance_penalty(np.zeros(2), np.zeros(2)) == pytest.approx(0.0)


def test_slip_only_counts_feet_on_the_ground():
    speeds = np.array([1.0, 1.0])
    assert wr.slip_penalty(speeds, [False, False]) == 0.0
    assert wr.slip_penalty(speeds, [True, False]) > 0.0


def test_command_sampler_is_reproducible_and_in_range():
    a = [wr.sample_command(np.random.default_rng(3)) for _ in range(2)]
    assert a[0] == a[1]
    rng = np.random.default_rng(0)
    cmds = [wr.sample_command(rng) for _ in range(500)]
    assert all(0.0 <= c[0] <= wr.MAX_FORWARD for c in cmds)
    assert all(abs(c[1]) <= wr.MAX_TURN for c in cmds)
    assert any(c == (0.0, 0.0) for c in cmds)       # sometimes "stand still"


def test_a_good_step_beats_standing_when_told_to_walk():
    """The whole point: only walking pays when walking is ordered."""
    good = wr.speed_reward((0.8, 0.0), 0.0, (0.8, 0.0), 0.0)
    stand = wr.speed_reward((0.0, 0.0), 0.0, (0.8, 0.0), 0.0)
    assert good - stand > 1.5


def test_flying_with_both_feet_off_the_ground_costs_points():
    assert wr.no_fly_penalty([True, True]) == 0.0
    assert wr.no_fly_penalty([True, False]) == 0.0
    assert wr.no_fly_penalty([False, False]) == wr.NO_FLY_WEIGHT


def test_action_rate_penalty_grows_with_every_joint_that_jumps():
    same = np.zeros(34)
    one = np.zeros(34)
    one[0] = 0.5
    many = np.full(34, 0.5)
    assert wr.action_rate_penalty(same, same) == 0.0
    assert wr.action_rate_penalty(many, same) > 10 * wr.action_rate_penalty(one, same)


def test_gait_clock_asks_for_alternating_single_support():
    both, left_up, right_up = [True, True], [False, True], [True, False]
    left_swing, right_swing, double = 0.25, 0.75, 0.5
    assert wr.gait_reward(left_swing, left_up) == wr.GAIT_WEIGHT
    assert wr.gait_reward(left_swing, right_up) == 0.0
    assert wr.gait_reward(right_swing, right_up) == wr.GAIT_WEIGHT
    assert wr.gait_reward(right_swing, left_up) == 0.0
    assert wr.gait_reward(double, both) == wr.GAIT_WEIGHT
    assert wr.gait_reward(left_swing, both) == 0.0       # standing still is wrong
    assert wr.gait_reward(double, [False, False]) == 0.0  # hopping is wrong


def test_gait_clock_advances_one_cycle_per_period():
    phase = 0.0
    freq = wr.gait_freq(0.5)
    for _ in range(int(round(1 / (freq * 0.02)))):
        phase = wr.next_phase(phase, 0.02, freq)
    assert phase == pytest.approx(0.0, abs=0.03) or phase == pytest.approx(1.0, abs=0.03)


def test_faster_orders_mean_a_faster_stride_but_never_absurd():
    assert wr.gait_freq(1.0) > wr.gait_freq(0.3)
    assert wr.gait_freq(0.0) == wr.gait_freq(0.3)
    assert wr.gait_freq(1.0) <= 1.4


REF_NAMES = ["hip_y_l", "hip_y_r", "knee_y_l", "knee_y_r", "shoulder_y_l",
             "shoulder_y_r", "waist_y"]


def ref(phase, scale=1.0):
    return dict(zip(REF_NAMES, wr.reference_pose(REF_NAMES, phase, scale)))


def test_reference_swing_leg_is_flexed_forward_and_knee_bent():
    assert ref(0.40)["hip_y_l"] < -0.1     # late swing: leg forward (negative)
    mid = ref(0.25)                        # middle of the left swing
    assert mid["knee_y_l"] > 0.5           # knee bent while swinging
    assert mid["knee_y_r"] < 0.35          # the standing leg stays almost long


def test_reference_right_leg_is_the_left_leg_half_a_stride_later():
    assert ref(0.25)["hip_y_l"] == pytest.approx(ref(0.75)["hip_y_r"])
    assert ref(0.25)["knee_y_l"] == pytest.approx(ref(0.75)["knee_y_r"])


def test_reference_arms_swing_against_the_same_side_leg():
    pose = ref(0.45)                       # left leg far forward
    assert pose["shoulder_y_l"] > 0.0      # positive shoulder_y = arm back
    assert pose["shoulder_y_l"] > pose["shoulder_y_r"]


def test_reference_keeps_the_trunk_at_default_and_shrinks_for_slow_walks():
    assert ref(0.25)["waist_y"] == 0.0
    assert abs(ref(0.25, 0.4)["hip_y_l"]) < abs(ref(0.25, 1.0)["hip_y_l"])


def test_reference_reward_is_full_on_the_reference_and_drops_off_it():
    q = wr.reference_pose(REF_NAMES, 0.25, 1.0)
    assert wr.reference_reward(q, REF_NAMES, 0.25, 1.0) == pytest.approx(wr.REF_WEIGHT)
    assert wr.reference_reward(q + 0.5, REF_NAMES, 0.25, 1.0) < 0.1 * wr.REF_WEIGHT


def test_walking_lets_the_arms_swing_freely():
    std = dict(zip(["shoulder_y_l", "waist_y"], wr.pose_std(["shoulder_y_l", "waist_y"], True)))
    assert std["shoulder_y_l"] >= 0.5
    assert std["shoulder_y_l"] > 4 * std["waist_y"]


def test_reference_reward_only_looks_at_hips_knees_and_shoulders():
    names = REF_NAMES + ["ankle_y_l"]
    q = wr.reference_pose(names, 0.25, 1.0)
    on = wr.reference_reward(q, names, 0.25, 1.0)
    waist = q.copy(); waist[names.index("waist_y")] += 1.0
    knee = q.copy(); knee[names.index("knee_y_l")] += 0.5
    assert wr.reference_reward(waist, names, 0.25, 1.0) == pytest.approx(on)
    assert wr.reference_reward(knee, names, 0.25, 1.0) < 0.6 * on


def test_self_contact_costs_one_point_per_hard_touch_only():
    assert wr.self_contact_penalty([]) == 0.0
    assert wr.self_contact_penalty([5.0, 9.9]) == 0.0           # light touches are ok
    assert wr.self_contact_penalty([30.0, 12.0, 3.0]) == 2 * wr.SELF_CONTACT_WEIGHT


def test_some_whole_episodes_are_stand_still_orders():
    rng = np.random.default_rng(5)
    episodes = [wr.sample_episode_mode(rng) for _ in range(400)]
    share = float(np.mean(episodes))
    assert 0.1 < share < 0.3                       # about STAND_EPISODE_CHANCE


def test_stand_episode_command_is_always_stand():
    rng = np.random.default_rng(6)
    assert all(wr.sample_command(rng, always_stand=True) == (0.0, 0.0)
               for _ in range(50))


def test_standing_still_with_both_feet_down_pays_but_drifting_or_stepping_does_not():
    ordered = (0.0, 0.0)
    still = wr.stand_still_reward(ordered, [True, True], (0.0, 0.0))
    drifting = wr.stand_still_reward(ordered, [True, True], (-0.5, 0.0))
    stepping = wr.stand_still_reward(ordered, [True, False], (0.0, 0.0))
    assert still == wr.STAND_WEIGHT
    assert drifting < 0.3 * still and stepping == 0.0


def test_stand_still_bonus_only_exists_when_ordered_to_stand():
    assert wr.stand_still_reward((0.5, 0.0), [True, True], (0.0, 0.0)) == 0.0


def test_turn_matching_is_sharper_than_before():
    near = wr.speed_reward((0.5, 0.0), 0.4 - 0.22, (0.5, 0.0), 0.4)
    exact = wr.speed_reward((0.5, 0.0), 0.4, (0.5, 0.0), 0.4)
    assert exact - near > 0.3                     # old std: only 0.18


def test_sinking_while_standing_costs_reward():
    tall = wr.stand_still_reward((0.0, 0.0), [True, True], (0.0, 0.0), wr.STAND_HEIGHT)
    sunk = wr.stand_still_reward((0.0, 0.0), [True, True], (0.0, 0.0), wr.STAND_HEIGHT - 0.06)
    assert tall == wr.STAND_WEIGHT and sunk < 0.7 * tall
