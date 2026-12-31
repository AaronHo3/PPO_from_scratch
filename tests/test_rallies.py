"""Check the rally analysis on small, hand-made ball paths."""
import numpy as np
import pytest

from diagnostics.rallies import LEFT, RIGHT, find_flights, miss_distance


def path(points):
    """Turn (x, y) corners into one position per frame, moving 2 pixels sideways."""
    xs, ys = [points[0][0]], [points[0][1]]
    for x, y in points[1:]:
        n = abs(x - xs[-1]) // 2
        x0, y0 = xs[-1], ys[-1]
        xs += [x0 + (x - x0) * i // n for i in range(1, n + 1)]
        ys += [y0 + (y - y0) * i // n for i in range(1, n + 1)]
    return np.array(xs), np.array(ys)


def flights_for(points, right_y=100, left_y=100, hidden_after=True):
    x, y = path(points)
    if hidden_after:
        x, y = np.append(x, [0, 0]), np.append(y, [0, 0])
    return find_flights(x, y, np.full(len(x), right_y), np.full(len(x), left_y))


@pytest.mark.parametrize("gap, expected", [(0, 0), (-3, 0), (-4, 1), (15, 0), (16, 1), (30, 15)])
def test_miss_distance_is_zero_while_ball_and_paddle_overlap(gap, expected):
    assert miss_distance(gap) == expected


def test_return_then_miss():
    flights = flights_for([(128, 100), (188, 100), (52, 160)])
    assert [f["side"] for f in flights] == [RIGHT, LEFT]
    assert [f["returned"] for f in flights] == [True, False]
    assert [f["serve"] for f in flights] == [True, False]
    assert flights[0]["won_point"] is True
    assert flights[0]["vx_out"] == pytest.approx(2)
    assert flights[1]["miss_px"] > 30


def test_wall_bounce_is_counted_and_final_direction_is_used():
    flight = flights_for([(100, 100), (140, 60), (204, 124)])[0]
    assert flight["bounces"] == 1
    assert flight["vy_start"] == pytest.approx(-2)
    assert flight["vy_in"] == pytest.approx(2)


def test_mirrored_game_gives_the_same_measurements():
    points = [(128, 100), (188, 120), (52, 160)]
    normal = flights_for(points, right_y=110, left_y=90)
    mirrored = flights_for([(256 - x, y) for x, y in points], right_y=90, left_y=110)
    for a, b in zip(normal, mirrored):
        assert a["side"] != b["side"]
        assert {k: v for k, v in a.items() if k != "side"} == {
            k: v for k, v in b.items() if k != "side"}


def test_unfinished_flight_is_left_out():
    assert flights_for([(100, 100), (150, 100)], hidden_after=False) == []


def test_reachable_depends_on_distance_and_time():
    assert flights_for([(66, 100), (204, 100)], right_y=100)[0]["reachable"]
    assert not flights_for([(170, 180), (204, 180)], right_y=50)[0]["reachable"]


def test_lined_up_then_moved_away_is_noticed():
    x, y = path([(100, 100), (204, 100)])
    x, y = np.append(x, [0]), np.append(y, [0])
    arrive = int(np.argmax(x >= 187))
    right_y = np.where(np.arange(len(x)) < arrive - 3, 100, 60)
    flight = find_flights(x, y, right_y, np.full(len(x), 100))[0]
    assert flight["was_lined_up"] and flight["miss_px"] > 0
