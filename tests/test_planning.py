"""Tests for the NAPC adaptive planner and its context policy."""

import numpy as np

from napc.planning.napc_planner import ContextPolicy, CostWeights, NAPCPlanner
from napc.types import Pose, Track, WorldModel


def _world_with_obstacle(x, y, label="vehicle"):
    return WorldModel(
        timestamp=0.0,
        tracks=[Track(track_id=0, label=label,
                      position=np.array([x, y, 0.0]),
                      velocity=np.zeros(3), confidence=0.9)],
    )


def test_planner_returns_feasible_trajectory():
    planner = NAPCPlanner()
    traj = planner.plan(WorldModel(timestamp=0.0), Pose())
    assert traj.waypoints
    assert traj.meta["n_candidates"] == planner.n_samples
    # Waypoints should advance forward in x.
    xs = [wp.x for wp in traj.waypoints]
    assert xs == sorted(xs)


def test_planner_steers_around_obstacle_in_lane():
    planner = NAPCPlanner()
    # Obstacle dead ahead in the ego lane.
    world = _world_with_obstacle(20.0, 0.0)
    traj = planner.plan(world, Pose())
    # The chosen path should end laterally offset from the blocked centre lane.
    assert abs(traj.meta["lateral_offset"]) > 0.0


def test_context_policy_prioritises_safety_when_hazard_close():
    policy = ContextPolicy()
    open_road = policy(WorldModel(timestamp=0.0), Pose())
    close = policy(_world_with_obstacle(8.0, 0.0), Pose())
    # A near hazard should push the safety weight above the open-road baseline.
    assert close.safety > open_road.safety
    assert close.progress <= open_road.progress


def test_cost_weights_vectorise():
    w = CostWeights()
    v = w.as_vector()
    assert v.shape == (4,)
