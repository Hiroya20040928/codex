from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import tkinter as tk
import yaml

try:
    from ament_index_python.packages import get_package_share_directory
except Exception:  # noqa: BLE001
    get_package_share_directory = None

try:
    from psycho_nav.psychology_model import (
        EnvironmentLoader,
        PedestrianObservation,
        PersonaLoader,
        PsychologicalEnvironment,
        PsychologicalStateModel,
    )
except Exception:  # noqa: BLE001
    EnvironmentLoader = None
    PedestrianObservation = None
    PersonaLoader = None
    PsychologicalEnvironment = None
    PsychologicalStateModel = None


@dataclass
class Obstacle:
    x: float
    y: float
    w: float
    h: float

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (self.x - margin) <= x <= (self.x + self.w + margin) and (self.y - margin) <= y <= (
            self.y + self.h + margin
        )


@dataclass
class Person:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    group_id: int
    target: Tuple[float, float]
    mode: str
    spawn_box: Tuple[float, float, float, float] | None
    target_box: Tuple[float, float, float, float] | None
    respawn_on_target: bool


@dataclass
class Robot:
    x: float
    y: float
    yaw: float
    v: float
    w: float
    radius: float


@dataclass
class MPCParams:
    dt: float
    horizon: int
    iterations: int
    step_size: float
    max_speed: float
    max_yaw_rate: float
    smooth_weight: float
    goal_weight: float
    obstacle_weight: float
    psych_weight: float
    path_weight: float
    track_weight: float
    heading_weight: float
    speed_weight: float


@dataclass
class ObstacleParams:
    static_clearance: float
    dynamic_clearance: float
    dynamic_cost_scale: float
    dynamic_collision_cost: float
    yield_radius: float
    yield_speed: float
    guard_buffer: float
    static_cost_scale: float
    dynamic_range: float
    static_slow_radius: float
    static_speed_min: float
    corner_bias_weight: float
    guard_escape_steps: int
    reverse_speed: float


class Planner2D:
    def __init__(self, bounds, resolution: float, obstacles: List[Obstacle], clearance: float) -> None:
        self.min_x, self.max_x, self.min_y, self.max_y = bounds
        self.resolution = resolution
        self.width = int(round((self.max_x - self.min_x) / resolution))
        self.height = int(round((self.max_y - self.min_y) / resolution))
        self.obstacles = obstacles
        self.clearance = max(float(clearance), 0.0)

    def _to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int((x - self.min_x) / self.resolution)
        gy = int((y - self.min_y) / self.resolution)
        return gx, gy

    def _to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        x = self.min_x + (gx + 0.5) * self.resolution
        y = self.min_y + (gy + 0.5) * self.resolution
        return x, y

    def _is_free(self, gx: int, gy: int) -> bool:
        if gx < 0 or gy < 0 or gx >= self.width or gy >= self.height:
            return False
        x, y = self._to_world(gx, gy)
        for obs in self.obstacles:
            if obs.contains(x, y, self.clearance):
                return False
        return True

    def plan(self, start: Tuple[float, float], goal: Tuple[float, float]) -> List[Tuple[float, float]]:
        start_g = self._to_grid(*start)
        goal_g = self._to_grid(*goal)
        if not self._is_free(*start_g) or not self._is_free(*goal_g):
            return []

        open_set = []
        import heapq

        def h(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        heapq.heappush(open_set, (0.0, start_g))
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score = {start_g: 0.0}
        neighbors = [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ]

        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal_g:
                return self._reconstruct_path(came_from, current)
            for dx, dy in neighbors:
                nxt = (current[0] + dx, current[1] + dy)
                if not self._is_free(*nxt):
                    continue
                tentative = g_score[current] + math.hypot(dx, dy)
                if tentative < g_score.get(nxt, float('inf')):
                    came_from[nxt] = current
                    g_score[nxt] = tentative
                    f_score = tentative + h(nxt, goal_g)
                    heapq.heappush(open_set, (f_score, nxt))
        return []

    def _reconstruct_path(
        self, came_from: Dict[Tuple[int, int], Tuple[int, int]], current: Tuple[int, int]
    ) -> List[Tuple[float, float]]:
        points = [self._to_world(*current)]
        while current in came_from:
            current = came_from[current]
            points.append(self._to_world(*current))
        points.reverse()
        return points


class HierarchicalMPCApp:
    def __init__(self, config: dict, args) -> None:
        world_cfg = config['world']
        sim_cfg = config.get('sim', {})
        mpc_cfg = config.get('mpc', {})

        self.min_x = float(world_cfg['bounds']['min_x'])
        self.max_x = float(world_cfg['bounds']['max_x'])
        self.min_y = float(world_cfg['bounds']['min_y'])
        self.max_y = float(world_cfg['bounds']['max_y'])
        self.resolution = float(world_cfg['resolution'])
        self.scale = int(world_cfg['pixels_per_meter'])

        self.obstacles = [Obstacle(**o) for o in world_cfg.get('obstacles', [])]
        robot_cfg = world_cfg['robot']
        self.robot = Robot(
            x=float(robot_cfg['x']),
            y=float(robot_cfg['y']),
            yaw=float(robot_cfg.get('yaw', 0.0)),
            v=0.0,
            w=0.0,
            radius=float(robot_cfg.get('radius', 0.25)),
        )

        people_cfg = world_cfg['people']
        self.people = self._spawn_people(people_cfg, args.enable_groups)

        self.plan_rate = float(mpc_cfg.get('plan_rate', sim_cfg.get('plan_rate', 1.0)))
        self.goal_tolerance = float(mpc_cfg.get('goal_tolerance', sim_cfg.get('goal_tolerance', 0.3)))
        self.goal_lock_radius = float(mpc_cfg.get('goal_lock_radius', 1.0))
        self.goal_slow_radius = float(mpc_cfg.get('goal_slow_radius', 2.0))
        self.goal_speed_min = float(mpc_cfg.get('goal_speed_min', 0.05))
        self.min_command_speed = float(mpc_cfg.get('min_command_speed', sim_cfg.get('min_command_speed', 0.08)))
        self.path_ref_threshold = float(mpc_cfg.get('path_ref_threshold', 1.0))

        self.obstacle_params = ObstacleParams(
            static_clearance=float(
                _get_cfg(mpc_cfg, 'obstacles.static_clearance', sim_cfg.get('obstacle_clearance', 0.25))
            ),
            dynamic_clearance=float(_get_cfg(mpc_cfg, 'obstacles.dynamic_clearance', 0.2)),
            dynamic_cost_scale=float(_get_cfg(mpc_cfg, 'obstacles.dynamic_cost_scale', 8.0)),
            dynamic_collision_cost=float(_get_cfg(mpc_cfg, 'obstacles.dynamic_collision_cost', 1e6)),
            yield_radius=float(_get_cfg(mpc_cfg, 'obstacles.yield_radius', 1.0)),
            yield_speed=float(_get_cfg(mpc_cfg, 'obstacles.yield_speed', 0.0)),
            guard_buffer=float(_get_cfg(mpc_cfg, 'obstacles.guard_buffer', 0.05)),
            static_cost_scale=float(_get_cfg(mpc_cfg, 'obstacles.static_cost_scale', 100.0)),
            dynamic_range=float(_get_cfg(mpc_cfg, 'obstacles.dynamic_range', 6.0)),
            static_slow_radius=float(_get_cfg(mpc_cfg, 'obstacles.static_slow_radius', 1.0)),
            static_speed_min=float(_get_cfg(mpc_cfg, 'obstacles.static_speed_min', 0.15)),
            corner_bias_weight=float(_get_cfg(mpc_cfg, 'obstacles.corner_bias_weight', 0.0)),
            guard_escape_steps=int(_get_cfg(mpc_cfg, 'obstacles.guard_escape_steps', 3)),
            reverse_speed=float(_get_cfg(mpc_cfg, 'obstacles.reverse_speed', 0.12)),
        )

        self.high_params = MPCParams(
            dt=float(_get_cfg(mpc_cfg, 'high.dt', 0.3)),
            horizon=int(_get_cfg(mpc_cfg, 'high.horizon', 25)),
            iterations=int(_get_cfg(mpc_cfg, 'high.iterations', 6)),
            step_size=float(_get_cfg(mpc_cfg, 'high.step_size', 0.4)),
            max_speed=float(_get_cfg(mpc_cfg, 'high.max_speed', sim_cfg.get('max_speed', 0.8))),
            max_yaw_rate=float(_get_cfg(mpc_cfg, 'high.max_yaw_rate', sim_cfg.get('max_yaw_rate', 1.8))),
            smooth_weight=float(_get_cfg(mpc_cfg, 'high.smooth_weight', 0.2)),
            goal_weight=float(_get_cfg(mpc_cfg, 'high.goal_weight', 4.0)),
            obstacle_weight=float(_get_cfg(mpc_cfg, 'high.obstacle_weight', 2.0)),
            psych_weight=float(_get_cfg(mpc_cfg, 'high.psych_weight', 0.6)),
            path_weight=float(_get_cfg(mpc_cfg, 'high.path_weight', 0.6)),
            track_weight=0.0,
            heading_weight=0.0,
            speed_weight=float(_get_cfg(mpc_cfg, 'high.speed_weight', 0.2)),
        )

        self.low_params = MPCParams(
            dt=float(_get_cfg(mpc_cfg, 'low.dt', sim_cfg.get('dt', 0.05))),
            horizon=int(_get_cfg(mpc_cfg, 'low.horizon', 12)),
            iterations=int(_get_cfg(mpc_cfg, 'low.iterations', 6)),
            step_size=float(_get_cfg(mpc_cfg, 'low.step_size', 0.6)),
            max_speed=float(_get_cfg(mpc_cfg, 'low.max_speed', sim_cfg.get('max_speed', 0.8))),
            max_yaw_rate=float(_get_cfg(mpc_cfg, 'low.max_yaw_rate', sim_cfg.get('max_yaw_rate', 1.8))),
            smooth_weight=float(_get_cfg(mpc_cfg, 'low.smooth_weight', 0.15)),
            goal_weight=float(_get_cfg(mpc_cfg, 'low.goal_weight', 1.0)),
            obstacle_weight=float(_get_cfg(mpc_cfg, 'low.obstacle_weight', 2.0)),
            psych_weight=float(_get_cfg(mpc_cfg, 'low.psych_weight', 0.0)),
            path_weight=float(_get_cfg(mpc_cfg, 'low.path_weight', 0.6)),
            track_weight=float(_get_cfg(mpc_cfg, 'low.track_weight', 3.0)),
            heading_weight=float(_get_cfg(mpc_cfg, 'low.heading_weight', 0.6)),
            speed_weight=float(_get_cfg(mpc_cfg, 'low.speed_weight', 0.3)),
        )

        self.enable_psych = args.enable_psych
        self.enable_dynamic = args.enable_dynamic
        self.enable_static = args.enable_static
        self.enable_highlevel = args.enable_highlevel
        self.enable_lowlevel = args.enable_lowlevel
        self.enable_groups = args.enable_groups
        self.enable_prediction = args.enable_prediction

        self.psych_model = None
        if self.enable_psych and PsychologicalStateModel and PersonaLoader:
            persona_file = args.persona_file
            persona_name = args.persona
            env_file = args.psychology_env_file
            env = PsychologicalEnvironment() if PsychologicalEnvironment else None
            if env_file and EnvironmentLoader:
                env = EnvironmentLoader(env_file).get()
            if env is None:
                env = None
            persona = PersonaLoader(persona_file).get(persona_name)
            self.psych_model = PsychologicalStateModel(persona, env)

        planner_clearance = float(
            _get_cfg(mpc_cfg, 'obstacles.planner_clearance', self.obstacle_params.static_clearance)
        )
        self.planner = Planner2D(
            (self.min_x, self.max_x, self.min_y, self.max_y),
            self.resolution,
            self.obstacles,
            self.robot.radius + planner_clearance,
        )

        self.goal: Optional[Tuple[float, float]] = None
        self.path: List[Tuple[float, float]] = []
        self.traj: List[Tuple[float, float]] = []
        self.predicted: List[Tuple[float, float]] = []
        self.sim_time = 0.0
        self.last_plan_time = -1e9
        self.last_high_time = -1e9
        self.render_interval = 1.0 / float(mpc_cfg.get('render_rate', 20.0))
        self.last_render_time = -1e9

        self.high_controls = _init_controls(self.high_params.horizon)
        self.low_controls = _init_controls(self.low_params.horizon)
        self.ref_traj: List[Tuple[float, float, float]] = []

        self.gui_enabled = args.enable_gui
        self.root = None
        self.canvas = None
        self.status = None
        self.auto_goals: List[Tuple[float, float]] = []
        self.auto_goal_index = -1
        self.auto_exit = bool(getattr(args, 'auto_exit', False))
        self.auto_steps = 0
        self.auto_max_steps = int(getattr(args, 'auto_max_steps', 0))
        self.guard_hits = 0
        if self.gui_enabled:
            self.root = tk.Tk()
            self.root.title('PsychoNav 2D Hierarchical MPC')
            width_px = int((self.max_x - self.min_x) * self.scale)
            height_px = int((self.max_y - self.min_y) * self.scale)
            self.canvas = tk.Canvas(self.root, width=width_px, height=height_px, bg='white')
            self.canvas.pack()
            self.status = tk.Label(self.root, text='Click to set goal')
            self.status.pack()
            self.canvas.bind('<Button-1>', self._on_click)
            self._draw_static()
            self._tick()

    def _reset_for_new_goal(self, goal: Tuple[float, float]) -> None:
        self.goal = goal
        self.path = []
        self.ref_traj = []
        self.predicted = []
        self.high_controls = _init_controls(self.high_params.horizon)
        self.low_controls = _init_controls(self.low_params.horizon)
        self.guard_hits = 0
        self.last_plan_time = -1e9
        self.last_high_time = -1e9
        self._plan_path(force=True)

    def set_auto_goals(self, goals: List[Tuple[float, float]]) -> None:
        if not goals:
            return
        self.auto_goals = goals
        self.auto_goal_index = 0
        self._reset_for_new_goal(goals[0])
        print(f"Auto goal 1/{len(goals)}: {goals[0]}", flush=True)

    def _spawn_people(self, cfg: dict, enable_groups: bool) -> List[Person]:
        group_cfgs = cfg.get('groups')
        if group_cfgs:
            return self._spawn_people_groups(group_cfgs, enable_groups)

        count = int(cfg['count'])
        mean = float(cfg['speed_mean'])
        std = float(cfg['speed_std'])
        radius = float(cfg['radius'])
        group_prob = float(cfg.get('group_probability', 0.0))
        group_min = int(cfg.get('group_min_size', 2))
        group_max = int(cfg.get('group_max_size', 3))
        people: List[Person] = []
        group_id = 0
        rng = random.Random(42)
        index = 0
        while index < count:
            if enable_groups and rng.random() < group_prob and (count - index) >= group_min:
                group_size = rng.randint(group_min, min(group_max, count - index))
                target = self._random_point(rng)
                for _ in range(group_size):
                    x, y = self._random_point(rng)
                    speed = max(0.2, rng.gauss(mean, std))
                    angle = rng.random() * math.tau
                    people.append(
                        Person(
                            x,
                            y,
                            speed * math.cos(angle),
                            speed * math.sin(angle),
                            radius,
                            group_id,
                            target,
                            'random',
                            None,
                            None,
                            False,
                        )
                    )
                    index += 1
                group_id += 1
            else:
                x, y = self._random_point(rng)
                speed = max(0.2, rng.gauss(mean, std))
                angle = rng.random() * math.tau
                target = self._random_point(rng)
                people.append(
                    Person(
                        x,
                        y,
                        speed * math.cos(angle),
                        speed * math.sin(angle),
                        radius,
                        -1,
                        target,
                        'random',
                        None,
                        None,
                        False,
                    )
                )
                index += 1
        return people

    def _spawn_people_groups(self, group_cfgs: list, enable_groups: bool) -> List[Person]:
        people: List[Person] = []
        rng = random.Random(42)
        group_id = 0
        for group in group_cfgs:
            mode = str(group.get('mode', 'random'))
            count = int(group.get('count', 1))
            mean = float(group.get('speed_mean', 0.8))
            std = float(group.get('speed_std', 0.2))
            radius = float(group.get('radius', 0.3))
            spawn_box = _parse_box(group.get('spawn_box'))
            target_box = _parse_box(group.get('target_box'))
            respawn = bool(group.get('respawn_on_target', False))
            for _ in range(count):
                if spawn_box:
                    x, y = self._random_point_in_box(rng, spawn_box)
                else:
                    x, y = self._random_point(rng)
                if target_box:
                    target = self._random_point_in_box(rng, target_box)
                else:
                    target = self._random_point(rng)
                speed = 0.0 if mode == 'static' else max(0.1, rng.gauss(mean, std))
                angle = rng.random() * math.tau
                people.append(
                    Person(
                        x,
                        y,
                        speed * math.cos(angle),
                        speed * math.sin(angle),
                        radius,
                        group_id if enable_groups and mode != 'random' else -1,
                        target,
                        mode,
                        spawn_box,
                        target_box,
                        respawn,
                    )
                )
                group_id += 1
        return people

    def _random_point(self, rng: random.Random) -> Tuple[float, float]:
        return (
            rng.uniform(self.min_x + 0.5, self.max_x - 0.5),
            rng.uniform(self.min_y + 0.5, self.max_y - 0.5),
        )

    def _random_point_in_box(self, rng: random.Random, box: Tuple[float, float, float, float]) -> Tuple[float, float]:
        min_x, max_x, min_y, max_y = box
        return (
            rng.uniform(min_x, max_x),
            rng.uniform(min_y, max_y),
        )

    def _on_click(self, event) -> None:
        if not self.gui_enabled:
            return
        x, y = self._canvas_to_world(event.x, event.y)
        self._reset_for_new_goal((x, y))

    def _plan_path(self, force: bool = False) -> None:
        if not self.enable_highlevel:
            return
        now = self.sim_time
        if not force and (now - self.last_plan_time) < 1.0 / max(self.plan_rate, 1e-3):
            return
        if self.goal is None:
            return
        self.path = self.planner.plan((self.robot.x, self.robot.y), self.goal)
        self.last_plan_time = now

    def _tick(self) -> None:
        self._update_people()
        self._plan_path()
        self._update_high_level()
        self._step_robot()
        if self.auto_goals and self.goal is not None:
            self.auto_steps += 1
            dist = math.hypot(self.goal[0] - self.robot.x, self.goal[1] - self.robot.y)
            if dist <= self.goal_tolerance:
                print(f"Reached auto goal {self.auto_goal_index + 1}: dist={dist:.3f}",
                      flush=True)
                if (self.auto_goal_index + 1) < len(self.auto_goals):
                    self.auto_goal_index += 1
                    next_goal = self.auto_goals[self.auto_goal_index]
                    self._reset_for_new_goal(next_goal)
                    print(f"Auto goal {self.auto_goal_index + 1}/{len(self.auto_goals)}: {next_goal}",
                          flush=True)
                else:
                    if self.auto_exit and self.root is not None:
                        print("Auto goals completed", flush=True)
                        self.auto_goals = []
                        self.root.after(200, self.root.quit)
            if self.auto_max_steps > 0 and self.auto_steps >= self.auto_max_steps:
                if self.auto_exit and self.root is not None:
                    print("Auto goals timed out", flush=True)
                    self.auto_goals = []
                    self.root.after(200, self.root.quit)
        if self.sim_time - self.last_render_time >= self.render_interval:
            self._draw_dynamic()
            self.last_render_time = self.sim_time
        self.sim_time += self.low_params.dt
        self.root.after(int(self.low_params.dt * 1000), self._tick)

    def _update_people(self) -> None:
        rng = random.Random(1)
        for person in self.people:
            if person.mode == 'static':
                continue
            dx = person.target[0] - person.x
            dy = person.target[1] - person.y
            dist = math.hypot(dx, dy)
            if dist < 0.4:
                if person.respawn_on_target and person.spawn_box and person.target_box:
                    person.x, person.y = self._random_point_in_box(rng, person.spawn_box)
                    person.target = self._random_point_in_box(rng, person.target_box)
                elif person.target_box:
                    person.target = self._random_point_in_box(rng, person.target_box)
                else:
                    person.target = self._random_point(rng)
                dx = person.target[0] - person.x
                dy = person.target[1] - person.y
                dist = math.hypot(dx, dy)
            if dist > 1e-3:
                dir_x = dx / dist
                dir_y = dy / dist
            else:
                dir_x, dir_y = 1.0, 0.0
            speed = math.hypot(person.vx, person.vy)
            person.vx = speed * dir_x
            person.vy = speed * dir_y
            person.x += person.vx * self.low_params.dt
            person.y += person.vy * self.low_params.dt
            if person.x < self.min_x or person.x > self.max_x or person.y < self.min_y or person.y > self.max_y:
                person.x, person.y = self._random_point(rng)
                person.target = self._random_point(rng)

    def _update_high_level(self) -> None:
        if not self.enable_highlevel or self.goal is None:
            return
        dist_goal = math.hypot(self.goal[0] - self.robot.x, self.goal[1] - self.robot.y)
        if dist_goal < self.goal_lock_radius:
            heading = math.atan2(self.goal[1] - self.robot.y, self.goal[0] - self.robot.x)
            self.ref_traj = [(self.goal[0], self.goal[1], heading)] * max(self.low_params.horizon, 1)
            return
        now = self.sim_time
        if self.path:
            path_dist = math.sqrt(self._path_cost(self.robot.x, self.robot.y))
            if path_dist > self.path_ref_threshold:
                self.ref_traj = self._path_ref_traj(max(self.low_params.horizon, 1))
                self.last_high_time = now
                return
        if (now - self.last_high_time) < 1.0 / max(self.plan_rate, 1e-3):
            return
        self.high_controls = _shift_controls(self.high_controls)
        self.high_controls = self._optimize_controls(
            self.high_controls,
            self.high_params,
            self._high_level_cost,
        )
        states = _rollout(self.robot, self.high_controls, self.high_params.dt)
        self.ref_traj = [(s[0], s[1], s[2]) for s in states]
        self.last_high_time = now

    def _step_robot(self) -> None:
        if self.goal is None:
            return
        dist_goal = math.hypot(self.goal[0] - self.robot.x, self.goal[1] - self.robot.y)
        if dist_goal < self.goal_tolerance:
            self.robot.v = 0.0
            self.robot.w = 0.0
            return
        if self.enable_lowlevel:
            self.low_controls = _shift_controls(self.low_controls)
            self.low_controls = self._optimize_controls(
                self.low_controls,
                self.low_params,
                self._low_level_cost,
            )
            cmd_v, cmd_w = self.low_controls[0]
        else:
            cmd_v, cmd_w = self._direct_command()

        desired_speed = self._desired_speed(self.robot.x, self.robot.y, 0.0, self.low_params.max_speed)
        if desired_speed > 0.01 and abs(cmd_v) < self.min_command_speed:
            cmd_v = self.min_command_speed

        if self.enable_static:
            min_dist = self._static_min_dist(self.robot.x, self.robot.y)
            guard_limit = (
                self.robot.radius
                + self.obstacle_params.static_clearance
                + 0.5 * self.obstacle_params.guard_buffer
            )
            if min_dist < guard_limit:
                nearest = self._nearest_obstacle_point(self.robot.x, self.robot.y)
                if nearest is not None:
                    away_heading = math.atan2(self.robot.y - nearest[1], self.robot.x - nearest[0])
                    yaw_err = _wrap_angle(away_heading - self.robot.yaw)
                    cmd_w = max(min(yaw_err, self.low_params.max_yaw_rate), -self.low_params.max_yaw_rate)
                    if abs(yaw_err) > 0.8:
                        cmd_v = 0.0
                    else:
                        cmd_v = max(self.obstacle_params.static_speed_min, self.min_command_speed)

        self.robot.v = cmd_v
        self.robot.w = cmd_w
        next_x = self.robot.x + cmd_v * math.cos(self.robot.yaw) * self.low_params.dt
        next_y = self.robot.y + cmd_v * math.sin(self.robot.yaw) * self.low_params.dt
        next_yaw = _wrap_angle(self.robot.yaw + cmd_w * self.low_params.dt)
        guard_margin = self.robot.radius + self.obstacle_params.static_clearance + self.obstacle_params.guard_buffer
        slide_margin = self.robot.radius + self.obstacle_params.static_clearance
        guard_check = max(guard_margin - 1e-3, 0.0)
        if self.enable_static and self._in_obstacle(next_x, next_y, guard_check):
            self.guard_hits += 1
            cmd_v = 0.0
            next_x = self.robot.x
            next_y = self.robot.y
            nearest = self._nearest_obstacle_point(self.robot.x, self.robot.y)
            if nearest is not None and abs(cmd_w) < 0.3:
                away_vec = (self.robot.x - nearest[0], self.robot.y - nearest[1])
                goal_vec = None
                if self.goal is not None:
                    goal_vec = (self.goal[0] - self.robot.x, self.goal[1] - self.robot.y)
                tangent1 = (-away_vec[1], away_vec[0])
                tangent2 = (away_vec[1], -away_vec[0])
                if goal_vec is not None:
                    goal_align_1 = tangent1[0] * goal_vec[0] + tangent1[1] * goal_vec[1]
                    goal_align_2 = tangent2[0] * goal_vec[0] + tangent2[1] * goal_vec[1]
                else:
                    goal_align_1 = 0.0
                    goal_align_2 = 0.0
                min_turn = 0.4
                slide_speed = max(self.obstacle_params.static_speed_min, 0.05)
                candidates = []
                for tangent, goal_align in ((tangent1, goal_align_1), (tangent2, goal_align_2)):
                    heading = math.atan2(tangent[1], tangent[0])
                    yaw_err = _wrap_angle(heading - self.robot.yaw)
                    cand_w = max(min(yaw_err, self.low_params.max_yaw_rate), -self.low_params.max_yaw_rate)
                    if abs(cand_w) < min_turn:
                        cand_w = min_turn * (1.0 if yaw_err >= 0.0 else -1.0)
                    cand_yaw = _wrap_angle(self.robot.yaw + cand_w * self.low_params.dt)
                    cand_x = self.robot.x + slide_speed * math.cos(cand_yaw) * self.low_params.dt
                    cand_y = self.robot.y + slide_speed * math.sin(cand_yaw) * self.low_params.dt
                    cand_dist = self._static_min_dist(cand_x, cand_y)
                    cand_ok = not self._in_obstacle(cand_x, cand_y, slide_margin)
                    candidates.append((cand_ok, cand_dist, goal_align, heading, cand_w, cand_x, cand_y))
                candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
                _, _, _, desired_heading, cmd_w, cand_x, cand_y = candidates[0]
                next_yaw = _wrap_angle(self.robot.yaw + cmd_w * self.low_params.dt)
                if not self._in_obstacle(cand_x, cand_y, slide_margin):
                    cmd_v = slide_speed
                    next_x = cand_x
                    next_y = cand_y
                elif self.guard_hits >= self.obstacle_params.guard_escape_steps:
                    back_speed = max(self.obstacle_params.reverse_speed, 0.05)
                    cand_x = self.robot.x - back_speed * math.cos(self.robot.yaw) * self.low_params.dt
                    cand_y = self.robot.y - back_speed * math.sin(self.robot.yaw) * self.low_params.dt
                    if not self._in_obstacle(cand_x, cand_y, slide_margin):
                        cmd_v = -back_speed
                        next_x = cand_x
                        next_y = cand_y
        self.robot.x = next_x
        self.robot.y = next_y
        self.robot.yaw = next_yaw
        if not self.enable_static or not self._in_obstacle(next_x, next_y, guard_check):
            self.guard_hits = 0
        self.traj.append((self.robot.x, self.robot.y))

        predicted_states = _rollout(self.robot, self.low_controls, self.low_params.dt)
        self.predicted = [(s[0], s[1]) for s in predicted_states]

    def _direct_command(self) -> Tuple[float, float]:
        if self.goal is None:
            return 0.0, 0.0
        dx = self.goal[0] - self.robot.x
        dy = self.goal[1] - self.robot.y
        dist = math.hypot(dx, dy)
        if dist < self.goal_tolerance:
            return 0.0, 0.0
        target_yaw = math.atan2(dy, dx)
        yaw_err = _wrap_angle(target_yaw - self.robot.yaw)
        v = min(self.low_params.max_speed, dist)
        w = max(min(yaw_err, self.low_params.max_yaw_rate), -self.low_params.max_yaw_rate)
        return v, w

    def _optimize_controls(self, controls, params: MPCParams, cost_fn):
        eps = 0.01
        step = params.step_size
        for _ in range(params.iterations):
            for idx in range(len(controls)):
                for axis in range(2):
                    orig_v, orig_w = controls[idx]
                    if axis == 0:
                        controls[idx] = (orig_v + eps, orig_w)
                        cost_plus = cost_fn(controls, params)
                        controls[idx] = (orig_v - eps, orig_w)
                        cost_minus = cost_fn(controls, params)
                        grad = (cost_plus - cost_minus) / (2.0 * eps)
                        new_v = orig_v - step * grad
                        controls[idx] = (new_v, orig_w)
                    else:
                        controls[idx] = (orig_v, orig_w + eps)
                        cost_plus = cost_fn(controls, params)
                        controls[idx] = (orig_v, orig_w - eps)
                        cost_minus = cost_fn(controls, params)
                        grad = (cost_plus - cost_minus) / (2.0 * eps)
                        new_w = orig_w - step * grad
                        controls[idx] = (orig_v, new_w)

                    controls[idx] = (
                        _clamp(controls[idx][0], 0.0, params.max_speed),
                        _clamp(controls[idx][1], -params.max_yaw_rate, params.max_yaw_rate),
                    )
            step *= 0.95
        return controls

    def _high_level_cost(self, controls, params: MPCParams) -> float:
        states = _rollout(self.robot, controls, params.dt)
        if not states:
            return 1e9
        goal = self.goal if self.goal is not None else (self.robot.x, self.robot.y)
        total = 0.0
        prev_v, prev_w = self.robot.v, self.robot.w
        for idx, (x, y, yaw) in enumerate(states):
            t = (idx + 1) * params.dt
            goal_cost = math.hypot(goal[0] - x, goal[1] - y)
            path_cost = self._path_cost(x, y)
            obstacle_cost = self._obstacle_cost(x, y, t)
            corner_cost = self._corner_bias_cost(x, y, yaw)
            psych_cost = self._psych_cost(x, y, yaw, t)
            smooth_cost = (controls[idx][0] - prev_v) ** 2 + (controls[idx][1] - prev_w) ** 2
            desired_speed = self._desired_speed(x, y, t, params.max_speed)
            speed_cost = (controls[idx][0] - desired_speed) ** 2
            total += (
                params.goal_weight * goal_cost
                + params.path_weight * path_cost
                + params.obstacle_weight * obstacle_cost
                + corner_cost
                + params.psych_weight * psych_cost
                + params.smooth_weight * smooth_cost
                + params.speed_weight * speed_cost
            )
            prev_v, prev_w = controls[idx]
        total += params.goal_weight * math.hypot(goal[0] - states[-1][0], goal[1] - states[-1][1])
        return total

    def _low_level_cost(self, controls, params: MPCParams) -> float:
        states = _rollout(self.robot, controls, params.dt)
        if not states:
            return 1e9
        total = 0.0
        prev_v, prev_w = self.robot.v, self.robot.w
        for idx, (x, y, yaw) in enumerate(states):
            t = (idx + 1) * params.dt
            ref = self._ref_at(idx)
            track_cost = math.hypot(ref[0] - x, ref[1] - y)
            heading_cost = _wrap_angle(ref[2] - yaw) ** 2
            corner_cost = self._corner_bias_cost(x, y, yaw)
            path_cost = self._path_cost(x, y)
            obstacle_cost = self._obstacle_cost(x, y, t)
            smooth_cost = (controls[idx][0] - prev_v) ** 2 + (controls[idx][1] - prev_w) ** 2
            goal_cost = 0.0
            if self.goal is not None:
                goal_cost = math.hypot(self.goal[0] - x, self.goal[1] - y)
            desired_speed = self._desired_speed(x, y, t, params.max_speed)
            speed_cost = (controls[idx][0] - desired_speed) ** 2
            total += (
                params.track_weight * track_cost
                + params.heading_weight * heading_cost
                + params.path_weight * path_cost
                + corner_cost
                + params.obstacle_weight * obstacle_cost
                + params.smooth_weight * smooth_cost
                + params.goal_weight * goal_cost
                + params.speed_weight * speed_cost
            )
            prev_v, prev_w = controls[idx]
        return total

    def _path_cost(self, x: float, y: float) -> float:
        if not self.path:
            return 0.0
        return min((x - px) ** 2 + (y - py) ** 2 for px, py in self.path)

    def _path_heading(self) -> float | None:
        if len(self.path) < 2:
            return None
        best_idx = 0
        best_dist = float('inf')
        for idx, (px, py) in enumerate(self.path):
            dist = (self.robot.x - px) ** 2 + (self.robot.y - py) ** 2
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx >= len(self.path) - 1:
            best_idx = len(self.path) - 2
        p0 = self.path[best_idx]
        p1 = self.path[best_idx + 1]
        return math.atan2(p1[1] - p0[1], p1[0] - p0[0])

    def _path_ref_traj(self, horizon: int) -> List[Tuple[float, float, float]]:
        if not self.path or horizon <= 0:
            return []
        best_idx = 0
        best_dist = float('inf')
        for idx, (px, py) in enumerate(self.path):
            dist = (self.robot.x - px) ** 2 + (self.robot.y - py) ** 2
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        traj: List[Tuple[float, float, float]] = []
        for step in range(horizon):
            idx = min(best_idx + step, len(self.path) - 1)
            px, py = self.path[idx]
            if idx < len(self.path) - 1:
                nx, ny = self.path[idx + 1]
            elif self.goal is not None:
                nx, ny = self.goal
            else:
                nx, ny = px, py
            yaw = math.atan2(ny - py, nx - px)
            traj.append((px, py, yaw))
        return traj

    def _ref_at(self, idx: int) -> Tuple[float, float, float]:
        if not self.ref_traj:
            return self.robot.x, self.robot.y, self.robot.yaw
        if idx >= len(self.ref_traj):
            return self.ref_traj[-1]
        return self.ref_traj[idx]

    def _obstacle_cost(self, x: float, y: float, t: float) -> float:
        cost = 0.0
        if self.enable_static:
            if self._in_obstacle(x, y, self.robot.radius + self.obstacle_params.static_clearance):
                return 1e6
            cost += self._static_clearance_cost(x, y)
        if self.enable_dynamic:
            cost += self._dynamic_cost(x, y, t)
        return cost

    def _dynamic_cost(self, x: float, y: float, t: float) -> float:
        cost = 0.0
        for person in self.people:
            px = person.x + person.vx * t if self.enable_prediction else person.x
            py = person.y + person.vy * t if self.enable_prediction else person.y
            dist = math.hypot(x - px, y - py)
            if dist > self.obstacle_params.dynamic_range:
                continue
            clearance = (
                self.robot.radius
                + person.radius
                + self.obstacle_params.dynamic_clearance
            )
            if dist < clearance:
                cost += self.obstacle_params.dynamic_collision_cost
            else:
                cost += self.obstacle_params.dynamic_cost_scale / max(dist - clearance + 0.2, 0.2)
        return cost

    def _dynamic_min_dist(self, x: float, y: float, t: float) -> float:
        if not self.people:
            return float('inf')
        best = float('inf')
        for person in self.people:
            px = person.x + person.vx * t if self.enable_prediction else person.x
            py = person.y + person.vy * t if self.enable_prediction else person.y
            dist = math.hypot(x - px, y - py)
            if dist > self.obstacle_params.dynamic_range:
                continue
            if dist < best:
                best = dist
        return best

    def _desired_speed(self, x: float, y: float, t: float, max_speed: float) -> float:
        if self.goal is not None:
            dist_goal = math.hypot(self.goal[0] - x, self.goal[1] - y)
            if dist_goal < self.goal_slow_radius:
                scale = max(dist_goal / max(self.goal_slow_radius, 1e-3), 0.0)
                return max(self.goal_speed_min, max_speed * scale)
        if self.enable_static:
            min_dist = self._static_min_dist(x, y)
            if min_dist < self.obstacle_params.static_slow_radius:
                scale = max(min_dist / max(self.obstacle_params.static_slow_radius, 1e-3), 0.0)
                return max(self.obstacle_params.static_speed_min, max_speed * scale)
        if not self.enable_dynamic or not self.people:
            return max_speed
        min_dist = self._dynamic_min_dist(x, y, t)
        if min_dist <= self.obstacle_params.yield_radius:
            return min(self.obstacle_params.yield_speed, max_speed)
        return max_speed

    def _psych_cost(self, x: float, y: float, yaw: float, t: float) -> float:
        if not self.enable_psych or self.psych_model is None or PedestrianObservation is None:
            return 0.0
        pedestrians = []
        for person in self.people:
            px = person.x + person.vx * t if self.enable_prediction else person.x
            py = person.y + person.vy * t if self.enable_prediction else person.y
            pedestrians.append(
                PedestrianObservation(
                    x=px,
                    y=py,
                    vx=person.vx,
                    vy=person.vy,
                    group_id=person.group_id,
                )
            )
        return float(self.psych_model.total_cost((x, y), yaw, pedestrians, None))

    def _in_obstacle(self, x: float, y: float, margin: float) -> bool:
        for obs in self.obstacles:
            if obs.contains(x, y, margin):
                return True
        return False

    def _static_clearance_cost(self, x: float, y: float) -> float:
        clearance = self.robot.radius + self.obstacle_params.static_clearance
        best = float('inf')
        for obs in self.obstacles:
            dx = max(obs.x - x, 0.0, x - (obs.x + obs.w))
            dy = max(obs.y - y, 0.0, y - (obs.y + obs.h))
            dist = math.hypot(dx, dy)
            if dist < best:
                best = dist
        if best < clearance:
            return self.obstacle_params.static_cost_scale * (clearance - best + 0.05)
        return 1.0 / max(best - clearance + 0.3, 0.1)

    def _static_min_dist(self, x: float, y: float) -> float:
        best = float('inf')
        for obs in self.obstacles:
            dx = max(obs.x - x, 0.0, x - (obs.x + obs.w))
            dy = max(obs.y - y, 0.0, y - (obs.y + obs.h))
            dist = math.hypot(dx, dy)
            if dist < best:
                best = dist
        return best

    def _nearest_obstacle_point(self, x: float, y: float) -> Tuple[float, float] | None:
        best = float('inf')
        nearest = None
        for obs in self.obstacles:
            cx = min(max(x, obs.x), obs.x + obs.w)
            cy = min(max(y, obs.y), obs.y + obs.h)
            dist = math.hypot(x - cx, y - cy)
            if dist < best:
                best = dist
                nearest = (cx, cy)
        return nearest

    def _corner_bias_cost(self, x: float, y: float, yaw: float) -> float:
        weight = self.obstacle_params.corner_bias_weight
        if weight <= 0.0:
            return 0.0
        nearest = self._nearest_obstacle_point(x, y)
        if nearest is None:
            return 0.0
        dx = x - nearest[0]
        dy = y - nearest[1]
        dist = math.hypot(dx, dy)
        if dist <= 1e-3 or dist > self.obstacle_params.static_slow_radius:
            return 0.0
        obs_dir = math.atan2(dy, dx)
        heading_err = _wrap_angle(obs_dir - yaw)
        toward = max(math.cos(heading_err), 0.0)
        scale = 1.0 - (dist / max(self.obstacle_params.static_slow_radius, 1e-3))
        return weight * (toward ** 2) * scale

    def _draw_static(self) -> None:
        if not self.gui_enabled or self.canvas is None:
            return
        for obs in self.obstacles:
            x1, y1 = self._world_to_canvas(obs.x, obs.y)
            x2, y2 = self._world_to_canvas(obs.x + obs.w, obs.y + obs.h)
            self.canvas.create_rectangle(x1, y2, x2, y1, fill='black', tags='static')

    def _draw_dynamic(self) -> None:
        if not self.gui_enabled or self.canvas is None or self.status is None:
            return
        self.canvas.delete('dynamic')
        self.canvas.delete('trace')
        self.canvas.delete('plan')
        self.canvas.delete('pred')
        if self.goal is not None:
            gx, gy = self._world_to_canvas(*self.goal)
            self.canvas.create_oval(gx - 4, gy - 4, gx + 4, gy + 4, outline='red', tags='dynamic')
        if self.path:
            pts = []
            for px, py in self.path:
                cx, cy = self._world_to_canvas(px, py)
                pts.extend([cx, cy])
            if len(pts) >= 4:
                self.canvas.create_line(*pts, fill='#888888', width=2, tags='plan')
        if self.traj:
            pts = []
            for px, py in self.traj:
                cx, cy = self._world_to_canvas(px, py)
                pts.extend([cx, cy])
            if len(pts) >= 4:
                self.canvas.create_line(*pts, fill='yellow', width=2, tags='trace')
        if self.predicted:
            pts = []
            for px, py in self.predicted:
                cx, cy = self._world_to_canvas(px, py)
                pts.extend([cx, cy])
            if len(pts) >= 4:
                self.canvas.create_line(*pts, fill='#cc0000', width=2, tags='pred')
        for person in self.people:
            cx, cy = self._world_to_canvas(person.x, person.y)
            color = '#00aa00' if person.group_id >= 0 else '#0066cc'
            r = int(person.radius * self.scale)
            self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=color, tags='dynamic')
        rx, ry = self._world_to_canvas(self.robot.x, self.robot.y)
        r = int(self.robot.radius * self.scale)
        self.canvas.create_oval(rx - r, ry - r, rx + r, ry + r, fill='blue', tags='dynamic')

        if self.goal is None:
            status = 'Click to set goal'
        else:
            dist = math.hypot(self.goal[0] - self.robot.x, self.goal[1] - self.robot.y)
            status = f'Goal: ({self.goal[0]:.1f},{self.goal[1]:.1f}) dist={dist:.2f} m'
        self.status.config(text=status)

    def run_headless(self, goal: Tuple[float, float], max_steps: int) -> int:
        self._reset_for_new_goal(goal)
        for _ in range(max_steps):
            self._update_people()
            self._plan_path()
            self._update_high_level()
            self._step_robot()
            self.sim_time += self.low_params.dt
            if self.goal is None:
                continue
            dist = math.hypot(self.goal[0] - self.robot.x, self.goal[1] - self.robot.y)
            if dist <= self.goal_tolerance:
                print(f"Reached goal: dist={dist:.3f}")
                return 0
        if self.goal is not None:
            dist = math.hypot(self.goal[0] - self.robot.x, self.goal[1] - self.robot.y)
            print(f"Goal not reached: dist={dist:.3f}")
        return 1

    def run_headless_sequence(self, goals: List[Tuple[float, float]], max_steps: int) -> int:
        for idx, goal in enumerate(goals):
            result = self.run_headless(goal, max_steps)
            if result != 0:
                print(f"Sequence failed at goal {idx + 1}: {goal}")
                return result
        return 0

    def _world_to_canvas(self, x: float, y: float) -> Tuple[int, int]:
        cx = int((x - self.min_x) * self.scale)
        cy = int((self.max_y - y) * self.scale)
        return cx, cy

    def _canvas_to_world(self, cx: int, cy: int) -> Tuple[float, float]:
        x = cx / self.scale + self.min_x
        y = self.max_y - cy / self.scale
        return x, y


def _rollout(robot: Robot, controls: List[Tuple[float, float]], dt: float):
    x, y, yaw = robot.x, robot.y, robot.yaw
    states = []
    for v, w in controls:
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw = _wrap_angle(yaw + w * dt)
        states.append((x, y, yaw))
    return states


def _init_controls(horizon: int) -> List[Tuple[float, float]]:
    return [(0.0, 0.0) for _ in range(horizon)]


def _shift_controls(controls: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not controls:
        return controls
    return controls[1:] + [controls[-1]]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _wrap_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def _parse_box(box) -> Tuple[float, float, float, float] | None:
    if not box:
        return None
    if len(box) != 4:
        return None
    return float(box[0]), float(box[1]), float(box[2]), float(box[3])


def _resolve_persona_path(path: str) -> str:
    if path:
        return path
    if get_package_share_directory is None:
        return ''
    try:
        share = get_package_share_directory('psycho_nav')
    except Exception:  # noqa: BLE001
        return ''
    return str(Path(share) / 'config' / 'persona.yaml')


def _resolve_env_path(path: str) -> str:
    if path:
        return path
    if get_package_share_directory is None:
        return ''
    try:
        share = get_package_share_directory('psycho_nav')
    except Exception:  # noqa: BLE001
        return ''
    return str(Path(share) / 'config' / 'psychology_env.yaml')


def _get_cfg(cfg: dict, key: str, default):
    if not key:
        return default
    node = cfg
    for part in key.split('.'):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def main() -> None:
    parser = argparse.ArgumentParser(description='2D GUI hierarchical MPC simulator.')
    parser.add_argument('--world', default='')
    parser.add_argument('--persona-file', default='')
    parser.add_argument('--persona', default='default')
    parser.add_argument('--psychology-env-file', default='')
    parser.add_argument('--headless', dest='enable_gui', action='store_false')
    parser.add_argument('--goal-x', type=float, default=None)
    parser.add_argument('--goal-y', type=float, default=None)
    parser.add_argument('--goals', default='')
    parser.add_argument('--auto-goals', default='')
    parser.add_argument('--auto-exit', action='store_true')
    parser.add_argument('--auto-max-steps', type=int, default=0)
    parser.add_argument('--max-steps', type=int, default=800)
    parser.add_argument('--no-psych', dest='enable_psych', action='store_false')
    parser.add_argument('--no-dynamic', dest='enable_dynamic', action='store_false')
    parser.add_argument('--no-static', dest='enable_static', action='store_false')
    parser.add_argument('--no-highlevel', dest='enable_highlevel', action='store_false')
    parser.add_argument('--no-lowlevel', dest='enable_lowlevel', action='store_false')
    parser.add_argument('--no-groups', dest='enable_groups', action='store_false')
    parser.add_argument('--no-prediction', dest='enable_prediction', action='store_false')
    parser.set_defaults(
        enable_gui=True,
        enable_psych=True,
        enable_dynamic=True,
        enable_static=True,
        enable_highlevel=True,
        enable_lowlevel=True,
        enable_groups=True,
        enable_prediction=True,
    )
    args = parser.parse_args()

    if not args.world:
        if get_package_share_directory is None:
            raise RuntimeError('world file not provided and ament_index not available')
        share = get_package_share_directory('psycho_nav_2d')
        args.world = str(Path(share) / 'config' / 'world_2d_mpc.yaml')

    args.persona_file = _resolve_persona_path(args.persona_file)
    args.psychology_env_file = _resolve_env_path(args.psychology_env_file)

    config = yaml.safe_load(Path(args.world).read_text())
    app = HierarchicalMPCApp(config, args)
    if args.enable_gui:
        if args.auto_goals:
            auto_goals = _parse_goals_string(args.auto_goals)
            app.set_auto_goals(auto_goals)
        tk.mainloop()
    else:
        if args.goals:
            goals = _parse_goals_string(args.goals)
            raise SystemExit(app.run_headless_sequence(goals, args.max_steps))
        if args.goal_x is None or args.goal_y is None:
            raise SystemExit('headless mode requires --goal-x and --goal-y or --goals')
        raise SystemExit(app.run_headless((args.goal_x, args.goal_y), args.max_steps))


def _parse_goals_string(value: str) -> List[Tuple[float, float]]:
    goals = []
    for item in value.split(';'):
        item = item.strip()
        if not item:
            continue
        parts = item.split(',')
        if len(parts) != 2:
            raise SystemExit('goals must be in x,y;x,y format')
        goals.append((float(parts[0]), float(parts[1])))
    return goals


if __name__ == '__main__':
    main()
