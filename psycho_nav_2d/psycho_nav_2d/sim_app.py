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
class SimParams:
    dt: float
    plan_rate: float
    horizon: int
    v_samples: int
    w_samples: int
    max_speed: float
    max_yaw_rate: float
    max_accel: float
    max_yaw_accel: float
    goal_tolerance: float
    min_command_speed: float
    obstacle_clearance: float
    planner_clearance: float
    dynamic_clearance: float
    dynamic_cost_scale: float
    dynamic_collision_cost: float
    guard_buffer: float
    static_cost_scale: float
    dynamic_range: float
    path_weight: float
    goal_weight: float
    smooth_weight: float
    psych_weight: float
    heading_weight: float
    speed_weight: float
    dwb_path_align: float
    dwb_path_dist: float
    dwb_goal_dist: float
    dwb_goal_align: float
    dwb_obstacle: float
    dwb_twirling: float
    dwb_prefer_forward: float
    dwb_oscillation: float
    dwb_progress: float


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


class SimulatorApp:
    def __init__(self, config: dict, args) -> None:
        world_cfg = config['world']
        sim_cfg = config['sim']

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

        dwb_cfg = config.get('dwb', sim_cfg.get('dwb', {}))
        self.use_dwb = bool(dwb_cfg.get('enabled', True))

        self.params = SimParams(
            dt=float(sim_cfg['dt']),
            plan_rate=float(sim_cfg['plan_rate']),
            horizon=int(sim_cfg['horizon']),
            v_samples=int(sim_cfg['v_samples']),
            w_samples=int(sim_cfg['w_samples']),
            max_speed=float(sim_cfg['max_speed']),
            max_yaw_rate=float(sim_cfg['max_yaw_rate']),
            max_accel=float(sim_cfg['max_accel']),
            max_yaw_accel=float(sim_cfg['max_yaw_accel']),
            goal_tolerance=float(sim_cfg['goal_tolerance']),
            min_command_speed=float(sim_cfg['min_command_speed']),
            obstacle_clearance=float(sim_cfg['obstacle_clearance']),
            planner_clearance=float(sim_cfg.get('planner_clearance', sim_cfg['obstacle_clearance'])),
            dynamic_clearance=float(sim_cfg.get('dynamic_clearance', 0.15)),
            dynamic_cost_scale=float(sim_cfg.get('dynamic_cost_scale', 6.0)),
            dynamic_collision_cost=float(sim_cfg.get('dynamic_collision_cost', 1e6)),
            guard_buffer=float(sim_cfg.get('guard_buffer', 0.05)),
            static_cost_scale=float(sim_cfg.get('static_cost_scale', 100.0)),
            dynamic_range=float(sim_cfg.get('dynamic_range', 6.0)),
            path_weight=float(sim_cfg['path_weight']),
            goal_weight=float(sim_cfg['goal_weight']),
            smooth_weight=float(sim_cfg['smooth_weight']),
            psych_weight=float(sim_cfg['psych_weight']),
            heading_weight=float(sim_cfg['heading_weight']),
            speed_weight=float(sim_cfg['speed_weight']),
            dwb_path_align=float(dwb_cfg.get('path_align_scale', 32.0)),
            dwb_path_dist=float(dwb_cfg.get('path_dist_scale', 32.0)),
            dwb_goal_dist=float(dwb_cfg.get('goal_dist_scale', 24.0)),
            dwb_goal_align=float(dwb_cfg.get('goal_align_scale', 12.0)),
            dwb_obstacle=float(dwb_cfg.get('obstacle_scale', 1.0)),
            dwb_twirling=float(dwb_cfg.get('twirling_scale', 2.0)),
            dwb_prefer_forward=float(dwb_cfg.get('prefer_forward_scale', 6.0)),
            dwb_oscillation=float(dwb_cfg.get('oscillation_scale', 8.0)),
            dwb_progress=float(dwb_cfg.get('progress_scale', 8.0)),
        )
        self.corner_avoid_radius = float(sim_cfg.get('corner_avoid_radius', 0.4))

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

        self.planner = Planner2D(
            (self.min_x, self.max_x, self.min_y, self.max_y),
            self.resolution,
            self.obstacles,
            self.robot.radius + self.params.planner_clearance,
        )
        self.goal: Optional[Tuple[float, float]] = None
        self.path: List[Tuple[float, float]] = []
        self.traj: List[Tuple[float, float]] = []
        self.last_plan_time = 0.0
        self.sim_time = 0.0
        self.render_interval = 1.0 / float(sim_cfg.get('render_rate', 20.0))
        self.last_render_time = -1e9
        self.last_cmd_w_sign = 0

        self.gui_enabled = bool(getattr(args, 'enable_gui', True))
        self.root = None
        self.canvas = None
        self.status = None
        if self.gui_enabled:
            self.root = tk.Tk()
            self.root.title('PsychoNav 2D Simulator')
            width_px = int((self.max_x - self.min_x) * self.scale)
            height_px = int((self.max_y - self.min_y) * self.scale)
            self.canvas = tk.Canvas(self.root, width=width_px, height=height_px, bg='white')
            self.canvas.pack()
            self.status = tk.Label(self.root, text='Click to set goal')
            self.status.pack()
            self.canvas.bind('<Button-1>', self._on_click)

            self._draw_static()
            self._tick()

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
            if mode == 'static':
                speed = 0.0
            for idx in range(count):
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
        x, y = self._canvas_to_world(event.x, event.y)
        self._reset_for_new_goal((x, y))

    def _reset_for_new_goal(self, goal: Tuple[float, float]) -> None:
        self.goal = goal
        self.path = []
        self.traj = []
        self.robot.v = 0.0
        self.robot.w = 0.0
        self.last_cmd_w_sign = 0
        self._plan_path(force=True)

    def _plan_path(self, force: bool = False) -> None:
        if not self.enable_highlevel:
            return
        now = time.time()
        if not force and (now - self.last_plan_time) < 1.0 / max(self.params.plan_rate, 1e-3):
            return
        if self.goal is None:
            return
        self.path = self.planner.plan((self.robot.x, self.robot.y), self.goal)
        self.last_plan_time = now

    def _tick(self) -> None:
        self._update_people()
        self._plan_path()
        self._step_robot()
        if self.sim_time - self.last_render_time >= self.render_interval:
            self._draw_dynamic()
            self.last_render_time = self.sim_time
        self.sim_time += self.params.dt
        self.root.after(int(self.params.dt * 1000), self._tick)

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
            person.x += person.vx * self.params.dt
            person.y += person.vy * self.params.dt
            if person.x < self.min_x or person.x > self.max_x or person.y < self.min_y or person.y > self.max_y:
                person.x, person.y = self._random_point(rng)
                person.target = self._random_point(rng)

    def _step_robot(self) -> None:
        if self.goal is None:
            return
        if self.enable_lowlevel:
            cmd_v, cmd_w = self._select_command()
        else:
            cmd_v, cmd_w = self._direct_command()
        if self.enable_static:
            min_dist = self._static_min_dist(self.robot.x, self.robot.y)
            avoid_thresh = self.robot.radius + self.params.obstacle_clearance + self.corner_avoid_radius
            if min_dist < avoid_thresh:
                nearest = self._nearest_obstacle_point(self.robot.x, self.robot.y)
                if nearest is not None:
                    to_obs = (nearest[0] - self.robot.x, nearest[1] - self.robot.y)
                    heading_vec = (math.cos(self.robot.yaw), math.sin(self.robot.yaw))
                    if (to_obs[0] * heading_vec[0] + to_obs[1] * heading_vec[1]) > 0.0:
                        away_heading = math.atan2(self.robot.y - nearest[1], self.robot.x - nearest[0])
                        yaw_err = _wrap_angle(away_heading - self.robot.yaw)
                        cmd_w = max(min(yaw_err, self.params.max_yaw_rate), -self.params.max_yaw_rate)
                        if abs(yaw_err) > 0.6:
                            cmd_v = 0.0
                        else:
                            cmd_v = max(self.params.min_command_speed, 0.05)

        next_x = self.robot.x + cmd_v * math.cos(self.robot.yaw) * self.params.dt
        next_y = self.robot.y + cmd_v * math.sin(self.robot.yaw) * self.params.dt
        next_yaw = _wrap_angle(self.robot.yaw + cmd_w * self.params.dt)
        guard_margin = self.robot.radius + self.params.obstacle_clearance + self.params.guard_buffer
        if self.enable_static and self._in_obstacle(next_x, next_y, guard_margin):
            cmd_v = 0.0
            next_x = self.robot.x
            next_y = self.robot.y
            nearest = self._nearest_obstacle_point(self.robot.x, self.robot.y)
            if nearest is not None:
                away_vec = (self.robot.x - nearest[0], self.robot.y - nearest[1])
                goal_vec = None
                if self.goal is not None:
                    goal_vec = (self.goal[0] - self.robot.x, self.goal[1] - self.robot.y)
                tangent1 = (-away_vec[1], away_vec[0])
                tangent2 = (away_vec[1], -away_vec[0])
                if goal_vec is not None:
                    dot1 = tangent1[0] * goal_vec[0] + tangent1[1] * goal_vec[1]
                    dot2 = tangent2[0] * goal_vec[0] + tangent2[1] * goal_vec[1]
                    tangent = tangent1 if dot1 >= dot2 else tangent2
                else:
                    tangent = tangent1
                desired_heading = math.atan2(tangent[1], tangent[0])
                yaw_err = _wrap_angle(desired_heading - self.robot.yaw)
                cmd_w = max(min(yaw_err, self.params.max_yaw_rate), -self.params.max_yaw_rate)
                slide_speed = max(self.params.min_command_speed, 0.05)
                cand_x = self.robot.x + slide_speed * math.cos(self.robot.yaw) * self.params.dt
                cand_y = self.robot.y + slide_speed * math.sin(self.robot.yaw) * self.params.dt
                slide_margin = self.robot.radius + self.params.obstacle_clearance
                if not self._in_obstacle(cand_x, cand_y, slide_margin):
                    cmd_v = slide_speed
                    next_x = cand_x
                    next_y = cand_y
                    next_yaw = _wrap_angle(self.robot.yaw + cmd_w * self.params.dt)
        self.robot.v = cmd_v
        self.robot.w = cmd_w
        self.robot.x = next_x
        self.robot.y = next_y
        self.robot.yaw = next_yaw
        w_sign = 0
        if cmd_w > 0.05:
            w_sign = 1
        elif cmd_w < -0.05:
            w_sign = -1
        self.last_cmd_w_sign = w_sign
        self.traj.append((self.robot.x, self.robot.y))

    def _direct_command(self) -> Tuple[float, float]:
        if self.goal is None:
            return 0.0, 0.0
        dx = self.goal[0] - self.robot.x
        dy = self.goal[1] - self.robot.y
        dist = math.hypot(dx, dy)
        if dist < self.params.goal_tolerance:
            return 0.0, 0.0
        target_yaw = math.atan2(dy, dx)
        yaw_err = _wrap_angle(target_yaw - self.robot.yaw)
        v = min(self.params.max_speed, dist)
        w = max(min(yaw_err, self.params.max_yaw_rate), -self.params.max_yaw_rate)
        return v, w

    def _select_command(self) -> Tuple[float, float]:
        best_cost = float('inf')
        best = (0.0, 0.0)
        v_min, v_max = 0.0, self.params.max_speed
        w_min, w_max = -self.params.max_yaw_rate, self.params.max_yaw_rate
        max_dv = self.params.max_accel * self.params.dt
        max_dw = self.params.max_yaw_accel * self.params.dt
        v_min = max(v_min, self.robot.v - max_dv)
        v_max = min(v_max, self.robot.v + max_dv)
        w_min = max(w_min, self.robot.w - max_dw)
        w_max = min(w_max, self.robot.w + max_dw)
        v_samples = max(self.params.v_samples, 2)
        w_samples = max(self.params.w_samples, 2)
        for i in range(v_samples):
            v = v_min + (v_max - v_min) * i / (v_samples - 1)
            for j in range(w_samples):
                w = w_min + (w_max - w_min) * j / (w_samples - 1)
                cost = self._simulate_cost(v, w)
                if cost < best_cost:
                    best_cost = cost
                    best = (v, w)
        v, w = best
        if abs(v) < self.params.min_command_speed and self.goal is not None:
            v = self.params.min_command_speed
        return v, w

    def _simulate_cost(self, v: float, w: float) -> float:
        if self.use_dwb:
            return self._dwb_cost(v, w)
        x = self.robot.x
        y = self.robot.y
        yaw = self.robot.yaw
        total = 0.0
        for step in range(self.params.horizon):
            x += v * math.cos(yaw) * self.params.dt
            y += v * math.sin(yaw) * self.params.dt
            yaw = _wrap_angle(yaw + w * self.params.dt)
            total += self._cost_at(x, y, yaw, step * self.params.dt, v, w)
        return total

    def _dwb_cost(self, v: float, w: float) -> float:
        if self.goal is None:
            return 0.0
        x = self.robot.x
        y = self.robot.y
        yaw = self.robot.yaw
        states = []
        obs_cost = 0.0
        for step in range(self.params.horizon):
            x += v * math.cos(yaw) * self.params.dt
            y += v * math.sin(yaw) * self.params.dt
            yaw = _wrap_angle(yaw + w * self.params.dt)
            if self.enable_static and self._in_obstacle(
                x, y, self.robot.radius + self.params.obstacle_clearance
            ):
                return float('inf')
            if self.enable_static:
                obs_cost += self._static_clearance_cost(x, y)
            if self.enable_dynamic:
                obs_cost += self._dynamic_cost(x, y, step * self.params.dt)
            states.append((x, y, yaw))

        end_x, end_y, end_yaw = states[-1]
        path_dist = math.sqrt(self._path_cost(end_x, end_y))
        goal_dist = math.hypot(self.goal[0] - end_x, self.goal[1] - end_y)
        path_heading = self._path_heading_at(end_x, end_y)
        if path_heading is None:
            path_align = 0.0
        else:
            path_align = _wrap_angle(path_heading - end_yaw) ** 2
        goal_heading = math.atan2(self.goal[1] - end_y, self.goal[0] - end_x)
        goal_align = _wrap_angle(goal_heading - end_yaw) ** 2
        twirling = abs(w) / max(self.params.max_yaw_rate, 1e-3)
        prefer_forward = max(0.0, (self.params.max_speed - v) / max(self.params.max_speed, 1e-3))
        progress = math.hypot(end_x - self.robot.x, end_y - self.robot.y)
        max_progress = self.params.max_speed * self.params.dt * self.params.horizon
        progress_cost = max(0.0, max_progress - progress) / max(max_progress, 1e-3)
        w_sign = 0
        if w > 0.05:
            w_sign = 1
        elif w < -0.05:
            w_sign = -1
        oscillation = 1.0 if (self.last_cmd_w_sign != 0 and w_sign != 0 and w_sign != self.last_cmd_w_sign) else 0.0
        obs_cost /= max(len(states), 1)

        return (
            self.params.dwb_path_align * path_align
            + self.params.dwb_path_dist * path_dist
            + self.params.dwb_goal_dist * goal_dist
            + self.params.dwb_goal_align * goal_align
            + self.params.dwb_obstacle * obs_cost
            + self.params.dwb_twirling * twirling
            + self.params.dwb_prefer_forward * prefer_forward
            + self.params.dwb_oscillation * oscillation
            + self.params.dwb_progress * progress_cost
        )

    def _cost_at(self, x: float, y: float, yaw: float, t: float, v: float, w: float) -> float:
        if self.goal is None:
            return 0.0
        path_cost = self._path_cost(x, y)
        goal_cost = math.hypot(self.goal[0] - x, self.goal[1] - y)
        heading = self._heading_cost(x, y, yaw)
        speed_cost = (v - self.params.max_speed) ** 2
        smooth_cost = (v - self.robot.v) ** 2 + (w - self.robot.w) ** 2
        obstacle_cost = 0.0
        if self.enable_static:
            if self._in_obstacle(x, y, self.robot.radius + self.params.obstacle_clearance):
                return 1e6
            obstacle_cost += self._static_clearance_cost(x, y)
        if self.enable_dynamic:
            obstacle_cost += self._dynamic_cost(x, y, t)

        psych_cost = 0.0
        if self.enable_psych:
            psych_cost = self._psych_cost(x, y, yaw, t)

        total = (
            self.params.path_weight * path_cost
            + self.params.goal_weight * goal_cost
            + self.params.heading_weight * heading
            + self.params.speed_weight * speed_cost
            + self.params.smooth_weight * smooth_cost
            + self.params.psych_weight * psych_cost
            + obstacle_cost
        )
        return total

    def _path_cost(self, x: float, y: float) -> float:
        if not self.path:
            return 0.0
        return min((x - px) ** 2 + (y - py) ** 2 for px, py in self.path)

    def _heading_cost(self, x: float, y: float, yaw: float) -> float:
        if not self.path:
            return 0.0
        px, py = self.path[min(len(self.path) - 1, 1)]
        target = math.atan2(py - y, px - x)
        return _wrap_angle(target - yaw) ** 2

    def _path_heading_at(self, x: float, y: float) -> Optional[float]:
        if len(self.path) < 2:
            return None
        best_idx = 0
        best_dist = float('inf')
        for idx, (px, py) in enumerate(self.path):
            dist = (x - px) ** 2 + (y - py) ** 2
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx >= len(self.path) - 1:
            best_idx = len(self.path) - 2
        p0 = self.path[best_idx]
        p1 = self.path[best_idx + 1]
        return math.atan2(p1[1] - p0[1], p1[0] - p0[0])

    def _dynamic_cost(self, x: float, y: float, t: float) -> float:
        cost = 0.0
        for person in self.people:
            px = person.x + person.vx * t if self.enable_prediction else person.x
            py = person.y + person.vy * t if self.enable_prediction else person.y
            dist = math.hypot(x - px, y - py)
            if dist > self.params.dynamic_range:
                continue
            clearance = (
                self.robot.radius
                + person.radius
                + self.params.obstacle_clearance
                + self.params.dynamic_clearance
            )
            if dist < clearance:
                cost += self.params.dynamic_collision_cost
            else:
                cost += self.params.dynamic_cost_scale / max(dist - clearance + 0.2, 0.2)
        return cost

    def _psych_cost(self, x: float, y: float, yaw: float, t: float) -> float:
        if self.psych_model is None or PedestrianObservation is None:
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

    def _nearest_obstacle_point(self, x: float, y: float) -> Optional[Tuple[float, float]]:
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

    def _static_clearance_cost(self, x: float, y: float) -> float:
        clearance = self.robot.radius + self.params.obstacle_clearance
        best = float('inf')
        for obs in self.obstacles:
            dx = max(obs.x - x, 0.0, x - (obs.x + obs.w))
            dy = max(obs.y - y, 0.0, y - (obs.y + obs.h))
            dist = math.hypot(dx, dy)
            if dist < best:
                best = dist
        if best < clearance:
            return self.params.static_cost_scale * (clearance - best + 0.05)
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
        self.sim_time = 0.0
        for _ in range(max_steps):
            self._update_people()
            self._plan_path()
            self._step_robot()
            self.sim_time += self.params.dt
            dist = math.hypot(self.goal[0] - self.robot.x, self.goal[1] - self.robot.y)
            if dist <= self.params.goal_tolerance:
                print(f"Reached goal: dist={dist:.3f}")
                return 0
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


def _parse_goals_string(value: str) -> List[Tuple[float, float]]:
    goals: List[Tuple[float, float]] = []
    if not value:
        return goals
    for item in value.split(';'):
        if not item.strip():
            continue
        parts = item.split(',')
        if len(parts) != 2:
            continue
        goals.append((float(parts[0]), float(parts[1])))
    return goals


def main() -> None:
    parser = argparse.ArgumentParser(description='2D GUI simulator for psycho navigation.')
    parser.add_argument('--world', default='')
    parser.add_argument('--persona-file', default='')
    parser.add_argument('--persona', default='default')
    parser.add_argument('--psychology-env-file', default='')
    parser.add_argument('--headless', dest='enable_gui', action='store_false')
    parser.add_argument('--goal-x', type=float, default=None)
    parser.add_argument('--goal-y', type=float, default=None)
    parser.add_argument('--goals', default='')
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
        args.world = str(Path(share) / 'config' / 'world_2d.yaml')

    args.persona_file = _resolve_persona_path(args.persona_file)
    args.psychology_env_file = _resolve_env_path(args.psychology_env_file)

    config = yaml.safe_load(Path(args.world).read_text())
    app = SimulatorApp(config, args)
    if args.enable_gui:
        tk.mainloop()
        return

    goals = _parse_goals_string(args.goals)
    if not goals and args.goal_x is not None and args.goal_y is not None:
        goals = [(float(args.goal_x), float(args.goal_y))]
    if not goals:
        raise RuntimeError('headless requires --goals or --goal-x/--goal-y')
    app.run_headless_sequence(goals, int(args.max_steps))


if __name__ == '__main__':
    main()
