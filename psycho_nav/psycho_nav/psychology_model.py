"""Psychological state estimator for pedestrians encountered while guiding."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import yaml


@dataclass
class Persona:
    name: str
    age_group: str
    gender: str
    cultural_zone: str
    comfort_radius: float
    personal_space: float
    cohesion_strength: float
    preferred_side: str
    reaction_time: float
    anxiety_gain: float
    impatience_gain: float
    trust_gain: float
    speed_mean: float
    speed_std: float
    pedestrian_field_of_view: float
    social_force_A: float = 2.0
    social_force_B: float = 0.5
    anticipation_gain: float = 1.0
    anticipation_time_horizon: float = 2.0
    lateral_bias_gain: float = 0.3
    group_repulsion_gain: float = 1.0
    attention_distance: float = 6.0
    personal_space_a: float = 1.2
    personal_space_b: float = 0.6
    personal_space_r0: float = 1.0
    group_radius_padding: float = 0.6
    group_min_size: int = 2
    side_lane_offset: float = 0.5
    density_radius: float = 3.0
    density_fov_deg: float = 120.0
    wall_desired_distance: float = 1.0
    lane_theta_weight: float = 1.0
    sign_influence_radius: float = 3.0
    alpha_ps: float = 1.0
    alpha_grp: float = 1.0
    alpha_side: float = 0.6
    alpha_dens: float = 0.4
    alpha_wall: float = 0.2
    alpha_lane: float = 0.2
    alpha_sign: float = 0.2
    lead_weight: float = 0.3
    lead_distance: float = 1.2
    cost_gradient_step: float = 0.15
    cost_bias_gain: float = 1.0
    literature_sources: List[str] = field(default_factory=list)


class PersonaLoader:
    """Loads persona parameters from YAML for quick experimentation."""

    def __init__(self, yaml_path: Path):
        self.yaml_path = Path(yaml_path)
        self._personas: Dict[str, Persona] = {}
        self._load()

    def _load(self) -> None:
        data = yaml.safe_load(self.yaml_path.read_text())
        for key, cfg in data['personas'].items():
            self._personas[key] = Persona(name=key, **cfg)

    def get(self, persona_name: str) -> Persona:
        if persona_name not in self._personas:
            raise KeyError(f"Persona '{persona_name}' not found in {self.yaml_path}")
        return self._personas[persona_name]


@dataclass
class SignInfo:
    position: Tuple[float, float]
    direction: Tuple[float, float]
    range: float
    weight: float = 1.0


@dataclass
class PsychologicalEnvironment:
    side_lane_direction: Tuple[float, float] = (1.0, 0.0)
    side_lane_center: Tuple[float, float] = (0.0, 0.0)
    corridor_centerline: Tuple[float, float, float, float] | None = None
    lane_centerline: Tuple[float, float, float, float] | None = None
    signs: List[SignInfo] = field(default_factory=list)


class EnvironmentLoader:
    def __init__(self, yaml_path: Path):
        self.yaml_path = Path(yaml_path)
        self._env = PsychologicalEnvironment()
        self._load()

    def _load(self) -> None:
        if not self.yaml_path.exists():
            return
        data = yaml.safe_load(self.yaml_path.read_text()) or {}
        cfg = data.get('environment', {})
        side_dir = cfg.get('side_lane_direction', self._env.side_lane_direction)
        side_center = cfg.get('side_lane_center', self._env.side_lane_center)
        corridor = cfg.get('corridor_centerline')
        lane = cfg.get('lane_centerline')
        signs_cfg = cfg.get('signs', [])
        signs = []
        for entry in signs_cfg:
            position = tuple(entry.get('position', (0.0, 0.0)))
            direction = tuple(entry.get('direction', (1.0, 0.0)))
            signs.append(SignInfo(position=position, direction=direction, range=entry.get('range', 3.0),
                                  weight=entry.get('weight', 1.0)))
        self._env = PsychologicalEnvironment(
            side_lane_direction=tuple(side_dir),
            side_lane_center=tuple(side_center),
            corridor_centerline=tuple(corridor) if corridor else None,
            lane_centerline=tuple(lane) if lane else None,
            signs=signs,
        )

    def get(self) -> PsychologicalEnvironment:
        return self._env


@dataclass
class PsychologicalState:
    calm: float
    anxious: float
    impatient: float
    trusting: float
    proxemic_cost: float
    anticipation_cost: float
    crowding_cost: float


@dataclass
class PedestrianObservation:
    x: float
    y: float
    vx: float
    vy: float
    group_id: int = -1


def _unit(vec: Tuple[float, float]) -> Tuple[float, float]:
    norm = math.hypot(vec[0], vec[1])
    if norm < 1e-6:
        return 0.0, 0.0
    return vec[0] / norm, vec[1] / norm


def _wrap_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def _distance_to_line(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx = x2 - x1
    dy = y2 - y1
    if abs(dx) + abs(dy) < 1e-6:
        return math.hypot(px - x1, py - y1)
    num = abs(dy * px - dx * py + x2 * y1 - y2 * x1)
    den = math.hypot(dx, dy)
    return num / den


def _signed_distance_to_line(px: float, py: float, x1: float, y1: float,
                             dir_x: float, dir_y: float) -> float:
    dir_x, dir_y = _unit((dir_x, dir_y))
    n_perp = (-dir_y, dir_x)
    return n_perp[0] * (px - x1) + n_perp[1] * (py - y1)


class PsychologicalStateModel:
    """Creates continuous psychological costs for use by the planner."""

    def __init__(self, persona: Persona, environment: PsychologicalEnvironment | None = None):
        self.persona = persona
        self.environment = environment or PsychologicalEnvironment()

    def _sigmoid(self, value: float, gain: float) -> float:
        return 1.0 / (1.0 + math.exp(-gain * value))

    def _within_fov(self, x: float, y: float) -> bool:
        if self.persona.pedestrian_field_of_view <= 0.0:
            return True
        half_fov = math.radians(self.persona.pedestrian_field_of_view * 0.5)
        angle = math.atan2(y, x)
        return abs(angle) <= half_fov

    def evaluate(self, relative_positions: List[Tuple[float, float]]) -> PsychologicalState:
        """Estimate state from relative pedestrian coordinates (x, y)."""

        proxemic_cost = 0.0
        anticipation_cost = 0.0
        crowding_cost = 0.0

        for x, y in relative_positions:
            distance = math.hypot(x, y)
            if distance > self.persona.attention_distance or not self._within_fov(x, y):
                continue
            bearing = math.atan2(y, x)
            side_bias = -1.0 if self.persona.preferred_side == 'left' else 1.0

            proxemic_cost += math.exp(-distance / self.persona.personal_space)

            # Anticipation term inspired by Moussaïd et al. anticipatory gap model.
            if distance > 1e-3:
                relative_ttc = max(distance * math.cos(bearing * side_bias), 1e-3)
                anticipation_cost += 1.0 / relative_ttc

            crowding_cost += 1.0 / max(distance - self.persona.comfort_radius, 0.2)

        proximity_factor = proxemic_cost / max(len(relative_positions), 1)
        anticipation_factor = anticipation_cost / max(len(relative_positions), 1)
        crowd_factor = crowding_cost / max(len(relative_positions), 1)

        calm = 1.0 - self._sigmoid(proximity_factor, self.persona.anxiety_gain)
        anxious = self._sigmoid(proximity_factor + anticipation_factor, self.persona.anxiety_gain)
        impatient = self._sigmoid(anticipation_factor + crowd_factor, self.persona.impatience_gain)
        trusting = self._sigmoid(1.0 - crowd_factor, self.persona.trust_gain)

        return PsychologicalState(
            calm=calm,
            anxious=anxious,
            impatient=impatient,
            trusting=trusting,
            proxemic_cost=proximity_factor,
            anticipation_cost=anticipation_factor,
            crowding_cost=crowd_factor,
        )

    def _social_force_vector(self, observations: List[PedestrianObservation]) -> Tuple[float, float]:
        """Compute a local-frame repulsion vector using literature-inspired terms."""
        if not observations:
            return 0.0, 0.0

        force_x = 0.0
        force_y = 0.0
        for obs in observations:
            distance = math.hypot(obs.x, obs.y)
            if distance < 1e-3:
                continue
            if distance > self.persona.attention_distance or not self._within_fov(obs.x, obs.y):
                continue

            proxemic = math.exp(-distance / max(self.persona.personal_space, 1e-3))
            social = self.persona.social_force_A * math.exp(
                (self.persona.comfort_radius - distance) / max(self.persona.social_force_B, 1e-3)
            )

            closing_speed = -((obs.x * obs.vx + obs.y * obs.vy) / distance)
            anticipation = 0.0
            if closing_speed > 1e-3:
                ttc = distance / closing_speed
                anticipation = math.exp(-ttc / max(self.persona.anticipation_time_horizon, 1e-3))

            weight = proxemic + social + self.persona.anticipation_gain * anticipation
            group_weight = self.persona.group_repulsion_gain if obs.group_id >= 0 else 1.0

            force_x += -obs.x / distance * weight * group_weight
            force_y += -obs.y / distance * weight * group_weight

        lateral_bias = self.persona.lateral_bias_gain
        if self.persona.preferred_side == 'left':
            force_y += lateral_bias
        else:
            force_y -= lateral_bias

        return force_x, force_y

    def _anisotropic_distance(self, rel_x: float, rel_y: float, heading: float) -> float:
        cos_h = math.cos(heading)
        sin_h = math.sin(heading)
        rot_x = cos_h * rel_x + sin_h * rel_y
        rot_y = -sin_h * rel_x + cos_h * rel_y
        a = max(self.persona.personal_space_a, 1e-3)
        b = max(self.persona.personal_space_b, 1e-3)
        d2 = (rot_x / a) ** 2 + (rot_y / b) ** 2
        return math.sqrt(d2)

    def _phi_personal_space(self, robot_pos: Tuple[float, float],
                            pedestrians: List[PedestrianObservation]) -> float:
        total = 0.0
        for ped in pedestrians:
            rel_x = robot_pos[0] - ped.x
            rel_y = robot_pos[1] - ped.y
            heading = math.atan2(ped.vy, ped.vx) if abs(ped.vx) + abs(ped.vy) > 1e-3 else 0.0
            d_aniso = self._anisotropic_distance(rel_x, rel_y, heading)
            r0 = max(self.persona.personal_space_r0, 1e-3)
            total += math.exp(-(d_aniso ** 2) / (r0 ** 2))
        return total

    def _phi_group(self, robot_pos: Tuple[float, float],
                   pedestrians: List[PedestrianObservation]) -> float:
        groups: Dict[int, List[PedestrianObservation]] = {}
        for ped in pedestrians:
            if ped.group_id < 0:
                continue
            groups.setdefault(ped.group_id, []).append(ped)
        total = 0.0
        for members in groups.values():
            if len(members) < self.persona.group_min_size:
                continue
            cx = sum(p.x for p in members) / len(members)
            cy = sum(p.y for p in members) / len(members)
            max_dist = 0.0
            for p in members:
                max_dist = max(max_dist, math.hypot(p.x - cx, p.y - cy))
            radius = max_dist + self.persona.group_radius_padding
            if radius <= 1e-3:
                continue
            d = math.hypot(robot_pos[0] - cx, robot_pos[1] - cy)
            total += math.exp(-(d ** 2) / (radius ** 2))
        return total

    def _phi_side(self, robot_pos: Tuple[float, float]) -> float:
        dir_x, dir_y = _unit(self.environment.side_lane_direction)
        if abs(dir_x) + abs(dir_y) < 1e-6:
            return 0.0
        n_perp = (-dir_y, dir_x)
        sign = 1.0 if self.persona.preferred_side == 'right' else -1.0
        lane_center = self.environment.side_lane_center
        offset = sign * self.persona.side_lane_offset
        target_x = lane_center[0] + n_perp[0] * offset
        target_y = lane_center[1] + n_perp[1] * offset
        delta = n_perp[0] * (robot_pos[0] - target_x) + n_perp[1] * (robot_pos[1] - target_y)
        return delta ** 2

    def _phi_density(self, robot_pos: Tuple[float, float], heading: float,
                     pedestrians: List[PedestrianObservation]) -> float:
        radius = max(self.persona.density_radius, 1e-3)
        fov_rad = math.radians(self.persona.density_fov_deg)
        count = 0
        for ped in pedestrians:
            rel_x = ped.x - robot_pos[0]
            rel_y = ped.y - robot_pos[1]
            dist = math.hypot(rel_x, rel_y)
            if dist > radius:
                continue
            angle = _wrap_angle(math.atan2(rel_y, rel_x) - heading)
            if abs(angle) > fov_rad * 0.5:
                continue
            count += 1
        area = max(radius * radius * max(fov_rad, 1e-3), 1e-3)
        rho = count / area
        return rho ** 2

    def _phi_wall(self, robot_pos: Tuple[float, float]) -> float:
        if not self.environment.corridor_centerline:
            return 0.0
        x1, y1, x2, y2 = self.environment.corridor_centerline
        d_center = _distance_to_line(robot_pos[0], robot_pos[1], x1, y1, x2, y2)
        delta = d_center - self.persona.wall_desired_distance
        return delta ** 2

    def _phi_lane(self, robot_pos: Tuple[float, float], heading: float) -> float:
        if not self.environment.lane_centerline:
            return 0.0
        x1, y1, x2, y2 = self.environment.lane_centerline
        dir_x, dir_y = _unit((x2 - x1, y2 - y1))
        lane_theta = math.atan2(dir_y, dir_x)
        delta_perp = _signed_distance_to_line(robot_pos[0], robot_pos[1], x1, y1, dir_x, dir_y)
        delta_theta = _wrap_angle(heading - lane_theta)
        return delta_perp ** 2 + self.persona.lane_theta_weight * (delta_theta ** 2)

    def _phi_sign(self, robot_pos: Tuple[float, float], heading: float) -> float:
        if not self.environment.signs:
            return 0.0
        v_hat = _unit((math.cos(heading), math.sin(heading)))
        total = 0.0
        for sign in self.environment.signs:
            dx = sign.position[0] - robot_pos[0]
            dy = sign.position[1] - robot_pos[1]
            if math.hypot(dx, dy) > sign.range:
                continue
            dir_hat = _unit(sign.direction)
            delta = 1.0 - (v_hat[0] * dir_hat[0] + v_hat[1] * dir_hat[1])
            total += sign.weight * (delta ** 2)
        return total

    def total_cost(self, robot_pos: Tuple[float, float], heading: float,
                   pedestrians: List[PedestrianObservation],
                   follower_pos: Tuple[float, float] | None = None) -> float:
        phi_ps = self._phi_personal_space(robot_pos, pedestrians)
        phi_grp = self._phi_group(robot_pos, pedestrians)
        phi_side = self._phi_side(robot_pos)
        phi_dens = self._phi_density(robot_pos, heading, pedestrians)
        phi_wall = self._phi_wall(robot_pos)
        phi_lane = self._phi_lane(robot_pos, heading)
        phi_sign = self._phi_sign(robot_pos, heading)
        lead_cost = 0.0
        if follower_pos is not None:
            lead_dist = math.hypot(robot_pos[0] - follower_pos[0], robot_pos[1] - follower_pos[1])
            lead_cost = (lead_dist - self.persona.lead_distance) ** 2
        return (
            self.persona.alpha_ps * phi_ps
            + self.persona.alpha_grp * phi_grp
            + self.persona.alpha_side * phi_side
            + self.persona.alpha_dens * phi_dens
            + self.persona.alpha_wall * phi_wall
            + self.persona.alpha_lane * phi_lane
            + self.persona.alpha_sign * phi_sign
            + self.persona.lead_weight * lead_cost
        )

    def cost_gradient(self, robot_pos: Tuple[float, float], heading: float,
                      pedestrians: List[PedestrianObservation],
                      follower_pos: Tuple[float, float] | None = None) -> Tuple[float, float]:
        step = max(self.persona.cost_gradient_step, 1e-3)
        base_x, base_y = robot_pos
        cost_x1 = self.total_cost((base_x + step, base_y), heading, pedestrians, follower_pos)
        cost_x0 = self.total_cost((base_x - step, base_y), heading, pedestrians, follower_pos)
        cost_y1 = self.total_cost((base_x, base_y + step), heading, pedestrians, follower_pos)
        cost_y0 = self.total_cost((base_x, base_y - step), heading, pedestrians, follower_pos)
        grad_x = (cost_x1 - cost_x0) / (2.0 * step)
        grad_y = (cost_y1 - cost_y0) / (2.0 * step)
        return grad_x, grad_y

    def compute_bias_vector(self, robot_pos: Tuple[float, float], heading: float,
                             pedestrians: List[PedestrianObservation],
                             follower_pos: Tuple[float, float] | None = None) -> Tuple[float, float]:
        grad_x, grad_y = self.cost_gradient(robot_pos, heading, pedestrians, follower_pos)
        social_x, social_y = self._social_force_vector([
            PedestrianObservation(
                x=ped.x - robot_pos[0],
                y=ped.y - robot_pos[1],
                vx=ped.vx,
                vy=ped.vy,
                group_id=ped.group_id,
            ) for ped in pedestrians
        ])
        bias_x = -self.persona.cost_bias_gain * grad_x + social_x
        bias_y = -self.persona.cost_bias_gain * grad_y + social_y
        return bias_x, bias_y


def main() -> None:
    perso_path = Path(__file__).resolve().parent.parent / 'config' / 'persona.yaml'
    persona = PersonaLoader(perso_path).get('default')
    model = PsychologicalStateModel(persona)
    sample = model.evaluate([(1.0, 0.3), (2.0, -0.5)])
    print(sample)


if __name__ == '__main__':
    main()
