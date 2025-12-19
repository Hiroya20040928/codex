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
class PsychologicalState:
    calm: float
    anxious: float
    impatient: float
    trusting: float
    proxemic_cost: float
    anticipation_cost: float
    crowding_cost: float


class PsychologicalStateModel:
    """Creates continuous psychological costs for use by the planner."""

    def __init__(self, persona: Persona):
        self.persona = persona

    def _sigmoid(self, value: float, gain: float) -> float:
        return 1.0 / (1.0 + math.exp(-gain * value))

    def evaluate(self, relative_positions: List[Tuple[float, float]]) -> PsychologicalState:
        """Estimate state from relative pedestrian coordinates (x, y)."""

        proxemic_cost = 0.0
        anticipation_cost = 0.0
        crowding_cost = 0.0

        for x, y in relative_positions:
            distance = math.hypot(x, y)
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


def main() -> None:
    perso_path = Path(__file__).resolve().parent.parent / 'config' / 'persona.yaml'
    persona = PersonaLoader(perso_path).get('default')
    model = PsychologicalStateModel(persona)
    sample = model.evaluate([(1.0, 0.3), (2.0, -0.5)])
    print(sample)


if __name__ == '__main__':
    main()
