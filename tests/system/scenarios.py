"""Load bilingual chat scenarios and their observable expectations together."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
import re
import importlib.util


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENARIO_CATALOG = HERE / "expectations.json"


@dataclass(frozen=True)
class Entity:
    name: str
    domain: str
    initial: str
    area: str
    floor: str
    aliases: tuple[str, ...] = ()
    area_aliases: tuple[str, ...] = ()
    exposed: bool = True


@dataclass(frozen=True)
class Step:
    text: str
    checks: dict
    new_chat: bool = False
    wait_seconds: int = 0


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    steps: tuple[Step, ...]
    initial: dict
    language: str = "en"
    required: tuple[str, ...] = ()

    @property
    def case_id(self) -> str:
        return self.id.split("-")[0]


def load_fixture(root: Path = ROOT) -> dict[str, Entity]:
    import yaml

    devices_path = root / "dev/devices"
    if root == ROOT and not devices_path.exists():
        devices_path = HERE / "devices"  # Snapshot staged by the Docker test runner.
    devices = yaml.safe_load((devices_path / "virtual.yaml").read_text(encoding="utf-8"))["devices"]
    spec = importlib.util.spec_from_file_location("fixture_aliases", devices_path / "fixture_aliases.py")
    aliases = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aliases)
    tree = ast.parse((devices_path / "setup_devices.py").read_text(encoding="utf-8"))
    settings = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in {"FLOORS", "ASSIST_DISABLED_DEVICES"}}
    area_floors = {area: floor for floor, areas in settings["FLOORS"].items() for area in areas}
    result = {}
    for name, platforms in devices.items():
        if len(platforms) != 1:
            raise ValueError(f"Expected one platform for fixture device {name}")
        area = next(area for area in area_floors if name.startswith(area + " "))
        spec = platforms[0]
        result[name] = Entity(name, spec["platform"], str(spec["initial_value"]), area, area_floors[area],
                              tuple(aliases.entity_aliases(name, area)), tuple(aliases.METADATA["areas"].get(area, ())),
                              exposed=name not in settings["ASSIST_DISABLED_DEVICES"])
    return result


def expand_states(states: dict, fixture: dict[str, Entity]) -> dict:
    """Expand a named room/floor light group without guessing entity IDs."""
    result = {}
    for name, value in states.items():
        if name.startswith("@lights:"):
            location = name.removeprefix("@lights:")
            names = [e.name for e in fixture.values()
                     if e.domain == "light" and location in (e.area, e.floor)]
            if not names:
                raise ValueError(f"Unknown light group: {name}")
        else:
            if name not in fixture:
                raise ValueError(f"Unknown fixture device: {name}")
            names = [name]
        for target in names:
            allowed = value if isinstance(value, list) else [value]
            if not allowed or any(not isinstance(state, str) or not state for state in allowed):
                raise ValueError(f"Invalid state expectation for {target}")
            result[target] = value
    return result


def load_scenarios(path: Path | None = None) -> list[Scenario]:
    """Share state expectations across translations; keep language checks local."""
    source = path or SCENARIO_CATALOG
    catalog = json.loads(source.read_text(encoding="utf-8"))
    scenarios = []
    for case_id, config in catalog.items():
        if not re.fullmatch(r"[A-Z]\d{2}", case_id) or not config.get("steps"):
            raise ValueError(f"{case_id}: expected a case ID and nonempty steps")
        for language in ("en", "de"):
            steps = []
            for index, spec in enumerate(config["steps"], 1):
                text = spec.get("text", {}).get(language)
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"{case_id} step {index}: missing {language} prompt")
                expected = {key: value for key, value in spec.items()
                            if key not in {"text", "new_chat", "wait_seconds", "localized"}}
                expected.update(spec.get("localized", {}).get(language, {}))
                steps.append(Step(text.strip(), expected, spec.get("new_chat", False), spec.get("wait_seconds", 0)))
            scenarios.append(Scenario(f"{case_id}-{language}", config["title"], tuple(steps),
                                      config.get("initial", {}), language, tuple(config.get("requires", ()))))
    ids = [scenario.id for scenario in scenarios]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Scenario IDs must be nonempty and unique")
    return scenarios


def validate_scenarios(scenarios: list[Scenario], fixture: dict[str, Entity]) -> None:
    allowed = {"states", "speech_all", "speech_none", "readings", "comparisons", "allow_error", "memories_include", "memories_absent"}
    for scenario in scenarios:
        initial = expand_states(scenario.initial, fixture)
        if set(scenario.required) - fixture.keys():
            raise ValueError(f"{scenario.id}: unknown required fixture devices")
        for step in scenario.steps:
            if not isinstance(step.wait_seconds, int) or isinstance(step.wait_seconds, bool) or step.wait_seconds < 0:
                raise ValueError(f"{scenario.id}: wait_seconds must be a nonnegative integer")
            if set(step.checks) - allowed:
                raise ValueError(f"{scenario.id}: unknown check fields {set(step.checks) - allowed}")
            for name, state in expand_states(step.checks.get("states", {}), fixture).items():
                entity = fixture[name]
                allowed_states = state if isinstance(state, list) else [state]
                if not entity.exposed and initial.get(name, entity.initial) not in allowed_states:
                    raise ValueError(f"{scenario.id}: cannot change unexposed device {name}")
            for name in step.checks.get("readings", []):
                if name not in fixture:
                    raise ValueError(f"{scenario.id}: unknown reading {name}")
            for comparison in step.checks.get("comparisons", []):
                names = comparison.get("readings", [])
                if len(names) < 2 or len(set(names)) != len(names) or set(names) - fixture.keys():
                    raise ValueError(f"{scenario.id}: comparison needs at least two distinct fixture readings")
                if set(comparison) - {"readings", "difference"}:
                    raise ValueError(f"{scenario.id}: unknown comparison field")
            for pattern in [*step.checks.get("speech_all", []), *step.checks.get("speech_none", [])]:
                re.compile(pattern)
