"""Exercise the installed agent through Home Assistant's authenticated HTTP API."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import fnmatch
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import shlex
from socket import EAI_AGAIN, gaierror
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tests.system.scenarios import HERE, Entity, Scenario, expand_states, load_fixture, load_scenarios, validate_scenarios
else:
    from .scenarios import HERE, Entity, Scenario, expand_states, load_fixture, load_scenarios, validate_scenarios


class ApiError(RuntimeError):
    pass


DEFAULT_ENV_FILE = HERE.parents[1] / ".env"
DEFAULT_BACKEND = "ollama"
BACKEND_AGENT_SETTINGS = {
    "ollama": "HA_AGENT_ID_OLLAMA",
    "openai_compatible": "HA_AGENT_ID_OPENAI_COMPATIBLE",
}
RETRYABLE_READ_STATUSES = {408, 429, 500, 502, 503, 504}


def read_env_file(path: Path) -> dict[str, str]:
    """Read the runner's HA settings without executing or interpolating values."""
    if not path.exists():
        if path == DEFAULT_ENV_FILE:
            return {}
        raise ValueError(f"Environment file does not exist: {path}")
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        raise ValueError(f"Cannot read environment file: {path}") from None
    settings = {}
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ")
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"Invalid environment setting at {path}:{number}")
        if key not in {"HA_URL", "HA_AGENT_ID", "HA_TOKEN", *BACKEND_AGENT_SETTINGS.values()}:
            continue
        try:
            parts = shlex.split(value, comments=True, posix=True)
        except ValueError:
            raise ValueError(f"Invalid environment setting at {path}:{number}") from None
        if len(parts) > 1:
            raise ValueError(f"Invalid environment setting at {path}:{number}")
        settings[key] = parts[0] if parts else ""
    return settings


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HomeAssistantAPI:
    def __init__(self, base_url: str, token: str, timeout: float = 480, retries: int = 0):
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("HA_URL must be an HTTP(S) URL without embedded credentials")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.retries = retries
        self.retry_events: list[dict] = []
        self.opener = build_opener(NoRedirect())

    def request(self, method: str, path: str, data=None, *, read_only=False):
        payload = None if data is None else json.dumps(data).encode("utf-8")
        request = Request(self.base_url + path, data=payload, method=method, headers={
            "Authorization": f"Bearer {self.token}", "Content-Type": "application/json",
        })
        read_only = read_only or method == "GET"
        for attempt in range(self.retries + 1):
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    return json.load(response)
            except HTTPError as error:
                # Keep response bodies and request headers out of the report.
                failure = f"{method} {path}: HTTP {error.code}"
                retryable = read_only and error.code in RETRYABLE_READ_STATUSES
                error.close()
            except (URLError, HTTPException, OSError, ValueError) as error:
                failure = f"{method} {path}: {type(error).__name__}"
                cause = error.reason if isinstance(error, URLError) else error
                # A refused connection or temporary DNS failure precedes request delivery.
                retryable = isinstance(cause, ConnectionRefusedError) or (
                    isinstance(cause, gaierror) and cause.errno == EAI_AGAIN
                )
                if read_only:
                    retryable |= isinstance(cause, (TimeoutError, ConnectionError, HTTPException))
            if attempt == self.retries or not retryable:
                raise ApiError(failure) from None
            delay = 2 ** min(attempt, 3)
            self.retry_events.append({"request": f"{method} {path}", "error": failure,
                                      "attempt": attempt + 1, "delay_seconds": delay})
            print(f"  {failure}. Retrying in {delay}s.", flush=True)
            time.sleep(delay)

    def states(self):
        return self.request("GET", "/api/states")

    def service(self, domain, service, data, *, response=False, read_only=False):
        suffix = "?return_response" if response else ""
        return self.request("POST", f"/api/services/{domain}/{service}{suffix}", data, read_only=read_only)

    def converse(self, agent_id, text, language="en", conversation_id=None):
        data = {"agent_id": agent_id, "text": text, "language": language}
        if conversation_id is not None:
            data["conversation_id"] = conversation_id
        return self.request("POST", "/api/conversation/process", data)

    def template(self, expression):
        return self.request("POST", "/api/template", {"template": "{{ " + expression + " | tojson }}"}, read_only=True)

    def export_memories(self, agent_id):
        result = self.service("ha_ragent", "export_memories", {"entity_id": agent_id}, response=True, read_only=True)
        payload = result["service_response"]["json"]
        return json.loads(payload) if isinstance(payload, str) else payload

    def import_memories(self, agent_id, payload):
        self.service("ha_ragent", "import_memories", {"entity_id": agent_id, "json": payload})


def resolve_entities(states: list[dict], fixture: dict[str, Entity], virtual_ids: set[str], *, allow_missing=False) -> dict[str, str]:
    result = {}
    for name, entity in fixture.items():
        names = {name.casefold(), f"{name} {entity.domain}".casefold()}
        matches = [state["entity_id"] for state in states
                   if state.get("attributes", {}).get("friendly_name", "").casefold() in names
                   and state["entity_id"].split(".")[0] == entity.domain
                   and state["entity_id"] in virtual_ids]
        if not matches and allow_missing:
            continue
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one virtual {entity.domain} named {name}; found {len(matches)}")
        result[name] = matches[0]
    return result


def missing_requirements(scenario, fixture, entities):
    required = set(expand_states(scenario.initial, fixture)) | set(scenario.required)
    for step in scenario.steps:
        required.update(expand_states(step.checks.get("states", {}), fixture))
        required.update(step.checks.get("readings", []))
        for comparison in step.checks.get("comparisons", []):
            required.update(comparison["readings"])
        required.update(name for name in fixture if name.casefold() in step.text.casefold())
    return sorted(required - entities.keys())


def snapshot(api, entities):
    by_id = {state["entity_id"]: state for state in api.states()}
    missing = set(entities.values()) - set(by_id)
    if missing:
        raise ApiError(f"Fixture entities disappeared: {', '.join(sorted(missing))}")
    return {name: by_id[entity_id] for name, entity_id in entities.items()}


def mismatched_states(actual, expected):
    for name, value in expected.items():
        allowed = value if isinstance(value, list) else [value]
        observed = actual[name]["state"]
        if observed not in allowed:
            yield name, allowed, observed


def state_differences(actual, expected):
    return [f"{name}: expected {allowed}, got {observed}"
            for name, allowed, observed in mismatched_states(actual, expected)]


def poll_states(api, entities, expected, timeout=15):
    deadline = time.monotonic() + timeout
    while True:
        actual = snapshot(api, entities)
        differences = state_differences(actual, expected)
        if not differences or time.monotonic() >= deadline:
            return actual, differences
        time.sleep(min(0.25, max(0, deadline - time.monotonic())))


def set_state(api, entity_id, desired):
    domain = entity_id.split(".")[0]
    if domain in {"light", "switch", "fan", "media_player"} and desired in {"on", "off"}:
        service = "turn_" + desired
    elif domain == "cover" and desired in {"open", "closed"}:
        service = "open_cover" if desired == "open" else "close_cover"
    else:
        raise ValueError(f"Cannot reset {entity_id} to {desired} using supported test actions")
    api.service(domain, service, {"entity_id": entity_id})


def value_pattern(value):
    """Match a whole value, tolerating decimal commas and trailing zeroes."""
    if re.fullmatch(r"-?\d+(?:\.\d+)?", value):
        value = format(Decimal(value).normalize(), "f")
        pattern = re.escape(value).replace(r"\.", "[.,]")
        if "." not in value:
            pattern += r"(?:[.,]0+)?"
        else:
            pattern += "0*"
        return r"(?<![\w.,])" + pattern + r"(?!\d|[.,]\d|[eE][+-]?\d)"
    return r"(?<!\w)" + re.escape(value) + r"(?!\w)"


def speech_checks(speech, checks, current, fixture=None):
    errors = []
    for pattern in checks.get("speech_all", []):
        if not re.search(pattern, speech, re.I):
            errors.append(f"Reply did not match {pattern!r}")
    for pattern in checks.get("speech_none", []):
        if re.search(pattern, speech, re.I):
            errors.append(f"Reply contained forbidden content matching {pattern!r}")
    # Check the observable requirement, without forcing a fixed confirmation.
    if re.search(r"\b(?:light|switch|fan|cover|sensor|binary_sensor|media_player|climate)\.[\w]+\b|\b(?:ha_ragent|intent)__\w+|\bHass[A-Z]\w+", speech):
        errors.append("Reply exposed an internal entity ID or tool name")
    for name in checks.get("readings", []):
        value = current[name]["state"]
        if not re.search(value_pattern(value), speech, re.I):
            errors.append(f"Reply omitted {name}'s current value ({value})")
    for comparison in checks.get("comparisons", []):
        try:
            values = {name: Decimal(current[name]["state"]) for name in comparison["readings"]}
            if not all(value.is_finite() for value in values.values()):
                raise InvalidOperation
        except InvalidOperation:
            errors.append("Cannot compare unavailable or nonnumeric readings")
            continue
        highest, lowest = max(values.values()), min(values.values())
        if highest == lowest:
            if not re.search(r"\b(?:same|equal|gleich)\w*\b", speech, re.I):
                errors.append("Reply did not identify equal readings")
        else:
            winners = [name for name, value in values.items() if value == highest]
            locations = [location for name in winners for location in
                         ((fixture[name].area, *fixture[name].area_aliases) if fixture else (name,))]
            if not any(re.search(r"(?<!\w)" + re.escape(location) + r"(?!\w)", speech, re.I) for location in locations):
                errors.append("Reply omitted the room with the highest current reading")
        if comparison.get("difference") and highest != lowest:
            difference = format(highest - lowest, "f")
            if not re.search(value_pattern(difference), speech, re.I):
                errors.append(f"Reply omitted the current difference ({difference})")
    return errors


def restore_states(api, entities, original, timeout):
    current = snapshot(api, entities)
    errors = []
    for name, before in original.items():
        if current[name]["state"] != before["state"]:
            try:
                set_state(api, entities[name], before["state"])
            except (ApiError, ValueError) as error:
                errors.append(str(error))
    _, differences = poll_states(api, entities, {name: state["state"] for name, state in original.items()}, timeout)
    return errors + differences


def run_scenario(api, scenario: Scenario, fixture, entities, agent_id, state_timeout=15):
    result = {"id": scenario.id, "language": scenario.language, "title": scenario.title, "status": "pass", "turns": [], "errors": []}
    original = snapshot(api, entities)
    result["before"] = {name: state["state"] for name, state in original.items()}
    conversation_id = None
    memories = None
    entry_id = None
    try:
        # Schedule cases require a disposable service entry: reload guarantees timer cleanup.
        if scenario.id.startswith("S"):
            entry_id = api.template(f"config_entry_id({json.dumps(agent_id)})")
            if not entry_id:
                raise ValueError("Cannot identify the selected agent's service entry for timer cleanup")
            api.service("homeassistant", "reload_config_entry", {"entry_id": entry_id})
        if scenario.id.startswith("L"):
            memories = api.export_memories(agent_id)
            api.import_memories(agent_id, {"memories": []})
        initial = expand_states(scenario.initial, fixture)
        for name, desired in initial.items():
            if original[name]["state"] != desired:
                set_state(api, entities[name], desired)
        _, differences = poll_states(api, entities, initial, state_timeout)
        if differences:
            raise ValueError("Setup failed: " + "; ".join(differences))
        expected = {name: state["state"] for name, state in snapshot(api, entities).items()}
        for index, step in enumerate(scenario.steps, 1):
            if step.wait_seconds:
                print(f"  {scenario.id} waiting {step.wait_seconds}s", flush=True)
                time.sleep(step.wait_seconds)
            if step.new_chat:
                conversation_id = None
            started = time.monotonic()
            turn = {"step": index, "text": step.text, "request_conversation_id": conversation_id, "errors": []}
            result["turns"].append(turn)
            try:
                response = api.converse(agent_id, step.text, scenario.language, conversation_id)
            finally:
                turn["elapsed_seconds"] = round(time.monotonic() - started, 3)
            turn["response"] = response
            conversation_id = response.get("conversation_id")
            if not conversation_id:
                turn["errors"].append("API response omitted conversation_id")
            intent = response.get("response", {})
            speech = intent.get("speech", {})
            speech = speech.get("plain", speech.get("ssml", {})).get("speech", "")
            turn["speech"] = speech
            if intent.get("response_type") == "error" and not step.checks.get("allow_error"):
                turn["errors"].append(f"Conversation error: {intent.get('data', {}).get('code', 'unknown')}")
            if not speech.strip():
                turn["errors"].append("Empty agent reply")
            expected.update(expand_states(step.checks.get("states", {}), fixture))
            current, differences = poll_states(api, entities, expected, state_timeout)
            turn["states"] = {name: state["state"] for name, state in current.items()}
            turn["state_mismatches"] = {
                name: {"entity_id": entities[name], "expected": expected[name], "actual": observed}
                for name, _, observed in mismatched_states(current, expected)
            }
            turn["errors"].extend(differences)
            turn["errors"].extend(speech_checks(speech, step.checks, current, fixture))
            if "memories_include" in step.checks or "memories_absent" in step.checks:
                exported = api.export_memories(agent_id)
                contents = " ".join(item["content"] for item in exported["memories"]).casefold()
                for content in step.checks.get("memories_include", []):
                    # A saved device fact may use its exact live entity ID.
                    alternatives = (content.casefold(), entities.get(content, content).casefold(),
                                    *(alias.casefold() for alias in fixture[content].aliases if " " in alias)
                                    ) if content in fixture else (content.casefold(),)
                    if not any(value in contents for value in alternatives):
                        turn["errors"].append(f"Saved memory missing {content!r}")
                for content in step.checks.get("memories_absent", []):
                    if content.casefold() in contents:
                        turn["errors"].append(f"Deleted memory still contains {content!r}")
            print(f"  {scenario.id} turn {index}: {'FAIL' if turn['errors'] else 'ok'}", flush=True)
            if turn["errors"]:
                result["status"] = "fail"
                break
    except (ApiError, ValueError, KeyError, TypeError) as error:
        result["status"] = "error"
        result["errors"].append(str(error))
    finally:
        # Independent cleanup attempts ensure one failure cannot skip the rest.
        cleanup = []
        if entry_id:
            try:
                api.service("homeassistant", "reload_config_entry", {"entry_id": entry_id})
            except ApiError as error:
                cleanup.append(f"Timer cleanup: {error}")
        if memories is not None:
            try:
                api.import_memories(agent_id, memories)
            except ApiError as error:
                cleanup.append(f"Memory restoration: {error}")
        try:
            cleanup.extend(restore_states(api, entities, original, state_timeout))
        except (ApiError, ValueError) as error:
            cleanup.append(f"State restoration: {error}")
        result["cleanup_errors"] = cleanup
        if cleanup:
            result["status"] = "error"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Use tests/run_tests.py unit or integration for the Docker pytest suites.")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="Configuration file (default: repository .env)")
    parser.add_argument("--url", help="Home Assistant URL; overrides HA_URL")
    parser.add_argument("--backend", choices=BACKEND_AGENT_SETTINGS, default=DEFAULT_BACKEND,
                        help="Select one configured LLM backend for every scenario (default: ollama)")
    parser.add_argument("--agent", help="Override the selected backend's conversation entity ID")
    parser.add_argument("--case", action="append", default=[], help="Case ID or glob, repeatable (e.g. C*)")
    parser.add_argument("--language", choices=("en", "de", "all"), default="all", help="Run paired languages or select one (default: all)")
    parser.add_argument("--list", action="store_true", help="List selected scenarios without connecting")
    parser.add_argument("--show-prompts", action="store_true", help="List copyable prompts and timing without connecting")
    parser.add_argument("--timeout", type=float, default=480, help="HTTP timeout in seconds, including model cold start")
    parser.add_argument("--retries", type=int, default=2, help="Extra attempts for transient read or pre-connection errors (default: 2)")
    parser.add_argument("--state-timeout", type=float, default=15, help="Wait for final device states, including cover movement")
    parser.add_argument("--report", type=Path, default=HERE / "results/latest.json")
    args = parser.parse_args(argv)
    try:
        settings = read_env_file(args.env_file)
        args.url = args.url or os.environ.get("HA_URL") or settings.get("HA_URL") or "http://localhost:8123"
        agent_setting = BACKEND_AGENT_SETTINGS[args.backend]
        for source in (os.environ, settings):
            if args.agent:
                break
            args.agent = source.get(agent_setting)
            if not args.agent and args.backend == DEFAULT_BACKEND:
                args.agent = source.get("HA_AGENT_ID")
        fixture = load_fixture()
        scenarios = load_scenarios()
        validate_scenarios(scenarios, fixture)
        if args.language != "all":
            scenarios = [scenario for scenario in scenarios if scenario.language == args.language]
        if args.case:
            for pattern in args.case:
                if not any(fnmatch.fnmatchcase(value, pattern) for scenario in scenarios for value in (scenario.id, scenario.case_id)):
                    parser.error(f"No cases match {pattern!r}")
            scenarios = [scenario for scenario in scenarios if any(fnmatch.fnmatchcase(value, p)
                         for p in args.case for value in (scenario.id, scenario.case_id))]
        if args.list or args.show_prompts:
            for scenario in scenarios:
                print(f"{scenario.id}: {scenario.title} ({len(scenario.steps)} turns)")
                if args.show_prompts:
                    for index, step in enumerate(scenario.steps, 1):
                        if step.new_chat:
                            print("  [New chat]")
                        if step.wait_seconds:
                            print(f"  [Wait {step.wait_seconds} seconds]")
                        print(f"  {index}. {step.text}")
            return 0
        if not args.agent or not args.agent.startswith("conversation."):
            parser.error(f"Set {agent_setting} to the {args.backend} conversation entity ID, or pass --agent")
        if args.timeout <= 0 or args.state_timeout < 0:
            parser.error("Timeout must be positive; state timeout must be nonnegative")
        if args.retries < 0:
            parser.error("Retries must be nonnegative")
        token = os.environ.get("HA_TOKEN") or settings.get("HA_TOKEN")
        if not token:
            parser.error(f"Set HA_TOKEN in {args.env_file} or the environment to a Home Assistant long-lived access token")
        api = HomeAssistantAPI(args.url, token, args.timeout, args.retries)
        states = api.states()
        agent = next((state for state in states if state["entity_id"] == args.agent), None)
        ragent_ids = api.template("integration_entities('ha_ragent') | list")
        if not agent or args.agent not in ragent_ids or agent["state"] == "unavailable":
            raise ValueError("Selected entity is not an available HA-RAGent conversation agent")
        virtual_ids = set(api.template("integration_entities('virtual') | list"))
        entities = resolve_entities(states, fixture, virtual_ids, allow_missing=True)
        if not entities:
            raise ValueError("No development fixture entities were found in Virtual Components")
        config = api.request("GET", "/api/config")
        report = {"started_at": datetime.now(timezone.utc).isoformat(), "url": args.url,
                  "backend": args.backend, "agent_id": args.agent, "ha_version": config.get("version"),
                  "retries": api.retry_events,
                  "missing_fixture_devices": sorted(fixture.keys() - entities.keys()), "results": []}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        for scenario in scenarios:
            print(f"{scenario.id}: {scenario.title}", flush=True)
            missing = missing_requirements(scenario, fixture, entities)
            if missing:
                result = {"id": scenario.id, "title": scenario.title, "status": "blocked", "turns": [],
                          "errors": ["Missing virtual fixture devices: " + ", ".join(missing)]}
            else:
                result = run_scenario(api, scenario, fixture, entities, args.agent, args.state_timeout)
            report["results"].append(result)
            report["summary"] = dict(Counter(item["status"] for item in report["results"]))
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"{scenario.id}: {result['status'].upper()}", flush=True)
            if result["status"] == "error":
                print("Stopped after an infrastructure or cleanup error.", file=sys.stderr)
                break
        print(f"Results: {report['summary']}; report: {args.report}")
        return int(any(item["status"] != "pass" for item in report["results"]))
    except (ApiError, ValueError, KeyError, ImportError) as error:
        print(f"System tests: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
