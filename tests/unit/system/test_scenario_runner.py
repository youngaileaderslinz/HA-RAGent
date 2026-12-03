"""Offline checks for API transport and observable scenario behavior."""

from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest

from tests.system import run_scenarios as runner
from tests.system.scenarios import Entity, Scenario, Step, expand_states, load_fixture, load_scenarios, validate_scenarios


@pytest.fixture
def fixture():
    return {
        "Office Desk Lamp": Entity("Office Desk Lamp", "light", "off", "Office", "1st Floor"),
        "Kitchen Ceiling Light": Entity("Kitchen Ceiling Light", "light", "off", "Kitchen", "1st Floor"),
    }


class FakeAPI:
    def __init__(self):
        self.values = {"light.office_42": "off", "light.kitchen_8": "off"}
        self.names = {"light.office_42": "Office Desk Lamp", "light.kitchen_8": "Kitchen Ceiling Light"}
        self.requests = []
        self.actions = []
        self.responses = []
        self.memories = {"memories": [{"id": "original", "content": "Original fact"}]}
        self.imports = []

    def states(self):
        return [{"entity_id": entity_id, "state": value, "attributes": {"friendly_name": self.names[entity_id]}}
                for entity_id, value in self.values.items()]

    def service(self, domain, service, data, **kwargs):
        self.actions.append((domain, service, data))
        if domain == "light":
            self.values[data["entity_id"]] = service.removeprefix("turn_")
        return []

    def converse(self, agent_id, text, language="en", conversation_id=None):
        self.requests.append({"text": text, "conversation_id": conversation_id, "agent_id": agent_id})
        if text == "on":
            self.values["light.office_42"] = "on"
        elif text == "off":
            self.values["light.office_42"] = "off"
        elif text == "wrong target":
            self.values["light.kitchen_8"] = "on"
        if self.responses:
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        return {"conversation_id": conversation_id or f"session-{len(self.requests)}", "response": {
            "response_type": "action_done", "speech": {"plain": {"speech": "Done"}},
        }}

    def template(self, _expression):
        return "entry-1"

    def export_memories(self, _agent_id):
        return deepcopy(self.memories)

    def import_memories(self, _agent_id, payload):
        self.imports.append(deepcopy(payload))
        self.memories = deepcopy(payload)


def run_case(api, fixture, steps, case_id="C90", initial=None):
    entities = runner.resolve_entities(api.states(), fixture, set(api.values))
    scenario = Scenario(case_id, "offline test", tuple(steps), initial or {})
    return runner.run_scenario(api, scenario, fixture, entities, "conversation.test", state_timeout=0)


def test_catalog_covers_copyable_cases_and_timing_markers():
    fixture = load_fixture()
    scenarios = load_scenarios()
    validate_scenarios(scenarios, fixture)
    assert len(fixture) == 60
    assert len(scenarios) == 40
    assert sum(len(s.steps) for s in scenarios) == 117
    assert next(s for s in scenarios if s.id == "L01").steps[4].new_chat
    assert next(s for s in scenarios if s.id == "S01").steps[5].wait_seconds == 60
    assert next(s for s in scenarios if s.id == "S02").steps[7].wait_seconds == 180
    assert len(expand_states({"@lights:2nd Floor": "on"}, fixture)) == 6
    assert len(expand_states({"@lights:1st Floor": "on"}, fixture)) == 11


def test_conversation_survives_unrelated_turn_and_resets_explicitly(fixture):
    api = FakeAPI()
    result = run_case(api, fixture, [
        Step("on", {"states": {"Office Desk Lamp": "on"}}),
        Step("What is the capital of Portugal?", {}),
        Step("off", {"states": {"Office Desk Lamp": "off"}}),
        Step("fresh conversation", {}, new_chat=True),
    ])
    assert result["status"] == "pass"
    assert [r["conversation_id"] for r in api.requests] == [None, "session-1", "session-1", None]
    assert api.values == {"light.office_42": "off", "light.kitchen_8": "off"}


def test_unrequested_state_change_fails_and_is_restored(fixture):
    api = FakeAPI()
    result = run_case(api, fixture, [Step("wrong target", {})])
    assert result["status"] == "fail"
    assert "Kitchen Ceiling Light" in result["turns"][0]["errors"][0]
    assert api.values["light.kitchen_8"] == "off"
    assert not result["cleanup_errors"]


def test_timeout_is_not_replayed_and_setup_is_restored(fixture):
    api = FakeAPI()
    api.responses = [runner.ApiError("request timed out")]
    result = run_case(api, fixture, [Step("question", {})], initial={"Office Desk Lamp": "on"})
    assert result["status"] == "error"
    assert len(api.requests) == 1
    assert api.values["light.office_42"] == "off"


def test_wait_occurs_before_the_following_request(fixture, monkeypatch):
    api = FakeAPI()
    observed = []
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: observed.append((seconds, len(api.requests))))
    result = run_case(api, fixture, [Step("question", {}), Step("on", {"states": {"Office Desk Lamp": "on"}}, wait_seconds=60)])
    assert result["status"] == "pass"
    assert observed == [(60, 1)]


def test_memory_backup_restores_even_when_model_request_fails(fixture):
    api = FakeAPI()
    original = deepcopy(api.memories)
    api.responses = [runner.ApiError("unreachable")]
    result = run_case(api, fixture, [Step("remember", {})], case_id="L90")
    assert result["status"] == "error"
    assert api.imports == [{"memories": []}, original]
    assert api.memories == original


def test_timer_cleanup_runs_after_failed_request(fixture):
    api = FakeAPI()
    api.responses = [runner.ApiError("timeout")]
    result = run_case(api, fixture, [Step("schedule", {})], case_id="S90")
    reloads = [action for action in api.actions if action[:2] == ("homeassistant", "reload_config_entry")]
    assert len(reloads) == 2
    assert result["status"] == "error"


def test_cleanup_failure_cannot_report_success(fixture):
    api = FakeAPI()
    original_service = api.service

    def service(domain, action, data, **kwargs):
        if domain == "light" and action == "turn_off":
            raise runner.ApiError("cleanup rejected")
        return original_service(domain, action, data, **kwargs)

    api.service = service
    result = run_case(api, fixture, [Step("on", {"states": {"Office Desk Lamp": "on"}})])
    assert result["status"] == "error"
    assert "cleanup rejected" in result["cleanup_errors"]


def test_discovery_uses_real_ids_and_rejects_nonvirtual_or_duplicate_names(fixture):
    api = FakeAPI()
    assert runner.resolve_entities(api.states(), fixture, set(api.values))["Office Desk Lamp"] == "light.office_42"
    with pytest.raises(ValueError, match="found 0"):
        runner.resolve_entities(api.states(), fixture, set())
    duplicate = {"entity_id": "light.duplicate", "state": "off", "attributes": {"friendly_name": "Office Desk Lamp"}}
    with pytest.raises(ValueError, match="found 2"):
        runner.resolve_entities(api.states() + [duplicate], fixture, set(api.values) | {"light.duplicate"})


@pytest.mark.parametrize("speech,passes", [
    ("It is 21 degrees.", True), ("21.0 degrees", True), ("It is 21.", True),
    ("21,00 degrees", True), ("121 degrees", False), ("21.5 degrees", False), ("21,05 degrees", False),
])
def test_reading_checks_match_whole_values(speech, passes):
    errors = runner.speech_checks(speech, {"readings": ["Office Temperature"]}, {"Office Temperature": {"state": "21"}})
    assert bool(errors) is not passes


def test_state_reading_allows_sentence_punctuation():
    assert not runner.speech_checks("The thermostat is off.", {"readings": ["Thermostat"]}, {"Thermostat": {"state": "off"}})


def test_api_transport_sends_auth_json_and_conversation_id_without_retries():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], payload))
            self.send_response(503 if payload["text"] == "fail" else 200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"conversation_id":"returned-session"}')

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api = runner.HomeAssistantAPI(f"http://127.0.0.1:{server.server_port}", "test-token", timeout=2)
        result = api.converse("conversation.test", "hello", conversation_id="previous-session")
        assert result["conversation_id"] == "returned-session"
        assert requests[0] == ("/api/conversation/process", "Bearer test-token", {
            "agent_id": "conversation.test", "text": "hello", "language": "en", "conversation_id": "previous-session",
        })
        with pytest.raises(runner.ApiError, match="HTTP 503") as error:
            api.converse("conversation.test", "fail")
        assert "test-token" not in str(error.value)
        assert len(requests) == 2
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_list_needs_no_credentials_or_live_home_assistant(monkeypatch, capsys):
    monkeypatch.delenv("HA_TOKEN", raising=False)
    monkeypatch.delenv("HA_AGENT_ID", raising=False)
    assert runner.main(["--list", "--case", "C*"]) == 0
    assert "C08" in capsys.readouterr().out


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_main_reports_failure_restores_state_and_stops_on_cleanup_error(fixture, monkeypatch, tmp_path, cleanup_fails):
    api = FakeAPI()
    original_states = api.states
    original_service = api.service
    api.states = lambda: original_states() + [{"entity_id": "conversation.test", "state": "unknown", "attributes": {}}]
    api.template = lambda expression: ["conversation.test"] if "ha_ragent" in expression else list(api.values)
    api.request = lambda method, path: {"version": "test-version"}

    def service(domain, action, data, **kwargs):
        if cleanup_fails and domain == "light" and action == "turn_off":
            raise runner.ApiError("cleanup rejected")
        return original_service(domain, action, data, **kwargs)

    api.service = service
    scenarios = [
        Scenario("C90", "wrong target", (Step("wrong target", {}),), {}),
        Scenario("C91", "next case", (Step("on", {"states": {"Office Desk Lamp": "on"}}),), {}),
    ]
    monkeypatch.setattr(runner, "HomeAssistantAPI", lambda *_args: api)
    monkeypatch.setattr(runner, "load_fixture", lambda: fixture)
    monkeypatch.setattr(runner, "load_scenarios", lambda: scenarios)
    monkeypatch.setenv("HA_TOKEN", "secret-that-must-not-be-in-the-report")
    report_path = tmp_path / "result.json"
    assert runner.main(["--agent", "conversation.test", "--report", str(report_path), "--state-timeout", "0"]) == 1
    report_text = report_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert "secret-that-must-not-be-in-the-report" not in report_text
    assert report["results"][0]["status"] == ("error" if cleanup_fails else "fail")
    assert len(report["results"]) == (1 if cleanup_fails else 2)
    if not cleanup_fails:
        assert report["results"][1]["status"] == "pass"
        assert all(value == "off" for value in api.values.values())
