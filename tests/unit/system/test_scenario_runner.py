"""Offline checks for API transport and observable scenario behavior."""

from copy import deepcopy
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import re
import threading
from urllib.error import HTTPError, URLError

import pytest

from tests.system import run_scenarios as runner
from tests.system.trace_report import attach_traces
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
        self.retry_events = []

    def states(self):
        return [{"entity_id": entity_id, "state": value, "attributes": {"friendly_name": self.names[entity_id]}}
                for entity_id, value in self.values.items()]

    def service(self, domain, service, data, **kwargs):
        self.actions.append((domain, service, data))
        if domain == "light":
            self.values[data["entity_id"]] = service.removeprefix("turn_")
        return []

    def converse(self, agent_id, text, language="en", conversation_id=None):
        self.requests.append({"text": text, "conversation_id": conversation_id, "agent_id": agent_id, "language": language})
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


def run_case(api, fixture, steps, case_id="C90", initial=None, language="en"):
    entities = runner.resolve_entities(api.states(), fixture, set(api.values))
    scenario = Scenario(case_id, "offline test", tuple(steps), initial or {}, language)
    return runner.run_scenario(api, scenario, fixture, entities, "conversation.test", state_timeout=0)


def trace_line(text, calls, **overrides):
    return "DEBUG HA-RAGent tool.execution " + json.dumps({
        "conversation_id": "session-1", "request_hash": sha256(text.encode()).hexdigest(),
        "calls": calls, "devices": [], "tools": [], **overrides,
    }) + "\x1b[0m"


@pytest.mark.parametrize("calls,status", [
    ([], "no_calls"),
    ([{"outcome": "validation_error"}], "none_dispatched"),
    ([{"outcome": "execution_error", "dispatched_tool": "turn_on"}], "dispatch_failed"),
    ([{"outcome": "success", "dispatched_tool": "turn_on"}], "all_dispatched_succeeded"),
    ([{"outcome": "failed", "dispatched_tool": "turn_off"},
      {"outcome": "success", "dispatched_tool": "turn_on"}], "mixed_results"),
])
def test_trace_keeps_observed_mismatch_independent_of_tool_result(fixture, calls, status):
    result = run_case(FakeAPI(), fixture, [Step("question", {"states": {"Office Desk Lamp": "on"}})])
    report = {"results": [result]}
    assert attach_traces(report, [
        trace_line("question", [], scheduled=True), trace_line("question", [], conversation_id="other"),
        trace_line("question", calls),
    ]) == 0
    assert result["status"] == "fail"
    assert result["turns"][0]["state_mismatches"]["Office Desk Lamp"] == {
        "entity_id": "light.office_42", "expected": "on", "actual": "off",
    }
    assert report["execution_summary"]["state_mismatches"] == {status: 1}


def test_trace_repeated_questions_require_complete_logs(fixture):
    result = run_case(FakeAPI(), fixture, [Step("question", {})] * 2)
    report = {"results": [result]}
    lines = ["HA-RAGent tool.execution {", trace_line("unrelated", [])]
    assert attach_traces(report, lines) == 2
    assert report["execution_summary"]["turns"] == {"missing": 2}
    lines.append(trace_line("question", []))
    assert attach_traces(report, lines) == 2
    assert report["execution_summary"]["turns"] == {"ambiguous": 2}
    lines.append(trace_line("question", [{"outcome": "duplicate"}]))
    assert attach_traces(report, lines) == 0
    assert [turn["execution"]["status"] for turn in result["turns"]] == ["no_calls", "none_dispatched"]


def test_catalog_pairs_languages_with_shared_states_and_explicit_timing():
    fixture = load_fixture()
    scenarios = load_scenarios()
    validate_scenarios(scenarios, fixture)
    cases = {s.case_id for s in scenarios}
    assert len(cases) >= 100
    assert {s.id for s in scenarios} == {f"{case}-{language}" for case in cases for language in ("en", "de")}
    for case in cases:
        en, de = [next(s for s in scenarios if s.id == f"{case}-{language}") for language in ("en", "de")]
        assert en.initial == de.initial
        assert len(en.steps) == len(de.steps)
        for left, right in zip(en.steps, de.steps, strict=True):
            assert left.text != right.text
            assert left.checks.get("states", {}) == right.checks.get("states", {})
            assert left.new_chat == right.new_chat
            assert left.wait_seconds == right.wait_seconds
    assert all(entity.aliases for entity in fixture.values())
    assert next(s for s in scenarios if s.id == "L01-de").steps[4].new_chat
    assert next(s for s in scenarios if s.id == "S01-de").steps[5].wait_seconds > 60
    # Scope expansion follows fixture metadata, not a stale device count.
    expected = {name for name, entity in fixture.items() if entity.domain == "light" and entity.floor == "2nd Floor"}
    assert set(expand_states({"@lights:2nd Floor": "on"}, fixture)) == expected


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


def test_saved_device_fact_accepts_its_resolved_entity_id(fixture):
    api = FakeAPI()
    api.memories = {"memories": [{"content": "reading lamp is light.office_42"}]}
    result = run_case(api, fixture, [Step("question", {"memories_include": ["reading lamp", "Office Desk Lamp"]})])
    assert result["status"] == "pass"


def test_saved_device_fact_rejects_another_entity_id(fixture):
    api = FakeAPI()
    api.memories = {"memories": [{"content": "reading lamp is light.kitchen_8"}]}
    result = run_case(api, fixture, [Step("question", {"memories_include": ["reading lamp", "Office Desk Lamp"]})])
    assert result["status"] == "fail"


def test_timeout_is_not_replayed_and_setup_is_restored(fixture, monkeypatch):
    api = FakeAPI()
    api.responses = [runner.ApiError("request timed out")]
    now = 0.0
    converse = api.converse

    def timed_converse(*args):
        nonlocal now
        now += 3.5
        return converse(*args)

    monkeypatch.setattr(runner.time, "monotonic", lambda: now)
    monkeypatch.setattr(api, "converse", timed_converse)
    result = run_case(api, fixture, [Step("question", {})], initial={"Office Desk Lamp": "on"})
    assert result["status"] == "error"
    assert result["turns"][0]["elapsed_seconds"] == 3.5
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


def test_virtual_platform_suffixes_are_matched_without_fuzzy_fallback(fixture):
    api = FakeAPI()
    api.names["light.office_42"] = "Office Desk Lamp Light"
    assert runner.resolve_entities(api.states(), fixture, set(api.values))["Office Desk Lamp"] == "light.office_42"
    api.names["light.office_42"] = "Office Desk Lamp Other"
    resolved = runner.resolve_entities(api.states(), fixture, set(api.values), allow_missing=True)
    assert "Office Desk Lamp" not in resolved
    case = Scenario("C90", "test", (Step("on", {"states": {"Office Desk Lamp": "on"}}),), {})
    assert runner.missing_requirements(case, fixture, resolved) == ["Office Desk Lamp"]


@pytest.mark.parametrize("speech,passes", [
    ("It is 21 degrees.", True), ("21.0 degrees", True), ("It is 21.", True),
    ("21,00 degrees", True), ("121 degrees", False), ("21.5 degrees", False), ("21,05 degrees", False),
])
def test_reading_checks_match_whole_values(speech, passes):
    errors = runner.speech_checks(speech, {"readings": ["Office Temperature"]}, {"Office Temperature": {"state": "21"}})
    assert bool(errors) is not passes


def test_state_reading_allows_sentence_punctuation():
    assert not runner.speech_checks("The thermostat is off.", {"readings": ["Thermostat"]}, {"Thermostat": {"state": "off"}})


@pytest.mark.parametrize("language", ["en", "de"])
def test_api_transport_sends_auth_json_and_conversation_id_without_retries(language):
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
        result = api.converse("conversation.test", "hello", language=language, conversation_id="previous-session")
        assert result["conversation_id"] == "returned-session"
        assert requests[0] == ("/api/conversation/process", "Bearer test-token", {
            "agent_id": "conversation.test", "text": "hello", "language": language, "conversation_id": "previous-session",
        })
        with pytest.raises(runner.ApiError, match="HTTP 503") as error:
            api.converse("conversation.test", "fail")
        assert "test-token" not in str(error.value)
        assert len(requests) == 2
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


@pytest.mark.parametrize("method,first_error,retried", [
    ("GET", HTTPError("http://localhost", 503, "Unavailable", {}, BytesIO()), True),
    ("GET", TimeoutError(), True),
    ("POST", URLError(ConnectionRefusedError()), True),
    ("POST", TimeoutError(), False),
    ("POST", HTTPError("http://localhost", 503, "Unavailable", {}, BytesIO()), False),
])
def test_evaluation_retries_only_requests_that_can_be_sent_again(method, first_error, retried, monkeypatch):
    api = runner.HomeAssistantAPI("http://localhost", "test-token", retries=2)
    outcomes = iter((first_error, BytesIO(b'{"ok": true}')))
    delays = []

    def open_request(*args, **kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(api.opener, "open", open_request)
    monkeypatch.setattr(runner.time, "sleep", delays.append)
    if retried:
        assert api.request(method, "/test") == {"ok": True}
        assert api.retry_events[0]["request"] == f"{method} /test"
        assert delays == [1]
    else:
        with pytest.raises(runner.ApiError):
            api.request(method, "/test")
        assert not api.retry_events
        assert not delays


def test_list_needs_no_credentials_or_live_home_assistant(monkeypatch, capsys):
    monkeypatch.delenv("HA_TOKEN", raising=False)
    monkeypatch.delenv("HA_AGENT_ID", raising=False)
    assert runner.main(["--list", "--case", "C*"]) == 0
    output = capsys.readouterr().out
    assert "C01-en" in output and "C01-de" in output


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


def test_env_file_reads_quotes_comments_and_bom_without_interpolation(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        '# Local settings\nHA_URL=http://localhost:8123 # comment\n'
        'export HA_AGENT_ID="conversation.test"\n'
        "HA_TOKEN='literal-${VALUE}-#-token'\nUNRELATED_SETTING=ignored\n",
        encoding="utf-8-sig",
    )
    assert runner.read_env_file(path) == {
        "HA_URL": "http://localhost:8123", "HA_AGENT_ID": "conversation.test",
        "HA_TOKEN": "literal-${VALUE}-#-token",
    }


@pytest.mark.parametrize("line", ["HA_TOKEN secret-value", 'HA_TOKEN="secret-value', "HA_TOKEN=secret-value trailing"])
def test_env_file_errors_do_not_disclose_values(tmp_path, line):
    path = tmp_path / ".env"
    path.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        runner.read_env_file(path)
    assert "secret-value" not in str(error.value)
    assert str(path) in str(error.value)


def test_missing_default_env_is_optional_but_explicit_path_must_exist(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    monkeypatch.setattr(runner, "DEFAULT_ENV_FILE", path)
    assert runner.read_env_file(path) == {}
    with pytest.raises(ValueError, match="does not exist"):
        runner.read_env_file(tmp_path / "missing.env")


@pytest.mark.parametrize("source,backend", [
    ("file", "ollama"), ("environment", "ollama"), ("cli", "ollama"), ("file", "openai_compatible"),
])
def test_main_selects_one_backend_agent(fixture, monkeypatch, tmp_path, source, backend):
    path = tmp_path / ".env"
    path.write_text("HA_URL=http://file:8123\nHA_AGENT_ID=conversation.file\n"
                    "HA_AGENT_ID_OPENAI_COMPATIBLE=conversation.compatible\nHA_TOKEN=file-token\n", encoding="utf-8")
    monkeypatch.setattr(runner, "DEFAULT_ENV_FILE", path)
    for key in ("HA_URL", "HA_AGENT_ID", "HA_AGENT_ID_OLLAMA", "HA_AGENT_ID_OPENAI_COMPATIBLE", "HA_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    if source != "file":
        monkeypatch.setenv("HA_URL", "http://environment:8123")
        monkeypatch.setenv("HA_AGENT_ID", "conversation.environment")
        monkeypatch.setenv("HA_TOKEN", "environment-token")
    agent_id = "conversation.compatible" if backend == "openai_compatible" else f"conversation.{source}"
    api = FakeAPI()
    original_states = api.states
    api.states = lambda: original_states() + [{"entity_id": agent_id, "state": "unknown", "attributes": {}}]
    api.template = lambda expression: [agent_id] if "ha_ragent" in expression else list(api.values)
    api.request = lambda method, api_path: {"version": "test-version"}
    clients = []

    def create_client(url, token, timeout, retries):
        clients.append((url, token, timeout, retries))
        return api

    monkeypatch.setattr(runner, "HomeAssistantAPI", create_client)
    monkeypatch.setattr(runner, "load_fixture", lambda: fixture)
    monkeypatch.setattr(runner, "load_scenarios", lambda: [Scenario("C90", "test", (Step("question", {}),), {})])
    # Default env path must continue to work when launched from another directory.
    directory = tmp_path / "other"
    directory.mkdir()
    monkeypatch.chdir(directory)
    report_path = tmp_path / "result.json"
    args = ["--report", str(report_path), "--state-timeout", "0"]
    if source == "cli":
        args += ["--url", "http://cli:8123", "--agent", agent_id]
    if backend != "ollama":
        args += ["--backend", backend]
    assert runner.main(args) == 0
    assert clients == [(f"http://{source}:8123", "file-token" if source == "file" else "environment-token", 480, 2)]
    assert api.requests[0]["agent_id"] == agent_id
    report_text = report_path.read_text(encoding="utf-8")
    assert json.loads(report_text)["backend"] == backend
    assert "-token" not in report_text


def test_empty_file_token_fails_without_prompting(tmp_path, monkeypatch, capsys):
    path = tmp_path / ".env"
    path.write_text("HA_AGENT_ID=conversation.test\nHA_TOKEN=\n", encoding="utf-8")
    monkeypatch.delenv("HA_TOKEN", raising=False)
    with pytest.raises(SystemExit) as error:
        runner.main(["--env-file", str(path)])
    assert error.value.code == 2
    assert "Set HA_TOKEN" in capsys.readouterr().err


@pytest.mark.parametrize("language,speech", [
    ("en", 'I could not find a device named "Garden Sprinkler".'),
    ("en", 'I couldn\'t locate the Garden Sprinkler.'),
    ("en", 'No matching device was found.'),
    ("de", 'Ich konnte keinen Rasensprenger finden.'),
    ("de", 'Der Rasensprenger ist nicht verfügbar.'),
])
def test_unknown_device_check_accepts_valid_rejection_wording(language, speech):
    case = next(case for case in load_scenarios() if case.id == f"O18-{language}")
    checks = case.steps[0].checks
    assert not runner.speech_checks(speech, checks, {})
    assert runner.speech_checks("The Garden Sprinkler is now on.", checks, {})


@pytest.mark.parametrize("speech,passes", [
    ("Klar, ich habe das Deckenlicht im Wohnzimmer eingeschaltet.", True),
    ("Das Deckenlicht im Wohnzimmer leuchtet.", True),
    ("Die Wohnzimmer-Deckenlampe ist an.", True),
    ("The Deckenlicht im Wohnzimmer is now on.", False),
])
def test_german_action_check_accepts_varied_german_results_and_rejects_english_scaffolding(speech, passes):
    case = next(case for case in load_scenarios() if case.id == "O01-de")
    assert bool(runner.speech_checks(speech, case.steps[0].checks, {})) is not passes


@pytest.mark.parametrize("office,garage,speech,passes", [
    ("21", "16", "The Office is 5 degrees warmer.", True),
    ("21.0", "16.0", "Im Büro ist es 5 Grad wärmer.", True),
    ("18.5", "20", "In der Garage ist es 1,50 Grad wärmer.", True),
    ("18.5", "20", "The Office is 5 degrees warmer.", False),
    ("21", "16", "The Office is 15 degrees warmer.", False),
    ("21", "21", "Beide Räume sind gleich warm.", True),
    ("unavailable", "16", "The Office is 5 degrees warmer.", False),
])
def test_comparison_checks_follow_live_values_and_localized_room_names(office, garage, speech, passes):
    fixture = {
        "Office Temperature": Entity("Office Temperature", "sensor", "21", "Office", "Ground", area_aliases=("Büro",)),
        "Garage Temperature": Entity("Garage Temperature", "sensor", "16", "Garage", "Ground"),
    }
    current = {"Office Temperature": {"state": office}, "Garage Temperature": {"state": garage}}
    checks = {"comparisons": [{"readings": list(fixture), "difference": True}]}
    assert bool(runner.speech_checks(speech, checks, current, fixture)) is not passes


@pytest.mark.parametrize("speech,passes", [
    ("Sure, I've switched on the kitchen lights.", True),
    ("Das Deckenlicht ist an.", True),
    ("I've turned on light.kitchen_8.", False),
    ("Der Messwert von sensor.temperature ist 21.", False),
    ("Done using intent__HassTurnOn.", False),
    ("Called ha_ragent__HassRememberFact.", False),
    ("Done using HassTurnOn.", False),
])
def test_speech_checks_allow_natural_variation_and_reject_internal_identifiers(speech, passes):
    assert bool(runner.speech_checks(speech, {}, {})) is not passes


def test_forbidden_speech_check_rejects_an_unsupported_completion_claim():
    checks = {"speech_none": [r"now on|jetzt an"]}
    assert runner.speech_checks("The sprinkler is now on.", checks, {})
    assert not runner.speech_checks("I couldn't find that device.", checks, {})


def test_german_runner_keeps_conversation_language_and_explicit_reset(fixture):
    api = FakeAPI()
    result = run_case(api, fixture, [Step("Hallo", {}), Step("Danke", {}), Step("Hallo", {}, new_chat=True)], language="de")
    assert result["status"] == "pass"
    assert result["language"] == "de"
    assert [turn["language"] for turn in api.requests] == ["de", "de", "de"]
    assert [turn["conversation_id"] for turn in api.requests] == [None, "session-1", None]


def test_language_and_base_case_filters_show_copyable_prompts_without_credentials(capsys):
    assert runner.main(["--language", "de", "--case", "M02", "--show-prompts"]) == 0
    output = capsys.readouterr().out
    assert "M02-de" in output and "M02-en" not in output
    assert "Schlafzimmer 3" in output


def test_catalog_can_guard_but_never_require_changing_unexposed_devices():
    fixture = load_fixture()
    hidden = next(name for name, entity in fixture.items() if not entity.exposed)
    guard = Step("Leave it unchanged", {"states": {hidden: "on"}})
    validate_scenarios([Scenario("V01", "guard", (guard,), {hidden: "on"})], fixture)
    change = Step("Change it", {"states": {hidden: "off"}})
    with pytest.raises(ValueError, match="cannot change unexposed device"):
        validate_scenarios([Scenario("V02", "change", (guard, change), {hidden: "on"})], fixture)


def test_catalog_rejects_a_missing_translation_before_any_requests(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"O01": {"title": "Incomplete", "steps": [{"text": {"en": "Turn it on"}}]}}))
    with pytest.raises(ValueError, match="missing de prompt"):
        load_scenarios(path)


@pytest.mark.parametrize("checks,delay", [({"speech_none": ["["]}, 0), ({}, -1), ({"obsolete_check": True}, 0)])
def test_catalog_rejects_invalid_checks_and_timing(fixture, checks, delay):
    scenario = Scenario("O90-de", "invalid", (Step("Hallo", checks, wait_seconds=delay),), {}, "de")
    with pytest.raises((ValueError, re.error)):
        validate_scenarios([scenario], fixture)
