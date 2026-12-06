import asyncio
import argparse
import getpass
import json
import os
from pathlib import Path
import re
import shlex
from urllib.parse import urlsplit, urlunsplit

import websockets

from fixture_aliases import METADATA, entity_aliases

HA_URL = "ws://localhost:8123/api/websocket"
DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
AREAS = ["Living Room", "Kitchen", "Dining Room", "Office", "Hallway", "Bedroom 1", "Bedroom 2", "Bedroom 3", "Bathroom", "Garage"]
FLOORS = {"1st Floor": ["Living Room", "Kitchen", "Dining Room", "Office", "Hallway", "Bathroom", "Garage"], "2nd Floor": ["Bedroom 1", "Bedroom 2", "Bedroom 3"]}
# Keep this explicit so repeated dev setups produce the same Assist coverage.
ASSIST_DISABLED_DEVICES = {
    "Garage Freezer",
    "Kitchen Oven",
}
message_counter = 0


def read_env_file(path):
    """Read local HA settings as literal values, without executing the file."""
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
        key, separator, value = line.removeprefix("export ").partition("=")
        key = key.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"Invalid environment setting at {path}:{number}")
        if key not in {"HA_URL", "HA_TOKEN"}:
            continue
        try:
            parts = shlex.split(value, comments=True, posix=True)
        except ValueError:
            raise ValueError(f"Invalid environment setting at {path}:{number}") from None
        if len(parts) > 1:
            raise ValueError(f"Invalid environment setting at {path}:{number}")
        settings[key] = parts[0] if parts else ""
    return settings


def websocket_url(value):
    """Accept the same HTTP base URL as the system tests, or a WebSocket URL."""
    parsed = urlsplit(value)
    scheme = {"http": "ws", "https": "wss", "ws": "ws", "wss": "wss"}.get(parsed.scheme)
    if not scheme or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("HA_URL must be an HTTP(S) or WebSocket URL without credentials, query or fragment")
    path = parsed.path.rstrip("/")
    if not path.endswith("/api/websocket"):
        path += "/api/websocket"
    return urlunsplit((scheme, parsed.netloc, path, "", ""))


async def send_message(ws, msg_type, **extra):
    global message_counter
    message_counter += 1
    await ws.send(json.dumps({"id": message_counter, "type": msg_type, **extra}))
    while True:
        response = json.loads(await ws.recv())
        if response.get("id") == message_counter:
            if not response.get("success"):
                raise RuntimeError(f"{msg_type} failed: {response.get('error', {}).get('code', 'unknown')}")
            return response

async def authenticate(ws, token):
    assert json.loads(await ws.recv())["type"] == "auth_required"
    await ws.send(json.dumps({"type": "auth", "access_token": token}))
    assert json.loads(await ws.recv())["type"] == "auth_ok"

async def create_areas(ws):
    current = (await send_message(ws, "config/area_registry/list")).get("result", [])
    for area in current:
        await send_message(ws, "config/area_registry/delete", area_id=area["area_id"])
    for name in AREAS:
        await send_message(ws, "config/area_registry/create", name=name, aliases=METADATA["areas"].get(name, []))

async def create_floors(ws):
    current = (await send_message(ws, "config/floor_registry/list")).get("result", [])
    existing = {floor["name"] for floor in current}
    for name in FLOORS:
        if name not in existing:
            await send_message(ws, "config/floor_registry/create", name=name, aliases=METADATA["floors"].get(name, []))
        else:
            floor = next(floor for floor in current if floor["name"] == name)
            await send_message(ws, "config/floor_registry/update", floor_id=floor["floor_id"],
                               aliases=sorted(set(floor.get("aliases", [])) | set(METADATA["floors"].get(name, []))))

async def configure_devices(ws):
    areas = (await send_message(ws, "config/area_registry/list")).get("result", [])
    area_ids = {area["name"]: area["area_id"] for area in areas}
    floors = (await send_message(ws, "config/floor_registry/list")).get("result", [])
    floor_ids = {floor["name"]: floor["floor_id"] for floor in floors}
    area_floors = {area: floor for floor, floor_areas in FLOORS.items() for area in floor_areas}
    for area_name, floor_name in area_floors.items():
        await send_message(
            ws, "config/area_registry/update",
            area_id=area_ids[area_name], floor_id=floor_ids[floor_name],
        )
    devices = (await send_message(ws, "config/device_registry/list")).get("result", [])
    for device in devices:
        name = device.get("name_by_user") or device.get("name") or ""
        area = next((area for area in AREAS if name.startswith(area)), None)
        if area:
            await send_message(ws, "config/device_registry/update", device_id=device["id"], area_id=area_ids[area])
    device_names = {device["id"]: device.get("name_by_user") or device.get("name") or "" for device in devices}
    entities = (await send_message(ws, "config/entity_registry/list")).get("result", [])
    states = (await send_message(ws, "get_states")).get("result", [])
    friendly_names = {
        state["entity_id"]: state.get("attributes", {}).get("friendly_name")
        for state in states
    }
    for entity in entities:
        entity_id = entity["entity_id"]
        device_name = device_names.get(entity.get("device_id"), "")
        is_virtual = entity.get("platform") == "virtual"
        if is_virtual:
            name = friendly_names.get(entity_id) or entity.get("name") or entity.get("original_name") or entity_id
            room = next((room for room in AREAS if name.startswith(f"{room} ")), "")
            # Device names omit the integration's appended platform suffix.
            base_name = device_name or name
            aliases = sorted(set(entity.get("aliases", [])) | set(entity_aliases(base_name, room)))
            await send_message(ws, "config/entity_registry/update", entity_id=entity_id, aliases=aliases)
        await send_message(
            ws, "homeassistant/expose_entity",
            assistants=["conversation"], entity_ids=[entity_id],
            should_expose=is_virtual and device_name not in ASSIST_DISABLED_DEVICES,
        )

    await send_message(
        ws, "homeassistant/expose_new_entities/set",
        assistant="conversation", expose_new=False,
    )

async def main(argv=None):
    parser = argparse.ArgumentParser(description="Configure development devices.")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="Configuration file (default: repository .env)")
    parser.add_argument("--url", help="Home Assistant HTTP(S) or WebSocket URL; overrides HA_URL")
    args = parser.parse_args(argv)
    try:
        settings = read_env_file(args.env_file)
        url = websocket_url(args.url or os.environ.get("HA_URL") or settings.get("HA_URL") or HA_URL)
    except ValueError as error:
        parser.error(str(error))
    token = os.environ.get("HA_TOKEN") or settings.get("HA_TOKEN") or getpass.getpass("Home Assistant Long-Lived Access Token: ")
    async with websockets.connect(url) as ws:
        await authenticate(ws, token)
        await create_areas(ws)
        await create_floors(ws)
        await configure_devices(ws)

if __name__ == "__main__":
    asyncio.run(main())
