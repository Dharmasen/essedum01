"""Read every incoming request into the fields the triage needs.

Sources, highest priority first:
  1. Task-T attributes (structured, from an A2A Task-T part)
  2. JSON data parts (structured, e.g. the fields of a playground JSON body)
  3. Free text (regex on node, interface, service, alarm, incident, tunnel)

Nothing is assumed: a field is None when no source provides it. ``kind`` tells
the caller whether this is a network fault to triage, a greeting, or something
else that needs a direct reply.
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any

_NODE = re.compile(r"\b(?:PE|P|CE|ASBR)-[A-Z]+-\d{1,3}\b")
_IFACE = re.compile(
    r"\b(?:HundredGigE|TenGigE|GigabitEthernet|GigE|Gi|Te|Hu|Fo|BE)\d+(?:/\d+)+\b")
_SERVICE = re.compile(r"\bBIP-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")
_ALARM = re.compile(r"\bALM-\d+\b")
_INCIDENT = re.compile(r"\bCOMPL-\d{4}-\d+\b")
_TUNNEL = re.compile(r"\bTUN-[A-Z0-9-]+\b")
_SEGMENT = re.compile(r"\bBACKBONE-[A-Z0-9-]+-segment\b")
_GREETING = re.compile(
    r"^\s*(hi|hello|hey|good (morning|afternoon|evening)|thanks|thank you)\b", re.I)


def _first(pattern: re.Pattern, text: str) -> str | None:
    m = pattern.search(text or "")
    return m.group(0) if m else None


def _pick(sources: list[dict[str, Any]], keys: tuple[str, ...]) -> Any:
    for src in sources:
        for key in keys:
            value = src.get(key)
            if value not in (None, "", []):
                return value
    return None


def parse_request(text: str, structured: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Return the fields found in a request, with the source of each one.

    ``structured`` is ordered by priority (Task-T attributes first, then JSON data)."""
    text = (text or "").strip()
    structured = [s for s in (structured or []) if isinstance(s, dict)]
    sources: dict[str, str] = {}

    def field(name: str, keys: tuple[str, ...], pattern: re.Pattern | None = None) -> Any:
        value = _pick(structured, keys)
        if value is not None:
            sources[name] = "structured"
            return str(value)
        if pattern is not None:
            found = _first(pattern, text)
            if found:
                sources[name] = "text"
                return found
        return None

    node = field("node", ("node", "affectedNode", "affected_node", "nodeId"), _NODE)
    interface = field("interface", ("interface", "ifName", "interfaceName"), _IFACE)
    service = field("serviceId", ("affectedServiceId", "serviceId", "service_id"), _SERVICE)
    alarm = field("alarmId", ("alarmId",), _ALARM)
    if alarm is None:
        listed = _pick(structured, ("alarms",))
        if isinstance(listed, list) and listed and isinstance(listed[0], dict):
            alarm = listed[0].get("alarmId")
            if alarm:
                sources["alarmId"] = "structured"
    incident = field("incidentId", ("incidentId", "incident_id"), _INCIDENT)
    tunnel = field("tunnel", ("tunnel", "mplsTeTunnel"), _TUNNEL)
    backbone = field("backboneHint", ("backboneHint",), _SEGMENT)
    symptom = field("symptom", ("symptom",))

    telecom = any((node, interface, alarm, service, incident))
    if telecom:
        kind = "telecom_fault"
    elif not text:
        kind = "empty"
    elif _GREETING.search(text) and len(text.split()) <= 6:
        kind = "greeting"
    else:
        kind = "general"

    missing = [name for name, value in (("node", node), ("interface", interface))
               if kind == "telecom_fault" and not value]

    return {
        "kind": kind,
        "text": text,
        "node": node,
        "interface": interface,
        "serviceId": service,
        "alarmId": alarm,
        "incidentId": incident,
        "tunnel": tunnel,
        "backboneHint": backbone,
        "symptom": symptom,
        "missing": missing,
        "sources": sources,
    }


def generate_incident_id() -> str:
    """Incident ID for a request that did not name one."""
    return f"INC-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"


def reply_for_non_fault(req: dict[str, Any]) -> str:
    """Direct reply for a request that is not a fault to triage."""
    if req["kind"] == "empty":
        return "Your message is empty. Send an alarm or fault to triage."
    if req["kind"] == "greeting":
        return ("Hello, I'm the Network Triaging Agent. Send me an alarm or fault with the "
                "node and interface, for example 'CRITICAL ALM-88412 on PE-CORE-03 "
                "TenGigE0/0/1, video degradation on BIP-VIDEO-001'. I'll triage it and "
                "coordinate the fault RCA, transport and incident agents.")
    if req["kind"] == "telecom_fault":
        asked = " and ".join(req["missing"])
        return (f"I need the {asked} to triage this fault. Please include it, for example "
                "PE-CORE-03 TenGigE0/0/1.")
    return ("I didn't find a network fault in that request. Include the node and interface "
            "(for example PE-CORE-03 TenGigE0/0/1), a service ID (for example BIP-VIDEO-001) "
            "or an alarm ID, and I'll triage it.")
