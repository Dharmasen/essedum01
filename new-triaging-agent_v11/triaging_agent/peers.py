"""A2A-T collaboration from the Network Triaging Agent to its peer agents.

After Phase C triage the triaging agent (the Essedum orchestrator role) talks to
three peers, each over its A2A message endpoint (POST /a2a/message, SSE reply):

  Fault RCA agent  <- Task-T          assign root-cause analysis with the triage evidence
  Transport agent  <- Notification-T  report the RCA result (Event-T profile in the vendor library)
  Incident agent   <- Negotiation-T   agree the incident scope with the incident agent

``run_peer_collaboration`` is an async generator. It yields ("sent", exchange)
before each request and ("received", exchange) after the peer answers, so the
caller can stream every step to the Agent Playground as it happens.
"""
from __future__ import annotations

import asyncio
import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator

import httpx

from a2a_telecom.event_t import (
    TelecomEventSubject,
    build_telecom_event,
    serialize_telecom_event,
)
from a2a_telecom.extension import (
    EVENT_T_NL_URI,
    NEGOTIATION_T_NL_URI,
    TASK_T_NL_URI,
    build_extensions_header,
    set_extension_metadata,
)
from a2a_telecom.negotiation_t import (
    Negotiation,
    NegotiationType,
    TargetNegotiation,
    serialize_negotiation,
)
from a2a_telecom.task_t import (
    EnvironmentalInfo,
    InteractionMode,
    NetworkDomain,
    NetworkLayer,
    TargetObject,
    TelecomTask,
    TelecomTaskType,
    serialize_telecom_task,
)

PEER_COLLABORATION_ENABLED = os.environ.get(
    "PEER_COLLABORATION", "true").strip().lower() in ("1", "true", "yes")
FAULT_RCA_URL = os.environ.get(
    "FAULT_RCA_AGENT_URL", "http://fault-rca-agent-v4.vibe-agents.svc.cluster.local/a2a/message")
TRANSPORT_URL = os.environ.get(
    "TRANSPORT_AGENT_URL", "http://transport-agent-v4.vibe-agents.svc.cluster.local/a2a/message")
INCIDENT_URL = os.environ.get(
    "INCIDENT_AGENT_URL", "http://incident-agent-v4.vibe-agents.svc.cluster.local/a2a/message")
PEER_TIMEOUT_S = float(os.environ.get("PEER_TIMEOUT_S", "20"))

FAULT_RCA_NAME = "Fault RCA Agent"
TRANSPORT_NAME = "Transport Agent"
INCIDENT_NAME = "Incident Agent"


@dataclass
class PeerExchange:
    """One Task-T / Notification-T / Negotiation-T exchange with a peer."""
    interaction: str           # "Task-T" | "Notification-T" | "Negotiation-T"
    peer: str                  # display name of the peer agent
    request_text: str          # what the triaging agent sent
    root_cause: str = ""       # root cause the triage sent to this peer (notification / negotiation)
    state: str = ""            # final A2A task state reported by the peer
    answer: str = ""           # the peer's human-readable answer
    data: dict[str, Any] = field(default_factory=dict)  # peer's structured result


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _message(text: str, uri: str, payload: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    """Build the A2A headers and message body carrying one extension payload."""
    part: dict[str, Any] = {"text": text}
    set_extension_metadata(part, uri, payload)
    headers = {
        "A2A-Extensions": build_extensions_header({uri}),
        "Content-Type": "application/json",
    }
    body = {
        "messageId": f"msg-{uuid.uuid4().hex[:12]}",
        "role": "ROLE_USER",
        "parts": [part],
        "extensions": [uri],
    }
    return headers, body


async def _post_and_collect(url: str, headers: dict[str, str],
                            body: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """POST an A2A message and read its SSE status-update frames to the end."""
    state, answer, data = "", "", {}
    timeout = httpx.Timeout(connect=5.0, read=PEER_TIMEOUT_S, write=5.0, pool=5.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", url, json={"message": body},
                                 headers=headers) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code} from {url}")
            buffer = ""
            async for chunk in resp.aiter_text():
                buffer += chunk
                while "\n\n" in buffer:
                    frame, buffer = buffer.split("\n\n", 1)
                    raw = next((ln[5:].strip() for ln in frame.splitlines()
                                if ln.startswith("data:")), None)
                    if not raw:
                        continue
                    status = json.loads(raw).get("status", {})
                    state = status.get("state", state)
                    parts = status.get("message", {}).get("parts", [])
                    texts = [p["text"] for p in parts if p.get("text")]
                    if texts and state != "TASK_STATE_SUBMITTED":
                        answer = " ".join(texts)
                    for p in parts:
                        if isinstance(p.get("data"), dict):
                            data = p["data"]
    return state, answer, data


async def _exchange(ex: PeerExchange, url: str, uri: str,
                    text: str, payload: dict[str, Any]) -> PeerExchange:
    headers, body = _message(text, uri, payload)
    try:
        ex.state, ex.answer, ex.data = await _post_and_collect(url, headers, body)
    except Exception as exc:  # noqa: BLE001 - a dead peer must not stop the others
        ex.state = "TASK_STATE_FAILED"
        ex.answer = f"{ex.peer} did not respond: {type(exc).__name__}: {exc}"
        print(f"[AGENT]   peer {ex.peer} {ex.interaction} failed: {exc}")
    return ex


def _task_t(evidence: dict[str, Any], context: dict[str, Any]) -> TelecomTask:
    """Task-T payload asking the fault RCA agent for a root-cause analysis."""
    return TelecomTask(
        task_description=(f"Perform root-cause analysis on {context['node']} "
                          f"{context['interface']} using the supplied triage evidence."),
        target_type=TelecomTaskType.FAULT_MANAGEMENT,
        target_object=TargetObject(
            identifier=context["incidentId"],
            object_type="Service",
            description=f"Service {context['affectedServiceId']}",
            attributes={
                "incidentId": context["incidentId"],
                "affectedServiceId": context["affectedServiceId"],
                "backboneHint": context["backboneHint"],
                "node": context["node"],
                "interface": context["interface"],
                "triageEvidence": evidence,
            },
        ),
        environmental_info=EnvironmentalInfo(
            event_time=_now_iso(),
            domains=[NetworkDomain.IP],
            related_agents=[TRANSPORT_NAME, INCIDENT_NAME],
            network_layer=NetworkLayer.NETWORK,
        ),
        interaction_mode=InteractionMode.NATURAL_LANGUAGE,
    )


def _event_t(root_cause: str, confidence: Any, recommendation: str,
             context: dict[str, Any]) -> dict[str, Any]:
    """Notification-T payload (Event-T profile) telling transport the RCA result."""
    event = build_telecom_event(
        subject=TelecomEventSubject.PERFORMANCE,
        summary=(f"RCA result on {context['node']} {context['interface']}: "
                 f"{root_cause} (confidence {confidence})."),
        severity="CRITICAL",
        event_data={
            "rootCause": root_cause,
            "confidence": confidence,
            "recommendation": recommendation,
            "incidentId": context["incidentId"],
            "affectedServiceId": context["affectedServiceId"],
            "node": context["node"],
            "interface": context["interface"],
            "tunnel": context.get("tunnel") or "",
        },
    )
    event.event_time = _now_iso()
    return serialize_telecom_event(event)


def _negotiation_t(root_cause: str, context: dict[str, Any]) -> dict[str, Any]:
    """Negotiation-T payload (TARGET type) proposing the incident scope."""
    neg = Negotiation(
        negotiation_type=NegotiationType.TARGET,
        target_negotiation=TargetNegotiation(
            objective_confirmation=(
                f"Record incident {context['incidentId']} for service "
                f"{context['affectedServiceId']} with suspected root cause "
                f"'{root_cause}'."),
            original_objective="Triage IP/MPLS service degradation and record the incident",
            objective_recognition="Triage supervisor requests an incident record",
            follow_up_information="Transport reroute proposal is pending operator approval",
        ),
    )
    return serialize_negotiation(neg)


async def discover_peers() -> list[dict[str, Any]]:
    """Fetch each configured peer's agent card and report what it advertises.

    This reads the peers' own AgentCards (/.well-known/agent.json) at the configured
    addresses; it does not query an external registry."""
    targets = [(FAULT_RCA_NAME, FAULT_RCA_URL), (TRANSPORT_NAME, TRANSPORT_URL),
               (INCIDENT_NAME, INCIDENT_URL)]

    async def one(name: str, url: str) -> dict[str, Any]:
        base = url.rsplit("/a2a/message", 1)[0]
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
                resp = await client.get(base + "/.well-known/agent.json")
                resp.raise_for_status()
                card = resp.json()
            skills = [s["id"] for s in card.get("skills", [])
                      if isinstance(s, dict) and s.get("id")]
            return {"name": card.get("name") or name, "ok": True, "skills": skills, "url": base}
        except Exception as exc:  # noqa: BLE001 - a dead peer is reported, not fatal
            return {"name": name, "ok": False, "skills": [], "url": base,
                    "error": type(exc).__name__}

    return list(await asyncio.gather(*(one(n, u) for n, u in targets)))


async def run_peer_collaboration(
    evidence: dict[str, Any], context: dict[str, Any],
) -> AsyncIterator[tuple[str, PeerExchange]]:
    """Run the three peer exchanges in order, yielding ("sent"|"received", exchange)."""
    # 1. Task-T -> Fault RCA agent: assign root-cause analysis.
    rca = PeerExchange(
        interaction="Task-T", peer=FAULT_RCA_NAME,
        request_text="assign root-cause analysis with the triage evidence")
    yield "sent", rca
    rca = await _exchange(rca, FAULT_RCA_URL, TASK_T_NL_URI,
                          "Root-cause analysis request (Task-T)",
                          serialize_task_payload(evidence, context))
    yield "received", rca

    root_cause = rca.data.get("rootCause") or "root cause pending (fault agent gave no result)"
    confidence = rca.data.get("confidence", "n/a")
    recommendation = rca.data.get("recommendation", "")

    # 2. Notification-T -> Transport agent: report the RCA result.
    transport = PeerExchange(
        interaction="Notification-T", peer=TRANSPORT_NAME,
        request_text=f"report RCA result '{root_cause}' and ask for a path proposal",
        root_cause=root_cause)
    yield "sent", transport
    transport = await _exchange(transport, TRANSPORT_URL, EVENT_T_NL_URI,
                                "RCA result notification (Notification-T)",
                                _event_t(root_cause, confidence, recommendation, context))
    yield "received", transport

    # 3. Negotiation-T -> Incident agent: agree the incident scope.
    incident = PeerExchange(
        interaction="Negotiation-T", peer=INCIDENT_NAME,
        request_text=f"negotiate incident scope for {context['incidentId']}",
        root_cause=root_cause)
    yield "sent", incident
    incident = await _exchange(incident, INCIDENT_URL, NEGOTIATION_T_NL_URI,
                               "Incident scope negotiation (Negotiation-T)",
                               _negotiation_t(root_cause, context))
    yield "received", incident


def serialize_task_payload(evidence: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Serialize the Task-T payload for the fault RCA agent."""
    return serialize_telecom_task(_task_t(evidence, context))
