"""Step-by-step narration of each peer agent's work, streamed to the playground.

Two separate sections are shown for every peer:
  * Analysis steps: the checks the triage handed to the peer and the outcome it
    returned (built here from the request and the reply, never from fixed text).
  * kubectl logs: the timestamped lines the peer itself wrote to its pod log.

The caller pauses between lines so the playground shows the work as it happens.
"""
from __future__ import annotations

import os
from typing import Any

from triaging_agent.peers import PeerExchange

AGENT_STEP_DELAY_S = float(os.environ.get("AGENT_STEP_DELAY_S", "1.5"))
# Show the log lines each peer returns (the same lines its kubectl logs show)
PEER_LOGS_ENABLED = os.environ.get("PEER_LOGS_ENABLED", "true").strip().lower() \
    in ("1", "true", "yes")

_CONGESTION_TX_PCT = 90
_QUEUE_REVIEW_MS = 20


def _value(v: Any, unit: str = "") -> str:
    return f"{v}{unit}" if v is not None else "not reported"


def peer_log_lines(ex: PeerExchange) -> list[str]:
    """Log lines the peer returned with its reply, in the order it wrote them."""
    if not PEER_LOGS_ENABLED or ex.state == "TASK_STATE_FAILED":
        return []
    return [str(line) for line in (ex.data.get("logs") or [])]


def peer_pod(ex: PeerExchange) -> str:
    """Pod that wrote the log lines, as reported by the peer."""
    return str(ex.data.get("pod") or "unknown pod")


def _rca_steps(ev: dict[str, Any]) -> list[str]:
    alarms = ev.get("alarms") or []
    alarm_text = f" ({', '.join(alarms)})" if alarms else ""
    return [
        f"Received Task-T for {ev.get('node', 'unknown node')} "
        f"{ev.get('interface', 'unknown interface')} (incident {ev.get('incidentId', 'n/a')}).",
        f"Step 1 of 4 - Interface load: Tx {_value(ev.get('txUtilisationPct'), '%')}, "
        f"congestion threshold {_CONGESTION_TX_PCT}%.",
        f"Step 2 of 4 - Queueing: EF queue depth "
        f"{_value(ev.get('efQueueDepthMs'), ' ms')}, review threshold {_QUEUE_REVIEW_MS} ms.",
        f"Step 3 of 4 - Loss and MPLS-TE: drops "
        f"{_value(ev.get('outputDropsPps'), ' pps')}; tunnel "
        f"{ev.get('mplsTeTunnel') or 'not reported'} at "
        f"{_value(ev.get('mplsTeBwUtilisationPct'), '%')} of reserved BW.",
        f"Step 4 of 4 - Alarms: {len(alarms)} CRITICAL alarm(s) correlated{alarm_text}.",
    ]


def _transport_steps(ex: PeerExchange, ctx: dict[str, Any]) -> list[str]:
    node = ctx.get("node", "unknown node")
    iface = ctx.get("interface", "unknown interface")
    tunnel = ctx.get("tunnel") or f"{node} {iface}"
    root = ex.root_cause or "root cause not reported"
    steps = [f"Received RCA result '{root}' for {node} {iface}."]
    proposal = ex.data.get("proposal")
    if proposal:
        steps.append(f"Step 1 of 2 - Path search: alternate path for {tunnel} "
                     f"that avoids {node} {iface}.")
        steps.append(f"Step 2 of 2 - Proposal: {proposal.get('action', 'reroute')} "
                     f"to {proposal.get('target', tunnel)}. Approval required; nothing executed.")
    else:
        steps.append(f"Step 1 of 2 - Path check: no reroute needed for '{root}'.")
        steps.append("Step 2 of 2 - Decision: record the RCA result, no action taken.")
    return steps


def _incident_steps(ex: PeerExchange, ctx: dict[str, Any]) -> list[str]:
    incident = ctx.get("incidentId", "n/a")
    service = ctx.get("affectedServiceId", "unspecified")
    root = ex.root_cause or "root cause from the triage"
    outcome = (ex.data.get("outcome") or "no decision").replace("_", " ").lower()
    return [
        f"Received negotiation for incident {incident}.",
        f"Step 1 of 2 - Scope check: service {service}, suspected root cause '{root}'.",
        f"Step 2 of 2 - Decision: {outcome}.",
    ]


def steps_for(ex: PeerExchange, evidence: dict[str, Any], context: dict[str, Any]) -> list[str]:
    """Analysis step lines for one peer exchange, in the order the peer worked through them."""
    if ex.state == "TASK_STATE_FAILED":
        return []
    if ex.interaction == "Task-T":
        return _rca_steps(evidence)
    if ex.interaction == "Notification-T":
        return _transport_steps(ex, context)
    if ex.interaction == "Negotiation-T":
        return _incident_steps(ex, context)
    return []
