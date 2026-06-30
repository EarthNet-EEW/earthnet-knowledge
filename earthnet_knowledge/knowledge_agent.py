"""Knowledge Agent (pilot): embed confirmed events, find similar past events, and
write a factual research note with a local LLM.

RESEARCH PLANE — strictly OFF the alert hot-path. It never decides, gates, or
triggers an alert; it correlates and explains for researchers. This is the
embryo of EarthNet's multi-agent layer (the Knowledge / Scientific agents).

Pilot caveats: events are read via `docker exec psql` (zero DB-driver deps);
production should read from the data lake / a proper driver, and use a larger
model. The note always carries the "observational, not predictive" disclaimer.

Run: python -m earthnet_knowledge.knowledge_agent
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass

import numpy as np

from .ollama_client import cosine, embed, generate

_SQL = (
    "SELECT json_agg(row_to_json(t)) FROM ("
    "SELECT encode(event_id,'hex') AS id, origin_time::text AS origin_time,"
    " epicenter_geohash, round(magnitude::numeric,1) AS mag, evidence,"
    " num_observations FROM confirmed_events ORDER BY issued_at DESC LIMIT {limit}) t;"
)


@dataclass
class Event:
    id: str
    mag: float
    geohash: str
    evidence: int
    num_observations: int
    origin_time: str


def load_events(limit: int = 60, container: str = "earthnet-tsdb") -> list[Event]:
    out = subprocess.run(
        ["docker", "exec", container, "psql", "-U", "postgres", "-d", "earthnet",
         "-t", "-A", "-c", _SQL.format(limit=limit)],
        capture_output=True, text=True,
    ).stdout.strip()
    rows = json.loads(out) if out else []
    return [
        Event(r["id"], float(r["mag"]), r["epicenter_geohash"], r["evidence"],
              r["num_observations"], r["origin_time"])
        for r in (rows or [])
    ]


def event_text(e: Event) -> str:
    kind = "consensus (phone network)" if e.evidence == 2 else "official feed"
    return (
        f"Seismic event magnitude {e.mag}, {kind}, epicenter geohash {e.geohash}, "
        f"{e.num_observations} observations, origin {e.origin_time}."
    )


def build_index(events: list[Event]) -> list[np.ndarray]:
    return [embed(event_text(e)) for e in events]


def most_similar(query_vec, index, events, k: int = 4):
    scored = sorted(
        ((cosine(query_vec, index[i]), events[i]) for i in range(len(events))),
        key=lambda x: -x[0],
    )
    return scored[:k]


def write_note(query: Event, similar) -> str:
    context = "\n".join(f"- {event_text(e)} (similarity {s:.2f})" for s, e in similar)
    prompt = (
        "You are a seismology research assistant for an open sensor network. "
        "Write a BRIEF (3-4 sentences) factual note comparing a new confirmed event "
        "to the most similar past events in the network. Note any spatial/magnitude "
        "pattern. End with one sentence reminding the reader this is observational "
        "correlation, NOT a prediction, and complements official sources.\n\n"
        f"NEW EVENT:\n{event_text(query)}\n\nSIMILAR PAST EVENTS:\n{context}\n\nNOTE:"
    )
    return generate(prompt)


def main() -> None:
    events = load_events()
    if len(events) < 2:
        print("not enough events to correlate")
        return
    print(f"loaded {len(events)} events; embedding...")
    index = build_index(events)
    query, query_vec = events[0], index[0]
    similar = most_similar(query_vec, index[1:], events[1:])

    print("\n=== QUERY EVENT ===")
    print(event_text(query))
    print("\n=== TOP SIMILAR PAST EVENTS ===")
    for s, e in similar:
        print(f"  [{s:.3f}] {event_text(e)}")
    print("\n=== KNOWLEDGE AGENT NOTE ===")
    print(write_note(query, similar))


if __name__ == "__main__":
    main()
