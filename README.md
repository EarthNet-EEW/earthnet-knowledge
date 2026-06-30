> 🌎 Part of **[EarthNet](https://github.com/EarthNet-EEW/earthnet)** — open-source, decentralized earthquake early warning for Latin America.

# earthnet-knowledge

The **Knowledge Agent** — research-plane RAG over EarthNet's confirmed events.

It embeds confirmed events ([`nomic-embed-text`](https://ollama.com/library/nomic-embed-text)),
finds the most similar past events, and has a local LLM ([`llama3.1:8b`](https://ollama.com/library/llama3.1))
write a short, factual research note. It is the **embryo of EarthNet's multi-agent layer**
(the Knowledge / Scientific agents).

> ⚠️ **Research plane, strictly OFF the alert hot-path.** This agent never decides, gates, or
> triggers an alert. It correlates and explains for researchers. The deterministic alert path
> (`earthnet-node`) is untouched and must stay that way — *no AI between a pick and an alert.*

## Why local inference

Models run on **Ollama** (local/sovereign): the data never leaves the operator — aligned with
EarthNet's privacy-first design, and a cheap way to prototype the agent layer before committing to
larger models. `llama3.1:8b` is a prototyping model, not a production scientific reasoner.

## Run

```sh
# needs: Ollama with nomic-embed-text + llama3.1:8b, and a running earthnet-node TimescaleDB
pip install -r requirements.txt
python -m earthnet_knowledge.knowledge_agent
```

Config via env: `OLLAMA_URL` (default `http://localhost:11434`), `EARTHNET_EMBED_MODEL`,
`EARTHNET_GEN_MODEL`.

Example output (real run against the local network):

```
=== QUERY EVENT ===
Seismic event magnitude 6.0, official feed, epicenter geohash 6kqg3k, 1 observations, ...
=== TOP SIMILAR PAST EVENTS ===
  [0.994] Seismic event magnitude 6.0, ... epicenter geohash 6kqg3k ...
=== KNOWLEDGE AGENT NOTE ===
...highly similar to four previous events ... clustered both spatially and temporally ...
Please note that this correlation is observational, not predictive, and should be used in
conjunction with official seismological sources.
```

## Pilot caveats

- Events are read via `docker exec psql` (zero DB-driver deps). Production should read from the
  **data lake** / a proper driver, and operate over the multi-modal Signal stream, not just
  seismic events.
- This is a pilot that validates the pattern (embed → similarity → LLM note) with the current
  infra. The path forward is the **agent framework** in the roadmap (see the EarthNet
  [Architecture Review](https://github.com/EarthNet-EEW/earthnet/blob/main/docs/ARCHITECTURE-REVIEW.md), Phases 3 & 5).

## Test

```sh
python -m pytest -q     # hermetic unit tests (cosine, formatting, ranking)
```

## License

AGPL-3.0-or-later.
