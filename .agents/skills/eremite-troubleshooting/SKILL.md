---
name: eremite-troubleshooting
description: Diagnose Eremite server startup, authentication, model loading, slow inference, Codex tools and local SearXNG failures. Use when a running client or server behaves unexpectedly.
---

# Troubleshoot Eremite

Identify the failing client, running executable, address and settings
file first. A bundled app starts its adjacent server. Rebuilding the
standalone server leaves that copy unchanged. Check for a custom
`--config` before assuming the default paths.

Use the smallest check that distinguishes likely causes. Keep credentials,
user prompts and session contents out of diagnostics. Limit live checks
to the intended instance. A restart replaces the app's current log.
Gather relevant error lines first.

## Startup and access

1. Check [configuration](../../../docs/server.md#settings). The model list
   belongs in the adjacent `models.json`. Verify paths and required parts.
   The app's default log is `~/.eremite/server.log`. A terminal launch
   reports errors on stderr.
2. If the server should be running, check `GET /health` at its configured
   address. Success confirms HTTP reachability only.
3. Check authenticated `GET /v1/models`. For a 401, verify the key source
   and which process read it at startup. For a 404, compare the request's
   model ID and endpoint with the served list. A listed model can still
   fail on first load.
4. For a 429 or 503, inspect queue depth, the model's status and
   `GET /v1/control`. Check whether another client owns a memory yield
   before changing any limits. See [status and control](../../../docs/server.md#status).

## Slow or interrupted inference

Compare a single request with the same model, prompt, sampler and
speculation settings. Separate load, prefill, decode and streaming gaps.
Distinguish per-request speed from total throughput.

- Compare actual expert slots, resident memory, GPU mappings, pressure and
  read waits. A RAM hit can require a new mapping. A late prefetch can
  still stall decoding. Keep the guard and reserve active.
- Check draft and lookup acceptance separately. Rejected rows cost work.
  See [measurement definitions](../../../docs/performance/deepseek-v4.1-flash.md#method).
- If a prefix is recomputed, check the submitted history, snapshot settings,
  disk budget and state compatibility. Preserve saved states during diagnosis.

## Codex tools

Check the active Codex home and provider against [Setup](../../../docs/codex.md#setup).
Confirm that both URLs target the same server and the requested tool is
enabled. Check for an eligible chat or image model.

For search failures, distinguish a missing installation, a launcher exit,
a socket conflict and a refused page. Review the reported exit code or
exception type. Use the isolated launcher check in
[eremite-checks](../eremite-checks/SKILL.md) to test startup without sending
a search. Check [web access rules](../../../docs/codex.md#web-search)
before attributing a refused fetch to SearXNG.
