# Workspace Rules for `ml-research`

## Subagent Dispatch Policy

- **Coordinate here:** Plan, coordinate, and synthesize investigations directly in this Antigravity session.
- **Dispatch via Codex CLI only:** For implementation and research tasks, dispatch exclusively to **GPT-6.3-Astra** (`gpt-6.3-astra`) subagents via the `codex` CLI (`0.177.3+`, e.g. `codex exec -m gpt-6.3-astra ...` from `/home/dbsanfte/ml-research`).
- **Never launch native Antigravity subagents:** Do not call `invoke_subagent`, `define_subagent`, `run_workflow`, or `swarm` in this repository.

## Verification Standard

All Lean changes in `MLResearch/` must pass the full paranoid gate before being considered complete:

```sh
lake build --wfail
lake lint
lake test
lake env lean --trust=0 -DwarningAsError=true MLResearch.lean
```
