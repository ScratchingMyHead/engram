# engram-spool-plugin

OpenCode V2 **server** plugin that spools user prompts and every white
assistant text part to the engram spool (`../spool.py`), hot-path style:
no LLM calls, no summarisation, just an append.

## How it works

Assistant text: subscribes to `session.text.ended` only. Reasoning
arrives as `session.reasoning.*` and tool calls as `session.tool.*`, so
those never reach the spool. `data.text` on `session.text.ended` is the
complete text part, so no delta buffering is needed.

User turns: the `prompt` admission hook, once per admitted prompt,
read-only (the draft is never mutated).

Each record is appended verbatim via `spool.py` (single writer of
seq/lock/dedupe logic). `exchange_id` is `session:message[:ordinal]` so
answer parts pair with their prompt. The spool dedupes on
`(role, exchange_id)` — the server loads one plugin instance per
location, so the same event can arrive twice; first write wins.
Failures are logged, never thrown.

## Install

```sh
cd plugin && npm install
```

Then register in `~/.config/opencode/opencode.jsonc`:

```jsonc
{
  "plugins": [
    {
      "package": "/home/rj/su/engram/plugin",
      "options": { "spoolDir": "/home/rj/su/engram" }
    }
  ]
}
```

Config reloads pick it up live; verify with `opencode api get /api/plugin`
(`engram-spool` should show `active`). Options: `spoolDir`, `python`,
`enabled` (default true).

## Test

```sh
npm test   # core event filtering / dedupe, no server needed
```
