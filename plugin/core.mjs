// Framework-free core: decide what a session event means for the spool.
//
// Only `session.text.ended` is white assistant text. Reasoning arrives as
// `session.reasoning.*` and tool calls as `session.tool.*`, so subscribing
// to text.ended alone captures exactly "what shows up in white" — nothing
// else. `data.text` is the complete text part, so no delta buffering.
function recordFromEvent(event) {
  if (!event || event.type !== "session.text.ended") return null;
  const d = event.data || {};
  if (typeof d.text !== "string" || !d.text.trim()) return null;
  if (!d.sessionID || !d.assistantMessageID) return null;
  return {
    role: "assistant",
    text: d.text,
    // One record per text part; parts of one answer share the message id.
    exchange_id: `${d.sessionID}:${d.assistantMessageID}:${d.ordinal ?? 0}`,
    session: d.sessionID,
    source: "opencode-plugin",
  };
}

// User turns come through the `prompt` admission hook (docs: it runs once
// per admitted user prompt, not per model call). Spool the raw text
// verbatim, keyed by the message id so the answer's text parts can be
// paired with it later.
function recordFromPromptHook(event) {
  if (!event || !event.prompt || typeof event.prompt.text !== "string") return null;
  if (!event.prompt.text.trim()) return null;
  if (!event.sessionID || !event.messageID) return null;
  return {
    role: "user",
    text: event.prompt.text,
    exchange_id: `${event.sessionID}:${event.messageID}`,
    session: event.sessionID,
    source: "opencode-plugin",
  };
}

// In-memory dedupe: the event stream may replay on reconnect. Keyed by
// session + message + ordinal (the event's own identity).
function createSeenGuard() {
  const seen = new Set();
  return (record) => {
    if (seen.has(record.exchange_id)) return false;
    seen.add(record.exchange_id);
    return true;
  };
}

export { recordFromEvent, recordFromPromptHook, createSeenGuard };
