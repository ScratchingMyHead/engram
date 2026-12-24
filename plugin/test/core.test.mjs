import test from "node:test";
import assert from "node:assert/strict";
import { recordFromEvent, recordFromPromptHook, createSeenGuard } from "../core.mjs";

const textEnded = (over = {}) => ({
  type: "session.text.ended",
  data: {
    sessionID: "ses_1",
    assistantMessageID: "msg_1",
    ordinal: 0,
    text: "Hello **world**",
    ...over,
  },
});

test("text.ended -> assistant record with stable exchange id", () => {
  const r = recordFromEvent(textEnded());
  assert.deepEqual(r, {
    role: "assistant",
    text: "Hello **world**",
    exchange_id: "ses_1:msg_1:0",
    session: "ses_1",
    source: "opencode-plugin",
  });
});

test("reasoning and tool events are ignored", () => {
  for (const type of ["session.reasoning.ended", "session.reasoning.delta",
    "session.tool.called", "session.tool.success", "session.text.started",
    "session.text.delta", "session.step.ended"]) {
    assert.equal(recordFromEvent({ type, data: { text: "nope" } }), null, type);
  }
});

test("empty / whitespace text is ignored", () => {
  assert.equal(recordFromEvent(textEnded({ text: "" })), null);
  assert.equal(recordFromEvent(textEnded({ text: "   \n" })), null);
});

test("missing ids are ignored", () => {
  assert.equal(recordFromEvent(textEnded({ sessionID: undefined })), null);
  assert.equal(recordFromEvent(textEnded({ assistantMessageID: undefined })), null);
});

test("distinct ordinals are distinct records (multi-part answers)", () => {
  const a = recordFromEvent(textEnded({ ordinal: 0 }));
  const b = recordFromEvent(textEnded({ ordinal: 1, text: "second part" }));
  assert.notEqual(a.exchange_id, b.exchange_id);
});

test("prompt hook -> user record keyed by message id", () => {
  const r = recordFromPromptHook({
    sessionID: "ses_1", messageID: "msg_u1",
    prompt: { text: "hello [dictated · conf 0.9]", files: [] },
  });
  assert.deepEqual(r, {
    role: "user",
    text: "hello [dictated · conf 0.9]",
    exchange_id: "ses_1:msg_u1",
    session: "ses_1",
    source: "opencode-plugin",
  });
});

test("prompt hook ignores empty text / missing ids", () => {
  assert.equal(recordFromPromptHook({ sessionID: "s", messageID: "m", prompt: { text: "  " } }), null);
  assert.equal(recordFromPromptHook({ sessionID: "s", prompt: { text: "hi" } }), null);
  assert.equal(recordFromPromptHook({ messageID: "m", prompt: { text: "hi" } }), null);
  assert.equal(recordFromPromptHook(null), null);
});

test("seen guard drops replays", () => {
  const isNew = createSeenGuard();
  const r = recordFromEvent(textEnded());
  assert.equal(isNew(r), true);
  assert.equal(isNew(r), false);
});
