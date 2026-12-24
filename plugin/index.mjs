// OpenCode V2 server plugin: spool user prompts and white assistant text.
//
// Assistant text comes from `session.text.ended` only — reasoning and tool
// calls are separate event types and never reach the spool. User prompts
// come from the `prompt` admission hook (once per prompt, read-only).
// Every record is appended verbatim to the engram spool by shelling out to
// spool.py (single writer of seq/lock logic). Append failures are logged,
// never thrown: the plugin must never break a session.
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { Plugin } from "@opencode/plugin";
import { recordFromEvent, recordFromPromptHook, createSeenGuard } from "./core.mjs";

const execFileAsync = promisify(execFile);

export default Plugin.define({
  id: "engram-spool",
  async setup(ctx) {
    const enabled = ctx.options?.enabled !== false;
    const spoolDir = ctx.options?.spoolDir || "/home/rj/su/engram";
    const python = ctx.options?.python || "python3";
    if (!enabled) {
      console.log("[engram-spool] disabled via options");
      return;
    }
    const isNew = createSeenGuard();

    const append = async (record) => {
      try {
        await execFileAsync(
          python,
          [
            `${spoolDir}/spool.py`, "append",
            "--role", record.role,
            "--text", record.text,
            "--exchange", record.exchange_id,
            "--session", record.session,
            "--source", record.source,
          ],
          { timeout: 10_000 },
        );
      } catch (err) {
        console.error("[engram-spool] append failed:", err?.message || err);
      }
    };

    // User turns: spool the raw prompt at admission (once per prompt, not
    // per model call). Never mutate the draft — read-only capture.
    await ctx.session.hook("prompt", (event) => {
      const record = recordFromPromptHook(event);
      if (record && isNew(record)) void append(record);
    });
    const controller = new AbortController();

    void (async () => {
      try {
        for await (const event of ctx.event.subscribe({
          types: ["session.text.ended"],
          signal: controller.signal,
        })) {
          const record = recordFromEvent(event);
          if (record && isNew(record)) await append(record);
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          console.error("[engram-spool] event stream ended:", err?.message || err);
        }
      }
    })();

    console.log(`[engram-spool] spooling user prompts + assistant text to ${spoolDir}/spool/`);
    return () => controller.abort();
  },
});
