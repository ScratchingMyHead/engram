// OpenCode V2 server plugin: spool user prompts and white assistant text.
//
// Assistant text comes from `session.text.ended` only — reasoning and tool
// calls are separate event types and never reach the spool. User prompts
// come from the `prompt` admission hook (once per prompt, read-only).
// Every record is appended verbatim to the engram spool by shelling out to
// spool.py (single writer of seq/lock logic). Append failures are logged,
// never thrown: the plugin must never break a session.
//
// After an idle gap (no OpenCode events for `idle_threshold_minutes`), the
// plugin shells out to summarise_batch.py, which drafts engrams from
// unengrammed spool exchanges by calling Glimmer directly over HTTP and
// writing them to engrams.jsonl. Summarisation runs in the main context
// (no sub-agent); it never runs while the agent is idle — it fires on the
// next event after the idle period.
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { readFileSync } from "node:fs";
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

    // Config from engram_config.json (idle threshold, batch size, Glimmer URL, …)
    const configPath = `${spoolDir}/engram_config.json`;
    const defaultConfig = {
      idle_threshold_minutes: 10,
      batch_size: 5,
      glimmer_url: "http://127.0.0.1:8086",
      max_engram_tokens: 60,
      summarise_batch_script: "summarise_batch.py",
    };
    let config = { ...defaultConfig };
    try {
      config = { ...defaultConfig, ...JSON.parse(readFileSync(configPath, "utf8")) };
    } catch (_err) {
      // fall back to defaults
    }
    const idleThresholdMs = (config.idle_threshold_minutes || 10) * 60 * 1000;
    const summariseScript = `${spoolDir}/${config.summarise_batch_script || "summarise_batch.py"}`;
    let lastEventTime = Date.now();
    let summarising = false;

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

    // On the next event after an idle gap, run the summarisation batch
    // (fire-and-forget, guarded against concurrent runs).
    const maybeRunSummarise = async () => {
      if (summarising) return;
      const idleMs = Date.now() - lastEventTime;
      if (idleMs < idleThresholdMs) return;
      summarising = true;
      try {
        console.log(`[engram-spool] idle ${Math.round(idleMs / 1000 / 60)}m, running summarise batch`);
        await execFileAsync(python, [summariseScript], { timeout: 120_000 });
      } catch (err) {
        console.error("[engram-spool] summarise batch failed:", err?.message || err);
      } finally {
        summarising = false;
      }
    };

    // User turns: spool the raw prompt at admission (once per prompt, not
    // per model call). Never mutate the draft — read-only capture.
    await ctx.session.hook("prompt", async (event) => {
      await maybeRunSummarise();
      const record = recordFromPromptHook(event);
      if (record && isNew(record)) void append(record);
      lastEventTime = Date.now();
    });
    const controller = new AbortController();

    void (async () => {
      try {
        for await (const event of ctx.event.subscribe({
          types: ["session.text.ended"],
          signal: controller.signal,
        })) {
          await maybeRunSummarise();
          const record = recordFromEvent(event);
          if (record && isNew(record)) await append(record);
          lastEventTime = Date.now();
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          console.error("[engram-spool] event stream ended:", err?.message || err);
        }
      }
    })();

    console.log(`[engram-spool] spooling user prompts + assistant text to ${spoolDir}/spool/`);
    console.log(`[engram-spool] idle summarise threshold: ${config.idle_threshold_minutes} min, batch: ${config.batch_size}`);
    return () => controller.abort();
  },
});
