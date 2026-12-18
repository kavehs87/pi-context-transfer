/**
 * pi-context-transfer
 *
 * Export the current session's conversation into a NEW session so another
 * model/agent can pick it up as context — with selective pruning of what gets
 * transferred.
 *
 * Usage:
 *   /transfer                     open a mode picker
 *   /transfer all [goal]          full conversation (messages + tools + thinking)
 *   /transfer no-tools [goal]     everything except tool calls and tool results
 *   /transfer no-thinking [goal]  everything except thinking/reasoning blocks
 *   /transfer completion [goal]   only the assistant's text completions
 *   /transfer user [goal]         only your (user) messages
 *   /transfer smart [goal]        LLM-distilled minimal briefing of the session
 *
 *   Pruning modes combine:  /transfer no-tools+no-thinking [goal]
 *
 * The new session is linked to the current one via `parentSession`. The original
 * session is never modified.
 */

import type {
	ImageContent,
	Message,
	TextContent,
	ThinkingContent,
	ToolCall,
	UserMessage,
} from "@earendil-works/pi-ai";
import { uuidv7 } from "@earendil-works/pi-ai";
import type {
	ExtensionAPI,
	ExtensionCommandContext,
} from "@earendil-works/pi-coding-agent";
import {
	BorderedLoader,
	convertToLlm,
	serializeConversation,
} from "@earendil-works/pi-coding-agent";

// ---------------------------------------------------------------------------
// Modes
// ---------------------------------------------------------------------------

type RoleScope = "full" | "user" | "completions";

interface TransferSpec {
	/** Keep `toolCall` blocks on assistant messages and `toolResult` messages. */
	keepTools: boolean;
	/** Keep `thinking` blocks on assistant messages. */
	keepThinking: boolean;
	/** Which roles survive the transfer. */
	roleScope: RoleScope;
	/** Generate an LLM-distilled minimal briefing instead of raw messages. */
	smart: boolean;
	/** Canonical id, used for reports. */
	id: string;
}

interface ModeInfo {
	id: string;
	label: string;
	description: string;
}

const MODES: ModeInfo[] = [
	{
		id: "all",
		label: "all",
		description: "full conversation — messages, tool calls + results, thinking",
	},
	{
		id: "no-tools",
		label: "no-tools",
		description: "everything except tool calls and tool results",
	},
	{
		id: "no-thinking",
		label: "no-thinking",
		description: "everything except thinking / reasoning blocks",
	},
	{
		id: "completion",
		label: "completion",
		description: "only the assistant's text completions",
	},
	{
		id: "user",
		label: "user",
		description: "only your (user) messages",
	},
	{
		id: "smart",
		label: "smart",
		description: "LLM-distilled minimal briefing of what the session was about",
	},
];

const MODE_ALIASES: Record<string, string> = {
	all: "all",
	full: "all",
	everything: "all",
	"no-tools": "no-tools",
	notools: "no-tools",
	no_tools: "no-tools",
	"no-thinking": "no-thinking",
	nothinking: "no-thinking",
	no_thinking: "no-thinking",
	completion: "completion",
	completions: "completion",
	assistant: "completion",
	text: "completion",
	user: "user",
	mine: "user",
	users: "user",
	"user-only": "user",
	smart: "smart",
	minimal: "smart",
	briefing: "smart",
};

function canonicalMode(token: string): string | undefined {
	return MODE_ALIASES[token.toLowerCase()];
}

/**
 * Parse a mode argument. Accepts a single mode or a `+`/`,` combination of the
 * two pruning modes (`no-tools`, `no-thinking`). Returns null when unrecognised.
 */
function specFor(raw: string): TransferSpec | null {
	const token = raw.trim().toLowerCase();
	if (!token) return null;

	const single = canonicalMode(token);
	if (single) return buildSpec(single);

	// Combination of pruning modes, e.g. "no-tools+no-thinking".
	const parts = token
		.split(/[+,]/)
		.map((p) => p.trim())
		.filter(Boolean);
	if (parts.length >= 2 && parts.every((p) => p === "no-tools" || p === "no-thinking")) {
		const keepTools = !parts.includes("no-tools");
		const keepThinking = !parts.includes("no-thinking");
		return {
			keepTools,
			keepThinking,
			roleScope: "full",
			smart: false,
			id: parts.join("+"),
		};
	}
	return null;
}

function buildSpec(id: string): TransferSpec {
	switch (id) {
		case "all":
			return { keepTools: true, keepThinking: true, roleScope: "full", smart: false, id };
		case "no-tools":
			return { keepTools: false, keepThinking: true, roleScope: "full", smart: false, id };
		case "no-thinking":
			return { keepTools: true, keepThinking: false, roleScope: "full", smart: false, id };
		case "completion":
			return { keepTools: false, keepThinking: false, roleScope: "completions", smart: false, id };
		case "user":
			return { keepTools: false, keepThinking: false, roleScope: "user", smart: false, id };
		case "smart":
			return { keepTools: true, keepThinking: false, roleScope: "full", smart: true, id };
		default:
			return { keepTools: true, keepThinking: true, roleScope: "full", smart: false, id: "all" };
	}
}

// ---------------------------------------------------------------------------
// Conversation extraction
// ---------------------------------------------------------------------------

/**
 * The model-visible conversation for the active branch, compaction- and
 * context-edit-aware, normalised to provider messages. System prompts are
 * dropped (the new session carries its own).
 */
function getLlmMessages(ctx: ExtensionCommandContext): Message[] {
	const projection = ctx.sessionManager.buildSessionProjection();
	return convertToLlm(projection.messages).filter((m) => m.role !== "system");
}

// ---------------------------------------------------------------------------
// Filtering + sanitising
// ---------------------------------------------------------------------------

function userBlocks(content: UserMessage["content"]): (TextContent | ImageContent)[] {
	return typeof content === "string" ? [{ type: "text", text: content }] : content;
}

/** A user message with no text and no images carries nothing worth transferring. */
function hasUserContent(content: UserMessage["content"]): boolean {
	return typeof content === "string" ? content.trim().length > 0 : content.length > 0;
}

function filterAssistant(message: Message & { role: "assistant" }, spec: TransferSpec): Message | null {
	const blocks: (TextContent | ThinkingContent | ToolCall)[] = [];
	for (const block of message.content) {
		if (block.type === "text") blocks.push(block);
		else if (block.type === "thinking" && spec.keepThinking) blocks.push(block);
		else if (block.type === "toolCall" && spec.keepTools) blocks.push(block);
	}
	if (blocks.length === 0) return null;
	if (blocks.length === message.content.length) return message;
	return { ...message, content: blocks };
}

function filterMessages(messages: Message[], spec: TransferSpec): Message[] {
	const out: Message[] = [];
	for (const message of messages) {
		if (message.role === "user") {
			if ((spec.roleScope === "full" || spec.roleScope === "user") && hasUserContent(message.content)) {
				out.push(message);
			}
		} else if (message.role === "assistant") {
			if (spec.roleScope === "full" || spec.roleScope === "completions") {
				const filtered = filterAssistant(message, spec);
				if (filtered) out.push(filtered);
			}
		} else if (message.role === "toolResult") {
			if (spec.roleScope === "full" && spec.keepTools) out.push(message);
		}
	}
	return out;
}

/**
 * Keep tool-call / tool-result pairing intact so no provider rejects the
 * transcript: drop `toolCall` blocks whose result is absent and `toolResult`
 * messages whose call is absent.
 */
function enforceToolConsistency(messages: Message[]): Message[] {
	const callIds = new Set<string>();
	for (const m of messages) {
		if (m.role === "assistant") {
			for (const block of m.content) {
				if (block.type === "toolCall") callIds.add(block.id);
			}
		}
	}
	const resultIds = new Set<string>();
	for (const m of messages) {
		if (m.role === "toolResult") resultIds.add(m.toolCallId);
	}

	const out: Message[] = [];
	for (const m of messages) {
		if (m.role === "assistant") {
			const blocks = m.content.filter(
				(block) => block.type !== "toolCall" || resultIds.has((block as ToolCall).id),
			);
			if (blocks.length === 0) continue;
			out.push(blocks.length === m.content.length ? m : { ...m, content: blocks });
		} else if (m.role === "toolResult") {
			if (callIds.has(m.toolCallId)) out.push(m);
		} else {
			out.push(m);
		}
	}
	return out;
}

/** Merge runs of consecutive user messages so the transcript stays alternating. */
function mergeConsecutiveUsers(messages: Message[]): Message[] {
	const out: Message[] = [];
	for (const m of messages) {
		const prev = out[out.length - 1];
		if (m.role === "user" && prev && prev.role === "user") {
			out[out.length - 1] = {
				role: "user",
				content: [...userBlocks(prev.content), ...userBlocks(m.content)],
				timestamp: prev.timestamp,
			};
		} else {
			out.push(m);
		}
	}
	return out;
}

/**
 * Merge runs of consecutive assistant messages. Pruning tool results can leave two
 * assistant turns adjacent; providers that require strict user/assistant alternation
 * would reject that, so fold them into a single assistant message. Content is preserved.
 */
function mergeConsecutiveAssistants(messages: Message[]): Message[] {
	const out: Message[] = [];
	for (const m of messages) {
		const prev = out[out.length - 1];
		if (m.role === "assistant" && prev && prev.role === "assistant") {
			out[out.length - 1] = { ...prev, content: [...prev.content, ...m.content] };
		} else {
			out.push(m);
		}
	}
	return out;
}

const TRANSFER_NOTE =
	"The conversation below was imported from a previous Pi session so you have its context. " +
	"The user, assistant, and tool turns are from that earlier session, not from you. " +
	"Treat them as reference history and continue the work from here.";

/** Prepend a provenance note (merged into a leading user message when possible). */
function withFraming(messages: Message[]): Message[] {
	const note: UserMessage = {
		role: "user",
		content: [{ type: "text", text: TRANSFER_NOTE }],
		timestamp: Date.now(),
	};
	return mergeConsecutiveUsers([note, ...messages]);
}

// ---------------------------------------------------------------------------
// Smart mode
// ---------------------------------------------------------------------------

const SMART_SYSTEM_PROMPT = `You compress a previous AI-coding session into a minimal briefing so a NEW agent can quickly understand what the session was about and continue it.

Read the transcript and output a compact briefing using exactly these sections (short bullet points, no filler):

## Goal
What the user was trying to accomplish.

## Key decisions
Binding decisions and constraints that were established, with a brief reason each.

## Current state
What has been done, what works, and what is broken or still pending.

## Files
Important files created, modified, or discussed (paths).

## Next steps
The most useful things to do next, plus any open questions.

Rules:
- Be terse. Prefer bullets over prose. Omit anything not useful for continuing the work.
- Do not answer questions found in the transcript. Do not continue the conversation. Output only the briefing.
- If something is unknown, omit it rather than guessing.
- Preserve exact identifiers (file paths, function names, error messages, command lines) verbatim.`;

const BRIEFING_HEADER =
	"[Transferred session briefing — condensed from the previous session so you can continue it]\n\n";

async function buildSmartBriefing(
	ctx: ExtensionCommandContext,
	sourceMessages: Message[],
): Promise<string | null> {
	if (!ctx.model) return null;
	const transcript = serializeConversation(sourceMessages);
	if (!transcript.trim()) return null;

	const userMessage: Message = {
		role: "user",
		content: [{ type: "text", text: `## Previous session transcript\n\n${transcript}` }],
		timestamp: Date.now(),
	};

	const run = (signal: AbortSignal | undefined) =>
		ctx.modelRegistry.complete(
			ctx.model!,
			{ systemPrompt: SMART_SYSTEM_PROMPT, messages: [userMessage] },
			{ signal, cacheRetention: "none", sessionId: uuidv7() },
		);

	const extract = (response: { stopReason: string; content: { type: string; text?: string }[] }) => {
		if (response.stopReason === "aborted") return null;
		return response.content
			.filter((block): block is TextContent => block.type === "text")
			.map((block) => block.text)
			.join("\n")
			.trim();
	};

	// Show a loader in the TUI (its signal cancels the request); call straight
	// through in other modes.
	if (ctx.mode === "tui" && ctx.hasUI) {
		return ctx.ui.custom<string | null>((tui, theme, _kb, done) => {
			const loader = new BorderedLoader(tui, theme, "Distilling session briefing...");
			loader.onAbort = () => done(null);
			run(loader.signal)
				.then((response) => done(extract(response)))
				.catch((err) => {
					console.error("pi-context-transfer: briefing failed:", err);
					done(null);
				});
			return loader;
		});
	}
	try {
		return extract(await run(ctx.signal));
	} catch (err) {
		console.error("pi-context-transfer: briefing failed:", err);
		return null;
	}
}

// ---------------------------------------------------------------------------
// Reporting helpers
// ---------------------------------------------------------------------------

function countRoles(messages: Message[]): { user: number; assistant: number; toolResult: number } {
	let user = 0;
	let assistant = 0;
	let toolResult = 0;
	for (const m of messages) {
		if (m.role === "user") user++;
		else if (m.role === "assistant") assistant++;
		else if (m.role === "toolResult") toolResult++;
	}
	return { user, assistant, toolResult };
}

function roughTokens(messages: Message[]): number {
	let chars = 0;
	const walk = (value: unknown): void => {
		if (typeof value === "string") chars += value.length;
		else if (Array.isArray(value)) for (const v of value) walk(v);
		else if (value !== null && typeof value === "object") {
			for (const v of Object.values(value)) walk(v);
		}
	};
	for (const m of messages) walk(m.content);
	return Math.round(chars / 4);
}

// ---------------------------------------------------------------------------
// Command
// ---------------------------------------------------------------------------

const DRAFT_KICKOFF = "Continue from the imported session context above.";

// Exported for testing and reuse. Pi only consumes the default export below.
export {
	buildSpec,
	canonicalMode,
	countRoles,
	enforceToolConsistency,
	filterMessages,
	mergeConsecutiveAssistants,
	mergeConsecutiveUsers,
	roughTokens,
	specFor,
	withFraming,
};

export default function (pi: ExtensionAPI) {
	pi.registerCommand("transfer", {
		description: "Export this session's conversation into a new session (selective pruning)",
		handler: async (args, ctx) => {
			await ctx.waitForIdle();

			// --- parse args: leading mode token, remainder is the goal ---
			const trimmed = args.trim();
			let modeId: string | undefined;
			let goal = "";
			if (trimmed) {
				const parts = trimmed.split(/\s+/);
				const first = canonicalMode(parts[0]);
				if (first) {
					modeId = first;
					goal = parts.slice(1).join(" ").trim();
				} else if (specFor(parts[0])) {
					// combination like no-tools+no-thinking
					modeId = parts[0].toLowerCase();
					goal = parts.slice(1).join(" ").trim();
				} else if (ctx.hasUI) {
					// no recognisable mode: treat everything as the goal, pick mode next
					goal = trimmed;
				} else {
					ctx.ui.notify(
						`Usage: /transfer <${MODES.map((m) => m.id).join("|")}> [goal]`,
						"error",
					);
					return;
				}
			}

			// --- resolve mode (picker when omitted) ---
			let spec: TransferSpec | null = modeId ? specFor(modeId) : null;
			if (!modeId) {
				if (!ctx.hasUI) {
					ctx.ui.notify(`Usage: /transfer <${MODES.map((m) => m.id).join("|")}> [goal]`, "error");
					return;
				}
				const choice = await ctx.ui.select(
					"Transfer mode:",
					MODES.map((m) => `${m.label} — ${m.description}`),
				);
				if (!choice) {
					ctx.ui.notify("Cancelled", "info");
					return;
				}
				const picked = canonicalMode(choice.split(" — ")[0]);
				spec = picked ? buildSpec(picked) : null;
			}
			if (!spec) {
				ctx.ui.notify(
					`Unknown mode. Valid: ${MODES.map((m) => m.id).join(", ")} (pruning modes combine with +)`,
					"error",
				);
				return;
			}

			// --- gather the conversation ---
			const allMessages = getLlmMessages(ctx);
			if (allMessages.length === 0) {
				ctx.ui.notify("No conversation to transfer", "warning");
				return;
			}

			let transferMessages: Message[];
			let reportLines: string[];

			if (spec.smart) {
				if (!ctx.model) {
					ctx.ui.notify("smart mode needs a model selected", "error");
					return;
				}
				// Feed the model the conversation without thinking blocks (they add no signal).
				const distillSource = filterMessages(allMessages, { ...spec, keepThinking: false });
				if (distillSource.length === 0) {
					ctx.ui.notify("Nothing to distill from this conversation", "warning");
					return;
				}
				ctx.ui.notify("Distilling session briefing...", "info");
				const briefing = await buildSmartBriefing(ctx, distillSource);
				if (!briefing) {
					ctx.ui.notify("Could not generate a briefing (aborted or model error)", "error");
					return;
				}
				transferMessages = [
					{
						role: "user",
						content: [{ type: "text", text: BRIEFING_HEADER + briefing }],
						timestamp: Date.now(),
					},
				];
				reportLines = ["mode: smart (distilled briefing)", `~${roughTokens(transferMessages)} tokens`];
			} else {
				const consistent = enforceToolConsistency(filterMessages(allMessages, spec));
				if (consistent.length === 0) {
					ctx.ui.notify("Nothing left to transfer after filtering", "warning");
					return;
				}
				transferMessages = withFraming(mergeConsecutiveAssistants(consistent));
				const counts = countRoles(transferMessages);
				reportLines = [
					`mode: ${spec.id}`,
					`${counts.user} user, ${counts.assistant} assistant, ${counts.toolResult} tool-result messages`,
					`~${roughTokens(transferMessages)} tokens`,
				];
			}

			// --- create the linked new session and seed it ---
			const parentSession = ctx.sessionManager.getSessionFile();
			const result = await ctx.newSession({
				parentSession,
				setup: async (sm) => {
					for (const message of transferMessages) {
						sm.appendMessage(message);
					}
				},
				withSession: async (newCtx) => {
					if (goal) {
						await newCtx.sendUserMessage(goal);
					} else if (newCtx.mode === "tui") {
						newCtx.ui.setEditorText(DRAFT_KICKOFF);
					}
					newCtx.ui.notify(`Context transferred (${reportLines.join(" · ")})`, "info");
				},
			});

			if (result.cancelled) {
				ctx.ui.notify("New session cancelled", "info");
			}
		},
	});
}