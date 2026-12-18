import { describe, expect, test } from "bun:test";
import type { Message } from "@earendil-works/pi-ai";
import {
	buildSpec,
	canonicalMode,
	enforceToolConsistency,
	filterMessages,
	mergeConsecutiveAssistants,
	mergeConsecutiveUsers,
	specFor,
	withFraming,
} from "../extensions/transfer.ts";

// A realistic slice of a conversation: user -> assistant(text+thinking+toolCall)
// -> toolResult -> assistant(text).
function sampleConversation(): Message[] {
	return [
		{ role: "user", content: "help me fix the bug", timestamp: 1 },
		{
			role: "assistant",
			content: [
				{ type: "thinking", thinking: "let me inspect the code" },
				{ type: "text", text: "I'll take a look." },
				{ type: "toolCall", id: "c1", name: "read", arguments: { path: "src/a.ts" } },
			],
			api: "anthropic-messages",
			provider: "anthropic",
			model: "claude-test",
			usage: { input: 1, output: 2, cacheRead: 0, cacheWrite: 0, totalTokens: 3, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			stopReason: "toolUse",
			timestamp: 2,
		},
		{
			role: "toolResult",
			toolCallId: "c1",
			toolName: "read",
			content: [{ type: "text", text: "file contents" }],
			isError: false,
			timestamp: 3,
		},
		{
			role: "assistant",
			content: [{ type: "text", text: "Fixed it." }],
			api: "anthropic-messages",
			provider: "anthropic",
			model: "claude-test",
			usage: { input: 1, output: 2, cacheRead: 0, cacheWrite: 0, totalTokens: 3, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			stopReason: "stop",
			timestamp: 4,
		},
	];
}

function roles(msgs: Message[]): string[] {
	return msgs.map((m) => m.role);
}

function assistantBlocks(msgs: Message[]): string[] {
	const out: string[] = [];
	for (const m of msgs) {
		if (m.role === "assistant") for (const b of m.content) out.push(b.type);
	}
	return out;
}

describe("mode parsing", () => {
	test("canonical aliases", () => {
		expect(canonicalMode("mine")).toBe("user");
		expect(canonicalMode("full")).toBe("all");
		expect(canonicalMode("assistant")).toBe("completion");
		expect(canonicalMode("bogus")).toBeUndefined();
	});

	test("single modes", () => {
		expect(specFor("all")?.roleScope).toBe("full");
		expect(specFor("no-tools")?.keepTools).toBe(false);
		expect(specFor("no-thinking")?.keepThinking).toBe(false);
		expect(specFor("completion")?.roleScope).toBe("completions");
		expect(specFor("user")?.roleScope).toBe("user");
		expect(specFor("smart")?.smart).toBe(true);
	});

	test("combination of pruning modes", () => {
		const s = specFor("no-tools+no-thinking");
		expect(s?.keepTools).toBe(false);
		expect(s?.keepThinking).toBe(false);
		expect(s?.roleScope).toBe("full");
		expect(specFor("no-thinking,no-tools")?.keepTools).toBe(false);
	});

	test("rejects nonsense", () => {
		expect(specFor("no-tools+user")).toBeNull();
		expect(specFor("")).toBeNull();
		expect(specFor("bogus")).toBeNull();
	});
});

describe("filterMessages", () => {
	test("all keeps everything", () => {
		const out = filterMessages(sampleConversation(), buildSpec("all"));
		expect(roles(out)).toEqual(["user", "assistant", "toolResult", "assistant"]);
		expect(assistantBlocks(out)).toContain("thinking");
		expect(assistantBlocks(out)).toContain("toolCall");
	});

	test("no-tools drops toolCall blocks and toolResult messages", () => {
		const out = filterMessages(sampleConversation(), buildSpec("no-tools"));
		expect(roles(out)).toEqual(["user", "assistant", "assistant"]);
		expect(assistantBlocks(out)).not.toContain("toolCall");
		expect(assistantBlocks(out)).toContain("thinking"); // thinking retained
	});

	test("no-thinking drops thinking blocks, keeps tools", () => {
		const out = filterMessages(sampleConversation(), buildSpec("no-thinking"));
		expect(roles(out)).toEqual(["user", "assistant", "toolResult", "assistant"]);
		expect(assistantBlocks(out)).not.toContain("thinking");
		expect(assistantBlocks(out)).toContain("toolCall");
	});

	test("no-tools+no-thinking drops both", () => {
		const s = specFor("no-tools+no-thinking")!;
		const out = filterMessages(sampleConversation(), s);
		expect(roles(out)).toEqual(["user", "assistant", "assistant"]);
		expect(assistantBlocks(out)).not.toContain("toolCall");
		expect(assistantBlocks(out)).not.toContain("thinking");
	});

	test("completion keeps only assistant text", () => {
		const out = filterMessages(sampleConversation(), buildSpec("completion"));
		expect(roles(out)).toEqual(["assistant", "assistant"]);
		expect(assistantBlocks(out)).toEqual(["text", "text"]);
	});

	test("user keeps only user messages", () => {
		const out = filterMessages(sampleConversation(), buildSpec("user"));
		expect(roles(out)).toEqual(["user"]);
	});

	test("drops assistant message that becomes empty after filtering", () => {
		// an assistant message consisting solely of a toolCall, in no-tools mode
		const onlyTool: Message[] = [
			{ role: "user", content: "go", timestamp: 1 },
			{
				role: "assistant",
				content: [{ type: "toolCall", id: "c9", name: "read", arguments: {} }],
				api: "anthropic-messages",
				provider: "anthropic",
				model: "m",
				usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: "toolUse",
				timestamp: 2,
			},
		];
		const out = filterMessages(onlyTool, buildSpec("no-tools"));
		expect(roles(out)).toEqual(["user"]); // empty assistant dropped
	});
});

describe("enforceToolConsistency", () => {
	test("drops a toolResult whose call is absent", () => {
		const msgs: Message[] = [
			{ role: "user", content: "go", timestamp: 1 },
			{
				role: "toolResult",
				toolCallId: "orphan",
				toolName: "read",
				content: [{ type: "text", text: "x" }],
				isError: false,
				timestamp: 2,
			},
		];
		const out = enforceToolConsistency(msgs);
		expect(roles(out)).toEqual(["user"]);
	});

	test("drops a toolCall block whose result is absent", () => {
		const msgs: Message[] = [
			{ role: "user", content: "go", timestamp: 1 },
			{
				role: "assistant",
				content: [
					{ type: "text", text: "hi" },
					{ type: "toolCall", id: "dangling", name: "read", arguments: {} },
				],
				api: "anthropic-messages",
				provider: "anthropic",
				model: "m",
				usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: "toolUse",
				timestamp: 2,
			},
		];
		const out = enforceToolConsistency(msgs);
		const a = out.find((m) => m.role === "assistant") as Extract<Message, { role: "assistant" }>;
		expect(a.content.map((b) => b.type)).toEqual(["text"]);
	});

	test("keeps a matched call/result pair", () => {
		const out = enforceToolConsistency(sampleConversation());
		expect(roles(out)).toEqual(["user", "assistant", "toolResult", "assistant"]);
	});
});

describe("withFraming / provider-safety invariants", () => {
	function assertSafe(msgs: Message[], label: string) {
		expect(msgs.length).toBeGreaterThan(0);
		// first message must be user
		expect(msgs[0].role).toBe("user");
		// no consecutive user or assistant messages (runs of tool results are allowed)
		for (let i = 1; i < msgs.length; i++) {
			const prev = msgs[i - 1];
			const cur = msgs[i];
			expect(prev.role === "user" && cur.role === "user").toBe(false);
			expect(prev.role === "assistant" && cur.role === "assistant").toBe(false);
		}
		// no empty assistant messages
		for (const m of msgs) {
			if (m.role === "assistant") expect(m.content.length).toBeGreaterThan(0);
		}
		// tool pairing integrity
		const callIds = new Set<string>();
		for (const m of msgs) if (m.role === "assistant") for (const b of m.content) if (b.type === "toolCall") callIds.add(b.id);
		for (const m of msgs) if (m.role === "toolResult") expect(callIds.has(m.toolCallId)).toBe(true);
	}

	const transfer = (id: string) =>
		withFraming(mergeConsecutiveAssistants(enforceToolConsistency(filterMessages(sampleConversation(), buildSpec(id)))));

	test("all mode is provider-safe", () => assertSafe(transfer("all"), "all"));
	test("no-tools mode is provider-safe", () => assertSafe(transfer("no-tools"), "no-tools"));
	test("no-thinking mode is provider-safe", () => assertSafe(transfer("no-thinking"), "no-thinking"));
	test("completion mode is provider-safe", () => assertSafe(transfer("completion"), "completion"));
	test("user mode is provider-safe", () => assertSafe(transfer("user"), "user"));
	test("no-tools+no-thinking mode is provider-safe", () =>
		assertSafe(
			withFraming(
				mergeConsecutiveAssistants(enforceToolConsistency(filterMessages(sampleConversation(), specFor("no-tools+no-thinking")!))),
			),
			"no-tools+no-thinking",
		));
	test("mergeConsecutiveUsers combines adjacent users", () => {
		const msgs: Message[] = [
			{ role: "user", content: "a", timestamp: 1 },
			{ role: "user", content: "b", timestamp: 2 },
		];
		const out = mergeConsecutiveUsers(msgs);
		expect(out.length).toBe(1);
		expect(out[0].role).toBe("user");
	});

	test("mergeConsecutiveAssistants folds adjacent assistants, preserving content", () => {
		const mk = (text: string, ts: number): Message => ({
			role: "assistant",
			content: [{ type: "text", text }],
			api: "anthropic-messages",
			provider: "anthropic",
			model: "m",
			usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			stopReason: "stop",
			timestamp: ts,
		});
		const out = mergeConsecutiveAssistants([mk("one", 1), mk("two", 2), { role: "user", content: "u", timestamp: 3 }]);
		expect(out.length).toBe(2);
		const merged = out[0] as Extract<Message, { role: "assistant" }>;
		expect(merged.content).toHaveLength(2);
		expect(merged.content.every((b) => b.type === "text")).toBe(true);
	});

	test("filterMessages drops empty user messages", () => {
		const msgs: Message[] = [
			{ role: "user", content: "", timestamp: 1 },
			{ role: "user", content: [], timestamp: 2 },
			{ role: "user", content: "real", timestamp: 3 },
		];
		const out = filterMessages(msgs, buildSpec("user"));
		expect(out.length).toBe(1);
		expect((out[0] as Extract<Message, { role: "user" }>).content).toBe("real");
	});
});