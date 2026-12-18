import { describe, expect, test } from "bun:test";
import type { Message } from "@earendil-works/pi-ai";
import { SessionManager } from "@earendil-works/pi-coding-agent";
import {
	enforceToolConsistency,
	filterMessages,
	mergeConsecutiveAssistants,
	withFraming,
} from "../extensions/transfer.ts";

function assistant(text: string, extra: any[] = []): any {
	return {
		role: "assistant",
		content: [{ type: "text", text }, ...extra],
		api: "anthropic-messages",
		provider: "anthropic",
		model: "claude-test",
		usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
		stopReason: "stop",
		timestamp: Date.now(),
	};
}

function sample(): Message[] {
	return [
		{ role: "user", content: "fix the login bug", timestamp: 1 },
		assistant("Looking into it.", [{ type: "thinking", thinking: "inspect auth" }, { type: "toolCall", id: "c1", name: "read", arguments: { path: "auth.ts" } }]),
		{ role: "toolResult", toolCallId: "c1", toolName: "read", content: [{ type: "text", text: "auth code" }], isError: false, timestamp: 3 },
		assistant("Fixed the null check.", []),
		{ role: "user", content: "thanks", timestamp: 5 },
	];
}

/** Seed a fresh SessionManager with the transferred messages and rebuild context. */
function seedAndRebuild(messages: Message[]) {
	const sm = SessionManager.inMemory();
	for (const m of messages) sm.appendMessage(m as any);
	return sm.buildSessionContext();
}

function roleList(msgs: { role: string }[]): string[] {
	return msgs.map((m) => m.role);
}

/** The full transfer pipeline used by the /transfer command. */
function pipeline(messages: Message[], spec: Parameters<typeof filterMessages>[1]): Message[] {
	return withFraming(mergeConsecutiveAssistants(enforceToolConsistency(filterMessages(messages, spec))));
}

describe("integration: seed a SessionManager with transferred messages", () => {
	test("all mode round-trips through appendMessage + buildSessionContext", () => {
		const context = seedAndRebuild(pipeline(sample(), { keepTools: true, keepThinking: true, roleScope: "full", smart: false, id: "all" }));

		// The framing note merges with the first user message; roles should be user, assistant, toolResult, assistant, user
		expect(roleList(context.messages)).toEqual(["user", "assistant", "toolResult", "assistant", "user"]);
		// thinking + toolCall survived in all mode
		const a1 = context.messages[1] as any;
		const types = a1.content.map((b: any) => b.type);
		expect(types).toContain("thinking");
		expect(types).toContain("toolCall");
	});

	test("no-tools mode seeds a tool-free, alternating transcript", () => {
		const spec = { keepTools: false, keepThinking: true, roleScope: "full" as const, smart: false, id: "no-tools" };
		const context = seedAndRebuild(pipeline(sample(), spec));
		// the two assistant turns become adjacent once tool results are pruned, then merge into one
		expect(roleList(context.messages)).toEqual(["user", "assistant", "user"]);
		for (const m of context.messages) {
			if (m.role === "assistant") {
				for (const b of (m as any).content) expect(b.type).not.toBe("toolCall");
			}
			expect(m.role).not.toBe("toolResult");
		}
	});

	test("completion mode seeds assistant text only (plus leading note)", () => {
		const spec = { keepTools: false, keepThinking: false, roleScope: "completions" as const, smart: false, id: "completion" };
		const context = seedAndRebuild(pipeline(sample(), spec));
		// first is the user note, then the merged assistant text
		expect(context.messages[0].role).toBe("user");
		const rest = context.messages.slice(1);
		expect(roleList(rest)).toEqual(["assistant"]);
		for (const m of rest) {
			expect((m as any).content.every((b: any) => b.type === "text")).toBe(true);
		}
	});

	test("user mode seeds only user messages", () => {
		const spec = { keepTools: false, keepThinking: false, roleScope: "user" as const, smart: false, id: "user" };
		const context = seedAndRebuild(pipeline(sample(), spec));
		expect(roleList(context.messages)).toEqual(["user"]); // note merged with the two user messages
		const text = (context.messages[0] as any).content.map((b: any) => b.text).join(" ");
		expect(text).toContain("fix the login bug");
		expect(text).toContain("thanks");
	});

	test("first seeded message is always user (provider-safe)", () => {
		for (const id of ["all", "no-tools", "no-thinking", "completion", "user"]) {
			const spec = {
				keepTools: id !== "no-tools",
				keepThinking: id !== "no-thinking" && id !== "completion" && id !== "user",
				roleScope: (id === "completion" ? "completions" : id === "user" ? "user" : "full") as any,
				smart: false,
				id,
			};
			const context = seedAndRebuild(pipeline(sample(), spec));
			expect(context.messages[0].role).toBe("user");
		}
	});
});