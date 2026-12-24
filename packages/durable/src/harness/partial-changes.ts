// What a streamed answer changed in its partial message between two partial commits, so a commit costs the new text.

import { appendText, type Draft } from "@earendil-works/chord/delta";
import { copyJson, type JsonRepresentation, type JsonValue } from "@earendil-works/chord/json";
import type { AssistantMessage, AssistantMessageEvent, ToolCall } from "@earendil-works/pi-ai";
import { type JsonChange, StreamingJsonParser } from "@earendil-works/pi-ai/utils/streaming-json";
import { type AssignPlan, assignJson } from "./json.ts";
import type { LiveState } from "./live.ts";

type JsonContainer = Record<string, JsonValue> | JsonValue[];

/** A partial message as `pi.live.generation.message` holds it. */
export type PartialMessage = JsonRepresentation<AssistantMessage>;

/** Committed arguments of a streamed tool call. */
type Arguments = JsonRepresentation<ToolCall>["arguments"];

type TrackedToolCallCommit = {
	readonly changes: readonly JsonChange[];
	readonly rawArguments: unknown;
	readonly wasCommitted: boolean;
};

type CommittedArgumentsUpdate = {
	readonly previous: unknown;
	readonly current: unknown;
};

/** What one partial commit writes to `generation.message`; from `PartialChanges.take()`. */
export type PartialCommit = {
	/** Copy of the partial message, with tracked or already-committed tool-call arguments left empty. */
	readonly message: PartialMessage;
	/** The plan `assignJson()` writes the message with: text appends, and the arguments it leaves to `changes`. */
	readonly plan: AssignPlan;
	/** Each tracked tool call by content index: its argument changes since the last commit, raw arguments, and prior state. */
	readonly toolCalls: ReadonlyMap<number, TrackedToolCallCommit>;
	/** Finished tool calls whose arguments reference matched the last committed one, kept raw for reset fallback. */
	readonly finishedToolCalls: ReadonlyMap<number, unknown>;
	/** Finished tool calls whose arguments were freshly copied in this commit, with their prior committed reference. */
	readonly newlyCommitted: ReadonlyMap<number, CommittedArgumentsUpdate>;
};

/** What a tracked tool call changed since the last commit, and whether any commit took its changes yet. */
type ToolCallState = { readonly parser: StreamingJsonParser; changes: JsonChange[]; committed: boolean };

/**
 * Collects, from a response's events, what changed in its partial message since the last commit, so the commit appends
 * new text instead of reassigning growing strings. Reassigning makes Chord compare the old and new string, which costs
 * O(length) per commit.
 *
 * - Text and thinking: the `text_delta` and `thinking_delta` events. The commit appends them where the committed string
 *   plus the deltas has the new string's length, and compares otherwise. A block's `*_end` event drops them, because
 *   providers may replace the text when a block ends.
 * - Tool-call arguments: a `StreamingJsonParser` per call, fed with the raw argument text of each `toolcall_delta`,
 *   reports what each piece changed. `take()` skips copying tracked arguments (and already-committed finished arguments
 *   whose object reference is unchanged), keeping only a raw reference for the rare reset fallback. The commit applies
 *   the incremental changes in order and leaves those arguments out of `assignJson()`. `toolcall_end` ends tracking;
 *   the next commit assigns the final arguments once and records their reference.
 */
export class PartialChanges {
	#text = new Map<number, { readonly field: "text" | "thinking"; text: string }>();
	readonly #toolCalls = new Map<number, ToolCallState>();
	readonly #committedArguments = new Map<number, unknown>();

	/** Record what `event` changed. */
	observe(event: AssistantMessageEvent): void {
		switch (event.type) {
			case "text_delta":
			case "thinking_delta": {
				const field = event.type === "text_delta" ? "text" : "thinking";
				const pending = this.#text.get(event.contentIndex);
				if (pending?.field === field) pending.text += event.delta;
				else this.#text.set(event.contentIndex, { field, text: event.delta });
				return;
			}
			case "toolcall_start":
				this.#committedArguments.delete(event.contentIndex);
				this.#toolCalls.set(event.contentIndex, {
					parser: new StreamingJsonParser(),
					changes: [],
					committed: false,
				});
				return;
			case "toolcall_delta": {
				const call = this.#toolCalls.get(event.contentIndex);
				if (call === undefined) return;
				for (const change of call.parser.append(event.delta)) {
					// Arguments are an object: any other root shows as no arguments, so the snapshot is committed instead.
					if (change.path.length === 0 && !isRecord(change.kind === "set" ? value(change) : null)) {
						this.#toolCalls.delete(event.contentIndex);
						return;
					}
					call.changes.push(change);
				}
				return;
			}
			case "text_end":
			case "thinking_end":
				this.#text.delete(event.contentIndex);
				return;
			case "toolcall_end":
				this.#toolCalls.delete(event.contentIndex);
				return;
		}
	}

	/**
	 * Copy `partial` synchronously and take what changed since the last call, skipping deep copies of tracked tool-call
	 * arguments and already-committed finished tool-call arguments. Call `restore()` if the commit fails.
	 */
	take(partial: AssistantMessage): PartialCommit {
		const blocks = new Map<string | number, AssignPlan>();
		for (const [index, { field, text }] of this.#text) {
			blocks.set(index, { kind: "fields", fields: new Map([[field, { kind: "append", text }]]) });
		}
		this.#text = new Map();

		const toolCalls = new Map<number, TrackedToolCallCommit>();
		const finishedToolCalls = new Map<number, unknown>();
		const newlyCommitted = new Map<number, CommittedArgumentsUpdate>();

		const { content, ...rest } = partial;
		// `copyJson()` returns untyped JSON; a copy of a message is that message's JSON representation.
		const message = copyJson(rest, { omitUndefinedProperties: true }) as PartialMessage;
		const copiedContent: PartialMessage["content"] = [];

		for (let index = 0; index < content.length; index++) {
			const block = content[index]!;
			if (block.type === "toolCall") {
				const call = this.#toolCalls.get(index);
				if (call !== undefined) {
					const { arguments: rawArguments, ...blockRest } = block;
					const copied = copyJson(blockRest, { omitUndefinedProperties: true }) as JsonRepresentation<ToolCall>;
					copied.arguments = {};
					copiedContent.push(copied);
					toolCalls.set(index, { changes: call.changes, rawArguments, wasCommitted: call.committed });
					blocks.set(index, { kind: "fields", fields: new Map([["arguments", { kind: "keep" }]]) });
					call.changes = [];
					continue;
				}
				const committedRef = this.#committedArguments.get(index);
				if (committedRef !== undefined && committedRef === block.arguments) {
					const { arguments: rawArguments, ...blockRest } = block;
					const copied = copyJson(blockRest, { omitUndefinedProperties: true }) as JsonRepresentation<ToolCall>;
					copied.arguments = {};
					copiedContent.push(copied);
					finishedToolCalls.set(index, rawArguments);
					blocks.set(index, { kind: "fields", fields: new Map([["arguments", { kind: "keep" }]]) });
					continue;
				}
				newlyCommitted.set(index, { previous: committedRef, current: block.arguments });
			}
			copiedContent.push(copyJson(block, { omitUndefinedProperties: true }) as PartialMessage["content"][number]);
		}
		message.content = copiedContent;

		return {
			message,
			plan: { kind: "fields", fields: new Map([["content", { kind: "fields", fields: blocks }]]) },
			toolCalls,
			finishedToolCalls,
			newlyCommitted,
		};
	}

	/**
	 * Write `commit.message` with what `commit` took into `generation.message`: the message leaf by leaf with the plan,
	 * then the argument changes. A tracked call whose block is new here gets its arguments from its changes, which then
	 * start at its first piece; when the committed message lost a call whose changes were already committed (another
	 * writer reset it), the call falls back to lazily copying its raw arguments from now on.
	 */
	commit(generation: Draft<NonNullable<LiveState["generation"]>>, commit: PartialCommit): void {
		const { message } = commit;
		const committedBlocks = generation.message?.content.length ?? 0;
		const apply: [number, readonly JsonChange[]][] = [];
		for (const [index, { changes, rawArguments }] of commit.toolCalls) {
			const call = this.#toolCalls.get(index);
			if (call === undefined) continue;
			const block = message.content[index];
			if (index >= committedBlocks && call.committed && block?.type === "toolCall") {
				// The earlier changes are not in the committed message: copy the raw arguments and stop tracking the call.
				this.#toolCalls.delete(index);
				block.arguments = copyJson(rawArguments, { omitUndefinedProperties: true }) as Arguments;
				continue;
			}
			call.committed = true;
			apply.push([index, changes]);
		}
		for (const [index, rawArguments] of commit.finishedToolCalls) {
			const block = message.content[index];
			if (index >= committedBlocks && block?.type === "toolCall") {
				// Another writer reset the committed message: materialize the finished arguments and re-push the block.
				block.arguments = copyJson(rawArguments, { omitUndefinedProperties: true }) as Arguments;
			}
		}
		for (const [index, { current }] of commit.newlyCommitted) {
			this.#committedArguments.set(index, current);
		}
		assignJson(generation, "message", message, commit.plan);
		const content = generation.message?.content ?? [];
		for (const [index, changes] of apply) {
			const block = content[index];
			if (block?.type !== "toolCall") continue;
			for (const change of changes) applyChange(block, change);
		}
	}

	/** Put back what a failed commit took, so the next commit applies it first. */
	restore(commit: PartialCommit): void {
		for (const [index, { changes, wasCommitted }] of commit.toolCalls) {
			const call = this.#toolCalls.get(index);
			if (call !== undefined) {
				call.changes = [...changes, ...call.changes];
				call.committed = wasCommitted;
			}
		}
		for (const [index, { previous }] of commit.newlyCommitted) {
			if (previous === undefined) this.#committedArguments.delete(index);
			else this.#committedArguments.set(index, previous);
		}
	}
}

/** Apply one argument change to the committed arguments of `block`. */
function applyChange(block: Draft<JsonRepresentation<ToolCall>>, change: JsonChange): void {
	const key = change.path.at(-1);
	if (key === undefined) {
		// Only an object root is tracked (`observe()` drops any other), and only `set` starts it.
		const root = change.kind === "set" ? value(change) : undefined;
		if (isRecord(root)) block.arguments = root;
		return;
	}
	// The path follows the parsed argument text, not a type: each segment names a container `observe()` saw set.
	let parent = block.arguments as Draft<JsonContainer>;
	for (const segment of change.path.slice(0, -1)) {
		parent = (parent as Record<string | number, Draft<JsonContainer>>)[segment]!;
	}
	const slots = parent as Record<string | number, JsonValue>;
	if (change.kind === "set") slots[key] = value(change);
	// appendText() takes object members; a string in an array is reassigned, which compares it whole.
	else if (Array.isArray(parent)) slots[key] = `${slots[key] as string}${change.text}`;
	else appendText(parent as Draft<Record<string, string>>, String(key), change.text);
}

/** The value a `set` change reports: JSON data, which pi-ai types with read-only arrays. */
function value(change: Extract<JsonChange, { kind: "set" }>): JsonValue {
	return change.value as JsonValue;
}

function isRecord(value: JsonValue | undefined): value is Record<string, JsonValue> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}
