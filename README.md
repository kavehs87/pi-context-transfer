# pi-context-transfer

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Pi extension](https://img.shields.io/badge/Pi-extension-6366F1)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)

> Export a [Pi](https://pi.dev) session's conversation into a **fresh session** — with selective pruning — so another model or agent can continue with its context.

`/transfer` reads the active branch of your current session, filters it exactly the
way you ask, and seeds a new, linked session (`parentSession`) with it. No lossy
compaction, no starting from scratch — and your original session is never modified.

## Why

- **Handoffs without amnesia.** Move a half-finished task to a clean context window
  without re-explaining everything or losing the thread.
- **Prune to fit.** Drop the parts that weigh the transcript down — tool noise,
  reasoning traces — while keeping what the next agent actually needs.
- **Cross-model continuity.** Hand work between different models/providers; the
  transfer stays valid no matter who picks it up.
- **No surprises.** The source session is read-only. Only `smart` spends a model
  call; every other mode is pure local filtering.

## Install

From GitHub:

```bash
pi install git:github.com/kavehs87/pi-context-transfer
```

Or from a local checkout:

```bash
pi install /path/to/pi-context-transfer
# try it once without installing:
pi -e /path/to/pi-context-transfer
```

Then restart Pi (or `/reload`).

## Usage

```
/transfer                  open an interactive mode picker
/transfer <mode> [goal]    transfer using <mode>, optionally sending <goal>
```

Pass a `goal` and it is sent to the new session immediately. Omit it and the new
session opens with a draft kickoff in the editor for you to review.

### Modes

| Mode | What is transferred |
|---|---|
| `all` | Everything — user/assistant messages, tool calls + results, thinking blocks, images |
| `no-tools` | Everything except tool calls and tool results |
| `no-thinking` | Everything except thinking / reasoning blocks |
| `completion` | Only the assistant's text completions |
| `user` | Only your (user) messages |
| `smart` | An LLM-distilled **minimal briefing** of what the session was about |

The two pruning modes combine:

```
/transfer no-tools+no-thinking continue the refactor
```

Handy aliases: `full`→`all`, `mine`/`users`→`user`, `assistant`/`text`→`completion`,
`minimal`/`briefing`→`smart` (plus `notools` / `no_thinking` spellings).

### Examples

```
/transfer all                          # full transcript into a new session
/transfer no-tools                     # drop tool noise, keep the reasoning
/transfer user                         # just what I asked for
/transfer completion                   # only what the model said
/transfer smart pick up the auth work  # distilled briefing + auto-send the goal
```

## How it works

1. **Reads the active branch** via `sessionManager.buildSessionProjection()` —
   compaction- and context-edit-aware, so you transfer what the agent actually saw,
   not dead branches.
2. **Normalises** every entry to provider messages with `convertToLlm` (handles
   compaction/branch summaries, custom messages, and `!`-bash results).
3. **Filters** at the content-block level (`text` / `thinking` / `toolCall` /
   `toolResult` / `image`) according to the mode.
4. **Sanitises for provider safety** — drops empty messages, keeps tool-call/result
   pairing intact, merges adjacent same-role turns (two user messages, or two
   assistant messages left adjacent after tool results are pruned), and prepends a
   short provenance note so the receiving agent knows the history is imported. The
   result is a strictly alternating, valid transcript.
5. **Creates the new session** linked by `parentSession`, appends the messages in
   `newSession({ setup })`, then sends the goal or leaves a draft.

### `smart` mode

`smart` sends the conversation (minus thinking blocks) to your current model with a
distillation prompt and seeds the new session with a compact briefing:

**Goal · Key decisions · Current state · Files · Next steps**

It gives a fresh agent the smallest amount of context needed to understand and
continue the work. It requires a model to be selected and makes one model call.

## Notes & caveats

- **The original session is untouched.** A transfer creates a new session; the
  source stays exactly as it was.
- **Cross-provider transfers.** When the receiving model differs from the one that
  produced a turn, Pi automatically drops that turn's thinking blocks and strips
  provider-specific signatures, so `all` transfers safely across providers — the
  thinking simply won't carry over. Use `no-thinking` to drop it deliberately, or
  `smart` for a model-agnostic briefing.
- **Compacted sessions.** If the source session was compacted, the compaction
  summary is included in place of the summarized-away history.
- **Cost.** Only `smart` makes a model call. The other modes are pure local
  filtering — no tokens are spent on the transfer itself.

## Development

```bash
# type-check (needs the host Pi packages resolvable — see note below)
npx tsc --noEmit -p tsconfig.json

# run the test suite
bun test
```

`node_modules/` holds **dev-only symlinks** to the globally installed
`@earendil-works/*` packages so `tsc` and `bun test` can resolve the host types.
Pi supplies these packages at runtime, so the symlinks are not needed to run the
extension and are git-ignored.

## License

[MIT](LICENSE)