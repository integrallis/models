# Muse Glimmer 1.5 chat envelope (#573)

`ChatTemplate.MUSE_GLIMMER` (`muse-glimmer`) and `MUSE_GLIMMER_ANSWER` (`muse-glimmer-answer`)
reproduce the publisher's template. `chat_template.jinja` here is a byte-for-byte copy of
`meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (Apache-2.0,
sha256 `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`), identical to the
`tokenizer.chat_template` of `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` @ `916bf4e6737f`.

## Choices made

The prompt is the template's own rendering with its defaults (`reasoning_effort` xhigh, cutoff
2026-02-28, no tools), with two fixed inputs:

- `current_date` is None. The template then omits the "Current date" line. The publisher's
  runtime, llama-server, fills it from `strftime_now`, so a llama-server prompt carries one more
  line than ours. The date is left out so a prompt does not change with the calendar day.
- The template's leading `bos_token` is left to the tokenizer, because the GGUF declares
  `add_bos_token`. llama.cpp `common/chat.cpp` (627e27c65) strips it the same way, so the prompt
  carries exactly one BOS.

`muse-glimmer` ends with `<|start|>assistant`, the template's generation prompt. The model reasons
in a `to=self` message, then writes `to=user`. `muse-glimmer-answer` appends
` to=user<|message|>`, the header the template renders for an answer-only assistant message, so
the model answers without reasoning. That prefill is the fixed-budget fix the campaign runbook
records for Gemma 4.

## Reasoning and stopping

These rules follow the reference parser, llama.cpp `common/parsers/muse.cpp` at 627e27c65, for
the no-tools case:

- A turn is messages `<|start|>assistant to=R<|message|>BODY<|eom|>`, ended by `<|eot|>`.
- `self` messages are private reasoning. `commentary`, `user` and an unaddressed final message are
  visible.
- `ChatTemplate.visibleText` and `visibleTokens`, the streaming form, return only the visible
  bodies. The framework adapters use them.
- Generation stops on `<|eot|>` (id 200008, in the tokenizer's end-of-generation set) and never on
  `<|eom|>` (200007). Stopping on `<|eom|>` would end every reasoning turn before its answer.

Tools (ATEM `<atem:function_calls>`), tool results and media are refused: none of them has
evidence behind it here.

## Evidence

- `models-runtime` `MuseGlimmerChatTemplateTest` compares our rendering with the publisher
  template. `render_publisher_template.py` renders the template with Jinja2 3.1.4 into
  `models-runtime/src/test/resources/chat/muse-glimmer/`. The test requires string equality for
  six conversations: single turn, system, multi-turn, a system message setting reasoning effort,
  escaped control text, and a system message mid-conversation.
- A token-level check on the real vocabulary was run once and not committed, because it needs the
  13 MB GGUF header. It encoded `ChatTemplate.MUSE_GLIMMER.render(...)` with Models' tokenizer and
  the Jinja text with `encodeControl`, as llama-server parses specials. Output, 2026-12-31:

```
PROBE single-user equal=true ours=148 theirs=148 first=200000 eotStops=true eomEog=false
PROBE system-and-user equal=true ours=155 theirs=155 first=200000 eotStops=true eomEog=false
PROBE multi-turn equal=true ours=168 theirs=168 first=200000 eotStops=true eomEog=false
PROBE system-sets-reasoning-effort equal=true ours=148 theirs=148 first=200000 eotStops=true eomEog=false
PROBE escapes-control-text equal=true ours=166 theirs=166 first=200000 eotStops=true eomEog=false
PROBE mid-conversation-system equal=true ours=167 theirs=167 first=200000 eotStops=true eomEog=false
```
