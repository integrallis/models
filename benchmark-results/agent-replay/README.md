# Agent-session replay corpus

This directory holds the format and provenance rules for agent sessions replayed by
`models-bench replay-session` (#475). It contains **no sessions**. No recorded session exists yet;
recording real agent clients against a local model is a separate step that has not been done.
Nothing synthetic may be placed here or anywhere else labelled as recorded.

A recorded corpus goes in its own dated directory, `benchmark-results/<date>-agent-replay/`, with
the session files and a README giving the provenance below for every file.

## Session file format: `models-bench-session/v1`

One JSON object per session (`SessionRecording` in `models-bench`). Unknown fields are refused.

```json
{
  "format": "models-bench-session/v1",
  "provenance": {
    "kind": "recorded",
    "client": "<agent client name>",
    "clientVersion": "<its version>",
    "task": "<what the client was asked to do>",
    "model": "<model the client drove>",
    "modelSha256": "<sha256 of those model bytes>",
    "chatTemplate": "<template id that rendered the prompts>",
    "recordedAt": "<ISO-8601>",
    "recorder": "<the shim that captured the prompts, and its version>",
    "notes": "<anything a reader needs to judge the session>"
  },
  "turns": [
    {
      "prompt": [
        {"kind": "control", "text": "<|im_start|>system\n"},
        {"kind": "text", "text": "You are ..."},
        {"kind": "control", "text": "<|im_end|>\n<|im_start|>assistant\n"}
      ],
      "maxTokens": 256,
      "recordedOutput": "<what the model produced>",
      "recordedPromptTokens": 2104,
      "recordedCompletionTokens": 87
    }
  ]
}
```

- `prompt` is the exact prompt the model received, as `ModelPrompt` segments: `control` for
  template text whose special tokens are recognised, `text` for ordinary input (messages, tool
  output). Store the rendered prompt, not the chat messages: rendering decides the token prefix one
  turn shares with the next, which is what the replay measures.
- `maxTokens` is optional. The replay uses `--max-tokens` if given, else `maxTokens`, else
  `recordedCompletionTokens`.
- `recordedOutput` and the recorded token counts are evidence of what happened when the session was
  recorded. The replay plays the recorded prompts; it does not feed back the outputs it generates.
- `kind: "recorded"` requires `client`, `clientVersion`, `task`, `model` and `recorder`.
  `kind: "synthetic"` requires a `generator` object with every parameter used, and must never be
  presented as recorded.

## Provenance requirements for a recorded corpus

1. Real sessions from a real agent client driving a local model through the Models adapters, captured
   by a recording shim that writes the rendered prompt segments the backend received.
2. The client, its version, the task, the model and its digest, the chat template, the recorder and
   the date, for every session.
3. Nothing edited after recording. If a session must be redacted, say so in `notes` and in the
   corpus README, with what was removed.
4. The corpus README states how many sessions there are, how they were chosen, and what they cannot
   represent.

## Synthetic workload

`models-bench synthesize-session` writes a growing conversation (by default 2,048 to 32,768 prompt
tokens over 8 turns, sized in the named model's tokens). Its provenance is `synthetic` with the
generator's parameters, and the replay report sets `"synthetic": true`. It fixes prompt lengths and
shared prefixes only; it is filler text, not an agent session.
