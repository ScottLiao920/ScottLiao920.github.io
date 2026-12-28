---
date: 2026-12-28
title: "Why Qwen Said It Would Check the Inventory and Then Stopped"
permalink: /posts/qwen-codex-turn-boundaries/
excerpt: "A gateway split one assistant turn into two. On 40 ALFWorld tasks, merging them took Qwen3.5-4B from 0 solves to 23. I tried the reverse experiment, too."
tags:
  - LLM agents
  - Agent harnesses
  - Qwen
  - Polar
---

Qwen was looking for a pencil. It called `act({"action":"look"})`, got an observation back, and said it would check its inventory.

Then Codex exited.

The inventory check never happened. The environment was still waiting for an action. When I went back through the trace, the interesting part was one request earlier. Qwen had produced some text and a tool call together. By the time it saw its own words again, the gateway had turned them into two separate assistant turns.

## Why I was looking at Codex

One row in the [Polar paper](https://arxiv.org/abs/2605.24220) had caught my eye. Before harness-specific RL, Qwen3.5-4B solved **3.8%** of SWE-bench Verified tasks in Codex. The same model scored 29.8% in Claude Code, 34.6% in Qwen Code, and 34.2% in pi.

I wanted to know where that gap might come from. A smaller environment gave me a useful debugging signal. In ALFWorld, I could tell when the agent thought it was finished and when the environment actually marked the task as done. With Codex, those two events kept coming apart.

## One generation, two messages

Codex uses the Responses API. A single generation can produce several output items, including a `message` for the text and a `function_call` for each tool invocation. The gateway has to translate those items back into chat messages for the next request.

Here's a simplified example. Suppose the model says “Let me check” and calls a tool in the same turn. The next prompt should contain one assistant message with both fields populated.

```python
# One assistant turn, as generated
[
    {"role": "assistant", "content": "Let me check.", "tool_calls": [call]},
    {"role": "tool", "content": observation},
]
```

In the [Responses converter I inspected](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/blob/45feeffe9aa9e40a3d26b8addfcb22b3eb05d0d5/src/polar/gateway/transform/openai_responses.py#L575), the gateway appended the text immediately. It buffered the tool calls and emitted them later in a new assistant message.

```python
# The same turn, as replayed
[
    {"role": "assistant", "content": "Let me check."},
    {"role": "assistant", "content": None, "tool_calls": [call]},
    {"role": "tool", "content": observation},
]
```

Every word survived. So did the tool call. What changed was where Qwen's chat template placed the end of the assistant turn.

My working hypothesis was that the extra boundary gave Qwen an example of ending a turn immediately after announcing an intention. On the next turn, it could follow that example. And a text-only reply was enough for Codex to end the episode.

## Could I make the other agents fail the same way?

I first tested this in an independent gateway with the same conversion pattern. I used Qwen3.5-4B on the same 40 ALFWorld tasks, holding the weights, vLLM flags, and task instruction fixed. Each condition got one run per task.

All 40 Codex episodes ended with a text-only reply. An unchanged rerun solved one task. Then I changed only the messages sent to the model, merging the split pair on the Codex path. **It solved 23 of 40.**

The experiment I found most convincing went in the other direction. Claude Code and pi already kept the text and tool calls together. What would happen if I deliberately split them?

| Harness | Original | Change to replay | Tasks solved after change |
| --- | ---: | --- | ---: |
| Codex | 0/40 | Merge | 23/40 |
| Claude Code | 22/40 | Split | 0/40 |
| pi | 21/40 | Split | 0/40 |

I also counted individual model turns. When the history contained a text-only assistant message, the model stopped on **40 of 55** turns. Without one, it stopped on **0 of 90**. Those turns came from shared episodes, so I put more weight on the intervention than on the counts. The counts helped me decide where to look in the traces.

## Checking the fix in Polar

When I [filed the issue](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/issues/59), I had read Polar's code and run the experiment in my own gateway. I still needed to check whether the same failure occurred with the official Codex CLI and Polar's own converter.

A reviewer on [PR #60](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/pull/60) asked a useful question. What if Codex sent an *empty* assistant text item before the function call? My patch only merged nonempty text with a following tool-call-only message.

I could reproduce that edge case with synthetic inputs. In the [native gateway pilot](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/pull/60#issuecomment-6513812629), neither condition contained an empty assistant text item. The pencil episode came from this run. The model had produced real text alongside a real tool call, with no history injected.

I fixed ten ALFWorld tasks in advance, alternated which version ran first, and kept every outcome.

| Metric | Original converter | Patched converter |
| --- | ---: | ---: |
| Tasks solved | 0/10 | 4/10 |
| Episodes ending before the environment was done | 10/10 | 1/10 |
| Requests containing the split pair | 10 | 0 |

With the original converter, **every episode ended after one environment action**. With the patch, three episodes hit the action limit, two ran out of context, and one still stopped early. The other four succeeded.

That breakdown matters to me. If I had looked only at the score, I would have missed what changed in five of the six remaining failures. The agent kept working long enough to run into a different problem.

I used Codex CLI 0.115.0, Qwen3.5-4B with thinking disabled and temperature zero, and Polar's native gateway. I had tried CLI 0.125.0 first. It sent MCP tools as namespace definitions that both versions of the converter dropped, so I couldn't use it to isolate this bug.

[The patch](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/pull/60/files) was merged on November 13, 2026. It leaves consecutive text-only replies separate. The explicit empty-text case remains outside the scope of that fix.

## What I'd check before training

I still don't know how much of Polar's 3.8% on SWE-bench Verified this explains. I ran ALFWorld, and the native pilot covered ten tasks. To answer the original question, I'd rerun the untrained checkpoint on SWE-bench Verified with the converter as the only change.

In the meantime, there's a test I'd add to any agent gateway. Take a generation that contains both text and a tool call. Send it through the full history conversion path. Then render the next prompt with the model's actual chat template and check where the assistant turn ends.

In the pencil trace, a test that checked only the tool name, arguments, and observation would have passed. The bug was in what the model saw between “I'll do it” and doing it.
