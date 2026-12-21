"""Writes barz's long test conversation for Gemma 4: an agent answering questions about barz
over fifteen turns, with tools whose results are barz's own documents and sources as they
stood at one commit, some 26,000 tokens in all. The reference's distributions over it are
computed in Nix (gemma4-long-reference.nix); this only assembles the conversation, which
is committed (crates/barz-gen/testdata/gemma4-long-conversation.json), so it is run by hand:

    python3 nix/testdata/gemma4_long_conversation.py > crates/barz-gen/testdata/gemma4-long-conversation.json

from the repository's root, which has the commit. The model's own turns (its calls and its
answers) are written here; what the user says, and what the tools return, are its inputs.
"""

import json
import re
import subprocess
import sys

COMMIT = "fc59a59"


def show(path):
    return subprocess.run(
        ["git", "show", f"{COMMIT}:{path}"], check=True, capture_output=True, text=True
    ).stdout


def section(path, heading):
    """The section of a Markdown file under `heading`, to the next heading of its level."""
    text = show(path)
    level = len(heading) - len(heading.lstrip("#"))
    start = text.index(heading + "\n")
    rest = text[start + len(heading) + 1 :]
    stop = re.search(rf"^#{{1,{level}}} ", rest, re.M)
    return heading + "\n" + (rest[: stop.start()] if stop else rest)


def search(path, pattern):
    """Each paragraph of `path` that matches `pattern`, with its line number."""
    lines = show(path).splitlines()
    out = []
    for n, line in enumerate(lines, 1):
        if re.search(pattern, line, re.I):
            first = n
            while first > 1 and lines[first - 2].strip() and not lines[first - 2].startswith("- **"):
                first -= 1
            if lines[first - 2].startswith("- **") and first > 1:
                first -= 1
            last = n
            while last < len(lines) and lines[last].strip() and not lines[last].startswith("- **"):
                last += 1
            out.append(f"{path}:{first}\n" + "\n".join(lines[first - 1 : last]))
    seen, unique = set(), []
    for hit in out:
        if hit not in seen:
            seen.add(hit)
            unique.append(hit)
    return "\n\n".join(unique)


# Two checks' output as nextest printed it on 2026-12-20, cut to their tables.
MLX_CHECK = """\
       START [         ] (1/5) barz-gen::gemma4_mlx next_token_distributions_at_4_bits_on_the_gpu_are_near_the_references
text                         tokens  top-1  KL mean   KL max     at ppl ratio      ppl  ref ppl
chat                            347  0.754   0.5234    6.093    135    0.8318    47.26    56.81
prose                           333  0.633   0.7337    6.896     93    1.1133    91.76    82.42
rust                            434  0.898   0.3002   11.566     69    0.8508     5.32     6.25
french                          328  0.749   0.7483   17.571    211    1.5232    31.35    20.58
japanese                        225  0.723   0.6348    7.906     87    1.1546    27.16    23.52
arithmetic                      441  0.873   0.2657    8.924     16    1.0581     5.19     4.91
long                            982  0.663   0.8025   10.997    710    1.4243    76.55    53.75
long (prefilled, last 64)       982  0.594   0.9097    9.736    978    1.7967    72.86    40.55
prefilled at 4 cuts a text       28  0.679   0.6158    3.512    261    0.8773    66.29    75.56
all decoded                    3090  0.746   0.5987   17.571    211    1.1548    29.22    25.30

prefilled against decoded, at the cuts (KL over the whole vocabulary)
text         cuts                    top-1    KL mean     KL max
chat         [69, 138, 207, 276]     1.000   0.003996   0.015282
prose        [66, 132, 199, 265]     1.000   0.008215   0.030504
rust         [86, 173, 259, 346]     1.000   0.000542   0.002132
french       [65, 130, 196, 261]     1.000   0.006248   0.022369
japanese     [44, 89, 134, 179]      1.000   0.001182   0.002299
arithmetic   [88, 176, 264, 352]     1.000   0.001653   0.006282
long         [196, 392, 588, 784]    1.000   0.000576   0.001364
all          []                      1.000   0.003202   0.030504
        PASS [  41.204s] (1/5) barz-gen::gemma4_mlx next_token_distributions_at_4_bits_on_the_gpu_are_near_the_references
       START [         ] (2/5) barz-gen::gemma4_mlx next_token_distributions_at_4_bits_trained_for_them_on_the_gpu_are_their_references
prefilled at 4 cuts a text       28  0.929   0.0011    0.013    588    0.9927    12.26    12.35
all decoded                    3090  0.986   0.0007    0.050    437    1.0007     8.48     8.47
        PASS [  47.457s] (2/5) barz-gen::gemma4_mlx next_token_distributions_at_4_bits_trained_for_them_on_the_gpu_are_their_references
     Summary [ 231.402s] 5 tests run: 5 passed, 2 skipped
"""

REFERENCE_CHECK = """\
       START [         ] (1/1) barz-gen::gemma4_reference next_token_distributions_match_the_reference
text                         tokens  top-1  KL mean   KL max     at ppl ratio      ppl  ref ppl
chat                            347  0.749   0.5666   10.081      9    1.0538    59.87    56.81
prose                           333  0.648   0.7944    8.520    300    0.9596    79.09    82.42
rust                            434  0.898   0.3153   12.003    372    0.7714     4.82     6.25
french                          328  0.749   0.7549   10.424    187    1.0187    20.97    20.58
japanese                        225  0.732   0.8016   20.520    193    1.2281    28.89    23.52
arithmetic                      441  0.898   0.2240    5.631     16    1.0543     5.17     4.91
long                            982  0.673   0.7272   12.189    710    1.0834    58.23    53.75
long (prefilled, last 64)       982  0.672   0.7887    8.840    960    1.0987    44.55    40.55
prefilled at 4 cuts a text       28  0.786   0.7024    6.016     66    0.5657    42.74    75.56
all decoded                    3090  0.757   0.5862   21.471      9    1.0005    25.31    25.30

prefilled against decoded, at the cuts (KL over the whole vocabulary)
all          []                      1.000   0.000000   0.000000
        PASS [ 214.087s] (1/1) barz-gen::gemma4_reference next_token_distributions_match_the_reference
     Summary [ 214.087s] 1 test run: 1 passed, 0 skipped
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Reads a file of the barz repository, or one section of a Markdown file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "From the repository's root."},
                    "section": {"type": "string", "description": "A Markdown heading, with its #s."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "The paragraphs of a file that match a regular expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "pattern": {"type": "string"},
                },
                "required": ["path", "pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_check",
            "description": "Runs one of the flake's checks and returns its output.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "The weather now in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
]

messages = [
    {
        "role": "system",
        "content": "You help a developer understand the barz repository. Read files before you "
        "answer questions about them, and answer briefly.",
    }
]
calls = 0


def turn(user, tool_calls, answer):
    """A user's message; the model's calls, each (name, arguments, result); its answer."""
    global calls
    messages.append({"role": "user", "content": user})
    if tool_calls:
        ids = []
        for _ in tool_calls:
            calls += 1
            ids.append(f"call_{calls}")
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": i, "type": "function", "function": {"name": name, "arguments": arguments}}
                    for i, (name, arguments, _) in zip(ids, tool_calls)
                ],
            }
        )
        for i, (_, _, result) in zip(ids, tool_calls):
            messages.append({"role": "tool", "tool_call_id": i, "content": result})
    messages.append({"role": "assistant", "content": answer})


def read(path, heading=None):
    arguments = {"path": path} | ({"section": heading} if heading else {})
    return ("read_file", arguments, section(path, heading) if heading else show(path))


turn(
    "I'm new to barz. Read the design doc and tell me in a few sentences what it is for.",
    [read("docs/design.md")],
    "barz is a small Rust runtime for running generative models on a device: one core with "
    "thin bindings for macOS, iOS, Android and Linux. It has two levels, pure inference on "
    "tensors and generation (conversations, tools, retrieval) above it, and runs models on "
    "LiteRT and MLX, measured against Hugging Face transformers as the reference. Everything "
    "is built with Nix and gated by provable, model conversion included.",
)
turn(
    "What is still missing compared with that design?",
    [read("docs/status.md")],
    "The main gaps: Gemma 4's images and Qwen4 on MLX; the assistant opening only LiteRT-LM "
    "bundles; retrieval not begun; history that does not yet replace old images or summarise "
    "dropped turns; video only through the agent; no Kotlin or Python bindings; Android built "
    "but never run; and no reference for a long conversation, since the reference texts stop "
    "at 982 tokens.",
)
turn(
    "How does a token get generated? Read the how-it-works section on that.",
    [read("docs/how_it_works.md", "## Generating a token")],
    "A session keeps the model's cache in step with the conversation: it prefills the new "
    "inputs but the last, then decodes the last for its logits. The token is chosen from them "
    "with the sampler's settings and the grammar's allowed set. On MLX the choice is made on "
    "the GPU and the next token's decoder is started before the choice is read back.",
)
turn(
    "Show me the session code.",
    [read("crates/barz-gen/src/session.rs")],
    "`Session` owns a `CausalLm` and the inputs its cache holds. `generate_with` plans what "
    "can be kept, truncates the rest, prefills, then loops: decode, choose, stop on a stop "
    "token or the limit. Each step's draw comes from the session's own seeded generator, so a "
    "seed decides a whole generation.",
)
turn(
    "And the trait it drives?",
    [read("crates/barz-gen/src/causal_lm.rs")],
    "`CausalLm` is one sequence's cache on a runtime: its length, `truncate`, `prefill` "
    "(appends, no logits) and `decode` (appends one token, returns the next token's logits). "
    "`decode_choosing` lets a model choose the next token itself; by default it reads the "
    "logits and chooses with `Choice::of`.",
)
turn(
    "So in one sentence, what is the difference between prefill and decode?",
    [],
    "Prefill appends many tokens at once and returns nothing, while decode appends one token "
    "and returns the logits for the token after it.",
)
turn(
    "How does sampling choose a token? Read the sampler.",
    [read("crates/barz-gen/src/sampler.rs")],
    "Greedy takes the largest logit, the lowest id on a tie. Otherwise the sampler keeps the "
    "top k, sorts them, applies the temperature and softmax, keeps the fewest tokens whose "
    "probability reaches top p, and places one uniform draw in their running sum.",
)
turn(
    "Search the decisions for what was found about the MLX cache.",
    [("search", {"path": "docs/decisions.md", "pattern": "256 positions"}, search("docs/decisions.md", "256 positions"))],
    "The cache on MLX was moved into buffers grown 256 positions at a time and written in "
    "place. It was expected to fix a tenth lost after a long prompt, but did not: that loss is "
    "attention reading more positions. It was kept for 190 MB less memory and a truncate that "
    "only moves the position.",
)
turn(
    "Read how barz opens a model.",
    [read("docs/how_it_works.md", "## Opening a model")],
    "A LiteRT-LM bundle is mapped section by section, never whole; each model's weights are "
    "handed to LiteRT mapped, not copied. The environment is shared by reference count, so one "
    "value can own a whole chain. On the GPU the decoder compiles with LiteRT-LM's options for "
    "Gemma 4; on MLX the decoder reads safetensors directly.",
)
turn(
    "Run the MLX check and the reference check and tell me whether they pass.",
    [
        ("run_check", {"name": "tests-gpu.barz-gen.gemma4_mlx"}, MLX_CHECK),
        ("run_check", {"name": "tests.barz-gen.gemma4_reference"}, REFERENCE_CHECK),
    ],
    "Both pass. On MLX the 4-bit model rounded from the published weights agrees with the "
    "reference's top token 74.6% of the time, and the trained weights 98.6% against their own "
    "reference. The LiteRT bundle is at 75.7%, and its prefilled cache is exactly its decoded "
    "one.",
)
turn(
    "Read the constraint module.",
    [read("crates/barz-gen/src/constraint.rs")],
    "A `Constraint` says which tokens may come next (`Allowed`: any, all but some, or only "
    "some) and is told each token chosen. Grammars for tool calls implement it, so a call is "
    "held to its schema token by token.",
)
turn(
    "And context planning?",
    [read("crates/barz-gen/src/context.rs")],
    "`plan` compares the inputs the cache holds with the ones wanted: it keeps the shared "
    "prefix and says how far to truncate and what to prefill. Only what changed is run again.",
)
turn(
    "How is correctness established?",
    [read("docs/how_it_works.md", "## How correctness is established")],
    "Each model's distributions are compared with transformers' in float32 on the same texts: "
    "top-1 agreement, KL, and perplexity, against a stored reference for each source of "
    "weights. A live transformers backend lets two implementations be compared stage by stage, "
    "and GPU and device tests run on the real hardware.",
)
turn(
    "What was decided about MLX? Read that part of the decisions.",
    [read("docs/decisions.md", "## MLX")],
    "MLX stays beside LiteRT: it reads a prompt about three times as fast, generates 25 to 30% "
    "faster and loads in a tenth of a second, on Macs only, with each model's architecture "
    "written in barz. Its weights are Google's quantization-aware trained ones, written as "
    "MLX's 4 bits exactly, and its Metal shaders are compiled by the Xcode the recipe names.",
)
turn(
    "Going back to the start: which runtimes did the design name, and which gap in the status "
    "file is about long conversations?",
    [],
    "The design named LiteRT and MLX, with transformers as the reference. The gap is that "
    "there is no long-context reference: the reference texts stop at 982 tokens, while Gemma 4 "
    "E2B takes 131,072.",
)
turn(
    "Different question: what's the weather in Oslo?",
    [("get_weather", {"city": "Oslo"}, json.dumps({"city": "Oslo", "celsius": -4, "sky": "clear"}))],
    "It is -4 °C and clear in Oslo.",
)

json.dump(
    [{"name": "a long agent conversation", "tools": TOOLS, "messages": messages}],
    sys.stdout,
    ensure_ascii=False,
    indent=1,
)
sys.stdout.write("\n")
