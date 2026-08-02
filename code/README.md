# WhatsApp Message Notification Router

Decides, for each incoming WhatsApp message and a **specific recipient**, whether to
`notify` now, hold for a `digest`, or `mute`.

The central idea: **the label is not a property of the message.** `msg_029` and `msg_030`
carry identical text and have opposite correct answers, because one recipient opens 100% of
that seller's messages and the other has dismissed every one. So most of the system is
deterministic code assembling *evidence about the recipient*; the model makes one judgement
call on top of it, and code holds final authority on safety.

---

## Setup

```bash
pip install -r code/requirements.txt
cp code/.env.example .env          # at the repository root
# add GEMINI_API_KEY (media extraction and, for the shipped config, routing)
# OPENROUTER_API_KEY is optional -- only for the --provider openrouter comparison arm
```

Keys are read from the environment only. Nothing is hardcoded, and `.env` is gitignored.
The shipped configuration runs on a single `GEMINI_API_KEY`.

## Running it

```bash
python code/main.py inspect                 # dataset shape + referential integrity
python code/main.py media                   # extract 20 images + 13 voice notes -> cache/
python code/main.py --provider gemini --router-model gemini-3.6-flash route   # shipped config
python code/main.py validate                # re-read output.csv and check the contract

python code/evaluation/main.py evaluate --no-llm     # deterministic baseline
python code/evaluation/main.py evaluate --provider gemini --model gemini-3.6-flash
python code/evaluation/main.py consistency           # audit the written predictions
```

Useful flags: `--limit N` (smoke test), `--resume` (re-route only rows whose model call
failed), `--no-media` / `--no-evidence` / `--no-llm` (ablations), `--dnd-policy off`.

**Two providers, on purpose.** Media extraction is multimodal and uses Gemini. Routing is
text-only and runs on whichever model wins the comparison below. A cold start therefore needs
`GEMINI_API_KEY`; once `cache/media/` is populated, routing alone needs only the routing key.

---

## How a message flows

```
dataset.py     load and index 13 CSVs; integrity problems reported, never fatal
     |
media/         image -> OCR + facts, audio -> transcript   (cached; runs once)
     |
sender_profile.py   join message_history x message_events -> per-sender behaviour,
                    at both global and per-recipient grain
risk_rules.py       credential / payment / lookalike-domain / chain-forward /
                    injection detectors, English + romanised Hindi
features.py         assemble ~40 facts into a labelled context block
     |
retrieval.py   BM25 over *this user's own history*, top 4, each annotated with
               what the user actually did with it (opened / dismissed / reported)
     |
llm_client.py  ONE call. Schema-enforced JSON. Message body wrapped in
               <untrusted_message_content> and declared to be data, not instruction
     |
guardrails.py  validate, repair, and where necessary OVERRULE the model
     |
reasons.py     reason_code -> canonical sentence; confidence from a calibration table
     |
writer.py      output.csv, then re-read from disk and contract-checked
trace.py       full decision record -> out/trace.jsonl
```

### Why these pieces exist

**Sender reputation is computed, not guessed.** `message_history.csv` joins 1:1 with
`message_events.csv`, so 412 rows become a behavioural profile. The per-recipient grain is the
one that matters:

```
u_048 overall     n=24  opened  58%  dismissed  42%     <- the average hides it
u_048 -> u_032    n=10  opened 100%  dismissed   0%
u_048 -> u_033    n= 7  opened   0%  dismissed 100%
```

**But engagement never decides safety.** u_050 sends wallet-KYC phishing and is reported by
every recipient *except* u_009, who opens 83% of it. An engagement-led design would
confidently notify u_009's scams. That is why risk rules sit above engagement in the ordering,
and why they become hard overrides above the model.

**`reason` is rendered from a code, not written by the model.** The 30 labelled samples contain
only 24 distinct reason sentences, several repeated verbatim — the ground truth was written
from a fixed vocabulary. `reasons.py` holds those 24 byte-for-byte (asserted against the file
by `verify_against_samples`) plus 6 for cases the sample does not cover.

**`confidence` comes from a calibration table.** Every labelled confidence falls in 0.78–0.91,
clustered by archetype. Models are poorly calibrated at rating themselves, so the base value is
read off that distribution and adjusted only by things the pipeline can verify: evidence found,
media readable, rules and model agreeing.

**`action` and `message_type` are schema-pinned; `reason_code` deliberately is not.** The two
spec-mandated fields are constrained by the response schema so they cannot come back malformed.
The internal reason vocabulary is left a free string so an invented code is *observable* rather
than silently prevented — it signals the prompt or the code list needs work. This paid off:
MiniMax returned `credential_phishing` on its first call, the guardrail repaired and logged it.

### Guardrails — where code overrules the model

Two distinct jobs. **Repair** fixes malformed answers (invented reason code, an evidence id
that was never offered — that is the hallucination check). **Override** replaces a well-formed
answer a rule says is wrong anyway:

| trigger | forced outcome |
|---|---|
| prompt injection | `mute` / `scam` |
| credential request (OTP, PIN, password, card) | `mute` / `scam` |
| lookalike domain or brand impersonation | `mute` / `scam` |
| urgent payment demand from an unverifiable sender | `mute` / `scam` |
| chain forward | never `notify` |
| direct `@mention` + real request | never `mute`, even in a muted group |
| quiet hours, low risk, non-urgent | `notify` → `digest` (flag: `--dnd-policy`) |

Overrides are deliberately narrow. An earlier version treated *any* domain mismatch as
impersonation, which forced a verified brand's opted-in marketing to `mute`/`scam` — overruling
the model on a row where the model was right.

---

## Results

All measured on the 30 labelled samples, leave-one-out exemplars, media and retrieval on.

### Iteration history

| # | change | action | type | joint |
|---|---|---|---|---|
| 0 | rule engine, first version | 76.7% | 63.3% | 56.7% |
| 1 | four traced rule fixes (below) | 93.3% | 73.3% | 70.0% |
| 2 | + BM25 retrieval | 93.3% | 73.3% | 70.0% |
| 3 | + media understanding | 93.3% | 76.7% | 70.0% |
| 4 | + model, first prompt | 90.0% | 90.0% | 83.3% |
| 5 | + rubric rewritten from the misses | **100%** | **90.0%** | **90.0%** |

**Iteration 1** came from reading all 13 misses rather than assuming. Four were real defects:
a bank advisory saying *"we never ask for OTP"* matched the OTP detector (negation blindness);
a verified brand's marketing shortener was treated as impersonation; *no* business relationship
was read as consent rather than its absence; and a globally-reported sender was hard-muted for
a recipient who had never heard from them.

**Iteration 5** is the one worth explaining. The model's first run scored *worse* than the rules
on action (90.0% vs 93.3%) while jumping on type. Every action error had the same shape —
should-notify, said-digest. The cause was my rubric, not the model: I had written *"when torn,
choose digest"*, but the labelled convention treats a parcel arriving today or an appointment
reminder as `notify` even with calm wording. Naming the archetypes concretely fixed all of them.

### Component contribution (ablations)

| configuration | action | type | joint | evidence exact |
|---|---|---|---|---|
| rules only, no retrieval, no media | 93.3% | 73.3% | 70.0% | 6.7% |
| + retrieval | 93.3% | 73.3% | 70.0% | 43.3% |
| + media | 93.3% | 76.7% | 70.0% | 46.7% |
| + model | 100% | 90.0% | 90.0% | 53.3% |

Retrieval moves evidence and calibration (Brier 0.078 → 0.061) but not the decision — correct,
because the rule engine only uses evidence to *cite*, never to decide. Media moves the image
and voice slices specifically (image action 60% → 80%, voice type 33% → 67%).

### Model comparison

| model | action | type | joint | reason | evidence exact | cost / 110 rows |
|---|---|---|---|---|---|---|
| rules only | 93.3% | 76.7% | 70.0% | 46.7% | 46.7% | ₹0 |
| `gemini-3.6-flash` *(pre-fix)* | 96.7% | 83.3% | 83.3% | **80.0%** | 50.0% | ₹172 |
| `minimax/minimax-m3` *(pre-fix)* | **100%** | 83.3% | 83.3% | 63.3% | 36.7% | ₹8 |
| `moonshotai/kimi-k3` *(pre-fix)* | **100%** | 80.0% | 80.0% | 66.7% | 46.7% | ~₹194 |
| `gemini-3.1-pro-preview` *(pre-fix)* | **100%** | **90.0%** | **90.0%** | **80.0%** | 53.3% | ~₹340 |
| **`gemini-3.6-flash` + P7 fixes** ← shipped | **100%** | **90.0%** | **90.0%** | 76.7% | **56.7%** | **₹172** |

**Shipped: Gemini 3.6 Flash + `thinking_level=HIGH`, with the P7 fixes.** MiniMax was shipped
first on accuracy-per-rupee, then replaced: it is the weakest candidate on the two criteria the
rubric grades directly — reason quality and evidence relevance — and those are graded, whereas
cost is not. Flash costs ~21× more per run and is still half the price of Pro.

**Reading the last row honestly.** Only the shipped configuration was re-measured after the P7
fixes, so it is the one row not directly comparable to the four above it. Of its three gains:

- **evidence exact 50.0% → 56.7%** is the one causally attributable to the fix. The defect
  described in limitation 4 was specifically an evidence bug, so this is the metric it was
  predicted to move, and it moved in the predicted direction.
- **action 96.7% → 100% (1 row) and type 83.3% → 90.0% (2 rows)** are *not* claimed as effects
  of the fix. One row is 3.3 points here, the model is nondeterministic, and nothing in either
  fix plausibly changes an action. Treat these as within run-to-run variance until a repeat run
  says otherwise.
- **reason match fell 80.0% → 76.7% (1 row)**, recorded rather than omitted.

So the shipped row ties Pro's recorded action/type/joint and beats it on evidence exact
(56.7% vs 53.3%) — but Pro's numbers are pre-fix, so that comparison is not apples to apples
and should not be read as Flash overtaking Pro.

**Remaining errors are entirely type errors — action is 30/30.** Two of the three are the same
confusion, `urgent` labelled as `event` on time-pressured group asks (a water tanker waiting 20
minutes, a prod review pulled forward). The distinction the labels draw is that a scheduled
thing with a deadline attached is `urgent`, not `event`; the rubric does not state this sharply
enough. The third is a voice note read as `promotion` where the label says `spam`.

The measured cost of the shipped run was **$1.9531 (₹172)** for 110 rows: 471,250 input,
14,270 output, and **151,895 thinking tokens**. That 10:1 ratio of thinking to visible output
is the entire reason the cost instrumentation was rewritten — the original code summed
`candidates_token_count` only, and thinking bills as output.

**Kimi K3 is dominated** — lower joint accuracy than MiniMax at ~24× the cost, because its
output ran 7× more verbose (679 tokens/call vs 95). A clean negative result.

**Gemini Pro remains the strongest model** on every criterion, at 2× the cost of Flash. It was
not shipped because its per-day quota was exhausted repeatedly during development and no run
ever completed all 110 rows on it — an availability constraint, not a quality judgement.

### Consistency audit

A property that holds regardless of ground truth: identical inputs must produce identical
outputs, and same-text-different-recipient differences must be *explainable*.

```
6 duplicate-text groups | 0 contradictions
msg_103 notify vs msg_104 mute -- differentiator: sender stance trusted vs ignored
all 5 prompt-injection rows muted | all 12 credential-request rows muted
```

This audit is also what surfaced the finding below, which no accuracy number showed.

---

## Limitations

Stated plainly, because these bound what the results above mean.

1. **30 labelled rows is a small sample.** One row is 3.3 percentage points. Differences under
   ~7 points are noise, and the 100% figure should be read with that in mind.

2. **The rubric was tuned against those same 30 rows.** Iteration 5 rewrote the prompt after
   reading its misses. The edits are statements about the labelling convention rather than
   per-row patches, which is the honest defence — but the hidden set is the real measure and
   should be expected to score lower.

3. **Only the shipped row of the model table is post-fix.** The other four were measured before
   the fixes in point 4 landed, and re-measuring all of them was not worth the spend. So the
   table ranks the models on a consistent pre-fix basis, but the last row is on a different
   basis from the rest and cross-row comparisons against it are not exact.

4. **A defect found after the first ship, now fixed and carried by `output.csv`.** The prompt
   tells the model to return an empty `evidence_message_ids` when no candidate relates — the
   correct answer for a first contact, and the labelled answer on 2 of 30 samples. But
   `decide.py` read `list(...) or select_cited(...)`, so a deliberate "none" was treated as
   "nothing supplied" and replaced with a BM25 pick. Result: **0 of 110 rows could ever say
   `none`** when roughly 7% should, and retrieval was silently answering on half the output
   instead of the model. The fallback now applies only where no model opinion exists — the
   rule-engine path, or a failed call.

   Separately, `key_signals` moved from a prose request to a schema constraint
   (`min_length=2`), since prose asks and schemas enforce. On the previous model it had come
   back empty on 51 of 110 rows.

   Both hold in the shipped run: **12 of 110 rows now cite `none`** (~11%, against the ~7% the
   labelled distribution implies) and **0 of 110 rows have empty `key_signals`**, down from 51.
   Re-measured on the 30 labelled samples, `evidence exact` moved 50.0% → 56.7%, which is the
   metric the fix was predicted to move. The action and type gains in the same run are *not*
   claimed as effects of this fix — see the note under the model table.

5. **The quiet-hours rule has no labelled example to verify against.** It affects 8 of 110 rows
   and no labelled sample exercises it, so it is a judgement call — which is why it is behind
   `--dnd-policy` and defaults to only downgrading low-risk, non-urgent messages.

6. **Ground-truth evidence ids look constructed.** They are low-numbered and track the sample
   number (`sample_msg_004` → `message_0004`). The cited rows are genuinely the most similar
   ones, so the approach is unaffected, but recall figures are partly a property of how the
   dataset was built and should be read as optimistic.

7. **`reason_match_rate` is partly self-referential**, since the reason bank was transcribed
   from these samples. Read it as a consistency check, not evidence of generalisation.

8. **Output is not bit-reproducible.** Media extraction is cached and retrieval is
   deterministic, but the model call is not. `out/trace.jsonl` is the record of what any given
   run actually did.

## What I would do next

- **Repeat the shipped run to separate signal from variance.** The action and type gains in the
  post-fix measurement are 1 and 2 rows respectively, which is inside the noise floor of a
  30-row sample against a nondeterministic model. Three runs of the same configuration would
  say whether they are real; one run cannot.
- **Sharpen the `urgent` vs `event` boundary in the rubric.** It accounts for 2 of the 3
  remaining misses, and both are the same shape: a scheduled thing carrying a deadline is
  labelled `urgent`, not `event`.
- An LLM-as-judge pass on reason faithfulness, validated against the label-based metrics rather
  than trusted on its own.
- A held-out split. Everything here is measured on the same 30 rows the prompt was tuned
  against, which is the single biggest weakness in the evaluation.

## Anti-hardcoding

`sample_messages.csv` supplies only the reason vocabulary, the confidence bands, and the
worked examples in the prompt. **No `message_id → label` map exists anywhere.** A reason code
is chosen after the action; no module branches on `message_id`. During evaluation, any sample
that is also a worked example is dropped from its own exemplar list.
