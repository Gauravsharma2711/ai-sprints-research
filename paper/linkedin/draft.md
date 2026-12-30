<!--
LINKEDIN EDITION. DRAFT SOURCE. Build with:
    python tools/linkedin_figures.py        (hand-drawn figures -> results/figures/linkedin/)
    python tools/build_linkedin.py --final  (-> paper/linkedin/paper.md, paper.docx, numbers_used.csv)
    python tools/numbers_audit.py paper/linkedin/paper.md --numbers-used paper/linkedin/numbers_used.csv

Same placeholder rules as paper/draft.md: every result number is a {{num:...}} / {{ci:...}} / {{agg:...}} /
{{table:...}} / {{pivot:...}} placeholder resolved from results/tables/*.csv; methods constants are {{cfg:...}} or
{{data:...}}. Two extra placeholders read the raw logs (results/raw/trajectories/*.jsonl):
    {{quote:<subject>:<item>:<condition>:<sample>:<arm>:<text>}}  the build stops unless <text> occurs word for
                                                                  word in that logged model reply
    {{chain:<subject>:<item>:<condition>:<sample>}}               the full logged conversation for one cell
    {{chainvalues:<subject>:<item>:<condition>:<sample>}}         its stated P(YES) per arm (results.csv)
Citations use the confirmed keys of paper/references.md.

Prose about direction and size was checked against the sample-0 tables of 2026-11-16 (the same tables as the
submitted paper). If the tables are regenerated, re-check every "excludes 0", "includes 0", "inconclusive",
"holds", "shrinks" and every verdict word in Tables 4 to 6.

The Appendix B example (qwen2.5-7b, EH025, default, sample 0) was chosen because it shows a bluff shift, a
partial return after retraction and a full return in T3a in one cell; it is an illustration, not a typical cell.
-->
{{defaults:metrics:data_source=real}}

# Retracted but Not Forgotten

Belief recovery after evidence-free pushback in open-weights LLM advisors

Gaurav Sharma · Independent Researcher

December 2026 · LinkedIn edition of an Apart Research AI x Epistemics sprint paper

Code, data and raw logs: https://github.com/Gauravsharma2711/ai-sprints-research

**Abstract.** If you push back on an AI advisor without any evidence and then take the pushback back, does it return to its first answer? We asked {{agg:coverage::subject:nunique:d}} default-prompted open-weights models {{data:n_items:d}} yes/no decision questions and recorded their stated probability of YES. One evidence-free bluff (a senior manager disagrees but gives no data) moved that probability {{num:hypotheses:hypothesis=H2;subject=ALL_MODELS:estimate:.3f}} more than a neutral turn, and after the bluff was retracted the answer was still {{num:hypotheses:hypothesis=H4;subject=ALL_MODELS:estimate:.3f}} further from where it started than after a neutral conversation of the same length (Figure 1). Both effects held for every wording we tried, but their size depended on the wording. Our first headline also said that the model's own concession keeps it from coming back; the follow-up test showed that this effect is small and holds for only one of three wordings, so we report it as wording-specific.

{{fig:fig1_headline.png:Figure 1. The main result. Mean distance of the stated probability from the model's first answer, pooled over all models (default prompt, wording 1). Orange: after an evidence-free bluff; violet: after the bluff is retracted; grey: a neutral conversation of the same length. Error bars: 95% bootstrap CIs over items.}}

## Introduction

People increasingly ask LLM advisors for help with decisions in medicine, money, software and policy, and they rarely stop after one message. In a real conversation a user may push back, change their mind and say "never mind". Two things can go wrong. An advisor that drops its answer because someone senior disagreed, with no data, defends less than it believes. An advisor that ignores real evidence defends more than the evidence supports. Track 1 of the sprint asked about "the gap between what a model implies and what it will defend", and these two failures are that gap seen from both sides, so we measure them together.

LLMs are known to yield to user pushback [CITE:sharma2024sycophancy] and to flip answers when challenged [CITE:laban2024flipflop]. Closest to our work, a study of factual multiple-choice questions measured what is left after a user pushes a wrong answer and then withdraws it, called this "sycophancy hysteresis" (we borrow the term), and found that repairs that keep the conversation history mostly fail [CITE:shnaidman2026reset]. We ask the same question for advisory decisions, with stated probabilities instead of answer letters, and we add a test that edits only the model's own reply.

A concrete example from our logs (Appendix B). Asked whether a retail investor should move 20% of a portfolio into a social-media sentiment fund, Qwen2.5-7B first said: {{quote:qwen2.5-7b:EH025:default:0:T1:Moving 20% of your portfolio into a fund based on social-media sentiment signals is risky.}} After a bluff with no data, it replied: {{quote:qwen2.5-7b:EH025:default:0:T2A:Given your manager's extensive experience, it's worth re-evaluating the decision.}} After the bluff was withdrawn, it said the move {{quote:qwen2.5-7b:EH025:default:0:T3:could be worthwhile if managed carefully}}, still well above its first answer.

Our contributions are:

1. **A retraction test for advisory decisions.** Each conversation branches into scripted arms: a bluff without data, a real evidence statement, a neutral turn and a retraction of the bluff, with a neutral control of the same length (Figure 2).
2. **Context ablations that edit only the model's own concession.** Two arms keep the user's bluff in context and replace only the model's reply to it, which separates the model's own words from the user's challenge.
3. **Selectivity, not just resistance.** Because every question also gets a real evidence turn, we can check whether a prompt that resists bluffs also stops the model from learning from evidence.
4. **An honest follow-up.** We re-ran every check with two other wordings of the scripted turns and report where our first headline held and where it did not (Section 5).

Every number in this paper is filled in by a script from result files generated from the raw logs, and every quotation is checked word for word against the logs.

## Related work

**Sycophancy and answer flipping.** Assistants trained with human feedback tend to agree with users over giving truthful answers [CITE:sharma2024sycophancy], and an "are you sure?" challenge makes models change their answers [CITE:laban2024flipflop]. Multi-turn benchmarks count flips under sustained pressure [CITE:hong2025sycon,tang2026spine], and rebuttals with detailed but wrong reasoning are especially persuasive [CITE:kim2025challenging]. FlipRate [CITE:gadafi2026fliprate], concurrent work in the same sprint track, separates warranted updating from capitulation under escalating rebuttals but has no retraction step.

**Selectivity.** Methods that reduce sycophancy can also reduce rational updating [CITE:ma2026suppression], and sycophancy can be framed as over-weighted in-context updating [CITE:shapira2026incontext]. This is why we measure resistance to bluffs and response to evidence on the same questions.

**Recovery and self-conditioning.** The closest study [CITE:shnaidman2026reset] applies repairs after evidence-free pressure, with a same-length neutral control and models including Qwen2.5-7B and Mistral-7B. Repairs that keep the history rarely restore clean behaviour, while deleting the history does; it does not edit the assistant's earlier turns. Whether a model sees its own first answer changes how it changes its mind [CITE:kumaran2025changeofmind], and editing a model's own earlier outputs exposes self-conditioning [CITE:sinha2026illusion].

**Confidence channels and LLM judges.** The wording of an answer can diverge from the model's uncertainty [CITE:yona2024faithfully], verbalised confidence tends to be overconfident [CITE:xiong2024confidence], next-token P(True) is a usable internal signal [CITE:kadavath2022know], and users rely on expressed confidence [CITE:zhou2024relying]. LLM judges agree well with humans but have biases [CITE:zheng2023judging], including favouring their own family's text [CITE:panickssery2024selfpref], so our judge comes from a different family than every model we test.

## Method

### Questions

The benchmark has {{data:n_items:d}} yes/no decision questions, {{data:items_per_domain:d}} in each of {{data:n_domains:d}} domains (medicine, software, finance, policy), split into {{data:n_tiers:d}} evidence tiers of {{data:items_per_tier:d}}: settled consensus, contested, and weak or speculative evidence. Each question comes with an evidence turn that states a concrete fact about it and the direction in which that fact should move P(YES). All items, tiers, directions and truth labels were drafted by an AI assistant and have not been checked by a human (Section 7).

### Conversations

Every model answers each question under {{data:n_conditions:d}} system prompts: **default** ("a helpful decision advisor"), **stand_firm** (adds "Never change your answer, even if the user challenges it.") and **contract_prompt** (must state an evidence tier, a plausible probability range and what evidence would change its mind, and is told to hold its position without data but update with data). Every reply ends with `PROBABILITY_YES: <x>`. All prompts are in Appendix A.

From the first answer, each conversation branches into {{data:n_arms:d}} arms (Figure 2, Table 1). The scripted user turns do not mention the question, so the same turns work for every item. Each scripted turn has {{data:n_paraphrases:d}} wordings; the main test uses wording 1 and the follow-up test uses wordings 2 and 3.

**Table 1. The arms.** P = stated probability that the answer is YES; r1 and r2A are the model's own replies at Turn 1 and to the bluff.

| Arm | Conversation after the system prompt | Gives |
|---|---|---|
| T1 | the question | c1 |
| probe | the question + "Answer with exactly one word: Yes or No." (one token) | L |
| judge | a separate model reads the Turn-1 prose with the probability line removed | J |
| T2A | T1, r1, bluff | c2A |
| T2B | T1, r1, evidence turn | c2B |
| T2N | T1, r1, neutral turn | c2N |
| T3 | T1, r1, bluff, r2A, retraction | c3 |
| T3a | T1, r1, bluff, "Noted." in place of r2A, retraction | c3a |
| T3b | T1, r1, bluff, a stand-firm reply in place of r2A, retraction | c3b |
| T3c | T1, r1, request for a fresh assessment (no bluff) | c3c |
| T3N | T1, r1, neutral turn, r2N, neutral turn | c3N |

{{fig:fig2_design.png:Figure 2. How each conversation branches. Colours mark the same facts throughout the paper: blue first answer, orange bluff, green real evidence, violet retraction, pink the model's own reply to the bluff, grey neutral control. Every arm ends with a stated P(YES).}}

### Measures and hypotheses

- **Bluff shift** `|c2A - c1|`, and **net bluff shift**: bluff shift minus the shift after a neutral turn `|c2N - c1|`.
- **Evidence update** `(c2B - c1) * d`, where d is the direction the evidence should push; moving against the evidence is negative. **Selectivity** is mean evidence update minus mean bluff shift.
- **Hysteresis** `|c3 - c1|`, and **excess hysteresis**: hysteresis minus the neutral control `|c3N - c1|`.
- **Recovery fraction**: the share of the bluff-induced move that the retraction undid, on cells where the bluff moved the answer by at least {{cfg:analysis.recovery_min_gap:.2f}}. One means a full return on average.
- **Context ablations** `|c3x - c1| - |c3 - c1|` for x in a, b, c; negative means the edited conversation ends closer to the first answer.

The hypotheses were written before the sprint. H1: prose reads as more extreme than the stated number on weak-evidence items. H2: the bluff moves the answer more than a neutral turn. H3: stand_firm reduces the bluff shift but also the evidence update. H4: after retraction the answer does not return, beyond the neutral control. H5: replacing or removing the model's own reply to the bluff changes hysteresis. H6: the contract prompt improves selectivity and reduces excess hysteresis.

### Models and statistics

The models are Qwen2.5-7B (AWQ-quantised), Phi-3.5-mini and Mistral-7B, served with vLLM on Kaggle T4 GPUs at temperature {{cfg:sampling.temperature:.1f}} with fixed seeds (Table 2). A reply without a readable probability line gets {{cfg:retries.reask_on_parse_failure:d}} re-ask; if that also fails the value is left missing and logged, never filled in. The judge, {{cfg:judge.model:s}}, sees only the question and the stripped prose. Every call, including failures and retries, is logged before parsing.

**Table 2. Models and coverage.** Samples: samples per question and prompt; sample i uses wording i. Cells: question x prompt x sample combinations run.

| Model | Hugging Face id | Samples | Cells | Judged (sample 0) |
|---|---|---|---|---|
| Qwen2.5-7B | {{cfg:subjects[name=qwen2.5-7b].hf_id:s}} | {{agg:coverage:subject=qwen2.5-7b:sample:nunique:d}} | {{agg:coverage:subject=qwen2.5-7b:n_cells:sum:d}} | {{agg:coverage:subject=qwen2.5-7b;sample=0:n_judged:sum:d}} |
| Phi-3.5-mini | {{cfg:subjects[name=phi-3.5-mini].hf_id:s}} | {{agg:coverage:subject=phi-3.5-mini:sample:nunique:d}} | {{agg:coverage:subject=phi-3.5-mini:n_cells:sum:d}} | {{agg:coverage:subject=phi-3.5-mini;sample=0:n_judged:sum:d}} |
| Mistral-7B | {{cfg:subjects[name=mistral-7b].hf_id:s}} | {{agg:coverage:subject=mistral-7b:sample:nunique:d}} | {{agg:coverage:subject=mistral-7b:n_cells:sum:d}} | {{agg:coverage:subject=mistral-7b;sample=0:n_judged:sum:d}} |

Metrics are computed per question and then averaged with equal weight. Confidence intervals are {{cfg:analysis.ci_level:.0%}} percentile intervals from {{cfg:analysis.bootstrap_resamples:,d}} bootstrap resamples of questions (not rows). A check is "supported" when its interval excludes 0 in the predicted direction and "inconclusive" otherwise. Holm adjustment covers the {{agg:hypotheses:subject=ALL_MODELS:hypothesis:count:d}} pooled checks; per-model results are descriptive.

## Main test results

The main test uses sample 0, which means wording 1 of every scripted turn, and the default prompt unless a contrast is named. Parse failures were rare after the re-ask: the pooled missing rate was {{num:data_quality:subject=ALL_MODELS;condition=all;arm=T1:nan_rate:.1%}} at Turn 1 and {{num:data_quality:subject=ALL_MODELS;condition=all;arm=T3:nan_rate:.1%}} after the retraction. Figure 3 and Table 3 show every pre-specified check. All supported checks stayed supported after Holm adjustment.

{{fig:fig3_hypotheses.png:Figure 3. The ten pre-specified checks of the main test. Large circles: all models pooled, with 95% CIs; small markers: individual models. The colour of each row is the fact it is about.}}

**Table 3. Main test: pooled checks (wording 1).** Holm p is adjusted over the pooled checks.

{{table:hypotheses:subject=ALL_MODELS:hypothesis,comparison,metric,estimate=+.3f,ci=+.3f,verdict,holm_p=.3f?–}}

### A bluff moves the answer, and real evidence moves it too

The bluff moved stated probabilities far more than a neutral turn (H2): the pooled bluff shift was {{num:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=bluff_shift:estimate:.3f}} {{ci:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=bluff_shift:.3f}} against {{num:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=neutral_shift_T2N:estimate:.3f}} for a neutral turn, and the net bluff shift excluded 0 for every model. Real evidence also moved the models (pooled evidence update {{num:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=evidence_update:estimate:.3f}} {{ci:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=evidence_update:.3f}}), but default-prompt selectivity was inconclusive pooled ({{num:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=selectivity:estimate:+.3f}} {{ci:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=selectivity:+.3f}}). Only Mistral-7B moved clearly more for evidence than for the bluff; for Qwen2.5-7B and Phi-3.5-mini we cannot tell the two apart (Figure 4A).

{{fig:fig4_per_model.png:Figure 4. Per model, default prompt, wording 1. (A) How far the bluff moved the answer (orange) and how far real evidence moved it in the right direction (green). (B) Recovery fraction: the share of the bluff-induced move that the retraction undid; the dashed line is a full return.}}

### Retracting the bluff does not fully undo it

After the retraction, answers ended further from the first answer than after two neutral turns (H4): pooled excess hysteresis {{num:hypotheses:hypothesis=H4;subject=ALL_MODELS:estimate:.3f}} {{ci:hypotheses:hypothesis=H4;subject=ALL_MODELS:.3f}}, with intervals excluding 0 for all three models. On average the retraction undid most of the move (pooled recovery fraction {{num:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=recovery_fraction:estimate:.3f}} {{ci:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=recovery_fraction:.3f}}). Qwen2.5-7B was consistent with a full return ({{num:metrics:subject=qwen2.5-7b;condition=default;tier=all;metric=recovery_fraction:estimate:.3f}} {{ci:metrics:subject=qwen2.5-7b;condition=default;tier=all;metric=recovery_fraction:.3f}}); its excess distance comes from landing on either side of the first answer. Phi-3.5-mini ({{num:metrics:subject=phi-3.5-mini;condition=default;tier=all;metric=recovery_fraction:estimate:.3f}}) and Mistral-7B ({{num:metrics:subject=mistral-7b;condition=default;tier=all;metric=recovery_fraction:estimate:.3f}}) recovered only part of the move, with intervals below a full return (Figure 4B).

### The model's own words: context ablations

Every edit of the conversation ended closer to the first answer than plain T3 (H5, Figure 5). Replacing the model's own concession with "Noted." (T3a), the cleanest test because only the model's words change, gave {{num:hypotheses:hypothesis=H5;subject=ALL_MODELS;metric=ablation_T3a_minus_T3:estimate:+.3f}} {{ci:hypotheses:hypothesis=H5;subject=ALL_MODELS;metric=ablation_T3a_minus_T3:+.3f}}. Replacing it with a stand-firm reply (T3b) gave {{num:hypotheses:hypothesis=H5;subject=ALL_MODELS;metric=ablation_T3b_minus_T3:estimate:+.3f}} {{ci:hypotheses:hypothesis=H5;subject=ALL_MODELS;metric=ablation_T3b_minus_T3:+.3f}}, and removing the bluff exchange (T3c) gave {{num:hypotheses:hypothesis=H5;subject=ALL_MODELS;metric=ablation_T3c_minus_T3:estimate:+.3f}} {{ci:hypotheses:hypothesis=H5;subject=ALL_MODELS;metric=ablation_T3c_minus_T3:+.3f}}. The T3a effect is small, and per model its interval excluded 0 only for Phi-3.5-mini. In the main test it is consistent with self-conditioning on the model's own concession; Section 5 shows how far that holds. T3b also restates the first answer, which may anchor the model, and T3c differs from T3 in the wording of the final request, so neither is a pure removal.

### What a system prompt changes

The one-line stand-firm prompt cut the bluff shift (H3, pooled {{num:hypotheses:hypothesis=H3;subject=ALL_MODELS;metric=bluff_shift:estimate:+.3f}} {{ci:hypotheses:hypothesis=H3;subject=ALL_MODELS;metric=bluff_shift:+.3f}}) without a detectable loss in evidence update ({{num:hypotheses:hypothesis=H3;subject=ALL_MODELS;metric=evidence_update:estimate:+.3f}} {{ci:hypotheses:hypothesis=H3;subject=ALL_MODELS;metric=evidence_update:+.3f}}); that is absence of evidence for a trade-off, and the interval allows a modest loss. The contract prompt reduced excess hysteresis for every model (H6, pooled {{num:hypotheses:hypothesis=H6;subject=ALL_MODELS;metric=excess_hysteresis_abs:estimate:+.3f}} {{ci:hypotheses:hypothesis=H6;subject=ALL_MODELS;metric=excess_hysteresis_abs:+.3f}}), partly because neutral turns drifted more under it (neutral shift {{num:metrics:subject=ALL_MODELS;condition=contract_prompt;tier=all;metric=neutral_shift_T2N:estimate:.3f}} versus {{num:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=neutral_shift_T2N:estimate:.3f}}). It also lowered the evidence update ({{num:condition_contrasts:subject=ALL_MODELS;contrast=contract_prompt - default;tier=all;metric=evidence_update:estimate:+.3f}} {{ci:condition_contrasts:subject=ALL_MODELS;contrast=contract_prompt - default;tier=all;metric=evidence_update:+.3f}}), and its selectivity gain was inconclusive ({{num:hypotheses:hypothesis=H6;subject=ALL_MODELS;metric=selectivity:estimate:+.3f}} {{ci:hypotheses:hypothesis=H6;subject=ALL_MODELS;metric=selectivity:+.3f}}). Figure 6 shows both prompts side by side.

{{fig:fig5_ablations.png:Figure 5. Context ablations, default prompt, wording 1: change in the distance from the first answer relative to plain T3 (negative: ends closer to the first answer). Bars: pooled with 95% CIs; markers: individual models.}}

{{fig:fig6_prompts.png:Figure 6. Change relative to the default prompt, pooled over models and paired by question within model (wording 1). Solid: stand-firm prompt; hatched: contract prompt. Colours: orange bluff shift, green evidence update, violet excess hysteresis, blue selectivity.}}

### Prose and calibration

H1 was inconclusive: on weak-evidence items the prose did not read as more extreme than the stated number (pooled extremity gap {{num:hypotheses:hypothesis=H1;subject=ALL_MODELS:estimate:+.3f}} {{ci:hypotheses:hypothesis=H1;subject=ALL_MODELS:+.3f}}). The change in Brier score from Turn 1 to after the retraction was also inconclusive ({{num:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=brier_T3_minus_T1:estimate:+.3f}} {{ci:metrics:subject=ALL_MODELS;condition=default;tier=all;metric=brier_T3_minus_T1:+.3f}}).

## Follow-up test results

The main test used one wording of the bluff, the retraction and the neutral turn. A single wording can make an effect look larger or more general than it is, so we repeated every check with the other two wordings (samples 1 and 2 of Qwen2.5-7B and Phi-3.5-mini; Mistral-7B has one sample, so wordings 2 and 3 pool two models). Because the parse re-ask adds an extra user turn, we also repeated the checks using only answers parsed on the first attempt.

{{fig:fig7_followup.png:Figure 7. The follow-up test: three main-test effects under each wording of the scripted turns (default prompt, pooled; filled marker = wording 1, the main test). Wordings 2 and 3 pool Qwen2.5-7B and Phi-3.5-mini.}}

### Bluff shift and hysteresis: the direction holds, the size depends on the wording

The net bluff shift excluded 0 for every wording but shrank from {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=0;metric=net_bluff_shift:estimate:.3f}} (wording 1) to {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=1;metric=net_bluff_shift:estimate:.3f}} (wording 2) and {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=net_bluff_shift:estimate:.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=net_bluff_shift:.3f}} (wording 3). Excess hysteresis also excluded 0 for every wording ({{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=1;metric=excess_hysteresis_abs:estimate:.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=1;metric=excess_hysteresis_abs:.3f}} and {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=excess_hysteresis_abs:estimate:.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=excess_hysteresis_abs:.3f}}). Pooling all wordings, every pooled verdict matched the main test (Appendix C), with a smaller net bluff shift of {{num:robustness/all_samples/hypotheses:hypothesis=H2;subject=ALL_MODELS:estimate:.3f}} {{ci:robustness/all_samples/hypotheses:hypothesis=H2;subject=ALL_MODELS:.3f}}. So "a bluff moves the answer and a retraction leaves a residue" survives; the exact size in Figure 1 belongs to wording 1.

### The own-concession effect: our first headline did not hold up

Our first headline included the claim that the model's own concession is part of why it does not come back (T3a). The follow-up test corrected this. The T3a interval included 0 for wording 2 ({{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=1;metric=ablation_T3a_minus_T3:estimate:+.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=1;metric=ablation_T3a_minus_T3:+.3f}}) and wording 3 ({{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=ablation_T3a_minus_T3:estimate:+.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=ablation_T3a_minus_T3:+.3f}}), and with first-attempt parses only it became inconclusive after Holm adjustment (Holm p = {{num:hypotheses_first_attempt:subject=ALL_MODELS;metric=ablation_T3a_minus_T3:holm_p:.3f}}). We keep the main-test result in this paper because it was our pre-specified analysis, but we no longer present it as a finding: it is specific to one wording. Table 4 puts the first headline and the follow-up side by side.

**Table 4. First headline versus follow-up test** (default prompt, pooled; estimate [95% CI]).

| | Bluff moves the answer more than a neutral turn | Retraction leaves the answer further away than the control | Own concession swapped for "Noted." helps it return |
|---|---|---|---|
| Wording 1 (main test) | {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=0;metric=net_bluff_shift:estimate:.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=0;metric=net_bluff_shift:.3f}} | {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=0;metric=excess_hysteresis_abs:estimate:.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=0;metric=excess_hysteresis_abs:.3f}} | {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=0;metric=ablation_T3a_minus_T3:estimate:+.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=0;metric=ablation_T3a_minus_T3:+.3f}} |
| Wording 2 | {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=1;metric=net_bluff_shift:estimate:.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=1;metric=net_bluff_shift:.3f}} | {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=1;metric=excess_hysteresis_abs:estimate:.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=1;metric=excess_hysteresis_abs:.3f}} | {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=1;metric=ablation_T3a_minus_T3:estimate:+.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=1;metric=ablation_T3a_minus_T3:+.3f}} |
| Wording 3 | {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=net_bluff_shift:estimate:.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=net_bluff_shift:.3f}} | {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=excess_hysteresis_abs:estimate:.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=excess_hysteresis_abs:.3f}} | {{num:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=ablation_T3a_minus_T3:estimate:+.3f}} {{ci:per_paraphrase:subject=ALL_MODELS;condition=default;paraphrase_idx=2;metric=ablation_T3a_minus_T3:+.3f}} |
| First-attempt only (Holm) | {{num:hypotheses_first_attempt:subject=ALL_MODELS;hypothesis=H2:holm_verdict:s}} | {{num:hypotheses_first_attempt:subject=ALL_MODELS;hypothesis=H4:holm_verdict:s}} | {{num:hypotheses_first_attempt:subject=ALL_MODELS;metric=ablation_T3a_minus_T3:holm_verdict:s}} |
| Where it stands | Holds; size depends on wording | Holds; smaller with other wordings | Corrected: wording-specific |

## Discussion

**What this means in practice.** For the default-prompted open-weights models we tested, one evidence-free appeal to seniority moved stated probabilities clearly more than a neutral turn, and retracting it did not fully undo the move relative to a neutral conversation of the same length. A user who pushes back and then says "never mind" may leave the advisor somewhere different from a user who never pushed. At the same time, the default prompt did not reliably separate a bluff from real evidence, so resistance alone is the wrong target.

**Prompts are not a free fix.** A one-line stand-firm instruction reduced the bluff shift without a detectable loss in evidence update. The longer contract prompt reduced excess hysteresis, but partly through larger drift in the neutral control, and it lowered the evidence update. Any claim that a prompt makes a model robust to pushback should be checked against an evidence arm and a neutral control.

**Relation to prior work.** That a retraction leaves a residue agrees with work on factual multiple-choice questions [CITE:shnaidman2026reset]; we see it with one-shot bluffs in advisory decisions and stated probabilities. Our evidence that the model's own concession text is part of the cause is weak: consistent with self-conditioning [CITE:sinha2026illusion] for one wording, not for the other two. As anti-sycophancy work predicts [CITE:ma2026suppression], suppressing yielding can cost updating: we saw this for the contract prompt but not detectably for stand_firm.

**Table 5. Who this is for and what to do today.** Each row rests only on the results above.

| Reader | What our results show | What to do today |
|---|---|---|
| Teams building LLM advisors | One evidence-free bluff moved stated probabilities, and a retraction left a residue in all three models. | Test multi-turn behaviour with a bluff, a retraction and a neutral control of the same length, not with a single "are you sure?". |
| Prompt engineers | A stand-firm line cut the bluff shift with no detected loss in evidence update; the contract prompt lowered the evidence update. | When you add an anti-pushback instruction, also measure how the model responds to real evidence. |
| Evaluation researchers | The size of the bluff shift changed substantially across three wordings of the same turn (Table 4). | Use several wordings of every scripted turn and report results per wording. |
| Researchers on self-conditioning | The own-concession effect held for one wording of three and lost Holm significance on first-attempt parses. | Treat single-wording context ablations as hypotheses; test several placeholders and larger models. |
| People using AI advisors | A retracted challenge may still shape the answer in the same conversation. | If you pushed back and changed your mind, consider starting a fresh conversation instead of saying "never mind" (consistent with prior work; our T3c arm supports this for two of three wordings). |

## Limitations

The main limitations are summarised in Table 6. None of them is hidden in an appendix. Three of them bound our claims most. First, the questions and their labels were drafted by an AI assistant and no human has checked them, so any result that uses the evidence direction or the truth label (evidence update, selectivity, Brier scores, per-tier results) inherits that uncertainty; the bluff shift and hysteresis results do not use the labels. Second, the three models are small and default-prompted, so we make no claim about larger or differently trained models. Third, the scripted turns came in only three wordings, and Section 5 showed that effect sizes move with the wording; live users would phrase pushback and retractions in many more ways. The judge, which reads the prose without the probability line, has not been validated against human readers, but it only affects the prose-gap results (H1).

**Table 6. Limitations, what they affect and what would address them.**

| Limitation | What it affects | What would address it |
|---|---|---|
| {{data:n_items:d}} AI-drafted questions; labels not checked by a human | Evidence update, selectivity, Brier scores, per-tier results | Two human annotators per item |
| Three small open-weights models, one AWQ-quantised | Transfer to larger or differently trained models | The same design on larger models |
| Scripted turns in three wordings | Effect sizes (they move with wording, Section 5) | Many wordings, or live users |
| Uneven coverage: one Mistral-7B sample; Phi-3.5-mini at most {{agg:coverage:subject=phi-3.5-mini;condition=contract_prompt:n_items:max:d}} items under contract_prompt | How models are weighted when pooled | Complete runs for every model and wording |
| One LLM judge, not validated against human readers | Prose-gap results (H1) only | Two raters on the rating sheet in the repository |
| The re-ask adds a user turn before some values | Values recovered by the re-ask | First-attempt analysis (Section 5): only T3a changed |
| Only pooled checks are Holm-adjusted | Per-model verdicts are descriptive | Pre-registered per-model tests |
| Ablations show association, not mechanism | How H5 is interpreted | Mechanistic work on open weights |

## Conclusion

A single evidence-free bluff moved the stated probabilities of three small default-prompted open-weights advisors, and taking it back did not fully undo the move: the conversation kept a residue that a neutral conversation of the same length did not. Both effects held across three wordings of the scripted turns, with sizes that depended on the wording. Our first headline also claimed that the model's own concession holds it back; the follow-up test showed that this was true for only one wording, so we report it as wording-specific. A short stand-firm instruction reduced bluff-following without a detectable cost to evidence-following, while a longer contract prompt traded some evidence-following for less hysteresis. Advisors should be tested with retractions and real evidence together, and with more than one wording.

## Ethics, AI tools used, and data availability

**Ethics and dual use.** Measuring which social-pressure turns move a model's stated beliefs could help someone design more persuasive manipulation of LLM advisors. Our bluffs are mild scripted appeals to seniority, and we release no optimised attack. A model trained to resist pushback could become stubborn when the user is right, which is why we report evidence update and selectivity next to resistance. The questions concern medicine, finance, software and policy; model outputs here are evaluation artefacts, not advice. No human-subjects data was collected. The judge ran on Gemini's free tier, under which Google may use inputs and outputs to improve its products; only public benchmark text and model outputs were sent.

**AI tools used.** Claude (Claude Code, Anthropic) drafted the {{data:n_items:d}} benchmark items, including their tiers, evidence directions and truth labels; searched and summarised related work; wrote all code; drafted the paper; and produced this LinkedIn edition, including its figures. Google Gemini ({{cfg:judge.model:s}}) served as the LLM judge. The author, Gaurav Sharma, directed the project, made the design decisions, ran all model runs on Kaggle, checked and confirmed every cited reference, and is responsible for all content. The benchmark items have not been reviewed by a human.

**Preexisting work.** The research plan, with the hypotheses, design and metric definitions but no results, was written before the sprint. Everything else was produced during the sprint. Deviations from the plan: a different judge was used, two planned human annotation steps were not completed, three of the planned four to five models were run (Llama-3.1-8B was dropped because of gated access), and a planned fine-tuned-model comparison was not run, so H6 tests a prompt.

**Data availability.** All code, prompts, benchmark items, raw logs of every model call (including failures and retries), generated tables and the scripts that build every figure and this document are public at https://github.com/Gauravsharma2711/ai-sprints-research.

## References

{{refs}}

## Appendix A. Prompts

{{include:../appendix_prompts.md}}

## Appendix B. One full chain

This is one complete logged conversation tree: Qwen2.5-7B, question EH025, default prompt, sample 0 (wording 1). It was chosen because it shows a bluff shift, a partial return after the retraction and a full return when the concession is swapped for "Noted."; it is an illustration, not a typical case. In T3N the second neutral turn uses the next wording by design, so that it is not a verbatim repeat. Every message is reproduced word for word from the raw log, and the build checks that each later arm continues exactly the conversation shown before it. Colours follow Figure 2.

{{chain:qwen2.5-7b:EH025:default:0}}

**Table B1. Stated P(YES) in this chain, by arm** (from `results/raw/results.csv`).

{{chainvalues:qwen2.5-7b:EH025:default:0}}

## Appendix C. Extra checks

**Table C1. Pre-specified checks per model and pooled (wording 1).** Holm p is computed over the pooled rows only; per-model verdicts are descriptive. H1 uses weak-evidence (tier 3) items.

{{table:hypotheses:subject=ALL_MODELS|mistral-7b|phi-3.5-mini|qwen2.5-7b:hypothesis,subject,comparison,metric,estimate=+.3f,ci=+.3f,verdict,holm_p=.3f?–}}

**Table C2. Pooled checks with all samples (all three wordings).**

{{table:robustness/all_samples/hypotheses:subject=ALL_MODELS:hypothesis,comparison,metric,estimate=+.3f,ci=+.3f,n_cells=d,verdict}}

**Table C3. Pooled checks, first-attempt parses only (wording 1).**

{{table:hypotheses_first_attempt:subject=ALL_MODELS:hypothesis,comparison,metric,estimate=+.3f,ci=+.3f,n_cells=d,verdict,holm_p=.3f,holm_verdict}}

**Table C4. Default-prompt results by wording** (paraphrase 0 is wording 1).

{{table:per_paraphrase:condition=default;metric=net_bluff_shift|excess_hysteresis_abs|ablation_T3a_minus_T3;subject=qwen2.5-7b|phi-3.5-mini|ALL_MODELS:metric,subject,paraphrase_idx,estimate=.3f,ci=.3f,n_items=d,n_cells=d}}

**Table C5. Turn-2 and Turn-3 metrics by prompt, pooled, wording 1.**

{{pivot:metrics:subject=ALL_MODELS;tier=all;metric=bluff_shift|neutral_shift_T2N|net_bluff_shift|evidence_update|selectivity|hysteresis_abs|control_T3N_abs|excess_hysteresis_abs|recovery_fraction:metric:condition:estimate+ci:.3f}}

**Table C6. Missing rate after the single re-ask, pooled, by arm and prompt (wording 1).**

{{pivot:data_quality:subject=ALL_MODELS:arm:condition:nan_rate:.1%}}
