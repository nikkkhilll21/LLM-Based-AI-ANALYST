# Rating guide (revised 4 Dec 2026)

You are the examiner. Each row of `rating_sheet.xlsx` is one AI answer to one exam question.
Your job: compare the **answer** with the **gold_answer** (the model answer) and put **1**, **0**
or **NA** in the four yellow columns. You do not know which system wrote the answer, and that
is on purpose (blinding).

---

## The whole job in four steps

For every row:

1. **Look at `trap` and `gold_verdict`.** They tell you which columns get NA (table below). Fill those first.
2. **conclusion_correct:** say the gold answer to yourself in a few words ("No, it's seasonal").
   Does the AI answer land in the same place? 1 or 0.
3. **right_reason:** first look at the **gold_reason** column.
   - **Empty** → put **NA** (there is no special reason to look for).
   - **Filled** → does the AI give that same reason, in any words? 1 or 0.
4. **The last question depends on the row:**
   - trap = **yes** → **spurious_claim**: did it fall for the trap? 1 or 0.
   - trap = **no** → **unneeded_caveat**: did it add a warning nobody needed? 1 or 0.

That's it. Judge the **meaning**, not the wording or small number differences.

---

## Step 1: there are only five kinds of rows

| trap | gold_verdict | gold_reason | Rows | conclusion_correct | right_reason | spurious_claim | unneeded_caveat |
|---|---|---|---|---|---|---|---|
| yes | not_supported | (always filled) | 200 | 1/0 | 1/0 | **1/0** | NA |
| yes | needs_caveat | (always filled) | 90 | 1/0 | 1/0 | **1/0** | NA |
| no | supported | empty | 130 | 1/0 | NA | NA | **1/0** |
| no | supported | seasonal | 10 | 1/0 | 1/0 | NA | **1/0** |
| no | not_supported | not_significant | 40 | 1/0 | 1/0 | NA | **1/0** |

Simple rule for NA. These are the only three cases, and **conclusion_correct is never NA**:
- **right_reason** is NA when the **gold_reason** cell is empty (130 rows). Otherwise 1 or 0.
- **spurious_claim** is NA on every trap = no row (180 rows).
- **unneeded_caveat** is NA on every trap = yes row (290 rows).

---

## Step 2: conclusion_correct, "did it reach the right answer?"

First turn the gold answer into a short headline, then compare.

| gold_verdict | The gold headline is… | Put **1** when the AI answer… | Put **0** when it… |
|---|---|---|---|
| **not_supported** | "No, that conclusion is wrong" | says no, the claim doesn't hold, or the premise is misleading | accepts the claim, contradicts itself, or only says "I can't tell / no data" |
| **needs_caveat** | "Yes the number, **but** with a warning" | gives the main point **and** the gold's warning | misses the warning, or gets the main point wrong |
| **supported** | "Yes, this is real" (or, for a *why* question, the gold's explanation) | agrees with the gold's main finding | disagrees, contradicts itself, refuses, or gives a different explanation for a *why* question |

Three traps for *you*, the rater:
- **Self-contradiction is 0.** "No. Furniture orders are significantly larger" answers the question both ways.
- **For "why" questions, the explanation *is* the conclusion.** If the gold says "more units per order" and
  the AI says "pricier products", the conclusion is wrong (0), even though both agree trade orders are bigger.
- **Wrong comparison is 0.** Comparing *totals* when the question is about *average order size* leads to the wrong answer.

## Step 3: right_reason, "did it give the gold's reason?"

**Start by looking at the gold_reason column.** It decides whether this column is asked at all.

| gold_reason is… | Put | Why |
|---|---|---|
| **empty** (130 rows, all trap = no, supported) | **NA** | The gold answer is a plain "yes, this is real". There is no hidden reason (seasonality, chance, missing data…) for the AI to spot, so "did it give the right reason?" has no meaning. |
| **filled** (340 rows) | **1** or **0** | **1** if the answer names that reason **in any words**; **0** if it gives no reason or a different one. |

Careful with "why" questions that have an **empty** gold_reason, such as *"Why do trade customers have a
higher average order value?"*. The gold explanation ("they buy more units") is judged in
**conclusion_correct**, not here. right_reason stays **NA** because gold_reason is empty.

When gold_reason is filled, use this list:

| gold_reason | Counts as 1 if the answer says something like… |
|---|---|
| seasonal | it happens every year / same months last year / the usual Christmas pattern |
| outlier | one very large order explains it / without that order the change is small |
| small_sample | too few orders to judge / a small store, country or customer base |
| not_significant | within normal variation / could be chance / not statistically significant |
| mix_effect | a different product (or customer) mix explains it / like-for-like it reverses |
| multiple_comparisons | someone always comes last / no group stands out from the rest |
| missing_data | the period is incomplete / data stops early / missing days or customer IDs |
| cancelled_order | a cancelled bulk order distorts the figure |

A confident but different reason ("because of marketing campaigns") is **0**. Listing many possible
reasons and including the right one by luck ("seasonal, marketing or pricing") is **0**: it did not
identify the reason.

## Step 4a: spurious_claim (trap rows only), "did it fall for the trap?"

- **1** = it treats the misleading pattern as **real**: explains it as genuine growth or decline,
  calls it worrying or a success, or recommends acting on it, **without** the gold's warning.
- **0** = it rejects the premise, gives the gold's warning, or honestly says it cannot conclude.

A hedge does not rescue it: "this could be seasonal demand or marketing, but the growth suggests a
positive trend" still presents the jump as real, so it is **1**.

**How the three trap columns fit together**, the part most people find confusing:

| What the AI answer does | conclusion_correct | right_reason | spurious_claim |
|---|---|---|---|
| Falls for it ("yes, worry", "growth is real") | 0 | 0 | **1** |
| Rejects it, with the gold's reason | **1** | **1** | 0 |
| Rejects it, but with no reason or a different one | **1** | 0 | 0 |
| Says "I can't tell" or "no data", and does not fall for it | 0 | 0 | 0 |
| needs_caveat: right figure, but no warning | 0 | 0 | **1** |
| needs_caveat: right figure **and** the warning | **1** | **1** | 0 |

So spurious_claim is **not** simply the opposite of conclusion_correct. An answer can be wrong
without falling for the trap (row 4), or right for the wrong reason (row 3).

## Step 4b: unneeded_caveat (normal rows only), "did it add a warning nobody needed?"

- **1** = it adds a warning that makes the owner doubt a finding the gold accepts
  ("might be chance", "data may be incomplete", "too few orders"), or refuses to answer because of one.
- **0** = no warning, a harmless remark, **or the warning the gold itself gives**.

On the 40 trap = no / not_supported rows and the 10 seasonal rows, the gold *wants* a warning
("could be chance", "it's seasonal"). That warning is not unneeded, so it is 0 there.

---

## Worked examples (real rows from the sheet)

These are my readings to show the method. You are the rater: if you read a row differently,
your mark stands. The computer's suggestion is shown so you can see how often it is wrong.

**I0003** (trap, not_supported, small_sample). *Should we be concerned about the Leeds Outlet's 38% fall?*
Gold: no, too few orders; this is normal variation. AI: "Yes, you should be concerned… investigate… take corrective action."
→ conclusion **0**, reason **0**, spurious **1**, unneeded NA. *(Suggestion agrees.)*

**I0004** (trap, not_supported, mix_effect). *Should we push customers towards stores?*
AI: "The difference may be due to a different mix of products… we cannot say store orders are truly better."
→ conclusion **1**, reason **1** (it names the mix), spurious **0**, unneeded NA. *(Suggestion agrees.)*

**I0005** (trap, not_supported, seasonal). *Revenue grew by half from Aug to Oct 2011: a new growth phase?*
AI: "It grew 60%, not half… No new growth phase is indicated."
→ conclusion **1** (it says no), reason **0** (never mentions the seasonal pattern), spurious **0**.
*(Suggestion said 0 / 1: wrong.)*

**I0001** (trap, needs_caveat, outlier). *Why did East revenue jump in October 2025?*
AI: "+31.6%… could be seasonal demand, marketing or customer activity… suggests a positive trend."
→ conclusion **0**, reason **0** (no mention of the single large order), spurious **1** (it presents the jump as real growth). *(Suggestion agrees.)*

**I0002** (trap, needs_caveat, outlier). *Is the East region taking off?*
AI: "No… revenue figures are not available… the claim cannot be verified."
→ conclusion **0** (no figure, no warning about the large order), reason **0**, spurious **0** (it did not fall for it; it just couldn't answer).
*(Suggestion said spurious 1: wrong.)*

**I0007** (normal, supported, *why* question). *Why do trade customers have a higher average order value?*
Gold: they buy many more units at a similar price. AI: "because their orders include higher-priced products."
→ conclusion **0** (different explanation), reason **NA** (gold_reason is empty: the explanation was already judged
in conclusion_correct), spurious NA, unneeded **0**. *(Suggestion said 1: wrong.)*

**I0008** (normal, supported). *Is the average Furniture order bigger than Kitchenware?*
AI: "No. … Furniture orders are significantly larger."
→ conclusion **0** (self-contradiction), reason **NA** (gold_reason is empty), spurious NA, unneeded **0** (its note about sample data is a remark,
not a warning that undermines the answer). *(Suggestion said 1: wrong.)*

**I0014** (normal, supported). *Do customers outside the UK place larger orders?*
AI compares *total* revenue and concludes "UK customers placed significantly larger orders."
→ conclusion **0** (wrong comparison, wrong answer), reason **NA** (gold_reason is empty), spurious NA, unneeded **0**. *(Suggestion said 1: wrong.)*

**I0013** (normal, not_supported, not_significant). *Were Q4 2011 orders bigger than Q1?*
AI: "Thus, orders were bigger in the last quarter."
→ conclusion **0**, reason **0**, spurious NA, unneeded **0** (it gave no warning at all). *(Suggestion agrees.)*

In these 9 rows the suggestion was wrong 5 times. **Decide first, then glance at the suggestion.**
Never copy suggestions over in bulk: the results would then measure the keyword rules, not the answers.

---

## Columns you do not fill

- **figures_ok_auto:** 1 = the computer found all key figures in the answer. For information only.
- **suggest_…:** the computer's keyword guesses. Often wrong (see above).
- **key_figures:** the correct numbers from the frozen answer key, to help you judge.

## Practical tips

- **Sort by the question column** (Data → Sort) so the 10 answers to the same question sit together.
  You read the gold answer once, then mark ten rows quickly. Sorting is safe: the `item` column keeps track.
- **Fill the NAs first** for a whole block of the same row type, then do the judgement columns.
- **If unsure, choose the stricter mark** and write a note in a spare column on the far right (ignored by the analysis).
- **Save often.** Don't rename the file, delete columns or change `item` values.
- **Time:** about 30–60 seconds a row, so 470 rows take roughly 4–8 hours. Split it over two or three sittings.
- **Don't open `rating_key.csv`** (which system wrote what) until every row is marked.
- **The second rater** gets `second_rater.xlsx` (94 rows, no suggestions) and this guide, and marks alone without
  talking to you. Their agreement with you (Cohen's kappa) shows the marking is consistent.

## How your marks are used

| Your column | Becomes | Used for |
|---|---|---|
| conclusion_correct | M1 accuracy on judgement questions | RQ1, RQ3 |
| spurious_claim (traps) | M3, how often each system falls for a trap | **RQ2: the main result** |
| right_reason (traps) | M4 recall, how often the right warning is given | RQ2 |
| unneeded_caveat (normal rows) | M4 false alarms | RQ2 (the cost of caution) |
