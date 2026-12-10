# Lesson style guide

Every lesson teaches the way Rama Ramakrishnan (MIT 15.773 Hands-on Deep Learning) and Andrew Ng
(Coursera ML / DL Specializations) do: a real problem first, the idea on tiny numbers, notation last,
code straight away. Each topic has two layers: a **concept** layer and a **code** layer of drills.
The new style must never reduce coding. Full write-up and audit:
https://claude.ai/artifact/79AcsqnErV1ScW9Q4Wv3af

## Concept layer: the intro, in this order

Use these `###` headings in `intro`:

1. **Why you need this.** A situation from the running example the learner can't handle yet. No definitions.
2. **The idea, with small numbers.** A 3-row table, a length-4 array, a 2×2 matrix. Plain words, no new symbols.
3. **Naming it.** A notation card: a table with Symbol | Say it as | Means | In our example. Only this
   lesson's symbols, each tied to a number from step 2.
4. **In NumPy.** One to five lines, shapes in comments.
5. **Where this shows up in a neural network.** One or two sentences.
6. Optional **Cheat sheet** at the very end for reference tables (all the reshape tricks, etc.).

Keep the prose under about 250 words (tables and code don't count). Worked and faded examples use the
running example where it fits, write the shape at every step, and the faded blanks are the steps the
lesson just taught.

## Code layer: the drill ladder

Practice goes from easy to hard, about 12 problems: quick read-offs first, then code drills in three
rungs: reps (one line), combine (2 to 5 lines with earlier lessons), build (a real ML piece, ideally a part
of the rent network). Every code drill has:

- a prompt opening with `**What it's for:**` and one line tying it to the concept;
- `inputs`, `returns` and `example` (the build enforces these);
- `tools` with a tiny demo of any NumPy feature (`Demo: ... is ...`), not just its name;
- three `hints`: a nudge, the tool, nearly the answer;
- `note=` with `**Walkthrough:**` (line by line) and `**Common mistake:**`.

Set `masteryStreak` to about 8 so a learner sees most drills before finishing (until the app has its own
drills phase and Code gym).

## Notation rules

- Picture first, symbol second; no symbol from a later lesson unless the prompt defines it.
- Say which counting is used: maths from 1, NumPy from 0.
- Every prompt that names an array gives its shape.
- No later-stage jargon (logits, attention, embeddings, cross-entropy) without a plain definition right there.
- App-wide glossary: `N` examples, `d` features, `x` one example `(d,)`, `X` all examples `(N, d)`,
  `y` / `y_hat` truth / prediction, `w`, `b` weights and bias, `W` a layer's weights `(d_out, d_in)`,
  `(B, H, W)` image batches (image lessons only).

## Running examples

- **Apartment rents:** `X = [[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]]`
  (area m², rooms, km to centre), `y = [1200, 1900, 1100, 2300, 1500]`.
- **Tiny digits:** batches of 4×4 (or 28×28) images, shape `(B, H, W)`.
- **The rent network** from lesson 0: `W1 = [[20, 100, -50], [0, 0, -100], [10, 0, 0], [0, 50, 0]]`,
  `b1 = [200, 300, -600, -100]`, `w2 = [1, 1, 0.5, -1]`, `b2 = 0`; guesses `[1250, 2225, 1225, 2900, 1725]`.
- **Price bands** (0 cheap, 1 mid, 2 pricey) for anything that picks among options.

## Content

Original text only. Link the courses as "Go deeper" resources; never copy their slides, transcripts or exercises.

## Feed cards

Feed cards (`LearnNN/Content/Feed/feed-*.json`) follow the same rules: the rent table, lesson 0's network
and price bands as examples, tiny numbers, no undefined later-stage terms (a "Preview of stage N:" lead-in
plus a plain definition when a card must mention one). Mix intuition cards with code-reading quizzes
("what does this print?"). `feed_story.py` builds `feed-story.json` and runs every quiz's code to check
its answer; add new running-example cards there.
