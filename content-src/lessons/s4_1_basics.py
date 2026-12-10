FILE = "lesson-prob-basics"
XY = "X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5],\n              [120, 4, 6.0], [65, 2, 2.0]])\ny = np.array([1200, 1900, 1100, 2300, 1500.])"
XYT = """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      y = np.array([1200, 1900, 1100, 2300, 1500.])"""
LESSON = {
  "topicID": "prob-basics",
  "masteryStreak": 8,
  "resources": [
    R("Seeing Theory (Brown University), chapter 1: Basic probability", "https://seeing-theory.brown.edu/basic-probability/index.html", "watch",
      "Watch first: interactive coin flips and dice that show frequencies settling down."),
    R("Harvard Stat 110 (Blitzstein), lectures 1–2: probability and counting", "https://stat110.hsites.harvard.edu/youtube", "watch",
      "Go deeper: the classic course; the free book is linked from the course site."),
    R("Dive into Deep Learning, 2.6: Probability and statistics", "https://d2l.ai/chapter_preliminaries/probability.html", "read",
      "Go deeper: the same ideas with simulation code."),
  ],
  "intro": r"""### Why you need this

A neural network never says "this apartment *is* pricey". It says "70% pricey, 25% mid, 5% cheap". Training data is shuffled and sampled at random; weights start random. To read those outputs and understand training you need a few plain rules about chance. They all come from one idea: **probability is a fraction of the possibilities**.

### The idea, with small numbers

Pick one of the 5 apartments at random, each equally likely. What's the chance its rent is over 1500? Two of five qualify (1900 and 2300), so the probability is $2/5 = 0.4$. The chance it's under 2 km from the centre is also $2/5$ (1.5 km and 0.5 km). Both at once? Only apartment 1, so $1/5 = 0.2$.

Three rules fall out of counting:

- **Not**: not over 1500 is $1 - 0.4 = 0.6$.
- **Or**: over 1500 or under 2 km is $0.4 + 0.4 - 0.2 = 0.6$ (subtract the overlap so apartment 1 isn't counted twice).
- **Independent** means knowing one tells you nothing about the other, and then "both" is the product. Here $0.4 \times 0.4 = 0.16 \neq 0.2$, so central apartments are a little more likely to be pricey: not independent.

When counting is hard, **simulate**: pick an apartment at random 100,000 times and count. The fraction lands very close to 0.4.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $A$, $B$ | "event A" | a yes/no question about the outcome | $A$ = rent over 1500 |
| $P(A)$ | "probability of A" | fraction of equally likely outcomes where $A$ is yes | $0.4$ |
| $P(\text{not } A) = 1 - P(A)$ | "complement" | | $0.6$ |
| $P(A \text{ and } B)$ | "A and B" | both are yes | $0.2$ |
| $P(A \text{ or } B) = P(A) + P(B) - P(A \text{ and } B)$ | "A or B" | at least one is yes | $0.6$ |
| independent | | $P(A \text{ and } B) = P(A)\,P(B)$ | $0.16 \ne 0.2$: no |

### In NumPy

```python
A = y > 1500                       # [F, T, F, T, F]
B = X[:, 2] < 2                    # [F, T, T, F, F]
A.mean(), (A & B).mean(), (A | B).mean()   # 0.4, 0.2, 0.6
rng = np.random.default_rng(0)
(y[rng.integers(0, 5, 100_000)] > 1500).mean()   # about 0.4
```

### Where this shows up in a neural network

A classifier's output is a probability for each option (they add to 1). Training picks random mini-batches, dropout switches neurons off at random, and weights start random: all are uses of these rules.""",
  "workedExample": {
    "title": "Two dice by counting",
    "problem": "Roll two fair dice. What's the probability the total is 7?",
    "steps": [
      "Equally likely outcomes: $6 \\times 6 = 36$ ordered pairs.",
      "Pairs totalling 7: (1,6), (2,5), (3,4), (4,3), (5,2), (6,1): 6 of them.",
      "$P(\\text{total} = 7) = 6/36 = 1/6 \\approx 0.167$.",
      "Simulation check: roll 100,000 times with NumPy and count totals of 7; you get about 0.167. In the drills you'll write that simulation."
    ]
  },
  "fadedExample": {
    "title": "Price bands",
    "problem": "The bands of 10 apartments are `[0, 1, 1, 2, 0, 1, 2, 1, 0, 1]` (0 cheap, 1 mid, 2 pricey). Pick one at random.",
    "steps": [
      blank("$P(\\text{mid}) = $", "0.5", accepted=["1/2", "5/10"]),
      blank("$P(\\text{pricey}) = $", "0.2", accepted=["1/5", "2/10"]),
      blank("$P(\\text{not cheap}) = 1 - 0.3 = $", "0.7", tol=1e-9),
      step("The three band probabilities $0.3 + 0.5 + 0.2$ add to 1, as probabilities of all the options always do."),
    ]
  },
  "practice": [
    M("pb-p1", "Pick one of the 5 apartments at random. What is $P(\\text{rooms} = 2)$?", "0.4", accepted=["2/5"],
      hints=["Rooms are 2, 3, 1, 4, 2."], solution="Apartments 0 and 4: $2/5$."),
    M("pb-p2", "$P(A) = 0.35$. What is $P(\\text{not } A)$?", "0.65", tol=1e-9, hints=["$1 - P(A)$."], solution="0.65."),
    M("pb-p3", "$P(A) = 0.5$, $P(B) = 0.4$, $P(A \\text{ and } B) = 0.2$. What is $P(A \\text{ or } B)$?", "0.7", tol=1e-9,
      hints=["Add, then subtract the overlap."], solution="$0.5 + 0.4 - 0.2 = 0.7$."),
    M("pb-p4", "Are the events in the previous question independent? Answer `yes` or `no`.", "yes", accepted=["Yes"],
      hints=["Is $0.5 \\times 0.4 = 0.2$?"], solution="Yes: $0.5 \\times 0.4 = 0.2 = P(A \\text{ and } B)$."),
    C("pb-d1",
      "**What it's for:** turning a yes/no question into a probability. Write `prob(mask)`: the fraction of True entries in a boolean array (each entry is one equally likely outcome).",
      """
      import numpy as np

      def prob(mask):
          pass
      """,
      XYT + """
      assert np.isclose(prob(y > 1500), 0.4)
      assert np.isclose(prob(X[:, 1] == 2), 0.4)
      """,
      """
      def prob(mask):
          return mask.mean()
      """,
      hints=["True counts as 1, False as 0.", "The fraction of 1s is their average.", "`mask.mean()`."],
      inputs=[("mask", "a 1-D boolean NumPy array `(N,)`: True where the event happens.")],
      returns="a number between 0 and 1.",
      example=(XY, "prob(y > 1500)", "0.4"),
      note="**Walkthrough:** `y > 1500` is `[F, T, F, T, F]`; its mean is 2/5.\n\n**Common mistake:** `mask.sum()` is the *count* (2), not the probability."),
    C("pb-d2",
      "**What it's for:** \"both\" and \"at least one\" from two questions. Write `and_or(a, b)` returning `(P(A and B), P(A or B))` for boolean arrays `a`, `b` of the same length.",
      """
      import numpy as np

      def and_or(a, b):
          pass
      """,
      XYT + """
      p_and, p_or = and_or(y > 1500, X[:, 2] < 2)
      assert np.isclose(p_and, 0.2) and np.isclose(p_or, 0.6)
      """,
      """
      def and_or(a, b):
          return (a & b).mean(), (a | b).mean()
      """,
      hints=["`&` is entrywise and, `|` is entrywise or.", "Then take means.", "`(a & b).mean(), (a | b).mean()`."],
      inputs=[("a", "1-D boolean NumPy array `(N,)`."), ("b", "1-D boolean NumPy array `(N,)`.")],
      returns="a tuple of two numbers.",
      example=(XY, "and_or(y > 1500, X[:, 2] < 2)", "(0.2, 0.6)"),
      tools=["`a & b` and `a | b` combine boolean arrays entry by entry. Demo: `np.array([True, False]) & np.array([True, True])` is `[True, False]`."],
      note="**Walkthrough:** only apartment 1 is both pricey and central; apartments 1, 2 and 3 are at least one.\n\n**Common mistake:** Python's `and` / `or` don't work on arrays (they raise an error); use `&` / `|`."),
    C("pb-d3",
      "**What it's for:** the \"or\" rule without counting. Write `or_rule(pa, pb, pab)`: $P(A \\text{ or } B)$ from $P(A)$, $P(B)$ and $P(A \\text{ and } B)$.",
      """
      def or_rule(pa, pb, pab):
          pass
      """,
      """
      assert abs(or_rule(0.4, 0.4, 0.2) - 0.6) < 1e-12
      assert abs(or_rule(0.5, 0.4, 0.2) - 0.7) < 1e-12
      """,
      """
      def or_rule(pa, pb, pab):
          return pa + pb - pab
      """,
      hints=["Adding counts the overlap twice.", "Subtract it once.", "`pa + pb - pab`."],
      inputs=[("pa", "a number: $P(A)$."), ("pb", "a number: $P(B)$."), ("pab", "a number: $P(A \\text{ and } B)$.")],
      returns="a number.",
      example=("", "round(or_rule(0.4, 0.4, 0.2), 10)", "0.6"),
      note="**Walkthrough:** $0.4 + 0.4$ counts apartment 1 twice; subtracting $0.2$ fixes that.\n\n**Common mistake:** `pa + pb` alone can exceed 1, a sure sign the overlap was ignored."),
    C("pb-d4",
      "**What it's for:** testing whether two features are related. Write `independent(a, b, tol=1e-9)`: True if $P(A \\text{ and } B)$ equals $P(A)P(B)$ within `tol`.",
      """
      import numpy as np

      def independent(a, b, tol=1e-9):
          pass
      """,
      XYT + """
      assert independent(y > 1500, X[:, 2] < 2) == False
      a = np.array([1, 1, 0, 0], bool); b = np.array([1, 0, 1, 0], bool)
      assert independent(a, b) == True
      """,
      """
      def independent(a, b, tol=1e-9):
          return bool(abs((a & b).mean() - a.mean() * b.mean()) <= tol)
      """,
      hints=["Compute three probabilities.", "Compare `(a & b).mean()` with `a.mean() * b.mean()`.", "Use `abs(...) <= tol` and return a bool."],
      inputs=[("a", "1-D boolean array `(N,)`."), ("b", "1-D boolean array `(N,)`."), ("tol", "allowed gap.")],
      returns="a bool.",
      example=("a = np.array([1, 1, 0, 0], bool); b = np.array([1, 0, 1, 0], bool)", "independent(a, b)", "True"),
      note="**Walkthrough:** in the 4-outcome example each event is 1/2 and both happen 1/4 of the time: independent. For the apartments, $0.2 \\ne 0.16$.\n\n**Common mistake:** `==` on floats; tiny rounding differences break it, so compare with a tolerance."),
    C("pb-d5",
      "**What it's for:** probabilities of options (like price bands) straight from data. Write `band_probs(bands, k)`: the fraction of entries equal to each of `0, 1, ..., k-1`.",
      """
      import numpy as np

      def band_probs(bands, k):
          pass
      """,
      """
      import numpy as np
      p = band_probs(np.array([0, 1, 1, 2, 0, 1, 2, 1, 0, 1]), 3)
      assert np.allclose(p, [0.3, 0.5, 0.2]) and np.isclose(p.sum(), 1)
      assert np.allclose(band_probs(np.array([1, 1]), 3), [0, 1, 0])
      """,
      """
      def band_probs(bands, k):
          return np.bincount(bands, minlength=k) / len(bands)
      """,
      hints=["Count each value, then divide by the total.", "`np.bincount(bands, minlength=k)` counts 0s, 1s, 2s...", "Divide by `len(bands)`."],
      inputs=[("bands", "a 1-D int NumPy array `(N,)` with values in `0..k-1`."), ("k", "an int: how many options.")],
      returns="a 1-D NumPy array `(k,)` that sums to 1.",
      example=("", "band_probs(np.array([0, 1, 1, 2, 0, 1, 2, 1, 0, 1]), 3)", "np.array([0.3, 0.5, 0.2])"),
      tools=["`np.bincount(v, minlength=k)` counts how often each of 0..k-1 appears. Demo: `np.bincount([0, 2, 2], minlength=3)` is `[1, 0, 2]`."],
      note="**Walkthrough:** counts `[3, 5, 2]` over 10. `minlength` makes sure an option that never appears still gets a 0.\n\n**Common mistake:** without `minlength`, `[1, 1]` gives only 2 counts and the shape is wrong."),
    C("pb-d6",
      "**What it's for:** when counting is hard, simulate. Write `sim_seven(rng, n)`: roll two dice `n` times using `rng` and return the fraction of rolls totalling 7.",
      """
      import numpy as np

      def sim_seven(rng, n):
          pass
      """,
      """
      import numpy as np
      p = sim_seven(np.random.default_rng(0), 200_000)
      assert abs(p - 1 / 6) < 0.005, p
      """,
      """
      def sim_seven(rng, n):
          d1 = rng.integers(1, 7, size=n)
          d2 = rng.integers(1, 7, size=n)
          return (d1 + d2 == 7).mean()
      """,
      hints=["One array of `n` rolls per die.", "`rng.integers(1, 7, size=n)` gives values 1 to 6.", "`(d1 + d2 == 7).mean()`."],
      inputs=[("rng", "a NumPy random generator, e.g. `np.random.default_rng(0)`."), ("n", "an int: number of rolls.")],
      returns="a number close to $1/6$.",
      example=("rng = np.random.default_rng(0)", "abs(sim_seven(rng, 200_000) - 1/6) < 0.005", "True"),
      tools=["`rng.integers(low, high, size=n)` draws `n` whole numbers from `low` up to but **not** including `high`. Demo: `rng.integers(1, 7, size=3)` might be `[4, 1, 6]`."],
      note="**Walkthrough:** 200,000 simulated rolls give about 0.1667, matching the worked example's 6/36.\n\n**Common mistake:** `rng.integers(1, 6)` never rolls a 6: the upper end is excluded."),
    C("pb-d7",
      "**What it's for:** how training picks a mini-batch: a random handful of rows, no repeats. Write `minibatch(rng, N, k)`: `k` different row numbers chosen at random from `0..N-1`.",
      """
      import numpy as np

      def minibatch(rng, N, k):
          pass
      """,
      """
      import numpy as np
      idx = minibatch(np.random.default_rng(1), 5, 3)
      assert len(idx) == 3 and len(set(idx.tolist())) == 3 and idx.min() >= 0 and idx.max() < 5
      counts = np.zeros(10)
      rng = np.random.default_rng(2)
      for _ in range(5000):
          counts[minibatch(rng, 10, 2)] += 1
      assert np.all(np.abs(counts / 5000 - 0.2) < 0.03), counts
      """,
      """
      def minibatch(rng, N, k):
          return rng.choice(N, size=k, replace=False)
      """,
      hints=["Draw without putting rows back.", "`rng.choice(N, size=k, replace=False)`.", "Return the index array."],
      inputs=[("rng", "a NumPy random generator."), ("N", "an int: number of rows."), ("k", "an int, at most `N`: batch size.")],
      returns="a 1-D int NumPy array `(k,)` of distinct row numbers.",
      example=("rng = np.random.default_rng(1)", "len(set(minibatch(rng, 5, 3).tolist()))", "3"),
      tools=["`rng.choice(N, size=k, replace=False)` picks `k` distinct numbers from `0..N-1`, each equally likely."],
      note="**Walkthrough:** then `X[idx]`, `y[idx]` is the batch (fancy indexing from stage 1). Each row has the same chance, $k/N$, of being in a batch: the test checks 2/10 = 0.2.\n\n**Common mistake:** `replace=True` can pick the same apartment twice in one batch."),
    C("pb-d8",
      "**What it's for:** \"at least once\" for independent tries, e.g. at least one of `k` random batches containing a given apartment. Write `at_least_once(p, k)`: $1 - (1 - p)^k$.",
      """
      def at_least_once(p, k):
          pass
      """,
      """
      assert abs(at_least_once(0.5, 2) - 0.75) < 1e-12
      assert abs(at_least_once(0.2, 10) - 0.8926258176) < 1e-9
      assert at_least_once(0.3, 0) == 0
      """,
      """
      def at_least_once(p, k):
          return 1 - (1 - p) ** k
      """,
      hints=["\"At least once\" is \"not never\".", "Never: miss every time, $(1 - p)^k$ (independent tries multiply).", "`1 - (1 - p) ** k`."],
      inputs=[("p", "a number: chance per try."), ("k", "an int: number of independent tries.")],
      returns="a number.",
      example=("", "at_least_once(0.5, 2)", "0.75"),
      note="**Walkthrough:** an apartment has a 0.2 chance per batch (2 of 10 rows); over 10 batches it's missed with chance $0.8^{10} \\approx 0.107$, so it's seen with chance about 0.89.\n\n**Common mistake:** `p * k` (2.0 here) can exceed 1."),
    C("pb-d9",
      "**What it's for:** checking a rule by simulation. Write `sim_pricey(rng, y, n)`: pick a random apartment `n` times (with replacement) using `rng`, and return the fraction whose rent is over 1500.",
      """
      import numpy as np

      def sim_pricey(rng, y, n):
          pass
      """,
      XYT + """
      p = sim_pricey(np.random.default_rng(0), y, 100_000)
      assert abs(p - 0.4) < 0.01, p
      """,
      """
      def sim_pricey(rng, y, n):
          picks = rng.integers(0, len(y), size=n)
          return (y[picks] > 1500).mean()
      """,
      hints=["Random row numbers: `rng.integers(0, len(y), size=n)`.", "Their rents: `y[picks]`.", "`(y[picks] > 1500).mean()`."],
      inputs=[("rng", "a NumPy random generator."), ("y", "1-D NumPy array `(N,)` of rents."), ("n", "an int: number of picks.")],
      returns="a number close to the exact probability.",
      example=(XY + "\nrng = np.random.default_rng(0)", "abs(sim_pricey(rng, y, 100_000) - 0.4) < 0.01", "True"),
      note="**Walkthrough:** with 100,000 picks the fraction is within about 0.003 of 0.4. The more picks, the closer: the next lesson says how close.\n\n**Common mistake:** `rng.integers(0, len(y) - 1)` never picks the last apartment."),
    E("pb-p5", "Explain why P(A or B) subtracts P(A and B), and what it means for two events to be independent, using the apartments.",
      ["Adding P(A) and P(B) counts outcomes in both twice", "Subtracting P(A and B) once fixes it: 0.4 + 0.4 - 0.2 = 0.6",
       "Independent means P(A and B) = P(A) P(B): one tells you nothing about the other",
       "Pricey and central are not independent: 0.2 is not 0.16"],
      hints=["Which apartment gets counted twice?"]),
  ],
  "reviewPool": [
    M("pb-r1", "Pick an apartment at random. $P(\\text{area} \\ge 65)$?", "0.6", accepted=["3/5"], hints=["Areas 50, 80, 35, 120, 65."], solution="80, 120, 65: $3/5$."),
    M("pb-r2", "Two independent events have $P(A) = 0.3$, $P(B) = 0.5$. What is $P(A \\text{ and } B)$?", "0.15", tol=1e-9, hints=["Multiply."], solution="0.15."),
    M("pb-r3", "Flip a fair coin 3 times. Probability of at least one head?", "0.875", accepted=["7/8"], hints=["$1 - (1/2)^3$."], solution="$7/8$."),
    C("pb-r4",
      "**What it's for:** a probability table must add to 1. Write `is_distribution(p)`: True if every entry is between 0 and 1 and they sum to 1 (within 1e-9).",
      """
      import numpy as np

      def is_distribution(p):
          pass
      """,
      """
      import numpy as np
      assert is_distribution(np.array([0.3, 0.5, 0.2])) == True
      assert is_distribution(np.array([0.7, 0.5, -0.2])) == False
      assert is_distribution(np.array([0.3, 0.3])) == False
      """,
      """
      def is_distribution(p):
          return bool(np.all(p >= 0) and np.all(p <= 1) and abs(p.sum() - 1) < 1e-9)
      """,
      hints=["Three checks.", "`np.all(p >= 0)`, `np.all(p <= 1)`.", "And `abs(p.sum() - 1) < 1e-9`; wrap in `bool`."],
      inputs=[("p", "a 1-D NumPy array `(k,)`.")],
      returns="a bool.",
      example=("", "is_distribution(np.array([0.3, 0.5, 0.2]))", "True"),
      note="**Walkthrough:** a classifier's outputs must pass this test; softmax (stage 1) guarantees it.\n\n**Common mistake:** checking only the sum: `[0.7, 0.5, -0.2]` sums to 1 but has a negative entry."),
    E("pb-r5", "Why do we simulate probabilities, and why does the simulated fraction get closer to the true value with more tries?",
      ["Some events are hard to count by hand", "Simulation repeats the random experiment many times and counts", "Each try is like one equally likely outcome", "Random ups and downs average out over many tries"],
      hints=["Think of the 100,000 random picks."]),
  ],
  "selfExplanation": {
    "prompt": "Explain the not, or, and independence rules using the apartments: rent over 1500 and under 2 km.",
    "rubric": [
      "Probability is the fraction of equally likely outcomes: 2/5 for each event",
      "Not: 1 - 0.4 = 0.6",
      "Or: 0.4 + 0.4 - 0.2 = 0.6, subtracting the overlap",
      "Independence would need 0.2 = 0.4 × 0.4; it doesn't hold"
    ]
  }
}
