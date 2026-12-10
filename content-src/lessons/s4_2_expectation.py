FILE = "lesson-prob-expectation"
A5 = "area = np.array([50, 80, 35, 120, 65.])\nrent = np.array([1200, 1900, 1100, 2300, 1500.])"
A5T = """
      import numpy as np
      area = np.array([50, 80, 35, 120, 65.])
      rent = np.array([1200, 1900, 1100, 2300, 1500.])"""
LESSON = {
  "topicID": "prob-expectation",
  "masteryStreak": 8,
  "resources": [
    R("Seeing Theory, chapter 1: Expectation and variance", "https://seeing-theory.brown.edu/basic-probability/index.html", "watch",
      "Watch first: drag the probabilities and watch the mean and spread move."),
    R("Harvard Stat 110, lectures on expectation and variance", "https://stat110.hsites.harvard.edu/youtube", "watch", "Go deeper."),
    R("Andrew Ng, Improving Deep Neural Networks, week 2: mini-batch gradient descent", "https://www.coursera.org/learn/deep-neural-network", "watch",
      "Go deeper: why small random batches give noisy but useful gradients (free to audit)."),
    R("Mathematics for Machine Learning, ch. 6.4: Summary statistics and independence", "https://mml-book.github.io/book/mml-book.pdf", "read", "Optional, more formal."),
  ],
  "intro": r"""### Why you need this

"Typical rent around here" is one number; how much rents vary is another. Training uses both all the time: the loss is an **average** of squared misses, and a mini-batch gradient is an average over a random handful of apartments, so it wobbles. How much it wobbles, and why bigger batches wobble less, is what **expectation** and **variance** answer.

### The idea, with small numbers

Pick one of the 5 apartments at random and call its rent $R$. $R$ is a **random variable**: a number that depends on chance. Its average over all equally likely outcomes is the **expected value**: $(1200 + 1900 + 1100 + 2300 + 1500)/5 = 1600$.

If outcomes aren't equally likely, weight them. A listing is cheap (rent 1000) with chance 0.3, mid (1600) with 0.5, pricey (2400) with 0.2: expected rent $0.3 \cdot 1000 + 0.5 \cdot 1600 + 0.2 \cdot 2400 = 1580$.

How far from 1600 is a typical apartment? The misses are $(-400, 300, -500, 700, -100)$; their squares average to 200000. That's the **variance**; its square root, about 447, is the **standard deviation**, back in rent units.

Averages behave nicely: add a 100 fee to every rent and the expected value rises by 100; raise every rent 10% and it rises 10%. The variance ignores the fee and grows by $1.1^2$.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $R$ | "R" | a random variable: a number that depends on chance | rent of a random apartment |
| $E[R] = \sum_i p_i r_i$ | "expected value of R" | probability-weighted average | 1600 (bands: 1580) |
| $\text{Var}(R) = E[(R - E[R])^2]$ | "variance" | average squared distance from the mean | 200000 |
| $\sigma = \sqrt{\text{Var}(R)}$ | "sigma", standard deviation | typical distance from the mean | about 447 |
| $E[aR + b] = aE[R] + b$ | "linearity" | | $\text{Var}(aR + b) = a^2\text{Var}(R)$ |

### In NumPy

```python
rent.mean(), rent.var(), rent.std()        # 1600.0, 200000.0, 447.2
v = np.array([1000, 1600, 2400]); p = np.array([0.3, 0.5, 0.2])
p @ v                                      # 1580.0
```

### Where this shows up in a neural network

The mean squared error is an expected value. The average of $k$ random apartments' gradients has the right expected value (the full gradient) but a spread that shrinks like $1/\sqrt{k}$: that's mini-batch training's trade-off between speed and noise.""",
  "workedExample": {
    "title": "Variance of the band rent",
    "problem": "Rent is 1000, 1600 or 2400 with probabilities 0.3, 0.5, 0.2. Find its variance and standard deviation.",
    "steps": [
      "Expected value (above): 1580.",
      "Distances from it: $-580$, $20$, $820$. Squares: 336400, 400, 672400.",
      "Weight by probability: $0.3 \\cdot 336400 + 0.5 \\cdot 400 + 0.2 \\cdot 672400 = 100920 + 200 + 134480 = 235600$.",
      "Standard deviation $\\sqrt{235600} \\approx 485.4$: a typical listing is about 485 away from 1580."
    ]
  },
  "fadedExample": {
    "title": "A fee and a raise",
    "problem": "Rent $R$ has $E[R] = 1600$, $\\text{Var}(R) = 200000$. The landlord charges $1.1R + 50$.",
    "steps": [
      blank("$E[1.1R + 50] = $", "1810", tol=1e-6),
      blank("$\\text{Var}(1.1R + 50) = 1.21 \\times 200000 = $", "242000", tol=1e-6),
      step("The 50 shifts every rent equally, so it changes the average but not the spread."),
    ]
  },
  "practice": [
    M("ex-p1", "A value is 0 with probability 0.75 and 4 with probability 0.25. Expected value?", "1", hints=["$0.75 \\cdot 0 + 0.25 \\cdot 4$."], solution="1."),
    M("ex-p2", "The rooms of the 5 apartments are 2, 3, 1, 4, 2. Expected rooms for a random apartment?", "2.4", tol=1e-9, hints=["Average."], solution="$12/5 = 2.4$."),
    M("ex-p3", "Values 0 and 4 with probabilities 0.75 and 0.25 have mean 1. Variance?", "3", hints=["$0.75 \\cdot 1 + 0.25 \\cdot 9$."], solution="$0.75 + 2.25 = 3$."),
    M("ex-p4", "$\\text{Var}(R) = 200000$. What is $\\text{Var}(2R)$?", "800000", hints=["$a^2 \\text{Var}(R)$."], solution="$4 \\times 200000 = 800000$."),
    C("ex-d1",
      "**What it's for:** the probability-weighted average. Write `expect(values, probs)`: $\\sum_i p_i v_i$.",
      """
      import numpy as np

      def expect(values, probs):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(expect(np.array([1000, 1600, 2400.]), np.array([0.3, 0.5, 0.2])), 1580)
      assert np.isclose(expect(np.array([1200, 1900, 1100, 2300, 1500.]), np.full(5, 0.2)), 1600)
      """,
      """
      def expect(values, probs):
          return probs @ values
      """,
      hints=["Multiply matching entries and add.", "That's a dot product.", "`probs @ values`."],
      inputs=[("values", "1-D NumPy array `(k,)`: possible values."), ("probs", "1-D NumPy array `(k,)`: their probabilities (sum to 1).")],
      returns="a number.",
      example=("", "expect(np.array([1000, 1600, 2400.]), np.array([0.3, 0.5, 0.2]))", "1580.0"),
      note="**Walkthrough:** $300 + 800 + 480$. With equal probabilities it's the plain mean.\n\n**Common mistake:** `values.mean()` ignores the probabilities."),
    C("ex-d2",
      "**What it's for:** spread around the average. Write `variance(values, probs)`: $\\sum_i p_i (v_i - \\mu)^2$ where $\\mu$ is the expected value.",
      """
      import numpy as np

      def variance(values, probs):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(variance(np.array([1000, 1600, 2400.]), np.array([0.3, 0.5, 0.2])), 235600)
      assert np.isclose(variance(np.array([0., 4.]), np.array([0.75, 0.25])), 3)
      """,
      """
      def variance(values, probs):
          mu = probs @ values
          return probs @ (values - mu) ** 2
      """,
      hints=["Expected value first.", "Squared distances: `(values - mu) ** 2`.", "Weight and add: `probs @ (values - mu) ** 2`."],
      inputs=[("values", "`(k,)` NumPy array."), ("probs", "`(k,)` NumPy array summing to 1.")],
      returns="a number.",
      example=("", "variance(np.array([0., 4.]), np.array([0.75, 0.25]))", "3.0"),
      note="**Walkthrough:** the worked example: 235600.\n\n**Common mistake:** `(probs @ values - mu) ** 2` is 0; the subtraction must happen per value."),
    C("ex-d3",
      "**What it's for:** a check on the shortcut formula $\\text{Var}(R) = E[R^2] - E[R]^2$. Write `var_shortcut(values, probs)` using that formula.",
      """
      import numpy as np

      def var_shortcut(values, probs):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(var_shortcut(np.array([1000, 1600, 2400.]), np.array([0.3, 0.5, 0.2])), 235600)
      assert np.isclose(var_shortcut(np.array([1200, 1900, 1100, 2300, 1500.]), np.full(5, 0.2)), 200000)
      """,
      """
      def var_shortcut(values, probs):
          return probs @ values ** 2 - (probs @ values) ** 2
      """,
      hints=["$E[R^2]$: weight the squared values.", "`probs @ values ** 2`.", "Subtract `(probs @ values) ** 2`."],
      inputs=[("values", "`(k,)` NumPy array."), ("probs", "`(k,)` NumPy array summing to 1.")],
      returns="a number.",
      example=("", "var_shortcut(np.array([0., 4.]), np.array([0.75, 0.25]))", "3.0"),
      note="**Walkthrough:** $E[R^2] = 4$, $E[R]^2 = 1$, difference 3. Same as the definition.\n\n**Common mistake:** this formula can lose precision with huge values; the definition is safer in real code."),
    C("ex-d4",
      "**What it's for:** how a fee and a raise change the average and spread. Write `affine_stats(mean, var, a, b)` returning `(E[aR + b], Var(aR + b))`.",
      """
      def affine_stats(mean, var, a, b):
          pass
      """,
      """
      m, v = affine_stats(1600, 200000, 1.1, 50)
      assert abs(m - 1810) < 1e-9 and abs(v - 242000) < 1e-6
      assert affine_stats(5, 2, -1, 0) == (-5, 2)
      """,
      """
      def affine_stats(mean, var, a, b):
          return a * mean + b, a ** 2 * var
      """,
      hints=["The shift `b` moves the mean, not the spread.", "Mean: `a * mean + b`.", "Variance: `a ** 2 * var`."],
      inputs=[("mean", "$E[R]$."), ("var", "$\\text{Var}(R)$."), ("a", "a number: scale."), ("b", "a number: shift.")],
      returns="a tuple of two numbers.",
      example=("", "affine_stats(5, 2, -1, 0)", "(-5, 2)"),
      note="**Walkthrough:** the faded example. Flipping the sign ($a = -1$) flips the mean but leaves the variance alone.\n\n**Common mistake:** `a * var`: variance is in squared units, so the scale gets squared."),
    C("ex-d5",
      "**What it's for:** the best single guess under squared error is the mean. Write `best_constant(y, cs)`: among candidate guesses `cs`, return the one with the smallest mean squared error against `y`.",
      """
      import numpy as np

      def best_constant(y, cs):
          pass
      """,
      A5T + """
      assert best_constant(rent, np.arange(1000, 2401, 10.)) == 1600
      assert best_constant(np.array([1., 2., 6.]), np.arange(0, 7, 0.5)) == 3
      """,
      """
      def best_constant(y, cs):
          errs = ((y[None, :] - cs[:, None]) ** 2).mean(axis=1)
          return cs[errs.argmin()]
      """,
      hints=["Compare every candidate with every rent at once (broadcasting).", "`(y[None, :] - cs[:, None]) ** 2` is `(len(cs), N)`; average along axis 1.", "`cs[errs.argmin()]`."],
      inputs=[("y", "1-D NumPy array `(N,)`: values to summarise."), ("cs", "1-D NumPy array `(m,)`: candidate guesses.")],
      returns="a number: the best candidate.",
      example=(A5, "best_constant(rent, np.arange(1000, 2401, 10.))", "1600.0"),
      tools=["`a[None, :]` and `b[:, None]` add an axis so the two broadcast into a grid (stage 1)."],
      note="**Walkthrough:** the mean squared error of a constant $c$ is $\\text{Var} + (\\text{mean} - c)^2$, smallest at the mean. That's why least squares fitted a constant to the mean in stage 2.\n\n**Common mistake:** using absolute error instead would pick the median (1500), a different answer."),
    C("ex-d6",
      "**What it's for:** how two features move together. Write `cov_corr(a, b)` returning `(covariance, correlation)`: covariance is the mean of $(a - \\bar a)(b - \\bar b)$, correlation is that divided by both standard deviations.",
      """
      import numpy as np

      def cov_corr(a, b):
          pass
      """,
      A5T + """
      c, r = cov_corr(area, rent)
      assert np.isclose(c, 12800) and np.isclose(r, 0.98172, atol=1e-5)
      assert np.isclose(cov_corr(area, -area)[1], -1)
      """,
      """
      def cov_corr(a, b):
          c = ((a - a.mean()) * (b - b.mean())).mean()
          return c, c / (a.std() * b.std())
      """,
      hints=["Centre both arrays.", "Covariance: mean of the products of the centred values.", "Correlation: divide by `a.std() * b.std()`."],
      inputs=[("a", "1-D NumPy array `(N,)`."), ("b", "1-D NumPy array `(N,)`.")],
      returns="a tuple: covariance and correlation (between −1 and 1).",
      example=(A5, "round(cov_corr(area, rent)[0])", "12800"),
      note="**Walkthrough:** bigger-than-average apartments have higher-than-average rents, so the products are mostly positive: correlation 0.98. Note $12800 / \\text{Var(area)} = 12800/850 \\approx 15.06$: the least-squares slope from stage 3!\n\n**Common mistake:** forgetting to centre gives the mean of the raw products, which isn't covariance."),
    C("ex-d7",
      "**What it's for:** the average of a random sample is itself random. Write `sample_mean(rng, y, k)`: pick `k` apartments at random (with replacement) and return their mean rent.",
      """
      import numpy as np

      def sample_mean(rng, y, k):
          pass
      """,
      A5T + """
      rng = np.random.default_rng(0)
      ms = np.array([sample_mean(rng, rent, 4) for _ in range(20000)])
      assert abs(ms.mean() - 1600) < 10 and abs(ms.std() - 447.21 / 2) < 10
      """,
      """
      def sample_mean(rng, y, k):
          return y[rng.integers(0, len(y), size=k)].mean()
      """,
      hints=["Random indices, then their rents.", "`rng.integers(0, len(y), size=k)`.", "Average them."],
      inputs=[("rng", "a NumPy random generator."), ("y", "`(N,)` NumPy array."), ("k", "an int: sample size.")],
      returns="a number.",
      example=(A5 + "\nrng = np.random.default_rng(0)", "1000 < sample_mean(rng, rent, 4) < 2400", "True"),
      note="**Walkthrough:** repeated many times, the sample means centre on 1600 (unbiased) and spread by about $447 / \\sqrt{4} \\approx 224$: half the spread of single picks.\n\n**Common mistake:** reusing the same indices every call; each call needs fresh random picks."),
    C("ex-d8",
      "**What it's for:** the $1/\\sqrt{k}$ rule as a formula. Write `se(sigma, k)`: the standard deviation of the mean of `k` independent picks, $\\sigma / \\sqrt{k}$.",
      """
      import numpy as np

      def se(sigma, k):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(se(447.21, 4), 223.605)
      assert np.isclose(se(10, 100), 1)
      """,
      """
      def se(sigma, k):
          return sigma / np.sqrt(k)
      """,
      hints=["The variance of a mean of `k` independent picks is $\\sigma^2 / k$.", "Take the square root.", "`sigma / np.sqrt(k)`."],
      inputs=[("sigma", "a number: standard deviation of one pick."), ("k", "an int: number of picks.")],
      returns="a number: the 'standard error'.",
      example=("", "se(10, 100)", "1.0"),
      note="**Walkthrough:** quadruple the batch, halve the noise. That's why going from batch 32 to 128 only halves gradient noise but costs 4× the compute.\n\n**Common mistake:** `sigma / k` shrinks far too fast."),
    C("ex-d9",
      "**What it's for:** a mini-batch gradient is a noisy but unbiased estimate of the full one. For the model rent $= w \\cdot$ area at $w = 20$, each apartment's slope is $2 \\cdot \\text{area} \\cdot (w \\cdot \\text{area} - \\text{rent})$. Write `batch_grad_stats(rng, area, rent, w, k, trials)`: over `trials` random batches of `k` distinct apartments, return `(mean, std)` of the batch-average slope.",
      """
      import numpy as np

      def batch_grad_stats(rng, area, rent, w, k, trials):
          pass
      """,
      A5T + """
      m, s = batch_grad_stats(np.random.default_rng(0), area, rent, 20.0, 2, 20000)
      assert abs(m + 19600) < 400, m
      m5, s5 = batch_grad_stats(np.random.default_rng(1), area, rent, 20.0, 5, 200)
      assert abs(m5 + 19600) < 1e-6 and s5 < 1e-6 and s > 10000
      """,
      """
      def batch_grad_stats(rng, area, rent, w, k, trials):
          g = 2 * area * (w * area - rent)          # one slope per apartment
          means = np.array([g[rng.choice(len(g), size=k, replace=False)].mean() for _ in range(trials)])
          return means.mean(), means.std()
      """,
      hints=["Per-apartment slopes first (an array of 5).", "Each trial: `rng.choice(len(g), size=k, replace=False)`, then the mean of those slopes.", "Collect the trial means; return their mean and std."],
      inputs=[("rng", "NumPy random generator."), ("area", "`(N,)`."), ("rent", "`(N,)`."), ("w", "a number."), ("k", "an int ≤ N: batch size."), ("trials", "an int.")],
      returns="a tuple: average and spread of the batch gradients.",
      example=(A5 + "\nrng = np.random.default_rng(0)", "round(batch_grad_stats(rng, area, rent, 20.0, 5, 10)[0])", "-19600"),
      note="**Walkthrough:** the per-apartment slopes are `[-20000, -48000, -28000, 24000, -26000]`. Batches of 2 average to about −19600 (the full gradient) but swing by over 10000; a batch of all 5 is exact.\n\n**Common mistake:** reading one noisy batch gradient as the truth: sometimes a batch of 2 even points the wrong way (e.g. apartments 3 and 0)."),
    E("ex-p5", "Why does a bigger mini-batch give a less noisy gradient, and why don't we always use the whole dataset?",
      ["A batch gradient is the average of per-example gradients", "Its expected value is the full gradient (unbiased)",
       "Its spread shrinks like 1 / sqrt(batch size)", "But cost grows with batch size, so small noisy batches give more updates per second"],
      hints=["Use the standard error formula."]),
  ],
  "reviewPool": [
    M("ex-r1", "A fair die: expected value of one roll?", "3.5", tol=1e-9, hints=["$(1 + \\dots + 6)/6$."], solution="3.5."),
    M("ex-r2", "$E[R] = 1600$. What is $E[R - 1600]$?", "0", hints=["Linearity."], solution="0."),
    M("ex-r3", "Standard deviation of one pick is 400. Standard deviation of the mean of 16 independent picks?", "100", hints=["$\\sigma/\\sqrt{k}$."], solution="$400/4 = 100$."),
    C("ex-r4",
      "**What it's for:** the plain-data versions of the formulas. Write `mean_std(y)` returning `(mean, std)` of a 1-D array (each entry equally likely).",
      """
      import numpy as np

      def mean_std(y):
          pass
      """,
      A5T + """
      m, s = mean_std(rent)
      assert np.isclose(m, 1600) and np.isclose(s, 447.2136, atol=1e-4)
      """,
      """
      def mean_std(y):
          return y.mean(), y.std()
      """,
      hints=["NumPy has both.", "`y.mean()`, `y.std()`.", "Return the pair."],
      inputs=[("y", "1-D NumPy array `(N,)`.")],
      returns="a tuple of two numbers.",
      example=(A5, "round(mean_std(rent)[1], 2)", "447.21"),
      note="**Walkthrough:** `y.std()` divides by `N`, matching 'each entry equally likely'.\n\n**Common mistake:** pandas' `.std()` divides by `N - 1` by default, which gives 500 here."),
    E("ex-r5", "The mean squared error of a constant guess c is the variance plus (mean − c)². What does that tell you about the best constant guess?",
      ["The variance part doesn't depend on c", "(mean - c)^2 is smallest, zero, when c is the mean", "So the best constant under squared error is the mean", "Any other guess adds (mean - c)^2 on top"],
      hints=["Which part can c change?"]),
  ],
  "selfExplanation": {
    "prompt": "Explain expected value, variance and the 1/sqrt(k) rule using the 5 apartments' rents.",
    "rubric": [
      "Expected value is the probability-weighted average: 1600 for a random apartment",
      "Variance is the average squared distance from it: 200000, std about 447",
      "Linearity: shifts move the mean only, scales multiply the variance by a^2",
      "The mean of k random picks keeps the same expected value but its std is sigma / sqrt(k)"
    ]
  }
}
