FILE = "lesson-prob-distributions"
A5 = "area = np.array([50, 80, 35, 120, 65.])\nrent = np.array([1200, 1900, 1100, 2300, 1500.])"
A5T = """
      import numpy as np
      area = np.array([50, 80, 35, 120, 65.])
      rent = np.array([1200, 1900, 1100, 2300, 1500.])"""
LESSON = {
  "topicID": "prob-distributions",
  "masteryStreak": 8,
  "resources": [
    R("Seeing Theory, chapter 3: Probability distributions", "https://seeing-theory.brown.edu/probability-distributions/index.html", "watch",
      "Watch first: Bernoulli, binomial and normal distributions you can play with."),
    R("3Blue1Brown: But what is the central limit theorem?", "https://www.3blue1brown.com/lessons/clt", "watch",
      "Go deeper: why the bell curve shows up whenever many small effects add up."),
    R("Harvard Stat 110: lectures on the Bernoulli, binomial and normal distributions", "https://stat110.hsites.harvard.edu/youtube", "watch", "Go deeper."),
    R("Mathematics for Machine Learning, ch. 6.5: Gaussian distribution", "https://mml-book.github.io/book/mml-book.pdf", "read", "Optional, more formal."),
  ],
  "intro": r"""### Why you need this

Three shapes of chance cover most of deep learning. A yes/no answer ("is it pricey?"). A pick among options (cheap, mid, pricey: what a classifier outputs). And a continuous wobble around a value (how far real rents sit from a model's line; how random initial weights are spread). Each has a name and a formula, and NumPy can sample from all three.

### The idea, with small numbers

**Yes/no.** A random apartment is pricey (over 1500) with probability 0.4. That's a **Bernoulli** distribution: 1 with chance $p = 0.4$, 0 with chance 0.6. Ask it of 5 independent random picks and count the yeses: that count follows a **binomial** distribution. Exactly 2 yeses has chance $\binom{5}{2}0.4^2\,0.6^3 \approx 0.346$, where $\binom{5}{2} = 10$ counts the ways to choose which 2 picks are the yeses.

**Options.** Bands with probabilities $(0.3, 0.5, 0.2)$: a **categorical** distribution, a probability for each option, adding to 1. Exactly the shape of a classifier's softmax output.

**A wobble.** Stage 3 fitted rent $\approx 15.06 \times$ area $+ 546$. The misses are $(-99, 149, 27, -53, -25)$: centred on 0, mostly within about 85 of it. The **Gaussian** (normal, bell-curve) distribution models that: a centre $\mu$ and a spread $\sigma$. About 68% of draws land within $1\sigma$ of $\mu$, about 95% within $2\sigma$.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $\text{Bernoulli}(p)$ | "Bernoulli p" | 1 with chance $p$, else 0 | pricey: $p = 0.4$ |
| $\text{Categorical}(p_0, \dots, p_{k-1})$ | "categorical" | one of $k$ options with those chances | bands $(0.3, 0.5, 0.2)$ |
| $\mathcal{N}(\mu, \sigma^2)$ | "normal with mean mu, variance sigma squared" | the bell curve | misses: $\mu = 0$, $\sigma \approx 85$ |
| $p(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x - \mu)^2}{2\sigma^2}}$ | "density at x" | height of the bell curve at $x$ (not a probability; areas under it are) | $p(\mu) = 0.399/\sigma$ |
| $z = (x - \mu)/\sigma$ | "z-score" | how many $\sigma$ away from the centre | |

### In NumPy

```python
rng = np.random.default_rng(0)
rng.random(5) < 0.4                         # 5 Bernoulli(0.4) draws
rng.choice(3, size=5, p=[0.3, 0.5, 0.2])    # 5 band draws
rng.normal(0, 85, size=5)                   # 5 Gaussian misses
```

### Where this shows up in a neural network

A classifier outputs a categorical distribution; a yes/no classifier outputs a Bernoulli $p$ via the sigmoid. Weights start as Gaussian draws with a carefully chosen $\sigma$. Squared-error training secretly assumes Gaussian misses (two lessons from now).""",
  "workedExample": {
    "title": "How unusual is a 1900 rent?",
    "problem": "Model rents of random apartments as Gaussian with $\\mu = 1600$, $\\sigma \\approx 447$. How unusual is 1900? And what is the density at 1600?",
    "steps": [
      "$z = (1900 - 1600)/447 \\approx 0.67$: about two-thirds of a standard deviation above the centre. Ordinary.",
      "A 2900 rent would be $z \\approx 2.9$: rarer than 1 in 100 under this model.",
      "Density at the centre: $\\frac{1}{447\\sqrt{2\\pi}} \\approx 0.00089$ per unit of rent. Tiny because one unit of rent is a tiny slice; the total area under the curve is 1.",
      "Probability of a range is area: about 68% of rents fall in $1600 \\pm 447$, i.e. 1153 to 2047."
    ]
  },
  "fadedExample": {
    "title": "Two pricey picks out of three",
    "problem": "Pick 3 apartments independently at random (with replacement). Each is pricey with chance 0.4. Probability exactly 2 are pricey?",
    "steps": [
      blank("Ways to choose which 2 of the 3 are pricey: $\\binom{3}{2} = $", "3"),
      blank("Chance of one particular pattern, e.g. yes-yes-no: $0.4 \\cdot 0.4 \\cdot 0.6 = $", "0.096", tol=1e-9),
      blank("Total: $3 \\times 0.096 = $", "0.288", tol=1e-9),
    ]
  },
  "practice": [
    M("ds-p1", "A Bernoulli variable has $p = 0.4$. What is its expected value?", "0.4", tol=1e-9, hints=["$1 \\cdot p + 0 \\cdot (1 - p)$."], solution="0.4."),
    M("ds-p2", "What is the variance of a Bernoulli(0.4) variable?", "0.24", tol=1e-9, hints=["$p(1 - p)$."], solution="$0.4 \\cdot 0.6 = 0.24$."),
    M("ds-p3", "A categorical distribution over 3 bands has $p_0 = 0.3$, $p_1 = 0.5$. What is $p_2$?", "0.2", tol=1e-9, hints=["They sum to 1."], solution="0.2."),
    M("ds-p4", "Gaussian with $\\mu = 0$, $\\sigma = 85$. What is the z-score of a miss of 170?", "2", hints=["$(x - \\mu)/\\sigma$."], solution="$170/85 = 2$."),
    C("ds-d1",
      "**What it's for:** the yes/no distribution as a formula. Write `bernoulli_pmf(k, p)`: the probability of outcome `k` (0 or 1), i.e. `p` if `k == 1` and `1 - p` if `k == 0`, written as $p^k (1 - p)^{1-k}$ so it works on arrays.",
      """
      import numpy as np

      def bernoulli_pmf(k, p):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(bernoulli_pmf(1, 0.4), 0.4) and np.isclose(bernoulli_pmf(0, 0.4), 0.6)
      assert np.allclose(bernoulli_pmf(np.array([1, 0, 1]), 0.25), [0.25, 0.75, 0.25])
      """,
      """
      def bernoulli_pmf(k, p):
          return p ** k * (1 - p) ** (1 - k)
      """,
      hints=["When `k` is 1 the second factor is 1; when 0 the first is 1.", "`p ** k` and `(1 - p) ** (1 - k)`.", "Multiply them."],
      inputs=[("k", "0 or 1, or a NumPy array of 0s and 1s."), ("p", "a number between 0 and 1.")],
      returns="the probability of each `k` (same shape as `k`).",
      example=("", "bernoulli_pmf(np.array([1, 0, 1]), 0.25)", "np.array([0.25, 0.75, 0.25])"),
      note="**Walkthrough:** the power trick picks the right factor without an `if`. It becomes the basis of the yes/no loss two lessons from now.\n\n**Common mistake:** `p * k` gives 0 for `k = 0` instead of `1 - p`."),
    C("ds-d2",
      "**What it's for:** counting yeses in repeated tries. Write `binomial_pmf(k, n, p)`: the chance of exactly `k` yeses in `n` independent Bernoulli(`p`) tries, $\\binom{n}{k}p^k(1-p)^{n-k}$.",
      """
      from math import comb

      def binomial_pmf(k, n, p):
          pass
      """,
      """
      assert abs(binomial_pmf(2, 3, 0.4) - 0.288) < 1e-12
      assert abs(binomial_pmf(2, 5, 0.4) - 0.3456) < 1e-12
      assert abs(sum(binomial_pmf(k, 5, 0.4) for k in range(6)) - 1) < 1e-12
      """,
      """
      from math import comb

      def binomial_pmf(k, n, p):
          return comb(n, k) * p ** k * (1 - p) ** (n - k)
      """,
      hints=["Number of patterns times the chance of one pattern.", "`comb(n, k)` counts the patterns.", "`comb(n, k) * p ** k * (1 - p) ** (n - k)`."],
      inputs=[("k", "an int: number of yeses."), ("n", "an int: number of tries."), ("p", "chance of yes per try.")],
      returns="a number.",
      example=("", "round(binomial_pmf(2, 5, 0.4), 4)", "0.3456"),
      tools=["`comb(n, k)` from `math` is the number of ways to choose `k` of `n`. Demo: `comb(5, 2)` is `10`."],
      note="**Walkthrough:** 10 patterns, each with chance $0.4^2 \\cdot 0.6^3 = 0.03456$.\n\n**Common mistake:** leaving out `comb` gives the chance of one specific order only."),
    C("ds-d3",
      "**What it's for:** drawing from a categorical distribution, as a sampler does with a model's output. Write `sample_bands(rng, probs, n)` returning `n` draws (option numbers) using `rng.choice`.",
      """
      import numpy as np

      def sample_bands(rng, probs, n):
          pass
      """,
      """
      import numpy as np
      s = sample_bands(np.random.default_rng(0), np.array([0.3, 0.5, 0.2]), 100_000)
      assert s.shape == (100_000,) and set(np.unique(s)) <= {0, 1, 2}
      assert np.allclose(np.bincount(s, minlength=3) / len(s), [0.3, 0.5, 0.2], atol=0.01)
      """,
      """
      def sample_bands(rng, probs, n):
          return rng.choice(len(probs), size=n, p=probs)
      """,
      hints=["`rng.choice` can take probabilities.", "Options are `0..len(probs)-1`.", "`rng.choice(len(probs), size=n, p=probs)`."],
      inputs=[("rng", "NumPy random generator."), ("probs", "`(k,)` NumPy array summing to 1."), ("n", "an int.")],
      returns="a 1-D int NumPy array `(n,)` of option numbers.",
      example=("rng = np.random.default_rng(0)", "sample_bands(rng, np.array([0., 1., 0.]), 3)", "np.array([1, 1, 1])"),
      tools=["`rng.choice(k, size=n, p=probs)` draws from `0..k-1` with the given chances."],
      note="**Walkthrough:** the frequencies of 100,000 draws match the probabilities to about 0.003.\n\n**Common mistake:** forgetting `p=`: then every option is equally likely."),
    C("ds-d4",
      "**What it's for:** how a sampler works under the hood. Write `sample_by_cdf(u, probs)`: given uniform random numbers `u` in $[0, 1)$, return for each the first option whose running total of probabilities exceeds it.",
      """
      import numpy as np

      def sample_by_cdf(u, probs):
          pass
      """,
      """
      import numpy as np
      p = np.array([0.3, 0.5, 0.2])
      assert np.array_equal(sample_by_cdf(np.array([0.1, 0.3, 0.79, 0.85, 0.0]), p), [0, 1, 1, 2, 0])
      u = np.random.default_rng(3).random(100_000)
      assert np.allclose(np.bincount(sample_by_cdf(u, p), minlength=3) / len(u), p, atol=0.01)
      """,
      """
      def sample_by_cdf(u, probs):
          cdf = np.cumsum(probs)                 # [0.3, 0.8, 1.0]
          return np.searchsorted(cdf, u, side='right')
      """,
      hints=["Running totals: `np.cumsum(probs)` is `[0.3, 0.8, 1.0]`: option 0 owns [0, 0.3), option 1 [0.3, 0.8), option 2 [0.8, 1).", "For each `u`, count how many running totals are ≤ it.", "`np.searchsorted(cdf, u, side='right')` does exactly that."],
      inputs=[("u", "1-D NumPy array `(n,)` of numbers in $[0, 1)$."), ("probs", "`(k,)` NumPy array summing to 1.")],
      returns="a 1-D int NumPy array `(n,)`.",
      example=("", "sample_by_cdf(np.array([0.1, 0.3, 0.85]), np.array([0.3, 0.5, 0.2]))", "np.array([0, 1, 2])"),
      tools=["`np.cumsum(a)` gives running totals. Demo: `np.cumsum([0.3, 0.5, 0.2])` is `[0.3, 0.8, 1.0]`.", "`np.searchsorted(sorted, v, side='right')` gives, for each `v`, how many entries of `sorted` are ≤ `v`. Demo: `np.searchsorted([0.3, 0.8, 1.0], 0.3, side='right')` is `1`."],
      note="**Walkthrough:** each option owns a slice of [0, 1) as wide as its probability, so a uniform `u` lands in it with exactly that chance.\n\n**Common mistake:** `side='left'` puts `u = 0.3` in option 0, but 0.3 belongs to option 1."),
    C("ds-d5",
      "**What it's for:** the bell curve's height. Write `gauss_pdf(x, mu, sigma)`: $\\frac{1}{\\sigma\\sqrt{2\\pi}}\\exp\\left(-\\frac{(x - \\mu)^2}{2\\sigma^2}\\right)$.",
      """
      import numpy as np

      def gauss_pdf(x, mu, sigma):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(gauss_pdf(0, 0, 1), 0.398942, atol=1e-6)
      assert np.isclose(gauss_pdf(1600, 1600, 447.2136), 0.000892062, atol=1e-9)
      xs = np.linspace(-10, 10, 20001)
      assert np.isclose(gauss_pdf(xs, 1, 2).sum() * 0.001, 1, atol=1e-4)
      """,
      """
      def gauss_pdf(x, mu, sigma):
          return np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))
      """,
      hints=["Exponent: `-(x - mu) ** 2 / (2 * sigma ** 2)`.", "Front factor: `1 / (sigma * np.sqrt(2 * np.pi))`.", "Multiply."],
      inputs=[("x", "a number or NumPy array."), ("mu", "a number: centre."), ("sigma", "a positive number: spread.")],
      returns="the density at `x` (same shape as `x`).",
      example=("", "round(gauss_pdf(0, 0, 1), 4)", "0.3989"),
      tools=["`np.pi` is π."],
      note="**Walkthrough:** the front factor makes the total area 1 (the test adds up thin slices); the exponent makes the curve fall off with squared distance.\n\n**Common mistake:** `2 * sigma` instead of `2 * sigma ** 2` in the exponent."),
    C("ds-d6",
      "**What it's for:** \"how many spreads away?\". Write `zscores(x)`: for a 1-D array, each entry's distance from the array's mean in units of its standard deviation.",
      """
      import numpy as np

      def zscores(x):
          pass
      """,
      A5T + """
      z = zscores(rent)
      assert np.allclose(z, (rent - 1600) / 447.2136, atol=1e-5) and np.isclose(z.std(), 1)
      """,
      """
      def zscores(x):
          return (x - x.mean()) / x.std()
      """,
      hints=["Subtract the mean, divide by the std.", "`x.mean()`, `x.std()`.", "`(x - x.mean()) / x.std()`."],
      inputs=[("x", "1-D NumPy array `(N,)` with some spread.")],
      returns="a 1-D NumPy array `(N,)`.",
      example=(A5, "zscores(rent).round(2)", "np.array([-0.89, 0.67, -1.12, 1.57, -0.22])"),
      note="**Walkthrough:** the 2300 rent is 1.57 standard deviations above average. This is the standardising from stage 3, seen as z-scores.\n\n**Common mistake:** dividing by the variance instead of the std."),
    C("ds-d7",
      "**What it's for:** checking the 68% rule by simulation. Write `within(rng, k, n)`: draw `n` standard normal numbers ($\\mu = 0$, $\\sigma = 1$) and return the fraction within `k` of 0.",
      """
      import numpy as np

      def within(rng, k, n):
          pass
      """,
      """
      import numpy as np
      rng = np.random.default_rng(0)
      assert abs(within(rng, 1, 200_000) - 0.6827) < 0.005
      assert abs(within(rng, 2, 200_000) - 0.9545) < 0.005
      """,
      """
      def within(rng, k, n):
          z = rng.normal(0, 1, size=n)
          return (np.abs(z) < k).mean()
      """,
      hints=["`rng.normal(0, 1, size=n)`.", "Within `k`: `np.abs(z) < k`.", "Take the mean of the mask."],
      inputs=[("rng", "NumPy random generator."), ("k", "a number of standard deviations."), ("n", "an int: draws.")],
      returns="a number.",
      example=("rng = np.random.default_rng(0)", "abs(within(rng, 1, 200_000) - 0.6827) < 0.005", "True"),
      tools=["`rng.normal(mu, sigma, size=n)` draws from $\\mathcal{N}(\\mu, \\sigma^2)$."],
      note="**Walkthrough:** about 68.3% within 1, 95.4% within 2, 99.7% within 3.\n\n**Common mistake:** `z < k` without `abs` counts the whole left tail too."),
    C("ds-d8",
      "**What it's for:** the Gaussian wobble around a model, measured. Fit rent $= w \\cdot$ area $+ b$ by least squares and write `residual_sigma(area, rent)`: the standard deviation of the misses (rent minus the line).",
      """
      import numpy as np

      def residual_sigma(area, rent):
          pass
      """,
      A5T + """
      assert np.isclose(residual_sigma(area, rent), 85.1297, atol=1e-3)
      """,
      """
      def residual_sigma(area, rent):
          w, b = np.polyfit(area, rent, 1)
          return (rent - (w * area + b)).std()
      """,
      hints=["`np.polyfit(area, rent, 1)` returns the best `(w, b)`.", "Misses: `rent - (w * area + b)`.", "Their `.std()`."],
      inputs=[("area", "`(N,)` NumPy array."), ("rent", "`(N,)` NumPy array.")],
      returns="a number.",
      example=(A5, "round(residual_sigma(area, rent), 1)", "85.1"),
      tools=["`np.polyfit(x, y, 1)` fits a straight line by least squares and returns `[slope, intercept]`."],
      note="**Walkthrough:** the line explains most of the variation: the misses spread about 85, versus 447 for the raw rents. A Gaussian with $\\sigma \\approx 85$ describes what's left.\n\n**Common mistake:** taking the std of the rents themselves (447), not of the misses."),
    C("ds-d9",
      "**What it's for:** starting a layer's weights at random with a sensible spread. Write `he_init(rng, d_out, d_in)`: a `(d_out, d_in)` array of Gaussian draws with mean 0 and $\\sigma = \\sqrt{2 / d_{in}}$ (\"He initialisation\", made for ReLU layers).",
      """
      import numpy as np

      def he_init(rng, d_out, d_in):
          pass
      """,
      """
      import numpy as np
      W = he_init(np.random.default_rng(0), 400, 500)
      assert W.shape == (400, 500) and abs(W.mean()) < 0.003 and abs(W.std() - np.sqrt(2 / 500)) < 0.001
      """,
      """
      def he_init(rng, d_out, d_in):
          return rng.normal(0, np.sqrt(2 / d_in), size=(d_out, d_in))
      """,
      hints=["`rng.normal` with a shape tuple.", "Spread: `np.sqrt(2 / d_in)`.", "`rng.normal(0, np.sqrt(2 / d_in), size=(d_out, d_in))`."],
      inputs=[("rng", "NumPy random generator."), ("d_out", "an int: neurons in the layer."), ("d_in", "an int: inputs per neuron.")],
      returns="a 2-D NumPy array `(d_out, d_in)`.",
      example=("rng = np.random.default_rng(0)", "he_init(rng, 4, 3).shape", "(4, 3)"),
      note="**Walkthrough:** each neuron adds up `d_in` random products; scaling the spread by $1/\\sqrt{d_{in}}$ keeps that sum from growing with layer width (the $\\sqrt{k}$ rule from last lesson), and the 2 makes up for ReLU zeroing half the outputs.\n\n**Common mistake:** `size=(d_in, d_out)`: stage 2's convention is `W` with shape `(d_out, d_in)`."),
    E("ds-p5", "Why does a probability density like the Gaussian's not give the probability of an exact value, and how do you get a probability from it?",
      ["A continuous variable takes infinitely many values, so any exact value has probability 0",
       "The density is a height: probability per unit of x",
       "Probabilities are areas under the curve over a range",
       "The total area is 1, e.g. 68% of the area lies within one sigma of the mean"],
      hints=["Compare 0.00089 with the 68% rule."]),
  ],
  "reviewPool": [
    M("ds-r1", "Flip a fair coin 4 times. Probability of exactly 2 heads?", "0.375", accepted=["3/8"], hints=["$\\binom{4}{2}/16$."], solution="$6/16 = 0.375$."),
    M("ds-r2", "About what percent of a Gaussian lies within 2 standard deviations of its mean? (nearest whole percent)", "95", hints=["The 68-95-99.7 rule."], solution="About 95%."),
    M("ds-r3", "He initialisation for a layer with 50 inputs: what is $\\sigma$?", "0.2", tol=1e-9, hints=["$\\sqrt{2/50}$."], solution="$\\sqrt{0.04} = 0.2$."),
    C("ds-r4",
      "**What it's for:** simulating yes/no answers. Write `bernoulli_draws(rng, p, n)`: an array of `n` draws, each 1 with chance `p` and 0 otherwise.",
      """
      import numpy as np

      def bernoulli_draws(rng, p, n):
          pass
      """,
      """
      import numpy as np
      d = bernoulli_draws(np.random.default_rng(0), 0.4, 100_000)
      assert d.shape == (100_000,) and set(np.unique(d)) <= {0, 1} and abs(d.mean() - 0.4) < 0.01
      """,
      """
      def bernoulli_draws(rng, p, n):
          return (rng.random(n) < p).astype(int)
      """,
      hints=["A uniform number below `p` happens with chance `p`.", "`rng.random(n) < p` is a boolean array.", "Convert with `.astype(int)`."],
      inputs=[("rng", "NumPy random generator."), ("p", "a number in [0, 1]."), ("n", "an int.")],
      returns="a 1-D int NumPy array `(n,)` of 0s and 1s.",
      example=("rng = np.random.default_rng(0)", "bernoulli_draws(rng, 1.0, 3)", "np.array([1, 1, 1])"),
      tools=["`rng.random(n)` gives `n` uniform numbers in [0, 1)."],
      note="**Walkthrough:** this is how dropout picks which neurons to keep.\n\n**Common mistake:** `rng.random(n) > p` gives chance `1 - p`."),
    E("ds-r5", "Which distribution fits each output: a yes/no classifier, a 3-band price classifier, and the misses of a rent regression? Explain briefly.",
      ["Yes/no: Bernoulli, one probability p from a sigmoid", "3 bands: categorical, three probabilities from a softmax summing to 1",
       "Regression misses: Gaussian centred on 0 with some sigma", "Each describes the kind of uncertainty in that output"],
      hints=["Count the possible outcomes in each case."]),
  ],
  "selfExplanation": {
    "prompt": "Describe the Bernoulli, categorical and Gaussian distributions with an apartment example of each, and where each appears in a neural network.",
    "rubric": [
      "Bernoulli: yes/no with probability p, e.g. pricey with p = 0.4; a sigmoid output",
      "Categorical: one of k options with probabilities summing to 1, e.g. price bands; a softmax output",
      "Gaussian: centre mu and spread sigma; about 68% within one sigma; model misses or initial weights",
      "Densities are heights, probabilities are areas"
    ]
  }
}
