FILE = "lesson-prob-bayes"
XY = "X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5],\n              [120, 4, 6.0], [65, 2, 2.0]])\ny = np.array([1200, 1900, 1100, 2300, 1500.])"
XYT = """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      y = np.array([1200, 1900, 1100, 2300, 1500.])"""
LESSON = {
  "topicID": "prob-bayes",
  "masteryStreak": 8,
  "resources": [
    R("3Blue1Brown: Bayes theorem, the geometry of changing beliefs", "https://www.3blue1brown.com/lessons/bayes-theorem", "watch",
      "Watch first: the 'count a population' picture this lesson uses."),
    R("Seeing Theory, chapter 5: Bayesian inference", "https://seeing-theory.brown.edu/bayesian-inference/index.html", "watch", "Go deeper: interactive."),
    R("Harvard Stat 110, lectures 4–6: conditional probability", "https://stat110.hsites.harvard.edu/youtube", "watch", "Go deeper."),
    R("Mathematics for Machine Learning, ch. 6.3: Sum rule, product rule and Bayes' theorem", "https://mml-book.github.io/book/mml-book.pdf", "read", "Optional, more formal."),
  ],
  "intro": r"""### Why you need this

A listing mentions a balcony. Does that make it more likely to be pricey, and by how much? Every classifier answers this kind of question: given what I see, how likely is each option? **Conditional probability** is probability after you've learned something; **Bayes' rule** turns "how often do pricey flats have balconies?" (easy to count) into "how likely is a flat with a balcony to be pricey?" (what you want).

### The idea, with small numbers

Imagine 100 listings. 40 are pricey, 60 aren't. Of the pricey ones, 30 have a balcony; of the others, 15 do.

Now look only at the listings **with** a balcony: there are $30 + 15 = 45$. Of those, 30 are pricey. So among balcony listings, the chance of pricey is $30/45 \approx 0.67$, up from 0.40 before you knew. Learning something means **shrinking the world** to the cases that match it, then counting again.

Bayes' rule is that same count, written with fractions: start from the **prior** 0.4, multiply by how likely a balcony is if pricey (0.75), and divide by how likely a balcony is overall (0.45): $0.4 \times 0.75 / 0.45 \approx 0.67$.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $P(A \mid B)$ | "probability of A given B" | chance of $A$ among only the cases where $B$ holds | $P(\text{pricey} \mid \text{balcony}) = 30/45$ |
| $P(A)$ | "the prior" | belief before seeing $B$ | $0.4$ |
| $P(B \mid A)$ | "the likelihood" | how expected $B$ is if $A$ is true | $30/40 = 0.75$ |
| $P(B) = P(B \mid A)P(A) + P(B \mid \text{not }A)P(\text{not }A)$ | "total probability" | chance of $B$ overall | $0.3 + 0.15 = 0.45$ |
| $P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$ | "Bayes' rule" | the "posterior": belief after seeing $B$ | $0.67$ |

### In NumPy

```python
prior = np.array([0.6, 0.4])          # not pricey, pricey
like  = np.array([0.25, 0.75])        # P(balcony | each)
post  = prior * like / (prior * like).sum()    # [0.333, 0.667]
```

With several options, multiply prior by likelihood for each and divide by the total so they add to 1.

### Where this shows up in a neural network

A classifier's output *is* a posterior: $P(\text{band} \mid \text{features})$. A regression model predicts a conditional average, $E[\text{rent} \mid \text{features}]$. And "multiply, then normalise so it sums to 1" is exactly what softmax does to exponentiated scores.""",
  "workedExample": {
    "title": "A rare event and a good test",
    "problem": "1 in 100 listings is a scam. A filter flags 90% of scams but also 5% of honest listings. A listing is flagged. Probability it's a scam?",
    "steps": [
      "Out of 10,000 listings: 100 scams, 9,900 honest.",
      "Flagged: $0.9 \\times 100 = 90$ scams and $0.05 \\times 9900 = 495$ honest ones. Total 585.",
      "Among flagged listings, scams are $90/585 \\approx 0.154$.",
      "Only about 15%, despite a '90% accurate' filter, because honest listings vastly outnumber scams. The prior matters."
    ]
  },
  "fadedExample": {
    "title": "From the apartment table",
    "problem": "Pick one of the 5 apartments at random. Given it has 2 rooms, what's the chance its rent is under 1400?",
    "steps": [
      blank("Apartments with 2 rooms: how many?", "2"),
      blank("Of those (rents 1200 and 1500), how many are under 1400?", "1"),
      blank("$P(\\text{rent} < 1400 \\mid 2 \\text{ rooms}) = $", "0.5", accepted=["1/2"]),
      step("Without the condition it was $2/5$ (1200 and 1100). Knowing the rooms changed the answer."),
    ]
  },
  "practice": [
    M("by-p1", "In the 100 listings, what is $P(\\text{balcony} \\mid \\text{not pricey})$?", "0.25", accepted=["1/4"], tol=1e-9, hints=["15 of 60."], solution="0.25."),
    M("by-p2", "Pick one of the 5 apartments at random. What is $P(\\text{rent} > 1500 \\mid \\text{km} < 2)$?", "0.5", accepted=["1/2"],
      hints=["Under 2 km: apartments 1 and 2."], solution="Rents 1900 and 1100: one of two."),
    M("by-p3", "Prior 0.5, $P(B \\mid A) = 0.8$, $P(B \\mid \\text{not } A) = 0.2$. What is $P(A \\mid B)$?", "0.8", tol=1e-9,
      hints=["$0.4 / (0.4 + 0.1)$."], solution="0.8."),
    M("by-p4", "Is $P(A \\mid B)$ the same as $P(B \\mid A)$ in general? Answer `yes` or `no`.", "no", accepted=["No"],
      hints=["Compare 0.67 and 0.75 in the balcony example."], solution="No: 0.67 versus 0.75 above, and very different in the scam example."),
    C("by-d1",
      "**What it's for:** \"shrink the world, then count\". Write `cond_prob(a, b)`: $P(A \\mid B)$ from boolean arrays, the fraction of `b`'s True entries where `a` is also True.",
      """
      import numpy as np

      def cond_prob(a, b):
          pass
      """,
      XYT + """
      assert np.isclose(cond_prob(y > 1500, X[:, 2] < 2), 0.5)
      assert np.isclose(cond_prob(y < 1400, X[:, 1] == 2), 0.5)
      assert np.isclose(cond_prob(X[:, 2] < 2, y > 1500), 0.5)
      """,
      """
      def cond_prob(a, b):
          return (a & b).sum() / b.sum()
      """,
      hints=["Only the cases where `b` holds count.", "Of those, how many have `a`: `(a & b).sum()`.", "Divide by `b.sum()`."],
      inputs=[("a", "1-D boolean NumPy array `(N,)`: the event you ask about."), ("b", "1-D boolean NumPy array `(N,)`: what you know, with at least one True.")],
      returns="a number.",
      example=(XY, "cond_prob(y > 1500, X[:, 2] < 2)", "0.5"),
      tools=["Equivalently `a[b].mean()`: keep only the rows where `b` holds, then take the fraction."],
      note="**Walkthrough:** two central apartments, one pricey: 0.5. Same as `(a & b).mean() / b.mean()`: $P(A \\text{ and } B)/P(B)$.\n\n**Common mistake:** dividing by `len(b)` gives $P(A \\text{ and } B)$, not the conditional."),
    C("by-d2",
      "**What it's for:** conditionals straight from a counts table. Write `row_given_col(counts)`: given a 2-D table of counts, return each column divided by its column total (so each column becomes $P(\\text{row} \\mid \\text{column})$).",
      """
      import numpy as np

      def row_given_col(counts):
          pass
      """,
      """
      import numpy as np
      t = np.array([[30., 15.], [10., 45.]])     # rows: balcony yes/no; cols: pricey, not pricey
      assert np.allclose(row_given_col(t), [[0.75, 0.25], [0.25, 0.75]])
      """,
      """
      def row_given_col(counts):
          return counts / counts.sum(axis=0, keepdims=True)
      """,
      hints=["Column totals: `counts.sum(axis=0, keepdims=True)`.", "Divide (broadcasting).", "Each column now sums to 1."],
      inputs=[("counts", "2-D NumPy array `(r, c)` of counts, each column total above 0.")],
      returns="a 2-D NumPy array `(r, c)`.",
      example=("", "row_given_col(np.array([[30., 15.], [10., 45.]]))", "np.array([[0.75, 0.25], [0.25, 0.75]])"),
      tools=["`keepdims=True` keeps the summed axis with length 1 so the division broadcasts (stage 1)."],
      note="**Walkthrough:** column 'pricey' has 40 listings, 30 with balconies: 0.75.\n\n**Common mistake:** `axis=1` gives $P(\\text{column} \\mid \\text{row})$ instead."),
    C("by-d3",
      "**What it's for:** Bayes' rule for a yes/no question. Write `posterior(prior, like, like_not)`: $P(A \\mid B)$ from $P(A)$, $P(B \\mid A)$ and $P(B \\mid \\text{not } A)$.",
      """
      def posterior(prior, like, like_not):
          pass
      """,
      """
      assert abs(posterior(0.4, 0.75, 0.25) - 2 / 3) < 1e-12
      assert abs(posterior(0.01, 0.9, 0.05) - 90 / 585) < 1e-12
      """,
      """
      def posterior(prior, like, like_not):
          evidence = like * prior + like_not * (1 - prior)
          return like * prior / evidence
      """,
      hints=["Total probability of the evidence first.", "`like * prior + like_not * (1 - prior)`.", "Then `like * prior / evidence`."],
      inputs=[("prior", "$P(A)$."), ("like", "$P(B \\mid A)$."), ("like_not", "$P(B \\mid \\text{not } A)$.")],
      returns="a number: $P(A \\mid B)$.",
      example=("", "round(posterior(0.01, 0.9, 0.05), 3)", "0.154"),
      note="**Walkthrough:** scam example: $0.009 / (0.009 + 0.0495) = 0.154$.\n\n**Common mistake:** returning `like` (0.9), the classic confusion of $P(B \\mid A)$ with $P(A \\mid B)$."),
    C("by-d4",
      "**What it's for:** Bayes with many options at once, the way a classifier thinks. Write `posterior_vec(prior, like)`: elementwise `prior * like`, divided by its total.",
      """
      import numpy as np

      def posterior_vec(prior, like):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(posterior_vec(np.array([0.6, 0.4]), np.array([0.25, 0.75])), [1 / 3, 2 / 3])
      p = posterior_vec(np.array([0.3, 0.5, 0.2]), np.array([0.1, 0.4, 0.9]))
      assert np.allclose(p, np.array([0.03, 0.2, 0.18]) / 0.41) and np.isclose(p.sum(), 1)
      """,
      """
      def posterior_vec(prior, like):
          unnorm = prior * like
          return unnorm / unnorm.sum()
      """,
      hints=["Multiply entry by entry.", "Then normalise so it sums to 1.", "`u = prior * like; u / u.sum()`."],
      inputs=[("prior", "`(k,)` NumPy array summing to 1: $P(\\text{option})$."), ("like", "`(k,)` NumPy array: $P(\\text{evidence} \\mid \\text{option})$ for each option.")],
      returns="a `(k,)` NumPy array summing to 1.",
      example=("", "posterior_vec(np.array([0.6, 0.4]), np.array([0.25, 0.75]))", "np.array([1/3, 2/3])"),
      note="**Walkthrough:** bands with priors (0.3, 0.5, 0.2) and balcony likelihoods (0.1, 0.4, 0.9): unnormalised (0.03, 0.2, 0.18), total 0.41 (the evidence), posterior (0.073, 0.488, 0.439). Pricey jumps from 0.2 to 0.44.\n\n**Common mistake:** skipping the division leaves numbers that don't add to 1."),
    C("by-d5",
      "**What it's for:** updating twice. Two clues that are independent within each option multiply in. Write `update_twice(prior, like1, like2)`: the posterior after both clues.",
      """
      import numpy as np

      def update_twice(prior, like1, like2):
          pass
      """,
      """
      import numpy as np
      prior = np.array([0.3, 0.5, 0.2]); bal = np.array([0.1, 0.4, 0.9]); lift = np.array([0.2, 0.5, 0.8])
      p = update_twice(prior, bal, lift)
      u = prior * bal * lift
      assert np.allclose(p, u / u.sum())
      step = prior * bal / (prior * bal).sum(); step = step * lift / (step * lift).sum()
      assert np.allclose(p, step)
      """,
      """
      def update_twice(prior, like1, like2):
          u = prior * like1 * like2
          return u / u.sum()
      """,
      hints=["Today's posterior is tomorrow's prior.", "Normalising once at the end gives the same answer.", "`u = prior * like1 * like2; u / u.sum()`."],
      inputs=[("prior", "`(k,)` NumPy array."), ("like1", "`(k,)` NumPy array: first clue's likelihoods."), ("like2", "`(k,)` NumPy array: second clue's likelihoods.")],
      returns="a `(k,)` NumPy array summing to 1.",
      example=("", "update_twice(np.array([0.5, 0.5]), np.array([0.2, 0.8]), np.array([0.2, 0.8]))", "np.array([1/17, 16/17])"),
      note="**Walkthrough:** balcony then lift: pricey rises to about 0.66. The test confirms one update at a time gives the same answer.\n\n**Common mistake:** adding likelihoods instead of multiplying."),
    C("by-d6",
      "**What it's for:** many clues multiply into tiny numbers, so real code adds logs. Write `log_posterior(log_prior, log_likes)`: given log priors `(k,)` and log likelihoods of `m` clues `(m, k)`, return the posterior probabilities, computed stably.",
      """
      import numpy as np

      def log_posterior(log_prior, log_likes):
          pass
      """,
      """
      import numpy as np
      prior = np.array([0.3, 0.5, 0.2]); L = np.array([[0.1, 0.4, 0.9], [0.2, 0.5, 0.8]])
      u = prior * L.prod(axis=0)
      assert np.allclose(log_posterior(np.log(prior), np.log(L)), u / u.sum())
      big = np.log(np.full((2000, 2), [0.5, 0.6]))
      p = log_posterior(np.log([0.5, 0.5]), big)
      assert np.all(np.isfinite(p)) and np.isclose(p[1], 1)
      """,
      """
      def log_posterior(log_prior, log_likes):
          s = log_prior + log_likes.sum(axis=0)
          s = s - s.max()                 # stability (stage 1)
          e = np.exp(s)
          return e / e.sum()
      """,
      hints=["Logs turn the product into a sum: `log_prior + log_likes.sum(axis=0)`.", "Subtract the max before `np.exp` so nothing underflows to 0/0.", "Exponentiate and normalise: that's softmax."],
      inputs=[("log_prior", "`(k,)` NumPy array of log probabilities."), ("log_likes", "`(m, k)` NumPy array: row `j` is clue `j`'s log likelihood for each option.")],
      returns="a `(k,)` NumPy array summing to 1.",
      example=("", "log_posterior(np.log(np.array([0.5, 0.5])), np.log(np.array([[0.2, 0.8]])))", "np.array([0.2, 0.8])"),
      note="**Walkthrough:** with 2000 clues, $0.5^{2000}$ underflows to 0 and the plain formula divides 0 by 0. In logs it's just a large negative number, and subtracting the max fixes the rest. This is softmax over log-scores.\n\n**Common mistake:** exponentiating before subtracting the max."),
    C("by-d7",
      "**What it's for:** a complete tiny classifier: naive Bayes. Each option `c` has a prior and, for each yes/no feature `j`, a chance `theta[c, j]` that the feature is yes. Write `naive_bayes(prior, theta, x)`: the posterior over options for one listing `x` (0/1 per feature), assuming features are independent within each option.",
      """
      import numpy as np

      def naive_bayes(prior, theta, x):
          pass
      """,
      """
      import numpy as np
      prior = np.array([0.3, 0.5, 0.2]); theta = np.array([[0.1, 0.2], [0.4, 0.5], [0.9, 0.8]])
      p = naive_bayes(prior, theta, np.array([1, 1]))
      u = prior * np.array([0.02, 0.2, 0.72]); assert np.allclose(p, u / u.sum())
      p0 = naive_bayes(prior, theta, np.array([0, 0]))
      u0 = prior * np.array([0.72, 0.3, 0.02]); assert np.allclose(p0, u0 / u0.sum())
      """,
      """
      def naive_bayes(prior, theta, x):
          like = (theta ** x * (1 - theta) ** (1 - x)).prod(axis=1)   # (k,)
          u = prior * like
          return u / u.sum()
      """,
      hints=["Each feature's likelihood is Bernoulli: `theta ** x * (1 - theta) ** (1 - x)`, shape `(k, f)` by broadcasting.", "Multiply across features: `.prod(axis=1)`.", "Then prior times likelihood, normalised."],
      inputs=[("prior", "`(k,)` NumPy array: chance of each option."), ("theta", "`(k, f)` NumPy array: `theta[c, j]` = chance feature `j` is 1 given option `c`."), ("x", "`(f,)` NumPy array of 0s and 1s: one listing's features.")],
      returns="a `(k,)` NumPy array summing to 1.",
      example=("prior = np.array([0.5, 0.5]); theta = np.array([[0.2], [0.8]])", "naive_bayes(prior, theta, np.array([1]))", "np.array([0.2, 0.8])"),
      note="**Walkthrough:** the Bernoulli power trick from last lesson picks `theta` for yes-features and `1 - theta` for no-features. A listing with balcony and lift comes out about 66% pricey.\n\n**Common mistake:** using `theta` for every feature, even the ones that are 0."),
    C("by-d8",
      "**What it's for:** learning naive Bayes from data is just counting. Write `fit_nb(bands, F, k)` returning `(prior, theta)`: `prior[c]` is the fraction of rows in band `c`; `theta[c, j]` is the fraction of band-`c` rows with feature `j` equal to 1.",
      """
      import numpy as np

      def fit_nb(bands, F, k):
          pass
      """,
      """
      import numpy as np
      bands = np.array([0, 1, 1, 2, 0, 1, 2, 1])
      F = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0, 0], [1, 1], [1, 1], [0, 0]])
      prior, theta = fit_nb(bands, F, 3)
      assert np.allclose(prior, [0.25, 0.5, 0.25])
      assert np.allclose(theta, [[0, 0], [0.5, 0.5], [1, 1]])
      """,
      """
      def fit_nb(bands, F, k):
          prior = np.bincount(bands, minlength=k) / len(bands)
          theta = np.array([F[bands == c].mean(axis=0) for c in range(k)])
          return prior, theta
      """,
      hints=["Priors: band frequencies (`np.bincount`).", "For each band `c`, keep its rows: `F[bands == c]`.", "Their column means are `theta[c]`."],
      inputs=[("bands", "1-D int NumPy array `(N,)` with values `0..k-1`, each band present."), ("F", "`(N, f)` NumPy array of 0s and 1s: features."), ("k", "int: number of bands.")],
      returns="a tuple: `prior` `(k,)` and `theta` `(k, f)`.",
      example=("bands = np.array([0, 1, 1]); F = np.array([[1], [0], [1]])", "fit_nb(bands, F, 2)[1]", "np.array([[1.], [0.5]])"),
      note="**Walkthrough:** both pricey listings have both features, so `theta[2] = [1, 1]`.\n\n**Common mistake:** a probability of exactly 0 or 1 makes any listing that disagrees impossible. Real code adds a small count to every cell (\"smoothing\")."),
    C("by-d9",
      "**What it's for:** a regression model predicts a *conditional average*. Write `cond_mean(y, groups, g)`: the mean of `y` over the rows where `groups == g`.",
      """
      import numpy as np

      def cond_mean(y, groups, g):
          pass
      """,
      XYT + """
      assert np.isclose(cond_mean(y, X[:, 1], 2), 1350)
      assert np.isclose(cond_mean(y, X[:, 1], 4), 2300)
      """,
      """
      def cond_mean(y, groups, g):
          return y[groups == g].mean()
      """,
      hints=["Shrink to the matching rows.", "`y[groups == g]`.", "Then `.mean()`."],
      inputs=[("y", "`(N,)` NumPy array: values to average."), ("groups", "`(N,)` NumPy array: a feature to condition on."), ("g", "a value that appears in `groups`.")],
      returns="a number: $E[y \\mid \\text{group} = g]$ estimated from the data.",
      example=(XY, "cond_mean(y, X[:, 1], 2)", "1350.0"),
      note="**Walkthrough:** the two 2-room apartments rent for 1200 and 1500: average 1350, below the overall 1600. Minimising squared error makes a model predict exactly this conditional average.\n\n**Common mistake:** `y.mean()` ignores the condition."),
    E("by-p5", "Explain with the scam example why a flagged listing is still probably honest, even though the filter catches 90% of scams.",
      ["Scams are rare: prior 1%", "The filter also flags 5% of the many honest listings",
       "Among flagged listings, honest ones (495) outnumber scams (90)", "So P(scam | flagged) is only about 15%: P(A|B) differs from P(B|A)"],
      hints=["Count 10,000 listings."]),
  ],
  "reviewPool": [
    M("by-r1", "$P(A \\text{ and } B) = 0.12$, $P(B) = 0.3$. What is $P(A \\mid B)$?", "0.4", tol=1e-9, hints=["Divide."], solution="0.4."),
    M("by-r2", "Prior 0.2, $P(B \\mid A) = 1$, $P(B \\mid \\text{not } A) = 0.2$. $P(A \\mid B)$?", "0.5555555556", accepted=["5/9"], tol=1e-6,
      hints=["$0.2/(0.2 + 0.16)$."], solution="$0.2/0.36 = 5/9$."),
    M("by-r3", "Pick one of the 5 apartments at random. $P(\\text{2 rooms} \\mid \\text{rent} < 1400)$?", "0.5", accepted=["1/2"], hints=["Rents under 1400: 1200 (2 rooms) and 1100 (1 room)."], solution="0.5."),
    C("by-r4",
      "**What it's for:** the denominator of Bayes' rule. Write `evidence(prior, like)`: $P(B) = \\sum_c P(B \\mid c) P(c)$.",
      """
      import numpy as np

      def evidence(prior, like):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(evidence(np.array([0.6, 0.4]), np.array([0.25, 0.75])), 0.45)
      """,
      """
      def evidence(prior, like):
          return prior @ like
      """,
      hints=["Weighted sum.", "Dot product.", "`prior @ like`."],
      inputs=[("prior", "`(k,)` NumPy array."), ("like", "`(k,)` NumPy array.")],
      returns="a number.",
      example=("", "evidence(np.array([0.6, 0.4]), np.array([0.25, 0.75]))", "0.45"),
      note="**Walkthrough:** 45 balcony listings out of 100.\n\n**Common mistake:** `like.sum()` ignores the priors."),
    E("by-r5", "How is softmax like Bayes' rule?",
      ["Bayes multiplies prior by likelihood for each option", "Then divides by the total so the options sum to 1",
       "In logs, multiplying becomes adding scores", "Softmax exponentiates scores and divides by their total: the same normalising step"],
      hints=["Look at the `log_posterior` drill."]),
  ],
  "selfExplanation": {
    "prompt": "Explain conditional probability and Bayes' rule with the 100 listings and balconies, including why P(pricey | balcony) differs from P(balcony | pricey).",
    "rubric": [
      "Conditioning shrinks the world to listings with a balcony: 45 of them",
      "30 of those are pricey, so P(pricey | balcony) = 2/3",
      "Bayes: prior 0.4 × likelihood 0.75 / evidence 0.45",
      "P(balcony | pricey) = 0.75 is a different question, counted over pricey listings"
    ]
  }
}
