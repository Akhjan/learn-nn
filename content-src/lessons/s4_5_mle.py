FILE = "lesson-prob-mle"
A5 = "area = np.array([50, 80, 35, 120, 65.])\nrent = np.array([1200, 1900, 1100, 2300, 1500.])"
A5T = """
      import numpy as np
      area = np.array([50, 80, 35, 120, 65.])
      rent = np.array([1200, 1900, 1100, 2300, 1500.])"""
LESSON = {
  "topicID": "prob-mle",
  "masteryStreak": 8,
  "resources": [
    R("StatQuest (Josh Starmer): Maximum likelihood, clearly explained", "https://www.youtube.com/watch?v=XepXtl9YKwc", "watch",
      "Watch first: a short, friendly picture of 'slide the curve until the data is most likely'."),
    R("Andrew Ng, Machine Learning Specialization course 1, week 3: cost function for logistic regression", "https://www.coursera.org/learn/supervised-machine-learning-regression-and-classification", "watch",
      "Go deeper: the yes/no loss this lesson derives, used for classification (free to audit)."),
    R("Stanford CS229 lecture notes, part 1: probabilistic interpretation of least squares", "https://cs229.stanford.edu/main_notes.pdf", "read",
      "Go deeper: why squared error is what Gaussian noise implies."),
    R("Mathematics for Machine Learning, ch. 8.3: Parameter estimation (maximum likelihood)", "https://mml-book.github.io/book/mml-book.pdf", "read", "Optional, more formal."),
  ],
  "intro": r"""### Why you need this

Stage 3 trained with squared error, and stage 1 met a loss called cross-entropy. Where do losses come from? One idea produces both: **choose the parameters that make the data you actually saw as likely as possible.** That's **maximum likelihood**, and turning it into a loss to minimise is how almost every network's training goal is designed.

### The idea, with small numbers

Two of the five apartments are pricey. Model "pricey" as a coin with unknown chance $p$. How likely is the data (no, yes, no, yes, no) for each $p$?

| $p$ | chance of this exact data, $p^2(1-p)^3$ |
|---|---|
| 0.2 | 0.0205 |
| 0.4 | **0.0346** |
| 0.5 | 0.0313 |
| 0.8 | 0.0051 |

The data is most likely when $p = 0.4$, the observed fraction. That's the maximum-likelihood estimate.

Two practical moves. Products of many small chances underflow, so take **logs**: the product becomes a sum, and the best $p$ doesn't change. And training *minimises*, so flip the sign: the **negative log-likelihood (NLL)**. For yes/no data its average is the **binary cross-entropy**.

For rents: if misses are Gaussian with spread $\sigma$, the NLL is a constant plus (sum of squared misses)$/2\sigma^2$. Minimising it over the weights **is** least squares. Squared error is maximum likelihood with Gaussian noise.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $\theta$ | "theta" | the parameters being chosen | $p$, or the weights |
| $L(\theta) = \prod_n P(\text{data}_n \mid \theta)$ | "the likelihood" | chance of all the data, as a function of $\theta$ | $p^2(1-p)^3$ |
| $\ell(\theta) = \sum_n \log P(\text{data}_n \mid \theta)$ | "log-likelihood" | same peak, sums instead of products | |
| $\hat\theta = \arg\max_\theta \ell(\theta)$ | "theta hat, the MLE" | the best parameters | $\hat p = 0.4$ |
| $-\frac{1}{N}\sum_n [y_n \log p_n + (1-y_n)\log(1-p_n)]$ | "binary cross-entropy" | average NLL of yes/no data | |

### In NumPy

```python
t = np.array([0, 1, 0, 1, 0])          # pricey?
ps = np.linspace(0.01, 0.99, 99)
ll = t.sum() * np.log(ps) + (len(t) - t.sum()) * np.log(1 - ps)
ps[ll.argmax()]                         # 0.4
```

### Where this shows up in a neural network

Regression networks minimise squared error (Gaussian NLL); classifiers minimise cross-entropy (Bernoulli or categorical NLL). Same principle, different noise model. The next lesson does the many-option case that ends every classifier.""",
  "workedExample": {
    "title": "The best Gaussian for the rents",
    "problem": "Model the 5 rents as draws from $\\mathcal{N}(\\mu, \\sigma^2)$. Find the maximum-likelihood $\\mu$ and $\\sigma$.",
    "steps": [
      "Log-likelihood: $\\ell = -\\frac{N}{2}\\log(2\\pi\\sigma^2) - \\frac{1}{2\\sigma^2}\\sum_n (y_n - \\mu)^2$.",
      "Only the second term involves $\\mu$, and it's largest when $\\sum (y_n - \\mu)^2$ is smallest: $\\hat\\mu$ is the mean, 1600 (the best-constant drill from two lessons ago).",
      "Setting the slope in $\\sigma$ to 0 gives $\\hat\\sigma^2 = \\frac{1}{N}\\sum(y_n - \\hat\\mu)^2 = 200000$, so $\\hat\\sigma \\approx 447$.",
      "The MLE is simply the data's mean and (divide-by-$N$) standard deviation: what `rent.mean()` and `rent.std()` return."
    ]
  },
  "fadedExample": {
    "title": "Likelihood of three answers",
    "problem": "A model says each listing is pricey with $p = 0.4$. Data: yes, no, no. Find the likelihood and NLL.",
    "steps": [
      blank("Likelihood $= 0.4 \\times 0.6 \\times 0.6 = $", "0.144", tol=1e-9),
      blank("Log-likelihood $= \\ln 0.144 \\approx $ (2 decimals)", "-1.94", tol=0.005),
      blank("Average NLL $= 1.94 / 3 \\approx $ (2 decimals)", "0.65", tol=0.005),
    ]
  },
  "practice": [
    M("ml-p1", "7 of 20 listings are pricey. What is the maximum-likelihood $p$?", "0.35", tol=1e-9, hints=["The fraction."], solution="$7/20 = 0.35$."),
    M("ml-p2", "Why take logs of a likelihood? It turns the product into a ___ (one word).", "sum", accepted=["Sum", "a sum"], hints=["$\\log(ab) = \\log a + \\log b$."], solution="A sum, which doesn't underflow and is easy to differentiate."),
    M("ml-p3", "The model says pricey with $p = 0.9$ and the listing is not pricey. What is this example's NLL, $-\\ln(0.1)$, to 2 decimals?", "2.30", accepted=["2.3"], tol=0.006,
      hints=["$\\ln 10 \\approx 2.303$."], solution="About 2.30: a confident wrong answer costs a lot."),
    M("ml-p4", "The MLE of a Gaussian's $\\mu$ for data $(4, 4, 10)$?", "6", hints=["The mean."], solution="6."),
    C("ml-d1",
      "**What it's for:** how likely the observed data is under a guess. Write `likelihood(p, t)`: the probability of the yes/no array `t` if each entry is independently 1 with chance `p`.",
      """
      import numpy as np

      def likelihood(p, t):
          pass
      """,
      """
      import numpy as np
      t = np.array([0, 1, 0, 1, 0])
      assert np.isclose(likelihood(0.4, t), 0.03456) and np.isclose(likelihood(0.5, t), 0.03125)
      """,
      """
      def likelihood(p, t):
          return (p ** t * (1 - p) ** (1 - t)).prod()
      """,
      hints=["Each entry's chance is the Bernoulli formula.", "`p ** t * (1 - p) ** (1 - t)` per entry.", "Independent: multiply with `.prod()`."],
      inputs=[("p", "a number in (0, 1)."), ("t", "1-D NumPy array `(N,)` of 0s and 1s.")],
      returns="a number.",
      example=("", "likelihood(0.4, np.array([0, 1, 0, 1, 0]))", "0.03456"),
      tools=["`a.prod()` multiplies all entries. Demo: `np.array([2, 3]).prod()` is `6`."],
      note="**Walkthrough:** $0.6 \\cdot 0.4 \\cdot 0.6 \\cdot 0.4 \\cdot 0.6 = 0.03456$.\n\n**Common mistake:** `.sum()` instead of `.prod()`: independent chances multiply."),
    C("ml-d2",
      "**What it's for:** finding the best `p` by trying many. Write `best_p(t, ps)`: the value in `ps` with the largest log-likelihood $\\sum_n [t_n \\log p + (1 - t_n)\\log(1-p)]$.",
      """
      import numpy as np

      def best_p(t, ps):
          pass
      """,
      """
      import numpy as np
      ps = np.linspace(0.01, 0.99, 99)
      assert np.isclose(best_p(np.array([0, 1, 0, 1, 0]), ps), 0.4)
      assert np.isclose(best_p(np.array([1, 1, 1, 0]), ps), 0.75)
      """,
      """
      def best_p(t, ps):
          k, n = t.sum(), len(t)
          ll = k * np.log(ps) + (n - k) * np.log(1 - ps)
          return ps[ll.argmax()]
      """,
      hints=["Only the number of yeses `k` and the total `n` matter.", "`ll = k * np.log(ps) + (n - k) * np.log(1 - ps)` for all candidates at once.", "`ps[ll.argmax()]`."],
      inputs=[("t", "1-D NumPy array `(N,)` of 0s and 1s."), ("ps", "1-D NumPy array of candidate values in (0, 1).")],
      returns="a number from `ps`.",
      example=("ps = np.linspace(0.01, 0.99, 99)", "round(best_p(np.array([0, 1, 0, 1, 0]), ps), 2)", "0.4"),
      note="**Walkthrough:** the peak is at the observed fraction, as calculus confirms: the slope $k/p - (n-k)/(1-p)$ is 0 at $p = k/n$.\n\n**Common mistake:** maximising the plain likelihood works here but underflows with thousands of examples; logs don't."),
    C("ml-d3",
      "**What it's for:** the yes/no training loss. Write `bce(p, t)`: the average negative log-likelihood $-\\frac{1}{N}\\sum_n [t_n\\log p_n + (1-t_n)\\log(1-p_n)]$, where `p` holds one predicted probability per example. Clip `p` to $[10^{-12}, 1 - 10^{-12}]$ first.",
      """
      import numpy as np

      def bce(p, t):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(bce(np.full(3, 0.4), np.array([1, 0, 0])), -np.log(0.144) / 3)
      assert np.isclose(bce(np.array([0.9]), np.array([0])), -np.log(0.1))
      assert np.isfinite(bce(np.array([1.0, 0.0]), np.array([0, 1])))
      """,
      """
      def bce(p, t):
          p = np.clip(p, 1e-12, 1 - 1e-12)
          return -(t * np.log(p) + (1 - t) * np.log(1 - p)).mean()
      """,
      hints=["Clip first so `log(0)` can't happen.", "Per example: `t * np.log(p) + (1 - t) * np.log(1 - p)`.", "Negate and average."],
      inputs=[("p", "1-D NumPy array `(N,)`: predicted chance of 1 for each example."), ("t", "1-D NumPy array `(N,)` of 0s and 1s: true answers.")],
      returns="a number (lower is better).",
      example=("", "round(bce(np.full(3, 0.4), np.array([1, 0, 0])), 3)", "0.647"),
      tools=["`np.clip(a, lo, hi)` limits every entry to `[lo, hi]`. Demo: `np.clip([0., 2.], 0.1, 1)` is `[0.1, 1.]`."],
      note="**Walkthrough:** the faded example: $-\\ln(0.144)/3 \\approx 0.647$. A confident wrong prediction (0.9 for a no) costs 2.30 on its own.\n\n**Common mistake:** without clipping, a prediction of exactly 0 or 1 gives `inf` or `nan`."),
    C("ml-d4",
      "**What it's for:** the Gaussian log-likelihood of data. Write `gauss_loglik(y, mu, sigma)`: $\\sum_n \\log p(y_n)$ for $\\mathcal{N}(\\mu, \\sigma^2)$, where $\\log p(y) = -\\frac{1}{2}\\log(2\\pi\\sigma^2) - \\frac{(y-\\mu)^2}{2\\sigma^2}$.",
      """
      import numpy as np

      def gauss_loglik(y, mu, sigma):
          pass
      """,
      A5T + """
      ll = gauss_loglik(rent, 1600, 447.2136)
      assert np.isclose(ll, -5 / 2 * np.log(2 * np.pi * 200000) - 2.5, atol=1e-4)
      assert gauss_loglik(rent, 1600, 447.2136) > gauss_loglik(rent, 1500, 447.2136)
      """,
      """
      def gauss_loglik(y, mu, sigma):
          return (-0.5 * np.log(2 * np.pi * sigma ** 2) - (y - mu) ** 2 / (2 * sigma ** 2)).sum()
      """,
      hints=["Log of the bell-curve formula, per point.", "`-0.5 * np.log(2 * np.pi * sigma ** 2) - (y - mu) ** 2 / (2 * sigma ** 2)`.", "Sum over points."],
      inputs=[("y", "1-D NumPy array `(N,)`."), ("mu", "a number."), ("sigma", "a positive number.")],
      returns="a number (higher means the data is more likely).",
      example=(A5, "gauss_loglik(rent, 1600, 447.2136) > gauss_loglik(rent, 1500, 447.2136)", "True"),
      note="**Walkthrough:** at the MLE, the squared part adds up to exactly $N/2 = 2.5$ (since $\\sum (y - \\mu)^2 = N\\sigma^2$).\n\n**Common mistake:** taking the log of `gauss_pdf` works but can underflow for far-out points; writing the log directly is safer."),
    C("ml-d5",
      "**What it's for:** the Gaussian MLE in one line. Write `gauss_mle(y)` returning $(\\hat\\mu, \\hat\\sigma)$.",
      """
      import numpy as np

      def gauss_mle(y):
          pass
      """,
      A5T + """
      mu, s = gauss_mle(rent)
      assert np.isclose(mu, 1600) and np.isclose(s, 447.2136, atol=1e-4)
      ll = lambda m, sd: (-0.5 * np.log(2 * np.pi * sd ** 2) - (rent - m) ** 2 / (2 * sd ** 2)).sum()
      assert ll(mu, s) >= max(ll(mu + 10, s), ll(mu, s * 1.05), ll(mu, s * 0.95))
      """,
      """
      def gauss_mle(y):
          return y.mean(), y.std()
      """,
      hints=["The worked example derives both.", "Mean and divide-by-N standard deviation.", "`y.mean(), y.std()`."],
      inputs=[("y", "1-D NumPy array `(N,)`.")],
      returns="a tuple of two numbers.",
      example=(A5, "round(gauss_mle(rent)[1], 1)", "447.2"),
      note="**Walkthrough:** the test nudges each parameter and confirms the log-likelihood only gets worse.\n\n**Common mistake:** `ddof=1` (divide by $N - 1$) is the 'unbiased' estimate, not the MLE."),
    C("ml-d6",
      "**What it's for:** seeing that squared error *is* Gaussian NLL. Write `gauss_nll(w, b, area, rent, sigma)`: the negative log-likelihood of the rents if each is $\\mathcal{N}(w \\cdot \\text{area} + b, \\sigma^2)$.",
      """
      import numpy as np

      def gauss_nll(w, b, area, rent, sigma):
          pass
      """,
      A5T + """
      sse = lambda w, b: ((w * area + b - rent) ** 2).sum()
      c = 5 / 2 * np.log(2 * np.pi * 85 ** 2)
      for w, b in [(15.06, 546), (20, 0), (10, 900)]:
          assert np.isclose(gauss_nll(w, b, area, rent, 85), c + sse(w, b) / (2 * 85 ** 2))
      assert gauss_nll(15.0588, 545.88, area, rent, 85) < gauss_nll(16, 500, area, rent, 85)
      """,
      """
      def gauss_nll(w, b, area, rent, sigma):
          m = w * area + b - rent
          return (0.5 * np.log(2 * np.pi * sigma ** 2) + m ** 2 / (2 * sigma ** 2)).sum()
      """,
      hints=["Each rent's mean is the model's guess.", "Per apartment: `0.5 * np.log(2 * np.pi * sigma ** 2) + miss ** 2 / (2 * sigma ** 2)`.", "Sum."],
      inputs=[("w", "a number."), ("b", "a number."), ("area", "`(N,)`."), ("rent", "`(N,)`."), ("sigma", "a positive number: assumed noise spread.")],
      returns="a number.",
      example=(A5, "gauss_nll(15.0588, 545.88, area, rent, 85) < gauss_nll(20, 0, area, rent, 85)", "True"),
      note="**Walkthrough:** the first term doesn't depend on `w` or `b`, the second is the sum of squared misses times a positive constant. So the best weights are the least-squares weights: 15.06 per m² plus 546.\n\n**Common mistake:** thinking squared error was an arbitrary choice; it's what Gaussian noise implies (and absolute error is what a different noise shape, the Laplace, implies)."),
    C("ml-d7",
      "**What it's for:** logistic regression, the one-neuron yes/no classifier. With $p = \\sigma(wx + b)$, the slope of the BCE with respect to $z = wx + b$ is simply $p - t$. Write `logistic_grads(w, b, x, t)` returning `(dw, db)`: the averages over examples of $(p - t)x$ and $(p - t)$.",
      """
      import numpy as np

      def logistic_grads(w, b, x, t):
          pass
      """,
      """
      import numpy as np
      x = np.array([-0.686, 0.343, -1.200, 1.715, -0.172]); t = np.array([0, 1, 0, 1, 0.])
      dw, db = logistic_grads(0.0, 0.0, x, t)
      assert np.isclose(dw, ((0.5 - t) * x).mean()) and np.isclose(db, 0.1)
      L = lambda w, b: -(t * np.log(1 / (1 + np.exp(-(w * x + b)))) + (1 - t) * np.log(1 - 1 / (1 + np.exp(-(w * x + b))))).mean()
      h = 1e-6; dw2, db2 = logistic_grads(0.7, -0.2, x, t)
      assert np.isclose(dw2, (L(0.7 + h, -0.2) - L(0.7 - h, -0.2)) / (2 * h), atol=1e-6)
      assert np.isclose(db2, (L(0.7, -0.2 + h) - L(0.7, -0.2 - h)) / (2 * h), atol=1e-6)
      """,
      """
      def logistic_grads(w, b, x, t):
          p = 1 / (1 + np.exp(-(w * x + b)))
          return ((p - t) * x).mean(), (p - t).mean()
      """,
      hints=["Forward: `p = 1 / (1 + np.exp(-(w * x + b)))`.", "Chain rule: the BCE's slope with respect to `z` is `p - t` (sigmoid's slope cancels the log's).", "Then times `x` for `w`, times 1 for `b`, averaged."],
      inputs=[("w", "a number."), ("b", "a number."), ("x", "1-D NumPy array `(N,)`: one feature (standardised area)."), ("t", "1-D NumPy array `(N,)` of 0/1 answers.")],
      returns="a tuple of two numbers.",
      example=("x = np.array([1., -1.]); t = np.array([1., 0.])", "logistic_grads(0.0, 0.0, x, t)", "(-0.5, 0.0)"),
      note="**Walkthrough:** at $w = b = 0$ every $p$ is 0.5; misses $p - t$ are $\\pm 0.5$. The gradient check confirms $p - t$. Squared error had $2(\\hat y - y)$; cross-entropy has $p - t$: the same 'prediction minus truth' shape.\n\n**Common mistake:** multiplying by sigmoid's slope again: with cross-entropy it has already cancelled."),
    C("ml-d8",
      "**What it's for:** a complete yes/no classifier: is an apartment pricey, from its area? Write `train_logistic(area, t, lr, steps)`: standardise `area`, start from $w = b = 0$, do `steps` gradient-descent steps on the BCE, and return the final predicted probabilities for the training apartments.",
      """
      import numpy as np

      def train_logistic(area, t, lr, steps):
          pass
      """,
      A5T + """
      t = (rent > 1500).astype(float)
      p = train_logistic(area, t, 0.5, 500)
      assert p.shape == (5,) and np.array_equal(p > 0.5, t == 1)
      assert -(t * np.log(p) + (1 - t) * np.log(1 - p)).mean() < 0.06
      """,
      """
      def train_logistic(area, t, lr, steps):
          x = (area - area.mean()) / area.std()
          w = b = 0.0
          for _ in range(steps):
              p = 1 / (1 + np.exp(-(w * x + b)))
              w -= lr * ((p - t) * x).mean()
              b -= lr * (p - t).mean()
          return 1 / (1 + np.exp(-(w * x + b)))
      """,
      hints=["Standardise: `x = (area - area.mean()) / area.std()`.", "Loop: probabilities, then step `w` and `b` with `logistic_grads`.", "Return the final probabilities."],
      inputs=[("area", "`(N,)` NumPy array."), ("t", "`(N,)` NumPy array of 0/1 (pricey?)."), ("lr", "learning rate, e.g. `0.5`."), ("steps", "int.")],
      returns="a `(N,)` NumPy array of probabilities.",
      example=(A5 + "\nt = (rent > 1500).astype(float)", "(train_logistic(area, t, 0.5, 500) > 0.5).astype(int)", "np.array([0, 1, 0, 1, 0])"),
      note="**Walkthrough:** after 500 steps: about 0.002, 0.89, 0.000, 1.000, 0.12. The 65 m² flat gets 12%, the 80 m² one 89%. This is one sigmoid neuron trained by maximum likelihood.\n\n**Common mistake:** training with squared error on the probabilities also 'works' but learns slowly when wrong; cross-entropy's $p - t$ gradient doesn't flatten out."),
    C("ml-d9",
      "**What it's for:** the many-option version of the likelihood. Write `cat_loglik(probs, bands)`: $\\sum_n \\log(\\text{probs}[\\text{band}_n])$ for a categorical distribution and observed band numbers.",
      """
      import numpy as np

      def cat_loglik(probs, bands):
          pass
      """,
      """
      import numpy as np
      bands = np.array([0, 1, 1, 2, 0, 1, 2, 1, 0, 1])
      assert np.isclose(cat_loglik(np.array([0.3, 0.5, 0.2]), bands), 3 * np.log(0.3) + 5 * np.log(0.5) + 2 * np.log(0.2))
      assert cat_loglik(np.array([0.3, 0.5, 0.2]), bands) > cat_loglik(np.array([1/3, 1/3, 1/3]), bands)
      """,
      """
      def cat_loglik(probs, bands):
          return np.log(probs[bands]).sum()
      """,
      hints=["Look up each observation's probability with fancy indexing.", "`probs[bands]` has one entry per observation.", "`np.log(...).sum()`."],
      inputs=[("probs", "`(k,)` NumPy array summing to 1."), ("bands", "1-D int NumPy array `(N,)` with values `0..k-1`.")],
      returns="a number.",
      example=("", "round(cat_loglik(np.array([0.5, 0.5]), np.array([0, 1])), 4)", "-1.3863"),
      note="**Walkthrough:** the observed frequencies (0.3, 0.5, 0.2) beat the uniform guess, as the MLE should: the categorical MLE is the frequencies.\n\n**Common mistake:** `np.log(probs).sum()` ignores which bands were observed."),
    E("ml-p5", "Explain how maximum likelihood leads to squared error for regression and cross-entropy for yes/no classification.",
      ["Maximum likelihood picks parameters that make the observed data most probable",
       "We minimise the negative log-likelihood: logs make sums, the minus makes a loss",
       "Gaussian noise around the prediction gives NLL = constant + squared error / (2 sigma^2)",
       "Bernoulli outcomes with predicted p give NLL = -[t log p + (1 - t) log(1 - p)], the cross-entropy"],
      hints=["Write the log of each distribution's formula."]),
  ],
  "reviewPool": [
    M("ml-r1", "Data yes, yes, no. Likelihood under $p = 0.5$?", "0.125", accepted=["1/8"], hints=["$0.5^3$."], solution="0.125."),
    M("ml-r2", "Predicted $p = 0.8$ for a yes. NLL $= -\\ln 0.8$, to 3 decimals?", "0.223", tol=0.0006, hints=["$\\ln 0.8 \\approx -0.223$."], solution="0.223."),
    M("ml-r3", "Band counts are 3, 5, 2. What's the maximum-likelihood probability of band 2?", "0.2", tol=1e-9, hints=["Frequency."], solution="0.2."),
    C("ml-r4",
      "**What it's for:** the yes/no NLL of a single example, the term everything adds up. Write `nll_one(p, t)`: $-\\log p$ if `t == 1`, else $-\\log(1 - p)$.",
      """
      import numpy as np

      def nll_one(p, t):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(nll_one(0.8, 1), -np.log(0.8)) and np.isclose(nll_one(0.9, 0), -np.log(0.1))
      """,
      """
      def nll_one(p, t):
          return -np.log(p) if t == 1 else -np.log(1 - p)
      """,
      hints=["Pick the probability the model gave to what happened.", "`p` for a yes, `1 - p` for a no.", "Negative log."],
      inputs=[("p", "a number in (0, 1): predicted chance of yes."), ("t", "0 or 1: what happened.")],
      returns="a number.",
      example=("", "round(nll_one(0.9, 0), 3)", "2.303"),
      note="**Walkthrough:** the loss only cares about the probability given to the true answer.\n\n**Common mistake:** `-np.log(p)` always, even when the answer was no."),
    E("ml-r5", "Why does a confident wrong prediction cost so much more than a mildly wrong one under cross-entropy?",
      ["The loss is -log of the probability given to the true answer", "As that probability approaches 0, -log grows without bound",
       "p = 0.4 for the truth costs about 0.92; p = 0.01 costs about 4.6", "This pushes models to avoid being confidently wrong"],
      hints=["Plot -log p."]),
  ],
  "selfExplanation": {
    "prompt": "Explain maximum likelihood with the 'pricey' coin (2 of 5) and show how it gives the binary cross-entropy loss.",
    "rubric": [
      "Likelihood p^2(1-p)^3 is the chance of the observed data for each p",
      "It peaks at p = 0.4, the observed fraction",
      "Take logs and negate to get a loss to minimise",
      "With a different p per example from a model, the average NLL is binary cross-entropy"
    ]
  }
}
