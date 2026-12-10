FILE = "lesson-np-stability"
LESSON = {
  "topicID": "py-np-stability",
  "masteryStreak": 8,
  "resources": [
    R("Dive into Deep Learning: Softmax regression (see the note on numerical stability)",
      "https://d2l.ai/chapter_linear-classification/softmax-regression.html", "read",
      "Openly licensed (CC BY-SA 4.0)."),
    R("Python for Data Analysis, appendix A: Advanced NumPy (dtypes)", "https://wesmckinney.com/book/advanced-numpy.html", "read"),
    R("NumPy reference: numpy.finfo (float limits)", "https://numpy.org/doc/stable/reference/generated/numpy.finfo.html", "read"),
  ],
  "intro": r"""### Why you need this

The price-band model from the Reductions lesson gave each apartment a raw **score** per band (cheap, mid, pricey), like `[2, 1, 0]`. Scores are hard to read: is 2 a lot? We want **probabilities**: positive numbers that add up to 1, like "66% cheap". The standard way to convert is called **softmax**. Written naively it breaks: with scores around 1000 the computer returns `nan` ("not a number"), and training silently dies. This lesson is about computing it so that never happens.

### The idea, with small numbers

Softmax in three steps, on scores `[2, 1, 0]`:

1. Make every score positive with $e^x$ (`np.exp`), which grows fast: $[e^2, e^1, e^0] \approx [7.39, 2.72, 1]$.
2. Add them up: $\approx 11.11$.
3. Divide each by the total: $\approx [0.665, 0.245, 0.090]$. Positive, sums to 1, and the biggest score gets the biggest share.

Now try scores `[1000, 1001, 1002]`. $e^{1000}$ is too big for a computer (more than about $10^{308}$), so it becomes `inf` (infinity), and `inf / inf` is `nan`. The fix: **subtract the largest score from every score first**: `[-2, -1, 0]`. The answer doesn't change, because only the *differences* between scores matter. Now the biggest exponent is $e^0 = 1$, so nothing can overflow.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $e^x$ | "e to the x" | `np.exp(x)`: always positive, grows very fast | $e^2 \approx 7.39$ |
| $\log x$ | "log x" | the natural log, `np.log(x)`: undoes $e^x$; $\log 0 = -\infty$ | $\log e^2 = 2$ |
| logits | "logits" | raw scores before softmax | `[2, 1, 0]` |
| $\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$ | "softmax of z, entry i" | entry $i$'s share of the total | $0.665$ for $i = 0$ |
| $\text{logsumexp}(z) = \log \sum_j e^{z_j}$ | "log-sum-exp" | the log of softmax's denominator | $\log 11.11 \approx 2.41$ |
| cross-entropy | "cross-entropy" | $-\log$ of the probability given to the true answer: 0 when certain and right, huge when confidently wrong | true band 0: $-\log 0.665 \approx 0.41$ |

Why subtracting the max is allowed: for any constant $c$, $\frac{e^{z_i - c}}{\sum_j e^{z_j - c}} = \frac{e^{-c} e^{z_i}}{e^{-c} \sum_j e^{z_j}}$, and the $e^{-c}$ cancels. The same trick makes logsumexp safe: $\log \sum_j e^{z_j} = c + \log \sum_j e^{z_j - c}$.

### In NumPy

```python
z = np.array([1000., 1001., 1002.])
np.exp(z) / np.exp(z).sum()          # [nan, nan, nan]: overflow
e = np.exp(z - z.max())              # [0.135, 0.368, 1.0]: safe
p = e / e.sum()                      # [0.090, 0.245, 0.665]
log_p = (z - z.max()) - np.log(e.sum())   # log-softmax, never takes log of 0
```

### Where this shows up in a neural network

Every network that picks among options (price bands, digits 0-9, the next word) ends with softmax, and trains by minimising cross-entropy. Libraries compute both from the logits, with exactly the max-subtraction trick, so that tiny probabilities never become `log(0)`.""",
  "workedExample": {
    "title": "Softmax of large scores",
    "problem": "Compute $\\text{softmax}([1000, 1001, 1002])$ without overflow.",
    "steps": [
      "Naively, $e^{1000}$ overflows to `inf`, and `inf / inf` is `nan`.",
      "Subtract the max, $c = 1002$: the shifted scores are $[-2, -1, 0]$.",
      "Exponentiate: $[e^{-2}, e^{-1}, 1] \\approx [0.135, 0.368, 1]$, summing to about $1.503$.",
      "Divide: $\\approx [0.090, 0.245, 0.665]$, the same as softmax$([0, 1, 2])$, because only differences between scores matter."
    ]
  },
  "fadedExample": {
    "title": "Cross-entropy without log(0)",
    "problem": "Scores (logits) $z = [2, 0, -100]$ and the true band is 2. Compute the cross-entropy loss $-\\log p_2$ stably.",
    "steps": [
      step("Naively, $p_2 = e^{-100}/(\\ldots)$ is tiny, may underflow to 0 in float32, and then $-\\log 0 = \\infty$."),
      step("Instead use log-softmax: $\\log p_2 = z_2 - \\text{logsumexp}(z)$."),
      blank("logsumexp uses $c = \\max z$. What is $c$?", "2"),
      blank("$\\text{logsumexp}(z) = 2 + \\log(1 + e^{-2} + e^{-102})$. To 3 decimal places, what is it?", "2.127", tol=0.002),
      blank("So the loss $-\\log p_2 = \\text{logsumexp}(z) - z_2$ is, to 1 decimal place:", "102.1", tol=0.06),
      step("A large but finite loss, with no `inf` or `nan`. This is why frameworks take logits, not probabilities, in their cross-entropy functions."),
    ]
  },
  "practice": [
    M("st-p1", "softmax$([3, 3, 3, 3])$: what is the first probability?", "0.25", accepted=["1/4"],
      hints=["Equal logits give equal probabilities."], solution="All four are equal: $1/4$."),
    M("st-p2", "softmax$([0, \\ln 3])$: what is the second probability?", "0.75", accepted=["3/4"],
      hints=["$e^0 = 1$ and $e^{\\ln 3} = 3$."], solution="$3 / (1 + 3) = 0.75$."),
    M("st-p3", "Is softmax$([5, 6, 7])$ equal to softmax$([0, 1, 2])$? Answer `yes` or `no`.", "yes",
      hints=["Adding a constant to every logit cancels in the ratio."], solution="Yes. Softmax is invariant to adding the same constant to all logits."),
    C("st-d1",
      "**What it's for:** the textbook softmax, so you can see it work on small scores (and fail on big ones). Write `naive_softmax(z)` for a 1-D array.",
      """
      import numpy as np

      def naive_softmax(z):
          pass
      """,
      """
      import numpy as np
      p = naive_softmax(np.array([2.0, 1.0, 0.0]))
      assert p.shape == (3,)
      assert np.allclose(p, [0.66524, 0.24473, 0.09003], atol=1e-4)
      assert np.isclose(naive_softmax(np.array([0.0, np.log(3)]))[1], 0.75)
      """,
      """
      def naive_softmax(z):
          e = np.exp(z)
          return e / e.sum()
      """,
      hints=["Step 1: `np.exp(z)` makes every score positive.", "Step 2: add them up with `.sum()`.", "Step 3: divide the exponentials by that total."],
      inputs=[("z", "a 1-D NumPy array of `K` small scores (between about -50 and 50).")],
      returns="a 1-D NumPy array of shape `(K,)`: $e^{z_i} / \\sum_j e^{z_j}$; all positive, summing to 1.",
      example=("", "naive_softmax(np.array([0., np.log(3)]))", "np.array([0.25, 0.75])"),
      tools=["`np.exp(z)` computes $e^{z_i}$ for every entry. Demo: `np.exp(np.array([0., 1.]))` is about `array([1., 2.718])`."],
      note="**Walkthrough:** exponentiate, total, divide: `[7.39, 2.72, 1] / 11.11`.\n\n**Common mistake:** `np.exp(z / z.sum())` divides the scores before exponentiating, which is a different function. Try this version on `[1000, 1001]` in your head: `inf / inf`."),
    C("st-d2",
      "**What it's for:** the safety step on its own. Write `shift(z)` that subtracts the largest entry from every entry of a 1-D array.",
      """
      import numpy as np

      def shift(z):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(shift(np.array([1000., 1001., 1002.])), [-2, -1, 0])
      assert np.allclose(shift(np.array([-5., 3.])), [-8, 0])
      """,
      """
      def shift(z):
          return z - z.max()
      """,
      hints=["Find the largest entry first.", "Subtracting one number from an array broadcasts.", "`z - z.max()`."],
      inputs=[("z", "a 1-D NumPy array of numbers.")],
      returns="a 1-D NumPy array of the same shape: `z[i] - max(z)`. The largest entry becomes 0 and all others are negative or 0.",
      example=("", "shift(np.array([1000., 1001., 1002.]))", "np.array([-2., -1., 0.])"),
      tools=["`z.max()` is the largest entry."],
      note="**Walkthrough:** after the shift every exponent is at most $e^0 = 1$, so nothing overflows.\n\n**Common mistake:** subtracting the *mean* instead: entries above the mean stay positive and can still overflow."),
    C("st-d3",
      "**What it's for:** probabilities are often tiny, and `np.log(0)` is `-inf`. A quick guard is to clip them away from 0 first. Write `safe_log(p, eps)`.",
      """
      import numpy as np

      def safe_log(p, eps):
          pass
      """,
      """
      import numpy as np
      r = safe_log(np.array([1.0, 0.0, 1e-30]), 1e-12)
      assert np.isfinite(r).all(), 'no -inf allowed'
      assert np.isclose(r[0], 0) and np.isclose(r[1], np.log(1e-12)) and np.isclose(r[2], np.log(1e-12))
      """,
      """
      def safe_log(p, eps):
          return np.log(np.maximum(p, eps))
      """,
      hints=["Replace anything smaller than `eps` with `eps`.", "`np.maximum(p, eps)` does that entry by entry.", "Then take `np.log`."],
      inputs=[("p", "a NumPy array of probabilities (0 to 1)."), ("eps", "a small positive number, e.g. `1e-12`.")],
      returns="a NumPy array of the same shape: `log(max(p[i], eps))`, always finite.",
      example=("", "safe_log(np.array([1.0, 0.0]), 1e-12)", "np.array([0., -27.631])"),
      tools=["`np.maximum(a, eps)` keeps each entry or `eps`, whichever is larger."],
      note="**Walkthrough:** the clip turns 0 into `1e-12`, whose log is about -27.6: large but finite.\n\n**Common mistake:** `np.log(p) + eps` adds after the damage is done: `-inf + eps` is still `-inf`. (Working from logits, below, avoids the problem entirely.)"),
    C("st-p4",
      "**What it's for:** softmax for a whole batch, one row per example. Write a numerically stable `softmax(z)` that applies softmax to each row of `z`.",
      """
      import numpy as np

      def softmax(z):
          pass
      """,
      """
      import numpy as np
      z = np.array([[1000., 1001., 1002.], [0., 0., 0.]])
      p = softmax(z)
      assert p.shape == (2, 3)
      assert np.all(np.isfinite(p))
      assert np.allclose(p.sum(axis=1), 1)
      assert np.allclose(p[0], [0.09003057, 0.24472847, 0.66524096])
      assert np.allclose(p[1], 1/3)
      """,
      """
      def softmax(z):
          z = z - z.max(axis=1, keepdims=True)
          e = np.exp(z)
          return e / e.sum(axis=1, keepdims=True)
      """,
      hints=["Subtract each row's max (keep the axis for broadcasting).", "Then exponentiate and divide by each row's sum."],
      inputs=[('z', 'a NumPy array of floats, shape `(N, K)`: `N` rows of `K` scores (logits). Scores can be huge, like 1000.')],
      returns='a NumPy array of shape `(N, K)`: each row turned into probabilities (all positive, summing to 1), with no `inf` or `nan`.',
      example=('z = np.array([[0., np.log(3)],\n              [1000., 1000.]])', 'softmax(z)', 'np.array([[0.25, 0.75], [0.5, 0.5]])')),
    C("st-d4",
      "**What it's for:** the number training cares about: the probability the model gave the **true** option. Write `prob_of(z, c)`: stable softmax of the 1-D scores `z`, then entry `c`.",
      """
      import numpy as np

      def prob_of(z, c):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(prob_of(np.array([1000., 1001., 1002.]), 2), 0.66524, atol=1e-4)
      assert np.isclose(prob_of(np.array([0., np.log(3)]), 0), 0.25)
      """,
      """
      def prob_of(z, c):
          e = np.exp(z - z.max())
          return e[c] / e.sum()
      """,
      hints=["Shift, exponentiate, divide: your two previous drills.", "You only need entry `c` of the result.", "`e = np.exp(z - z.max())`, then `e[c] / e.sum()`."],
      inputs=[("z", "a 1-D NumPy array of `K` scores; can be huge, like 1000."), ("c", "a whole number from `0` to `K - 1`: the true option.")],
      returns="a number between 0 and 1: entry `c` of softmax(`z`), computed without overflow.",
      example=("", "prob_of(np.array([1000., 1001., 1002.]), 2)", "0.66524"),
      tools=["`np.exp(z - z.max())` is the safe exponent from the worked example."],
      note="**Walkthrough:** `[e^-2, e^-1, e^0]` summed is about 1.503; entry 2 is `1 / 1.503 ≈ 0.665`.\n\n**Common mistake:** skipping the shift: fine for small scores, `nan` for these."),
    C("st-p5",
      r"**What it's for:** the piece that makes log-softmax and cross-entropy safe. Write a stable `logsumexp(z)` that returns $\log \sum_j e^{z_j}$. Don't use `scipy`.",
      """
      import numpy as np

      def logsumexp(z):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(logsumexp(np.array([0., 0.])), np.log(2))
      assert np.isclose(logsumexp(np.array([1000., 1000.])), 1000 + np.log(2))
      assert np.isclose(logsumexp(np.array([-1000., -1000.])), -1000 + np.log(2))
      """,
      """
      def logsumexp(z):
          c = z.max()
          return c + np.log(np.exp(z - c).sum())
      """,
      hints=["Factor out $e^c$ with $c = \\max z$."],
      inputs=[('z', 'a 1-D NumPy array of floats. Entries can be huge or hugely negative, like ±1000.')],
      returns=r"a single float, $\log \sum_j e^{z_j}$ (natural log), computed without overflow.",
      example=('', 'logsumexp(np.array([1000., 1000.]))', '1000.6931')),
    C("st-d5",
      "**What it's for:** cross-entropy from probabilities, to see the idea before the stable version: the average of $-\\log$ (probability given to the true answer). Write `avg_neg_log(p_true)`.",
      """
      import numpy as np

      def avg_neg_log(p_true):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(avg_neg_log(np.array([1.0, 1.0])), 0)
      assert np.isclose(avg_neg_log(np.array([0.5, 0.25])), (np.log(2) + np.log(4)) / 2)
      """,
      """
      def avg_neg_log(p_true):
          return -np.log(p_true).mean()
      """,
      hints=["Take the log of every probability.", "Negate it so the result is positive.", "Average: `-np.log(p_true).mean()`."],
      inputs=[("p_true", "a 1-D NumPy array of shape `(N,)`: for each example, the probability the model gave its true answer (all above 0).")],
      returns="a number: $-\\frac{1}{N}\\sum_i \\log p_i$. 0 when every probability is 1; larger when the model is less sure of the truth.",
      example=("", "avg_neg_log(np.array([0.5, 0.25]))", "1.0397"),
      tools=["`np.log` works entry by entry. Demo: `np.log(np.array([1., 0.5]))` is about `array([0., -0.693])`."],
      note="**Walkthrough:** `-log 0.5 ≈ 0.693`, `-log 0.25 ≈ 1.386`, averaged ≈ 1.04. Halving the probability adds about 0.69 to the loss.\n\n**Common mistake:** leaving out the minus sign: logs of probabilities are negative, so the loss would go *down* as the model gets worse."),
    C("st-p6",
      "**What it's for:** the loss nearly every classifier trains on, done the way libraries do it. Write `cross_entropy(logits, y)`, the average cross-entropy loss, computed via log-softmax (never take the `log` of a probability).",
      """
      import numpy as np

      def cross_entropy(logits, y):
          pass
      """,
      """
      import numpy as np
      L = np.array([[2., 0., -100.], [0., 0., 0.]]); y = np.array([2, 1])
      loss = cross_entropy(L, y)
      ref = ((2 + np.log(1 + np.exp(-2) + np.exp(-102)) + 100) + np.log(3)) / 2
      assert np.isfinite(loss) and np.isclose(loss, ref), loss
      big = np.array([[1000., 0.]]); assert np.isclose(cross_entropy(big, np.array([0])), 0, atol=1e-9)
      """,
      """
      def cross_entropy(logits, y):
          c = logits.max(axis=1, keepdims=True)
          lse = c[:, 0] + np.log(np.exp(logits - c).sum(axis=1))
          correct = logits[np.arange(len(y)), y]
          return np.mean(lse - correct)
      """,
      hints=["Per row, loss = logsumexp(row) − row[y].", "Gather the correct logits with `logits[np.arange(N), y]`."],
      inputs=[('logits', 'a NumPy array of shape `(N, K)`: one row of `K` raw scores for each of `N` samples.'),
              ('y', 'an int NumPy array of shape `(N,)`. `y[i]` is the true class of sample `i`, from `0` to `K - 1`.')],
      returns=r"a single float: the mean over rows of $-\log p_{i, y_i}$, where $p_i = \text{softmax}(\text{logits}_i)$.",
      example=('logits = np.array([[0., 0.],\n                   [0., np.log(3)]])\ny = np.array([0, 1])', 'cross_entropy(logits, y)', '0.4904'),
      tools=["`N` isn't passed in: use `len(y)`."]),
    C("st-d6",
      "**What it's for:** a complete price-band model: a layer of scores, then row-wise stable softmax. Write `band_probs(X, W, b)`.",
      """
      import numpy as np

      def band_probs(X, W, b):
          pass
      """,
      """
      import numpy as np
      X = np.array([[1.0, 0.0], [0.0, 1.0], [500.0, 0.0]])
      W = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]); b = np.array([0.0, 0.0, 0.0])
      P = band_probs(X, W, b)
      assert P.shape == (3, 3), f'got shape {P.shape}'
      assert np.allclose(P.sum(axis=1), 1) and np.isfinite(P).all()
      assert np.allclose(P[0], np.exp([2, 0, 1]) / np.exp([2, 0, 1]).sum())
      """,
      """
      def band_probs(X, W, b):
          Z = X @ W.T + b                          # (N, K) scores
          Z = Z - Z.max(axis=1, keepdims=True)     # shift each row
          E = np.exp(Z)
          return E / E.sum(axis=1, keepdims=True)
      """,
      hints=["Scores first: `Z = X @ W.T + b`, shape `(N, K)`.", "Shift each **row** by its own max: `Z.max(axis=1, keepdims=True)`.", "Exponentiate and divide by each row's sum (keepdims again)."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`: `N` examples."),
              ("W", "a 2-D NumPy array of shape `(K, d)`: one row of weights per option (band)."),
              ("b", "a 1-D NumPy array of shape `(K,)`.")],
      returns="a 2-D NumPy array of shape `(N, K)`: row `i` is softmax of `X[i] @ W.T + b`; every row sums to 1, with no `nan` even for huge scores.",
      example=("X = np.array([[1.0, 0.0]])\nW = np.array([[2.0, 0.0],\n              [0.0, 2.0]])\nb = np.array([0.0, 0.0])", "band_probs(X, W, b)", "np.array([[0.8808, 0.1192]])"),
      tools=["`A.max(axis=1, keepdims=True)` is each row's max with shape `(N, 1)`, ready to broadcast back."],
      note="**Walkthrough:** Matmul gives the scores, Reductions gives the row max and row sum (with keepdims), Broadcasting does the shift and division: three lessons in four lines.\n\n**Common mistake:** `Z - Z.max()` shifts by the max of the *whole* array; a row of small scores next to a row of huge ones then underflows to all zeros, and 0/0 is `nan`."),
    E("st-p7", "Why do we subtract the maximum logit before exponentiating in softmax? Show why the answer doesn't change.",
      ["exp of large logits overflows to inf, giving nan",
       "Multiplying top and bottom by e^{-c} cancels, so softmax is unchanged by subtracting c",
       "With c = max, all exponents are <= 0 so nothing overflows",
       "The largest term is e^0 = 1, so the denominator is at least 1 and can't underflow to 0"],
      hints=["Write the ratio with $e^{z_i - c}$ and factor."]),
  ],
  "reviewPool": [
    M("st-r1", "In float64, roughly what is the largest $x$ for which `np.exp(x)` is finite? Give the nearest integer.", "709", accepted=["710"],
      tol=1.0, hints=["The largest float64 is about $1.8 \\times 10^{308}$; take its natural log."],
      solution="$\\ln(1.8 \\times 10^{308}) \\approx 709.8$."),
    M("st-r2", "What is $\\text{logsumexp}([\\ln 2, \\ln 3])$? Give 4 decimals.", "1.6094", tol=0.0005,
      hints=["$e^{\\ln 2} + e^{\\ln 3} = 5$."], solution="$\\ln 5 \\approx 1.6094$."),
    M("st-r3", "softmax$([0, 0, \\ln 2])$: what is the last probability?", "0.5", accepted=["1/2"],
      hints=["The exponentials are 1, 1, 2."], solution="$2 / 4 = 0.5$."),
    C("st-r4",
      'Write `log_softmax(z)` that applies log-softmax to each row of `z`, stable for huge logits.',
      """
      import numpy as np

      def log_softmax(z):
          pass
      """,
      """
      import numpy as np
      z = np.array([[1000., 1000.], [0., np.log(3)]])
      out = log_softmax(z)
      assert np.all(np.isfinite(out))
      assert np.allclose(out[0], np.log(0.5)); assert np.allclose(out[1], np.log([0.25, 0.75]))
      """,
      """
      def log_softmax(z):
          c = z.max(axis=1, keepdims=True)
          return z - c - np.log(np.exp(z - c).sum(axis=1, keepdims=True))
      """,
      hints=["$\\log p_i = z_i - \\text{logsumexp}(z)$."],
      inputs=[('z', 'a NumPy array of shape `(N, K)` of logits. Entries can be huge, like 1000.')],
      returns=r"a NumPy array of shape `(N, K)`: row `i` is $\log \text{softmax}(z_i)$, with every entry finite.",
      example=('z = np.array([[0., np.log(3)]])', 'log_softmax(z)', 'np.array([[-1.3863, -0.2877]])')),
    E("st-r5", "Why do deep learning libraries compute cross-entropy from logits instead of from probabilities?",
      ["Small probabilities can underflow to 0, and log(0) = -inf",
       "Working with logits allows the log-softmax identity z_y - logsumexp(z)",
       "logsumexp with the max trick never overflows or takes log of 0",
       "So the loss and gradients stay finite"],
      hints=["What goes wrong when a probability rounds to zero?"]),
    M("st-r6", "softmax$([1000, 1000])$ computed naively gives `nan`. What does the stable version give for the first entry?", "0.5", accepted=["1/2"],
      hints=["Shift by 1000."], solution="Shifted logits $[0, 0]$, so $0.5$."),
  ],
  "selfExplanation": {
    "prompt": "Explain numerical stability in softmax and cross-entropy: what goes wrong naively, the max-subtraction trick and why it's exact, and how log-softmax avoids log(0).",
    "rubric": [
      "Overflow: exp of large logits becomes inf and gives nan",
      "Subtracting a constant from all logits leaves softmax unchanged (shown algebraically)",
      "Choosing the max makes exponents <= 0 and the denominator >= 1",
      "log p = z - logsumexp(z) avoids taking log of an underflowed probability"
    ]
  }
}
