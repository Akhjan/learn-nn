FILE = "lesson-np-stability"
LESSON = {
  "topicID": "py-np-stability",
  "masteryStreak": 3,
  "resources": [
    R("Dive into Deep Learning: Softmax regression (see the note on numerical stability)",
      "https://d2l.ai/chapter_linear-classification/softmax-regression.html", "read",
      "Openly licensed (CC BY-SA 4.0)."),
    R("Python for Data Analysis, appendix A: Advanced NumPy (dtypes)", "https://wesmckinney.com/book/advanced-numpy.html", "read"),
    R("NumPy reference: numpy.finfo (float limits)", "https://numpy.org/doc/stable/reference/generated/numpy.finfo.html", "read"),
  ],
  "intro": r"""Floating-point numbers have limits. In `float64`, `np.exp(710)` overflows to `inf`; in `float32` (what GPUs use) overflow starts near `exp(89)`. Very negative inputs underflow to exactly 0, and `np.log(0)` is `-inf`. Throughout, $\log$ and $\ln$ both mean the natural log (`np.log`), and $e^x$ is `np.exp(x)`.

**Softmax** turns scores into probabilities:

$$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

Logits of 1000 make this `inf / inf = nan`. The fix uses one identity: for any constant $c$,

$$\frac{e^{z_i - c}}{\sum_j e^{z_j - c}} = \frac{e^{-c}\,e^{z_i}}{e^{-c}\sum_j e^{z_j}} = \text{softmax}(z)_i$$

Pick $c = \max_j z_j$. Then every exponent is $\le 0$, so nothing overflows, and the largest term is exactly $e^0 = 1$, so the denominator is at least 1.

The same trick gives a stable **log-sum-exp**:

$$\log \sum_j e^{z_j} = c + \log \sum_j e^{z_j - c}$$

and from it the stable **log-softmax** $\log p_i = z_i - \text{logsumexp}(z)$, which is what cross-entropy losses actually compute.""",
  "workedExample": {
    "title": "Softmax of large logits",
    "problem": "Compute $\\text{softmax}([1000, 1001, 1002])$.",
    "steps": [
      "Naively, $e^{1000}$ overflows to `inf`, and `inf / inf` is `nan`.",
      "Subtract the max, $c = 1002$: the shifted logits are $[-2, -1, 0]$.",
      "Exponentiate: $[e^{-2}, e^{-1}, 1] \\approx [0.135, 0.368, 1]$, summing to about $1.503$.",
      "Divide: $\\approx [0.090, 0.245, 0.665]$. The same answer as softmax$([0, 1, 2])$, because only differences between logits matter."
    ]
  },
  "fadedExample": {
    "title": "Cross-entropy without log(0)",
    "problem": "Logits $z = [2, 0, -100]$ and the true class is 2. Compute the loss $-\\log p_2$ stably.",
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
    C("st-p4",
      'Write a numerically stable `softmax(z)` that applies softmax to each row of `z`.',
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
    C("st-p5",
      r"Write a stable `logsumexp(z)` that returns $\log \sum_j e^{z_j}$. Don't use `scipy`.",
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
    C("st-p6",
      'Write `cross_entropy(logits, y)`, the average cross-entropy loss, computed via log-softmax (never take the `log` of a probability).',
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
