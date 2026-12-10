FILE = "lesson-prob-crossentropy"
XB = "X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5],\n              [120, 4, 6.0], [65, 2, 2.0]])\nbands = np.array([0, 2, 0, 2, 1])   # 0 cheap, 1 mid, 2 pricey"
XBT = """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      bands = np.array([0, 2, 0, 2, 1])"""
LESSON = {
  "topicID": "prob-crossentropy",
  "masteryStreak": 8,
  "resources": [
    R("Andrew Ng, Machine Learning Specialization course 2, week 2: multiclass classification and softmax", "https://www.coursera.org/learn/advanced-learning-algorithms", "watch",
      "Watch first: softmax and its loss for more than two classes (free to audit)."),
    R("MIT 15.773 Hands-on Deep Learning (Ramakrishnan): multi-class classification with softmax and cross-entropy", "https://ocw.mit.edu/courses/15-773-hands-on-deep-learning-spring-2024/", "watch",
      "Go deeper: the same output layer on real image data."),
    R("Chris Olah: Visual Information Theory", "https://colah.github.io/posts/2015-09-Visual-Information/", "read",
      "Go deeper: a beautiful picture of entropy, cross-entropy and KL divergence."),
    R("Stanford CS231n notes: Linear classification (softmax classifier)", "https://cs231n.github.io/linear-classify/", "read"),
  ],
  "intro": r"""### Why you need this

Most networks end by picking among options: which price band, which digit, which next word. The network outputs one **score** per option, softmax (stage 1) turns the scores into probabilities, and training needs a loss. Last lesson's maximum likelihood gives it directly: the loss is minus the log of the probability given to the **right** option. That's **cross-entropy**, the loss behind almost every classifier, including language models.

### The idea, with small numbers

The model scores an apartment $(1, 2, 0.5)$ for (cheap, mid, pricey). Softmax: exponentiate and divide by the total, giving about $(0.23, 0.63, 0.14)$.

If the true band is mid, the model gave the truth 0.63, and the loss is $-\ln 0.63 \approx 0.46$. If the truth was pricey, the loss is $-\ln 0.14 \approx 1.96$: much worse. A perfect model gives the truth probability 1 and loss 0.

The gradient is the best part. With respect to the scores it's just **probabilities minus the one-hot truth**: $(0.23, 0.63 - 1, 0.14) = (0.23, -0.37, 0.14)$. Raise the true band's score, lower the others, each in proportion to how wrong it was. That's the same 'prediction minus truth' shape as squared error and the yes/no loss.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $s$ | "the scores" (also called logits) | one raw number per option, any size | $(1, 2, 0.5)$ |
| $p = \text{softmax}(s)$ | "softmax of s" | $p_i = e^{s_i}/\sum_j e^{s_j}$: probabilities summing to 1 | $(0.23, 0.63, 0.14)$ |
| one-hot $y$ | "one-hot" | 1 for the true option, 0 elsewhere | mid: $(0, 1, 0)$ |
| $-\log p_{c}$ | "cross-entropy loss" | minus the log probability of the true option $c$ | $0.46$ |
| $\frac{\partial \text{loss}}{\partial s} = p - y$ | | gradient with respect to the scores | $(0.23, -0.37, 0.14)$ |
| $H(p) = -\sum_i p_i \log p_i$ | "entropy" | how unsure a distribution is | $0.91$ |

### In NumPy

```python
s = np.array([1., 2., 0.5]); c = 1
p = np.exp(s - s.max()); p /= p.sum()       # stable softmax
loss = -np.log(p[c])                         # 0.464
grad = p - np.eye(3)[c]                      # [0.23, -0.37, 0.14]
```

### Where this shows up in a neural network

Every classifier's last layer is scores → softmax → cross-entropy, and its backward pass starts with $p - y$. A language model does this over a vocabulary of about 50,000 options at every position (stage 10).""",
  "workedExample": {
    "title": "Loss for a batch of two",
    "problem": "Scores for two apartments: $(1, 2, 0.5)$ with true band mid, and $(0, 0, 3)$ with true band pricey. Find the average cross-entropy.",
    "steps": [
      "Apartment A: $p \\approx (0.23, 0.63, 0.14)$, loss $-\\ln 0.63 \\approx 0.464$.",
      "Apartment B: $e^0, e^0, e^3 = 1, 1, 20.09$; total 22.09; $p_{\\text{pricey}} \\approx 0.909$, loss $\\approx 0.095$.",
      "Average: $(0.464 + 0.095)/2 \\approx 0.280$.",
      "Shortcut used in real code: loss $= \\log\\sum_j e^{s_j} - s_c$ (stage 1's logsumexp), which never forms tiny probabilities."
    ]
  },
  "fadedExample": {
    "title": "The gradient for apartment B",
    "problem": "Apartment B: $p \\approx (0.045, 0.045, 0.909)$, true band pricey. Gradient of its loss with respect to the scores?",
    "steps": [
      blank("Cheap: $0.045 - 0 = $", "0.045", tol=1e-9),
      blank("Pricey: $0.909 - 1 = $", "-0.091", tol=1e-9),
      step("So $(0.045, 0.045, -0.091)$: small, because the model is already mostly right. The entries always sum to 0."),
    ]
  },
  "practice": [
    M("ce-p1", "Softmax of the scores $(0, 0)$?", "0.5", hints=["Equal scores, equal probabilities."], solution="$(0.5, 0.5)$: each entry is 0.5."),
    M("ce-p2", "The model gives the true option probability 1. What is the cross-entropy loss?", "0", hints=["$-\\ln 1$."], solution="0."),
    M("ce-p3", "Probabilities $(0.2, 0.7, 0.1)$, true option 1 (counting from 0). Gradient entry for option 1?", "-0.3", tol=1e-9, hints=["$p - y$."], solution="$0.7 - 1 = -0.3$."),
    M("ce-p4", "Adding 5 to every score changes the softmax probabilities by how much?", "0", hints=["$e^{s + 5} = e^5 e^s$; the $e^5$ cancels."], solution="0: softmax only cares about differences between scores."),
    C("ce-d1",
      "**What it's for:** scores to probabilities, safely. Write `softmax(s)` for a 2-D array of scores (one row per example): subtract each row's max, exponentiate, divide by each row's total.",
      """
      import numpy as np

      def softmax(s):
          pass
      """,
      """
      import numpy as np
      p = softmax(np.array([[1., 2., 0.5], [0., 0., 3.]]))
      assert p.shape == (2, 3) and np.allclose(p.sum(axis=1), 1)
      assert np.allclose(p[0], [0.231224, 0.628532, 0.140244], atol=1e-6)
      assert np.allclose(softmax(np.array([[1000., 1000.]])), [[0.5, 0.5]])
      """,
      """
      def softmax(s):
          e = np.exp(s - s.max(axis=1, keepdims=True))
          return e / e.sum(axis=1, keepdims=True)
      """,
      hints=["Per row: `axis=1, keepdims=True`.", "`e = np.exp(s - s.max(axis=1, keepdims=True))`.", "`e / e.sum(axis=1, keepdims=True)`."],
      inputs=[("s", "2-D NumPy array `(N, k)`: scores for `N` examples and `k` options.")],
      returns="a 2-D NumPy array `(N, k)`: each row sums to 1.",
      example=("", "softmax(np.array([[0., 0.]]))", "np.array([[0.5, 0.5]])"),
      note="**Walkthrough:** stage 1's stable softmax, row by row. Scores of 1000 would overflow `np.exp` without the subtraction.\n\n**Common mistake:** `s.max()` without `axis` subtracts one global max; still correct per row, but `keepdims` per row is the habit to build."),
    C("ce-d2",
      "**What it's for:** labels as targets you can subtract. Write `one_hot(labels, k)`: a `(N, k)` array with a 1 in each row at that row's label.",
      """
      import numpy as np

      def one_hot(labels, k):
          pass
      """,
      """
      import numpy as np
      assert np.array_equal(one_hot(np.array([0, 2, 1]), 3), [[1, 0, 0], [0, 0, 1], [0, 1, 0]])
      assert one_hot(np.array([1]), 4).shape == (1, 4)
      """,
      """
      def one_hot(labels, k):
          return np.eye(k)[labels]
      """,
      hints=["The identity matrix's rows are one-hot vectors.", "`np.eye(k)` has them all.", "Pick rows with fancy indexing: `np.eye(k)[labels]`."],
      inputs=[("labels", "1-D int NumPy array `(N,)` with values `0..k-1`."), ("k", "an int: number of options.")],
      returns="a 2-D NumPy array `(N, k)` of 0s and 1s.",
      example=("", "one_hot(np.array([0, 2]), 3)", "np.array([[1., 0., 0.], [0., 0., 1.]])"),
      tools=["`np.eye(k)` is the `k × k` identity. Demo: `np.eye(2)` is `[[1, 0], [0, 1]]`."],
      note="**Walkthrough:** row `labels[n]` of the identity has its 1 in the right place.\n\n**Common mistake:** `np.eye(len(labels))` uses the wrong size."),
    C("ce-d3",
      "**What it's for:** the loss from probabilities. Write `ce_from_probs(P, labels)`: the average over rows of $-\\log P[n, \\text{labels}[n]]$.",
      """
      import numpy as np

      def ce_from_probs(P, labels):
          pass
      """,
      """
      import numpy as np
      P = np.array([[0.231224, 0.628532, 0.140244], [0.045278, 0.045278, 0.909443]])
      assert np.isclose(ce_from_probs(P, np.array([1, 2])), (-np.log(0.628532) - np.log(0.909443)) / 2)
      """,
      """
      def ce_from_probs(P, labels):
          return -np.log(P[np.arange(len(labels)), labels]).mean()
      """,
      hints=["Pick each row's true-option probability.", "`P[np.arange(N), labels]` picks one entry per row.", "Negative log, then mean."],
      inputs=[("P", "2-D NumPy array `(N, k)`: rows of probabilities."), ("labels", "1-D int NumPy array `(N,)`: true options.")],
      returns="a number.",
      example=("", "round(ce_from_probs(np.array([[0.5, 0.5]]), np.array([0])), 4)", "0.6931"),
      tools=["`P[np.arange(N), labels]` picks `P[0, labels[0]], P[1, labels[1]], ...` (stage 1's fancy indexing)."],
      note="**Walkthrough:** 0.464 and 0.095 average to 0.280, the worked example.\n\n**Common mistake:** `P[:, labels]` picks whole columns, shape `(N, N)`."),
    C("ce-d4",
      "**What it's for:** the stable way real libraries compute it, straight from scores. Write `ce_from_scores(S, labels)`: the average of $\\log\\sum_j e^{S[n, j]} - S[n, \\text{labels}[n]]$, using the max-subtraction trick.",
      """
      import numpy as np

      def ce_from_scores(S, labels):
          pass
      """,
      """
      import numpy as np
      S = np.array([[1., 2., 0.5], [0., 0., 3.]])
      assert np.isclose(ce_from_scores(S, np.array([1, 2])), 0.2797, atol=1e-4)
      big = np.array([[1000., 0., 0.]])
      assert np.isclose(ce_from_scores(big, np.array([1])), 1000)
      """,
      """
      def ce_from_scores(S, labels):
          m = S.max(axis=1, keepdims=True)
          lse = m[:, 0] + np.log(np.exp(S - m).sum(axis=1))
          return (lse - S[np.arange(len(labels)), labels]).mean()
      """,
      hints=["logsumexp per row: `m + log(sum(exp(S - m)))` with `m` the row max.", "True scores: `S[np.arange(N), labels]`.", "Average `lse - true_scores`."],
      inputs=[("S", "2-D NumPy array `(N, k)` of scores."), ("labels", "1-D int NumPy array `(N,)`.")],
      returns="a number.",
      example=("", "round(ce_from_scores(np.array([[1., 2., 0.5], [0., 0., 3.]]), np.array([1, 2])), 4)", "0.2797"),
      note="**Walkthrough:** $-\\log p_c = -s_c + \\log\\sum_j e^{s_j}$, from the softmax formula. With a score gap of 1000, probabilities underflow to 0 and `ce_from_probs` gives `inf`; this version gives exactly 1000.\n\n**Common mistake:** forgetting to add `m` back after subtracting it."),
    C("ce-d5",
      "**What it's for:** the backward pass of every classifier's last step. Write `ce_grad(S, labels)`: the gradient of the *average* cross-entropy with respect to the scores, $(\\text{softmax}(S) - \\text{one-hot})/N$.",
      """
      import numpy as np

      def ce_grad(S, labels):
          pass
      """,
      """
      import numpy as np
      S = np.array([[1., 2., 0.5], [0., 0., 3.]]); lab = np.array([1, 2])
      G = ce_grad(S, lab)
      assert G.shape == (2, 3) and np.allclose(G.sum(axis=1), 0)
      def L(S):
          m = S.max(axis=1, keepdims=True)
          return (m[:, 0] + np.log(np.exp(S - m).sum(axis=1)) - S[np.arange(2), lab]).mean()
      h = 1e-6; num = np.zeros_like(S)
      for i in range(2):
          for j in range(3):
              E = np.zeros_like(S); E[i, j] = h
              num[i, j] = (L(S + E) - L(S - E)) / (2 * h)
      assert np.allclose(G, num, atol=1e-6)
      """,
      """
      def ce_grad(S, labels):
          e = np.exp(S - S.max(axis=1, keepdims=True))
          P = e / e.sum(axis=1, keepdims=True)
          return (P - np.eye(S.shape[1])[labels]) / len(labels)
      """,
      hints=["Softmax probabilities first.", "Subtract the one-hot labels.", "Divide by `N` because the loss is an average."],
      inputs=[("S", "2-D NumPy array `(N, k)`."), ("labels", "1-D int NumPy array `(N,)`.")],
      returns="a 2-D NumPy array `(N, k)`.",
      example=("", "ce_grad(np.array([[0., 0.]]), np.array([0]))", "np.array([[-0.5, 0.5]])"),
      note="**Walkthrough:** the gradient check confirms $p - y$. Each row sums to 0: pushing the truth up means pushing the rest down.\n\n**Common mistake:** forgetting `/ N` makes the gradient match the *summed* loss, not the average."),
    C("ce-d6",
      "**What it's for:** measuring how unsure a prediction is. Write `entropy(p)`: $-\\sum_i p_i \\log p_i$ for a 1-D distribution, treating $0 \\log 0$ as 0.",
      """
      import numpy as np

      def entropy(p):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(entropy(np.array([0.5, 0.5])), np.log(2))
      assert np.isclose(entropy(np.array([1., 0., 0.])), 0)
      assert np.isclose(entropy(np.array([0.231224, 0.628532, 0.140244])), 0.90596, atol=1e-4)
      """,
      """
      def entropy(p):
          q = p[p > 0]
          return -(q * np.log(q)).sum()
      """,
      hints=["Drop the zero entries (they contribute 0).", "`q = p[p > 0]`.", "`-(q * np.log(q)).sum()`."],
      inputs=[("p", "1-D NumPy array `(k,)` summing to 1.")],
      returns="a number ≥ 0.",
      example=("", "round(entropy(np.array([0.5, 0.5])), 4)", "0.6931"),
      note="**Walkthrough:** certain predictions have entropy 0; a uniform guess over 3 options has the most, $\\ln 3 \\approx 1.10$. Our example (0.91) is fairly unsure.\n\n**Common mistake:** `np.log(0)` gives `-inf` and `0 * -inf` is `nan`; filter first."),
    C("ce-d7",
      "**What it's for:** cross-entropy between two whole distributions, used when targets are soft (e.g. 80% mid, 20% pricey). Write `cross_entropy(q, p)`: $-\\sum_i q_i \\log p_i$, with `q` the target and `p` the prediction.",
      """
      import numpy as np

      def cross_entropy(q, p):
          pass
      """,
      """
      import numpy as np
      p = np.array([0.231224, 0.628532, 0.140244])
      assert np.isclose(cross_entropy(np.array([0., 1., 0.]), p), -np.log(0.628532))
      q = np.array([0., 0.8, 0.2])
      assert np.isclose(cross_entropy(q, p), -(0.8 * np.log(0.628532) + 0.2 * np.log(0.140244)))
      assert cross_entropy(q, q) <= cross_entropy(q, p)
      """,
      """
      def cross_entropy(q, p):
          m = q > 0
          return -(q[m] * np.log(p[m])).sum()
      """,
      hints=["Weighted by the target's probabilities.", "Only entries where `q > 0` matter.", "`-(q[m] * np.log(p[m])).sum()` with `m = q > 0`."],
      inputs=[("q", "1-D NumPy array `(k,)` summing to 1: target."), ("p", "1-D NumPy array `(k,)` summing to 1, all entries > 0 where `q > 0`: prediction.")],
      returns="a number.",
      example=("", "round(cross_entropy(np.array([0., 1.]), np.array([0.5, 0.5])), 4)", "0.6931"),
      note="**Walkthrough:** with a one-hot target it's the usual loss. It's smallest when $p = q$, where it equals the entropy of $q$; the excess is the 'KL divergence', how far $p$ is from $q$.\n\n**Common mistake:** swapping `q` and `p`: the target weights the logs of the prediction."),
    C("ce-d8",
      "**What it's for:** a linear classifier's forward pass: features to band probabilities. Write `predict_probs(X, W, b)`: scores `X @ W.T + b` (one row per apartment), then row-wise softmax.",
      """
      import numpy as np

      def predict_probs(X, W, b):
          pass
      """,
      """
      import numpy as np
      X = np.array([[1., 0.], [0., 1.]]); W = np.array([[1., 0.], [0., 2.], [0., 0.]]); b = np.zeros(3)
      P = predict_probs(X, W, b)
      e0 = np.exp([1, 0, 0]); e1 = np.exp([0, 2, 0])
      assert np.allclose(P, [e0 / e0.sum(), e1 / e1.sum()])
      """,
      """
      def predict_probs(X, W, b):
          S = X @ W.T + b
          e = np.exp(S - S.max(axis=1, keepdims=True))
          return e / e.sum(axis=1, keepdims=True)
      """,
      hints=["Scores like lesson 0's layer: `X @ W.T + b`, shape `(N, k)`.", "Then softmax per row.", "Return the probabilities."],
      inputs=[("X", "`(N, d)` NumPy array."), ("W", "`(k, d)` NumPy array: one row of weights per band."), ("b", "`(k,)` NumPy array.")],
      returns="a `(N, k)` NumPy array; rows sum to 1.",
      example=("X = np.array([[0., 0.]]); W = np.zeros((2, 2)); b = np.zeros(2)", "predict_probs(X, W, b)", "np.array([[0.5, 0.5]])"),
      note="**Walkthrough:** one linear layer with `k` outputs, then softmax: the simplest classifier ('softmax regression').\n\n**Common mistake:** applying softmax down the columns (`axis=0`)."),
    C("ce-d9",
      "**What it's for:** training a 3-band price classifier end to end. Write `train_bands(X, bands, lr, steps)`: standardise `X`, start from zero `W` `(3, d)` and `b`, take `steps` gradient-descent steps on the average cross-entropy, and return the final probabilities `(N, 3)`.",
      """
      import numpy as np

      def train_bands(X, bands, lr, steps):
          pass
      """,
      XBT + """
      P = train_bands(X, bands, 0.5, 1000)
      assert P.shape == (5, 3) and np.array_equal(P.argmax(axis=1), bands)
      assert -np.log(P[np.arange(5), bands]).mean() < 0.03
      """,
      """
      def train_bands(X, bands, lr, steps):
          Z = (X - X.mean(axis=0)) / X.std(axis=0)
          k = 3
          W, b = np.zeros((k, Z.shape[1])), np.zeros(k)
          Y = np.eye(k)[bands]
          for _ in range(steps):
              S = Z @ W.T + b
              e = np.exp(S - S.max(axis=1, keepdims=True)); P = e / e.sum(axis=1, keepdims=True)
              G = (P - Y) / len(bands)          # (N, k)
              W -= lr * G.T @ Z
              b -= lr * G.sum(axis=0)
          S = Z @ W.T + b
          e = np.exp(S - S.max(axis=1, keepdims=True))
          return e / e.sum(axis=1, keepdims=True)
      """,
      hints=["Standardise, then loop: probabilities, `G = (P - Y) / N`.", "Layer gradients from stage 3: `dW = G.T @ Z`, `db = G.sum(axis=0)`.", "Step both; after the loop, return the probabilities."],
      inputs=[("X", "`(N, d)` NumPy array of raw features."), ("bands", "1-D int NumPy array `(N,)` with values 0, 1, 2."), ("lr", "learning rate, e.g. `0.5`."), ("steps", "int.")],
      returns="a `(N, 3)` NumPy array of probabilities.",
      example=(XB, "train_bands(X, bands, 0.5, 1000).argmax(axis=1)", "np.array([0, 2, 0, 2, 1])"),
      note="**Walkthrough:** all of stage 3 and 4 in one loop: forward, $p - y$, the layer's backward pass, a step. After 1000 steps every apartment's band gets over 94% probability, average loss about 0.02.\n\n**Common mistake:** using the raw features with this learning rate: area's large values make the scores explode."),
    E("ce-p5", "Explain why the gradient of softmax followed by cross-entropy is p − y, and what each entry tells the model to do.",
      ["The loss is log-sum-exp of the scores minus the true score", "The slope of log-sum-exp with respect to each score is that option's softmax probability",
       "The true score's own term contributes -1, giving p - y", "Positive entries (wrong options) get their scores lowered; the true option's negative entry raises its score, each in proportion to the error"],
      hints=["Use the ce_from_scores formula."]),
  ],
  "reviewPool": [
    M("ce-r1", "Probabilities $(0.1, 0.9)$, true option 0. Loss $-\\ln 0.1$, to 2 decimals?", "2.30", accepted=["2.3"], tol=0.006, hints=["$\\ln 10$."], solution="2.30."),
    M("ce-r2", "Entropy of a uniform distribution over 4 options, $\\ln 4$, to 3 decimals?", "1.386", tol=0.0006, hints=["$2\\ln 2$."], solution="1.386."),
    M("ce-r3", "What do the entries of $p - y$ always add up to?", "0", hints=["Both sum to 1."], solution="0."),
    C("ce-r4",
      "**What it's for:** turning probabilities into a decision and a score. Write `accuracy(P, labels)`: the fraction of rows whose largest probability is at the true label.",
      """
      import numpy as np

      def accuracy(P, labels):
          pass
      """,
      """
      import numpy as np
      P = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6], [0.4, 0.5, 0.1]])
      assert np.isclose(accuracy(P, np.array([0, 2, 0])), 2 / 3)
      """,
      """
      def accuracy(P, labels):
          return (P.argmax(axis=1) == labels).mean()
      """,
      hints=["Predicted option: `P.argmax(axis=1)`.", "Compare with `labels`.", "Mean of the matches."],
      inputs=[("P", "`(N, k)` NumPy array of probabilities."), ("labels", "`(N,)` int NumPy array.")],
      returns="a number between 0 and 1.",
      example=("", "accuracy(np.array([[0.7, 0.3]]), np.array([0]))", "1.0"),
      note="**Walkthrough:** the third row predicts mid, but the truth is cheap.\n\n**Common mistake:** training on accuracy directly: it's flat almost everywhere, so its gradient is useless. Cross-entropy is the smooth stand-in."),
    E("ce-r5", "Why train a classifier on cross-entropy rather than on accuracy?",
      ["Accuracy only changes when a prediction flips, so its gradient is zero almost everywhere", "Cross-entropy changes smoothly with every probability",
       "It comes from maximum likelihood of the categorical distribution", "It still pushes correct but unsure predictions to become more confident"],
      hints=["What's the slope of a step function?"]),
  ],
  "selfExplanation": {
    "prompt": "Explain the classifier output layer: scores, softmax, cross-entropy and its gradient, using the scores (1, 2, 0.5) with true band mid.",
    "rubric": [
      "Softmax turns the scores into probabilities about (0.23, 0.63, 0.14)",
      "Cross-entropy is -log of the true band's probability: about 0.46",
      "It is the negative log-likelihood of the categorical distribution (maximum likelihood)",
      "The gradient with respect to the scores is p - y = (0.23, -0.37, 0.14)"
    ]
  }
}
