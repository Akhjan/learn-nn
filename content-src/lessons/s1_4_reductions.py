FILE = "lesson-np-reductions"
LESSON = {
  "topicID": "py-np-reductions",
  "masteryStreak": 3,
  "resources": [
    R("Python for Data Analysis, ch. 4.4: Mathematical and statistical methods",
      "https://wesmckinney.com/book/numpy-basics.html", "read"),
    R("CS231n Python/NumPy tutorial: Array math", "https://cs231n.github.io/python-numpy-tutorial/", "read"),
    R("100 NumPy exercises (MIT licence)", "https://github.com/rougier/numpy-100", "practice",
      "Try the ones that use sum, mean, argmax."),
  ],
  "intro": r"""A **reduction** collapses an axis: `sum`, `mean`, `max`, `min`, `argmax`, `std`, `any`, `all`.

The one rule: **`axis=k` is the axis that disappears.** For `X` of shape `(N, D)`:

- `X.sum(axis=0)` adds down the rows, leaving one value per column: shape `(D,)`.
- `X.sum(axis=1)` adds across each row: shape `(N,)`.
- `X.sum()` adds everything: a scalar.

For a 3-D batch of shape `(B, T, C)`, `axis=1` removes `T`, leaving `(B, C)`. Negative axes count from the end, so `axis=-1` is always the last one. A tuple removes several axes at once: `axis=(0, 2)` on `(B, T, C)` leaves `(T,)`.

**`keepdims=True`** leaves the reduced axis in place with length 1, so `X.sum(axis=1, keepdims=True)` has shape `(N, 1)`. That's what you want when you'll broadcast the result back against `X`, for example to normalise each row:

$$P_{ij} = \frac{X_{ij}}{\sum_k X_{ik}}$$

`std` is the standard deviation (how spread out the values are). `any` / `all` ask whether any / every entry is `True`.

`argmax` returns the **index** of the largest value, not the value. `X.argmax(axis=1)` is how you turn a batch of class scores into predicted labels.""",
  "workedExample": {
    "title": "Accuracy from logits",
    "problem": "`logits` has shape `(64, 10)` (64 images, 10 classes) and `y` has shape `(64,)`. Compute classification accuracy in one line.",
    "steps": [
      "The predicted class of each image is the column with the largest score, so reduce over the class axis: `pred = logits.argmax(axis=1)`, shape `(64,)`.",
      "Compare with the labels elementwise: `pred == y` is a boolean array of shape `(64,)`.",
      "The mean of booleans is the fraction of `True`s, because `True` counts as 1.",
      "So `acc = (logits.argmax(axis=1) == y).mean()`. Two reductions, no loop."
    ]
  },
  "fadedExample": {
    "title": "Row-normalising counts into probabilities",
    "problem": "`C` has shape `(27, 27)`: `C[i, j]` counts how often character `j` follows character `i`. Turn each row into a probability distribution.",
    "steps": [
      step("Each row needs its own total, so we sum across the columns, which is axis 1."),
      blank("`C.sum(axis=1)` has shape:", "(27,)", ["(27)", "27"]),
      blank("`C.sum(axis=1, keepdims=True)` has shape:", "(27,1)", ["(27, 1)"]),
      step("`(27, 27) / (27, 1)` broadcasts the right way: each row is divided by its own total."),
      blank("Without `keepdims`, `C / C.sum(axis=1)` runs without error but divides column `j` by which row's total? Answer with the letter: `i` or `j`.", "j"),
      step("That silent bug (a square matrix hides it) is why you reach for `keepdims=True` by default. You'll build exactly this matrix in Karpathy's makemore."),
    ]
  },
  "practice": [
    M("rd-p1", "`X` has shape `(32, 10)`. What is the shape of `X.mean(axis=0)`?", "(10,)", accepted=["(10)", "10"],
      hints=["The axis you name is the one that disappears."], solution="Axis 0 (length 32) disappears: `(10,)`."),
    M("rd-p2", "`A` has shape `(8, 5, 3)`. What is the shape of `A.sum(axis=1)`?", "(8,3)", accepted=["(8, 3)"],
      hints=["Remove the middle axis."], solution="`(8, 3)`."),
    M("rd-p3", "`A` has shape `(8, 5, 3)`. What is the shape of `A.max(axis=-1, keepdims=True)`?", "(8,5,1)", accepted=["(8, 5, 1)"],
      hints=["`axis=-1` is the last axis; `keepdims` leaves it with length 1."], solution="`(8, 5, 1)`."),
    M("rd-p4", "`x = np.array([[1, 9, 3], [7, 2, 8]])`. What is `x.argmax(axis=1).sum()`?", "3",
      hints=["Find the index of the largest entry in each row."],
      solution="Row 0's max (9) is at index 1, row 1's max (8) at index 2. $1 + 2 = 3$."),
    C("rd-p5",
      'Write `standardize(X)` that rescales each **column** of `X` to have mean 0 and standard deviation 1.',
      """
      import numpy as np

      def standardize(X):
          pass
      """,
      """
      import numpy as np
      rng = np.random.default_rng(3)
      X = rng.normal(5, 3, size=(200, 4)) * np.array([1, 10, 0.1, 2])
      Z = standardize(X)
      assert Z.shape == X.shape
      assert np.allclose(Z.mean(axis=0), 0, atol=1e-9)
      assert np.allclose(Z.std(axis=0), 1)
      """,
      """
      def standardize(X):
          return (X - X.mean(axis=0)) / X.std(axis=0)
      """,
      hints=["Column statistics come from reducing over axis 0.", "Shapes `(N, D)` and `(D,)` broadcast correctly."],
      inputs=[('X', 'a NumPy array of floats, shape `(N, D)`: `N` samples (rows) and `D` features (columns). No column is constant.')],
      returns='a NumPy array of shape `(N, D)`: every column has had its own mean subtracted and has then been divided by its own standard deviation.',
      example=('X = np.array([[1., 10.],\n              [3., 30.]])', 'standardize(X)', 'np.array([[-1., -1.], [1., 1.]])'),
      tools=["`X.std(axis=0)` gives each column's standard deviation, shape `(D,)`, the same way `X.mean(axis=0)` gives each column's mean."]),
    C("rd-p6",
      "Write `row_normalize(C)` that divides each row of a 2-D array by its row sum, so every row sums to 1. It must work for non-square arrays too.",
      """
      import numpy as np

      def row_normalize(C):
          pass
      """,
      """
      import numpy as np
      C = np.array([[1., 3.], [2., 2.], [5., 5.]])
      P = row_normalize(C)
      assert P.shape == (3, 2)
      assert np.allclose(P, [[0.25, 0.75], [0.5, 0.5], [0.5, 0.5]])
      Q = np.arange(1., 10.).reshape(3, 3)
      assert np.allclose(row_normalize(Q).sum(axis=1), 1)
      assert np.allclose(row_normalize(Q)[0], [1/6, 2/6, 3/6])
      """,
      """
      def row_normalize(C):
          return C / C.sum(axis=1, keepdims=True)
      """,
      hints=["Sum over axis 1, and keep the axis so the result broadcasts per row."],
      inputs=[('C', 'a 2-D NumPy array of non-negative numbers, shape `(R, K)`. It need not be square, and no row sums to 0.')],
      returns="a NumPy array of shape `(R, K)`: each row of `C` divided by that row's sum, so every row sums to 1.",
      example=('C = np.array([[1., 3.],\n              [2., 2.],\n              [5., 5.]])', 'row_normalize(C)', 'np.array([[0.25, 0.75], [0.5, 0.5], [0.5, 0.5]])')),
    E("rd-p7", "For a batch of token embeddings `H` with shape `(B, T, C)`, explain what `H.mean(axis=1)` computes and what shape it has. When would you want this in a model?",
      ["axis=1 is the time/sequence axis, which disappears",
       "Result has shape (B, C)",
       "It averages the T token vectors in each sequence into one vector per sequence",
       "Use case, e.g. mean-pooling a sequence into a single representation for classification"],
      hints=["Name each axis first: batch, time, channel."]),
  ],
  "reviewPool": [
    M("rd-r1", "`X` has shape `(100, 3)`. What is the shape of `X.std(axis=1, keepdims=True)`?", "(100,1)", accepted=["(100, 1)"],
      hints=["Axis 1 is kept with length 1."], solution="`(100, 1)`."),
    M("rd-r2", "`x = np.array([[2, 4], [6, 8]])`. What is `x.mean(axis=0)[1]`?", "6",
      hints=["`axis=0` averages down each column."], solution="Column 1 is `[4, 8]`, mean 6."),
    M("rd-r3", "`m = np.array([True, False, True, True])`. What is `m.mean()`?", "0.75", accepted=["3/4"],
      hints=["`True` counts as 1."], solution="$3/4 = 0.75$."),
    M("rd-r4", "`A` has shape `(4, 6, 2)`. What is the shape of `A.sum(axis=(0, 2))`?", "(6,)", accepted=["(6)", "6"],
      hints=["Both named axes disappear."], solution="Only the middle axis survives: `(6,)`."),
    C("rd-r5",
      "Write `top_class_counts(logits, k)` that counts how many samples are predicted as each class. A sample's predicted class is the column holding its highest score.",
      """
      import numpy as np

      def top_class_counts(logits, k):
          pass
      """,
      """
      import numpy as np
      L = np.array([[0, 5, 1], [9, 0, 0], [1, 2, 3], [0, 7, 1]])
      out = top_class_counts(L, 3)
      assert list(out) == [1, 2, 1], out
      """,
      """
      def top_class_counts(logits, k):
          pred = logits.argmax(axis=1)
          return np.bincount(pred, minlength=k)
      """,
      hints=["First get predictions with argmax over the class axis.",
             "`np.bincount` counts integers; or compare with `np.arange(k)[:, None]` and sum."],
      inputs=[('logits', 'a NumPy array of shape `(N, k)`: one row of `k` class scores for each of `N` samples.'),
              ('k', 'a Python `int`, the number of classes.')],
      returns='an int NumPy array of shape `(k,)`. Entry `c` is how many rows have their highest score in column `c`.',
      example=('logits = np.array([[0, 5, 1],\n                   [9, 0, 0],\n                   [1, 2, 3],\n                   [0, 7, 1]])', 'top_class_counts(logits, 3)', 'np.array([1, 2, 1])'),
      tools=['`np.bincount(a, minlength=k)` counts how many times each integer `0, 1, ..., k-1` appears in an int array `a`.']),
    E("rd-r6", "Why does `C / C.sum(axis=1)` give wrong answers for a square matrix `C` without raising an error? How do you fix it?",
      ["C.sum(axis=1) has shape (n,), which broadcasts as a row (1, n)",
       "So entry (i, j) is divided by row j's sum, not row i's",
       "A square matrix makes the shapes compatible, so there's no error",
       "Fix: keepdims=True (or [:, None]) to get shape (n, 1)"],
      hints=["Right-align the shapes `(n, n)` and `(n,)`."]),
  ],
  "selfExplanation": {
    "prompt": "Explain reductions along an axis to a friend: what `axis=k` means, what `keepdims=True` changes, and why `keepdims` matters when you broadcast the result back. Use a concrete shape.",
    "rubric": [
      "axis=k is the axis that gets collapsed and disappears from the shape",
      "A concrete example with correct before/after shapes",
      "keepdims=True leaves that axis with length 1",
      "keepdims makes the result broadcast correctly against the original array (e.g. normalising rows)"
    ]
  }
}
