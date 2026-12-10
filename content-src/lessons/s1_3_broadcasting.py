FILE = "lesson-np-broadcasting"
LESSON = {
  "topicID": "py-np-broadcasting",
  "masteryStreak": 3,
  "resources": [
    R("NumPy user guide: Broadcasting", "https://numpy.org/doc/stable/user/basics.broadcasting.html", "read"),
    R("Python for Data Analysis, appendix A.3: Broadcasting", "https://wesmckinney.com/book/advanced-numpy.html", "read"),
    R("Tensor Puzzles (Sasha Rush)", "https://github.com/srush/Tensor-Puzzles", "practice", "Built entirely on broadcasting."),
  ],
  "intro": r"""**Broadcasting** lets NumPy combine arrays of different shapes, as if the smaller one were copied along the missing axes (no copy is actually made).

The rule, applied to shapes aligned **from the right**:

1. If one shape has fewer axes, pad it with 1s on the left.
2. Two lengths are compatible if they are equal or one of them is 1.
3. The result takes the larger length on each axis.

For $A$ of shape `(3, 1)` and $b$ of shape `(4,)`, the sum $C = A + b$ has shape `(3, 4)` with

$$C_{ij} = A_{i1} + b_j$$

You often add a length-1 axis on purpose to make shapes line up: `x[:, None]` turns shape `(n,)` into a column `(n, 1)`, and `x[None, :]` turns it into a row `(1, n)`. So `x[:, None] - y[None, :]` gives every difference $x_i - y_j$ in one `(n, m)` array.

This is how a bias vector gets added to every row of a batch in a neural net.""",
  "workedExample": {
    "title": "Centring the columns of a matrix",
    "problem": "`X` has shape `(100, 3)` (100 samples, 3 features). Subtract each column's mean.",
    "steps": [
      "`X.mean(axis=0)` averages over the 100 rows, leaving shape `(3,)`.",
      "Align from the right: `(100, 3)` and `(3,)`. Pad the shorter one to `(1, 3)`.",
      "Axis by axis: $100$ vs $1$ is fine (1 stretches), $3$ vs $3$ is equal. Result shape `(100, 3)`.",
      "So `X - X.mean(axis=0)` subtracts $\\mu_j$ from every entry of column $j$: $X'_{ij} = X_{ij} - \\mu_j$. No loop needed."
    ]
  },
  "fadedExample": {
    "title": "Centring the rows instead",
    "problem": "Same `X` of shape `(100, 3)`, but now subtract each **row's** mean.",
    "steps": [
      blank("`m = X.mean(axis=1)` averages over the 3 columns. Its shape is:", "(100,)", ["(100)", "100"]),
      step("`X - m` fails: aligning `(100, 3)` with `(100,)` from the right compares 3 with 100."),
      blank("Fix it by making `m` a column. With `keepdims=True` (or `m[:, None]`), its shape becomes:", "(100,1)", ["(100, 1)"]),
      step("Now `(100, 3)` and `(100, 1)` broadcast to `(100, 3)`, and each row has its own mean removed."),
    ]
  },
  "practice": [
    M("bc-p1", "What is the shape of `np.ones((5, 1)) + np.ones((1, 4))`?", "(5,4)", accepted=["(5, 4)"],
      hints=["On each axis, a length of 1 stretches to match the other."],
      solution="$5$ vs $1$ gives $5$; $1$ vs $4$ gives $4$: `(5, 4)`."),
    M("bc-p2", "What is the shape of `np.ones((8, 1, 6)) * np.ones((7, 1))`? Write `error` if they don't broadcast.", "(8,7,6)",
      accepted=["(8, 7, 6)"],
      hints=["Pad the shorter shape on the left: `(7, 1)` becomes `(1, 7, 1)`."],
      solution="`(8,1,6)` with `(1,7,1)`: lengths 8, 7, 6. Result `(8, 7, 6)`."),
    M("bc-p3", "Do shapes `(4, 3)` and `(4,)` broadcast? Answer `yes` or `no`.", "no",
      hints=["Align from the **right**, not the left."],
      solution="From the right, 3 is compared with 4: neither is 1, so it's an error. You'd need `(4, 1)`."),
    C("bc-p4",
      r"Write `pairwise_sq_dists(X, Y)` that returns the squared distance between every row of `X` and every row of `Y`. Use broadcasting, no loops.",
      """
      import numpy as np

      def pairwise_sq_dists(X, Y):
          pass
      """,
      """
      import numpy as np
      rng = np.random.default_rng(0)
      X = rng.normal(size=(4, 3)); Y = rng.normal(size=(5, 3))
      D = pairwise_sq_dists(X, Y)
      assert D.shape == (4, 5), D.shape
      ref = np.array([[((x - y)**2).sum() for y in Y] for x in X])
      assert np.allclose(D, ref)
      """,
      """
      def pairwise_sq_dists(X, Y):
          diff = X[:, None, :] - Y[None, :, :]   # (n, m, d)
          return (diff ** 2).sum(axis=-1)        # (n, m)
      """,
      hints=["Give `X` shape `(n, 1, d)` and `Y` shape `(1, m, d)`.", "Subtract, square, then sum over the last axis."],
      inputs=[("X", "a NumPy array of shape `(n, d)`: `n` points, each a vector of `d` numbers."),
              ("Y", "a NumPy array of shape `(m, d)`: `m` more points with the same `d`.")],
      returns=r"a NumPy array of shape `(n, m)`. Entry `[i, j]` is the squared distance between row `i` of `X` and row `j` of `Y`: $\sum_k (X_{ik} - Y_{jk})^2$.",
      example=("X = np.array([[0., 0.],\n              [1., 1.]])\nY = np.array([[1., 0.],\n              [3., 4.],\n              [0., 0.]])", "pairwise_sq_dists(X, Y)", "np.array([[1., 25., 0.], [1., 13., 2.]])"),
      tools=["`None` in an index inserts a length-1 axis anywhere, e.g. `X[:, None, :]`.",
             "`A.sum(axis=-1)` adds along the last axis, which then disappears."]),
    M("bc-p5", "A batch `H` has shape `(32, 128)` and a bias `b` has shape `(128,)`. What is the shape of `H + b`?", "(32,128)",
      accepted=["(32, 128)"],
      hints=["`b` is treated as shape `(1, 128)`."], solution="`(32, 128)`: the bias is added to every row."),
  ],
  "reviewPool": [
    M("bc-r1", "Shape of `np.ones((2, 1, 5)) + np.ones((3, 1))`? Write `error` if they don't broadcast.", "(2,3,5)", accepted=["(2, 3, 5)"],
      hints=["Pad `(3, 1)` to `(1, 3, 1)`."], solution="`(2, 3, 5)`."),
    M("bc-r2", "Shape of `np.ones((6, 2)) - np.ones((6,))`? Write `error` if they don't broadcast.", "error",
      hints=["Compare the last axes first."], solution="2 vs 6: neither is 1, so it raises an error."),
    M("bc-r3", "`x` has shape `(10,)`. What is the shape of `x[:, None] * x[None, :]`?", "(10,10)", accepted=["(10, 10)"],
      hints=["`(10, 1)` times `(1, 10)`."], solution="The outer product, shape `(10, 10)`."),
    E("bc-r4", "Why does `X - X.mean(axis=1)` fail for `X` of shape `(100, 3)`, and what's the fix? (`X.mean(axis=1)` averages each row.)",
      ["Mean over axis 1 has shape (100,)",
       "Broadcasting aligns shapes from the right, so 3 is compared with 100",
       "Neither length is 1, so it errors",
       "Fix: keepdims=True or [:, None] to get shape (100, 1)"],
      hints=["Write both shapes one above the other, right-aligned."]),
    C("bc-r5",
      "Write `center_rows(X)` that subtracts each row's own mean from that row, as in the faded example.",
      """
      import numpy as np

      def center_rows(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[1., 2., 3.], [10., 10., 40.]])
      Z = center_rows(X)
      assert Z.shape == (2, 3), Z.shape
      assert np.allclose(Z, [[-1., 0., 1.], [-10., -10., 20.]])
      R = np.random.default_rng(1).normal(size=(5, 4))
      assert np.allclose(center_rows(R).mean(axis=1), 0)
      """,
      """
      def center_rows(X):
          return X - X.mean(axis=1, keepdims=True)
      """,
      hints=["The row means have shape `(N,)`; they need shape `(N, 1)` to line up with `X`."],
      inputs=[("X", "a NumPy array of floats, shape `(N, D)`: `N` rows of `D` numbers.")],
      returns="a NumPy array of shape `(N, D)` where every row has had its own mean subtracted, so each row now averages to 0.",
      example=("X = np.array([[1., 2., 3.],\n              [10., 10., 40.]])", "center_rows(X)", "np.array([[-1., 0., 1.], [-10., -10., 20.]])"),
      tools=["`X.mean(axis=1)` averages each row, giving shape `(N,)`; adding `keepdims=True` gives shape `(N, 1)`."]),
  ],
  "selfExplanation": {
    "prompt": "Teach broadcasting to someone who knows Python but not NumPy. Cover the rule, one example that works, one that fails, and why it matters for neural networks.",
    "rubric": [
      "Shapes are aligned from the right and padded with 1s on the left",
      "Each axis must be equal or have a 1; the result takes the larger length",
      "A correct working example and a correct failing example",
      "Connects to ML, e.g. adding a bias vector to every row of a batch"
    ]
  }
}
