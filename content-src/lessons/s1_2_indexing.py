FILE = "lesson-np-indexing"
LESSON = {
  "topicID": "py-np-indexing",
  "masteryStreak": 3,
  "resources": [
    R("Python for Data Analysis, ch. 4.1: Basic indexing and slicing, Boolean indexing, Fancy indexing",
      "https://wesmckinney.com/book/numpy-basics.html", "read"),
    R("NumPy user guide: Indexing on ndarrays", "https://numpy.org/doc/stable/user/basics.indexing.html", "read",
      "The reference for views vs copies."),
    R("100 NumPy exercises (MIT licence), #1 to #30", "https://github.com/rougier/numpy-100", "practice"),
  ],
  "intro": r"""NumPy gives you four ways to pick elements out of an array, and they behave differently:

| You write | Name | Result |
|---|---|---|
| `a[2, 1]` | integer index | one element, removes that axis |
| `a[1:3, :]` | slice | a **view** (shares memory) |
| `a[a > 0]` | boolean mask | a **copy**, always 1-D |
| `a[[0, 2]]` | fancy (integer array) index | a **copy** |

Two rules to keep in your head:

1. **Each integer index removes an axis; each slice keeps it.** For `X` of shape `(4, 5)`, `X[0]` has shape `(5,)` but `X[0:1]` has shape `(1, 5)`.
2. **Slices are views.** Writing into `X[:2]` changes `X`. Masks and fancy indices return copies, but *assigning* through them (`X[X < 0] = 0`) writes into the original.

In ML you use masks to filter data (`X[y == 1]`), fancy indexing to gather rows (embedding lookup is `E[token_ids]`), and slicing to batch (`X[i:i+32]`).""",
  "workedExample": {
    "title": "Picking the correct-class scores",
    "problem": "`scores` has shape `(4, 3)`: 4 samples, 3 classes. `y = np.array([2, 0, 1, 2])` holds each sample's true class. Get the vector $s$ with $s_i = \\text{scores}_{i, y_i}$.",
    "steps": [
      "We want one element per row, a different column in each row. A single slice can't do that, so we need fancy indexing on **both** axes.",
      "Build the row indices: `rows = np.arange(4)`, which is `[0, 1, 2, 3]`.",
      "Index with two integer arrays of the same shape: `scores[rows, y]`. NumPy pairs them up elementwise: `(0, 2), (1, 0), (2, 1), (3, 2)`.",
      "The result has the shape of the index arrays, `(4,)`. This exact line appears in every cross-entropy loss: `-np.log(probs[np.arange(N), y])`."
    ]
  },
  "fadedExample": {
    "title": "Clipping negatives in place",
    "problem": "`X` has shape `(100, 3)`. Set every negative entry to 0 without a loop, then count how many rows had at least one negative.",
    "steps": [
      blank("`mask = X < 0` compares elementwise. Its dtype is `bool` and its shape is:", "(100,3)", ["(100, 3)"]),
      step("Assigning through a mask writes into the original array: `X[mask] = 0`."),
      blank("Before the assignment, `mask.any(axis=1)` gives one boolean per row. What is its shape?", "(100,)", ["(100)", "100"]),
      step("Booleans sum as 0/1, so the count is `mask.any(axis=1).sum()` (compute it before you overwrite `X`)."),
    ]
  },
  "practice": [
    M("ix-p1", "`X = np.arange(20).reshape(4, 5)`. What is the shape of `X[1:3, 2]`?", "(2,)",
      accepted=["(2)", "2"],
      hints=["The slice `1:3` keeps its axis (length 2). The integer `2` removes its axis."],
      solution="Rows 1 and 2 (length 2), one column: shape `(2,)`. Values `[7, 12]`."),
    M("ix-p2", "Same `X = np.arange(20).reshape(4, 5)`. What is `X[2, 3]`?", "13",
      hints=["Row $r$, column $c$ holds $5r + c$."],
      solution="$5 \\cdot 2 + 3 = 13$."),
    M("ix-p3", "`a = np.array([3, -1, 4, -1, 5, -9])`. What is `a[a < 0].sum()`?", "-11",
      hints=["The mask picks `-1, -1, -9`."],
      solution="$-1 - 1 - 9 = -11$."),
    M("ix-p4", "`b = X[:2]` where `X` is a NumPy array. Then you run `b[0, 0] = 99`. Does `X[0, 0]` change? Answer `yes` or `no`.",
      "yes", hints=["Is a basic slice a view or a copy?"],
      solution="Yes. A basic slice is a view, so `b` and `X` share memory."),
    C("ix-p5",
      'Write `gather_correct(probs, y)` that returns the probability each sample gave to its **true** class. No loops.',
      """
      import numpy as np

      def gather_correct(probs, y):
          pass
      """,
      """
      import numpy as np
      p = np.array([[0.1, 0.7, 0.2], [0.5, 0.3, 0.2], [0.25, 0.25, 0.5]])
      y = np.array([1, 0, 2])
      out = gather_correct(p, y)
      assert out.shape == (3,), out.shape
      assert np.allclose(out, [0.7, 0.5, 0.5])
      rng = np.random.default_rng(1)
      P = rng.random((50, 7)); Y = rng.integers(0, 7, 50)
      assert np.allclose(gather_correct(P, Y), [P[i, Y[i]] for i in range(50)])
      """,
      """
      def gather_correct(probs, y):
          return probs[np.arange(len(y)), y]
      """,
      hints=["You need a row index array and a column index array of the same length.",
             "`np.arange(N)` gives the row indices."],
      inputs=[('probs', "a NumPy array of shape `(N, K)`. Row `i` holds sample `i`'s probabilities for the `K` classes. `N` is the number of samples and `K` the number of classes."),
              ('y', 'a NumPy array of `N` integers, shape `(N,)`. `y[i]` is the true class of sample `i`, a number from `0` to `K - 1`.')],
      returns='a NumPy array of shape `(N,)` whose entry `i` is `probs[i, y[i]]`.',
      example=('probs = np.array([[0.1, 0.7, 0.2],\n                  [0.5, 0.3, 0.2]])\ny = np.array([1, 0])', 'gather_correct(probs, y)', 'np.array([0.7, 0.5])'),
      tools=["`N` isn't passed in, so get it from an input: `len(y)` or `probs.shape[0]`.",
             '`np.arange(N)` gives the array `[0, 1, ..., N-1]`.']),
    C("ix-p6",
      'Write `class_means(X, y, k)` that returns the average data point of each class. You may loop over the `k` classes, but not over the samples.',
      """
      import numpy as np

      def class_means(X, y, k):
          pass
      """,
      """
      import numpy as np
      rng = np.random.default_rng(2)
      X = rng.normal(size=(60, 4)); y = np.repeat(np.arange(3), 20); rng.shuffle(y)
      M_ = class_means(X, y, 3)
      assert M_.shape == (3, 4), M_.shape
      for c in range(3):
          assert np.allclose(M_[c], X[y == c].mean(axis=0))
      """,
      """
      def class_means(X, y, k):
          return np.stack([X[y == c].mean(axis=0) for c in range(k)])
      """,
      hints=["`X[y == c]` selects the rows with label `c`.", "Average those rows over axis 0, then stack the k results."],
      inputs=[('X', 'a NumPy array of shape `(N, d)`: `N` data points (rows), each with `d` features (columns).'),
              ('y', 'a NumPy array of shape `(N,)` of integer labels. `y[i]` is the class of row `i` of `X`, a number from `0` to `k - 1`.'),
              ('k', 'a Python `int`, the number of classes. Every class has at least one row.')],
      returns='a NumPy array of shape `(k, d)`. Row `c` is the mean of all the rows of `X` whose label is `c`.',
      example=('X = np.array([[1., 2.],\n              [3., 4.],\n              [10., 20.]])\ny = np.array([0, 0, 1])', 'class_means(X, y, 2)', 'np.array([[2., 3.], [10., 20.]])'),
      tools=['`A.mean(axis=0)` averages the rows of a 2-D array `A` together, giving one mean per column (shape `(d,)`). The reductions lesson covers this in depth.',
             '`np.array(list_of_rows)` turns a Python list of equal-length 1-D arrays into a 2-D array.']),
    M("ix-p7", "`E` is an embedding table of shape `(1000, 64)` and `ids` has shape `(8, 16)` (8 sequences of 16 token ids). What is the shape of `E[ids]`?",
      "(8,16,64)", accepted=["(8, 16, 64)"],
      hints=["Fancy indexing on the first axis replaces that axis with the shape of the index array."],
      solution="The axis of length 1000 is replaced by `(8, 16)`, giving `(8, 16, 64)`. This is exactly an embedding lookup."),
  ],
  "reviewPool": [
    M("ix-r1", "`X` has shape `(6, 7)`. What is the shape of `X[0:1, :]`?", "(1,7)", accepted=["(1, 7)"],
      hints=["A slice keeps its axis, even when it picks one row."],
      solution="`(1, 7)`. Compare `X[0]`, which has shape `(7,)`."),
    M("ix-r2", "`a = np.arange(10)`. What is `a[::3].sum()`?", "18",
      hints=["`a[::3]` takes every third element starting at 0."],
      solution="`[0, 3, 6, 9]` sums to 18."),
    M("ix-r3", "`a = np.arange(10)`. What is `a[-3:].sum()`?", "24",
      hints=["Negative indices count from the end."],
      solution="`[7, 8, 9]` sums to 24."),
    C("ix-r4",
      "Write `relu_inplace(x)` that sets every negative entry of the array `x` to 0 **in place** (it should modify `x`; returning it is optional).",
      """
      import numpy as np

      def relu_inplace(x):
          pass
      """,
      """
      import numpy as np
      x = np.array([[1.0, -2.0], [-0.5, 3.0]])
      relu_inplace(x)
      assert np.array_equal(x, [[1.0, 0.0], [0.0, 3.0]]), x
      """,
      """
      def relu_inplace(x):
          x[x < 0] = 0
          return x
      """,
      hints=["Assigning through a boolean mask writes into the original array."],
      inputs=[('x', 'a NumPy array of floats, any shape (the tests use a `(2, 2)` matrix).')],
      returns='nothing is required. The job is to change `x` itself; returning `x` as well is fine.',
      example=('x = np.array([[1.0, -2.0],\n              [-0.5, 3.0]])\nrelu_inplace(x)', 'x', 'np.array([[1.0, 0.0], [0.0, 3.0]])', 'x is now')),
    E("ix-r5", "You write `b = X[X > 0]` and then `b[:] = 0`. Explain why `X` is unchanged, and how you would actually zero the positive entries of `X`.",
      ["Boolean mask indexing returns a copy, not a view",
       "So writing into b doesn't touch X",
       "Assigning through the mask, X[X > 0] = 0, writes into X",
       "Contrast with basic slices, which are views"],
      hints=["Which kinds of indexing return views?"]),
    M("ix-r6", "`scores` has shape `(5, 10)` and `y` has shape `(5,)`. What is the shape of `scores[np.arange(5), y]`?", "(5,)",
      accepted=["(5)", "5"], hints=["The result has the shape of the (paired) index arrays."],
      solution="`(5,)`: one score per row."),
    M("ix-r7", "`a = np.array([10, 20, 30, 40])`. What is `a[[3, 0, 3]].sum()`?", "90",
      hints=["Fancy indexing can repeat indices."],
      solution="`[40, 10, 40]` sums to 90."),
  ],
  "selfExplanation": {
    "prompt": "Explain the difference between `X[0]`, `X[0:1]`, `X[X > 0]` and `X[[0, 0]]` for a 2-D array `X`: what shape each gives and whether it's a view or a copy. Then give one ML use of fancy indexing.",
    "rubric": [
      "X[0] removes the first axis; X[0:1] keeps it with length 1",
      "Basic slices are views that share memory",
      "Boolean masks return a 1-D copy of the selected elements",
      "Fancy indexing returns a copy and can repeat rows",
      "An ML example, e.g. embedding lookup or picking correct-class probabilities"
    ]
  }
}
