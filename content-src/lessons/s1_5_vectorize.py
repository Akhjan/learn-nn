FILE = "lesson-np-vectorize"
LESSON = {
  "topicID": "py-np-vectorize",
  "masteryStreak": 3,
  "resources": [
    R("Python for Data Analysis, ch. 4.3: Array-oriented programming with arrays",
      "https://wesmckinney.com/book/numpy-basics.html", "read",
      "Covers np.where and expressing conditional logic as array operations."),
    R("NumPy user guide: Universal functions (ufuncs)", "https://numpy.org/doc/stable/user/basics.ufuncs.html", "read"),
    R("Tensor Puzzles (Sasha Rush)", "https://github.com/srush/Tensor-Puzzles", "practice",
      "Rebuild NumPy functions in one line with broadcasting. Do the first 6 after this lesson."),
  ],
  "intro": r"""A Python loop over array elements runs at Python speed, roughly a million simple operations per second. The same work as one array expression runs in compiled C, often **50 to 500 times faster**. Deep learning code is written almost entirely without loops over data.

The recipe for vectorising a loop:

1. **Write the loop's maths as a formula with indices**, e.g. $y_i = \max(0, x_i)$ or $D_{ij} = \lVert a_i - b_j \rVert$.
2. **Give every index its own axis.** $i$ and $j$ become two axes, so use broadcasting: `a[:, None]` and `b[None, :]`.
3. **Replace sums over an index with a reduction** over that axis.
4. **Replace `if` with `np.where(cond, a, b)`** or a mask.

Useful whole-array tools: elementwise ufuncs (`np.exp`, `np.maximum`), `np.where`, `np.cumsum`, comparisons that produce boolean arrays, and `@` for sums of products.""",
  "workedExample": {
    "title": "Vectorising mean squared error",
    "problem": "Turn this loop into one line:\n\n```python\ntotal = 0.0\nfor i in range(len(y)):\n    total += (y_hat[i] - y[i]) ** 2\nmse = total / len(y)\n```",
    "steps": [
      "Write the formula: $\\text{MSE} = \\frac{1}{N} \\sum_i (\\hat y_i - y_i)^2$.",
      "The only index is $i$, and both arrays already have it as their one axis. So `y_hat - y` computes every difference at once.",
      "Squaring is elementwise: `(y_hat - y) ** 2`.",
      "$\\frac{1}{N}\\sum_i$ is a mean over that axis: `mse = ((y_hat - y) ** 2).mean()`."
    ]
  },
  "fadedExample": {
    "title": "One-hot encoding",
    "problem": "Labels `y` have shape `(N,)` with values in `0..K-1`. Build `Y` of shape `(N, K)` with `Y[i, c] = 1` if `y[i] == c`, else 0. The loop version sets one entry per row.",
    "steps": [
      step("Formula: $Y_{ic} = [y_i = c]$. Two indices, $i$ and $c$, so we need two axes."),
      blank("Put $i$ on axis 0: `y[:, None]` has shape (for `N = 5`):", "(5,1)", ["(5, 1)"]),
      blank("Put $c$ on axis 1: `np.arange(K)[None, :]` has shape (for `K = 3`):", "(1,3)", ["(1, 3)"]),
      step("`y[:, None] == np.arange(K)` broadcasts to `(N, K)` booleans, true exactly where $y_i = c$."),
      step("Convert to numbers with `.astype(float)`. Two lines, no loop. (Fancy-index assignment `Y[np.arange(N), y] = 1` also works.)"),
    ]
  },
  "practice": [
    C("vz-p1",
      "Vectorise this function. `x` is a 1-D array.\n\n```python\ndef leaky_relu(x, a=0.01):\n    out = np.empty_like(x)\n    for i in range(len(x)):\n        out[i] = x[i] if x[i] > 0 else a * x[i]\n    return out\n```",
      """
      import numpy as np

      def leaky_relu(x, a=0.01):
          pass
      """,
      """
      import numpy as np
      x = np.array([-2.0, -0.5, 0.0, 1.5, 3.0])
      assert np.allclose(leaky_relu(x), [-0.02, -0.005, 0.0, 1.5, 3.0])
      assert np.allclose(leaky_relu(x, a=0.1), [-0.2, -0.05, 0.0, 1.5, 3.0])
      X = np.array([[-1.0, 2.0], [3.0, -4.0]])
      assert np.allclose(leaky_relu(X), [[-0.01, 2.0], [3.0, -0.04]])
      """,
      """
      def leaky_relu(x, a=0.01):
          return np.where(x > 0, x, a * x)
      """,
      hints=["Replace the `if` with `np.where(condition, value_if_true, value_if_false)`."],
      inputs=[('x', 'a NumPy array of floats. The loop assumes 1-D, but your version should work for any shape (the tests also pass a 2-D array).'),
              ('a', 'a float, the slope used for negative inputs (default `0.01`).')],
      returns='an array shaped like `x`: each entry stays the same if it is positive, and is multiplied by `a` otherwise.',
      example=('', 'leaky_relu(np.array([-2.0, 0.0, 3.0]))', 'np.array([-0.02, 0.0, 3.0])')),
    C("vz-p2",
      'Write `one_hot(y, K)` that turns integer labels into one-hot rows, as in the faded example. No loops.',
      """
      import numpy as np

      def one_hot(y, K):
          pass
      """,
      """
      import numpy as np
      Y = one_hot(np.array([2, 0, 1, 2]), 3)
      assert Y.shape == (4, 3)
      assert np.array_equal(Y, [[0,0,1],[1,0,0],[0,1,0],[0,0,1]])
      assert Y.dtype.kind == 'f'
      """,
      """
      def one_hot(y, K):
          return (y[:, None] == np.arange(K)).astype(float)
      """,
      hints=["Compare a column of labels with a row of class ids."],
      inputs=[('y', 'a NumPy array of `N` integer labels, shape `(N,)`, each from `0` to `K - 1`.'),
              ('K', 'a Python `int`, the number of classes.')],
      returns='a float NumPy array of shape `(N, K)`. Row `i` is all zeros except for a `1.0` in column `y[i]`.',
      example=('y = np.array([2, 0, 1])', 'one_hot(y, 3)', 'np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])'),
      tools=['`.astype(float)` turns a boolean array into `0.0`s and `1.0`s.']),
    M("vz-p3", "To vectorise $D_{ij} = |a_i - b_j|$ for `a` of shape `(4,)` and `b` of shape `(6,)`, you write `np.abs(a[:, None] - b[None, :])`. What is the result's shape?",
      "(4,6)", accepted=["(4, 6)"], hints=["$i$ is axis 0 and $j$ is axis 1."],
      solution="`(4, 1)` against `(1, 6)` broadcasts to `(4, 6)`."),
    C("vz-p4",
      'Write `moving_average(x, w)` that returns the mean of every window of `w` consecutive values in `x`. No Python loops: use `np.cumsum`.',
      """
      import numpy as np

      def moving_average(x, w):
          pass
      """,
      """
      import numpy as np
      x = np.array([1., 2., 3., 4., 5., 6.])
      assert np.allclose(moving_average(x, 3), [2., 3., 4., 5.])
      assert np.allclose(moving_average(x, 1), x)
      rng = np.random.default_rng(4); z = rng.normal(size=50)
      assert np.allclose(moving_average(z, 7), [z[i:i+7].mean() for i in range(44)])
      """,
      """
      def moving_average(x, w):
          c = np.cumsum(np.concatenate([[0.0], x]))
          return (c[w:] - c[:-w]) / w
      """,
      hints=["With `c` the cumulative sum and a leading 0, the sum of `x[i:i+w]` is `c[i+w] - c[i]`.",
             "Prepend a 0 with `np.concatenate([[0.0], x])` before the cumsum."],
      inputs=[('x', 'a 1-D NumPy array of floats with length `n`.'),
              ('w', 'a Python `int`, the window length, with `1 <= w <= n`.')],
      returns='a 1-D NumPy array of length `n - w + 1`. Entry `i` is the mean of `x[i], x[i+1], ..., x[i+w-1]`.',
      example=('x = np.array([1., 2., 3., 4., 5., 6.])', 'moving_average(x, 3)', 'np.array([2., 3., 4., 5.])'),
      tools=['`np.cumsum(x)` gives running totals: `np.cumsum([1, 2, 3])` is `[1, 3, 6]`.',
             '`np.concatenate([[0.0], x])` puts a `0.0` in front of `x`.']),
    M("vz-p5", "The loop `for i in range(N): for j in range(N): S[i, j] = x[i] * x[j]` builds `S`. For `x = np.array([1, 2, 3, 4])`, what is `S[2, 3]`?", "12",
      hints=["$S_{ij} = x_i x_j$, the outer product."], solution="$x_2 x_3 = 3 \\cdot 4 = 12$. The whole matrix is `x[:, None] * x[None, :]` or `np.outer(x, x)`."),
    C("vz-p6",
      'Write `count_within(points, center, r)` that counts how many points lie within distance `r` of `center` (a point exactly `r` away counts). No loops.',
      """
      import numpy as np

      def count_within(points, center, r):
          pass
      """,
      """
      import numpy as np
      P = np.array([[0, 0], [1, 0], [3, 4], [0.5, 0.5], [-1, -1]], dtype=float)
      assert count_within(P, np.array([0., 0.]), 1.0) == 3
      assert count_within(P, np.array([3., 4.]), 0.1) == 1
      """,
      """
      def count_within(points, center, r):
          d2 = ((points - center) ** 2).sum(axis=1)
          return int((d2 <= r * r).sum())
      """,
      hints=["Subtract the centre (broadcasts), square, sum over the coordinate axis.",
             "Count `True`s by summing the boolean array."],
      inputs=[('points', 'a NumPy array of shape `(N, 2)`: `N` points in the plane, one `(x, y)` pair per row.'),
              ('center', 'a NumPy array of shape `(2,)`, the point to measure from.'),
              ('r', 'a float, the radius.')],
      returns=r"a Python `int`. The distance between $(x_1, y_1)$ and $(x_2, y_2)$ is $\sqrt{(x_1 - x_2)^2 + (y_1 - y_2)^2}$.",
      example=('points = np.array([[0., 0.],\n                   [1., 0.],\n                   [3., 4.]])\ncenter = np.array([0., 0.])', 'count_within(points, center, 1.0)', '2'),
      tools=['`A.sum(axis=1)` adds across each row of a 2-D array, giving shape `(N,)`.',
             '`int(n)` turns a NumPy number into a plain Python `int`.']),
  ],
  "reviewPool": [
    C("vz-r1",
      "Vectorise: `def clip(x, lo, hi)` that returns `x` with values below `lo` set to `lo` and above `hi` set to `hi`. Don't use `np.clip`.",
      """
      import numpy as np

      def clip(x, lo, hi):
          pass
      """,
      """
      import numpy as np
      assert np.array_equal(clip(np.array([-5, 0, 3, 9]), 0, 5), [0, 0, 3, 5])
      """,
      """
      def clip(x, lo, hi):
          return np.minimum(np.maximum(x, lo), hi)
      """,
      hints=["`np.maximum` and `np.minimum` work elementwise and broadcast scalars."],
      inputs=[('x', 'a NumPy array of numbers, any shape.'),
              ('lo', 'a number, the lower limit.'),
              ('hi', 'a number, the upper limit, with `lo <= hi`.')],
      returns='an array shaped like `x` where values below `lo` become `lo`, values above `hi` become `hi`, and everything else is unchanged.',
      example=('', 'clip(np.array([-5, 0, 3, 9]), 0, 5)', 'np.array([0, 0, 3, 5])'),
      tools=['`np.maximum(a, b)` and `np.minimum(a, b)` take the larger or smaller value elementwise; `b` can be a single number.']),
    C("vz-r2",
      "Write `binary_cross_entropy(p, y)` returning $-\\frac{1}{N}\\sum_i \\big[y_i \\log p_i + (1-y_i)\\log(1-p_i)\\big]$ for 1-D arrays. No loops.",
      """
      import numpy as np

      def binary_cross_entropy(p, y):
          pass
      """,
      """
      import numpy as np
      p = np.array([0.9, 0.2, 0.6]); y = np.array([1, 0, 1])
      ref = -np.mean([np.log(0.9), np.log(0.8), np.log(0.6)])
      assert np.isclose(binary_cross_entropy(p, y), ref)
      """,
      """
      def binary_cross_entropy(p, y):
          return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
      """,
      hints=["Translate the formula term by term; the sum over $i$ becomes a mean."],
      inputs=[('p', 'a 1-D NumPy array of `N` predicted probabilities, each strictly between 0 and 1.'),
              ('y', 'a 1-D NumPy array of `N` true labels, each `0` or `1`.')],
      returns=r"a single float: the formula above, where $\log$ is the natural log.",
      example=('p = np.array([0.9, 0.2])\ny = np.array([1, 0])', 'binary_cross_entropy(p, y)', '0.1643'),
      tools=['`np.log` is the natural log and works elementwise.',
             '`np.mean(a)` averages all entries of `a`.']),
    M("vz-r3", "`x = np.array([3, 1, 4, 1, 5])`. What is `np.cumsum(x)[-1] - np.cumsum(x)[1]`?", "10",
      hints=["`cumsum` gives running totals: `[3, 4, 8, 9, 14]`."], solution="$14 - 4 = 10$, the sum of `x[2:]`."),
    M("vz-r4", "`x = np.array([-3, 2, -1, 4])`. What is `np.where(x > 0, x, 0).sum()`?", "6",
      hints=["Negative entries become 0."], solution="`[0, 2, 0, 4]` sums to 6."),
    E("vz-r5", "Describe your general recipe for turning a double loop like `for i: for j: D[i, j] = f(a[i], b[j])` into NumPy, and say why it's faster.",
      ["Write the formula with indices i and j",
       "Give each index its own axis (a[:, None], b[None, :]) and broadcast",
       "Sums over an index become reductions along that axis; ifs become np.where/masks",
       "It's faster because the work runs in compiled code instead of the Python interpreter, one element at a time"],
      hints=["Think: indices become axes."]),
    M("vz-r6", "`y = np.array([1, 0, 2])` and `K = 4`. How many entries of the one-hot matrix `(y[:, None] == np.arange(K))` are `True`?", "3",
      hints=["Exactly one per row."], solution="One per label: 3. The matrix has shape `(3, 4)`, so the other 9 are `False`."),
  ],
  "selfExplanation": {
    "prompt": "Pick a loop you might write in an ML project (a loss, distances, one-hot labels) and walk through vectorising it step by step. Explain why the vectorised version is faster.",
    "rubric": [
      "States the loop's computation as a formula with indices",
      "Maps each index to an array axis and uses broadcasting where indices differ",
      "Turns sums into reductions or conditions into np.where/masks",
      "Gives a correct final NumPy expression",
      "Explains the speed-up: compiled array operations instead of per-element Python"
    ]
  }
}
