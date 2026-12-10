FILE = "lesson-np-vectorize"
LESSON = {
  "topicID": "py-np-vectorize",
  "masteryStreak": 8,
  "resources": [
    R("Python for Data Analysis, ch. 4.3: Array-oriented programming with arrays",
      "https://wesmckinney.com/book/numpy-basics.html", "read",
      "Covers np.where and expressing conditional logic as array operations."),
    R("NumPy user guide: Universal functions (ufuncs)", "https://numpy.org/doc/stable/user/basics.ufuncs.html", "read"),
    R("Andrew Ng, Neural Networks and Deep Learning, week 2: vectorization", "https://www.coursera.org/learn/neural-networks-deep-learning", "watch",
      "Go deeper: Ng times a loop against the vectorised version (free to audit)."),
    R("Tensor Puzzles (Sasha Rush)", "https://github.com/srush/Tensor-Puzzles", "practice",
      "Rebuild NumPy functions in one line with broadcasting. Do the first 6 after this lesson."),
  ],
  "intro": r"""### Why you need this

In lesson 0, `predict_all` ran one neuron on each apartment with a Python loop. That's fine for 5 apartments. For a million it is painfully slow: a Python loop does roughly a million simple steps per second, while the same work written as one array expression runs in compiled code, often **50 to 500 times faster**. That's why deep learning code almost never loops over examples. This lesson is the skill of turning a loop into array operations: **vectorising**.

### The idea, with small numbers

The loop computed, for each apartment $i$, $\hat y_i = w_1 x_{i1} + w_2 x_{i2} + w_3 x_{i3} + b$. Look at what changes between passes: only the row $i$. So instead of visiting rows one by one, do every row at once:

1. `X * w`: shape `(5, 3) * (3,)` broadcasts, multiplying every apartment's features by the weights. Row 0 becomes `[1000, 200, -150]`.
2. `.sum(axis=1)`: add across each row, one total per apartment: `[1050, 1825, 775, 2500, 1400]`.
3. `+ b`: `[1250, 2025, 975, 2700, 1600]`. Same numbers as the loop, no loop.

### Naming it: the recipe

| Step | Do this | In our example |
|---|---|---|
| 1. Write the formula with indices | name what each loop variable runs over | $\hat y_i = \sum_j w_j X_{ij} + b$: $i$ = apartment, $j$ = feature |
| 2. Give each index an axis | broadcasting lines them up; add axes with `None` if needed | $i$ is axis 0, $j$ is axis 1 of `X * w` |
| 3. Sums become reductions | $\sum_j$ = `.sum(axis=` the axis of $j$ `)` | `.sum(axis=1)` |
| 4. `if` becomes `np.where` or a mask | `np.where(cond, a, b)` picks `a` where `cond` is true, else `b` | ReLU: `np.where(z > 0, z, 0)` |

Here $\sum_j$ ("sum over $j$") means add up the expression for every value of $j$.

### In NumPy

```python
y_hat = (X * w).sum(axis=1) + b             # (5,): every prediction at once
err = y_hat - y                             # (5,): every error at once
too_high = np.where(err > 0, err, 0)        # keep positive errors, others become 0
np.exp(x), np.abs(x), np.maximum(x, 0)      # elementwise functions: one result per entry
```

### Where this shows up in a neural network

Every line of the rent network in lesson 0 was vectorised: one layer for all apartments is a single expression. In the drills you'll write that layer yourself, loop-free, from broadcasting and a sum. (The Matmul lesson then shows the one-symbol shortcut, `@`.)""",
  "workedExample": {
    "title": "Vectorising the rent predictions",
    "problem": "Turn lesson 0's loop into one line:\n\n```python\nguesses = []\nfor x in X:                      # X has shape (N, 3)\n    guesses.append((w * x).sum() + b)\ny_hat = np.array(guesses)\n```",
    "steps": [
      "Formula: $\\hat y_i = \\sum_j w_j X_{ij} + b$. Two indices: $i$ (apartment) and $j$ (feature).",
      "Give each its axis: `X` already has $i$ on axis 0 and $j$ on axis 1. `w` has shape `(3,)`, which broadcasts along $j$: `X * w` has shape `(N, 3)`, entry `[i, j]` is $w_j X_{ij}$.",
      "The sum over $j$ is a reduction over axis 1: `(X * w).sum(axis=1)`, shape `(N,)`.",
      "Add the bias (broadcast to every apartment): `y_hat = (X * w).sum(axis=1) + b`. For our 5 apartments: `[1250, 2025, 975, 2700, 1600]`."
    ]
  },
  "fadedExample": {
    "title": "One-hot price bands",
    "problem": "Price bands `y` (0 = cheap, 1 = mid, 2 = pricey) have shape `(N,)`. Many models want each band as a row of 0s with a single 1 (called **one-hot**): band 2 out of `K = 3` becomes `[0, 0, 1]`. Build `Y` of shape `(N, K)` with `Y[i, c] = 1` if `y[i] == c`, else 0, without a loop.",
    "steps": [
      step("Formula: $Y_{ic} = 1$ if $y_i = c$, else $0$. Two indices, $i$ and $c$, so we need two axes."),
      blank("Put $i$ on axis 0: `y[:, None]` has shape (for `N = 5`):", "(5,1)", ["(5, 1)"]),
      blank("Put $c$ on axis 1: `np.arange(K)[None, :]` has shape (for `K = 3`):", "(1,3)", ["(1, 3)"]),
      step("`y[:, None] == np.arange(K)` broadcasts to `(N, K)` booleans, `True` exactly where $y_i = c$."),
      step("Convert to numbers with `.astype(float)`. Two lines, no loop."),
    ]
  },
  "practice": [
    M("vz-p3", "To vectorise $D_{ij} = |a_i - b_j|$ for `a` of shape `(4,)` and `b` of shape `(6,)`, you write `np.abs(a[:, None] - b[None, :])`. What is the result's shape?",
      "(4,6)", accepted=["(4, 6)"], hints=["$i$ is axis 0 and $j$ is axis 1."],
      solution="`(4, 1)` against `(1, 6)` broadcasts to `(4, 6)`."),
    M("vz-p5", "The loop `for i in range(N): for j in range(N): S[i, j] = x[i] * x[j]` builds `S`. For `x = np.array([1, 2, 3, 4])`, what is `S[2, 3]`?", "12",
      hints=["$S_{ij} = x_i x_j$, the outer product."], solution="$x_2 x_3 = 3 \\cdot 4 = 12$. The whole matrix is `x[:, None] * x[None, :]` or `np.outer(x, x)`."),
    C("vz-d1",
      "**What it's for:** the worked example, from memory. Write `predict_all_fast(X, w, b)`: one neuron's prediction for every apartment, no loops.",
      """
      import numpy as np

      def predict_all_fast(X, w, b):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      r = predict_all_fast(X, np.array([20, 100, -50]), 200)
      assert r.shape == (5,), f'got shape {r.shape}'
      assert np.allclose(r, [1250, 2025, 975, 2700, 1600])
      _src = predict_all_fast.__code__.co_names
      assert 'range' not in _src, 'no loops'
      """,
      """
      def predict_all_fast(X, w, b):
          return (X * w).sum(axis=1) + b
      """,
      hints=["Multiply every row by `w` at once with broadcasting.", "Then add across each row.", "`(X * w).sum(axis=1) + b`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`: one example per row."),
              ("w", "a 1-D NumPy array of shape `(d,)`: the weights."),
              ("b", "a number: the bias.")],
      returns="a 1-D NumPy array of shape `(N,)`: entry `i` is `(w * X[i]).sum() + b`.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5]])", "predict_all_fast(X, np.array([20, 100, -50]), 200)", "np.array([1250., 2025.])"),
      tools=["`(N, d) * (d,)` broadcasts; `.sum(axis=1)` adds across each row."],
      note="**Walkthrough:** `X * w` is `(N, d)`; summing axis 1 (the features) leaves one number per apartment; `+ b` broadcasts.\n\n**Common mistake:** `.sum()` with no axis adds every apartment together into one number."),
    C("vz-d2",
      "**What it's for:** the standard error measure for predicting numbers, **mean squared error**: square each error, then average. Write `mse(y_hat, y)` without a loop.",
      """
      import numpy as np

      def mse(y_hat, y):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(mse(np.array([1250, 975]), np.array([1200, 1100])), (50**2 + 125**2) / 2)
      assert np.isclose(mse(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])), 0)
      """,
      """
      def mse(y_hat, y):
          return ((y_hat - y) ** 2).mean()
      """,
      hints=["All errors at once: `y_hat - y`.", "`** 2` squares every entry.", "`((y_hat - y) ** 2).mean()`."],
      inputs=[("y_hat", "a 1-D NumPy array of shape `(N,)`: guesses."), ("y", "a 1-D NumPy array of shape `(N,)`: true values.")],
      returns="a number: $\\frac{1}{N}\\sum_i (\\hat y_i - y_i)^2$.",
      example=("", "mse(np.array([1250, 975]), np.array([1200, 1100]))", "9062.5"),
      tools=["`a ** 2` squares every entry. Demo: `np.array([50, -125]) ** 2` is `array([2500, 15625])`."],
      note="**Walkthrough:** errors `[50, -125]`, squared `[2500, 15625]`, averaged `9062.5`. Squaring removes the sign and punishes big misses much more than small ones.\n\n**Common mistake:** `(y_hat - y).mean() ** 2` squares the average error, which lets errors cancel first."),
    C("vz-d3",
      "**What it's for:** a derived feature, computed for all rows at once. Write `rent_per_m2(X, y)`: each apartment's rent divided by its area (column 0).",
      """
      import numpy as np

      def rent_per_m2(X, y):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5]])
      r = rent_per_m2(X, np.array([1200, 1900, 1100]))
      assert r.shape == (3,), f'got shape {r.shape}'
      assert np.allclose(r, [24, 23.75, 31.428571])
      """,
      """
      def rent_per_m2(X, y):
          return y / X[:, 0]
      """,
      hints=["Get all the areas as one array.", "Areas are column 0: `X[:, 0]`.", "Divide entry by entry: `y / X[:, 0]`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, 3)`: area, rooms, km."), ("y", "a 1-D NumPy array of shape `(N,)`: rents.")],
      returns="a 1-D NumPy array of shape `(N,)`: entry `i` is `y[i] / X[i, 0]`.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5]])", "rent_per_m2(X, np.array([1200, 1900]))", "np.array([24., 23.75])"),
      tools=["`/` divides entry by entry, like `+` and `*`."],
      note="**Walkthrough:** both `y` and `X[:, 0]` have shape `(N,)`, so `/` pairs them up apartment by apartment. The small central apartment 2 is the priciest per m².\n\n**Common mistake:** `y / X` broadcasts `(N,)` against `(N, 3)` and fails (or, if `N` were 3, silently divides by the wrong things)."),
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
    C("vz-d4",
      "**What it's for:** an `if` inside a loop becomes `np.where`. Apartments over 5 km from the centre get 10% off. Write `discounted(X, y)` returning every apartment's new rent, no loops.",
      """
      import numpy as np

      def discounted(X, y):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      y = np.array([1200, 1900, 1100, 2300, 1500])
      assert np.allclose(discounted(X, y), [1200, 1900, 1100, 2070, 1500])
      assert np.array_equal(y, [1200, 1900, 1100, 2300, 1500]), 'do not modify y'
      """,
      """
      def discounted(X, y):
          return np.where(X[:, 2] > 5, y * 0.9, y)
      """,
      hints=["The loop would be: if km > 5, rent * 0.9, else rent.", "`np.where(condition, value_if_true, value_if_false)` does that for every entry.", "`np.where(X[:, 2] > 5, y * 0.9, y)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, 3)`: area, rooms, km."), ("y", "a 1-D NumPy array of shape `(N,)`: rents.")],
      returns="a new 1-D NumPy array of shape `(N,)`: `0.9 * y[i]` where `X[i, 2] > 5`, otherwise `y[i]`.",
      example=("X = np.array([[50, 2, 3.0],\n              [120, 4, 6.0]])", "discounted(X, np.array([1200, 2300]))", "np.array([1200., 2070.])"),
      tools=["`np.where(cond, a, b)` picks from `a` where `cond` is `True`, else from `b`. Demo: `np.where(np.array([True, False]), 1, 0)` is `array([1, 0])`."],
      note="**Walkthrough:** the condition is one boolean per apartment; `np.where` builds a new array choosing the discounted or the original rent per entry.\n\n**Common mistake:** `y[X[:, 2] > 5] *= 0.9` changes `y` itself (and fails on whole-number arrays)."),
    C("vz-d5",
      "**What it's for:** turning rents into price bands, a common labelling step: below 1300 is band 0, 1300 up to (not including) 2000 is band 1, 2000 and up is band 2. Write `price_band(y)`, no loops.",
      """
      import numpy as np

      def price_band(y):
          pass
      """,
      """
      import numpy as np
      r = price_band(np.array([1200, 1900, 1100, 2300, 1500, 1300, 2000]))
      assert np.array_equal(r, [0, 1, 0, 2, 1, 1, 2]), r
      """,
      """
      def price_band(y):
          return (y >= 1300).astype(int) + (y >= 2000).astype(int)
      """,
      hints=["Count how many thresholds each rent passes.", "A rent of 2300 passes both 1300 and 2000, so its band is 2.", "`(y >= 1300).astype(int) + (y >= 2000).astype(int)` (or nested `np.where`)."],
      inputs=[("y", "a 1-D NumPy array of rents, shape `(N,)`.")],
      returns="an int NumPy array of shape `(N,)`: `0`, `1` or `2` per rent as described.",
      example=("", "price_band(np.array([1200, 1900, 2300]))", "np.array([0, 1, 2])"),
      tools=["`mask.astype(int)` turns `True`/`False` into `1`/`0`."],
      note="**Walkthrough:** each comparison is 1 for rents at or above that threshold; adding them counts thresholds passed, which is exactly the band.\n\n**Common mistake:** `>` instead of `>=` puts a rent of exactly 1300 in band 0."),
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
    C("vz-d6",
      "**What it's for:** a whole hidden layer for all apartments, loop-free: the core of lesson 0's network. Write `hidden_layer(X, W, b)` that computes ReLU(each neuron's weighted sum + bias) for every apartment. Use broadcasting and a sum; don't use `@`, `dot` or loops.",
      """
      import numpy as np

      def hidden_layer(X, W, b):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      W1 = np.array([[20, 100, -50], [0, 0, -100], [10, 0, 0], [0, 50, 0]], float)
      b1 = np.array([200, 300, -600, -100.])
      H = hidden_layer(X, W1, b1)
      assert H.shape == (5, 4), f'got shape {H.shape}'
      assert np.allclose(H[1], [2025, 150, 200, 50])
      assert np.allclose(H[3], [2700, 0, 600, 100])
      _src = hidden_layer.__code__.co_names
      assert not {'dot', 'matmul', 'einsum', 'range'} & set(_src), 'broadcasting only'
      """,
      """
      def hidden_layer(X, W, b):
          Z = (X[:, None, :] * W[None, :, :]).sum(axis=2) + b   # (N, k)
          return np.maximum(Z, 0)
      """,
      hints=["Three indices: apartment $i$, neuron $k$, feature $j$. Put them on axes 0, 1, 2.", "`X[:, None, :]` is `(N, 1, d)` and `W[None, :, :]` is `(1, k, d)`; their product is `(N, k, d)`.", "Sum over the feature axis (2), add `b`, then `np.maximum(..., 0)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`: one apartment per row."),
              ("W", "a 2-D NumPy array of shape `(k, d)`: row `k` holds neuron `k`'s weights."),
              ("b", "a 1-D NumPy array of shape `(k,)`: one bias per neuron.")],
      returns="a 2-D NumPy array of shape `(N, k)`: entry `[i, k]` is ReLU of `(W[k] * X[i]).sum() + b[k]`.",
      example=("X = np.array([[50, 2, 3.0]])\nW = np.array([[20, 100, -50],\n              [10, 0, 0]])\nb = np.array([200, -600])", "hidden_layer(X, W, b)", "np.array([[1250., 0.]])"),
      tools=["`None` in an index inserts a length-1 axis: `X[:, None, :]` turns `(N, d)` into `(N, 1, d)`.",
             "`np.maximum(Z, 0)` is ReLU on every entry."],
      note="**Walkthrough:** the 3-D product holds every weight times every feature for every apartment-neuron pair; summing the feature axis gives every neuron's weighted sum, `(N, k)`; then bias and ReLU.\n\n**Common mistake:** summing the wrong axis. Write the shape `(N, k, d)` down and sum the axis named `d`. The Matmul lesson shows this whole thing is `X @ W.T + b`."),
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
      "**What it's for:** a yes/no model (say, \"is this apartment over 2000?\") outputs a probability `p` for yes; `y` is 1 for yes and 0 for no. This formula, called **binary cross-entropy**, is the error such models minimise: it is small when `p` is near the truth and huge when the model is confidently wrong. You don't need to know why yet; just vectorise it. Write `binary_cross_entropy(p, y)` returning $-\\frac{1}{N}\\sum_i \\big[y_i \\log p_i + (1-y_i)\\log(1-p_i)\\big]$ for 1-D arrays. No loops.",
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
