FILE = "lesson-np-broadcasting"
LESSON = {
  "topicID": "py-np-broadcasting",
  "masteryStreak": 7,
  "resources": [
    R("NumPy user guide: Broadcasting", "https://numpy.org/doc/stable/user/basics.broadcasting.html", "read"),
    R("Python for Data Analysis, appendix A.3: Broadcasting", "https://wesmckinney.com/book/advanced-numpy.html", "read"),
    R("Tensor Puzzles (Sasha Rush)", "https://github.com/srush/Tensor-Puzzles", "practice", "Built entirely on broadcasting."),
  ],
  "intro": r"""### Why you need this

The apartment features live on very different scales: areas run from 35 to 120, rooms from 1 to 4. A network trains badly on numbers like that, so a standard first step is to **centre** each feature: subtract that feature's average from every apartment. That means subtracting 3 numbers (one per column) from a table of 5 rows. And in lesson 0, `+ b1` added 4 biases to every apartment's row. Both are the same trick: **broadcasting**.

### The idea, with small numbers

The column averages of `X` are: area $(50+80+35+120+65)/5 = 70$, rooms $2.4$, km $2.6$. So the averages form a list of 3 numbers, shape `(3,)`.

To centre apartment 0, `[50, 2, 3.0]`, subtract them: `[-20, -0.4, 0.4]`. Do the same for each of the 5 rows. NumPy does all 5 at once when you write `X - [70, 2.4, 2.6]`: it acts as if the 3 averages were copied down 5 times to make a `(5, 3)` table, without actually copying anything.

When does that work? Line the two shapes up **from the right**:

```
X:        (5, 3)
averages:    (3,)    → treated as (1, 3)
result:   (5, 3)
```

On each axis the lengths must be **equal, or one of them must be 1**. A 1 (or a missing axis) stretches to match.

### Naming it

| Term | Say it as | Means | In our example |
|---|---|---|---|
| broadcasting | "broadcasting" | combining arrays of different shapes by stretching length-1 axes | `X - averages` |
| length-1 axis | "a one" in the shape | an axis that can stretch | the 1 in `(1, 3)` |
| `None` in an index | "new axis" | inserts a length-1 axis | `v[:, None]` turns `(5,)` into `(5, 1)` |
| `keepdims=True` | "keep dims" | keeps a reduced axis as length 1 | `X.mean(axis=1, keepdims=True)` is `(5, 1)` |

### In NumPy

```python
mu = X.mean(axis=0)      # average down the rows: one per column, shape (3,)
Xc = X - mu              # (5, 3) - (3,) -> (5, 3): every row centred
Xc[0]                    # [-20. , -0.4,  0.4]
y[:, None] + np.array([0, 50, 100])   # (5, 1) + (3,) -> (5, 3): each rent plus 3 parking fees
```

`X.mean(axis=0)` averages *along axis 0* (down the rows), leaving one number per column; the Reductions lesson goes deeper.

### Where this shows up in a neural network

Every layer adds its bias to every example with broadcasting (`H + b`), and feature scaling before training is broadcasting. When shapes don't line up, NumPy raises an error, or worse, silently builds a much bigger array; the drills train you to check shapes first.""",
  "workedExample": {
    "title": "Centring the apartment table",
    "problem": "`X` is the apartment table, shape `(5, 3)`. Subtract each column's average from that column, and find the centred row for apartment 3, `[120, 4, 6.0]`.",
    "steps": [
      "`mu = X.mean(axis=0)` averages over the 5 rows: `[70, 2.4, 2.6]`, shape `(3,)`.",
      "Align from the right: `(5, 3)` and `(3,)`. The shorter one is treated as `(1, 3)`.",
      "Axis by axis: 5 vs 1, the 1 stretches; 3 vs 3, equal. The result has shape `(5, 3)`.",
      "Apartment 3: `[120 - 70, 4 - 2.4, 6.0 - 2.6]` is `[50, 1.6, 3.4]`: 50 m² bigger, 1.6 rooms more and 3.4 km further out than average."
    ]
  },
  "fadedExample": {
    "title": "Centring the rows instead",
    "problem": "Now `X` has shape `(100, 3)` and you want to subtract each **row's** own average.",
    "steps": [
      blank("`m = X.mean(axis=1)` averages across the 3 columns, one number per row. Its shape is:", "(100,)", ["(100)", "100"]),
      step("`X - m` fails: aligning `(100, 3)` with `(100,)` from the right compares 3 with 100."),
      blank("Fix it by making `m` a column. With `keepdims=True` (or `m[:, None]`), its shape becomes:", "(100,1)", ["(100, 1)"]),
      step("Now `(100, 3)` and `(100, 1)` broadcast to `(100, 3)`, and each row has its own average removed."),
    ]
  },
  "practice": [
    M("bc-p1", "What is the shape of `np.ones((5, 1)) + np.ones((1, 4))`?", "(5,4)", accepted=["(5, 4)"],
      hints=["On each axis, a length of 1 stretches to match the other."],
      solution="$5$ vs $1$ gives $5$; $1$ vs $4$ gives $4$: `(5, 4)`."),
    M("bc-p5", "A batch `H` has shape `(32, 128)` and a bias `b` has shape `(128,)`. What is the shape of `H + b`?", "(32,128)",
      accepted=["(32, 128)"],
      hints=["`b` is treated as shape `(1, 128)`."], solution="`(32, 128)`: the bias is added to every row."),
    M("bc-p3", "Do shapes `(4, 3)` and `(4,)` broadcast? Answer `yes` or `no`.", "no",
      hints=["Align from the **right**, not the left."],
      solution="From the right, 3 is compared with 4: neither is 1, so it's an error. You'd need `(4, 1)`."),
    M("bc-p2", "What is the shape of `np.ones((8, 1, 6)) * np.ones((7, 1))`? Write `error` if they don't broadcast.", "(8,7,6)",
      accepted=["(8, 7, 6)"],
      hints=["Pad the shorter shape on the left: `(7, 1)` becomes `(1, 7, 1)`."],
      solution="`(8,1,6)` with `(1,7,1)`: lengths 8, 7, 6. Result `(8, 7, 6)`."),
    C("bc-d1",
      "**What it's for:** every layer adds one bias per neuron to every example. Write `add_bias(H, b)`.",
      """
      import numpy as np

      def add_bias(H, b):
          pass
      """,
      """
      import numpy as np
      H = np.zeros((5, 4)); b = np.array([200, 300, -600, -100])
      r = add_bias(H, b)
      assert r.shape == (5, 4), f'got shape {r.shape}'
      assert np.allclose(r[3], b)
      assert np.allclose(add_bias(np.ones((2, 2)), np.array([1, 2])), [[2, 3], [2, 3]])
      """,
      """
      def add_bias(H, b):
          return H + b
      """,
      hints=["Line up the shapes `(N, k)` and `(k,)` from the right.", "They're compatible as they are.", "`H + b`."],
      inputs=[("H", "a 2-D NumPy array of shape `(N, k)`: `k` neuron outputs for each of `N` examples."),
              ("b", "a 1-D NumPy array of shape `(k,)`: one bias per neuron.")],
      returns="a NumPy array of shape `(N, k)`: `b` added to every row of `H`.",
      example=("H = np.array([[1, 2],\n              [3, 4]])", "add_bias(H, np.array([10, 20]))", "np.array([[11, 22], [13, 24]])"),
      tools=["`(N, k) + (k,)` broadcasts: the `(k,)` row is added to each of the `N` rows."],
      note="**Walkthrough:** `(N, k)` vs `(k,)` from the right: `k` matches `k`, and the missing axis stretches over the `N` rows.\n\n**Common mistake:** writing a loop over rows. It gives the same answer, much more slowly."),
    C("bc-d2",
      "**What it's for:** converting units feature by feature, e.g. m² to ft² for area while leaving rooms and km alone. Write `scale_columns(X, s)` that multiplies column `j` of `X` by `s[j]`.",
      """
      import numpy as np

      def scale_columns(X, s):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5]])
      r = scale_columns(X, np.array([10.764, 1, 0.621]))
      assert r.shape == (2, 3)
      assert np.allclose(r, [[538.2, 2, 1.863], [861.12, 3, 0.9315]])
      """,
      """
      def scale_columns(X, s):
          return X * s
      """,
      hints=["`s` has one entry per column.", "Shapes `(N, d)` and `(d,)` broadcast.", "`X * s`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`."),
              ("s", "a 1-D NumPy array of shape `(d,)`: one factor per column.")],
      returns="a NumPy array of shape `(N, d)` with entry `[i, j]` equal to `X[i, j] * s[j]`.",
      example=("X = np.array([[50, 2, 3.0]])", "scale_columns(X, np.array([2, 1, 10]))", "np.array([[100., 2., 30.]])"),
      tools=["`*` multiplies entry by entry, broadcasting like `+`."],
      note="**Walkthrough:** the `(d,)` row of factors stretches down all `N` rows, so each column gets its own factor.\n\n**Common mistake:** expecting `X * s` to be a matrix product; `*` is always entry by entry (the matrix product is `@`, in the Matmul lesson)."),
    C("bc-d3",
      "**What it's for:** seeing every combination at once. Each apartment can add one of several parking options. Write `rent_options(y, fees)` that returns a table of every rent plus every fee.",
      """
      import numpy as np

      def rent_options(y, fees):
          pass
      """,
      """
      import numpy as np
      r = rent_options(np.array([1200, 1900, 1100]), np.array([0, 50, 100]))
      assert r.shape == (3, 3), f'got shape {r.shape}'
      assert np.array_equal(r[1], [1900, 1950, 2000])
      assert rent_options(np.ones(5), np.ones(2)).shape == (5, 2)
      """,
      """
      def rent_options(y, fees):
          return y[:, None] + fees[None, :]
      """,
      hints=["You want shape `(N, m)`: rents down the rows, fees across the columns.", "Make `y` a column `(N, 1)` and `fees` a row `(1, m)`.", "`y[:, None] + fees[None, :]` (the `[None, :]` is optional)."],
      inputs=[("y", "a 1-D NumPy array of shape `(N,)`: the rents."),
              ("fees", "a 1-D NumPy array of shape `(m,)`: the parking fees.")],
      returns="a 2-D NumPy array of shape `(N, m)`: entry `[i, j]` is `y[i] + fees[j]`.",
      example=("", "rent_options(np.array([1200, 1900]), np.array([0, 50, 100]))", "np.array([[1200, 1250, 1300], [1900, 1950, 2000]])"),
      tools=["`y[:, None]` turns shape `(N,)` into a column `(N, 1)`. Demo: `np.array([1, 2])[:, None]` is `array([[1], [2]])`."],
      note="**Walkthrough:** `(N, 1) + (m,)`: from the right, `m` vs 1 stretches the column across, and `N` vs a missing axis stretches the row down, giving `(N, m)`.\n\n**Common mistake:** `y + fees` only works if `N == m`, and then it adds them pairwise into shape `(N,)`, not the full table."),
    C("bc-d4",
      "**What it's for:** centring, the worked example as a function, used before training almost every model. Write `center_columns(X)` that subtracts each column's average from that column.",
      """
      import numpy as np

      def center_columns(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      Z = center_columns(X)
      assert Z.shape == (5, 3), Z.shape
      assert np.allclose(Z[3], [50, 1.6, 3.4])
      assert np.allclose(Z.mean(axis=0), 0)
      """,
      """
      def center_columns(X):
          return X - X.mean(axis=0)
      """,
      hints=["First get one average per column.", "`X.mean(axis=0)` has shape `(d,)`.", "Subtract it: `X - X.mean(axis=0)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`.")],
      returns="a NumPy array of shape `(N, d)` whose columns each average to 0.",
      example=("X = np.array([[1., 10.],\n              [3., 30.]])", "center_columns(X)", "np.array([[-1., -10.], [1., 10.]])"),
      tools=["`X.mean(axis=0)` averages down the rows, one number per column. Demo: `np.array([[1, 10], [3, 30]]).mean(axis=0)` is `array([2., 20.])`."],
      note="**Walkthrough:** `(N, d) - (d,)` broadcasts the averages down every row.\n\n**Common mistake:** `X - X.mean()` (no axis) subtracts one overall average from everything, mixing areas with rooms."),
    C("bc-d5",
      "**What it's for:** **standardising**, the full version of feature scaling: centre each feature, then divide by its spread (standard deviation), so every feature ends up with average 0 and spread 1. Write `standardize(X)`.",
      """
      import numpy as np

      def standardize(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      Z = standardize(X)
      assert Z.shape == (5, 3), Z.shape
      assert np.allclose(Z.mean(axis=0), 0)
      assert np.allclose(Z.std(axis=0), 1)
      assert np.allclose(standardize(np.array([[0., 1.], [2., 5.]])), [[-1, -1], [1, 1]])
      """,
      """
      def standardize(X):
          return (X - X.mean(axis=0)) / X.std(axis=0)
      """,
      hints=["Two steps, both per column: subtract the average, divide by the spread.", "`X.std(axis=0)` has shape `(d,)`, like the average.", "`(X - X.mean(axis=0)) / X.std(axis=0)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`. No column is constant.")],
      returns="a NumPy array of shape `(N, d)`: entry `[i, j]` is `(X[i, j] - mean of column j) / (std of column j)`.",
      example=("X = np.array([[0., 1.],\n              [2., 5.]])", "standardize(X)", "np.array([[-1., -1.], [1., 1.]])"),
      tools=["`X.std(axis=0)` is each column's standard deviation, a measure of spread (how far values typically sit from the average). Demo: `np.array([0., 2.]).std()` is `1.0`."],
      note="**Walkthrough:** both the average and the spread have shape `(d,)` and broadcast down the rows. After this, an area difference of 1 means as much as a rooms difference of 1.\n\n**Common mistake:** forgetting the brackets: `X - X.mean(axis=0) / X.std(axis=0)` divides only the average."),
    C("bc-d6",
      "**What it's for:** a first real prediction method, **nearest neighbour**: guess a new apartment's rent as the rent of the most similar known apartment. Write `nearest_rent(X, y, x)`, measuring similarity by squared distance between feature rows.",
      """
      import numpy as np

      def nearest_rent(X, y, x):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      y = np.array([1200, 1900, 1100, 2300, 1500])
      assert nearest_rent(X, y, np.array([70, 3, 2.0])) == 1500
      assert nearest_rent(X, y, np.array([110, 4, 5.0])) == 2300
      assert nearest_rent(X, y, np.array([36, 1, 1.0])) == 1100
      """,
      """
      def nearest_rent(X, y, x):
          d = ((X - x) ** 2).sum(axis=1)   # (N,): squared distance to each apartment
          return y[d.argmin()]
      """,
      hints=["`X - x` subtracts the new apartment from every row: shape `(N, d)`.", "Square, then add across each row: `.sum(axis=1)` gives one distance per apartment.", "`d.argmin()` is the position of the smallest distance; use it to index `y`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`: the known apartments."),
              ("y", "a 1-D NumPy array of shape `(N,)`: their rents."),
              ("x", "a 1-D NumPy array of shape `(d,)`: the new apartment.")],
      returns="a number: `y[i]` for the row `i` of `X` with the smallest squared distance $\\sum_j (X_{ij} - x_j)^2$ to `x`.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5]])\ny = np.array([1200, 1900])", "nearest_rent(X, y, np.array([75, 3, 1.0]))", "1900"),
      tools=["`a.sum(axis=1)` adds across each row, giving one number per row.",
             "`a.argmin()` is the position of the smallest entry. Demo: `np.array([5, 2, 9]).argmin()` is `1`."],
      note="**Walkthrough:** `(N, d) - (d,)` broadcasts the new apartment against every row; squaring and summing across each row gives `N` distances; `argmin` picks the closest.\n\n**Common mistake:** summing with `axis=0` gives one number per *feature*. Also note area dominates the distance here; standardising first (previous drill) fixes that."),
    C("bc-p4",
      r"**What it's for:** nearest neighbour for many new apartments at once, all distances in one array. Write `pairwise_sq_dists(X, Y)` that returns the squared distance between every row of `X` and every row of `Y`. Use broadcasting, no loops.",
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
             "`A.sum(axis=-1)` adds along the last axis, which then disappears."],
      note="**Walkthrough:** `(n, 1, d) - (1, m, d)` broadcasts to `(n, m, d)`: every row of `X` against every row of `Y`. Squaring and summing the last axis leaves `(n, m)`.\n\n**Common mistake:** `X - Y` only works when `n == m`, and then pairs row `i` with row `i` only."),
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
