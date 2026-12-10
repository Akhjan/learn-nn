FILE = "lesson-np-indexing"
LESSON = {
  "topicID": "py-np-indexing",
  "masteryStreak": 8,
  "resources": [
    R("Python for Data Analysis, ch. 4.1: Basic indexing and slicing, Boolean indexing, Fancy indexing",
      "https://wesmckinney.com/book/numpy-basics.html", "read"),
    R("NumPy user guide: Indexing on ndarrays", "https://numpy.org/doc/stable/user/basics.indexing.html", "read",
      "The reference for views vs copies."),
    R("Andrew Ng, Neural Networks and Deep Learning, week 2: vectorization and Python/NumPy", "https://www.coursera.org/learn/neural-networks-deep-learning", "watch",
      "Go deeper (free to audit)."),
    R("100 NumPy exercises (MIT licence), #1 to #30", "https://github.com/rougier/numpy-100", "practice"),
  ],
  "intro": r"""### Why you need this

Real questions about data are questions about *which rows*: show me only the apartments within 2 km of the centre; give me apartments 0 and 3; take the next 32 examples for training. Indexing is how you ask them, without writing a loop.

### The idea, with small numbers

Same apartment table `X`, shape `(5, 3)` (area, rooms, km), and rents `y = [1200, 1900, 1100, 2300, 1500]`. There are four ways to pick things out:

- **By position:** `X[1, 2]` is apartment 1's distance, `1.5`.
- **By range (a slice):** `X[1:3]` is apartments 1 and 2.
- **By a condition (a mask):** the distances are `[3.0, 1.5, 0.5, 6.0, 2.0]`. Asking "is it under 2 km?" gives `[False, True, True, False, False]`. Using that as an index keeps only the `True` positions: `y[X[:, 2] < 2]` is `[1900, 1100]`.
- **By a list of positions:** `X[[0, 3]]` is apartments 0 and 3, in that order. Positions can repeat: `y[[0, 0]]` is `[1200, 1200]`.

### Naming it

| Term | Say it as | Means | In our example |
|---|---|---|---|
| boolean | "boolean" | a `True`/`False` value; in sums `True` counts as 1 | `(X[:, 2] < 2).sum()` is `2` |
| mask | "mask" | an array of booleans used as an index | `X[:, 2] < 2` |
| fancy index | "fancy index" | an array of positions used as an index | `[0, 3]` in `X[[0, 3]]` |
| view | "view" | a window onto the same memory: changing it changes the original | `X[1:3]` |
| copy | "copy" | separate memory: changing it leaves the original alone | `X[[0, 3]]`, `X[mask]` |

### In NumPy

```python
near = X[:, 2] < 2      # mask, shape (5,): [False, True, True, False, False]
X[near]                 # the near apartments, shape (2, 3), a copy
y[near].mean()          # their average rent: 1500.0
X[[0, 3]]               # rows 0 and 3, shape (2, 3), a copy
batch = X[0:2]          # first 2 rows, shape (2, 3), a VIEW
batch[0, 0] = 999       # ...so this changes X[0, 0] too!
```

Two rules: **an integer index removes its axis, a slice keeps it** (`X[0]` is `(3,)`, `X[0:1]` is `(1, 3)`); and **slices are views, masks and lists are copies**. One exception: *assigning* through a mask, `X[X < 0] = 0`, writes into the original.

### Where this shows up in a neural network

Training takes the data in batches with slices (`X[i:i+32]`). Masks filter and clip (ReLU in place is `h[h < 0] = 0`). And when a network picks one answer out of several, its loss reads off each example's score for the true answer with a pair of index lists, which you'll build in the drills.

### Cheat sheet

| You write | Name | Result |
|---|---|---|
| `a[2, 1]` | integer index | one element, removes that axis |
| `a[1:3, :]` | slice | a **view** (shares memory) |
| `a[::2]`, `a[-3:]` | step, from the end | every 2nd element; the last 3 |
| `a[a > 0]` | boolean mask | a **copy**, always 1-D for a 1-D mask on all axes |
| `a[[0, 2]]` | fancy index | a **copy**, can repeat |
| `a[rows, cols]` | two fancy indices | pairs them up: `a[rows[0], cols[0]], ...` |""",
  "workedExample": {
    "title": "Average rent near the centre",
    "problem": "With the apartment table `X` (shape `(5, 3)`, column 2 = km to centre) and rents `y` (shape `(5,)`), find the average rent of apartments under 2 km from the centre, without a loop.",
    "steps": [
      "Take the distance column: `X[:, 2]` is `[3.0, 1.5, 0.5, 6.0, 2.0]`, shape `(5,)`.",
      "Compare with 2: `near = X[:, 2] < 2` is `[False, True, True, False, False]`, shape `(5,)`. Apartment 4 is exactly 2 km, and $2 < 2$ is false.",
      "Index the rents with the mask: `y[near]` keeps positions 1 and 2, giving `[1900, 1100]`, shape `(2,)`.",
      "Average: `y[near].mean()` is $(1900 + 1100)/2 = 1500$. And `near.sum()` is `2`, the number of near apartments, because `True` counts as 1."
    ]
  },
  "fadedExample": {
    "title": "ReLU in place, and counting",
    "problem": "`H` has shape `(100, 3)`: a layer's outputs for 100 examples. Set every negative entry to 0 without a loop (ReLU, as in lesson 0), and count how many rows had at least one negative.",
    "steps": [
      blank("`mask = H < 0` compares every entry. Its shape is:", "(100,3)", ["(100, 3)"]),
      step("Assigning through a mask writes into the original array: `H[mask] = 0`."),
      blank("Before that assignment, `mask.any(axis=1)` gives one `True`/`False` per row. What is its shape?", "(100,)", ["(100)", "100"]),
      step("Booleans sum as 0/1, so the count is `mask.any(axis=1).sum()`. Compute it before you overwrite `H`."),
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
    C("ix-d1",
      "**What it's for:** training goes through the data a few rows at a time. Write `get_batch(X, i, size)` that returns `size` rows of `X` starting at row `i`.",
      """
      import numpy as np

      def get_batch(X, i, size):
          pass
      """,
      """
      import numpy as np
      X = np.arange(20).reshape(10, 2)
      b = get_batch(X, 2, 3)
      assert b.shape == (3, 2), f'got shape {b.shape}'
      assert np.array_equal(b, [[4, 5], [6, 7], [8, 9]])
      assert get_batch(X, 9, 1).shape == (1, 2)
      """,
      """
      def get_batch(X, i, size):
          return X[i:i + size]
      """,
      hints=["A slice `start:stop` stops *before* `stop`.", "Which row is one past the last one you want?", "`X[i:i + size]`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`."),
              ("i", "a whole number: the first row of the batch."),
              ("size", "a whole number: how many rows to take. `i + size` is at most `N`.")],
      returns="a 2-D NumPy array of shape `(size, d)`: rows `i` to `i + size - 1`.",
      example=("X = np.arange(10).reshape(5, 2)", "get_batch(X, 1, 2)", "np.array([[2, 3], [4, 5]])"),
      tools=["`X[a:b]` is rows `a` to `b - 1`. Demo: `np.arange(6)[2:4]` is `array([2, 3])`."],
      note="**Walkthrough:** the batch starts at `i` and the stop, `i + size`, is not included, so you get exactly `size` rows.\n\n**Common mistake:** `X[i:size]` treats `size` as the stop position; it only works when `i = 0`."),
    C("ix-d2",
      "**What it's for:** looking up a chosen set of examples, e.g. ones you want to inspect. Write `pick_rows(X, idx)` that returns the rows of `X` listed in `idx`, in that order.",
      """
      import numpy as np

      def pick_rows(X, idx):
          pass
      """,
      """
      import numpy as np
      X = np.arange(15).reshape(5, 3)
      r = pick_rows(X, np.array([4, 0]))
      assert r.shape == (2, 3), f'got shape {r.shape}'
      assert np.array_equal(r, [[12, 13, 14], [0, 1, 2]])
      assert pick_rows(X, np.array([1, 1, 1])).shape == (3, 3)
      """,
      """
      def pick_rows(X, idx):
          return X[idx]
      """,
      hints=["An array of positions can be used as an index.", "It works on the first axis, the rows.", "`X[idx]`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`."),
              ("idx", "a 1-D NumPy array of `m` row positions (whole numbers from `0` to `N - 1`, repeats allowed).")],
      returns="a 2-D NumPy array of shape `(m, d)`: row `j` is `X[idx[j]]`.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5],\n              [35, 1, 0.5]])", "pick_rows(X, np.array([2, 0]))", "np.array([[35., 1., 0.5], [50., 2., 3.]])"),
      tools=["Indexing with a list or array of positions returns those rows. Demo: `np.array([10, 20, 30])[[2, 0]]` is `array([30, 10])`."],
      note="**Walkthrough:** a fancy index replaces the row axis with the shape of `idx`, so `m` positions give `m` rows.\n\n**Common mistake:** `X[idx[0], idx[1]]` reads one *element* (row `idx[0]`, column `idx[1]`), not two rows."),
    C("ix-d3",
      "**What it's for:** filtering, the most common data question. Write `rows_below(X, col, limit)` that returns the rows whose value in column `col` is below `limit`.",
      """
      import numpy as np

      def rows_below(X, col, limit):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      r = rows_below(X, 2, 2)
      assert r.shape == (2, 3), f'got shape {r.shape}'
      assert np.allclose(r, [[80, 3, 1.5], [35, 1, 0.5]])
      assert rows_below(X, 0, 60).shape == (2, 3)
      """,
      """
      def rows_below(X, col, limit):
          return X[X[:, col] < limit]
      """,
      hints=["First build a mask with one `True`/`False` per row.", "The column is `X[:, col]`; compare it with `limit`.", "Index the rows with the mask: `X[mask]`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`."),
              ("col", "a whole number from `0` to `d - 1`: which column to test."),
              ("limit", "a number.")],
      returns="a 2-D NumPy array of shape `(m, d)`, where `m` is how many rows pass: the rows with `X[i, col] < limit`, in their original order.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5],\n              [35, 1, 0.5]])", "rows_below(X, 2, 2)   # under 2 km", "np.array([[80., 3., 1.5], [35., 1., 0.5]])"),
      tools=["`X[:, col] < limit` gives a boolean array of shape `(N,)`. Demo: `np.array([3.0, 1.5]) < 2` is `array([False, True])`.",
             "A boolean array of shape `(N,)` used as `X[mask]` keeps the rows where it is `True`."],
      note="**Walkthrough:** `X[:, col] < limit` is one boolean per row; `X[...]` with it keeps whole rows, so the result is still 2-D.\n\n**Common mistake:** `X[X < limit]` tests *every* entry and returns a flat 1-D list of numbers, not rows."),
    C("ix-d4",
      "**What it's for:** counting how many examples meet a condition, e.g. how many predictions were too high. Write `count_above(y, limit)`.",
      """
      import numpy as np

      def count_above(y, limit):
          pass
      """,
      """
      import numpy as np
      y = np.array([1200, 1900, 1100, 2300, 1500])
      assert count_above(y, 1500) == 2
      assert count_above(y, 5000) == 0
      assert count_above(np.array([-1.0, 2.0]), 0) == 1
      """,
      """
      def count_above(y, limit):
          return (y > limit).sum()
      """,
      hints=["Make a mask first.", "`True` counts as 1 when you add booleans.", "`(y > limit).sum()`."],
      inputs=[("y", "a 1-D NumPy array of numbers, shape `(N,)`."), ("limit", "a number.")],
      returns="a whole number: how many entries of `y` are strictly greater than `limit`.",
      example=("y = np.array([1200, 1900, 1100, 2300, 1500])", "count_above(y, 1500)", "2"),
      tools=["`.sum()` on a boolean array counts the `True`s. Demo: `np.array([True, False, True]).sum()` is `2`."],
      note="**Walkthrough:** `y > limit` is `[False, True, False, True, False]`, and summing booleans counts the `True`s.\n\n**Common mistake:** `len(y > limit)` is the length of the mask (always `N`), not the count."),
    C("ix-d5",
      "**What it's for:** comparing groups, the worked example as a function. Write `mean_rent_near(X, y, max_km)` that returns the average rent of apartments strictly closer than `max_km` to the centre.",
      """
      import numpy as np

      def mean_rent_near(X, y, max_km):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      y = np.array([1200, 1900, 1100, 2300, 1500])
      assert np.isclose(mean_rent_near(X, y, 2), 1500)
      assert np.isclose(mean_rent_near(X, y, 3), (1900 + 1100 + 1500) / 3)
      assert np.isclose(mean_rent_near(X, y, 100), y.mean())
      """,
      """
      def mean_rent_near(X, y, max_km):
          near = X[:, 2] < max_km
          return y[near].mean()
      """,
      hints=["Build the mask from `X`, then use it on `y`: both have one entry per apartment.", "Distance is column 2.", "`y[X[:, 2] < max_km].mean()`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, 3)`: area, rooms, km to centre for each apartment."),
              ("y", "a 1-D NumPy array of shape `(N,)`: the rents, in the same order."),
              ("max_km", "a number. At least one apartment is closer than this.")],
      returns="a number: the mean of `y[i]` over the apartments with `X[i, 2] < max_km`.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5],\n              [35, 1, 0.5]])\ny = np.array([1200, 1900, 1100])", "mean_rent_near(X, y, 2)", "1500.0"),
      tools=["`a.mean()` averages every entry of `a`. Demo: `np.array([1900, 1100]).mean()` is `1500.0`."],
      note="**Walkthrough:** a mask made from one array can index another array of the same length; row `i` of `X` and entry `i` of `y` are the same apartment.\n\n**Common mistake:** `X[near].mean()` averages the *features* of the near apartments, not their rents."),
    C("ix-d6",
      "**What it's for:** cleaning data without wrecking the original. Write `capped(y, top)` that returns a **new** array where every value above `top` becomes `top`. The input must not change.",
      """
      import numpy as np

      def capped(y, top):
          pass
      """,
      """
      import numpy as np
      y = np.array([1200, 1900, 1100, 2300, 1500])
      r = capped(y, 2000)
      assert np.array_equal(r, [1200, 1900, 1100, 2000, 1500]), r
      assert np.array_equal(y, [1200, 1900, 1100, 2300, 1500]), 'the input was modified'
      """,
      """
      def capped(y, top):
          out = y.copy()
          out[out > top] = top
          return out
      """,
      hints=["Assigning through a mask writes into whatever array you index.", "So make a separate copy first.", "`out = y.copy()`, then `out[out > top] = top`."],
      inputs=[("y", "a 1-D NumPy array of numbers, shape `(N,)`."), ("top", "a number.")],
      returns="a new NumPy array of shape `(N,)`: entry `i` is `min(y[i], top)`. `y` itself is unchanged.",
      example=("y = np.array([1200, 2300])", "capped(y, 2000)", "np.array([1200, 2000])"),
      tools=["`y.copy()` makes an independent copy. Demo: `b = a.copy(); b[0] = 9` leaves `a` alone."],
      note="**Walkthrough:** `y.copy()` gives separate memory, so the masked assignment changes only `out`.\n\n**Common mistake:** `out = y` makes a second *name* for the same array, not a copy, so `y` changes too. The tests check for exactly this."),
    M("ix-p7", "Language models store each word as a row of numbers. `E` has shape `(1000, 64)`: row `t` holds the 64 numbers for word number `t` (this is called an embedding table). `ids` has shape `(8, 16)`: 8 sentences of 16 word numbers each. What is the shape of `E[ids]`?",
      "(8,16,64)", accepted=["(8, 16, 64)"],
      hints=["Fancy indexing on the first axis replaces that axis with the shape of the index array."],
      solution="The axis of length 1000 is replaced by the shape of `ids`, `(8, 16)`, giving `(8, 16, 64)`: 64 numbers for every word of every sentence. This lookup is the first step of every language model."),
    C("ix-p5",
      "**What it's for:** say a model sorts apartments into price bands (0 = cheap, 1 = mid, 2 = pricey). For each apartment it outputs a probability for each band: how likely it thinks that band is (each row adds up to 1). Training needs, for every apartment, the probability given to its **true** band. Write `gather_correct(probs, y)`. No loops.",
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
      inputs=[('probs', "a NumPy array of shape `(N, K)`. Row `i` holds sample `i`'s probabilities for the `K` classes (categories; `K = 3` price bands above). `N` is the number of samples."),
              ('y', 'a NumPy array of `N` integers, shape `(N,)`. `y[i]` is the true class of sample `i`, a number from `0` to `K - 1`.')],
      returns='a NumPy array of shape `(N,)` whose entry `i` is `probs[i, y[i]]`.',
      example=('probs = np.array([[0.1, 0.7, 0.2],\n                  [0.5, 0.3, 0.2]])\ny = np.array([1, 0])', 'gather_correct(probs, y)', 'np.array([0.7, 0.5])'),
      tools=["`N` isn't passed in, so get it from an input: `len(y)` or `probs.shape[0]`.",
             '`np.arange(N)` gives the array `[0, 1, ..., N-1]`.',
             "Two index arrays of the same length are paired up: `a[[0, 1], [2, 0]]` is `[a[0, 2], a[1, 0]]`."],
      note="**Walkthrough:** `np.arange(len(y))` is the row of each sample, `y` is the column of its true class, and indexing with both pairs them: `probs[0, y[0]], probs[1, y[1]], ...`.\n\n**Common mistake:** `probs[:, y]` takes *every* row for every column in `y`, giving an `(N, N)` array instead of `N` numbers."),
    C("ix-p6",
      "**What it's for:** the average apartment in each price band (or the average digit image of each digit) is a quick summary of a dataset and the simplest possible classifier. Write `class_means(X, y, k)` that returns the average data point of each class. You may loop over the `k` classes, but not over the samples.",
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
             '`np.stack(list_of_rows)` (or `np.array(...)`) turns a Python list of equal-length 1-D arrays into a 2-D array, one per row.'],
      note="**Walkthrough:** for each class `c`, the mask `y == c` picks that class's rows of `X`; `.mean(axis=0)` averages them into one row; stacking the `k` rows gives `(k, d)`.\n\n**Common mistake:** `X[y == c].mean()` with no axis averages *every number* into one scalar."),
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
      "**What it's for:** ReLU from lesson 0, done without making a new array. Write `relu_inplace(x)` that sets every negative entry of the array `x` to 0 **in place** (it should modify `x`; returning it is optional).",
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
      example=('x = np.array([[1.0, -2.0],\n              [-0.5, 3.0]])\nrelu_inplace(x)', 'x', 'np.array([[1.0, 0.0], [0.0, 3.0]])', 'x is now'),
      note="**Walkthrough:** `x < 0` is a mask of the negative entries, and assigning `0` through it writes straight into `x`.\n\n**Common mistake:** `x = np.maximum(x, 0)` builds a *new* array and only rebinds the local name, so the caller's array is unchanged."),
    E("ix-r5", "You write `b = X[X > 0]` and then `b[:] = 0`. Explain why `X` is unchanged, and how you would actually zero the positive entries of `X`.",
      ["Boolean mask indexing returns a copy, not a view",
       "So writing into b doesn't touch X",
       "Assigning through the mask, X[X > 0] = 0, writes into X",
       "Contrast with basic slices, which are views"],
      hints=["Which kinds of indexing return views?"]),
    M("ix-r6", "`scores` has shape `(5, 10)`: 5 examples, a score for each of 10 classes. `y` has shape `(5,)`: each example's true class. What is the shape of `scores[np.arange(5), y]`?", "(5,)",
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
