FILE = "lesson-np-reductions"
LESSON = {
  "topicID": "py-np-reductions",
  "masteryStreak": 8,
  "resources": [
    R("Python for Data Analysis, ch. 4.4: Mathematical and statistical methods",
      "https://wesmckinney.com/book/numpy-basics.html", "read"),
    R("CS231n Python/NumPy tutorial: Array math", "https://cs231n.github.io/python-numpy-tutorial/", "read"),
    R("Andrew Ng, Machine Learning Specialization, course 1 week 1: cost function", "https://www.coursera.org/learn/supervised-machine-learning-regression-and-classification", "watch",
      "Go deeper: an average error over all examples, as Ng introduces it (free to audit)."),
    R("100 NumPy exercises (MIT licence)", "https://github.com/rougier/numpy-100", "practice",
      "Try the ones that use sum, mean, argmax."),
  ],
  "intro": r"""### Why you need this

Most questions about a dataset boil many numbers down to one: what's the average rent? Which apartment is cheapest? What's the average area, rooms and distance (the numbers you subtracted when centring)? How far off is a model, on average? Each of these is a **reduction**: it collapses a whole axis of an array into a single value per remaining position.

### The idea, with small numbers

Take the first two apartments only:

| | area | rooms | km |
|---|---|---|---|
| apartment 0 | 50 | 2 | 3.0 |
| apartment 1 | 80 | 3 | 1.5 |

You can add this table up in two directions:

- **Down the rows**, one total per column: `[130, 5, 4.5]`. The apartment axis (axis 0) has disappeared; 3 numbers are left.
- **Across each row**, one total per apartment: `[55, 84.5]`. The feature axis (axis 1) has disappeared; 2 numbers are left. (Adding areas to rooms makes no sense here, but for images or scores it often does.)

So the one rule is: **`axis=k` names the axis that disappears.**

### Naming it

| Term | Say it as | Means | In our example (2 apartments) |
|---|---|---|---|
| reduction | "reduction" | collapses an axis: `sum`, `mean`, `max`, `min`, `std`, `argmax`, `any`, `all` | `X.sum(axis=0)` |
| `axis=k` | "along axis k" | the axis that disappears | `axis=0` removes apartments |
| `argmax`, `argmin` | "arg max" | the **position** of the largest / smallest value, not the value | `y.argmin()` is the cheapest apartment's row |
| `keepdims=True` | "keep dims" | the reduced axis stays, with length 1 | `X.sum(axis=1, keepdims=True)` is `(2, 1)` |
| `std` | "standard deviation" | how spread out the values are | |

### In NumPy

```python
X.sum(axis=0)     # (5, 3) -> (3,): totals per feature
X.mean(axis=0)    # (3,): average area, rooms, km = [70, 2.4, 2.6]
X.max(axis=1)     # (5,): the largest number in each row
y.mean()          # no axis: everything -> one number, 1600.0
y.argmin()        # 2: apartment 2 is the cheapest (1100)
(X[:, 2] > 5).any()   # True: at least one apartment is over 5 km out
```

On a 3-D batch of digit images, shape `(B, H, W)`, `axis=0` removes the batch and gives the average image, shape `(H, W)`. A tuple removes several axes: `axis=(1, 2)` gives one number per image. `axis=-1` always means the last axis.

### Where this shows up in a neural network

A model's error over a batch is a mean (a reduction). Picking the network's answer among several options is an `argmax`. Normalising scores so each row adds up to 1 is a sum with `keepdims=True`, broadcast back.""",
  "workedExample": {
    "title": "Accuracy from scores",
    "problem": "A model sorts apartments into price bands (0 = cheap, 1 = mid, 2 = pricey). For 64 apartments it outputs `scores`, shape `(64, 3)`: a score per band, higher means more likely. The true bands are `y`, shape `(64,)`. Compute the fraction of apartments it gets right, in one line.",
    "steps": [
      "The model's pick for each apartment is the band with the highest score, so reduce over the band axis: `pred = scores.argmax(axis=1)`, shape `(64,)`.",
      "Compare with the truth entry by entry: `pred == y` is an array of 64 booleans.",
      "The mean of booleans is the fraction of `True`s, because `True` counts as 1.",
      "So `acc = (scores.argmax(axis=1) == y).mean()`. If it is `0.75`, the model got 48 of the 64 right."
    ]
  },
  "fadedExample": {
    "title": "Turning counts into proportions",
    "problem": "`C` has shape `(3, 3)`: `C[i, j]` counts the apartments in district `i` that fall in price band `j`. Turn each row into proportions that add up to 1 (the share of each band within a district).",
    "steps": [
      step("Each district needs its own total, so we sum across the columns, which is axis 1."),
      blank("`C.sum(axis=1)` has shape:", "(3,)", ["(3)", "3"]),
      blank("`C.sum(axis=1, keepdims=True)` has shape:", "(3,1)", ["(3, 1)"]),
      step("`(3, 3) / (3, 1)` broadcasts the right way: each row is divided by its own total."),
      blank("Without `keepdims`, `C / C.sum(axis=1)` runs without error, but it divides column `j` by which row's total? Answer with the letter: `i` or `j`.", "j"),
      step("A square table hides this bug, which is why you reach for `keepdims=True` by default. In stage 7 you'll build the same kind of table for which letter follows which."),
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
    C("rd-d1",
      "**What it's for:** the per-feature averages you need for centring. Write `column_means(X)`.",
      """
      import numpy as np

      def column_means(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      r = column_means(X)
      assert r.shape == (3,), f'got shape {r.shape}'
      assert np.allclose(r, [70, 2.4, 2.6])
      """,
      """
      def column_means(X):
          return X.mean(axis=0)
      """,
      hints=["Which axis should disappear: apartments or features?", "Apartments run along axis 0.", "`X.mean(axis=0)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`.")],
      returns="a 1-D NumPy array of shape `(d,)`: the average of each column.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5]])", "column_means(X)", "np.array([65., 2.5, 2.25])"),
      tools=["`X.mean(axis=0)` averages down the rows. Demo: `np.array([[1, 2], [3, 4]]).mean(axis=0)` is `array([2., 3.])`."],
      note="**Walkthrough:** `axis=0` is the apartment axis; it disappears, leaving one average per feature.\n\n**Common mistake:** `axis=1` averages each apartment's area, rooms and km together, which mixes units."),
    C("rd-d2",
      "**What it's for:** one total per example, e.g. the total ink in each digit image row, or the total monthly cost of each apartment's bills. Write `row_totals(A)`.",
      """
      import numpy as np

      def row_totals(A):
          pass
      """,
      """
      import numpy as np
      A = np.array([[1200, 80, 40], [1900, 95, 60]])
      r = row_totals(A)
      assert r.shape == (2,), f'got shape {r.shape}'
      assert np.allclose(r, [1320, 2055])
      """,
      """
      def row_totals(A):
          return A.sum(axis=1)
      """,
      hints=["This time the columns should disappear.", "Columns run along axis 1.", "`A.sum(axis=1)`."],
      inputs=[("A", "a 2-D NumPy array of shape `(N, k)`, e.g. rent, heating and water for each of `N` apartments.")],
      returns="a 1-D NumPy array of shape `(N,)`: the sum of each row.",
      example=("A = np.array([[1200, 80, 40],\n              [1900, 95, 60]])   # rent, heating, water", "row_totals(A)", "np.array([1320, 2055])"),
      tools=["`A.sum(axis=1)` adds across each row."],
      note="**Walkthrough:** `axis=1` collapses the columns, so each row becomes one total.\n\n**Common mistake:** `A.sum()` with no axis adds everything into a single number."),
    C("rd-d3",
      "**What it's for:** finding *which* example is extreme, not just the extreme value. Write `cheapest(y)` that returns the **row number** of the cheapest apartment.",
      """
      import numpy as np

      def cheapest(y):
          pass
      """,
      """
      import numpy as np
      assert cheapest(np.array([1200, 1900, 1100, 2300, 1500])) == 2
      assert cheapest(np.array([5.0, 1.0])) == 1
      """,
      """
      def cheapest(y):
          return y.argmin()
      """,
      hints=["`y.min()` gives the lowest rent, but you want its position.", "There's an `arg` version of `min`.", "`y.argmin()`."],
      inputs=[("y", "a 1-D NumPy array of rents, shape `(N,)`.")],
      returns="a whole number: the position of the smallest entry of `y` (the first one, if there is a tie).",
      example=("", "cheapest(np.array([1200, 1900, 1100]))", "2"),
      tools=["`a.argmin()` is the position of the smallest entry. Demo: `np.array([7, 3, 9]).argmin()` is `1`."],
      note="**Walkthrough:** `argmin` answers \"where?\", `min` answers \"how much?\".\n\n**Common mistake:** returning `y.min()`, which is `1100`, a rent, not a row number."),
    C("rd-d4",
      "**What it's for:** a quick data check: is anything out of range? Write `any_far(X, max_km)` that says whether **any** apartment is more than `max_km` from the centre.",
      """
      import numpy as np

      def any_far(X, max_km):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      assert any_far(X, 5) == True
      assert any_far(X, 6) == False
      """,
      """
      def any_far(X, max_km):
          return (X[:, 2] > max_km).any()
      """,
      hints=["Build a mask over the distance column (column 2).", "Reduce the mask to one answer.", "`(X[:, 2] > max_km).any()`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, 3)`: area, rooms, km for each apartment."),
              ("max_km", "a number.")],
      returns="`True` if at least one apartment has `X[i, 2] > max_km`, else `False`.",
      example=("X = np.array([[50, 2, 3.0],\n              [120, 4, 6.0]])", "any_far(X, 5)", "True"),
      tools=["`mask.any()` is `True` if any entry is `True`; `mask.all()` if every entry is. Demo: `np.array([False, True]).any()` is `True`."],
      note="**Walkthrough:** the comparison gives one boolean per apartment; `.any()` reduces them to one.\n\n**Common mistake:** `X[:, 2].max() > max_km` also works, but `any` states the question directly and works for any condition."),
    C("rd-d5",
      "**What it's for:** how big the spread of each feature is, the quick check before scaling. Write `feature_ranges(X)`: for each column, largest minus smallest.",
      """
      import numpy as np

      def feature_ranges(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      r = feature_ranges(X)
      assert r.shape == (3,), f'got shape {r.shape}'
      assert np.allclose(r, [85, 3, 5.5])
      """,
      """
      def feature_ranges(X):
          return X.max(axis=0) - X.min(axis=0)
      """,
      hints=["Two reductions down the rows, then subtract.", "Both `X.max(axis=0)` and `X.min(axis=0)` have shape `(d,)`.", "`X.max(axis=0) - X.min(axis=0)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`.")],
      returns="a 1-D NumPy array of shape `(d,)`: entry `j` is the largest minus the smallest value in column `j`.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5]])", "feature_ranges(X)", "np.array([30., 1., 1.5])"),
      tools=["`X.max(axis=0)` and `X.min(axis=0)` give the per-column largest and smallest values."],
      note="**Walkthrough:** two reductions with the same shape `(d,)`, subtracted entry by entry. Areas span 85 but rooms only 3: that's why scaling matters.\n\n**Common mistake:** `X.max() - X.min()` (no axis) mixes all features into one number."),
    C("rd-d6",
      "**What it's for:** a model's average error, in rent units. Write `mean_abs_error(y_hat, y)`: the average of how far each guess is from the truth, ignoring the sign.",
      """
      import numpy as np

      def mean_abs_error(y_hat, y):
          pass
      """,
      """
      import numpy as np
      y_hat = np.array([1250, 2025, 975, 2700, 1600]); y = np.array([1200, 1900, 1100, 2300, 1500])
      assert np.isclose(mean_abs_error(y_hat, y), 160)
      assert np.isclose(mean_abs_error(np.array([1.0, 3.0]), np.array([2.0, 2.0])), 1)
      """,
      """
      def mean_abs_error(y_hat, y):
          return np.abs(y_hat - y).mean()
      """,
      hints=["Errors first: `y_hat - y`, one per apartment.", "Drop the sign with `np.abs`, so +50 and -50 don't cancel.", "Then average: `np.abs(y_hat - y).mean()`."],
      inputs=[("y_hat", "a 1-D NumPy array of shape `(N,)`: the model's guesses."),
              ("y", "a 1-D NumPy array of shape `(N,)`: the true values.")],
      returns="a number: $\\frac{1}{N} \\sum_i |\\hat y_i - y_i|$, the average distance between guess and truth.",
      example=("y_hat = np.array([1250, 975])\ny = np.array([1200, 1100])", "mean_abs_error(y_hat, y)", "87.5"),
      tools=["`np.abs(a)` makes every entry positive. Demo: `np.abs(np.array([50, -125]))` is `array([50, 125])`.",
             "$|z|$ means the absolute value of $z$: $z$ without its sign."],
      note="**Walkthrough:** for lesson 0's neuron the errors are `[50, 125, -125, 400, 100]`; their sizes average to 160: the neuron is off by 160 on average.\n\n**Common mistake:** `(y_hat - y).mean()` lets positive and negative errors cancel (here it gives 90, which hides how wrong the model is)."),
    C("rd-d7",
      "**What it's for:** the worked example as a function: how often a model picks the right option. Write `accuracy(scores, y)`.",
      """
      import numpy as np

      def accuracy(scores, y):
          pass
      """,
      """
      import numpy as np
      s = np.array([[0.1, 2.0, 0.3], [3.0, 0.0, 1.0], [0.0, 0.5, 0.4], [1.0, 1.5, 2.0]])
      assert np.isclose(accuracy(s, np.array([1, 0, 2, 2])), 0.75)
      assert np.isclose(accuracy(s, np.array([1, 0, 1, 2])), 1.0)
      """,
      """
      def accuracy(scores, y):
          return (scores.argmax(axis=1) == y).mean()
      """,
      hints=["The model's pick for each row is the column with the highest score.", "`scores.argmax(axis=1)` gives one pick per row; compare it with `y`.", "The mean of the booleans is the fraction right."],
      inputs=[("scores", "a 2-D NumPy array of shape `(N, K)`: a score for each of `K` options (e.g. price bands) for each of `N` examples; higher means more likely."),
              ("y", "a 1-D NumPy array of shape `(N,)`: the true option for each example, a whole number from `0` to `K - 1`.")],
      returns="a number from 0 to 1: the fraction of rows whose highest-scoring column equals `y`.",
      example=("scores = np.array([[0.1, 2.0, 0.3],\n                   [3.0, 0.0, 1.0]])", "accuracy(scores, np.array([1, 2]))", "0.5"),
      tools=["`a.argmax(axis=1)` gives the position of the largest entry in each row."],
      note="**Walkthrough:** `argmax(axis=1)` turns each row of scores into a pick; `==` gives booleans; `.mean()` counts the fraction of `True`.\n\n**Common mistake:** `scores.max(axis=1)` gives the highest *score*, not *which* option it belongs to."),
    C("rd-p5",
      "**What it's for:** the feature scaling from the Broadcasting lesson again, now that you know reductions (repetition makes it stick). Write `standardize(X)` that rescales each **column** of `X` to have mean 0 and standard deviation 1.",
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
      "**What it's for:** the faded example as a function: counts into proportions. Write `row_normalize(C)` that divides each row of a 2-D array by its row sum, so every row sums to 1. It must work for non-square arrays too.",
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
    E("rd-p7", "A batch of digit images `D` has shape `(B, H, W)`: `B` images, each `H` by `W` pixels. Explain what `D.mean(axis=0)` computes, what shape it has, and one thing you could use it for.",
      ["axis=0 is the batch axis, which disappears",
       "The result has shape (H, W): one image",
       "Each pixel is the average of that pixel over all B images: the average digit",
       "Use, e.g. to see what a typical digit looks like, or to centre images by subtracting it"],
      hints=["Name each axis first: batch, height, width."]),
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
      "Write `top_class_counts(scores, k)` that counts how many samples are predicted as each class. A sample's predicted class is the column holding its highest score.",
      """
      import numpy as np

      def top_class_counts(scores, k):
          pass
      """,
      """
      import numpy as np
      L = np.array([[0, 5, 1], [9, 0, 0], [1, 2, 3], [0, 7, 1]])
      out = top_class_counts(L, 3)
      assert list(out) == [1, 2, 1], out
      """,
      """
      def top_class_counts(scores, k):
          pred = scores.argmax(axis=1)
          return np.bincount(pred, minlength=k)
      """,
      hints=["First get predictions with argmax over the class axis.",
             "`np.bincount` counts integers; or compare with `np.arange(k)[:, None]` and sum."],
      inputs=[('scores', 'a NumPy array of shape `(N, k)`: one row of `k` class scores for each of `N` samples.'),
              ('k', 'a Python `int`, the number of classes.')],
      returns='an int NumPy array of shape `(k,)`. Entry `c` is how many rows have their highest score in column `c`.',
      example=('scores = np.array([[0, 5, 1],\n                   [9, 0, 0],\n                   [1, 2, 3],\n                   [0, 7, 1]])', 'top_class_counts(scores, 3)', 'np.array([1, 2, 1])'),
      tools=['`np.bincount(a, minlength=k)` counts how many times each integer `0, 1, ..., k-1` appears in an int array `a`. Demo: `np.bincount(np.array([1, 0, 1]), minlength=3)` is `array([1, 2, 0])`.'],
      note="**Walkthrough:** `argmax(axis=1)` turns each row into a pick; `bincount` tallies the picks per option.\n\n**Common mistake:** without `minlength=k`, an option nobody picked at the end is missing from the result."),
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
