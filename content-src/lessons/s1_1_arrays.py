FILE = "lesson-np-arrays"
LESSON = {
  "topicID": "py-np-arrays",
  "masteryStreak": 8,
  "resources": [
    R("Python for Data Analysis, ch. 4.1: The NumPy ndarray", "https://wesmckinney.com/book/numpy-basics.html", "read"),
    R("CS231n Python/NumPy tutorial: Arrays", "https://cs231n.github.io/python-numpy-tutorial/", "read"),
    R("Andrew Ng, Neural Networks and Deep Learning, week 2: Python and vectorization", "https://www.coursera.org/learn/neural-networks-deep-learning", "watch",
      "Go deeper: shapes and NumPy basics as Ng teaches them (free to audit)."),
    R("100 NumPy exercises (MIT licence), #1 to #20", "https://github.com/rougier/numpy-100", "practice"),
  ],
  "intro": r"""### Why you need this

In the first lesson the rent network took the whole apartment table at once, as one object called `X`. Before any network can use data, the data has to sit in an **array** with a clear layout: which direction is apartments, which is features. Getting that layout wrong is the most common bug in ML code, so we start here.

### The idea, with small numbers

Here is the apartment table again, without the rent column:

| | Area (m²) | Rooms | km to centre |
|---|---|---|---|
| apartment 0 | 50 | 2 | 3.0 |
| apartment 1 | 80 | 3 | 1.5 |
| apartment 2 | 35 | 1 | 0.5 |
| apartment 3 | 120 | 4 | 6.0 |
| apartment 4 | 65 | 2 | 2.0 |

As an array it is a grid of 5 rows and 3 columns, so its **shape** is `(5, 3)`: rows first, then columns. It holds $5 \times 3 = 15$ numbers. The 5 rents alone are a single list of 5 numbers, shape `(5,)`: the comma only marks a tuple with one entry. A batch of 4 tiny 4-by-4-pixel digit images has shape `(4, 4, 4)`: 4 images, each 4 rows by 4 columns of pixels.

### Naming it

| Term | Say it as | Means | In our example |
|---|---|---|---|
| shape | "shape" | the length along each direction | `X.shape` is `(5, 3)` |
| axis | "axis 0", "axis 1" | one direction of the array; axis 0 runs down the rows, axis 1 across the columns | axis 0 = apartments, axis 1 = features |
| $N$ | "N" | number of examples (rows) | $N = 5$ |
| $d$ | "d" | number of features per example (columns) | $d = 3$ |
| size | "size" | total count of numbers, the product of the shape | `X.size` is `15` |

### In NumPy

Every exercise starts with `import numpy as np`. Positions count **from 0**.

```python
X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5],
              [120, 4, 6.0], [65, 2, 2.0]])   # one list per row
X.shape      # (5, 3)
X[1, 2]      # row 1, column 2: apartment 1's distance, 1.5
X[1]         # all of row 1: apartment 1, shape (3,)
X[:, 0]      # ":" means every row; column 0 is every area, shape (5,)
X[1:3]       # rows 1 and 2 (the stop, 3, is NOT included), shape (2, 3)
```

An integer index removes its axis; a slice like `1:3` keeps it. That's why `X[1]` has shape `(3,)` but `X[1:3]` has shape `(2, 3)`.

**Changing the shape.** A network that reads images wants each image as one long row of pixels. `reshape` keeps the same numbers and lays them out in a new shape with the same size. It fills the new shape **row by row**:

```python
img = np.arange(16)          # [0, 1, ..., 15], shape (16,)
grid = img.reshape(4, 4)     # 4 rows of 4: row 0 is 0 1 2 3, row 1 is 4 5 6 7, ...
grid.reshape(-1)             # back to shape (16,); -1 means "work this length out"
```

### Where this shows up in a neural network

`X` of shape `(N, d)` is the input to the first layer, and the number of weights each neuron needs is set by `d`. Every later lesson starts by asking "what shape is this?"

### Cheat sheet

| You write | What it does | Example |
|---|---|---|
| `np.zeros((2, 3))`, `np.ones((2, 3))` | a new array of 0s or 1s | shape `(2, 3)` |
| `np.arange(6)` | `[0, 1, 2, 3, 4, 5]` | shape `(6,)` |
| `a.reshape(3, -1)` | new shape, `-1` worked out | `(12,)` → `(3, 4)` |
| `a.T` | transpose: reverses the order of the axes | `(3, 4)` → `(4, 3)` |
| `a.squeeze()` | removes every axis of length 1 | `(3, 1, 7)` → `(3, 7)` |
| `a[:, None]` | `None` inserts a new axis of length 1 | `(5,)` → `(5, 1)` |""",
  "workedExample": {
    "title": "Unflattening a tiny image",
    "problem": "A 3-by-4-pixel image arrives as one long row of 12 pixel values: `pixels = np.arange(12)`. What is `pixels.reshape(3, -1).shape`, and which value sits at row 1, column 2 of the result?",
    "steps": [
      "`np.arange(12)` is `[0, 1, ..., 11]`, shape `(12,)`: 12 numbers.",
      "`-1` means *work it out*: 12 numbers in 3 rows is $12 / 3 = 4$ per row, so the new shape is `(3, 4)`.",
      "Reshape fills row by row: row 0 is `0 1 2 3`, row 1 is `4 5 6 7`, row 2 is `8 9 10 11`.",
      "Row 1, column 2 (counting from 0) is `6`. In general, position `[i, j]` holds $4i + j$, because each row holds 4 values."
    ]
  },
  "fadedExample": {
    "title": "Now you try: a batch of images",
    "problem": "`batch = np.arange(24).reshape(2, 3, 4)` is 2 tiny images, each 3 rows by 4 columns of pixels. Find `batch.shape`, `batch.size`, and `batch[1, 0, 3]` (image 1, row 0, column 3).",
    "steps": [
      step("The shape is given directly by the reshape: `(2, 3, 4)`."),
      blank("`batch.size` is the product of the shape, $2 \\times 3 \\times 4$:", "24"),
      step("Each image holds $3 \\times 4 = 12$ values, so image 1 starts at 12. Inside an image, each row holds 4."),
      blank("So `[i, j, k]` holds $12i + 4j + k$. For `[1, 0, 3]` that is:", "15"),
    ]
  },
  "practice": [
    M("arr-p0", "`X` is the apartment table: 5 apartments, each with area, rooms and km to centre. What is `X[:, 1].shape`? Answer like `(5, 3)`.", "(5,)", accepted=["(5)", "5", "(5, )"],
      hints=["`:` keeps every row; the integer `1` picks one column and removes the column axis."],
      solution="Every row, column 1 only: the rooms of all 5 apartments, shape `(5,)`."),
    M("arr-p2", "`X` is the apartment table, shape `(5, 3)`. What is `X[2:4].shape`?", "(2,3)", accepted=["(2, 3)"],
      hints=["`2:4` keeps rows 2 and 3 (the stop, 4, is not included).", "The column axis is untouched."],
      solution="Rows 2 and 3 are kept and all 3 columns remain: `(2, 3)`."),
    M("arr-p3", "`c = np.arange(30).reshape(5, 6)` lays out the numbers 0 to 29 in 5 rows of 6. What is the value of `c[3, 4]` (row 3, column 4, counting from 0)?", "22",
      hints=["Each row holds 6 numbers, so row $i$ starts at $6i$."],
      solution="$6 \\cdot 3 + 4 = 22$."),
    M("arr-p5", "`d = np.ones((2, 3, 4))`. What is `d.reshape(4, -1).shape`?", "(4,6)", accepted=["(4, 6)"],
      hints=["`d` has $2 \\cdot 3 \\cdot 4 = 24$ elements."],
      solution="$24 / 4 = 6$, so `(4, 6)`."),
    M("arr-p1", "`a = np.zeros((4, 5))`. What is `a.T.shape`? (`.T` is in the cheat sheet.) Answer like `(5, 4)`.", "(5,4)", accepted=["(5, 4)"],
      hints=["`.T` transposes: it reverses the order of the axes."],
      solution="Transpose reverses the axes, so `(4, 5)` becomes `(5, 4)`."),
    C("arr-d1",
      "**What it's for:** the first thing you check about any dataset is how many examples it has, $N$. Write `count_rows(X)` that returns the number of rows of a 2-D array.",
      """
      import numpy as np

      def count_rows(X):
          pass
      """,
      """
      import numpy as np
      assert count_rows(np.zeros((5, 3))) == 5
      assert count_rows(np.zeros((1, 7))) == 1
      assert count_rows(np.zeros((12, 2))) == 12
      """,
      """
      def count_rows(X):
          return X.shape[0]
      """,
      hints=["The shape tuple holds the length of each axis.", "Rows run along axis 0.", "`X.shape` is `(N, d)`; take its first entry."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`.")],
      returns="a whole number: `N`, the number of rows.",
      example=("X = np.zeros((5, 3))   # the apartment table's shape", "count_rows(X)", "5"),
      tools=["`X.shape` is a tuple, and tuples are indexed like lists: `(5, 3)[0]` is `5`."],
      note="**Walkthrough:** `X.shape` is `(N, d)`, and `[0]` picks its first entry, `N`.\n\n**Common mistake:** `len(X.shape)` gives the number of *axes* (2), not the number of rows. (`len(X)` also works: for an array it is the length of axis 0.)"),
    C("arr-d2",
      "**What it's for:** pulling out one feature for every example, e.g. all the areas, is how you look at or scale a single feature. Write `column(X, j)` that returns column `j` of `X`.",
      """
      import numpy as np

      def column(X, j):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5]])
      r = column(X, 0)
      assert r.shape == (3,), f'got shape {r.shape}'
      assert np.allclose(r, [50, 80, 35])
      assert np.allclose(column(X, 2), [3.0, 1.5, 0.5])
      """,
      """
      def column(X, j):
          return X[:, j]
      """,
      hints=["You want every row, but only one column.", "`:` means every position along an axis.", "Index rows with `:` and columns with `j`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`: one example per row."),
              ("j", "a whole number from `0` to `d - 1`: which column (feature) to take.")],
      returns="a 1-D NumPy array of shape `(N,)`: entry `i` is `X[i, j]`.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5]])", "column(X, 1)   # the rooms", "np.array([2., 3.])"),
      tools=["`X[:, 1]` reads \"every row, column 1\". Demo: `np.array([[1, 2], [3, 4]])[:, 1]` is `array([2, 4])`."],
      note="**Walkthrough:** the first index picks rows (`:` = all of them), the second picks the column.\n\n**Common mistake:** `X[j]` gives *row* `j` (one apartment), not column `j`."),
    C("arr-d3",
      "**What it's for:** in a training loop you often grab the most recent example. Write `last_row(X)` that returns the last row of `X`, whatever `N` is.",
      """
      import numpy as np

      def last_row(X):
          pass
      """,
      """
      import numpy as np
      X = np.arange(15).reshape(5, 3)
      assert np.array_equal(last_row(X), [12, 13, 14])
      assert np.array_equal(last_row(np.arange(4).reshape(2, 2)), [2, 3])
      """,
      """
      def last_row(X):
          return X[-1]
      """,
      hints=["You don't need to know `N` if you count from the end.", "Negative indices count backwards.", "`-1` is the last position."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)` with at least one row.")],
      returns="a 1-D NumPy array of shape `(d,)`: the last row.",
      example=("X = np.array([[50, 2, 3.0],\n              [65, 2, 2.0]])", "last_row(X)", "np.array([65., 2., 2.])"),
      tools=["Negative indices count from the end: `X[-1]` is the last row, `X[-2]` the one before. Demo: `np.array([10, 20, 30])[-1]` is `30`."],
      note="**Walkthrough:** `X[-1]` means \"one before the end\", the last row. An integer index removes the row axis, so the result has shape `(d,)`.\n\n**Common mistake:** `X[len(X)]` is one past the end and raises an IndexError; the last valid position is `len(X) - 1`."),
    C("arr-p4",
      "Write `to_column(v)` that turns a 1-D array into a column, for example the 5 rents of shape `(5,)` into shape `(5, 1)`. Don't use a loop.",
      """
      import numpy as np

      def to_column(v):
          pass
      """,
      """
      import numpy as np
      r = to_column(np.arange(5))
      assert r.shape == (5, 1), f'got shape {r.shape}'
      assert (r[:, 0] == np.arange(5)).all()
      assert to_column(np.ones(1)).shape == (1, 1)
      """,
      """
      def to_column(v):
          return v.reshape(-1, 1)   # or v[:, None]
      """,
      hints=["`reshape` accepts `-1` for one axis.", "Or index with `None` to add an axis."],
      inputs=[("v", "a 1-D NumPy array of length `n`, so its shape is `(n,)`.")],
      returns="a NumPy array of shape `(n, 1)` holding the same numbers, one per row.",
      example=("", "to_column(np.array([1, 2, 3]))", "np.array([[1], [2], [3]])"),
      tools=["`v.reshape(-1, 1)`: one column, `-1` rows worked out. Demo: `np.array([7, 8]).reshape(-1, 1)` is `array([[7], [8]])`."],
      note="**Walkthrough:** `reshape(-1, 1)` asks for 1 column and lets NumPy work out the rows, `n`. `v[:, None]` does the same by inserting a length-1 axis.\n\n**Common mistake:** `v.T` does nothing to a 1-D array (it has only one axis to reverse), so the shape stays `(n,)`."),
    C("arr-d4",
      "**What it's for:** you often train on a small slice first to check your code runs. Write `first_k(X, k)` that returns the first `k` rows of `X`, still as a 2-D array.",
      """
      import numpy as np

      def first_k(X, k):
          pass
      """,
      """
      import numpy as np
      X = np.arange(15).reshape(5, 3)
      r = first_k(X, 2)
      assert r.shape == (2, 3), f'got shape {r.shape}'
      assert np.array_equal(r, [[0, 1, 2], [3, 4, 5]])
      assert first_k(X, 1).shape == (1, 3), 'one row should still be 2-D'
      """,
      """
      def first_k(X, k):
          return X[:k]
      """,
      hints=["A slice keeps the axis; an integer removes it.", "Leaving out the start of a slice means \"from 0\".", "`X[:k]` is rows 0 up to, not including, `k`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`."),
              ("k", "a whole number from `1` to `N`.")],
      returns="a 2-D NumPy array of shape `(k, d)`: rows `0` to `k - 1` of `X`.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5],\n              [35, 1, 0.5]])", "first_k(X, 2)", "np.array([[50., 2., 3.], [80., 3., 1.5]])"),
      tools=["`X[:k]` is short for `X[0:k]`: rows 0 to `k - 1`. Demo: `np.array([5, 6, 7, 8])[:2]` is `array([5, 6])`."],
      note="**Walkthrough:** the slice `:k` keeps rows 0 to `k - 1` and keeps the row axis, so even `k = 1` gives shape `(1, d)`.\n\n**Common mistake:** `X[k]` (one row, shape `(d,)`) or `X[:k+1]` (one row too many; the stop is not included)."),
    C("arr-d5",
      "**What it's for:** data often arrives as one list per feature. A network wants one row per example. Write `make_table(areas, rooms, kms)` that builds the `(N, 3)` table from three feature arrays.",
      """
      import numpy as np

      def make_table(areas, rooms, kms):
          pass
      """,
      """
      import numpy as np
      X = make_table(np.array([50, 80, 35.]), np.array([2, 3, 1.]), np.array([3.0, 1.5, 0.5]))
      assert X.shape == (3, 3), f'got shape {X.shape}'
      assert np.allclose(X[0], [50, 2, 3.0]), 'row 0 should be apartment 0'
      assert np.allclose(X[:, 1], [2, 3, 1]), 'column 1 should be the rooms'
      assert make_table(np.ones(5), np.ones(5), np.ones(5)).shape == (5, 3)
      """,
      """
      def make_table(areas, rooms, kms):
          return np.array([areas, rooms, kms]).T
      """,
      hints=["`np.array([a, b, c])` stacks three length-`N` arrays as **rows**: shape `(3, N)`.", "You want them as **columns** instead.", "Transpose the `(3, N)` result with `.T`."],
      inputs=[("areas", "a 1-D NumPy array of shape `(N,)`: floor areas in m²."),
              ("rooms", "a 1-D NumPy array of shape `(N,)`: numbers of rooms."),
              ("kms", "a 1-D NumPy array of shape `(N,)`: km to the city centre.")],
      returns="a 2-D NumPy array of shape `(N, 3)`. Row `i` is `[areas[i], rooms[i], kms[i]]`.",
      example=("", "make_table(np.array([50, 80.]), np.array([2, 3.]), np.array([3.0, 1.5]))", "np.array([[50., 2., 3.], [80., 3., 1.5]])"),
      tools=["`np.array([a, b])` with two 1-D arrays makes a 2-D array whose rows are `a` and `b`.",
             "`.T` swaps rows and columns. Demo: `np.array([[1, 2, 3], [4, 5, 6]]).T` has shape `(3, 2)`, with rows `[1, 4]`, `[2, 5]`, `[3, 6]`."],
      note="**Walkthrough:** `np.array([areas, rooms, kms])` has one feature per row, shape `(3, N)`. `.T` turns that into one apartment per row, shape `(N, 3)`.\n\n**Common mistake:** forgetting `.T`. With exactly 3 apartments the shape `(3, 3)` looks right, but each row is a feature, not an apartment. Always check a row, not just the shape."),
    C("arr-d6",
      "**What it's for:** images often arrive as one long row of pixels. To look at one, or to feed it to an image model, you turn it back into a grid. Write `to_grid(pixels, H)` that reshapes a flat image into `H` rows.",
      """
      import numpy as np

      def to_grid(pixels, H):
          pass
      """,
      """
      import numpy as np
      g = to_grid(np.arange(16), 4)
      assert g.shape == (4, 4), f'got shape {g.shape}'
      assert g[1, 0] == 4, 'row 1 should start at pixel 4'
      g2 = to_grid(np.arange(12), 3)
      assert g2.shape == (3, 4) and g2[2, 3] == 11
      """,
      """
      def to_grid(pixels, H):
          return pixels.reshape(H, -1)
      """,
      hints=["You know the number of rows; the width follows from the total.", "`reshape` can work one length out for you.", "`pixels.reshape(H, -1)`."],
      inputs=[("pixels", "a 1-D NumPy array of shape `(H*W,)`: an image read row by row."),
              ("H", "a whole number: the image height in pixels. It divides the length of `pixels` exactly.")],
      returns="a 2-D NumPy array of shape `(H, W)` where `W` is the length of `pixels` divided by `H`. Row 0 holds the first `W` pixels.",
      example=("", "to_grid(np.arange(6), 2)", "np.array([[0, 1, 2], [3, 4, 5]])"),
      tools=["`a.reshape(H, -1)`: `-1` is worked out as total size / `H`. Demo: `np.arange(6).reshape(2, -1)` has shape `(2, 3)`."],
      note="**Walkthrough:** `reshape` keeps the numbers and fills the new shape row by row, so row 0 gets the first `W` pixels, exactly as they were read.\n\n**Common mistake:** `pixels.reshape(-1, H)` gives `H` *columns* instead of `H` rows."),
    C("arr-d7",
      "**What it's for:** datasets often store the answer as the last column. Before training you split it into the inputs `X` and the targets `y`. Write `split_xy(table)`.",
      """
      import numpy as np

      def split_xy(table):
          pass
      """,
      """
      import numpy as np
      T = np.array([[50, 2, 3.0, 1200], [80, 3, 1.5, 1900], [35, 1, 0.5, 1100]])
      X, y = split_xy(T)
      assert X.shape == (3, 3), f'X shape {X.shape}'
      assert y.shape == (3,), f'y shape {y.shape}, it should be 1-D'
      assert np.allclose(y, [1200, 1900, 1100])
      assert np.allclose(X[1], [80, 3, 1.5])
      """,
      """
      def split_xy(table):
          X = table[:, :-1]
          y = table[:, -1]
          return X, y
      """,
      hints=["`X` is every row and every column except the last.", "A slice can stop at `-1` (exclusive), and an integer `-1` picks the last column.", "`table[:, :-1]` and `table[:, -1]`."],
      inputs=[("table", "a 2-D NumPy array of shape `(N, d+1)`: one example per row, its `d` features first and the target last.")],
      returns="a pair `(X, y)`: `X` has shape `(N, d)` (all but the last column) and `y` has shape `(N,)` (the last column).",
      example=("table = np.array([[50, 2, 3.0, 1200],\n                  [80, 3, 1.5, 1900]])", "split_xy(table)", "(np.array([[50, 2, 3.0], [80, 3, 1.5]]), np.array([1200., 1900.]))"),
      tools=["`return X, y` returns two values; the caller writes `X, y = split_xy(table)`.",
             "`a[:, :-1]` is every row, columns up to but not including the last. Demo: `np.array([[1, 2, 3]])[:, :-1]` is `array([[1, 2]])`."],
      note="**Walkthrough:** `:-1` slices up to the last column (not included), so `X` keeps 2-D. The integer `-1` picks the last column and removes that axis, so `y` is 1-D.\n\n**Common mistake:** `table[:, -1:]` gives `y` shape `(N, 1)`. It holds the same numbers, but later lessons show how an `(N, 1)` vs `(N,)` mix-up silently broadcasts into an `(N, N)` mess."),
  ],
  "reviewPool": [
    M("arr-r1", "`e = np.arange(40).reshape(8, 5)`. What is `e[5, 1]`?", "26",
      hints=["Row $i$ starts at $5i$."], solution="$5 \\cdot 5 + 1 = 26$."),
    M("arr-r2", "`f = np.zeros((3, 1, 7))`. What is `f.squeeze().shape`?", "(3,7)", accepted=["(3, 7)"],
      hints=["`squeeze` removes axes of length 1."], solution="The length-1 middle axis goes: `(3, 7)`."),
    M("arr-r3", "`g = np.arange(60).reshape(3, 4, 5)`. What is `g[:, 1].shape`?", "(3,5)", accepted=["(3, 5)"],
      hints=["An integer index removes that axis; a slice keeps it."],
      solution="Axis 1 is indexed by an integer and disappears: `(3, 5)`."),
    C("arr-r4",
      "Write `flatten_batch(x)` that flattens each image in a batch into one row, keeping each image's pixels together.",
      """
      import numpy as np

      def flatten_batch(x):
          pass
      """,
      """
      import numpy as np
      x = np.arange(2*3*4).reshape(2, 3, 4)
      r = flatten_batch(x)
      assert r.shape == (2, 12), r.shape
      assert (r[1] == np.arange(12, 24)).all()
      """,
      """
      def flatten_batch(x):
          return x.reshape(x.shape[0], -1)
      """,
      hints=["Keep the first axis and let `-1` absorb the rest."],
      inputs=[("x", "a NumPy array of shape `(B, H, W)`: a batch of `B` images, each `H` pixels tall and `W` pixels wide.")],
      returns="a NumPy array of shape `(B, H*W)`. Row `b` holds image `b`'s pixels, read row by row.",
      example=("x = np.arange(8).reshape(2, 2, 2)   # B=2 images of 2x2 pixels", "flatten_batch(x)", "np.array([[0, 1, 2, 3], [4, 5, 6, 7]])"),
      tools=["`x.shape[0]` is the length of the first axis, `B`."]),
    E("arr-r5", "A classmate runs `np.arange(12).reshape(5, -1)` and gets an error. Explain why, and say what `-1` does in a reshape.",
      ["The array has 12 elements, and reshape must keep the total size",
       "-1 is worked out as total size divided by the other lengths: 12 / 5",
       "12 isn't divisible by 5, so no whole length works and NumPy raises an error",
       "A valid choice would be e.g. reshape(3, -1) giving (3, 4)"],
      hints=["What would `-1` have to be for the sizes to match?"]),
  ],
  "selfExplanation": {
    "prompt": "In your own words: what does an array's **shape** tell you, how does `reshape(..., -1)` decide the missing length, and what order does NumPy fill the new shape in?",
    "rubric": [
      "Shape gives the length of each axis; the number of axes is ndim",
      "Total size is the product of the shape and reshape must keep it the same",
      "-1 is inferred as total size divided by the product of the other lengths",
      "Default fill order is row-major (C order): last axis changes fastest"
    ]
  }
}
