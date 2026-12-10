FILE = "lesson-np-arrays"
LESSON = {
  "topicID": "py-np-arrays",
  "masteryStreak": 3,
  "resources": [
    R("Python for Data Analysis, ch. 4.1: The NumPy ndarray", "https://wesmckinney.com/book/numpy-basics.html", "read"),
    R("CS231n Python/NumPy tutorial: Arrays", "https://cs231n.github.io/python-numpy-tutorial/", "read"),
    R("100 NumPy exercises (MIT licence), #1 to #20", "https://github.com/rougier/numpy-100", "practice"),
  ],
  "intro": r"""A NumPy array is a grid of numbers with a fixed **shape**: a tuple giving the length along each axis. Every exercise starts with `import numpy as np`.

- A vector of 5 numbers has shape `(5,)`. The comma just marks it as a tuple with one entry.
- A matrix with 3 rows and 4 columns has shape `(3, 4)`. Axis 0 runs down the rows, axis 1 across the columns.
- A batch of 32 RGB images, 28 by 28 pixels, might have shape `(32, 28, 28, 3)`.

The number of elements, `a.size`, is the product of the shape: $3 \times 4 = 12$. `a.shape[0]` is the length of the first axis.

**Making arrays:** `np.array([[1, 2], [3, 4]])` from a list of rows; `np.zeros((2, 3))` and `np.ones((2, 3))` filled with 0s or 1s; `np.arange(6)` is `[0, 1, 2, 3, 4, 5]`.

**Reading elements:** `a[i, j]` is row `i`, column `j`, counting from 0. A **slice** `start:stop` takes `start` up to but **not including** `stop`, so `a[1:3]` is rows 1 and 2, and a bare `:` means "all of this axis". An integer index removes its axis; a slice keeps it. For `a` of shape `(5, 6)`: `a[2]` has shape `(6,)`, `a[1:3]` has shape `(2, 6)`, and `a[:, 0]` (column 0) has shape `(5,)`.

**Changing the shape:**

| You write | What it does | Example |
|---|---|---|
| `a.reshape(3, 4)` | same numbers, new shape (same total size) | `(12,)` → `(3, 4)` |
| `a.reshape(3, -1)` | `-1` means "work this length out" | `(12,)` → `(3, 4)` |
| `a.T` | transpose: reverses the order of the axes | `(3, 4)` → `(4, 3)` |
| `a.squeeze()` | removes every axis of length 1 | `(3, 1, 7)` → `(3, 7)` |
| `a[:, None]` | `None` inserts a new axis of length 1 | `(5,)` → `(5, 1)` |

`reshape` fills the new shape **row by row**: the last axis changes fastest. Almost every bug in ML code is a shape bug, so we start here.""",
  "workedExample": {
    "title": "Reshaping a vector",
    "problem": "`x = np.arange(12)`. What is `x.reshape(3, -1).shape`, and what is `x.reshape(3, -1)[1, 2]`?",
    "steps": [
      "`np.arange(12)` is `[0, 1, ..., 11]` with shape `(12,)`.",
      "`-1` means *work it out*: $12 / 3 = 4$, so the new shape is `(3, 4)`.",
      "NumPy fills row by row (C order): row 0 is `0 1 2 3`, row 1 is `4 5 6 7`, row 2 is `8 9 10 11`.",
      "`[1, 2]` is row 1, column 2, which is `6`. In general, element `[i, j]` of a `(3, 4)` reshape of `arange` is $4i + j$."
    ]
  },
  "fadedExample": {
    "title": "Now you fill in the gaps",
    "problem": "`y = np.arange(24).reshape(2, 3, 4)`. Find `y.shape`, `y.size`, and `y[1, 0, 3]`.",
    "steps": [
      step("The shape is given directly by the reshape: `(2, 3, 4)`."),
      blank("`y.size` is the product of the shape, $2 \\times 3 \\times 4$:", "24"),
      blank("Element `[i, j, k]` sits at flat position $12i + 4j + k$. For `[1, 0, 3]` that position, which is also the value, is:", "15"),
    ]
  },
  "practice": [
    M("arr-p1", "`a = np.zeros((4, 5))`. What is `a.T.shape`? Answer like `(5, 4)`.", "(5,4)", accepted=["(5, 4)"],
      hints=["`.T` transposes: it reverses the order of the axes."],
      solution="Transpose reverses the axes, so `(4, 5)` becomes `(5, 4)`."),
    M("arr-p2", "`b = np.arange(30).reshape(5, 6)`. What is `b[2:4].shape`?", "(2,6)", accepted=["(2, 6)"],
      hints=["`2:4` keeps rows 2 and 3 (the stop, 4, is not included).", "The second axis is untouched."],
      solution="Rows 2 and 3 are kept and all 6 columns remain: `(2, 6)`."),
    M("arr-p3", "`c = np.arange(30).reshape(5, 6)`. What is the value of `c[3, 4]`?", "22",
      hints=["Each row holds 6 numbers, so row $i$ starts at $6i$."],
      solution="$6 \\cdot 3 + 4 = 22$."),
    C("arr-p4",
      "Write `to_column(v)` that turns a 1-D array into a column. Don't use a loop.",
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
      example=("", "to_column(np.array([1, 2, 3]))", "np.array([[1], [2], [3]])")),
    M("arr-p5", "`d = np.ones((2, 3, 4))`. What is `d.reshape(4, -1).shape`?", "(4,6)", accepted=["(4, 6)"],
      hints=["`d` has $2 \\cdot 3 \\cdot 4 = 24$ elements."],
      solution="$24 / 4 = 6$, so `(4, 6)`."),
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
