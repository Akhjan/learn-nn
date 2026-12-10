FILE = "lesson-la-matmul"
LESSON = {
  "topicID": "la-matmul",
  "masteryStreak": 8,
  "resources": [
    R("3Blue1Brown ch. 3: Linear transformations and matrices", "https://www.3blue1brown.com/lessons/linear-transformations", "watch",
      "Watch first."),
    R("3Blue1Brown ch. 4: Matrix multiplication as composition", "https://www.3blue1brown.com/lessons/matrix-multiplication", "watch"),
    R("MIT 18.06 lecture 3: Multiplication and inverse matrices",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-3-multiplication-and-inverse-matrices/", "watch"),
    R("Mathematics for Machine Learning, ch. 2.2 (matrices) and 2.7 (linear mappings)", "https://mml-book.github.io/book/mml-book.pdf", "read"),
  ],
  "intro": r"""### Why you need this

In stage 1 you computed `X @ W1.T` as "every apartment dotted with every neuron". That's the *how*. This lesson is the *what*: a matrix is a machine that takes an arrow in and puts a (usually different) arrow out. Lesson 0's first layer takes each apartment, an arrow in 3-D feature space, and moves it to a new arrow in 4-D "pattern space". Seeing layers as moves of space is how people reason about what networks can and can't do.

### The idea, with small numbers

Take the 2-by-2 matrix with columns $(2, 0)$ and $(1, 1)$:

$$A = \begin{pmatrix} 2 & 1 \\ 0 & 1 \end{pmatrix}$$

Feed it the arrow $x = (3, 2)$. Read $x$ as a recipe: "3 of the first column plus 2 of the second":

$$Ax = 3\,(2, 0) + 2\,(1, 1) = (6, 0) + (2, 2) = (8, 2)$$

So **the columns of $A$ are where the basic arrows $(1, 0)$ and $(0, 1)$ land**, and every other arrow lands at the same recipe of those columns. The row view gives the same answer: row 1 dotted with $x$ is $2 \cdot 3 + 1 \cdot 2 = 8$, row 2 gives $0 \cdot 3 + 1 \cdot 2 = 2$.

Doing two moves in a row, first $B$ then $A$, is one combined move, the matrix $AB$. The **rightmost acts first**, and order matters: $AB$ is usually not $BA$.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $m \times n$ matrix | "m by n" | $m$ rows, $n$ columns; takes $n$ numbers in, gives $m$ out | $A$ is $2 \times 2$ |
| $A_{ij}$ | "A i j" | entry in row $i$, column $j$ (from 1 in maths, 0 in NumPy) | $A_{12} = 1$ |
| $e_1, e_2, \dots$ | "e one, e two", the basis vectors | arrows with a single 1: $e_1 = (1, 0)$, $e_2 = (0, 1)$ | $Ae_1 = (2, 0)$ |
| $a_j$ | "a j" | column $j$ of $A$, which is $Ae_j$ | $a_2 = (1, 1)$ |
| $AB$, $C_{ij} = \sum_k A_{ik} B_{kj}$ | "A times B" | apply $B$, then $A$; shapes $(m \times k)(k \times n) = m \times n$ | |
| $A^\top$ | "A transpose" | rows and columns swapped: $(A^\top)_{ij} = A_{ji}$ | |

Facts to know cold: $AB \ne BA$ in general; $(AB)^\top = B^\top A^\top$; $(AB)C = A(BC)$ (you may regroup, never reorder).

### In NumPy

```python
A = np.array([[2, 1], [0, 1]])
x = np.array([3, 2])
A @ x                       # array([8, 2])
3 * A[:, 0] + 2 * A[:, 1]   # same: a recipe of the columns
A @ np.array([1, 0])        # array([2, 0]): the first column
```

### Where this shows up in a neural network

A layer is $y = Wx + b$: a matrix move followed by a shift. Stacking two layers without ReLU, $W_2(W_1 x)$, is just one matrix $W_2 W_1$: the reason networks need ReLU between layers, or depth buys nothing.""",
  "workedExample": {
    "title": "Reading a matrix from what it does",
    "problem": "Find the $2\\times 2$ matrix that rotates the plane 90° counterclockwise, and apply it to $(3, 1)$.",
    "steps": [
      "Track the basis vectors. $e_1 = (1, 0)$ rotates to $(0, 1)$. $e_2 = (0, 1)$ rotates to $(-1, 0)$.",
      "Those images are the columns: $R = \\begin{pmatrix} 0 & -1 \\\\ 1 & 0 \\end{pmatrix}$.",
      "Apply as a column combination: $R(3, 1) = 3\\,(0, 1) + 1\\,(-1, 0) = (-1, 3)$.",
      "Check with dot products: row 1 $\\cdot (3,1) = -1$, row 2 $\\cdot (3,1) = 3$. Same answer, $(-1, 3)$."
    ]
  },
  "fadedExample": {
    "title": "Composition order",
    "problem": "$R$ rotates 90° counterclockwise (above) and $S = \\begin{pmatrix} 2 & 0 \\\\ 0 & 1\\end{pmatrix}$ stretches $x$ by 2. Where does $e_1$ go under \"stretch, then rotate\"?",
    "steps": [
      step("\"Stretch, then rotate\" applies $S$ first, so the matrix is $RS$ (the rightmost acts first)."),
      blank("$S e_1 = $ (write as `(x, y)`)", "(2,0)", ["(2, 0)"]),
      blank("$R(2, 0) = $", "(0,2)", ["(0, 2)"]),
      blank("Now the other order, $SR e_1$: $R e_1 = (0,1)$, then $S(0, 1) = $", "(0,1)", ["(0, 1)"]),
      step("$RS e_1 = (0, 2)$ but $SR e_1 = (0, 1)$. So $RS \\ne SR$: matrix multiplication isn't commutative."),
    ]
  },
  "practice": [
    M("mm-p1", "$A$ is $3 \\times 4$ and $B$ is $4 \\times 2$. What is the shape of $AB$? Write `m x n`.", "3x2", accepted=["3 x 2", "(3,2)", "3×2"],
      hints=["Outer sizes survive."], solution="$3 \\times 2$."),
    M("mm-p2", "Compute the (1,1) entry (top-left) of $\\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}\\begin{pmatrix} 5 & 6 \\\\ 7 & 8 \\end{pmatrix}$.", "19",
      hints=["Row 1 of the left dotted with column 1 of the right."], solution="$1\\cdot5 + 2\\cdot7 = 19$."),
    M("mm-p3", "Same product: what is the (2,2) entry (bottom-right)?", "50",
      hints=["Row 2 dotted with column 2."], solution="$3\\cdot6 + 4\\cdot8 = 50$."),
    M("mm-p4", "$A = \\begin{pmatrix} 1 & 0 & 2 \\\\ 0 & 1 & -1\\end{pmatrix}$ and $x = (3, 2, 1)$. Compute $Ax$ as `(a, b)`.", "(5,1)", accepted=["(5, 1)"],
      hints=["$Ax = 3 a_1 + 2 a_2 + 1 a_3$."], solution="$3(1,0) + 2(0,1) + 1(2,-1) = (5, 1)$."),
    M("mm-p5", "A linear map sends $e_1 \\mapsto (2, 1)$ and $e_2 \\mapsto (0, 3)$. Where does it send $(1, 1)$?", "(2,4)", accepted=["(2, 4)"],
      hints=["Linearity: the image of $e_1 + e_2$ is the sum of the images."], solution="$(2,1) + (0,3) = (2, 4)$."),
    C("mm-d1",
      "**What it's for:** the column picture in code. Write `combine_columns(A, x)` that returns $x_1 a_1 + \\dots + x_n a_n$ (a recipe of `A`'s columns) without `@`, `dot` or loops.",
      """
      import numpy as np

      def combine_columns(A, x):
          pass
      """,
      """
      import numpy as np
      A = np.array([[2., 1.], [0., 1.]])
      assert np.allclose(combine_columns(A, np.array([3., 2.])), [8, 2])
      B = np.array([[1., 0., 2.], [0., 1., -1.]])
      assert np.allclose(combine_columns(B, np.array([3., 2., 1.])), [5, 1])
      assert not {'dot', 'matmul'} & set(combine_columns.__code__.co_names)
      """,
      """
      def combine_columns(A, x):
          return (A * x).sum(axis=1)
      """,
      hints=["`A * x` broadcasts `x` across the rows: column `j` gets multiplied by `x[j]`.", "Then add the scaled columns together, i.e. add across each row.", "`(A * x).sum(axis=1)`."],
      inputs=[("A", "a 2-D NumPy array of shape `(m, n)`."), ("x", "a 1-D NumPy array of shape `(n,)`.")],
      returns="a 1-D NumPy array of shape `(m,)`, equal to `A @ x`.",
      example=("A = np.array([[2., 1.],\n              [0., 1.]])", "combine_columns(A, np.array([3., 2.]))", "np.array([8., 2.])"),
      tools=["`A * x` with `A` of shape `(m, n)` and `x` of shape `(n,)` multiplies column `j` by `x[j]`."],
      note="**Walkthrough:** `A * x` is `[[6, 2], [0, 2]]`: column 0 times 3, column 1 times 2. Adding across rows sums the scaled columns: `(8, 2)`.\n\n**Common mistake:** `.sum(axis=0)` adds down the columns instead, giving `(6, 4)`."),
    C("mm-d2",
      "**What it's for:** building a matrix from what it should do. Write `matrix_from(e1_to, e2_to)` that returns the 2×2 matrix sending $e_1$ to `e1_to` and $e_2$ to `e2_to`.",
      """
      import numpy as np

      def matrix_from(e1_to, e2_to):
          pass
      """,
      """
      import numpy as np
      R = matrix_from(np.array([0., 1.]), np.array([-1., 0.]))
      assert np.allclose(R, [[0, -1], [1, 0]])
      assert np.allclose(R @ np.array([3., 1.]), [-1, 3])
      """,
      """
      def matrix_from(e1_to, e2_to):
          return np.array([e1_to, e2_to]).T
      """,
      hints=["Where $e_j$ lands is column $j$.", "`np.array([a, b])` puts `a` and `b` in as **rows**.", "Transpose it so they become columns."],
      inputs=[("e1_to", "a 1-D NumPy array of shape `(2,)`: where $e_1 = (1, 0)$ should land."), ("e2_to", "a 1-D NumPy array of shape `(2,)`: where $e_2 = (0, 1)$ should land.")],
      returns="a 2-D NumPy array of shape `(2, 2)` whose columns are `e1_to` and `e2_to`.",
      example=("", "matrix_from(np.array([2., 0.]), np.array([1., 1.]))", "np.array([[2., 1.], [0., 1.]])"),
      tools=["`.T` swaps rows and columns."],
      note="**Walkthrough:** the images of the basis vectors are the columns, so build them as rows and transpose.\n\n**Common mistake:** forgetting `.T` gives the transpose of the right matrix, which sends $e_1$ somewhere else."),
    C("mm-d3",
      "**What it's for:** \"first do this, then that\" as one matrix. Write `then(first, second)` that returns the single matrix doing `first`, then `second`.",
      """
      import numpy as np

      def then(first, second):
          pass
      """,
      """
      import numpy as np
      R = np.array([[0., -1.], [1., 0.]]); S = np.array([[2., 0.], [0., 1.]])
      M_ = then(S, R)
      assert np.allclose(M_ @ np.array([1., 0.]), [0, 2]), 'stretch first, then rotate'
      assert np.allclose(then(R, S) @ np.array([1., 0.]), [0, 1])
      """,
      """
      def then(first, second):
          return second @ first
      """,
      hints=["Applying `first` to `x` is `first @ x`; then `second` gives `second @ (first @ x)`.", "You may regroup: `(second @ first) @ x`.", "The rightmost matrix acts first: `second @ first`."],
      inputs=[("first", "a 2-D NumPy array of shape `(n, n)`: the move done first."), ("second", "a 2-D NumPy array of shape `(n, n)`: the move done second.")],
      returns="a 2-D NumPy array of shape `(n, n)`: the combined move, `second @ first`.",
      example=("first = np.array([[2., 0.],\n                  [0., 1.]])   # stretch x by 2\nsecond = np.array([[0., -1.],\n                   [1., 0.]])  # rotate 90 degrees", "then(first, second)", "np.array([[0., -1.], [2., 0.]])"),
      tools=["`A @ B` is the matrix product; `A @ (B @ x)` equals `(A @ B) @ x`."],
      note="**Walkthrough:** `second @ (first @ x) = (second @ first) @ x`, so the combined matrix is `second @ first`: written right to left.\n\n**Common mistake:** `first @ second` applies them in the opposite order; the tests check $e_1$ goes to `(0, 2)`, not `(0, 1)`."),
    C("mm-d4",
      "**What it's for:** moving many points at once. Write `rotate_all(P)` that rotates every 2-D point (row of `P`) by 90° counterclockwise.",
      """
      import numpy as np

      def rotate_all(P):
          pass
      """,
      """
      import numpy as np
      P = np.array([[3., 1.], [1., 0.], [0., 2.]])
      r = rotate_all(P)
      assert r.shape == (3, 2), f'got shape {r.shape}'
      assert np.allclose(r, [[-1, 3], [0, 1], [-2, 0]])
      """,
      """
      def rotate_all(P):
          R = np.array([[0., -1.], [1., 0.]])
          return P @ R.T
      """,
      hints=["The rotation matrix is $R = \\begin{pmatrix} 0 & -1 \\\\ 1 & 0 \\end{pmatrix}$ (worked example).", "Each point is a **row**, so rotating row `p` means `R @ p`, i.e. `p @ R.T`.", "For all rows: `P @ R.T`."],
      inputs=[("P", "a 2-D NumPy array of shape `(N, 2)`: one point per row.")],
      returns="a 2-D NumPy array of shape `(N, 2)`: row `i` is point `i` rotated 90° counterclockwise.",
      example=("", "rotate_all(np.array([[3., 1.]]))", "np.array([[-1., 3.]])"),
      tools=["For points stored as rows, `P @ M.T` applies `M` to every point."],
      note="**Walkthrough:** `(R @ p)` for a column equals `(p @ R.T)` for a row; stacking rows gives `P @ R.T`. This is why layers are written `X @ W.T`.\n\n**Common mistake:** `P @ R` rotates clockwise (it applies `R.T`, the inverse rotation)."),
    C("mm-d5",
      "**What it's for:** a diagonal matrix (zeros off the diagonal) scales each feature on its own: unit conversion as a matrix. Write `scale_matrix(s)` returning the diagonal matrix with `s` on its diagonal, and check it against broadcasting.",
      """
      import numpy as np

      def scale_matrix(s):
          pass
      """,
      """
      import numpy as np
      D = scale_matrix(np.array([10.764, 1., 0.621]))
      assert D.shape == (3, 3)
      X = np.array([[50, 2, 3.0], [80, 3, 1.5]])
      assert np.allclose(X @ D, X * np.array([10.764, 1., 0.621]))
      assert D[0, 1] == 0
      """,
      """
      def scale_matrix(s):
          return np.diag(s)
      """,
      hints=["Off-diagonal entries are 0; entry `[j, j]` is `s[j]`.", "NumPy has a builder for exactly this.", "`np.diag(s)`."],
      inputs=[("s", "a 1-D NumPy array of shape `(d,)`: one scale factor per feature.")],
      returns="a 2-D NumPy array of shape `(d, d)` with `s` on the diagonal and 0 elsewhere.",
      example=("", "scale_matrix(np.array([2., 3.]))", "np.array([[2., 0.], [0., 3.]])"),
      tools=["`np.diag(v)` builds a square matrix with `v` on the diagonal."],
      note="**Walkthrough:** `X @ D` multiplies column `j` of `X` by `s[j]` and adds zeros for everything else: the same as `X * s` from the Broadcasting lesson.\n\n**Common mistake:** `np.ones((d, d)) * s` puts `s` in every row, so every output feature mixes all inputs."),
    C("mm-p6",
      "**What it's for:** proving to yourself there's no magic in `@`: it is broadcasting plus a sum. Write `matmul(A, B)` from scratch using only broadcasting and a reduction (no `@`, `np.dot`, `np.matmul` or `einsum`).",
      """
      import numpy as np

      def matmul(A, B):
          pass
      """,
      """
      import numpy as np
      _src = matmul.__code__.co_names
      assert not {'matmul', 'dot', 'einsum', 'tensordot', 'inner'} & set(_src), 'use broadcasting'
      rng = np.random.default_rng(7)
      A = rng.normal(size=(3, 4)); B = rng.normal(size=(4, 5))
      C_ = matmul(A, B)
      assert C_.shape == (3, 5)
      assert np.allclose(C_, A.__matmul__(B))
      """,
      """
      def matmul(A, B):
          # (m, k, 1) * (1, k, n) -> (m, k, n), then sum over k
          return (A[:, :, None] * B[None, :, :]).sum(axis=1)
      """,
      hints=["$C_{ij} = \\sum_k A_{ik} B_{kj}$: three indices, so three axes.", "Put $i, k, j$ on axes 0, 1, 2 and sum over axis 1."],
      inputs=[('A', 'a NumPy array of shape `(m, k)`.'),
              ('B', 'a NumPy array of shape `(k, n)`.')],
      returns=r"a NumPy array of shape `(m, n)` equal to $AB$: entry `[i, j]` is $\sum_p A_{ip} B_{pj}$.",
      example=('A = np.array([[1., 2.],\n              [3., 4.]])\nB = np.array([[5., 6.],\n              [7., 8.]])', 'matmul(A, B)', 'np.array([[19., 22.], [43., 50.]])'),
      tools=['`X[:, :, None]` adds a new length-1 axis at the end of a 2-D array; `X[None, :, :]` adds one at the front.',
             '`A.sum(axis=1)` adds along axis 1, which then disappears.']),
    E("mm-p7", "Explain why $(AB)^\\top = B^\\top A^\\top$, using shapes or the entry formula.",
      ["(AB)^T has entry (i, j) equal to (AB)_{ji} = sum_k A_{jk} B_{ki}",
       "That equals sum_k (B^T)_{ik} (A^T)_{kj}, the (i, j) entry of B^T A^T",
       "Shape check: if A is m×k and B is k×n, B^T A^T is (n×k)(k×m) = n×m, matching (AB)^T",
       "Order reverses (A^T B^T wouldn't even have compatible shapes in general)"],
      hints=["Write out entry $(i, j)$ of both sides."]),
  ],
  "reviewPool": [
    M("mm-r1", "$W$ is $128 \\times 784$ and $x \\in \\mathbb{R}^{784}$. What is the length of $Wx$?", "128",
      hints=["$(128\\times784)(784\\times1)$."], solution="128."),
    M("mm-r2", "Compute $\\begin{pmatrix} 2 & 1 \\\\ 0 & 3\\end{pmatrix}\\begin{pmatrix} 1 \\\\ -1\\end{pmatrix}$ as `(a, b)`.", "(1,-3)", accepted=["(1, -3)"],
      hints=["Row dot column."], solution="$(2 - 1, 0 - 3) = (1, -3)$."),
    M("mm-r3", "The matrix that reflects across the $x$-axis: what is its bottom-right entry?", "-1",
      hints=["Where does $e_2 = (0,1)$ go?"], solution="$e_2 \\mapsto (0, -1)$, so the matrix is $\\begin{pmatrix}1&0\\\\0&-1\\end{pmatrix}$."),
    M("mm-r4", "If $A$ is $2\\times3$, $B$ is $3\\times3$ and $C$ is $3 \\times 5$, how many rows and columns does $ABC$ have? Write `m x n`.", "2x5",
      accepted=["2 x 5", "(2,5)", "2×5"], hints=["Chain the shapes."], solution="$2 \\times 5$."),
    C("mm-r5",
      "**What it's for:** a layer for a whole batch, with weights stored the way PyTorch stores them. Write `dense(X, W, b)` that applies a dense layer to a batch of inputs.",
      """
      import numpy as np

      def dense(X, W, b):
          pass
      """,
      """
      import numpy as np
      X = np.array([[1., 2.], [0., 1.], [1., 1.]]); W = np.array([[1., 0.], [0., 2.], [1., 1.]]); b = np.array([0., 1., -1.])
      Y = dense(X, W, b)
      assert Y.shape == (3, 3), Y.shape
      assert np.allclose(Y, [[1, 5, 2], [0, 3, 0], [1, 3, 1]])
      """,
      """
      def dense(X, W, b):
          return X @ W.T + b
      """,
      hints=["Each row $x$ maps to $Wx + b$. For a batch of rows, that's $XW^\\top + b$."],
      inputs=[('X', 'a NumPy array of shape `(N, d_in)`: `N` input vectors, one per row.'),
              ('W', 'a NumPy array of shape `(d_out, d_in)`, the weights (PyTorch stores them this way round).'),
              ('b', 'a NumPy array of shape `(d_out,)`, the bias.')],
      returns='a NumPy array of shape `(N, d_out)` whose row `i` is $W x_i + b$, where $x_i$ is row `i` of `X`.',
      example=('X = np.array([[1., 2.]])\nW = np.array([[1., 0.],\n              [0., 2.],\n              [1., 1.]])\nb = np.array([0., 1., -1.])', 'dense(X, W, b)', 'np.array([[1., 5., 2.]])'),
      tools=['`A @ B` multiplies matrices, and `W.T` is the transpose of `W`.']),
    E("mm-r6", "Give two ways to read the product $Ax$ and explain when each is the more useful picture.",
      ["Column picture: Ax is a combination of the columns of A weighted by x",
       "Row picture: each entry is a row of A dotted with x",
       "Column picture helps with span / column space / what outputs are reachable",
       "Row picture helps with computing entries or seeing each output as a weighted sum (a neuron)"],
      hints=["Columns or rows?"]),
  ],
  "selfExplanation": {
    "prompt": "Explain what a matrix *is* as a linear map, how to find a matrix from what it does to the basis vectors, and why $AB$ means \"apply $B$ first\".",
    "rubric": [
      "The columns of A are the images of the basis vectors",
      "Ax is the combination of columns weighted by x",
      "AB applied to x is A(Bx), so B acts first",
      "Shape rule (m×k)(k×n) and AB ≠ BA in general"
    ]
  }
}
