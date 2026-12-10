FILE = "lesson-la-matmul"
LESSON = {
  "topicID": "la-matmul",
  "masteryStreak": 3,
  "resources": [
    R("3Blue1Brown ch. 3: Linear transformations and matrices", "https://www.3blue1brown.com/lessons/linear-transformations", "watch",
      "Watch first."),
    R("3Blue1Brown ch. 4: Matrix multiplication as composition", "https://www.3blue1brown.com/lessons/matrix-multiplication", "watch"),
    R("MIT 18.06 lecture 3: Multiplication and inverse matrices",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-3-multiplication-and-inverse-matrices/", "watch"),
    R("Mathematics for Machine Learning, ch. 2.2 (matrices) and 2.7 (linear mappings)", "https://mml-book.github.io/book/mml-book.pdf", "read"),
  ],
  "intro": r"""A matrix $A$ of shape $m \times n$ is a **linear map** from $\mathbb{R}^n$ to $\mathbb{R}^m$. The **basis vectors** $e_1 = (1, 0, \dots, 0)$, $e_2 = (0, 1, 0, \dots, 0)$, … each have a single 1. The key picture: **the columns of $A$ are where the basis vectors land**, so column $j$ of $A$ is $Ae_j$. We write $a_j$ for column $j$.

$$A x = x_1 a_1 + x_2 a_2 + \dots + x_n a_n$$

So $Ax$ is a **combination of the columns** of $A$, weighted by the entries of $x$. Entry by entry, it's also a stack of dot products: $(Ax)_i = (\text{row } i) \cdot x$.

**Matrix times matrix** $C = AB$ means "apply $B$, then $A$":

$$C_{ij} = \sum_k A_{ik} B_{kj}$$

Shapes: $(m \times k)(k \times n) = (m \times n)$. The inner sizes must match because $B$'s outputs are $A$'s inputs.

The **transpose** $A^\top$ swaps rows and columns: $(A^\top)_{ij} = A_{ji}$, so an $m \times n$ matrix becomes $n \times m$. Entry $(i, j)$ means row $i$, column $j$, counting from 1 in maths (from 0 in NumPy).

Facts to know cold:
- $AB \ne BA$ in general (order of operations matters).
- $(AB)^\top = B^\top A^\top$.
- $(AB)C = A(BC)$: you can regroup, but not reorder.

A dense neural-net layer is $y = Wx + b$: a linear map followed by a shift.""",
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
    C("mm-p6",
      "Write `matmul(A, B)` from scratch using only broadcasting and a reduction (no `@`, `np.dot`, `np.matmul` or `einsum`).",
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
      'Write `dense(X, W, b)` that applies a dense layer to a batch of inputs.',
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
