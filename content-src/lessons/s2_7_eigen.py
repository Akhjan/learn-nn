FILE = "lesson-la-eigen"
LESSON = {
  "topicID": "la-eigen",
  "masteryStreak": 8,
  "resources": [
    R("3Blue1Brown ch. 14: Eigenvectors and eigenvalues", "https://www.3blue1brown.com/lessons/eigenvalues", "watch", "Watch first."),
    R("3Blue1Brown ch. 13: Change of basis", "https://www.3blue1brown.com/lessons/change-of-basis", "watch", "Helps with diagonalisation."),
    R("MIT 18.06 lecture 21: Eigenvalues and eigenvectors",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-21-eigenvalues-and-eigenvectors/", "watch"),
    R("MIT 18.06 lecture 22: Diagonalization and powers of A",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-22-diagonalization-and-powers-of-a/", "watch"),
    R("MIT 18.06 lecture 25: Symmetric matrices and positive definiteness",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-25-symmetric-matrices-and-positive-definiteness/", "watch", "Optional."),
    R("Mathematics for Machine Learning, ch. 4.2 and 4.4: Eigenvalues, eigendecomposition", "https://mml-book.github.io/book/mml-book.pdf", "read"),
  ],
  "intro": r"""### Why you need this

Push an arrow through the same matrix again and again, as happens in a very deep stack of similar layers or a network that loops over a sequence. Most arrows swing round towards one particular direction, and their length either explodes or shrinks to nothing. Which direction, and how fast? The matrix's **eigenvectors** and **eigenvalues** answer that. They also explain why training very deep networks used to fail (exploding and vanishing gradients) and power PCA at the end of this stage.

### The idea, with small numbers

Take $A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$ and feed it a few arrows:

- $(1, 0) \to (2, 1)$: it turned.
- $(1, 1) \to (3, 3)$: **same direction**, 3 times longer.
- $(1, -1) \to (1, -1)$: same direction, unchanged (stretch factor 1).

The special arrows that keep their direction are **eigenvectors**, and their stretch factors (3 and 1) are **eigenvalues**. Any other arrow is a recipe of these two: $(1, 0) = \tfrac12(1, 1) + \tfrac12(1, -1)$. Apply $A$ ten times and the $(1, 1)$ part grows by $3^{10} = 59049$ while the $(1, -1)$ part stays the same size, so the result points almost exactly along $(1, 1)$.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $Av = \lambda v$, $v \ne 0$ | "A v equals lambda v" | $v$ is an eigenvector, $\lambda$ its eigenvalue | $v = (1, 1)$, $\lambda = 3$ |
| $\det(A - \lambda I) = 0$ | "det of A minus lambda I" | the equation the eigenvalues solve ($A - \lambda I$ must squash some $v$ to 0) | $(2-\lambda)^2 - 1 = 0$ |
| $\text{tr} A$ | "trace of A" | sum of the diagonal; equals the sum of the eigenvalues | $4 = 3 + 1$ |
| $\det A$ | "det A" | equals the product of the eigenvalues | $3 = 3 \cdot 1$ |
| $A = V \Lambda V^{-1}$ | "V lambda V inverse" | eigenvectors as columns of $V$, eigenvalues on the diagonal of $\Lambda$ ("capital lambda") | |
| symmetric | "symmetric" | $A = A^\top$; eigenvalues are real and eigenvectors at right angles: $A = Q \Lambda Q^\top$ | $A$ is symmetric |

For 2×2 the eigenvalues solve $\lambda^2 - (\text{tr} A)\lambda + \det A = 0$. Powers are easy once diagonalised: $A^k = V \Lambda^k V^{-1}$, so the largest $|\lambda|$ dominates.

### In NumPy

```python
A = np.array([[2., 1.], [1., 2.]])
A @ np.array([1., 1.])         # array([3., 3.])
vals, vecs = np.linalg.eigh(A) # symmetric matrices: vals [1., 3.], vecs as columns
```

### Where this shows up in a neural network

If a layer's weight matrix has eigenvalues bigger than 1, signals and gradients passed through many copies of it explode; smaller than 1, they vanish. Careful initialisation (stage 8) keeps them near 1. PCA, next-but-one, is the eigenvectors of a symmetric matrix.""",
  "workedExample": {
    "title": "Eigen-decomposing a symmetric 2×2",
    "problem": "Find the eigenvalues and eigenvectors of $A = \\begin{pmatrix} 2 & 1 \\\\ 1 & 2\\end{pmatrix}$.",
    "steps": [
      "Trace 4, determinant 3. So $\\lambda^2 - 4\\lambda + 3 = 0$, giving $(\\lambda - 3)(\\lambda - 1) = 0$: $\\lambda = 3$ and $\\lambda = 1$.",
      "For $\\lambda = 3$: $A - 3I = \\begin{pmatrix} -1 & 1 \\\\ 1 & -1\\end{pmatrix}$, so $v_1 = (1, 1)$.",
      "For $\\lambda = 1$: $A - I = \\begin{pmatrix} 1 & 1 \\\\ 1 & 1\\end{pmatrix}$, so $v_2 = (1, -1)$.",
      "Check: $v_1 \\cdot v_2 = 0$, orthogonal as promised for a symmetric matrix. Geometrically, $A$ stretches the diagonal direction by 3 and leaves the anti-diagonal unchanged."
    ]
  },
  "fadedExample": {
    "title": "A non-symmetric example",
    "problem": "Find the eigenvalues of $A = \\begin{pmatrix} 4 & 1 \\\\ 2 & 3\\end{pmatrix}$ and the eigenvector for the larger one.",
    "steps": [
      blank("Trace of $A$:", "7"),
      blank("Determinant of $A$:", "10"),
      step("So $\\lambda^2 - 7\\lambda + 10 = 0$, which factors as $(\\lambda - 5)(\\lambda - 2)$."),
      blank("For $\\lambda = 5$, $A - 5I = \\begin{pmatrix} -1 & 1 \\\\ 2 & -2\\end{pmatrix}$. An eigenvector, written `(1, y)`, has $y = $", "1"),
      step("Check: $A(1, 1) = (5, 5) = 5(1, 1)$. ✓"),
    ]
  },
  "practice": [
    M("eg-p1", "Eigenvalues of $\\begin{pmatrix} 3 & 0 \\\\ 0 & -2\\end{pmatrix}$: what is the larger one?", "3",
      hints=["For a diagonal matrix, the eigenvalues are on the diagonal."], solution="3 and −2."),
    M("eg-p4", "$Av = 3v$. What is $A^2 v$ in terms of $v$? Give the coefficient.", "9",
      hints=["Apply $A$ twice."], solution="$A^2 v = A(3v) = 9v$."),
    C("eg-d1",
      "**What it's for:** watching repeated application. Write `apply_n(A, x, n)` that applies `A` to `x` `n` times.",
      """
      import numpy as np

      def apply_n(A, x, n):
          pass
      """,
      """
      import numpy as np
      A = np.array([[2., 1.], [1., 2.]])
      assert np.allclose(apply_n(A, np.array([1., 0.]), 1), [2, 1])
      r = apply_n(A, np.array([1., 0.]), 10)
      assert np.allclose(r, [29525, 29524])
      assert np.allclose(apply_n(A, np.array([1., -1.]), 7), [1, -1])
      """,
      """
      def apply_n(A, x, n):
          for _ in range(n):
              x = A @ x
          return x
      """,
      hints=["A loop that replaces `x` with `A @ x`.", "`for _ in range(n):` repeats `n` times.", "Return `x` after the loop."],
      inputs=[("A", "a 2-D NumPy array of shape `(d, d)`."), ("x", "a 1-D NumPy array of shape `(d,)`."), ("n", "a whole number, 0 or more.")],
      returns="a 1-D NumPy array of shape `(d,)`: $A^n x$.",
      example=("A = np.array([[2., 1.],\n              [1., 2.]])", "apply_n(A, np.array([1., 0.]), 2)", "np.array([5., 4.])"),
      tools=["`for _ in range(n):` runs the body `n` times (`_` means the counter isn't used)."],
      note="**Walkthrough:** after 10 steps `(1, 0)` has become `(29525, 29524)`: huge, and pointing almost exactly along the eigenvector `(1, 1)`. Meanwhile `(1, -1)` never changes.\n\n**Common mistake:** `x @ A` multiplies on the wrong side; it happens to match here because `A` is symmetric, but not in general."),
    C("eg-d2",
      "**What it's for:** testing a candidate. Write `is_eigenvector(A, v)`: does `A` only stretch `v` (same or exactly opposite direction)?",
      """
      import numpy as np

      def is_eigenvector(A, v):
          pass
      """,
      """
      import numpy as np
      A = np.array([[2., 1.], [1., 2.]])
      assert is_eigenvector(A, np.array([1., 1.])) == True
      assert is_eigenvector(A, np.array([1., -1.])) == True
      assert is_eigenvector(A, np.array([1., 0.])) == False
      assert is_eigenvector(np.array([[0., -1.], [1., 0.]]), np.array([1., 0.])) == False
      """,
      """
      def is_eigenvector(A, v):
          Av = A @ v
          lam = (v @ Av) / (v @ v)
          return np.allclose(Av, lam * v)
      """,
      hints=["If `v` is an eigenvector, `A @ v` equals `lam * v` for some number `lam`.", "The best candidate is `lam = (v @ (A @ v)) / (v @ v)` (the projection coefficient from the Vectors lesson).", "Check `np.allclose(A @ v, lam * v)`."],
      inputs=[("A", "a 2-D NumPy array of shape `(d, d)`."), ("v", "a 1-D NumPy array of shape `(d,)`, not all zeros.")],
      returns="`True` if `A @ v` is a multiple of `v`, else `False`.",
      example=("A = np.array([[2., 1.],\n              [1., 2.]])", "is_eigenvector(A, np.array([1., 1.]))", "True"),
      tools=["`np.allclose(a, b)` compares arrays up to rounding."],
      note="**Walkthrough:** `A @ (1, 1) = (3, 3)`, `lam = 6 / 2 = 3`, and `3 · (1, 1) = (3, 3)`. ✓ A 90° rotation turns every vector, so nothing passes.\n\n**Common mistake:** dividing `A @ v` by `v` entry by entry breaks when `v` has a 0 entry."),
    M("eg-p2", "A $3\\times3$ matrix has eigenvalues 1, 2 and 4. What is its determinant?", "8",
      hints=["Eigenvalues multiply to the determinant."], solution="$1 \\cdot 2 \\cdot 4 = 8$."),
    M("eg-p3", "Same matrix: what is its trace?", "7", hints=["Eigenvalues sum to the trace."], solution="$1 + 2 + 4 = 7$."),
    M("eg-p5", "Larger eigenvalue of $\\begin{pmatrix} 1 & 2 \\\\ 2 & 1\\end{pmatrix}$?", "3",
      hints=["Trace 2, determinant −3."], solution="$\\lambda^2 - 2\\lambda - 3 = (\\lambda - 3)(\\lambda + 1)$: 3 and −1."),
    C("eg-d3",
      "**What it's for:** the 2×2 eigenvalue formula in code. Write `eig2(A)` returning both eigenvalues of a 2×2 matrix (largest first), from $\\lambda^2 - (\\text{tr} A)\\lambda + \\det A = 0$. Assume they're real.",
      """
      import numpy as np

      def eig2(A):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(eig2(np.array([[2., 1.], [1., 2.]])), [3, 1])
      assert np.allclose(eig2(np.array([[1., 2.], [2., 1.]])), [3, -1])
      assert np.allclose(eig2(np.array([[2., 5.], [0., 3.]])), [3, 2])
      """,
      """
      def eig2(A):
          t = A[0, 0] + A[1, 1]
          d = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
          root = np.sqrt(t * t - 4 * d)
          return np.array([(t + root) / 2, (t - root) / 2])
      """,
      hints=["Trace `t = A[0, 0] + A[1, 1]`, determinant `d = ad - bc`.", "The quadratic formula: $\\lambda = \\frac{t \\pm \\sqrt{t^2 - 4d}}{2}$.", "Return `[(t + root) / 2, (t - root) / 2]`."],
      inputs=[("A", "a 2-D NumPy array of shape `(2, 2)` with real eigenvalues.")],
      returns="a 1-D NumPy array of shape `(2,)`: the two eigenvalues, larger first.",
      example=("", "eig2(np.array([[2., 1.], [1., 2.]]))", "np.array([3., 1.])"),
      tools=["`np.sqrt(x)` is the square root."],
      note="**Walkthrough:** trace 4, determinant 3: $\\lambda = (4 \\pm \\sqrt{16 - 12})/2 = 3$ or $1$.\n\n**Common mistake:** `+ t` instead of `- t` in the quadratic, or forgetting to divide the whole thing by 2."),
    C("eg-d4",
      "**What it's for:** the tool for symmetric matrices. Write `top_eig(A)` returning `(largest eigenvalue, its eigenvector)` for a symmetric `A`, using `np.linalg.eigh`.",
      """
      import numpy as np

      def top_eig(A):
          pass
      """,
      """
      import numpy as np
      lam, v = top_eig(np.array([[2., 1.], [1., 2.]]))
      assert np.isclose(lam, 3)
      assert np.isclose(abs(v @ np.array([1., 1.]) / np.sqrt(2)), 1), 'direction (1, 1)'
      lam2, v2 = top_eig(np.diag([1., 5., 2.]))
      assert np.isclose(lam2, 5) and np.isclose(abs(v2[1]), 1)
      """,
      """
      def top_eig(A):
          vals, vecs = np.linalg.eigh(A)
          return vals[-1], vecs[:, -1]
      """,
      hints=["`vals, vecs = np.linalg.eigh(A)`.", "`eigh` sorts eigenvalues from smallest to largest.", "Take the last one, and the last **column** of `vecs`."],
      inputs=[("A", "a symmetric 2-D NumPy array of shape `(d, d)`.")],
      returns="a pair: the largest eigenvalue (a number) and a matching unit-length eigenvector (shape `(d,)`; either sign is fine).",
      example=("", "top_eig(np.diag([1., 5.]))[0]", "5.0"),
      tools=["`np.linalg.eigh(A)` returns `(vals, vecs)` for symmetric `A`: eigenvalues in increasing order, eigenvectors as the **columns** of `vecs`."],
      note="**Walkthrough:** eigenvalues come back `[1, 3]`, so the top one is `vals[-1]`, with eigenvector `vecs[:, -1]` ≈ `(0.707, 0.707)`.\n\n**Common mistake:** `vecs[-1]` takes the last *row*, which is not an eigenvector."),
    C("eg-p6",
      r"**What it's for:** the `apply_n` idea turned into an algorithm (Google's original PageRank used it). Write `power_iteration(A, steps=200)` that finds the dominant eigenvalue and eigenvector: start from a random vector, then repeatedly multiply it by `A` and rescale it to length 1. Estimate the eigenvalue with the Rayleigh quotient $v^\top A v$.",
      """
      import numpy as np

      def power_iteration(A, steps=200):
          pass
      """,
      """
      import numpy as np
      lam, v = power_iteration(np.array([[2., 1.], [1., 2.]]))
      assert np.isclose(lam, 3, atol=1e-6), lam
      assert np.isclose(abs(v @ np.array([1, 1]) / np.sqrt(2)), 1, atol=1e-6)
      rng = np.random.default_rng(12); B = rng.normal(size=(6, 6)); S = B @ B.T
      lam2, v2 = power_iteration(S, 2000)
      assert np.isclose(lam2, np.linalg.eigvalsh(S).max(), rtol=1e-6)
      assert np.allclose(S @ v2, lam2 * v2, atol=1e-5)
      """,
      """
      def power_iteration(A, steps=200):
          v = np.random.default_rng(0).normal(size=A.shape[0])
          for _ in range(steps):
              v = A @ v
              v /= np.linalg.norm(v)
          return v @ A @ v, v
      """,
      hints=["Each multiplication grows the component along the top eigenvector fastest.",
             "Normalise every step so the numbers don't overflow."],
      inputs=[('A', 'a square NumPy array of shape `(n, n)` with one eigenvalue larger in absolute value than all the others (the tests use symmetric matrices).'),
              ('steps', 'a Python `int`, how many multiplications to do (default 200).')],
      returns='a tuple `(lam, v)`. `lam` is a float, the eigenvalue largest in absolute value. `v` is a 1-D array of length `n` with length 1 and `A @ v ≈ lam * v` (either sign of `v` is fine).',
      example=('A = np.array([[2., 1.],\n              [1., 2.]])\nlam, v = power_iteration(A)', 'lam', '3.0', 'lam is'),
      tools=['`np.random.default_rng(0).normal(size=n)` makes a random starting vector of length `n`.',
             '`np.linalg.norm(v)` is the length of `v`.',
             r"$v^\top A v$ is `v @ A @ v` in NumPy."]),
    E("eg-p7", "Explain why multiplying a vector by $A$ many times makes it line up with the eigenvector of the largest |eigenvalue|, and connect this to exploding/vanishing gradients.",
      ["Write the vector as a combination of eigenvectors",
       "A^k multiplies each component by lambda_i^k",
       "The largest |lambda| dominates as k grows, so the direction converges to its eigenvector",
       "Repeated multiplication by weights with |lambda| > 1 explodes, < 1 vanishes (as in deep nets / RNNs)"],
      hints=["Expand $v = c_1 v_1 + c_2 v_2$ and apply $A^k$."]),
  ],
  "reviewPool": [
    M("eg-r1", "Eigenvalues of $\\begin{pmatrix} 2 & 5 \\\\ 0 & 3\\end{pmatrix}$: what is the smaller one?", "2",
      hints=["Triangular: read the diagonal."], solution="2 and 3."),
    M("eg-r2", "If $\\lambda = 0$ is an eigenvalue of $A$, what is $\\det A$?", "0",
      hints=["The determinant is the product of eigenvalues."], solution="0, so $A$ is singular."),
    M("eg-r3", "$A = V\\Lambda V^{-1}$ with $\\Lambda = \\text{diag}(2, 0.5)$. What is the larger diagonal entry of $\\Lambda^{10}$?", "1024",
      hints=["Powers act entrywise on a diagonal matrix."], solution="$2^{10} = 1024$ (the other is about 0.001)."),
    M("eg-r4", "A 2-D rotation by 90° has real eigenvectors? Answer `yes` or `no`.", "no",
      hints=["Does any nonzero vector keep its direction under a 90° rotation?"], solution="No: every vector turns. Its eigenvalues are $\\pm i$."),
    C("eg-r5",
      "**What it's for:** fast matrix powers via $A^k = Q\\Lambda^k Q^\\top$. Write `matrix_power_eig(A, k)` computing $A^k$ for a symmetric `A` using `np.linalg.eigh` (so $A = Q\\Lambda Q^\\top$).",
      """
      import numpy as np

      def matrix_power_eig(A, k):
          pass
      """,
      """
      import numpy as np
      A = np.array([[2., 1.], [1., 2.]])
      assert np.allclose(matrix_power_eig(A, 5), np.linalg.matrix_power(A, 5))
      """,
      """
      def matrix_power_eig(A, k):
          lam, Q = np.linalg.eigh(A)
          return (Q * lam**k) @ Q.T
      """,
      hints=["`eigh` returns eigenvalues and orthonormal eigenvectors (columns).", "$Q\\Lambda^k Q^\\top$; `Q * lam**k` scales each column."],
      inputs=[('A', 'a symmetric NumPy array of shape `(n, n)`.'),
              ('k', 'a non-negative Python `int`, the power.')],
      returns='a NumPy array of shape `(n, n)` equal to $A^k$, the matrix `A` multiplied by itself `k` times.',
      example=('A = np.array([[2., 1.],\n              [1., 2.]])', 'matrix_power_eig(A, 2)', 'np.array([[5., 4.], [4., 5.]])'),
      tools=['`lam, Q = np.linalg.eigh(A)` returns the eigenvalues `lam` (shape `(n,)`) and the matching eigenvectors as the columns of `Q`.',
             '`lam ** k` raises every entry to the power `k`.']),
    E("eg-r6", "What's special about the eigenvalues and eigenvectors of a symmetric matrix, and why does that matter for covariance matrices?",
      ["Eigenvalues are real",
       "Eigenvectors for different eigenvalues are orthogonal; you can pick an orthonormal basis",
       "So A = Q Lambda Q^T with Q orthogonal",
       "Covariance matrices are symmetric (and PSD), so they have orthogonal principal directions with nonnegative variances: the basis of PCA"],
      hints=["Spectral theorem."]),
  ],
  "selfExplanation": {
    "prompt": "Explain eigenvectors and eigenvalues: the definition, how to find them for a 2×2, what diagonalisation buys you, and why symmetric matrices are special.",
    "rubric": [
      "Av = lambda v: the direction is unchanged, only scaled",
      "Solve det(A - lambda I) = 0, then find the null space of A - lambda I",
      "A = V Lambda V^{-1} makes powers easy: A^k = V Lambda^k V^{-1}",
      "Symmetric: real eigenvalues, orthogonal eigenvectors (A = Q Lambda Q^T)"
    ]
  }
}
