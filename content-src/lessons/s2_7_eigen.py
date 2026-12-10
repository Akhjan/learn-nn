FILE = "lesson-la-eigen"
LESSON = {
  "topicID": "la-eigen",
  "masteryStreak": 3,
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
  "intro": r"""Most vectors change direction when a matrix acts on them. An **eigenvector** doesn't: $A$ only stretches it.

$$A v = \lambda v, \qquad v \ne 0$$

The stretch factor $\lambda$ is the **eigenvalue**. To find them, rewrite as $(A - \lambda I)v = 0$. A nonzero solution needs $A - \lambda I$ to be singular:

$$\det(A - \lambda I) = 0$$

For $2 \times 2$ this is $\lambda^2 - (\text{tr} A)\lambda + \det A = 0$, where the **trace** $\text{tr} A$ is the sum of the diagonal entries. In general, **the eigenvalues sum to the trace and multiply to the determinant.**

If $A$ has $n$ independent eigenvectors (columns of $V$, eigenvalues on the diagonal of $\Lambda$; $\text{diag}(a, b)$ means the diagonal matrix with $a, b$ on its diagonal), it **diagonalises**:

$$A = V \Lambda V^{-1}, \qquad A^k = V \Lambda^k V^{-1}$$

So repeated multiplication is dominated by the largest $|\lambda|$. That's why gradients explode or vanish through many layers when weight matrices have eigenvalues far from 1.

**Symmetric** matrices ($A = A^\top$, like covariance matrices) are the best case: real eigenvalues and **orthogonal** eigenvectors, so $A = Q\Lambda Q^\top$. This is the spectral theorem, and it's the engine of PCA.""",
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
    M("eg-p2", "A $3\\times3$ matrix has eigenvalues 1, 2 and 4. What is its determinant?", "8",
      hints=["Eigenvalues multiply to the determinant."], solution="$1 \\cdot 2 \\cdot 4 = 8$."),
    M("eg-p3", "Same matrix: what is its trace?", "7", hints=["Eigenvalues sum to the trace."], solution="$1 + 2 + 4 = 7$."),
    M("eg-p4", "$Av = 3v$. What is $A^2 v$ in terms of $v$? Give the coefficient.", "9",
      hints=["Apply $A$ twice."], solution="$A^2 v = A(3v) = 9v$."),
    M("eg-p5", "Larger eigenvalue of $\\begin{pmatrix} 1 & 2 \\\\ 2 & 1\\end{pmatrix}$?", "3",
      hints=["Trace 2, determinant −3."], solution="$\\lambda^2 - 2\\lambda - 3 = (\\lambda - 3)(\\lambda + 1)$: 3 and −1."),
    C("eg-p6",
      r"Write `power_iteration(A, steps=200)` that finds the dominant eigenvalue and eigenvector: start from a random vector, then repeatedly multiply it by `A` and rescale it to length 1. Estimate the eigenvalue with the Rayleigh quotient $v^\top A v$.",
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
      "Write `matrix_power_eig(A, k)` computing $A^k$ for a symmetric `A` using `np.linalg.eigh` (so $A = Q\\Lambda Q^\\top$).",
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
