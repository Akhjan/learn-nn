FILE = "lesson-la-svd"
LESSON = {
  "topicID": "la-svd",
  "masteryStreak": 3,
  "resources": [
    R("MIT 18.06 lecture 29: Singular value decomposition",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-29-singular-value-decomposition/", "watch", "Watch first."),
    R("MIT 18.06 lecture 31: Change of basis; image compression",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-31-change-of-basis-image-compression/", "watch", "Low-rank approximation in action."),
    R("Mathematics for Machine Learning, ch. 4.5–4.6: SVD and matrix approximation", "https://mml-book.github.io/book/mml-book.pdf", "read"),
    R("NumPy reference: numpy.linalg.svd", "https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html", "read"),
  ],
  "intro": r"""Eigendecomposition needs a square matrix and doesn't always exist. The **singular value decomposition** works for **every** matrix $A$ ($m\times n$):

$$A = U \Sigma V^\top$$

- $V$ ($n\times n$) and $U$ ($m \times m$) are orthogonal: their columns are orthonormal.
- $\Sigma$ is diagonal with **singular values** $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$.

Geometrically: **every linear map is a rotation, then an axis-aligned stretch, then another rotation.** It sends the right-singular vector $v_i$ to $\sigma_i u_i$.

Connection to eigenvalues: $A^\top A = V\Sigma^2 V^\top$. So the $v_i$ are eigenvectors of $A^\top A$ and $\sigma_i = \sqrt{\lambda_i(A^\top A)}$. The number of nonzero $\sigma_i$ is the **rank**.

As a sum of rank-1 pieces, $A = \sum_i \sigma_i u_i v_i^\top$. Keeping only the first $k$ terms gives $A_k$, the **best rank-$k$ approximation** of $A$ (Eckart–Young), with error measured in the **Frobenius norm** $\lVert M \rVert_F^2 = \sum_{ij} M_{ij}^2$ (the sum of every squared entry):

$$\lVert A - A_k \rVert_F^2 = \sigma_{k+1}^2 + \dots + \sigma_r^2$$

That's image compression, PCA, LoRA intuition and the pseudoinverse all in one tool.""",
  "workedExample": {
    "title": "SVD of a simple 2×2",
    "problem": "Find the singular values of $A = \\begin{pmatrix} 3 & 0 \\\\ 4 & 5\\end{pmatrix}$.",
    "steps": [
      "Singular values are square roots of the eigenvalues of $A^\\top A$. Compute $A^\\top A = \\begin{pmatrix} 3 & 4 \\\\ 0 & 5\\end{pmatrix}\\begin{pmatrix} 3 & 0 \\\\ 4 & 5\\end{pmatrix} = \\begin{pmatrix} 25 & 20 \\\\ 20 & 25\\end{pmatrix}$.",
      "Trace 50, determinant $625 - 400 = 225$. So $\\lambda^2 - 50\\lambda + 225 = 0$, giving $\\lambda = 45$ and $\\lambda = 5$.",
      "So $\\sigma_1 = \\sqrt{45} = 3\\sqrt5$ and $\\sigma_2 = \\sqrt5$.",
      "Check: $\\sigma_1\\sigma_2 = 15 = |\\det A|$, and $\\sigma_1^2 + \\sigma_2^2 = 50 = \\sum A_{ij}^2$. Both identities always hold."
    ]
  },
  "fadedExample": {
    "title": "How much does a rank-1 approximation lose?",
    "problem": "A matrix has singular values $(10, 3, 1)$. Compare it to its best rank-1 approximation.",
    "steps": [
      blank("The squared Frobenius norm $\\lVert A \\rVert_F^2 = \\sum \\sigma_i^2 = $", "110"),
      blank("The rank-1 approximation keeps $\\sigma_1$. Its squared error $\\lVert A - A_1\\rVert_F^2 = $", "10"),
      blank("Fraction of $\\lVert A\\rVert_F^2$ kept by $A_1$ (as a decimal, 3 places):", "0.909", tol=0.001),
      step("One rank-1 term keeps about 91% of the \"energy\". When singular values decay fast, low-rank approximations are excellent."),
    ]
  },
  "practice": [
    M("sv-p1", "Singular values of $\\begin{pmatrix} -3 & 0 \\\\ 0 & 2\\end{pmatrix}$: what is $\\sigma_1$?", "3",
      hints=["Singular values are never negative; a sign flip is absorbed into $U$."], solution="3 and 2."),
    M("sv-p2", "A $5\\times 3$ matrix has singular values $(4, 2, 0)$. What is its rank?", "2",
      hints=["Count nonzero singular values."], solution="2."),
    M("sv-p3", "$A^\\top A$ has eigenvalues 16 and 9. What is the largest singular value of $A$?", "4",
      hints=["$\\sigma = \\sqrt\\lambda$."], solution="$\\sqrt{16} = 4$."),
    M("sv-p4", "Singular values $(5, 4, 2, 1)$. Squared Frobenius error of the best rank-2 approximation?", "5",
      hints=["Sum the squares of the dropped singular values."], solution="$2^2 + 1^2 = 5$."),
    C("sv-p5",
      "Write `low_rank(A, k)` returning the best rank-`k` approximation of `A` using `np.linalg.svd(A, full_matrices=False)`.",
      """
      import numpy as np

      def low_rank(A, k):
          pass
      """,
      """
      import numpy as np
      rng = np.random.default_rng(13); A = rng.normal(size=(8, 6))
      A2 = low_rank(A, 2)
      assert A2.shape == A.shape
      assert np.linalg.matrix_rank(A2) == 2
      s = np.linalg.svd(A, compute_uv=False)
      assert np.isclose(np.linalg.norm(A - A2)**2, (s[2:]**2).sum())
      assert np.allclose(low_rank(A, 6), A)
      """,
      """
      def low_rank(A, k):
          U, S, Vt = np.linalg.svd(A, full_matrices=False)
          return (U[:, :k] * S[:k]) @ Vt[:k]
      """,
      hints=["Keep the first `k` columns of `U`, the first `k` singular values and the first `k` rows of `Vt`.",
             "`U[:, :k] * S[:k]` scales each column by its singular value."],
      inputs=[('A', 'a NumPy array of shape `(m, n)`.'),
              ('k', 'a Python `int`, the rank to keep, from 1 to `min(m, n)`.')],
      returns=r"a NumPy array of shape `(m, n)`: $A_k = \sum_{i=1}^{k} \sigma_i u_i v_i^\top$, the best rank-`k` approximation of `A`.",
      example=('A = np.array([[3., 0.],\n              [0., 1.]])', 'low_rank(A, 1)', 'np.array([[3., 0.], [0., 0.]])'),
      tools=[r"`U, S, Vt = np.linalg.svd(A, full_matrices=False)` gives the $u_i$ as the columns of `U`, the singular values `S` (1-D, largest first) and the $v_i^\top$ as the rows of `Vt`."]),
    C("sv-p6",
      "Write `compression_ratio(m, n, k)` returning (numbers stored for a rank-`k` SVD approximation) / (numbers in the full `m × n` matrix). Store `k` columns of `U`, `k` singular values and `k` rows of `Vt`.",
      """
      def compression_ratio(m, n, k):
          pass
      """,
      """
      assert abs(compression_ratio(1000, 1000, 20) - 0.04002) < 1e-9
      assert abs(compression_ratio(10, 10, 10) - 2.1) < 1e-9
      """,
      """
      def compression_ratio(m, n, k):
          return (k * m + k + k * n) / (m * n)
      """,
      hints=["$U_k$ has $mk$ numbers, $V_k^\\top$ has $kn$, plus $k$ singular values."],
      inputs=[('m', 'a Python `int`, the number of rows of the matrix.'),
              ('n', 'a Python `int`, the number of columns.'),
              ('k', 'a Python `int`, the rank kept.')],
      returns='a float: (how many numbers the rank-`k` version stores) ÷ (`m * n`).',
      example=('', 'compression_ratio(10, 10, 1)', '0.21')),
    E("sv-p7", "Describe the geometry of $A = U\\Sigma V^\\top$: what happens to the unit circle under a $2\\times2$ matrix?",
      ["V^T rotates (or reflects) the input so the right-singular vectors align with the axes",
       "Sigma stretches each axis by sigma_i, making an ellipse",
       "U rotates the ellipse into place",
       "The ellipse's semi-axes have lengths sigma_1, sigma_2 along u_1, u_2"],
      hints=["Rotate, stretch, rotate."]),
  ],
  "reviewPool": [
    M("sv-r1", "Singular values of an orthogonal matrix are all equal to:", "1",
      hints=["Orthogonal matrices preserve lengths."], solution="1."),
    M("sv-r2", "$\\sigma_1 = 6$ and $\\sigma_2 = 2$ for a $2\\times 2$ matrix $A$. What is $|\\det A|$?", "12",
      hints=["$|\\det|$ is the product of singular values."], solution="12."),
    M("sv-r3", "$\\lVert A\\rVert_F^2 = 30$ and $\\sigma_1 = 5$ for a rank-2 matrix. What is $\\sigma_2$? Give 3 decimals.", "2.236", tol=0.001,
      hints=["$\\sigma_1^2 + \\sigma_2^2 = 30$."], solution="$\\sqrt5 \\approx 2.236$."),
    C("sv-r4",
      "Write `energy_rank(A, frac)` returning the smallest `k` such that the first `k` singular values hold at least `frac` of $\\sum \\sigma_i^2$.",
      """
      import numpy as np

      def energy_rank(A, frac):
          pass
      """,
      """
      import numpy as np
      A = np.diag([10., 3., 1.])
      assert energy_rank(A, 0.9) == 1
      assert energy_rank(A, 0.95) == 2
      assert energy_rank(A, 1.0) == 3
      """,
      """
      def energy_rank(A, frac):
          s = np.linalg.svd(A, compute_uv=False)
          cum = np.cumsum(s**2) / (s**2).sum()
          return int(np.searchsorted(cum, frac - 1e-12) + 1)
      """,
      hints=["Cumulative sum of squared singular values, divided by the total.", "Find the first index where it reaches `frac`."],
      inputs=[('A', 'a NumPy array of shape `(m, n)`, not all zeros.'),
              ('frac', 'a float between 0 and 1.')],
      returns=r"a Python `int` `k`: the smallest number of leading singular values with $\sigma_1^2 + \dots + \sigma_k^2 \ge \text{frac} \cdot \sum_i \sigma_i^2$.",
      example=('A = np.diag([10., 3., 1.])   # singular values 10, 3, 1', 'energy_rank(A, 0.9)', '1'),
      tools=['`np.linalg.svd(A, compute_uv=False)` returns just the singular values, largest first.',
             '`np.cumsum(a)` gives running totals.']),
    E("sv-r5", "How are the singular values of $A$ related to the eigenvalues of $A^\\top A$? Show why.",
      ["A^T A = V Sigma^T U^T U Sigma V^T = V Sigma^2 V^T",
       "That's an eigendecomposition of the symmetric matrix A^T A",
       "So the columns of V are its eigenvectors",
       "Eigenvalues are sigma_i^2, so sigma_i = sqrt(lambda_i)"],
      hints=["Substitute the SVD into $A^\\top A$ and use $U^\\top U = I$."]),
    M("sv-r6", "A $100 \\times 50$ matrix has how many singular values (counting zeros) in the reduced SVD?", "50",
      hints=["$\\min(m, n)$."], solution="50."),
  ],
  "selfExplanation": {
    "prompt": "Explain the SVD to someone who knows eigenvalues: what the three factors are, the geometric picture, how it relates to $A^\\top A$, and why truncating it gives the best low-rank approximation.",
    "rubric": [
      "A = U Sigma V^T with orthogonal U, V and nonnegative diagonal Sigma; exists for every matrix",
      "Geometric: rotate, stretch along axes, rotate",
      "sigma_i^2 are eigenvalues of A^T A; V holds its eigenvectors",
      "Keeping the top k terms gives the best rank-k approximation, error = sum of dropped sigma^2",
      "An application (compression, PCA, LoRA)"
    ]
  }
}
