FILE = "lesson-la-determinant"
LESSON = {
  "topicID": "la-determinant",
  "masteryStreak": 3,
  "resources": [
    R("3Blue1Brown ch. 6: The determinant", "https://www.3blue1brown.com/lessons/determinant", "watch", "Watch first."),
    R("MIT 18.06 lecture 18: Properties of determinants",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-18-properties-of-determinants/", "watch"),
    R("Mathematics for Machine Learning, ch. 4.1: Determinant and trace", "https://mml-book.github.io/book/mml-book.pdf", "read"),
  ],
  "intro": r"""The **determinant** of a square matrix is the factor by which it scales area (2-D) or volume ($n$-D). The sign says whether it flips orientation.

$$\det\begin{pmatrix} a & b \\ c & d\end{pmatrix} = ad - bc$$

Why $ad - bc$? The unit square maps to the parallelogram spanned by the columns $(a, c)$ and $(b, d)$, and that parallelogram has signed area $ad - bc$.

Properties that do the real work:

- $\det A = 0$ exactly when $A$ squashes space flat, i.e. $A$ is **singular** (dependent columns, rank $< n$).
- $\det(AB) = \det A \cdot \det B$ (scale factors multiply), so $\det(A^{-1}) = 1/\det A$.
- $\det A^\top = \det A$.
- **Triangular** matrix: the product of the diagonal. So after elimination, $\det A = \pm$ (product of pivots), with a minus sign for each row swap.
- Scaling one row by $t$ scales $\det$ by $t$; so $\det(tA) = t^n \det A$ for $n \times n$.

You'll meet determinants again in probability: the density of a multivariate Gaussian contains $\det \Sigma$, and normalising flows track $\log|\det J|$.""",
  "workedExample": {
    "title": "Determinant by elimination",
    "problem": "Find $\\det A$ for $A = \\begin{pmatrix} 2 & 1 & 1 \\\\ 4 & 3 & 3 \\\\ 8 & 7 & 9 \\end{pmatrix}$.",
    "steps": [
      "Subtracting a multiple of one row from another doesn't change the determinant (it's a shear). So eliminate freely.",
      "Row 2 − 2·row 1 = $(0, 1, 1)$. Row 3 − 4·row 1 = $(0, 3, 5)$.",
      "Row 3 − 3·row 2 = $(0, 0, 2)$. Now $U = \\begin{pmatrix} 2 & 1 & 1 \\\\ 0 & 1 & 1 \\\\ 0 & 0 & 2\\end{pmatrix}$, with no row swaps.",
      "$\\det A = \\det U = 2 \\cdot 1 \\cdot 2 = 4$. The product of the pivots."
    ]
  },
  "fadedExample": {
    "title": "Using the product rule",
    "problem": "$A$ and $B$ are $3\\times3$ with $\\det A = 2$ and $\\det B = -3$. Find $\\det(2 A B^{-1})$.",
    "steps": [
      blank("$\\det(B^{-1}) = $", "-1/3", ["-0.3333"], tol=0.001),
      blank("$\\det(A B^{-1}) = \\det A \\cdot \\det B^{-1} = $", "-2/3", ["-0.6667"], tol=0.001),
      blank("Multiplying a $3\\times3$ matrix by 2 scales the determinant by:", "8"),
      blank("So $\\det(2AB^{-1}) = $", "-16/3", ["-5.3333"], tol=0.001),
    ]
  },
  "practice": [
    M("dt-p1", "$\\det\\begin{pmatrix} 3 & 1 \\\\ 2 & 4\\end{pmatrix}$?", "10", hints=["$ad - bc$."], solution="$12 - 2 = 10$."),
    M("dt-p2", "$\\det\\begin{pmatrix} 2 & 6 \\\\ 1 & 3\\end{pmatrix}$?", "0", hints=["$ad - bc$."],
      solution="$6 - 6 = 0$: column 2 is 3 × column 1, so it's singular."),
    M("dt-p3", "A 2-D map has determinant $-2$. A shape of area 5 maps to a shape of what area?", "10",
      hints=["Area scales by $|\\det|$; the sign is orientation."], solution="$5 \\cdot 2 = 10$, flipped."),
    M("dt-p4", "Determinant of the upper-triangular matrix with diagonal $(1, -2, 3, 0.5)$?", "-3",
      hints=["Multiply the diagonal."], solution="$1 \\cdot (-2) \\cdot 3 \\cdot 0.5 = -3$."),
    M("dt-p5", "For which $k$ is $\\begin{pmatrix} 1 & k \\\\ 4 & 8 \\end{pmatrix}$ singular?", "2",
      hints=["Set $ad - bc = 0$."], solution="$8 - 4k = 0$, so $k = 2$."),
    C("dt-p6",
      "Write `det_by_elimination(A)` that computes the determinant of a square matrix by Gaussian elimination with **partial pivoting**: before clearing column `k`, swap row `k` with the row at or below it whose entry in column `k` is largest in absolute value, and flip the sign of the answer for each swap. Don't call `np.linalg.det`.",
      """
      import numpy as np

      def det_by_elimination(A):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(det_by_elimination(np.array([[2., 1, 1], [4, 3, 3], [8, 7, 9]])), 4)
      assert np.isclose(det_by_elimination(np.array([[0., 1], [1, 0]])), -1)
      assert np.isclose(det_by_elimination(np.array([[1., 2], [2, 4]])), 0)
      rng = np.random.default_rng(10); M_ = rng.normal(size=(5, 5))
      assert np.isclose(det_by_elimination(M_), np.linalg.det(M_))
      """,
      """
      def det_by_elimination(A):
          U = A.astype(float).copy()
          n = len(U); sign = 1.0
          for k in range(n):
              p = k + np.argmax(np.abs(U[k:, k]))
              if np.isclose(U[p, k], 0):
                  return 0.0
              if p != k:
                  U[[k, p]] = U[[p, k]]
                  sign = -sign
              U[k+1:] -= np.outer(U[k+1:, k] / U[k, k], U[k])
          return sign * np.prod(np.diag(U))
      """,
      hints=["Row operations 'subtract a multiple of another row' leave det unchanged.",
             "At the end, det = sign × product of the diagonal.",
             "If the best available pivot is 0, the matrix is singular."],
      inputs=[('A', 'a square NumPy array of shape `(n, n)`. It may hold ints, and it may be singular.')],
      returns=r"a float, $\det A$.",
      example=('A = np.array([[2., 1., 1.],\n              [4., 3., 3.],\n              [8., 7., 9.]])', 'det_by_elimination(A)', '4.0'),
      tools=['`A.astype(float).copy()` makes a float copy you can change without touching `A`.',
             '`np.argmax(np.abs(v))` is the index of the entry of `v` with the largest absolute value.',
             '`U[[k, p]] = U[[p, k]]` swaps rows `k` and `p`.',
             '`np.prod(np.diag(U))` multiplies the diagonal entries of `U`.']),
    E("dt-p7", "Explain why $\\det A = 0$ means $A$ is not invertible, using the geometric meaning of the determinant.",
      ["det is the factor by which A scales area/volume",
       "det = 0 means A squashes space into a lower dimension (a line, a plane)",
       "Different inputs then land on the same output, so the map can't be undone",
       "Equivalently the columns are dependent / rank < n"],
      hints=["What does a zero volume scale factor do to a cube?"]),
  ],
  "reviewPool": [
    M("dt-r1", "$\\det\\begin{pmatrix} 0 & -1 \\\\ 1 & 0 \\end{pmatrix}$ (a 90° rotation)?", "1", hints=["$ad - bc$."],
      solution="$0 - (-1) = 1$: rotations preserve area and orientation."),
    M("dt-r2", "$\\det A = 5$ for a $2\\times2$ matrix $A$. What is $\\det(3A)$?", "45", hints=["Each of the 2 rows scales by 3."],
      solution="$3^2 \\cdot 5 = 45$."),
    M("dt-r3", "$\\det A = 4$. What is $\\det(A^{-1})$?", "0.25", accepted=["1/4"], hints=["$\\det A \\cdot \\det A^{-1} = \\det I$."],
      solution="$1/4$."),
    M("dt-r4", "Swapping two rows of a matrix with determinant 7 gives determinant:", "-7",
      hints=["A swap flips orientation."], solution="$-7$."),
    C("dt-r5",
      "Write `parallelogram_area(u, v)` returning the area of the parallelogram spanned by 2-D vectors `u` and `v`.",
      """
      import numpy as np

      def parallelogram_area(u, v):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(parallelogram_area(np.array([2., 0.]), np.array([1., 3.])), 6)
      assert np.isclose(parallelogram_area(np.array([1., 3.]), np.array([2., 0.])), 6)
      """,
      """
      def parallelogram_area(u, v):
          return abs(u[0] * v[1] - u[1] * v[0])
      """,
      hints=["Put the vectors in as columns and take $|\\det|$."],
      inputs=[('u', 'a 1-D NumPy array of length 2, one side `(x, y)` of the parallelogram.'),
              ('v', 'a 1-D NumPy array of length 2, the other side.')],
      returns="a non-negative float, the parallelogram's area.",
      example=('', 'parallelogram_area(np.array([2., 0.]), np.array([1., 3.]))', '6.0'),
      tools=['`abs(x)` is the absolute value.']),
    E("dt-r6", "Why does $\\det(AB) = \\det(A)\\det(B)$ make sense geometrically?",
      ["AB means apply B, then A",
       "B scales volumes by det B, then A scales the result by det A",
       "So the total scale factor is the product",
       "Signs combine too: two flips make no flip"],
      hints=["Think of composition of maps."]),
  ],
  "selfExplanation": {
    "prompt": "Explain what the determinant measures, why it's zero exactly for singular matrices, and how you'd compute it efficiently for a large matrix.",
    "rubric": [
      "Signed scale factor of area/volume; the sign is orientation",
      "det = 0 iff the map flattens space, i.e. dependent columns / not invertible",
      "Compute by elimination: det = ± product of pivots, sign from row swaps",
      "Mentions a property like det(AB) = det A det B"
    ]
  }
}
