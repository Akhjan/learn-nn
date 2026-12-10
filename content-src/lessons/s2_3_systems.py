FILE = "lesson-la-systems"
LESSON = {
  "topicID": "la-systems",
  "masteryStreak": 3,
  "resources": [
    R("3Blue1Brown ch. 7: Inverse matrices, column space and null space", "https://www.3blue1brown.com/lessons/inverse-matrices", "watch",
      "Watch first."),
    R("MIT 18.06 lecture 2: Elimination with matrices",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-2-elimination-with-matrices/", "watch"),
    R("MIT 18.06 lecture 3: Multiplication and inverse matrices",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-3-multiplication-and-inverse-matrices/", "watch"),
    R("Mathematics for Machine Learning, ch. 2.1–2.3: Systems of linear equations", "https://mml-book.github.io/book/mml-book.pdf", "read"),
  ],
  "intro": r"""A system of linear equations is one matrix equation $Ax = b$. Two pictures:

- **Row picture:** each equation is a line (plane, hyperplane); the solution is where they all meet.
- **Column picture:** find weights $x$ so that the combination of $A$'s columns equals $b$.

**Gaussian elimination** solves it: subtract multiples of one row from rows below to create zeros under each **pivot**, giving an upper-triangular system, then **back-substitute** from the bottom up.

A square $A$ is **invertible** when elimination finds $n$ nonzero pivots. Then $A^{-1}$ exists, $A^{-1}A = I$ (the **identity** matrix $I$ has 1s on the diagonal and 0s elsewhere, so $Ix = x$), and $x = A^{-1}b$ is the unique solution. For $2 \times 2$:

$$\begin{pmatrix} a & b \\ c & d \end{pmatrix}^{-1} = \frac{1}{ad - bc}\begin{pmatrix} d & -b \\ -c & a \end{pmatrix}$$

If a pivot is zero (and no row swap fixes it), $A$ is **singular**: there's either no solution or infinitely many.

In code, **never form the inverse to solve a system**: `np.linalg.solve(A, b)` is faster and more accurate than `np.linalg.inv(A) @ b`. Also $(AB)^{-1} = B^{-1}A^{-1}$.""",
  "workedExample": {
    "title": "Elimination on a 3×3 system",
    "problem": "Solve $x + 2y + z = 2$, $\\;3x + 8y + z = 12$, $\\;4y + z = 2$.",
    "steps": [
      "Pivot 1 is the 1 in row 1. Row 2 minus $3\\times$ row 1: $2y - 2z = 6$. Row 3 has no $x$, so leave it.",
      "Pivot 2 is the 2 in the new row 2. Row 3 minus $2\\times$ row 2: $(4y + z) - (4y - 4z) = 2 - 12$, so $5z = -10$.",
      "Back-substitute: $z = -2$. Then $2y - 2(-2) = 6$ gives $y = 1$. Then $x + 2(1) + (-2) = 2$ gives $x = 2$.",
      "Pivots were $1, 2, 5$, all nonzero, so $A$ is invertible and $(2, 1, -2)$ is the only solution. (This is Strang's example from lecture 2.)"
    ]
  },
  "fadedExample": {
    "title": "Inverting a 2×2",
    "problem": "Find $A^{-1}$ for $A = \\begin{pmatrix} 4 & 7 \\\\ 2 & 6 \\end{pmatrix}$ and use it to solve $Ax = (1, 0)$.",
    "steps": [
      blank("$ad - bc = $", "10"),
      step("Swap $a$ and $d$, negate $b$ and $c$: $A^{-1} = \\frac{1}{10}\\begin{pmatrix} 6 & -7 \\\\ -2 & 4 \\end{pmatrix}$."),
      blank("$x = A^{-1}(1, 0)$ is the first column of $A^{-1}$. Its first entry is:", "0.6", ["3/5"]),
      blank("Its second entry is:", "-0.2", ["-1/5"]),
      step("Check: $4(0.6) + 7(-0.2) = 1$ and $2(0.6) + 6(-0.2) = 0$. ✓"),
    ]
  },
  "practice": [
    M("sy-p1", "Solve $x + y = 5$, $x - y = 1$. What is $x$?", "3", hints=["Add the equations."], solution="$2x = 6$, so $x = 3$ (and $y = 2$)."),
    M("sy-p2", "In $\\begin{pmatrix} 2 & 1 \\\\ 6 & 5 \\end{pmatrix}$, which multiple of row 1 do you subtract from row 2 to eliminate? (the multiplier)", "3",
      hints=["You need $6 - m\\cdot 2 = 0$."], solution="$m = 3$; the new row 2 is $(0, 2)$."),
    M("sy-p3", "What is $ad - bc$ for $\\begin{pmatrix} 2 & 4 \\\\ 1 & 2 \\end{pmatrix}$, and is it invertible? Just give the number.", "0",
      hints=["$2\\cdot2 - 4\\cdot1$."], solution="0, so it's singular: row 1 is twice row 2."),
    M("sy-p4", "$A^{-1}$ for $A = \\begin{pmatrix} 2 & 0 \\\\ 0 & 5 \\end{pmatrix}$: what is its bottom-right entry?", "0.2", accepted=["1/5"],
      hints=["A diagonal matrix inverts entry by entry."], solution="$1/5$."),
    M("sy-p5", "Solve $2x + y = 3$, $\\;4x + 3y = 7$. What is $y$?", "1",
      hints=["Row 2 minus 2 × row 1."], solution="$y = 7 - 6 = 1$, then $x = 1$."),
    C("sy-p6",
      "Write `back_substitute(U, c)` that solves $Ux = c$ when `U` is upper-triangular. One loop over the rows is fine; don't call `np.linalg`.",
      """
      import numpy as np

      def back_substitute(U, c):
          pass
      """,
      """
      import numpy as np
      U = np.array([[1., 2., 1.], [0., 2., -2.], [0., 0., 5.]]); c = np.array([2., 6., -10.])
      x = back_substitute(U, c)
      assert np.allclose(x, [2., 1., -2.]), x
      rng = np.random.default_rng(8)
      U2 = np.triu(rng.normal(size=(6, 6))) + 3 * np.eye(6); c2 = rng.normal(size=6)
      assert np.allclose(U2 @ back_substitute(U2, c2), c2)
      """,
      """
      def back_substitute(U, c):
          n = len(c)
          x = np.zeros(n)
          for i in range(n - 1, -1, -1):
              x[i] = (c[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]
          return x
      """,
      hints=["Start from the last row: $x_{n-1} = c_{n-1}/U_{n-1,n-1}$.",
             "Row $i$: subtract the already-known terms `U[i, i+1:] @ x[i+1:]`, then divide by the pivot."],
      inputs=[('U', 'a NumPy array of shape `(n, n)`, upper-triangular (all zeros below the diagonal), with no zeros on the diagonal.'),
              ('c', 'a 1-D NumPy array of length `n`.')],
      returns='a 1-D float NumPy array `x` of length `n` with $Ux = c$.',
      example=('U = np.array([[2., 1.],\n              [0., 4.]])\nc = np.array([5., 8.])', 'back_substitute(U, c)', 'np.array([1.5, 2.])'),
      tools=['`np.zeros(n)` makes an array of `n` zeros that you can fill in.',
             '`range(n - 1, -1, -1)` counts down: `n-1, ..., 1, 0`.',
             '`a @ b` is the dot product of two 1-D arrays.']),
    E("sy-p7", "Why is `np.linalg.solve(A, b)` preferred over `np.linalg.inv(A) @ b`?",
      ["solve uses elimination (LU) directly on b, which takes fewer operations",
       "Forming the inverse does extra work (effectively solving n systems)",
       "The explicit inverse is less numerically accurate, especially for ill-conditioned A",
       "Both give the same answer in exact arithmetic"],
      hints=["Compare the work and the rounding error."]),
  ],
  "reviewPool": [
    M("sy-r1", "Solve $3x = 12$, $\\;x + 2y = 10$. What is $y$?", "3", hints=["Find $x$ first."], solution="$x = 4$, $y = 3$."),
    M("sy-r2", "Inverse of $\\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}$: what is its top-left entry?", "-2",
      hints=["$ad - bc = -2$; top-left is $d / (ad-bc)$."], solution="$4/(-2) = -2$."),
    M("sy-r3", "If $A^{-1} = \\begin{pmatrix} 1 & 1 \\\\ 0 & 1 \\end{pmatrix}$, what is $x$ in $Ax = (3, 2)$? Write `(a, b)`.", "(5,2)", accepted=["(5, 2)"],
      hints=["$x = A^{-1} b$."], solution="$(3 + 2, 2) = (5, 2)$."),
    M("sy-r4", "How many solutions does $x + y = 1$, $\\;2x + 2y = 3$ have? Answer `0`, `1` or `infinite`.", "0",
      hints=["Is the second equation a multiple of the first?"], solution="Parallel lines: no solution."),
    C("sy-r5",
      'Write `fit_line(xs, ys)` that finds the line $y = mx + c$ through two points by solving a 2×2 system with `np.linalg.solve`.',
      """
      import numpy as np

      def fit_line(xs, ys):
          pass
      """,
      """
      import numpy as np
      m, c = fit_line(np.array([1., 3.]), np.array([5., 9.]))
      assert np.isclose(m, 2) and np.isclose(c, 3), (m, c)
      """,
      """
      def fit_line(xs, ys):
          A = np.stack([xs, np.ones_like(xs)], axis=1)
          m, c = np.linalg.solve(A, ys)
          return m, c
      """,
      hints=["Each point gives an equation $m x_i + c = y_i$.", "The matrix has rows $(x_i, 1)$."],
      inputs=[('xs', "a NumPy array `[x1, x2]`: the two points' x-coordinates (different from each other)."),
              ('ys', 'a NumPy array `[y1, y2]`: their y-coordinates.')],
      returns='a tuple `(m, c)`: the slope and intercept of the line through $(x_1, y_1)$ and $(x_2, y_2)$.',
      example=('', 'fit_line(np.array([1., 3.]), np.array([5., 9.]))', '(2.0, 3.0)'),
      tools=['`np.linalg.solve(A, b)` returns the `x` with $Ax = b$, for a square matrix `A`.',
             '`np.array([[a, b], [c, d]])` builds a 2×2 matrix from four numbers.']),
    E("sy-r6", "What does it mean for a square matrix to be singular? Describe it in terms of elimination, solutions of Ax = b, and geometry.",
      ["Elimination produces a zero pivot that can't be fixed by a row swap",
       "Ax = b then has no solution or infinitely many, never exactly one",
       "Geometrically the map squashes space into a lower dimension (columns are dependent)",
       "No inverse exists"],
      hints=["Think about the pivots."]),
  ],
  "selfExplanation": {
    "prompt": "Explain how Gaussian elimination solves $Ax = b$, what pivots tell you about whether $A$ is invertible, and why you'd use `solve` rather than `inv` in code.",
    "rubric": [
      "Eliminate below each pivot to get an upper-triangular system",
      "Back-substitute from the last equation upward",
      "n nonzero pivots means invertible and a unique solution; a zero pivot means singular",
      "solve is cheaper and more accurate than forming the inverse"
    ]
  }
}
