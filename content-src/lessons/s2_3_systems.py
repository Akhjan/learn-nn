FILE = "lesson-la-systems"
LESSON = {
  "topicID": "la-systems",
  "masteryStreak": 8,
  "resources": [
    R("3Blue1Brown ch. 7: Inverse matrices, column space and null space", "https://www.3blue1brown.com/lessons/inverse-matrices", "watch",
      "Watch first."),
    R("MIT 18.06 lecture 2: Elimination with matrices",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-2-elimination-with-matrices/", "watch"),
    R("MIT 18.06 lecture 3: Multiplication and inverse matrices",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-3-multiplication-and-inverse-matrices/", "watch"),
    R("Mathematics for Machine Learning, ch. 2.1–2.3: Systems of linear equations", "https://mml-book.github.io/book/mml-book.pdf", "read"),
  ],
  "intro": r"""### Why you need this

So far the weights were handed to you. Now flip the question: given apartments and their rents, **which weights explain them?** Suppose a neuron with no bias, rent $= w_1 \cdot \text{area} + w_2 \cdot \text{rooms}$, and two apartments: 50 m² with 2 rooms renting for 1200, and 80 m² with 3 rooms renting for 1900. Two unknowns, two equations. Solving such a **system** is the first step towards training: Least squares (later in this stage) handles the realistic case with more apartments than unknowns.

### The idea, with small numbers

The two equations:

$$50 w_1 + 2 w_2 = 1200 \qquad 80 w_1 + 3 w_2 = 1900$$

**Elimination:** use the first equation to remove $w_1$ from the second. Take $80/50 = 1.6$ times the first away from the second: $(3 - 3.2) w_2 = 1900 - 1920$, so $-0.2 w_2 = -20$ and $w_2 = 100$.

**Back-substitution:** put $w_2 = 100$ into the first: $50 w_1 + 200 = 1200$, so $w_1 = 20$. Each m² is worth 20 and each room 100, exactly lesson 0's neuron.

As matrices, the apartments are the rows of $A$, the weights are $x$, the rents are $b$:

$$\underbrace{\begin{pmatrix} 50 & 2 \\ 80 & 3 \end{pmatrix}}_{A} \underbrace{\begin{pmatrix} w_1 \\ w_2 \end{pmatrix}}_{x} = \underbrace{\begin{pmatrix} 1200 \\ 1900 \end{pmatrix}}_{b}$$

Sometimes there's no unique answer: if apartment 2 were exactly apartment 1 doubled (100 m², 4 rooms), the second equation would add no new information.

### Naming it

| Term | Say it as | Means | In our example |
|---|---|---|---|
| $Ax = b$ | "A x equals b" | a system of linear equations in matrix form | apartments × weights = rents |
| pivot | "pivot" | the number used to clear the entries below it | $50$, then $-0.2$ |
| multiplier | "multiplier" | how many of the pivot row to subtract | $1.6$ |
| $I$ | "the identity" | 1s on the diagonal, 0s elsewhere; $Ix = x$ | |
| $A^{-1}$ | "A inverse" | the matrix that undoes $A$: $A^{-1}A = I$, so $x = A^{-1}b$ | |
| singular | "singular" | no inverse: a zero pivot; no solution or infinitely many | the doubled apartment |

For $2 \times 2$: $\begin{pmatrix} a & b \\ c & d \end{pmatrix}^{-1} = \frac{1}{ad - bc}\begin{pmatrix} d & -b \\ -c & a \end{pmatrix}$, which exists only when $ad - bc \ne 0$. Here $50 \cdot 3 - 2 \cdot 80 = -10$.

### In NumPy

```python
A = np.array([[50., 2.], [80., 3.]]); b = np.array([1200., 1900.])
np.linalg.solve(A, b)        # array([ 20., 100.])
np.linalg.inv(A) @ b         # same, but slower and less accurate: avoid
```

### Where this shows up in a neural network

Training is "find the weights that explain the data". With exactly as many data points as weights it's this lesson; with more (always, in practice) it's Least squares; with nonlinear networks it's gradient descent (stage 5). Singular systems are why duplicated features cause trouble.""",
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
    M("sy-p5", "Solve $2x + y = 3$, $\\;4x + 3y = 7$. What is $y$?", "1",
      hints=["Row 2 minus 2 × row 1."], solution="$y = 7 - 6 = 1$, then $x = 1$."),
    M("sy-p3", "What is $ad - bc$ for $\\begin{pmatrix} 2 & 4 \\\\ 1 & 2 \\end{pmatrix}$, and is it invertible? Just give the number.", "0",
      hints=["$2\\cdot2 - 4\\cdot1$."], solution="0, so it's singular: row 1 is twice row 2."),
    M("sy-p4", "$A^{-1}$ for $A = \\begin{pmatrix} 2 & 0 \\\\ 0 & 5 \\end{pmatrix}$: what is its bottom-right entry?", "0.2", accepted=["1/5"],
      hints=["A diagonal matrix inverts entry by entry."], solution="$1/5$."),
    C("sy-d1",
      "**What it's for:** checking an answer, the habit that catches most mistakes. Write `is_solution(A, x, b)`: does `x` solve $Ax = b$ (up to rounding)?",
      """
      import numpy as np

      def is_solution(A, x, b):
          pass
      """,
      """
      import numpy as np
      A = np.array([[50., 2.], [80., 3.]]); b = np.array([1200., 1900.])
      assert is_solution(A, np.array([20., 100.]), b) == True
      assert is_solution(A, np.array([20., 99.]), b) == False
      """,
      """
      def is_solution(A, x, b):
          return np.allclose(A @ x, b)
      """,
      hints=["Plug `x` in: compute `A @ x`.", "Compare with `b`, allowing for tiny rounding errors.", "`np.allclose(A @ x, b)`."],
      inputs=[("A", "a 2-D NumPy array of shape `(n, n)`."), ("x", "a 1-D NumPy array of shape `(n,)`."), ("b", "a 1-D NumPy array of shape `(n,)`.")],
      returns="`True` if `A @ x` equals `b` up to rounding, else `False`.",
      example=("A = np.array([[50., 2.],\n              [80., 3.]])", "is_solution(A, np.array([20., 100.]), np.array([1200., 1900.]))", "True"),
      tools=["`np.allclose(a, b)` is `True` if every entry matches up to tiny rounding."],
      note="**Walkthrough:** `[50·20 + 2·100, 80·20 + 3·100] = [1200, 1900]`. ✓\n\n**Common mistake:** `(A @ x == b).all()`: exact equality can fail on correct answers because of rounding (e.g. `0.1 + 0.2 != 0.3`)."),
    C("sy-d2",
      "**What it's for:** the 2×2 inverse formula in code. Write `solve2(A, b)` for a 2×2 system using $\\frac{1}{ad - bc}\\begin{pmatrix} d & -b \\\\ -c & a \\end{pmatrix}$, without `np.linalg`.",
      """
      import numpy as np

      def solve2(A, b):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(solve2(np.array([[50., 2.], [80., 3.]]), np.array([1200., 1900.])), [20, 100])
      assert np.allclose(solve2(np.array([[4., 7.], [2., 6.]]), np.array([1., 0.])), [0.6, -0.2])
      assert 'linalg' not in solve2.__code__.co_names
      """,
      """
      def solve2(A, b):
          a, bb = A[0]
          c, d = A[1]
          inv = np.array([[d, -bb], [-c, a]]) / (a * d - bb * c)
          return inv @ b
      """,
      hints=["Unpack the four entries: `a, bb = A[0]` and `c, d = A[1]` (`b` is taken by the right-hand side).", "Build the swapped/negated matrix and divide by `a*d - bb*c`.", "Multiply that inverse by `b`."],
      inputs=[("A", "a 2-D NumPy array of shape `(2, 2)` with $ad - bc \\ne 0$."), ("b", "a 1-D NumPy array of shape `(2,)`.")],
      returns="a 1-D NumPy array of shape `(2,)`: the `x` with `A @ x == b`.",
      example=("A = np.array([[50., 2.],\n              [80., 3.]])", "solve2(A, np.array([1200., 1900.]))", "np.array([20., 100.])"),
      tools=["`a, bb = A[0]` unpacks a row of two numbers into two names."],
      note="**Walkthrough:** $ad - bc = 150 - 160 = -10$; the inverse is $\\frac{1}{-10}\\begin{pmatrix} 3 & -2 \\\\ -80 & 50 \\end{pmatrix}$; times $(1200, 1900)$ gives $(20, 100)$.\n\n**Common mistake:** naming the entry `b` overwrites the right-hand side `b` inside the function."),
    C("sy-d3",
      "**What it's for:** a quick check before solving: does a unique answer exist? Write `invertible2(A)` for a 2×2 matrix.",
      """
      import numpy as np

      def invertible2(A):
          pass
      """,
      """
      import numpy as np
      assert invertible2(np.array([[50., 2.], [80., 3.]])) == True
      assert invertible2(np.array([[50., 2.], [100., 4.]])) == False
      assert invertible2(np.array([[2., 4.], [1., 2.]])) == False
      """,
      """
      def invertible2(A):
          det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
          return not np.isclose(det, 0)
      """,
      hints=["Invertible exactly when $ad - bc \\ne 0$.", "Compute `A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]`.", "Compare with 0 using `np.isclose` (rounding)."],
      inputs=[("A", "a 2-D NumPy array of shape `(2, 2)`.")],
      returns="`True` if $ad - bc$ is not (close to) 0, else `False`.",
      example=("", "invertible2(np.array([[50., 2.], [100., 4.]]))   # apartment 2 = apartment 1 doubled", "False"),
      tools=["`np.isclose(x, 0)` is `True` when `x` is 0 up to rounding."],
      note="**Walkthrough:** the doubled apartment gives $50 \\cdot 4 - 2 \\cdot 100 = 0$: the second row adds no information.\n\n**Common mistake:** `det != 0` can say `True` for `1e-17`, a zero spoiled by rounding."),
    C("sy-d4",
      "**What it's for:** the real tool. Given as many apartments as weights, find the weights that reproduce the rents exactly. Write `exact_weights(X, y)`.",
      """
      import numpy as np

      def exact_weights(X, y):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5]])
      w = exact_weights(X, np.array([1050., 1825., 775.]))
      assert np.allclose(w, [20, 100, -50])
      """,
      """
      def exact_weights(X, y):
          return np.linalg.solve(X, y)
      """,
      hints=["This is $Xw = y$ with `X` square.", "Don't build the inverse.", "`np.linalg.solve(X, y)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(n, n)`: `n` apartments, `n` features; invertible."), ("y", "a 1-D NumPy array of shape `(n,)`: their rents.")],
      returns="a 1-D NumPy array of shape `(n,)`: weights `w` with `X @ w == y`.",
      example=("X = np.array([[50., 2.],\n              [80., 3.]])", "exact_weights(X, np.array([1200., 1900.]))", "np.array([20., 100.])"),
      tools=["`np.linalg.solve(A, b)` solves $Ax = b$ by elimination."],
      note="**Walkthrough:** three apartments, three unknown weights, one exact answer: lesson 0's `(20, 100, -50)`.\n\n**Common mistake:** `np.linalg.solve(y, X)` swaps the roles; the matrix goes first."),
    C("sy-d5",
      "**What it's for:** one round of elimination, vectorised. Write `clear_column0(A)` that subtracts the right multiple of row 0 from every row below it, so column 0 becomes zero under the pivot `A[0, 0]`.",
      """
      import numpy as np

      def clear_column0(A):
          pass
      """,
      """
      import numpy as np
      A = np.array([[1., 2., 1.], [3., 8., 1.], [0., 4., 1.]])
      E = clear_column0(A)
      assert np.allclose(E, [[1, 2, 1], [0, 2, -2], [0, 4, 1]])
      assert np.allclose(A, [[1, 2, 1], [3, 8, 1], [0, 4, 1]]), 'do not change A'
      B = clear_column0(np.array([[2., 1.], [6., 5.]]))
      assert np.allclose(B, [[2, 1], [0, 2]])
      """,
      """
      def clear_column0(A):
          E = A.copy()
          m = E[1:, 0] / E[0, 0]          # one multiplier per lower row, shape (n-1,)
          E[1:] = E[1:] - m[:, None] * E[0]
          return E
      """,
      hints=["The multiplier for row `i` is `A[i, 0] / A[0, 0]`; get all of them at once from `A[1:, 0]`.", "Subtract `multiplier × row 0` from every lower row: make the multipliers a column with `[:, None]` so they broadcast.", "Work on a copy so `A` is unchanged."],
      inputs=[("A", "a 2-D NumPy array of shape `(n, n)` with `A[0, 0] != 0`.")],
      returns="a new 2-D NumPy array of shape `(n, n)`: row 0 unchanged, and each lower row `i` replaced by `A[i] - (A[i, 0] / A[0, 0]) * A[0]`, so column 0 is zero below the pivot.",
      example=("", "clear_column0(np.array([[2., 1.], [6., 5.]]))", "np.array([[2., 1.], [0., 2.]])"),
      tools=["`m[:, None] * row` gives one scaled copy of `row` per multiplier: shape `(n-1, n)`.", "`A.copy()` makes an independent copy."],
      note="**Walkthrough:** multipliers `[3, 0]`; row 1 becomes `[3, 8, 1] - 3·[1, 2, 1] = [0, 2, -2]`; row 2 is unchanged. This is step 1 of the worked example.\n\n**Common mistake:** a loop that updates row 0 too, or forgetting the copy so the caller's matrix changes."),
    C("sy-p6",
      "**What it's for:** the second half of elimination, by hand-rolled code. Write `back_substitute(U, c)` that solves $Ux = c$ when `U` is upper-triangular. One loop over the rows is fine; don't call `np.linalg`.",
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
      '**What it\'s for:** the smallest possible model fit: a line through two points. Write `fit_line(xs, ys)` that finds the line $y = mx + c$ through two points by solving a 2×2 system with `np.linalg.solve`.',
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
