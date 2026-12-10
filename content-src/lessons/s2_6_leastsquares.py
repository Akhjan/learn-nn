FILE = "lesson-la-leastsquares"
LESSON = {
  "topicID": "la-leastsquares",
  "masteryStreak": 3,
  "resources": [
    R("MIT 18.06 lecture 15: Projections onto subspaces",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-15-projections-onto-subspaces/", "watch", "Watch first."),
    R("MIT 18.06 lecture 16: Projection matrices and least squares",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-16-projection-matrices-and-least-squares/", "watch"),
    R("MIT 18.06 lecture 17: Orthogonal matrices and Gram–Schmidt",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-17-orthogonal-matrices-and-gram-schmidt/", "watch", "Optional."),
    R("Mathematics for Machine Learning, ch. 3.8: Orthogonal projections; ch. 9.2 (least squares as regression)", "https://mml-book.github.io/book/mml-book.pdf", "read"),
  ],
  "intro": r"""Usually $Ax = b$ has **no** solution: more equations (data points) than unknowns (parameters), and the data is noisy. **Least squares** picks the $\hat x$ that makes the error as small as possible:

$$\hat x = \arg\min_x \lVert Ax - b\rVert^2$$

Read $\arg\min_x$ as "the $x$ that makes this smallest".

Geometry gives the answer. $A\hat x$ must be the point of the column space closest to $b$, which is the **projection** of $b$ onto $C(A)$. So the error $e = b - A\hat x$ is **orthogonal to every column of $A$**:

$$A^\top (b - A\hat x) = 0 \quad\Longrightarrow\quad A^\top A\, \hat x = A^\top b$$

These are the **normal equations**. When $A$ has independent columns, $A^\top A$ is invertible and

$$\hat x = (A^\top A)^{-1} A^\top b, \qquad P = A(A^\top A)^{-1}A^\top$$

where $P$ projects onto the column space. Projections satisfy $P^2 = P$ (projecting twice changes nothing).

This *is* linear regression. In code, use `np.linalg.lstsq(A, b)`, which is more stable than forming $A^\top A$.

**Orthogonal matrices** $Q$ (orthonormal columns, $Q^\top Q = I$) make all of this trivial: the projection onto their columns is just $QQ^\top b$.""",
  "workedExample": {
    "title": "Fitting a line to three points",
    "problem": "Fit $y = c + m t$ to the points $(0, 6), (1, 0), (2, 0)$ by least squares.",
    "steps": [
      "One equation per point, $c + m t_i = y_i$. So $A = \\begin{pmatrix}1 & 0\\\\ 1 & 1 \\\\ 1 & 2\\end{pmatrix}$, $b = (6, 0, 0)$. Three equations, two unknowns, no exact solution.",
      "$A^\\top A = \\begin{pmatrix} 3 & 3 \\\\ 3 & 5\\end{pmatrix}$ and $A^\\top b = (6, 0)$.",
      "Solve $3c + 3m = 6$, $3c + 5m = 0$. Subtracting: $2m = -6$, so $m = -3$, then $c = 5$.",
      "Best line $y = 5 - 3t$. Predictions $(5, 2, -1)$, errors $e = (1, -2, 1)$. Check: $e$ is orthogonal to both columns: $1 - 2 + 1 = 0$ and $0 - 2 + 2 = 0$. ✓ (Strang uses this example in lecture 16.)"
    ]
  },
  "fadedExample": {
    "title": "The best constant",
    "problem": "Fit a constant $y = c$ to data $b = (1, 2, 6)$ by least squares.",
    "steps": [
      step("One unknown, so $A$ is a column of ones: $A = (1, 1, 1)^\\top$."),
      blank("$A^\\top A = $", "3"),
      blank("$A^\\top b = $", "9"),
      blank("So $\\hat c = $", "3"),
      step("The least-squares constant is the **mean** of the data. Minimising squared error always leads back to the mean."),
    ]
  },
  "practice": [
    M("ls-p1", "Project $b = (1, 2, 3)$ onto the line through $a = (1, 1, 1)$. What is each entry of the projection?", "2",
      hints=["$\\frac{a\\cdot b}{a \\cdot a}a$."], solution="$\\frac{6}{3}(1,1,1) = (2, 2, 2)$."),
    M("ls-p2", "Least-squares slope through the origin, $y = mt$, for points $(1, 2), (2, 3)$?", "1.6", accepted=["8/5"],
      hints=["$A = (1, 2)^\\top$, $b = (2, 3)$, $\\hat m = \\frac{A^\\top b}{A^\\top A}$."], solution="$\\frac{2 + 6}{1 + 4} = 8/5 = 1.6$."),
    M("ls-p3", "$P$ is a projection matrix. What is $P^2 - P$? (Give the number every entry equals.)", "0",
      hints=["Projecting a second time doesn't move anything."], solution="$P^2 = P$, so 0."),
    M("ls-p4", "In the normal equations $A^\\top A \\hat x = A^\\top b$, $A$ is $100 \\times 3$. What size is $A^\\top A$? Write `m x n`.", "3x3",
      accepted=["3 x 3", "(3,3)", "3×3"], hints=["$(3\\times100)(100\\times3)$."], solution="$3 \\times 3$: one row and column per parameter."),
    C("ls-p5",
      'Write `fit_linear(X, y)` that fits a linear model with a bias term by least squares, using `np.linalg.lstsq`.',
      """
      import numpy as np

      def fit_linear(X, y):
          pass
      """,
      """
      import numpy as np
      w = fit_linear(np.array([[0.], [1.], [2.]]), np.array([6., 0., 0.]))
      assert np.allclose(w, [5., -3.]), w
      rng = np.random.default_rng(11)
      X = rng.normal(size=(200, 3)); true = np.array([0.5, 2., -1., 3.])
      y = true[0] + X @ true[1:] + 0.01 * rng.normal(size=200)
      assert np.allclose(fit_linear(X, y), true, atol=0.01)
      """,
      """
      def fit_linear(X, y):
          A = np.column_stack([np.ones(len(X)), X])
          w, *_ = np.linalg.lstsq(A, y, rcond=None)
          return w
      """,
      hints=["Prepend a column of ones for the bias.", "`np.linalg.lstsq(A, y, rcond=None)` returns a tuple; the first element is the solution."],
      inputs=[('X', 'a NumPy array of shape `(N, d)`: `N` samples, each with `d` features.'),
              ('y', 'a NumPy array of shape `(N,)`: the target value of each sample.')],
      returns=r"a NumPy array `w` of length `d + 1`, bias first. Sample `i` is predicted as $w_0 + w_1 X_{i1} + \dots + w_d X_{id}$, and `w` minimises the total squared error $\lVert [\mathbf{1}, X] w - y \rVert^2$, where $[\mathbf{1}, X]$ is `X` with a column of ones put in front.",
      example=('X = np.array([[0.], [1.], [2.]])   # N=3, d=1\ny = np.array([6., 0., 0.])', 'fit_linear(X, y)', 'np.array([5., -3.])'),
      tools=['`np.column_stack([np.ones(N), X])` puts a column of ones in front of `X`.',
             '`np.linalg.lstsq(A, y, rcond=None)` returns a tuple; its first element is the least-squares solution.']),
    C("ls-p6",
      "Write `projection_matrix(A)` returning $P = A(A^\\top A)^{-1}A^\\top$ for `A` with independent columns. Use `np.linalg.solve` rather than `inv`.",
      """
      import numpy as np

      def projection_matrix(A):
          pass
      """,
      """
      import numpy as np
      A = np.array([[1., 0.], [1., 1.], [1., 2.]])
      P = projection_matrix(A)
      assert P.shape == (3, 3)
      assert np.allclose(P @ P, P)
      assert np.allclose(P, P.T)
      assert np.allclose(P @ np.array([6., 0., 0.]), [5., 2., -1.])
      """,
      """
      def projection_matrix(A):
          return A @ np.linalg.solve(A.T @ A, A.T)
      """,
      hints=["$(A^\\top A)^{-1}A^\\top$ is the solution $Z$ of $(A^\\top A) Z = A^\\top$."],
      inputs=[('A', r"a NumPy array of shape `(m, n)` with independent columns, so $A^\top A$ is invertible.")],
      returns=r"a NumPy array of shape `(m, m)`, the projection matrix $P = A(A^\top A)^{-1}A^\top$.",
      example=('A = np.array([[1.], [1.]])', 'projection_matrix(A)', 'np.array([[0.5, 0.5], [0.5, 0.5]])'),
      tools=['`np.linalg.solve(M, R)` returns the `Z` with $MZ = R$; `R` may be a matrix.',
             '`A.T` is the transpose and `@` multiplies matrices.']),
    E("ls-p7", "Derive the normal equations geometrically: why must the error $b - A\\hat x$ be orthogonal to the columns of $A$?",
      ["A x-hat ranges over the column space of A",
       "The closest point in a subspace to b is the orthogonal projection",
       "So the error is perpendicular to the whole column space, i.e. to every column",
       "Writing that as A^T (b - A x-hat) = 0 gives A^T A x-hat = A^T b"],
      hints=["What's the shortest path from a point to a plane?"]),
  ],
  "reviewPool": [
    M("ls-r1", "Least-squares constant fit to the data $(4, 4, 10)$?", "6", hints=["It's the mean."], solution="6."),
    M("ls-r2", "An orthogonal matrix $Q$ satisfies $Q^\\top Q = I$. What is $\\det(Q^\\top Q)$?", "1",
      hints=["Determinant of the identity."], solution="1 (so $\\det Q = \\pm 1$)."),
    M("ls-r3", "Project $b = (3, 4)$ onto the $x$-axis. What's the length of the error vector?", "4",
      hints=["The projection is $(3, 0)$."], solution="Error $(0, 4)$, length 4."),
    C("ls-r4",
      "Write `residual(A, b)` returning the least-squares error vector $e = b - A\\hat x$.",
      """
      import numpy as np

      def residual(A, b):
          pass
      """,
      """
      import numpy as np
      A = np.array([[1., 0.], [1., 1.], [1., 2.]]); b = np.array([6., 0., 0.])
      e = residual(A, b)
      assert np.allclose(e, [1., -2., 1.]); assert np.allclose(A.T @ e, 0)
      """,
      """
      def residual(A, b):
          x, *_ = np.linalg.lstsq(A, b, rcond=None)
          return b - A @ x
      """,
      hints=["Solve for $\\hat x$ with lstsq, then subtract."],
      inputs=[('A', 'a NumPy array of shape `(m, n)`, usually with more rows than columns.'),
              ('b', 'a NumPy array of shape `(m,)`.')],
      returns=r"a NumPy array of shape `(m,)`: $e = b - A\hat x$, where $\hat x$ is the least-squares solution of $Ax \approx b$.",
      example=('A = np.array([[1., 0.],\n              [1., 1.],\n              [1., 2.]])\nb = np.array([6., 0., 0.])', 'residual(A, b)', 'np.array([1., -2., 1.])'),
      tools=[r"`np.linalg.lstsq(A, b, rcond=None)` returns a tuple; its first element is $\hat x$."]),
    E("ls-r5", "How is linear regression the same thing as projecting onto a column space?",
      ["The design matrix A has one column per feature (plus a ones column for bias)",
       "Predictions A w are combinations of those columns, so they lie in C(A)",
       "Minimising squared error picks the point of C(A) closest to the targets y",
       "That closest point is the orthogonal projection of y"],
      hints=["Where do all possible prediction vectors live?"]),
    M("ls-r6", "Fit $y = c + mt$ to $(0, 1), (1, 3), (2, 5)$. What is $m$?", "2",
      hints=["These points are exactly on a line."], solution="They lie on $y = 1 + 2t$, so least squares recovers it exactly: $m = 2$."),
  ],
  "selfExplanation": {
    "prompt": "Explain least squares to a friend who knows what a linear regression is but not the linear algebra. Cover the geometry (projection), the normal equations, and why the residual is orthogonal to the features.",
    "rubric": [
      "Overdetermined system: no exact solution, so minimise squared error",
      "Predictions live in the column space; the best one is the projection of b",
      "Residual is orthogonal to every column, giving A^T A x = A^T b",
      "Connects to regression: columns are features, x are weights"
    ]
  }
}
