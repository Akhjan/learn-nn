FILE = "lesson-la-leastsquares"
LESSON = {
  "topicID": "la-leastsquares",
  "masteryStreak": 8,
  "resources": [
    R("Andrew Ng, Machine Learning Specialization course 1, weeks 1-2: linear regression", "https://www.coursera.org/learn/supervised-machine-learning-regression-and-classification", "watch",
      "Go deeper: the same model, fitted by gradient descent instead of in one step (free to audit)."),
    R("MIT 18.06 lecture 15: Projections onto subspaces",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-15-projections-onto-subspaces/", "watch", "Watch first."),
    R("MIT 18.06 lecture 16: Projection matrices and least squares",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-16-projection-matrices-and-least-squares/", "watch"),
    R("MIT 18.06 lecture 17: Orthogonal matrices and Gram–Schmidt",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-17-orthogonal-matrices-and-gram-schmidt/", "watch", "Optional."),
    R("Mathematics for Machine Learning, ch. 3.8: Orthogonal projections; ch. 9.2 (least squares as regression)", "https://mml-book.github.io/book/mml-book.pdf", "read"),
  ],
  "intro": r"""### Why you need this

Lesson 0 asked: what rent should a 70 m², 3-room apartment 2 km out cost? With 5 apartments and 3 weights (plus a bias) there's no set of weights that fits every rent exactly: too many equations, and real data is noisy. **Least squares** finds the weights that fit *best*, in the sense of the smallest total squared error. This is **linear regression**, the first model in Ng's course, and the answer comes straight out of the projection picture from the Vectors lesson.

### The idea, with small numbers

Use just area, and three apartments: (50 m², 1200), (80 m², 1900), (35 m², 1100). Fit a line rent $= c + m \cdot$ area. No line goes through all three points, so choose $c$ and $m$ to make the **sum of squared errors** as small as possible. The answer is $c \approx 378.6$, $m \approx 18.6$: about 18.6 per m², and the predictions $(1307, 1864, 1029)$ miss by $(-107, 36, 71)$.

Why is that the best? Stack the predictions for all apartments into one arrow $A\hat x$. As $c$ and $m$ vary, that arrow can only reach a flat sheet (the column space of $A$). The rents $b$ stick out of the sheet. The closest point on the sheet to $b$ is its **projection**, so the error arrow $b - A\hat x$ must stand at right angles to the sheet, that is, to every column of $A$. Writing "at right angles to every column" as an equation gives the formula below.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $A$ | "the design matrix" | one row per data point, one column per unknown (a column of 1s for the bias) | rows $(1, 50)$, $(1, 80)$, $(1, 35)$ |
| $\hat x$ | "x-hat" | the best-fit unknowns | $(c, m) \approx (378.6, 18.6)$ |
| $\lVert Ax - b \rVert^2$ | "the squared error" | sum of squared misses | |
| $\arg\min_x$ | "the x that minimises" | the input that makes the expression smallest | $\hat x = \arg\min_x \lVert Ax - b\rVert^2$ |
| $A^\top A \hat x = A^\top b$ | "the normal equations" | error orthogonal to every column; solve this square system for $\hat x$ | a 2×2 system |
| $P = A(A^\top A)^{-1}A^\top$ | "the projection matrix" | sends $b$ to its closest point in the column space; $P^2 = P$ | |

### In NumPy

```python
A = np.array([[1, 50], [1, 80], [1, 35.]]); b = np.array([1200, 1900, 1100.])
x_hat = np.linalg.lstsq(A, b, rcond=None)[0]     # array([378.57, 18.57])
np.linalg.solve(A.T @ A, A.T @ b)                # same, via the normal equations
```

`lstsq` is more accurate than forming $A^\top A$ yourself, so prefer it in real code.

### Where this shows up in a neural network

Least squares with all three features and a bias answers lesson 0's question: about 1693 for the new apartment (you'll compute it in the drills). A network's last layer is often exactly this kind of linear model, and "minimise squared error" is the training goal; networks just can't solve for it in one step, so they use gradient descent (stage 5).""",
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
    C("ls-d1",
      "**What it's for:** every regression starts by building the design matrix. Write `design(x)` that puts a column of 1s (for the intercept $c$) next to the 1-D feature `x`.",
      """
      import numpy as np

      def design(x):
          pass
      """,
      """
      import numpy as np
      A = design(np.array([50., 80., 35.]))
      assert A.shape == (3, 2), f'got shape {A.shape}'
      assert np.allclose(A, [[1, 50], [1, 80], [1, 35]])
      """,
      """
      def design(x):
          return np.stack([np.ones(len(x)), x], axis=1)
      """,
      hints=["Two columns: all 1s, then `x`.", "`np.ones(len(x))` is the first column.", "Join them as columns: `np.stack([...], axis=1)`."],
      inputs=[("x", "a 1-D NumPy array of shape `(N,)`: one feature value per data point.")],
      returns="a 2-D NumPy array of shape `(N, 2)`: row `i` is `[1, x[i]]`.",
      example=("", "design(np.array([50., 80.]))", "np.array([[1., 50.], [1., 80.]])"),
      tools=["`np.stack([a, b], axis=1)` puts two equal-length 1-D arrays side by side as columns."],
      note="**Walkthrough:** row `i` times `(c, m)` gives `c + m·x[i]`, the line's prediction.\n\n**Common mistake:** `np.stack([...])` without `axis=1` stacks them as rows, shape `(2, N)`."),
    C("ls-d2",
      "**What it's for:** the quantity least squares minimises. Write `sq_error(A, x, b)`: $\\lVert Ax - b \\rVert^2$.",
      """
      import numpy as np

      def sq_error(A, x, b):
          pass
      """,
      """
      import numpy as np
      A = np.array([[1, 0], [1, 1], [1, 2.]]); b = np.array([6, 0, 0.])
      assert np.isclose(sq_error(A, np.array([5., -3.]), b), 6)
      assert np.isclose(sq_error(A, np.array([0., 0.]), b), 36)
      """,
      """
      def sq_error(A, x, b):
          r = A @ x - b
          return (r ** 2).sum()
      """,
      hints=["Predictions: `A @ x`.", "Misses: `A @ x - b`.", "Square and add: `((A @ x - b) ** 2).sum()`."],
      inputs=[("A", "a 2-D NumPy array of shape `(N, k)`."), ("x", "a 1-D NumPy array of shape `(k,)`."), ("b", "a 1-D NumPy array of shape `(N,)`.")],
      returns="a number: the sum of the squared entries of `A @ x - b`.",
      example=("A = np.array([[1, 0], [1, 1], [1, 2.]])", "sq_error(A, np.array([5., -3.]), np.array([6, 0, 0.]))", "6.0"),
      note="**Walkthrough:** the worked example's line misses by `(1, -2, 1)`, squares `1 + 4 + 1 = 6`. Any other line gives more.\n\n**Common mistake:** `.mean()` gives the *mean* squared error; it has the same minimiser, but this drill asks for the sum."),
    C("ls-d3",
      "**What it's for:** a fitted line you can read: intercept and slope. Write `fit_line(x, y)` returning `(c, m)` for the least-squares line $y = c + mx$.",
      """
      import numpy as np

      def fit_line(x, y):
          pass
      """,
      """
      import numpy as np
      c, m = fit_line(np.array([0., 1., 2.]), np.array([6., 0., 0.]))
      assert np.isclose(c, 5) and np.isclose(m, -3)
      c, m = fit_line(np.array([50., 80., 35.]), np.array([1200., 1900., 1100.]))
      assert np.isclose(m, 18.5714, atol=1e-3) and np.isclose(c, 378.571, atol=1e-2)
      """,
      """
      def fit_line(x, y):
          A = np.stack([np.ones(len(x)), x], axis=1)
          c, m = np.linalg.lstsq(A, y, rcond=None)[0]
          return c, m
      """,
      hints=["Build the design matrix `[1, x]` (previous drill).", "`np.linalg.lstsq(A, y, rcond=None)[0]` returns the best `(c, m)`.", "Unpack and return them."],
      inputs=[("x", "a 1-D NumPy array of shape `(N,)`, not all equal."), ("y", "a 1-D NumPy array of shape `(N,)`.")],
      returns="a pair `(c, m)`: intercept and slope of the least-squares line.",
      example=("", "fit_line(np.array([0., 1., 2.]), np.array([6., 0., 0.]))", "(5.0, -3.0)"),
      tools=["`np.linalg.lstsq(A, b, rcond=None)` returns several things; element `[0]` is the best-fit `x`."],
      note="**Walkthrough:** design matrix, then `lstsq`. For the apartments: about 378.6 + 18.6 per m².\n\n**Common mistake:** forgetting the column of 1s forces the line through the origin (no intercept)."),
    C("ls-d4",
      "**What it's for:** the formula from the picture. Write `normal_solve(A, b)` that solves the normal equations $A^\\top A \\hat x = A^\\top b$.",
      """
      import numpy as np

      def normal_solve(A, b):
          pass
      """,
      """
      import numpy as np
      A = np.array([[1, 0], [1, 1], [1, 2.]]); b = np.array([6, 0, 0.])
      assert np.allclose(normal_solve(A, b), [5, -3])
      rng = np.random.default_rng(4); A2 = rng.normal(size=(20, 3)); b2 = rng.normal(size=20)
      assert np.allclose(normal_solve(A2, b2), np.linalg.lstsq(A2, b2, rcond=None)[0])
      """,
      """
      def normal_solve(A, b):
          return np.linalg.solve(A.T @ A, A.T @ b)
      """,
      hints=["Left side matrix: `A.T @ A`, shape `(k, k)`.", "Right side: `A.T @ b`, shape `(k,)`.", "`np.linalg.solve(A.T @ A, A.T @ b)`."],
      inputs=[("A", "a 2-D NumPy array of shape `(N, k)` with independent columns."), ("b", "a 1-D NumPy array of shape `(N,)`.")],
      returns="a 1-D NumPy array of shape `(k,)`: the least-squares $\\hat x$.",
      example=("A = np.array([[1, 0], [1, 1], [1, 2.]])", "normal_solve(A, np.array([6, 0, 0.]))", "np.array([5., -3.])"),
      tools=["`np.linalg.solve(M, v)` solves the square system $Mx = v$."],
      note="**Walkthrough:** `A.T @ A = [[3, 3], [3, 5]]`, `A.T @ b = [6, 0]`, solution `(5, -3)`, as in the worked example.\n\n**Common mistake:** `np.linalg.solve(A, b)` fails: `A` isn't square."),
    C("ls-p5",
      '**What it\'s for:** linear regression on any number of features, the general version of `predict_new`. Write `fit_linear(X, y)` that fits a linear model with a bias term by least squares, using `np.linalg.lstsq`.',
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
    C("ls-d5",
      "**What it's for:** lesson 0's question, answered with real fitted weights. Write `predict_new(X, y, x_new)`: fit rent $= w \\cdot x + b$ to all apartments by least squares (with a bias), then predict `x_new`.",
      """
      import numpy as np

      def predict_new(X, y, x_new):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      y = np.array([1200, 1900, 1100, 2300, 1500.])
      assert np.isclose(predict_new(X, y, np.array([70, 3, 2.0])), 1692.71, atol=0.05)
      """,
      """
      def predict_new(X, y, x_new):
          A = np.concatenate([X, np.ones((len(X), 1))], axis=1)   # bias column
          w = np.linalg.lstsq(A, y, rcond=None)[0]
          return np.append(x_new, 1) @ w
      """,
      hints=["Add a column of 1s to `X` so the last weight is the bias (the Stacking lesson's bias trick).", "`w = np.linalg.lstsq(A, y, rcond=None)[0]` has 4 entries.", "Append a 1 to `x_new` and dot it with `w`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`: the known apartments."), ("y", "a 1-D NumPy array of shape `(N,)`: their rents."), ("x_new", "a 1-D NumPy array of shape `(d,)`: the new apartment.")],
      returns="a number: the least-squares model's predicted rent for `x_new`.",
      example=("X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5],\n              [120, 4, 6.0], [65, 2, 2.0]])\ny = np.array([1200, 1900, 1100, 2300, 1500.])", "round(predict_new(X, y, np.array([70, 3, 2.0])))", "1693"),
      tools=["`np.append(v, 1)` returns `v` with a 1 on the end."],
      note="**Walkthrough:** the fitted weights are about 16.6 per m², 76.9 per room, −77.7 per km and a bias of 455.9, giving about 1693 for the new apartment. These are *learned* weights, unlike lesson 0's made-up ones.\n\n**Common mistake:** forgetting the bias column forces rent to be 0 for a 0 m² apartment at the centre, which skews every weight."),
    C("ls-p6",
      "**What it's for:** the projection picture as a matrix you can apply to any `b`. Write `projection_matrix(A)` returning $P = A(A^\\top A)^{-1}A^\\top$ for `A` with independent columns. Use `np.linalg.solve` rather than `inv`.",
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
      "**What it's for:** the misses that are left after the best fit (always at right angles to the columns). Write `residual(A, b)` returning the least-squares error vector $e = b - A\\hat x$.",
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
