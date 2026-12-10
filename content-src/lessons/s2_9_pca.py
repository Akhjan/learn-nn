FILE = "lesson-la-pca"
LESSON = {
  "topicID": "la-pca",
  "masteryStreak": 8,
  "resources": [
    R("Mathematics for Machine Learning, ch. 10: Dimensionality reduction with PCA", "https://mml-book.github.io/book/mml-book.pdf", "read",
      "The anchor for this lesson."),
    R("MIT 18.06 lecture 29: Singular value decomposition",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-29-singular-value-decomposition/", "watch", "Rewatch if the SVD feels shaky."),
    R("Python for Data Analysis, ch. 4: NumPy basics (linear algebra section)", "https://wesmckinney.com/book/numpy-basics.html", "read"),
  ],
  "intro": r"""### Why you need this

You can't look at 784-pixel digit images as points in 784-dimensional space, and even the 3 apartment features are awkward to draw. But data is rarely spread evenly in every direction: bigger apartments tend to have more rooms, so area and rooms move together. **Principal component analysis (PCA)** finds the few directions along which the data actually varies, so you can describe each point with 2 numbers instead of 784, plot it, compress it, or clean noise out of it.

### The idea, with small numbers

Take four apartments' area (tens of m²) and rooms, already **centred** (each column's average subtracted):

| | area | rooms |
|---|---|---|
| a | -2 | -1 |
| b | -1 | -0.5 |
| c | 1 | 0.5 |
| d | 2 | 1 |

Every point lies on the line through $(2, 1)$: in this data, "rooms" is just "area / 2". So one number per apartment, its position along that line, describes everything. That line is the **first principal component**. With real data the points scatter a little around the line, and the second component (at right angles to the first) captures that small leftover spread.

How to find the line: it's the direction $w$ where the points, projected onto $w$, are most spread out (largest **variance**). That turns out to be the top eigenvector of the data's **covariance matrix**, or equivalently the first right-singular vector from the SVD.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| centring | "centring" | subtract each column's average | done above |
| variance | "variance" | average squared distance from the average: how spread out | |
| $C = \frac{1}{N} X^\top X$ | "the covariance matrix" | $d \times d$ table of how features vary together (for centred $X$) | $\begin{pmatrix} 2.5 & 1.25 \\ 1.25 & 0.625 \end{pmatrix}$ |
| principal components | "PCs" | eigenvectors of $C$, largest eigenvalue first; at right angles to each other | PC1 $\propto (2, 1)$ |
| $w^\top C w$ | "w transpose C w" | variance of the data along unit vector $w$; largest for PC1 | |
| $Z = X W_k^\top$ | "Z" | the data in the new coordinates: $N \times k$ | one number per apartment |
| explained variance ratio | | share of the total spread along each PC: $\sigma_i^2 / \sum_j \sigma_j^2$ | PC1: 100% |

### In NumPy

```python
Xc = X - X.mean(axis=0)                 # 1. centre
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
Z = Xc @ Vt[:2].T                       # 2. coordinates on the top 2 PCs: (N, 2)
ratios = s**2 / (s**2).sum()            # 3. how much spread each PC explains
```

Use the SVD of the centred data rather than building $C$: it's more accurate, and the PCs are the rows of `Vt`.

### Where this shows up in a neural network

People use PCA to draw a network's internal representations (thousands of numbers per example) as a 2-D picture, to compress inputs before training, and to find which directions in a model's activations carry meaning.""",
  "workedExample": {
    "title": "PCA on four points by hand",
    "problem": "Points $(2, 2), (-2, -2), (1, -1), (-1, 1)$. Find the first principal component and how much variance it explains.",
    "steps": [
      "The means are already 0, so $X$ is centred.",
      "$X^\\top X$: $\\sum x^2 = 10$, $\\sum y^2 = 10$, $\\sum xy = 4 + 4 - 1 - 1 = 6$. So $C = \\frac14\\begin{pmatrix} 10 & 6 \\\\ 6 & 10\\end{pmatrix} = \\begin{pmatrix} 2.5 & 1.5 \\\\ 1.5 & 2.5\\end{pmatrix}$.",
      "Trace 5, determinant $6.25 - 2.25 = 4$: eigenvalues 4 and 1, with eigenvectors $(1, 1)/\\sqrt2$ and $(1, -1)/\\sqrt2$.",
      "PC1 is the diagonal $(1, 1)/\\sqrt2$, explaining $4/(4+1) = 80\\%$ of the variance. Projected onto it, the four points become $2\\sqrt2, -2\\sqrt2, 0, 0$."
    ]
  },
  "fadedExample": {
    "title": "Explained variance from singular values",
    "problem": "The centred data matrix has singular values $(4, 2, 1)$. How many components do you need to keep 95% of the variance?",
    "steps": [
      blank("Variances are proportional to $\\sigma_i^2$. Their sum is:", "21"),
      blank("Explained ratio of PC1 alone (3 decimals):", "0.762", tol=0.001),
      blank("Explained ratio of PC1 + PC2 (3 decimals):", "0.952", tol=0.001),
      blank("So the number of components needed for 95% is:", "2"),
    ]
  },
  "practice": [
    M("pc-p1", "Why centre the data before PCA? If you don't, PC1 tends to point toward what? Answer `mean` or `noise`.", "mean",
      hints=["Without centring, $X^\\top X$ includes the offset of the data from the origin."],
      solution="Toward the mean: the uncentred second-moment matrix is dominated by the data's offset, not its spread."),
    C("pc-d1",
      "**What it's for:** step 1 of PCA, from the Broadcasting lesson. Write `centre(X)`.",
      """
      import numpy as np

      def centre(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[3., 2.], [4., 2.5], [6., 3.5], [7., 4.]])
      Z = centre(X)
      assert np.allclose(Z, [[-2, -1], [-1, -0.5], [1, 0.5], [2, 1]])
      """,
      """
      def centre(X):
          return X - X.mean(axis=0)
      """,
      hints=["One average per column.", "`X.mean(axis=0)`.", "Subtract it from `X`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`.")],
      returns="a 2-D NumPy array of shape `(N, d)` whose columns average to 0.",
      example=("", "centre(np.array([[3., 2.], [7., 4.]]))", "np.array([[-2., -1.], [2., 1.]])"),
      note="**Walkthrough:** the column averages are `(5, 3)`; subtracting them gives the table in the intro.\n\n**Common mistake:** skipping this step: PC1 then points towards the data's average instead of along its spread."),
    C("pc-d2",
      "**What it's for:** how features vary together. Write `covariance(X)`: centre `X`, then $C = \\frac{1}{N} X_c^\\top X_c$.",
      """
      import numpy as np

      def covariance(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[3., 2.], [4., 2.5], [6., 3.5], [7., 4.]])
      assert np.allclose(covariance(X), [[2.5, 1.25], [1.25, 0.625]])
      R = np.random.default_rng(6).normal(size=(50, 3))
      assert np.allclose(covariance(R), np.cov(R.T, bias=True))
      """,
      """
      def covariance(X):
          Xc = X - X.mean(axis=0)
          return Xc.T @ Xc / len(X)
      """,
      hints=["Centre first.", "`Xc.T @ Xc` is `(d, d)`.", "Divide by `N = len(X)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`.")],
      returns="a 2-D NumPy array of shape `(d, d)`: entry `[j, k]` is the average of (feature `j` − its mean) × (feature `k` − its mean).",
      example=("", "covariance(np.array([[3., 2.], [7., 4.]]))", "np.array([[4., 2.], [2., 1.]])"),
      tools=["`len(X)` is the number of rows `N`."],
      note="**Walkthrough:** the diagonal holds each feature's variance (2.5 for area, 0.625 for rooms); off-diagonal 1.25 is positive because area and rooms rise together.\n\n**Common mistake:** `Xc @ Xc.T` is `(N, N)`: it compares examples, not features."),
    M("pc-p4", "$C = \\begin{pmatrix} 9 & 0 \\\\ 0 & 1\\end{pmatrix}$. What is the variance of the data projected onto $w = (0, 1)$?", "1",
      hints=["$w^\\top C w$."], solution="$1$. The direction $(1, 0)$ has variance 9 and is PC1."),
    C("pc-d3",
      "**What it's for:** measuring spread along any direction. Write `spread_along(C, w)`: the variance along direction `w`, $\\frac{w^\\top C w}{w^\\top w}$ (dividing by $w^\\top w$ lets `w` be any length).",
      """
      import numpy as np

      def spread_along(C, w):
          pass
      """,
      """
      import numpy as np
      C = np.array([[2.5, 1.25], [1.25, 0.625]])
      assert np.isclose(spread_along(C, np.array([2., 1.])), 3.125)
      assert np.isclose(spread_along(C, np.array([1., -2.])), 0)
      assert np.isclose(spread_along(np.diag([9., 1.]), np.array([0., 1.])), 1)
      """,
      """
      def spread_along(C, w):
          return (w @ C @ w) / (w @ w)
      """,
      hints=["`w @ C @ w` is $w^\\top C w$ for a 1-D `w`.", "Divide by `w @ w` to make the length of `w` not matter.", "`(w @ C @ w) / (w @ w)`."],
      inputs=[("C", "a symmetric 2-D NumPy array of shape `(d, d)`: a covariance matrix."), ("w", "a 1-D NumPy array of shape `(d,)`, not all zeros.")],
      returns="a number: the data's variance along the direction of `w`.",
      example=("", "spread_along(np.diag([9., 1.]), np.array([1., 0.]))", "9.0"),
      note="**Walkthrough:** along `(2, 1)` the spread is 3.125, all of it (2.5 + 0.625); along `(1, -2)`, at right angles, it's 0: the points don't vary that way at all.\n\n**Common mistake:** forgetting to divide by `w @ w`: doubling `w` would quadruple the \"spread\"."),
    M("pc-p2", "Covariance matrix eigenvalues are $(6, 3, 1)$. Explained variance ratio of PC1?", "0.6", accepted=["3/5"],
      hints=["$\\lambda_1 / \\sum \\lambda_i$."], solution="$6/10 = 0.6$."),
    M("pc-p3", "Data has $d = 50$ features. You keep $k = 2$ components. What is the shape of $W_k$? Write `m x n`.", "2x50",
      accepted=["2 x 50", "(2,50)", "2×50"], hints=["One row per component, one column per feature."], solution="$2 \\times 50$."),
    C("pc-d4",
      "**What it's for:** the main direction of the data. Write `first_pc(X)`: centre, then return the unit vector of largest spread (the top eigenvector of the covariance).",
      """
      import numpy as np

      def first_pc(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[3., 2.], [4., 2.5], [6., 3.5], [7., 4.]])
      w = first_pc(X)
      assert np.isclose(np.linalg.norm(w), 1)
      assert np.isclose(abs(w @ np.array([2., 1.])) / np.sqrt(5), 1), 'should point along (2, 1)'
      """,
      """
      def first_pc(X):
          Xc = X - X.mean(axis=0)
          C = Xc.T @ Xc / len(X)
          vals, vecs = np.linalg.eigh(C)
          return vecs[:, -1]
      """,
      hints=["Centre and build the covariance (previous drills).", "`np.linalg.eigh(C)` returns eigenvalues smallest first and eigenvectors as columns.", "The last column, `vecs[:, -1]`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`.")],
      returns="a 1-D NumPy array of shape `(d,)` of length 1: the first principal component (either sign).",
      example=("X = np.array([[0., 0.], [2., 0.], [4., 0.]])", "abs(first_pc(X))", "np.array([1., 0.])"),
      tools=["`np.linalg.eigh(C)` returns `(vals, vecs)` for a symmetric matrix, eigenvalues in increasing order."],
      note="**Walkthrough:** PC1 is `(2, 1)/√5 ≈ (0.894, 0.447)`: the size direction, where area and rooms grow together.\n\n**Common mistake:** `vecs[:, 0]` is the direction of *least* spread."),
    C("pc-p5",
      '**What it\'s for:** PCA as one reusable function. Write `pca(X, k)` that finds the top-`k` principal components of `X` with the SVD and projects the data onto them.',
      """
      import numpy as np

      def pca(X, k):
          pass
      """,
      """
      import numpy as np
      X = np.array([[2., 2.], [-2., -2.], [1., -1.], [-1., 1.]]) + np.array([5., -3.])
      W, Z = pca(X, 1)
      assert W.shape == (1, 2) and Z.shape == (4, 1)
      assert np.allclose(np.abs(W[0]), [1/np.sqrt(2)] * 2)
      assert np.allclose(np.abs(Z[:, 0]), [2*np.sqrt(2), 2*np.sqrt(2), 0, 0])
      rng = np.random.default_rng(14)
      Y = rng.normal(size=(300, 5)) @ rng.normal(size=(5, 5))
      W3, Z3 = pca(Y, 3)
      assert np.allclose(W3 @ W3.T, np.eye(3))
      lam = np.sort(np.linalg.eigvalsh(np.cov(Y.T, bias=True)))[::-1]
      assert np.allclose(Z3.var(axis=0), lam[:3])
      """,
      """
      def pca(X, k):
          Xc = X - X.mean(axis=0)
          _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
          W = Vt[:k]
          return W, Xc @ W.T
      """,
      hints=["Centre first.", "The rows of `Vt` from `np.linalg.svd(Xc, full_matrices=False)` are the principal components, in order."],
      inputs=[('X', 'a NumPy array of shape `(N, d)`: `N` samples, each with `d` features. It is not centred yet.'),
              ('k', 'a Python `int`, how many components to keep (`k <= d`).')],
      returns='a tuple `(W, Z)`. `W` has shape `(k, d)`: its rows are the top-`k` principal components, each of length 1, largest variance first. `Z` has shape `(N, k)`: `Z = Xc @ W.T`, where `Xc` is `X` minus its column means.',
      example=("X = np.array([[2., 2.], [-2., -2.], [1., -1.], [-1., 1.]])\nW, Z = pca(X, 1)\n# a component's sign can flip, so compare absolute values", 'np.abs(W)', 'np.array([[0.7071, 0.7071]])'),
      tools=['`X.mean(axis=0)` gives the column means.',
             '`np.linalg.svd(Xc, full_matrices=False)` returns `U, S, Vt`.']),
    C("pc-d5",
      "**What it's for:** the classic use: squash high-dimensional data to 2-D so you can plot it. Write `to_2d(X)` returning every point's coordinates on the top two PCs, using the SVD.",
      """
      import numpy as np

      def to_2d(X):
          pass
      """,
      """
      import numpy as np
      rng = np.random.default_rng(7)
      X = rng.normal(size=(40, 5)) * np.array([5, 3, 1, 0.5, 0.1]) + 10
      Z = to_2d(X)
      assert Z.shape == (40, 2), f'got shape {Z.shape}'
      Xc = X - X.mean(axis=0); U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
      assert np.allclose(np.abs(Z), np.abs(Xc @ Vt[:2].T))
      assert Z[:, 0].var() >= Z[:, 1].var()
      """,
      """
      def to_2d(X):
          Xc = X - X.mean(axis=0)
          U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
          return Xc @ Vt[:2].T
      """,
      hints=["Centre, then `U, s, Vt = np.linalg.svd(Xc, full_matrices=False)`.", "The top two PCs are the first two **rows** of `Vt`: `Vt[:2]`, shape `(2, d)`.", "Project: `Xc @ Vt[:2].T`, shape `(N, 2)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)` with `d >= 2`.")],
      returns="a 2-D NumPy array of shape `(N, 2)`: column 0 is each point's coordinate along PC1, column 1 along PC2.",
      example=("X = np.array([[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]])", "np.abs(to_2d(X))", "np.array([[2., 0.], [0., 0.], [2., 0.]])"),
      tools=["`np.linalg.svd(Xc, full_matrices=False)` returns `U, s, Vt`; the principal components are the rows of `Vt`."],
      note="**Walkthrough:** the rows of `Vt` are unit vectors along the PCs, so `Xc @ Vt[:2].T` takes two dot products per point: its two new coordinates.\n\n**Common mistake:** projecting the *uncentred* `X` shifts every point by a constant; or using `U[:, :2]` without multiplying by `s` gives coordinates on the wrong scale."),
    C("pc-p6",
      '**What it\'s for:** deciding how many components to keep. Write `explained_variance_ratio(X)` that returns the explained variance ratio of every principal component.',
      """
      import numpy as np

      def explained_variance_ratio(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[2., 2.], [-2., -2.], [1., -1.], [-1., 1.]])
      assert np.allclose(explained_variance_ratio(X), [0.8, 0.2])
      assert np.allclose(explained_variance_ratio(X + 10), [0.8, 0.2])
      """,
      """
      def explained_variance_ratio(X):
          s = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
          return s**2 / (s**2).sum()
      """,
      hints=["Centre, take singular values, square, normalise."],
      inputs=[('X', 'a NumPy array of shape `(N, d)`. It is not centred yet.')],
      returns='a 1-D NumPy array of length `min(N, d)`, largest first, summing to 1.',
      example=('X = np.array([[2., 2.], [-2., -2.], [1., -1.], [-1., 1.]])', 'explained_variance_ratio(X)', 'np.array([0.8, 0.2])'),
      tools=['`np.linalg.svd(A, compute_uv=False)` returns just the singular values, largest first.']),
    E("pc-p7", "Explain why the first principal component is the top eigenvector of the covariance matrix.",
      ["The variance of the data projected onto unit vector w is w^T C w",
       "PCA wants the unit w maximising that variance",
       "Writing w in C's orthonormal eigenbasis, w^T C w is a weighted average of eigenvalues",
       "It's largest when all the weight is on the top eigenvalue, i.e. w = top eigenvector, value lambda_1"],
      hints=["Expand $w$ in the eigenvectors of $C$."]),
  ],
  "reviewPool": [
    M("pc-r1", "Singular values of centred data are $(3, 1)$. Explained variance ratio of PC1?", "0.9", accepted=["9/10"],
      hints=["Use $\\sigma^2$, not $\\sigma$."], solution="$9 / 10 = 0.9$."),
    M("pc-r2", "Are principal components orthogonal to each other? Answer `yes` or `no`.", "yes",
      hints=["They're eigenvectors of a symmetric matrix."], solution="Yes."),
    M("pc-r3", "PCA on 784-pixel images keeping 50 components: how many numbers describe each image afterwards?", "50",
      hints=["Each image becomes a row of $Z$."], solution="50."),
    C("pc-r4",
      '**What it\'s for:** seeing what PCA throws away (and denoising). Write `reconstruct(X, k)` that compresses `X` to its top-`k` principal components and maps it back to the original features.',
      """
      import numpy as np

      def reconstruct(X, k):
          pass
      """,
      """
      import numpy as np
      rng = np.random.default_rng(15); X = rng.normal(size=(40, 6)) + 3
      assert np.allclose(reconstruct(X, 6), X)
      R1 = reconstruct(X, 1)
      s = np.linalg.svd(X - X.mean(0), compute_uv=False)
      assert np.isclose(((X - R1)**2).sum(), (s[1:]**2).sum())
      """,
      """
      def reconstruct(X, k):
          mu = X.mean(axis=0)
          _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
          W = Vt[:k]
          return (X - mu) @ W.T @ W + mu
      """,
      hints=["`Z = (X - mu) @ W.T`, then `Z @ W` maps back to feature space.", "Add the mean back at the end."],
      inputs=[('X', 'a NumPy array of shape `(N, d)`. It is not centred yet.'),
              ('k', 'a Python `int`, how many components to keep.')],
      returns=r"a NumPy array of shape `(N, d)`: $\hat X = Z W + \mu$, where $\mu$ is the row of column means, `W` holds the top-`k` components as rows (shape `(k, d)`) and `Z = (X - μ) @ W.T`.",
      example=('X = np.array([[2., 2.], [-2., -2.], [1., -1.], [-1., 1.]])', 'reconstruct(X, 1)', 'np.array([[2., 2.], [-2., -2.], [0., 0.], [0., 0.]])'),
      tools=['`np.linalg.svd(A, full_matrices=False)` returns `U, S, Vt`; the rows of `Vt` are the principal components of a centred `A`.']),
    E("pc-r5", "Why compute PCA from the SVD of the centred data rather than by forming the covariance matrix?",
      ["X = U Sigma V^T gives C = V (Sigma^2 / N) V^T directly",
       "So V's columns are the components and sigma^2/N the variances",
       "Forming X^T X squares the condition number and loses precision",
       "SVD also avoids building a d×d matrix when d is large"],
      hints=["What does $X^\\top X$ do to small singular values numerically?"]),
    M("pc-r6", "Covariance eigenvalues $(5, 3, 1, 1)$. How many components keep at least 80% of the variance?", "2",
      hints=["Total 10; accumulate."], solution="$5/10 = 50\\%$, $8/10 = 80\\%$: 2 components."),
  ],
  "selfExplanation": {
    "prompt": "Walk through PCA from raw data to a 2-D plot: each step, what the principal components and their variances are, and why the SVD is the way to compute it.",
    "rubric": [
      "Centre the data",
      "Principal components = eigenvectors of the covariance matrix, ordered by eigenvalue (variance)",
      "Project onto the top k to get k numbers per sample",
      "Via SVD of centred X: rows of V^T are components, sigma^2 gives variance / explained ratio",
      "Says why: top eigenvector maximises projected variance"
    ]
  }
}
