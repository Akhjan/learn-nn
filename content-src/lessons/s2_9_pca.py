FILE = "lesson-la-pca"
LESSON = {
  "topicID": "la-pca",
  "masteryStreak": 3,
  "resources": [
    R("Mathematics for Machine Learning, ch. 10: Dimensionality reduction with PCA", "https://mml-book.github.io/book/mml-book.pdf", "read",
      "The anchor for this lesson."),
    R("MIT 18.06 lecture 29: Singular value decomposition",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-29-singular-value-decomposition/", "watch", "Rewatch if the SVD feels shaky."),
    R("Python for Data Analysis, ch. 4: NumPy basics (linear algebra section)", "https://wesmckinney.com/book/numpy-basics.html", "read"),
  ],
  "intro": r"""**Principal component analysis** finds the directions along which data varies most, so you can describe $d$-dimensional points with $k \ll d$ numbers ($\ll$ means "much smaller than").

Given data $X$ ($N$ samples × $d$ features):

1. **Centre** it: subtract the column means, so each feature has mean 0.
2. The **covariance matrix** is $C = \frac{1}{N} X^\top X$ ($d\times d$, symmetric).
3. Its eigenvectors are the **principal components**; its eigenvalues are the **variance** along each.
4. Keep the top $k$ eigenvectors as rows of $W_k$ ($k \times d$) and project: $Z = X W_k^\top$ ($N\times k$).

Why eigenvectors? The variance of the data projected onto a unit vector $w$ is $w^\top C w$, and over unit vectors that's maximised by the top eigenvector of $C$, with maximum value $\lambda_1$.

**In practice, use the SVD of the centred $X$** instead of forming $C$: if $X = U\Sigma V^\top$, then $C = V \frac{\Sigma^2}{N} V^\top$. So the principal components are the rows of $V^\top$, the variances are $\sigma_i^2/N$, and

$$\text{explained variance ratio}_i = \frac{\sigma_i^2}{\sum_j \sigma_j^2}$$

PCA is how people visualise embeddings in 2-D, denoise data, and probe what directions a network's activations use.""",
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
    M("pc-p2", "Covariance matrix eigenvalues are $(6, 3, 1)$. Explained variance ratio of PC1?", "0.6", accepted=["3/5"],
      hints=["$\\lambda_1 / \\sum \\lambda_i$."], solution="$6/10 = 0.6$."),
    M("pc-p3", "Data has $d = 50$ features. You keep $k = 2$ components. What is the shape of $W_k$? Write `m x n`.", "2x50",
      accepted=["2 x 50", "(2,50)", "2×50"], hints=["One row per component, one column per feature."], solution="$2 \\times 50$."),
    M("pc-p4", "$C = \\begin{pmatrix} 9 & 0 \\\\ 0 & 1\\end{pmatrix}$. What is the variance of the data projected onto $w = (0, 1)$?", "1",
      hints=["$w^\\top C w$."], solution="$1$. The direction $(1, 0)$ has variance 9 and is PC1."),
    C("pc-p5",
      'Write `pca(X, k)` that finds the top-`k` principal components of `X` with the SVD and projects the data onto them.',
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
    C("pc-p6",
      'Write `explained_variance_ratio(X)` that returns the explained variance ratio of every principal component.',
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
      'Write `reconstruct(X, k)` that compresses `X` to its top-`k` principal components and maps it back to the original features.',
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
