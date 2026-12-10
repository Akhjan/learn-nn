FILE = "lesson-la-vectors"
LESSON = {
  "topicID": "la-vectors",
  "masteryStreak": 3,
  "resources": [
    R("3Blue1Brown, Essence of Linear Algebra ch. 1: Vectors, what even are they?", "https://www.3blue1brown.com/lessons/vectors", "watch",
      "Watch first, about 10 minutes."),
    R("3Blue1Brown, ch. 9: Dot products and duality", "https://www.3blue1brown.com/lessons/dot-products", "watch"),
    R("Mathematics for Machine Learning, ch. 3.1–3.4: Norms, inner products, lengths, angles", "https://mml-book.github.io/book/mml-book.pdf", "read"),
    R("MIT 18.06 lecture 1: The geometry of linear equations",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-1-the-geometry-of-linear-equations/", "watch"),
  ],
  "intro": r"""A vector $v \in \mathbb{R}^n$ is a list of $n$ numbers. Geometrically it's an arrow from the origin; in ML it's a data point, a word embedding or a row of weights.

**Length (L2 norm):** $\lVert v \rVert = \sqrt{v_1^2 + \dots + v_n^2}$.

**Dot product:** $u \cdot v = \sum_i u_i v_i$. Its geometric meaning:

$$u \cdot v = \lVert u \rVert\, \lVert v \rVert \cos\theta$$

where $\theta$ is the angle between them. So the sign tells you direction: positive means they point roughly the same way, zero means **orthogonal** (perpendicular), negative means roughly opposite.

**Cosine similarity** divides out the lengths: $\cos\theta = \dfrac{u \cdot v}{\lVert u\rVert \lVert v \rVert}$. It's how embedding search compares meanings.

**Projection** of $b$ onto the line through $a$:

$$\text{proj}_a b = \frac{a \cdot b}{a \cdot a}\, a$$

The leftover $b - \text{proj}_a b$ is orthogonal to $a$. An attention score $q \cdot k$ is a dot product: large when query and key point the same way.""",
  "workedExample": {
    "title": "Projecting one vector onto another",
    "problem": "Project $b = (2, 3)$ onto $a = (4, 0)$, and check that the leftover is orthogonal to $a$.",
    "steps": [
      "$a \\cdot b = 4 \\cdot 2 + 0 \\cdot 3 = 8$ and $a \\cdot a = 16$.",
      "The coefficient is $8/16 = 1/2$, so $\\text{proj}_a b = \\tfrac12 (4, 0) = (2, 0)$.",
      "The leftover is $e = b - \\text{proj}_a b = (0, 3)$.",
      "Check: $a \\cdot e = 4 \\cdot 0 + 0 \\cdot 3 = 0$. Orthogonal, as promised: the projection is the closest point to $b$ on the line through $a$."
    ]
  },
  "fadedExample": {
    "title": "Angle between two vectors",
    "problem": "Find the angle between $u = (1, 1, 0)$ and $v = (1, 0, 1)$.",
    "steps": [
      blank("$u \\cdot v = $", "1"),
      blank("$\\lVert u \\rVert = \\sqrt{2}$ and $\\lVert v \\rVert = \\sqrt{2}$, so $\\cos\\theta = $", "0.5", ["1/2"]),
      blank("So $\\theta$ in degrees is:", "60"),
      step("Same recipe in any dimension: one dot product, two norms, one arccos."),
    ]
  },
  "practice": [
    M("v-p1", "What is $\\lVert (3, 4) \\rVert$?", "5", hints=["$\\sqrt{9 + 16}$."], solution="$\\sqrt{25} = 5$."),
    M("v-p2", "Compute $(1, -2, 3) \\cdot (4, 0, -1)$.", "1", hints=["Multiply matching entries and add."],
      solution="$4 + 0 - 3 = 1$."),
    M("v-p3", "For which value of $t$ are $(2, t)$ and $(3, -6)$ orthogonal?", "1",
      hints=["Set the dot product to 0."], solution="$6 - 6t = 0$, so $t = 1$."),
    M("v-p4", "Cosine similarity of $(1, 0)$ and $(1, 1)$? Give 3 decimals.", "0.707", tol=0.001,
      hints=["$\\cos\\theta = \\frac{u\\cdot v}{\\lVert u\\rVert\\lVert v\\rVert}$."], solution="$1/\\sqrt 2 \\approx 0.707$ (45°)."),
    M("v-p5", "Project $b = (3, 1)$ onto $a = (1, 1)$. Give the result as `(x, y)`.", "(2,2)", accepted=["(2, 2)", "[2,2]"],
      hints=["Coefficient $\\frac{a \\cdot b}{a \\cdot a}$."], solution="$\\frac{4}{2} = 2$, so $2(1,1) = (2, 2)$."),
    C("v-p6",
      'Write `cosine_sim_matrix(A, B)` that returns the cosine similarity between every row of `A` and every row of `B`.',
      """
      import numpy as np

      def cosine_sim_matrix(A, B):
          pass
      """,
      """
      import numpy as np
      A = np.array([[1., 0.], [1., 1.]]); B = np.array([[2., 0.], [0., 3.], [-1., -1.]])
      S = cosine_sim_matrix(A, B)
      assert S.shape == (2, 3)
      assert np.allclose(S, [[1, 0, -1/np.sqrt(2)], [1/np.sqrt(2), 1/np.sqrt(2), -1]])
      """,
      """
      def cosine_sim_matrix(A, B):
          An = A / np.linalg.norm(A, axis=1, keepdims=True)
          Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
          return An @ Bn.T
      """,
      hints=["Normalise each row to length 1 first.", "Then all pairwise dot products are one matmul."],
      inputs=[('A', 'a NumPy array of shape `(n, d)`: `n` vectors of length `d`, one per row. No row is all zeros.'),
              ('B', 'a NumPy array of shape `(m, d)`: `m` more vectors of the same length `d`.')],
      returns='a NumPy array of shape `(n, m)`. Entry `[i, j]` is the cosine similarity of row `i` of `A` with row `j` of `B`.',
      example=('A = np.array([[1., 0.]])\nB = np.array([[2., 0.],\n              [0., 3.],\n              [1., 1.]])', 'cosine_sim_matrix(A, B)', 'np.array([[1., 0., 0.7071]])'),
      tools=['`np.linalg.norm(A, axis=1, keepdims=True)` gives the length of each row of `A`, shape `(n, 1)`.',
             '`A @ B.T` computes the dot product of every row of `A` with every row of `B` (the matrix-multiplication lesson explains why).']),
    E("v-p7", "In attention, the score between a query $q$ and key $k$ is $q \\cdot k$. Using the geometric meaning of the dot product, explain what makes a score large, zero or negative.",
      ["q · k = |q||k| cos(theta)",
       "Large when q and k point in similar directions (and are long)",
       "Zero when they are orthogonal",
       "Negative when they point in roughly opposite directions"],
      hints=["Split the dot product into lengths and an angle."]),
  ],
  "reviewPool": [
    M("v-r1", "What is $\\lVert (1, 2, 2) \\rVert$?", "3", hints=["$\\sqrt{1 + 4 + 4}$."], solution="3."),
    M("v-r2", "Compute $(2, 1) \\cdot (-1, 2)$.", "0", hints=["Multiply and add."], solution="$-2 + 2 = 0$: orthogonal."),
    M("v-r3", "The angle between $(1, 0)$ and $(-1, 0)$, in degrees?", "180", hints=["They point in opposite directions."],
      solution="$\\cos\\theta = -1$, so 180°."),
    M("v-r4", "Project $b = (0, 5)$ onto $a = (3, 4)$. What is the coefficient $\\frac{a\\cdot b}{a \\cdot a}$?", "0.8", accepted=["4/5"],
      hints=["$a \\cdot b = 20$ and $a \\cdot a = 25$."], solution="$20/25 = 0.8$."),
    C("v-r5",
      'Write `project(b, a)` that returns the projection of vector `b` onto the line through vector `a`.',
      """
      import numpy as np

      def project(b, a):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(project(np.array([2., 3.]), np.array([4., 0.])), [2., 0.])
      b = np.array([1., 2., 3.]); a = np.array([1., 1., 1.])
      p = project(b, a); assert np.allclose(p, [2., 2., 2.]); assert np.isclose((b - p) @ a, 0)
      """,
      """
      def project(b, a):
          return (a @ b) / (a @ a) * a
      """,
      hints=["$\\frac{a\\cdot b}{a\\cdot a} a$."],
      inputs=[('b', 'a 1-D NumPy array, the vector to project.'),
              ('a', 'a 1-D NumPy array of the same length, not all zeros. It gives the direction of the line.')],
      returns=r"a 1-D NumPy array, $\text{proj}_a b$.",
      example=('', 'project(np.array([2., 3.]), np.array([4., 0.]))', 'np.array([2., 0.])'),
      tools=['`a @ b` is the dot product of two 1-D arrays (the same as `(a * b).sum()`).']),
    E("v-r6", "Why is cosine similarity often better than the raw dot product for comparing embeddings?",
      ["The dot product grows with vector length as well as direction",
       "Cosine similarity divides by both lengths, so it depends only on the angle",
       "So two embeddings with the same direction but different magnitudes score the same",
       "Range is [-1, 1], which makes scores comparable"],
      hints=["What does the dot product depend on besides the angle?"]),
  ],
  "selfExplanation": {
    "prompt": "Explain the dot product two ways, algebraically and geometrically, and use it to explain projection. End with one place it shows up in neural networks.",
    "rubric": [
      "Algebraic: sum of products of matching entries",
      "Geometric: |u||v|cos(theta), with sign meaning direction and 0 meaning orthogonal",
      "Projection formula (a·b / a·a) a, and the leftover is orthogonal to a",
      "An NN example: attention scores, a neuron's weighted sum, or cosine similarity of embeddings"
    ]
  }
}
