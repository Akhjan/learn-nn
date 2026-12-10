FILE = "lesson-la-vectors"
LESSON = {
  "topicID": "la-vectors",
  "masteryStreak": 8,
  "resources": [
    R("3Blue1Brown, Essence of Linear Algebra ch. 1: Vectors, what even are they?", "https://www.3blue1brown.com/lessons/vectors", "watch",
      "Watch first, about 10 minutes."),
    R("3Blue1Brown, ch. 9: Dot products and duality", "https://www.3blue1brown.com/lessons/dot-products", "watch"),
    R("Mathematics for Machine Learning, ch. 3.1–3.4: Norms, inner products, lengths, angles", "https://mml-book.github.io/book/mml-book.pdf", "read"),
    R("MIT 18.06 lecture 1: The geometry of linear equations",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-1-the-geometry-of-linear-equations/", "watch"),
  ],
  "intro": r"""### Why you need this

Stage 1 treated an apartment as a row of numbers. Stage 2 adds the picture: each row is a **point**, or an **arrow** from the origin, in a space with one direction per feature. Pictures answer questions numbers alone don't: which apartments are similar? What pattern is a neuron looking for? Why does nearest neighbour work? The tools are length, the dot product (which you already compute in every neuron) and the angle between two arrows.

### The idea, with small numbers

Keep just two features so we can draw it: area in tens of m² and rooms. Apartment 0 is $u = (5, 2)$, apartment 1 is $v = (8, 3)$: two arrows from $(0, 0)$.

- **Length**, by Pythagoras: $\sqrt{5^2 + 2^2} = \sqrt{29} \approx 5.39$.
- **Dot product**: multiply matching entries and add: $5 \cdot 8 + 2 \cdot 3 = 46$. This is what a neuron does with its weights.
- **Angle**: the dot product equals length × length × $\cos$(angle). Here $46 / (5.39 \times 8.54) \approx 0.999$: the arrows point almost the same way. Same *kind* of apartment (a similar mix of area to rooms), just different sizes.
- A dot product of **0** means the arrows are at right angles (**orthogonal**): $(1, 0) \cdot (0, 1) = 0$.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $v \in \mathbb{R}^n$ | "v in R n" | $v$ is a list of $n$ real numbers | $u \in \mathbb{R}^2$ |
| $v_i$ | "v sub i" | entry $i$ of $v$ (maths counts from 1) | $u_1 = 5$ |
| $\lVert v \rVert = \sqrt{v_1^2 + \dots + v_n^2}$ | "the norm of v", its length | how long the arrow is | $\lVert u \rVert \approx 5.39$ |
| $u \cdot v = \sum_i u_i v_i$ | "u dot v" | multiply matching entries, add up | $46$ |
| $\theta$, $\cos\theta = \frac{u \cdot v}{\lVert u \rVert \lVert v \rVert}$ | "theta", "cos theta" | the angle between them; $\cos\theta$ is the **cosine similarity**: 1 same direction, 0 right angle, -1 opposite | $\approx 0.999$ |
| $\text{proj}_a b = \frac{a \cdot b}{a \cdot a} a$ | "the projection of b onto a" | the shadow of $b$ on the line through $a$ | |

The **projection** is the point on the line through $a$ closest to $b$; what's left over, $b - \text{proj}_a b$, is at right angles to $a$. You'll meet it again in Least squares.

### In NumPy

```python
u = np.array([5., 2.]); v = np.array([8., 3.])
np.sqrt((u ** 2).sum())        # 5.385, also np.linalg.norm(u)
u @ v                          # 46.0, the dot product
(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))   # 0.9989, cosine similarity
```

### Where this shows up in a neural network

A neuron's weighted sum $w \cdot x$ is large when the input points in the same direction as the weights: the weights are the pattern the neuron looks for. Search over word or image embeddings ranks by cosine similarity. Attention (stage 9) scores are dot products.""",
  "workedExample": {
    "title": "Projecting one vector onto another",
    "problem": "Project $b = (2, 3)$ onto $a = (4, 0)$, and check that the leftover is orthogonal to $a$.",
    "steps": [
      "$a \\cdot b = 4 \\cdot 2 + 0 \\cdot 3 = 8$ and $a \\cdot a = 16$.",
      "The coefficient is $8/16 = 1/2$, so $\\text{proj}_a b = \\tfrac12 (4, 0) = (2, 0)$.",
      "The leftover is $e = b - \\text{proj}_a b = (0, 3)$.",
      "Check: $a \\cdot e = 4 \\cdot 0 + 0 \\cdot 3 = 0$. Orthogonal, as promised: the projection is the closest point to $b$ on the line through $a$. In Least squares, a model's best fit is exactly this kind of shadow."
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
    C("v-d1",
      "**What it's for:** the length of an arrow, from the formula (no `np.linalg`). Write `length(v)`.",
      """
      import numpy as np

      def length(v):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(length(np.array([3., 4.])), 5)
      assert np.isclose(length(np.array([1., 2., 2.])), 3)
      assert 'norm' not in length.__code__.co_names, 'use the formula'
      """,
      """
      def length(v):
          return np.sqrt((v ** 2).sum())
      """,
      hints=["Square every entry.", "Add them up.", "Take the square root: `np.sqrt((v ** 2).sum())`."],
      inputs=[("v", "a 1-D NumPy array of `n` numbers.")],
      returns="a number: $\\sqrt{v_1^2 + \\dots + v_n^2}$.",
      example=("", "length(np.array([3., 4.]))", "5.0"),
      tools=["`np.sqrt(x)` is the square root."],
      note="**Walkthrough:** Pythagoras in any number of dimensions: square, sum, root.\n\n**Common mistake:** `np.sqrt(v).sum()` takes roots first, which is a different number."),
    C("v-d2",
      "**What it's for:** the dot product from its definition, the core of every neuron. Write `dot(u, v)` without `@` or `np.dot`.",
      """
      import numpy as np

      def dot(u, v):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(dot(np.array([5., 2.]), np.array([8., 3.])), 46)
      assert np.isclose(dot(np.array([1., -2., 3.]), np.array([4., 0., -1.])), 1)
      assert 'dot' not in dot.__code__.co_names and 'matmul' not in dot.__code__.co_names
      """,
      """
      def dot(u, v):
          return (u * v).sum()
      """,
      hints=["Multiply matching entries.", "`u * v` does that for every entry.", "Then `.sum()`."],
      inputs=[("u", "a 1-D NumPy array of `n` numbers."), ("v", "a 1-D NumPy array of `n` numbers.")],
      returns="a number: $\\sum_i u_i v_i$.",
      example=("", "dot(np.array([5., 2.]), np.array([8., 3.]))", "46.0"),
      tools=["`u * v` multiplies matching entries."],
      note="**Walkthrough:** `[40, 6]` summed is 46.\n\n**Common mistake:** `u * v` alone returns the list of products, not their sum."),
    M("v-p3", "For which value of $t$ are $(2, t)$ and $(3, -6)$ orthogonal?", "1",
      hints=["Set the dot product to 0."], solution="$6 - 6t = 0$, so $t = 1$."),
    M("v-p4", "Cosine similarity of $(1, 0)$ and $(1, 1)$? Give 3 decimals.", "0.707", tol=0.001,
      hints=["$\\cos\\theta = \\frac{u\\cdot v}{\\lVert u\\rVert\\lVert v\\rVert}$."], solution="$1/\\sqrt 2 \\approx 0.707$ (45°)."),
    C("v-d3",
      "**What it's for:** keeping only the direction of an arrow. Write `unit(v)` that scales `v` to length 1.",
      """
      import numpy as np

      def unit(v):
          pass
      """,
      """
      import numpy as np
      r = unit(np.array([3., 4.]))
      assert np.allclose(r, [0.6, 0.8])
      assert np.isclose(np.linalg.norm(unit(np.array([5., 2., 7.]))), 1)
      """,
      """
      def unit(v):
          return v / np.linalg.norm(v)
      """,
      hints=["Divide by the length.", "`np.linalg.norm(v)` is the length.", "`v / np.linalg.norm(v)`."],
      inputs=[("v", "a 1-D NumPy array, not all zeros.")],
      returns="a 1-D NumPy array pointing the same way as `v`, with length 1.",
      example=("", "unit(np.array([3., 4.]))", "np.array([0.6, 0.8])"),
      tools=["`np.linalg.norm(v)` is the length of `v`, the same as your `length` drill."],
      note="**Walkthrough:** dividing every entry by 5 shrinks the arrow to length 1 without turning it.\n\n**Common mistake:** dividing by `v.sum()` (7 here) gives `[0.43, 0.57]`, whose length is not 1."),
    C("v-d4",
      "**What it's for:** \"how alike are these two?\", ignoring size. Write `cosine(u, v)`: their cosine similarity.",
      """
      import numpy as np

      def cosine(u, v):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(cosine(np.array([1., 0.]), np.array([1., 1.])), 1 / np.sqrt(2))
      assert np.isclose(cosine(np.array([2., 0.]), np.array([5., 0.])), 1)
      assert np.isclose(cosine(np.array([1., 0.]), np.array([0., 3.])), 0)
      """,
      """
      def cosine(u, v):
          return (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
      """,
      hints=["Dot product on top.", "Product of the two lengths underneath.", "`(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))`."],
      inputs=[("u", "a 1-D NumPy array, not all zeros."), ("v", "a 1-D NumPy array of the same length, not all zeros.")],
      returns="a number from -1 to 1: $\\frac{u \\cdot v}{\\lVert u\\rVert\\,\\lVert v\\rVert}$.",
      example=("", "cosine(np.array([5., 2.]), np.array([8., 3.]))", "0.99892"),
      tools=["`u @ v` is the dot product of two 1-D arrays."],
      note="**Walkthrough:** `46 / (5.385 × 8.544) ≈ 0.999`.\n\n**Common mistake:** missing brackets: `u @ v / np.linalg.norm(u) * np.linalg.norm(v)` multiplies by the second length instead of dividing."),
    C("v-d5",
      "**What it's for:** the angle in degrees, for intuition. Write `angle_deg(u, v)`.",
      """
      import numpy as np

      def angle_deg(u, v):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(angle_deg(np.array([1., 1., 0.]), np.array([1., 0., 1.])), 60)
      assert np.isclose(angle_deg(np.array([1., 0.]), np.array([-1., 0.])), 180)
      assert np.isclose(angle_deg(np.array([1., 2.]), np.array([2., 4.])), 0, atol=1e-5)
      """,
      """
      def angle_deg(u, v):
          c = (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
          return np.degrees(np.arccos(np.clip(c, -1, 1)))
      """,
      hints=["Start from the cosine.", "`np.arccos` turns a cosine back into an angle (in radians).", "`np.degrees` converts radians to degrees; clip the cosine to [-1, 1] first so rounding can't break `arccos`."],
      inputs=[("u", "a 1-D NumPy array, not all zeros."), ("v", "a 1-D NumPy array of the same length, not all zeros.")],
      returns="a number from 0 to 180: the angle between `u` and `v` in degrees.",
      example=("", "angle_deg(np.array([1., 0.]), np.array([0., 2.]))", "90.0"),
      tools=["`np.arccos(c)` is the angle whose cosine is `c`, in radians.", "`np.degrees(r)` converts radians to degrees.", "`np.clip(c, -1, 1)` keeps `c` in range (rounding can give 1.0000000002)."],
      note="**Walkthrough:** cosine first, then undo the cosine, then convert units.\n\n**Common mistake:** skipping the clip: for parallel vectors rounding may give a cosine just above 1, and `arccos` returns `nan`."),
    M("v-p5", "Project $b = (3, 1)$ onto $a = (1, 1)$. Give the result as `(x, y)`.", "(2,2)", accepted=["(2, 2)", "[2,2]"],
      hints=["Coefficient $\\frac{a \\cdot b}{a \\cdot a}$."], solution="$\\frac{4}{2} = 2$, so $2(1,1) = (2, 2)$."),
    C("v-d6",
      "**What it's for:** similarity search: find the known example pointing most nearly the same way as a new one (how embedding search works). Write `most_similar(X, x)` returning the **row number**.",
      """
      import numpy as np

      def most_similar(X, x):
          pass
      """,
      """
      import numpy as np
      X = np.array([[5., 2.], [8., 3.], [3.5, 1.], [12., 4.]])
      assert most_similar(X, np.array([10., 4.])) == 0
      assert most_similar(X, np.array([7., 2.])) == 2
      """,
      """
      def most_similar(X, x):
          sims = (X @ x) / (np.linalg.norm(X, axis=1) * np.linalg.norm(x))
          return sims.argmax()
      """,
      hints=["Cosine similarity of every row with `x` at once: `X @ x` gives all the dot products.", "`np.linalg.norm(X, axis=1)` gives every row's length.", "Divide, then `.argmax()`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`: no row is all zeros."), ("x", "a 1-D NumPy array of shape `(d,)`, not all zeros.")],
      returns="a whole number: the row `i` with the highest cosine similarity to `x`.",
      example=("X = np.array([[5., 2.],\n              [3.5, 1.]])", "most_similar(X, np.array([7., 2.]))", "1"),
      tools=["`np.linalg.norm(X, axis=1)` gives the length of each row, shape `(N,)`.", "`a.argmax()` is the position of the largest entry."],
      note="**Walkthrough:** `(10, 4)` has the same 5:2 mix as row 0 (just bigger), so its cosine with row 0 is exactly 1.\n\n**Common mistake:** ranking by the raw dot product favours long rows: row 3, the biggest apartment, would win instead."),
    C("v-p6",
      "**What it's for:** similarity search for many queries at once. Write `cosine_sim_matrix(A, B)` that returns the cosine similarity between every row of `A` and every row of `B`.",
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
    E("v-p7", "A neuron computes $w \\cdot x + b$. Using the geometric meaning of the dot product, explain which inputs $x$ make $w \\cdot x$ large, zero or negative, and what that says about what the weights $w$ \"look for\".",
      ["w · x = |w||x| cos(theta)",
       "Large when x points in a similar direction to w (and is long)",
       "Zero when x is orthogonal to w",
       "Negative when x points roughly opposite to w",
       "So w is the pattern the neuron responds to most strongly"],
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
      '**What it\'s for:** the shadow of one arrow on another, used in Least squares. Write `project(b, a)` that returns the projection of vector `b` onto the line through vector `a`.',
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
