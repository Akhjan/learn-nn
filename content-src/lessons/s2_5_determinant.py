FILE = "lesson-la-determinant"
LESSON = {
  "topicID": "la-determinant",
  "masteryStreak": 8,
  "resources": [
    R("3Blue1Brown ch. 6: The determinant", "https://www.3blue1brown.com/lessons/determinant", "watch", "Watch first."),
    R("MIT 18.06 lecture 18: Properties of determinants",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-18-properties-of-determinants/", "watch"),
    R("Mathematics for Machine Learning, ch. 4.1: Determinant and trace", "https://mml-book.github.io/book/mml-book.pdf", "read"),
  ],
  "intro": r"""### Why you need this

A layer moves space around. Some moves can be undone: rotate, stretch, shear. Others **squash** space flat, so different inputs land on the same output and the information is gone for good. With duplicated features (the Rank lesson) that's exactly what happens. The **determinant** is one number that tells you how much a square matrix stretches or squashes space, and whether it squashes it flat (determinant 0).

### The idea, with small numbers

Take the unit square, corners $(0,0), (1,0), (0,1), (1,1)$, area 1. Apply $A = \begin{pmatrix} 3 & 1 \\ 0 & 2 \end{pmatrix}$. The basic arrows land on the columns, $(3, 0)$ and $(1, 2)$, so the square becomes a slanted parallelogram. Its area is base 3 × height 2 = **6**. So $A$ scales every area by 6, and $\det A = 6$.

Now $B = \begin{pmatrix} 2 & 4 \\ 1 & 2 \end{pmatrix}$. Its columns $(2, 1)$ and $(4, 2)$ point the same way, so the "parallelogram" is a flat line with area **0**: $\det B = 0$. Every input lands on that one line, and you can't tell inputs apart afterwards. $B$ has no inverse.

A negative determinant means the move also flips space over, like a mirror; the size of the number is still the area factor.

### Naming it

| Term | Say it as | Means | In our example |
|---|---|---|---|
| $\det A$ | "det A", the determinant | signed factor by which $A$ scales area (2-D) or volume | $\det A = 6$ |
| $\det\begin{pmatrix} a & b \\ c & d \end{pmatrix} = ad - bc$ | "a d minus b c" | the 2×2 formula | $3 \cdot 2 - 1 \cdot 0 = 6$ |
| singular | "singular" | $\det = 0$: squashes flat, dependent columns, rank $< n$, no inverse | $B$ |
| triangular | "triangular" | all zeros below (or above) the diagonal; det = product of the diagonal | $A$: $3 \cdot 2$ |

Rules that do the real work: $\det(AB) = \det A \cdot \det B$ (scale factors multiply), so $\det(A^{-1}) = 1/\det A$; $\det A^\top = \det A$; swapping two rows flips the sign; scaling one row by $t$ scales the determinant by $t$, so $\det(tA) = t^n \det A$ for $n \times n$. After elimination, $\det A = \pm$ (product of the pivots).

### In NumPy

```python
np.linalg.det(np.array([[3., 1.], [0., 2.]]))   # 6.0 (up to rounding)
np.linalg.det(np.array([[2., 4.], [1., 2.]]))   # 0.0: singular
```

### Where this shows up in a neural network

A square layer with determinant 0 throws information away. Determinants return in probability (stage 4), inside the formula for the Gaussian distribution, and in generative models that need to track how volume changes.""",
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
    C("dt-d1",
      "**What it's for:** the 2×2 formula in code. Write `det2(A)` without `np.linalg`.",
      """
      import numpy as np

      def det2(A):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(det2(np.array([[3., 1.], [0., 2.]])), 6)
      assert np.isclose(det2(np.array([[2., 4.], [1., 2.]])), 0)
      assert np.isclose(det2(np.array([[0., -1.], [1., 0.]])), 1)
      assert 'linalg' not in det2.__code__.co_names
      """,
      """
      def det2(A):
          return A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
      """,
      hints=["$a$ is `A[0, 0]`, $b$ is `A[0, 1]`, $c$ is `A[1, 0]`, $d$ is `A[1, 1]`.", "$ad - bc$.", "`A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]`."],
      inputs=[("A", "a 2-D NumPy array of shape `(2, 2)`.")],
      returns="a number: $ad - bc$.",
      example=("", "det2(np.array([[3., 1.], [0., 2.]]))", "6.0"),
      note="**Walkthrough:** main diagonal product minus the other diagonal's product.\n\n**Common mistake:** `A[0, 0] * A[1, 1] - A[1, 0] * A[1, 1]` mixes up the off-diagonal entries; say \"a d minus b c\" out loud as you type."),
    M("dt-p3", "A 2-D map has determinant $-2$. A shape of area 5 maps to a shape of what area?", "10",
      hints=["Area scales by $|\\det|$; the sign is orientation."], solution="$5 \\cdot 2 = 10$, flipped."),
    C("dt-d2",
      "**What it's for:** reading a determinant as an area factor. Write `new_area(A, area)`: the area a shape of area `area` has after the map `A`.",
      """
      import numpy as np

      def new_area(A, area):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(new_area(np.array([[3., 1.], [0., 2.]]), 1), 6)
      assert np.isclose(new_area(np.array([[0., 1.], [2., 0.]]), 5), 10)
      """,
      """
      def new_area(A, area):
          return abs(np.linalg.det(A)) * area
      """,
      hints=["Area scales by the determinant's size.", "The sign is orientation, not size: drop it.", "`abs(np.linalg.det(A)) * area`."],
      inputs=[("A", "a 2-D NumPy array of shape `(2, 2)`."), ("area", "a positive number.")],
      returns="a number: $|\\det A| \\times$ `area`.",
      example=("", "new_area(np.array([[0., 1.], [2., 0.]]), 5)", "10.0"),
      tools=["`np.linalg.det(A)` is the determinant.", "`abs(x)` drops the sign."],
      note="**Walkthrough:** that matrix has determinant -2: it doubles areas and flips orientation, so area 5 becomes 10.\n\n**Common mistake:** returning `det * area` gives a negative \"area\" of -10."),
    C("dt-d3",
      "**What it's for:** does a map mirror space? Write `flips(A)`: `True` if `A` reverses orientation.",
      """
      import numpy as np

      def flips(A):
          pass
      """,
      """
      import numpy as np
      assert flips(np.array([[1., 0.], [0., -1.]])) == True
      assert flips(np.array([[0., -1.], [1., 0.]])) == False
      assert flips(np.array([[0., 1.], [1., 0.]])) == True
      """,
      """
      def flips(A):
          return np.linalg.det(A) < 0
      """,
      hints=["The sign of the determinant tells you.", "Negative means flipped.", "`np.linalg.det(A) < 0`."],
      inputs=[("A", "a square 2-D NumPy array, not singular.")],
      returns="`True` if $\\det A < 0$, else `False`.",
      example=("", "flips(np.array([[1., 0.], [0., -1.]]))   # mirror in the x-axis", "True"),
      tools=["`np.linalg.det(A)` is the determinant."],
      note="**Walkthrough:** a mirror has determinant -1; a rotation has +1. Swapping the axes (test 3) is a mirror too.\n\n**Common mistake:** checking for negative *entries*: a rotation has a -1 entry but doesn't flip."),
    M("dt-p4", "Determinant of the upper-triangular matrix with diagonal $(1, -2, 3, 0.5)$?", "-3",
      hints=["Multiply the diagonal."], solution="$1 \\cdot (-2) \\cdot 3 \\cdot 0.5 = -3$."),
    C("dt-d4",
      "**What it's for:** the shortcut that makes elimination give determinants. Write `det_triangular(U)` for a triangular matrix, without `np.linalg`.",
      """
      import numpy as np

      def det_triangular(U):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(det_triangular(np.array([[2., 1., 1.], [0., 1., 1.], [0., 0., 2.]])), 4)
      assert np.isclose(det_triangular(np.diag([1., -2., 3., 0.5])), -3)
      assert 'linalg' not in det_triangular.__code__.co_names
      """,
      """
      def det_triangular(U):
          return np.prod(np.diag(U))
      """,
      hints=["For triangular matrices the determinant is the product of the diagonal.", "`np.diag(U)` pulls out the diagonal.", "`np.prod(np.diag(U))`."],
      inputs=[("U", "a square 2-D NumPy array with zeros below (or above) the diagonal.")],
      returns="a number: the product of the diagonal entries.",
      example=("", "det_triangular(np.array([[2., 1.], [0., 3.]]))", "6.0"),
      tools=["`np.diag(U)` returns the diagonal of a square matrix as a 1-D array.", "`np.prod(a)` multiplies all entries together."],
      note="**Walkthrough:** `2 · 1 · 2 = 4`, matching the worked example's pivots.\n\n**Common mistake:** `np.diag(U).sum()` adds instead of multiplying."),
    M("dt-p5", "For which $k$ is $\\begin{pmatrix} 1 & k \\\\ 4 & 8 \\end{pmatrix}$ singular?", "2",
      hints=["Set $ad - bc = 0$."], solution="$8 - 4k = 0$, so $k = 2$."),
    C("dt-d5",
      "**What it's for:** a check on a square layer: does it lose information? Write `loses_information(W)`: `True` if `W` squashes space flat.",
      """
      import numpy as np

      def loses_information(W):
          pass
      """,
      """
      import numpy as np
      assert loses_information(np.array([[2., 4.], [1., 2.]])) == True
      assert loses_information(np.array([[3., 1.], [0., 2.]])) == False
      assert loses_information(np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])) == True
      """,
      """
      def loses_information(W):
          return np.isclose(np.linalg.det(W), 0)
      """,
      hints=["Squashing flat means determinant 0.", "Rounding may give `6e-16` instead of 0.", "`np.isclose(np.linalg.det(W), 0)`."],
      inputs=[("W", "a square 2-D NumPy array.")],
      returns="`True` if $\\det W$ is 0 up to rounding, else `False`.",
      example=("", "loses_information(np.array([[2., 4.], [1., 2.]]))", "True"),
      tools=["`np.isclose(x, 0)` is `True` when `x` is 0 up to rounding."],
      note="**Walkthrough:** the 3×3 example's rows are evenly spaced (row 3 = 2·row 2 − row 1), so its determinant is 0, though NumPy computes about `6.7e-16`.\n\n**Common mistake:** `== 0` misses that rounded zero. (For large matrices, `np.linalg.matrix_rank` is the more reliable test.)"),
    C("dt-p6",
      "**What it's for:** how libraries actually compute determinants (the formula with all the products is far too slow beyond 3×3). Write `det_by_elimination(A)` that computes the determinant of a square matrix by Gaussian elimination with **partial pivoting**: before clearing column `k`, swap row `k` with the row at or below it whose entry in column `k` is largest in absolute value, and flip the sign of the answer for each swap. Don't call `np.linalg.det`.",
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
      "**What it's for:** the area picture in code. Write `parallelogram_area(u, v)` returning the area of the parallelogram spanned by 2-D vectors `u` and `v`.",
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
