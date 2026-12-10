FILE = "lesson-la-rank"
LESSON = {
  "topicID": "la-rank",
  "masteryStreak": 3,
  "resources": [
    R("3Blue1Brown ch. 2: Linear combinations, span and basis vectors", "https://www.3blue1brown.com/lessons/span", "watch",
      "Watch first."),
    R("MIT 18.06 lecture 6: Column space and nullspace",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-6-column-space-and-nullspace/", "watch"),
    R("MIT 18.06 lecture 9: Independence, basis and dimension",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-9-independence-basis-and-dimension/", "watch"),
    R("MIT 18.06 lecture 10: The four fundamental subspaces",
      "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-10-the-four-fundamental-subspaces/", "watch", "Optional depth."),
    R("Mathematics for Machine Learning, ch. 2.4–2.6: Vector spaces, independence, basis and rank", "https://mml-book.github.io/book/mml-book.pdf", "read"),
  ],
  "intro": r"""The **span** of some vectors is every combination $c_1 v_1 + \dots + c_k v_k$ you can make from them. Two non-parallel vectors in $\mathbb{R}^3$ span a plane.

Vectors are **linearly independent** if none of them is a combination of the others; equivalently, the only way to get $c_1 v_1 + \dots + c_k v_k = 0$ is all $c_i = 0$. A **basis** of a space is an independent set that spans it, and the number of vectors in any basis is the space's **dimension**.

For a matrix $A$ ($m \times n$):

- The **column space** $C(A)$ is the span of the columns: every possible output $Ax$. $Ax = b$ is solvable exactly when $b \in C(A)$.
- The **null space** $N(A)$ is every $x$ with $Ax = 0$.
- The **rank** $r$ is the number of pivots = the number of independent columns = $\dim C(A)$.

The **rank–nullity theorem** ties them together:

$$\text{rank}(A) + \dim N(A) = n \quad (\text{the number of columns})$$

Low rank matters in ML: a weight update $\Delta W = BA$ with $B$ of shape $d\times r$ and $A$ of shape $r \times d$ has rank at most $r$, which is the idea behind LoRA fine-tuning.""",
  "workedExample": {
    "title": "Finding rank and null space",
    "problem": "Find the rank and null space of $A = \\begin{pmatrix} 1 & 2 & 3 \\\\ 2 & 4 & 7 \\end{pmatrix}$.",
    "steps": [
      "Eliminate: row 2 minus $2\\times$ row 1 gives $(0, 0, 1)$. So $U = \\begin{pmatrix} 1 & 2 & 3 \\\\ 0 & 0 & 1\\end{pmatrix}$.",
      "Pivots are in columns 1 and 3, so the rank is 2. Column 2 is a **free** column: it equals $2\\times$ column 1.",
      "Set the free variable $x_2 = 1$. Row 2 gives $x_3 = 0$; row 1 gives $x_1 + 2 = 0$, so $x_1 = -2$.",
      "The null space is the line through $(-2, 1, 0)$. Check rank–nullity: $2 + 1 = 3$ columns. ✓"
    ]
  },
  "fadedExample": {
    "title": "Are these vectors independent?",
    "problem": "Are $v_1 = (1, 0, 1)$, $v_2 = (0, 1, 1)$, $v_3 = (1, 1, 2)$ independent?",
    "steps": [
      step("Look for a combination that gives zero. Notice $v_1 + v_2 = (1, 1, 2)$."),
      blank("So $v_1 + v_2 - v_3 = 0$. Are the vectors independent? (`yes`/`no`)", "no"),
      blank("The rank of the matrix with these columns is:", "2"),
      blank("By rank–nullity, the null space of that $3\\times3$ matrix has dimension:", "1"),
      step("The null space is spanned by $(1, 1, -1)$, the coefficients of the dependency. The three vectors span only a plane."),
    ]
  },
  "practice": [
    M("rk-p1", "What is the rank of $\\begin{pmatrix} 1 & 2 \\\\ 2 & 4 \\end{pmatrix}$?", "1",
      hints=["Is one row a multiple of the other?"], solution="Row 2 = 2 × row 1: rank 1."),
    M("rk-p2", "A $5 \\times 8$ matrix has rank 5. What is the dimension of its null space?", "3",
      hints=["Rank–nullity uses the number of columns."], solution="$8 - 5 = 3$."),
    M("rk-p3", "What's the largest possible rank of a $4 \\times 10$ matrix?", "4",
      hints=["Rank can't exceed the number of rows or columns."], solution="$\\min(4, 10) = 4$."),
    M("rk-p4", "Is $(1, 2, 3)$ in the span of $(1, 0, 1)$ and $(0, 1, 1)$? Answer `yes` or `no`.", "yes",
      hints=["Try $a(1,0,1) + b(0,1,1)$; the first two entries force $a$ and $b$."],
      solution="$a = 1, b = 2$ gives $(1, 2, 3)$. Yes."),
    M("rk-p5", "$u$ is a nonzero column vector in $\\mathbb{R}^5$ and $v$ a nonzero vector in $\\mathbb{R}^7$. What is the rank of the outer product $uv^\\top$ (the $5 \\times 7$ matrix whose $(i, j)$ entry is $u_i v_j$)?", "1",
      hints=["Every column of $uv^\\top$ is a multiple of $u$."], solution="All columns are multiples of $u$: rank 1."),
    C("rk-p6",
      r"Write two small functions about a LoRA update $\Delta W = BA$ of a `d × d` weight matrix, where $B$ is `d × r` and $A$ is `r × d`. `lora_params(d, r)` counts the numbers stored, and `lora_rank_check(B, A)` measures the rank of the product.",
      """
      import numpy as np

      def lora_params(d, r):
          pass

      def lora_rank_check(B, A):
          pass
      """,
      """
      import numpy as np
      assert lora_params(4096, 8) == 65536
      rng = np.random.default_rng(9)
      B = rng.normal(size=(50, 3)); A = rng.normal(size=(3, 50))
      assert lora_rank_check(B, A) == 3
      """,
      """
      def lora_params(d, r):
          return 2 * d * r

      def lora_rank_check(B, A):
          return int(np.linalg.matrix_rank(B @ A))
      """,
      hints=["Count the entries of $B$ and $A$.", "A product's rank is at most the smallest inner dimension."],
      note="A full 4096 × 4096 update has about 16.8 million parameters; rank 8 needs 65,536.",
      inputs=[('d', 'a Python `int`, the size of the square weight matrix.'),
              ('r', 'a Python `int`, the rank of the update.'),
              ('B', 'a NumPy array of shape `(d, r)` (for `lora_rank_check`).'),
              ('A', 'a NumPy array of shape `(r, d)` (for `lora_rank_check`).')],
      returns='`lora_params` returns an `int`, the total number of entries in $B$ and $A$. `lora_rank_check` returns an `int`, the rank of `B @ A`.',
      example=('', 'lora_params(10, 2)', '40'),
      tools=['`np.linalg.matrix_rank(M)` returns the rank of a matrix `M`.',
             '`B @ A` is the matrix product.']),
    E("rk-p7", "Explain the column space of $A$ and why $Ax = b$ has a solution exactly when $b$ is in it.",
      ["Column space = all linear combinations of A's columns",
       "Ax is the combination of columns with weights x",
       "So the outputs Ax are exactly the column space",
       "A solution exists iff b is one of those outputs"],
      hints=["What does $Ax$ look like in the column picture?"]),
  ],
  "reviewPool": [
    M("rk-r1", "Rank of the $3\\times 3$ identity matrix?", "3", hints=["Count pivots."], solution="3."),
    M("rk-r2", "A $6\\times 4$ matrix has a 2-dimensional null space. What is its rank?", "2",
      hints=["rank + nullity = number of columns."], solution="$4 - 2 = 2$."),
    M("rk-r3", "How many vectors are in a basis of $\\mathbb{R}^5$?", "5", hints=["That's the dimension."], solution="5."),
    M("rk-r4", "Can 4 vectors in $\\mathbb{R}^3$ be independent? Answer `yes` or `no`.", "no",
      hints=["At most 3 pivots fit in 3 rows."], solution="No: rank ≤ 3, so at least one is a combination of the others."),
    C("rk-r5",
      "Write `nullity(A)` that returns the dimension of the null space of `A`, using the rank–nullity theorem.",
      """
      import numpy as np

      def nullity(A):
          pass
      """,
      """
      import numpy as np
      assert nullity(np.array([[1., 2., 3.], [2., 4., 7.]])) == 1
      assert nullity(np.eye(3)) == 0
      assert nullity(np.zeros((2, 5))) == 5
      assert nullity(np.array([[1., 2.], [2., 4.], [3., 6.]])) == 1
      """,
      """
      def nullity(A):
          return A.shape[1] - int(np.linalg.matrix_rank(A))
      """,
      hints=["rank + dim N(A) = number of columns.", "Which axis of `A.shape` counts the columns?"],
      inputs=[("A", "a 2-D NumPy array of shape `(m, n)`.")],
      returns=r"an `int`, $\dim N(A)$: the number of independent vectors `x` with `A @ x = 0`.",
      example=("A = np.array([[1., 2.],\n              [2., 4.]])", "nullity(A)", "1"),
      tools=["`np.linalg.matrix_rank(A)` returns the rank of `A`.", "`A.shape` is the tuple `(m, n)`."]),
    E("rk-r6", "State the rank–nullity theorem and explain it intuitively using pivot and free variables.",
      ["rank(A) + dim N(A) = number of columns n",
       "Each column is either a pivot column or a free column",
       "Rank counts pivot columns",
       "Each free variable gives one independent null-space vector"],
      hints=["Sort the columns into two kinds."]),
  ],
  "selfExplanation": {
    "prompt": "Explain span, linear independence and rank, and connect them with rank–nullity. Then explain why a low-rank weight update (like LoRA) saves parameters.",
    "rubric": [
      "Span: all combinations; independence: no vector is a combination of the others",
      "Rank = number of independent columns = dimension of the column space",
      "rank + nullity = number of columns",
      "A product BA with inner size r has rank at most r",
      "Storing B and A costs 2dr numbers instead of d²"
    ]
  }
}
