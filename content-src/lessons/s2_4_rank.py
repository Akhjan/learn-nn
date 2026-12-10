FILE = "lesson-la-rank"
LESSON = {
  "topicID": "la-rank",
  "masteryStreak": 8,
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
  "intro": r"""### Why you need this

Suppose someone adds a fourth column to the apartment table: area in square **feet**. It looks like more information, but it's just area in m² times 10.764. Now try to find the weights: a model can put weight on m², or on ft², or split it any way it likes, and every choice gives identical predictions. There's no single best answer. **Rank** measures how much genuinely new information the columns of a table carry, and the **null space** describes exactly the weight changes that make no difference.

### The idea, with small numbers

Two apartments, columns area m², area ft², rooms:

$$X = \begin{pmatrix} 50 & 538.2 & 2 \\ 80 & 861.12 & 3 \end{pmatrix}$$

Column 2 is 10.764 × column 1. So, among the 3 columns, only 2 are **independent**: the rank is 2.

Now take the weight change $n = (10.764, -1, 0)$: add 10.764 to the m² weight and take 1 off the ft² weight. For apartment 0 that changes the prediction by $10.764 \cdot 50 - 538.2 = 0$. For every apartment, $Xn = 0$. So you can add any multiple of $n$ to the weights and nothing changes: $n$ is in the **null space** of $X$.

### Naming it

| Term | Say it as | Means | In our example |
|---|---|---|---|
| span | "the span of ..." | every recipe $c_1 v_1 + \dots + c_k v_k$ you can make from the vectors | |
| independent | "linearly independent" | no vector is a recipe of the others | m² and ft² columns are not |
| rank $r$ | "rank" | number of independent columns (= independent rows = pivots) | $2$ |
| column space $C(A)$ | "column space of A" | every possible output $Ax$; $Ax = b$ is solvable exactly when $b$ is in it | |
| null space $N(A)$ | "null space of A" | every $x$ with $Ax = 0$ | the line through $(10.764, -1, 0)$ |
| basis, dimension | "basis", "dimension" | an independent set that spans; how many vectors it has | |

They are tied together by the **rank-nullity theorem**: rank + (dimension of the null space) = number of columns. Here $2 + 1 = 3$.

### In NumPy

```python
X = np.array([[50, 538.2, 2], [80, 861.12, 3]])
np.linalg.matrix_rank(X)         # 2
n = np.array([10.764, -1, 0])
X @ n                            # array([0., 0.]) up to rounding: n is in the null space
```

### Where this shows up in a neural network

Duplicated or redundant features make weights non-unique (and training unstable), which is one reason to remove them. Low rank is also a design tool: LoRA, a popular way to fine-tune large models cheaply, only learns weight changes of low rank.""",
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
    M("rk-p3", "What's the largest possible rank of a $4 \\times 10$ matrix?", "4",
      hints=["Rank can't exceed the number of rows or columns."], solution="$\\min(4, 10) = 4$."),
    C("rk-d1",
      "**What it's for:** a one-line check of how much independent information a table has. Write `rank(A)`.",
      """
      import numpy as np

      def rank(A):
          pass
      """,
      """
      import numpy as np
      assert rank(np.array([[50, 538.2, 2], [80, 861.12, 3]])) == 2
      assert rank(np.array([[1., 2.], [2., 4.]])) == 1
      assert rank(np.eye(4)) == 4
      """,
      """
      def rank(A):
          return np.linalg.matrix_rank(A)
      """,
      hints=["NumPy's linear algebra module has it.", "`np.linalg.matrix_rank`.", "`np.linalg.matrix_rank(A)`."],
      inputs=[("A", "a 2-D NumPy array of shape `(m, n)`.")],
      returns="a whole number: the rank of `A`.",
      example=("", "rank(np.array([[1., 2.], [2., 4.]]))", "1"),
      tools=["`np.linalg.matrix_rank(A)` counts independent columns, allowing for rounding."],
      note="**Walkthrough:** the second row is twice the first, so only one direction of information: rank 1.\n\n**Common mistake:** `min(A.shape)` is only the *largest possible* rank."),
    M("rk-p4", "Is $(1, 2, 3)$ in the span of $(1, 0, 1)$ and $(0, 1, 1)$? Answer `yes` or `no`.", "yes",
      hints=["Try $a(1,0,1) + b(0,1,1)$; the first two entries force $a$ and $b$."],
      solution="$a = 1, b = 2$ gives $(1, 2, 3)$. Yes."),
    M("rk-p5", "$u$ is a nonzero column vector in $\\mathbb{R}^5$ and $v$ a nonzero vector in $\\mathbb{R}^7$. What is the rank of the outer product $uv^\\top$ (the $5 \\times 7$ matrix whose $(i, j)$ entry is $u_i v_j$)?", "1",
      hints=["Every column of $uv^\\top$ is a multiple of $u$."], solution="All columns are multiples of $u$: rank 1."),
    C("rk-d4",
      "**What it's for:** the simplest low-rank matrix: one column times one row. Write `outer(u, v)` returning the matrix with entry `[i, j] = u[i] * v[j]`, and convince yourself its rank is 1.",
      """
      import numpy as np

      def outer(u, v):
          pass
      """,
      """
      import numpy as np
      M_ = outer(np.array([1., 2., 3.]), np.array([4., 5.]))
      assert M_.shape == (3, 2), f'got shape {M_.shape}'
      assert np.allclose(M_, [[4, 5], [8, 10], [12, 15]])
      assert np.linalg.matrix_rank(M_) == 1
      """,
      """
      def outer(u, v):
          return u[:, None] * v[None, :]
      """,
      hints=["`u` down the rows, `v` across the columns.", "Make `u` a column `(m, 1)` and `v` a row `(1, n)`.", "Multiply: they broadcast to `(m, n)`."],
      inputs=[("u", "a 1-D NumPy array of shape `(m,)`."), ("v", "a 1-D NumPy array of shape `(n,)`.")],
      returns="a 2-D NumPy array of shape `(m, n)` with entry `[i, j] = u[i] * v[j]`.",
      example=("", "outer(np.array([1., 2.]), np.array([4., 5.]))", "np.array([[4., 5.], [8., 10.]])"),
      tools=["`u[:, None]` is a column, `v[None, :]` is a row; their product broadcasts."],
      note="**Walkthrough:** every column is a multiple of `u` (column `j` is `v[j] * u`), so there is only one independent direction: rank 1.\n\n**Common mistake:** `u * v` needs equal lengths and gives a 1-D array, not a matrix."),
    C("rk-d3",
      "**What it's for:** testing whether a weight change makes no difference. Write `in_null_space(A, x)`: is $Ax = 0$ (up to rounding)?",
      """
      import numpy as np

      def in_null_space(A, x):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 538.2, 2], [80, 861.12, 3]])
      assert in_null_space(X, np.array([10.764, -1, 0])) == True
      assert in_null_space(X, np.array([1., 0, 0])) == False
      assert in_null_space(np.array([[1., 2., 3.], [2., 4., 7.]]), np.array([-2., 1., 0.])) == True
      """,
      """
      def in_null_space(A, x):
          return np.allclose(A @ x, 0)
      """,
      hints=["Compute `A @ x`.", "Every entry should be 0, up to rounding.", "`np.allclose(A @ x, 0)`."],
      inputs=[("A", "a 2-D NumPy array of shape `(m, n)`."), ("x", "a 1-D NumPy array of shape `(n,)`.")],
      returns="`True` if every entry of `A @ x` is 0 up to rounding, else `False`.",
      example=("A = np.array([[1., 2., 3.],\n              [2., 4., 7.]])", "in_null_space(A, np.array([-2., 1., 0.]))", "True"),
      tools=["`np.allclose(v, 0)` checks every entry is (nearly) 0."],
      note="**Walkthrough:** `10.764·50 − 538.2 = 0` and `10.764·80 − 861.12 = 0`: predictions don't move.\n\n**Common mistake:** `(A @ x == 0).all()` fails here because `10.764 × 50` isn't exactly `538.2` in floating point."),
    M("rk-p2", "A $5 \\times 8$ matrix has rank 5. What is the dimension of its null space?", "3",
      hints=["Rank–nullity uses the number of columns."], solution="$8 - 5 = 3$."),
    C("rk-d2",
      "**What it's for:** spotting redundant features before training. Write `has_redundant_feature(X)`: are the columns of `X` dependent (some column a recipe of others)?",
      """
      import numpy as np

      def has_redundant_feature(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      assert has_redundant_feature(X) == False
      X2 = np.concatenate([X, 10.764 * X[:, :1]], axis=1)
      assert has_redundant_feature(X2) == True
      X3 = np.concatenate([X, (X[:, 1] + X[:, 2])[:, None]], axis=1)
      assert has_redundant_feature(X3) == True
      """,
      """
      def has_redundant_feature(X):
          return np.linalg.matrix_rank(X) < X.shape[1]
      """,
      hints=["Independent columns means rank equals the number of columns.", "`X.shape[1]` is the number of columns.", "Redundant exactly when `rank < X.shape[1]`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)` with at least as many rows as columns.")],
      returns="`True` if the rank of `X` is less than `d`, else `False`.",
      example=("X = np.array([[50., 538.2], [80., 861.12], [35., 376.74]])   # m² and ft²", "has_redundant_feature(X)", "True"),
      tools=["`np.linalg.matrix_rank(X)` counts independent columns."],
      note="**Walkthrough:** the ft² column is 10.764 × the m² column, so rank stays 3 with 4 columns. A column that is a *sum* of others (test 3) is caught too, which no simple pairwise check would find.\n\n**Common mistake:** comparing rank with the number of rows instead of columns."),
    C("rk-d5",
      "**What it's for:** keeping only the features that add new information. Write `independent_columns(X)`: go through the columns left to right and keep a column only if it raises the rank of the columns kept so far. Return the kept column numbers.",
      """
      import numpy as np

      def independent_columns(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 538.2, 2, 3.0], [80, 861.12, 3, 1.5], [35, 376.74, 1, 0.5], [120, 1291.68, 4, 6.0]])
      assert list(independent_columns(X)) == [0, 2, 3]
      assert list(independent_columns(np.eye(3))) == [0, 1, 2]
      """,
      """
      def independent_columns(X):
          kept = []
          for j in range(X.shape[1]):
              if np.linalg.matrix_rank(X[:, kept + [j]]) > len(kept):
                  kept.append(j)
          return kept
      """,
      hints=["Keep a list `kept` of column numbers; loop `j` over all columns.", "`X[:, kept + [j]]` is the kept columns plus the candidate.", "Keep `j` if that matrix's rank is bigger than `len(kept)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`.")],
      returns="a list of whole numbers: the kept column positions, in increasing order. Their count equals the rank of `X`.",
      example=("X = np.array([[1., 2., 0.],\n              [2., 4., 1.]])", "independent_columns(X)", "[0, 2]"),
      tools=["`X[:, [0, 2]]` picks columns 0 and 2.", "`a_list + [j]` makes a new list with `j` on the end."],
      note="**Walkthrough:** column 1 (ft²) adds nothing once column 0 (m²) is kept; columns 2 and 3 do. The number kept is the rank.\n\n**Common mistake:** comparing each column only with the previous one misses columns that are a mix of several others."),
    C("rk-p6",
      r"**What it's for:** why low rank is useful. Fine-tuning a big model means changing a huge `d × d` weight matrix. **LoRA** instead learns the change as a product $\Delta W = BA$ of two thin matrices, which can only have rank `r`, and stores far fewer numbers. Write two small functions about a LoRA update $\Delta W = BA$ of a `d × d` weight matrix, where $B$ is `d × r` and $A$ is `r × d`. `lora_params(d, r)` counts the numbers stored, and `lora_rank_check(B, A)` measures the rank of the product.",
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
      "**What it's for:** how many directions of weight change make no difference. Write `nullity(A)` that returns the dimension of the null space of `A`, using the rank–nullity theorem.",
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
