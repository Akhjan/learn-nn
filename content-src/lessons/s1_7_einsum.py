FILE = "lesson-np-einsum"
LESSON = {
  "topicID": "py-np-einsum",
  "masteryStreak": 3,
  "resources": [
    R("NumPy reference: numpy.einsum", "https://numpy.org/doc/stable/reference/generated/numpy.einsum.html", "read"),
    R("NumPy reference: numpy.matmul (batched @ semantics)", "https://numpy.org/doc/stable/reference/generated/numpy.matmul.html", "read"),
    R("Tensor Puzzles (Sasha Rush)", "https://github.com/srush/Tensor-Puzzles", "practice"),
  ],
  "intro": r"""**`A @ B`** multiplies matrices: for `A` of shape `(n, k)` and `B` of shape `(k, m)`, the result has shape `(n, m)` with

$$C_{ij} = \sum_{p} A_{ip} B_{pj}$$

The inner lengths must match (both `k`) and disappear.

With more than two axes, `@` treats the **last two** axes as matrices and **broadcasts the rest** as a batch. So `(B, T, D) @ (B, D, T)` gives `(B, T, T)`, and `(B, H, T, D) @ (D, D2)` gives `(B, H, T, D2)`.

**`np.einsum`** names every axis with a letter and states the result directly:

- `'ik,kj->ij'` is `A @ B`
- `'i,i->'` is a dot product
- `'bij,bjk->bik'` is batched matmul
- `'ij->ji'` is a transpose
- `'ii->i'` is the diagonal: a letter repeated inside **one** input means "only where those two indices are equal"

The rule: **letters that appear in the inputs but not in the output are summed over.** Everything else is matched up elementwise. If you can write the formula with indices, you can write the einsum.""",
  "workedExample": {
    "title": "Attention scores",
    "problem": "Queries `q` and keys `k` both have shape `(B, H, T, D)`. Compute scores $S_{bhij} = \\sum_d q_{bhid}\\, k_{bhjd}$ (query token $i$ against key token $j$).",
    "steps": [
      "Write the index pattern: `q` is `bhid`, `k` is `bhjd`, output is `bhij`. Letter `d` is missing from the output, so it's summed.",
      "As einsum: `np.einsum('bhid,bhjd->bhij', q, k)`. Shape `(B, H, T, T)`.",
      "As matmul: we need `(…, T, D) @ (…, D, T)`, so transpose the last two axes of `k`: `q @ k.swapaxes(-1, -2)`.",
      "Both give the same array. In the real model you then divide by $\\sqrt{D}$ and apply softmax over the last axis."
    ]
  },
  "fadedExample": {
    "title": "A linear layer on a batch of sequences",
    "problem": "`x` has shape `(B, T, C_in) = (8, 16, 32)` and weights `W` have shape `(32, 64)`. Apply the layer $y_{btj} = \\sum_c x_{btc} W_{cj}$.",
    "steps": [
      step("`x @ W`: the last two axes of `x` are `(16, 32)`, and `W` is `(32, 64)`. The inner 32s match."),
      blank("`W` has no batch axes, so it broadcasts over `B`. The shape of `x @ W` is:", "(8,16,64)", ["(8, 16, 64)"]),
      blank("Fill in the einsum string's output: `np.einsum('btc,cj->???', x, W)`", "btj"),
      blank("How many multiply-adds does this take in total? (B · T · C_in · C_out)", "262144"),
      step("Same answer either way; `@` is usually faster, and einsum is clearer for unusual contractions."),
    ]
  },
  "practice": [
    M("es-p1", "What is the shape of `np.ones((3, 5)) @ np.ones((5, 2))`?", "(3,2)", accepted=["(3, 2)"],
      hints=["Inner lengths match and vanish."], solution="`(3, 2)`."),
    M("es-p2", "What is the shape of `np.ones((10, 4, 6)) @ np.ones((10, 6, 3))`?", "(10,4,3)", accepted=["(10, 4, 3)"],
      hints=["The leading 10 is a batch axis; the last two axes multiply as matrices."], solution="`(10, 4, 3)`."),
    M("es-p3", "Does `np.ones((4, 3)) @ np.ones((4, 3))` work? Answer `yes` or `no`.", "no",
      hints=["Compare the first array's last length with the second's second-to-last."],
      solution="No: 3 vs 4. You probably meant `A @ B.T`, shape `(4, 4)`."),
    M("es-p4", "What does `np.einsum('ii->', A)` compute for a square `A`? Answer `trace`, `sum` or `diagonal`.", "trace",
      hints=["Repeated letter `i` in one input picks the diagonal; missing from the output means summed."],
      solution="$\\sum_i A_{ii}$, the trace."),
    C("es-p5",
      r"Write `attention_scores(q, k)` returning the scaled attention scores $S_{bhij} = \frac{1}{\sqrt{D}} \sum_d q_{bhid}\, k_{bhjd}$.",
      """
      import numpy as np

      def attention_scores(q, k):
          pass
      """,
      """
      import numpy as np
      rng = np.random.default_rng(6)
      q = rng.normal(size=(2, 3, 5, 4)); k = rng.normal(size=(2, 3, 5, 4))
      S = attention_scores(q, k)
      assert S.shape == (2, 3, 5, 5), S.shape
      assert np.isclose(S[1, 2, 3, 0], (q[1, 2, 3] * k[1, 2, 0]).sum() / 2.0)
      """,
      """
      def attention_scores(q, k):
          D = q.shape[-1]
          return q @ k.swapaxes(-1, -2) / np.sqrt(D)
      """,
      hints=["Contract over the last axis of both: transpose `k`'s last two axes, or use einsum `'bhid,bhjd->bhij'`."],
      inputs=[('q', 'a NumPy array of shape `(B, H, T, D)`: for each of `B` sequences and `H` heads, `T` query vectors of length `D`.'),
              ('k', 'a NumPy array of the same shape `(B, H, T, D)`, holding the key vectors.')],
      returns=r"a NumPy array of shape `(B, H, T, T)`. Entry `[b, h, i, j]` is the dot product of query `i` with key `j` (in sequence `b`, head `h`), divided by $\sqrt{D}$.",
      example=('q = np.ones((1, 1, 2, 4))   # B=1, H=1, T=2, D=4\nk = np.ones((1, 1, 2, 4))', 'attention_scores(q, k)', 'np.array([[[[2., 2.], [2., 2.]]]])'),
      tools=["`D` isn't passed in, so read it from the shape: `q.shape[-1]`.",
             '`np.sqrt(x)` is the square root.']),
    C("es-p6",
      "Write `batched_dot(a, b)` returning, for `a` and `b` of shape `(N, D)`, the length-`N` vector of row-wise dot products. Use `np.einsum`.",
      """
      import numpy as np

      def batched_dot(a, b):
          pass
      """,
      """
      import numpy as np
      a = np.array([[1., 2.], [3., 4.], [0., 1.]]); b = np.array([[5., 6.], [1., 1.], [2., -3.]])
      assert np.allclose(batched_dot(a, b), [17., 7., -3.])
      """,
      """
      def batched_dot(a, b):
          return np.einsum('nd,nd->n', a, b)
      """,
      hints=["`n` stays in the output; `d` is summed."],
      inputs=[('a', 'a NumPy array of shape `(N, D)`: `N` vectors of length `D`, one per row.'),
              ('b', 'a NumPy array of the same shape `(N, D)`.')],
      returns='a NumPy array of shape `(N,)`. Entry `n` is the dot product of row `n` of `a` with row `n` of `b`.',
      example=('a = np.array([[1., 2.],\n              [3., 4.]])\nb = np.array([[5., 6.],\n              [1., 1.]])', 'batched_dot(a, b)', 'np.array([17., 7.])')),
    M("es-p7", "In `np.einsum('bij,bjk->bik', X, Y)`, which letter is summed over?", "j",
      hints=["Which letter appears in the inputs but not the output?"], solution="`j`. This is batched matrix multiplication."),
  ],
  "reviewPool": [
    M("es-r1", "What is the shape of `np.ones((2, 3, 4, 5)) @ np.ones((5, 6))`?", "(2,3,4,6)", accepted=["(2, 3, 4, 6)"],
      hints=["The 2-D right operand broadcasts over the batch axes."], solution="`(2, 3, 4, 6)`."),
    M("es-r2", "`A = np.array([[1, 2], [3, 4]])`, `B = np.array([[0, 1], [1, 0]])`. What is `(A @ B)[0, 0]`?", "2",
      hints=["Row 0 of A dotted with column 0 of B."], solution="$1 \\cdot 0 + 2 \\cdot 1 = 2$."),
    M("es-r3", "Write the einsum string for the outer product of vectors `u` and `v`.", "i,j->ij",
      hints=["No letter is summed."], solution="`'i,j->ij'`."),
    C("es-r4",
      "Write `bilinear(x, W, y)` returning $x^\\top W y$ for vectors `x` (length n), `y` (length m) and matrix `W` (n×m), as a single `np.einsum` call.",
      """
      import numpy as np

      def bilinear(x, W, y):
          pass
      """,
      """
      import numpy as np
      x = np.array([1., 2.]); y = np.array([3., 0., -1.]); W = np.arange(6.).reshape(2, 3)
      assert np.isclose(bilinear(x, W, y), x @ W @ y)
      """,
      """
      def bilinear(x, W, y):
          return np.einsum('i,ij,j->', x, W, y)
      """,
      hints=["$\\sum_{i,j} x_i W_{ij} y_j$: both letters are summed."],
      inputs=[('x', 'a 1-D NumPy array of length `n`.'),
              ('W', 'a NumPy array of shape `(n, m)`.'),
              ('y', 'a 1-D NumPy array of length `m`.')],
      returns=r"a single number, $x^\top W y = \sum_{i,j} x_i W_{ij} y_j$.",
      example=('x = np.array([1., 2.])\nW = np.array([[1., 0.],\n              [0., 1.]])\ny = np.array([3., 4.])', 'bilinear(x, W, y)', '11.0')),
    E("es-r5", "Explain how `@` handles arrays with more than two axes, using attention scores `(B, H, T, D)` as your example.",
      ["The last two axes are treated as matrices and multiplied",
       "All leading axes are batch axes and broadcast",
       "For scores you need k's last two axes swapped to (…, D, T)",
       "Result (B, H, T, T)"],
      hints=["What happens to the leading axes?"]),
    M("es-r6", "`x` has shape `(32, 100)` and `W` has shape `(100, 10)`. How many entries does `x @ W` have?", "320",
      hints=["Find the shape first."], solution="Shape `(32, 10)`: 320 entries."),
  ],
  "selfExplanation": {
    "prompt": "Explain einsum notation to someone who knows matrix multiplication. Cover what the letters mean, which ones get summed, and translate one real neural-net operation into einsum and into `@`.",
    "rubric": [
      "Each letter names an axis; matching letters are aligned",
      "Letters missing from the output are summed over",
      "A correct einsum for a real operation (e.g. attention scores, batched linear layer)",
      "The equivalent @ expression with any needed transpose"
    ]
  }
}
