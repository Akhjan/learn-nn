FILE = "lesson-np-einsum"
LESSON = {
  "topicID": "py-np-einsum",
  "masteryStreak": 8,
  "resources": [
    R("NumPy reference: numpy.einsum", "https://numpy.org/doc/stable/reference/generated/numpy.einsum.html", "read"),
    R("NumPy reference: numpy.matmul (batched @ semantics)", "https://numpy.org/doc/stable/reference/generated/numpy.matmul.html", "read"),
    R("Tensor Puzzles (Sasha Rush)", "https://github.com/srush/Tensor-Puzzles", "practice"),
    R("Andrew Ng, Neural Networks and Deep Learning, week 3-4: vectorizing across examples, getting matrix dimensions right", "https://www.coursera.org/learn/neural-networks-deep-learning", "watch",
      "Go deeper: Ng's shape-checking habit for every layer (free to audit)."),
  ],
  "intro": r"""### Why you need this

In the Vectorising drills you built a whole layer from broadcasting and a sum: `(X[:, None, :] * W[None, :, :]).sum(axis=2)`. That works, but it builds a big temporary array and is hard to read. "Multiply matching numbers and add them up, for every pair of rows" is so common that it has its own symbol, `@`, the **matrix product**. With it, lesson 0's layer is just `X @ W1.T + b1`. This lesson also gives you `einsum`, which lets you write any such product by naming its axes.

### The idea, with small numbers

One neuron on one apartment is "multiply matching entries, then add": `[20, 100, -50]` and `[50, 2, 3]` give $1000 + 200 - 150 = 1050$. That is called a **dot product**, and `w @ x` computes it.

Now do it for every apartment (rows of `X`) against every neuron (rows of `W1`): 5 apartments × 4 neurons = 20 dot products, arranged in a `(5, 4)` table. Entry `[i, k]` is apartment `i` dotted with neuron `k`. `X @ W1.T` builds exactly that table: `X` is `(5, 3)`, `W1.T` is `(3, 4)`, the two 3s (features) match and get summed away, leaving `(5, 4)`.

### Naming it

| Term | Say it as | Means | In our example |
|---|---|---|---|
| dot product | "w dot x" | multiply matching entries, add up | `w @ x` = 1050 |
| `A @ B` | "A matmul B" | every row of `A` dotted with every column of `B` | `X @ W1.T`: `(5, 3) @ (3, 4)` → `(5, 4)` |
| inner lengths | "the inner dimensions" | `A`'s last length and `B`'s first length; must match, then vanish | the two 3s |
| $C_{ij} = \sum_p A_{ip} B_{pj}$ | "C i j is the sum over p of A i p times B p j" | the formula for `C = A @ B` | $p$ runs over the 3 features |
| `np.einsum('ik,kj->ij', A, B)` | "einsum" | name each axis with a letter; letters missing from the output are summed | same as `A @ B` |

### In NumPy

```python
w @ x                    # dot product: 1050.0
X @ w + b                # all 5 predictions: (5, 3) @ (3,) -> (5,)
H = np.maximum(X @ W1.T + b1, 0)   # lesson 0's hidden layer: (5, 4)
y_hat = H @ w2 + b2      # (5, 4) @ (4,) -> (5,)
np.einsum('ij,kj->ik', X, W1)      # same as X @ W1.T: j (features) is summed
```

With more than two axes, `@` multiplies the **last two** axes and treats the rest as a batch: 8 cities of 16 apartments, `(8, 16, 3) @ (3, 4)`, gives `(8, 16, 4)`.

**einsum rule:** letters in the inputs but not the output are summed; all others are matched up. `'i,i->'` is a dot product, `'ij->ji'` a transpose, `'bij,bjk->bik'` a batched matmul.

### Where this shows up in a neural network

Every layer of every network is a matrix product plus a bias. You can now read every line of the lesson 0 network; the drills have you write it, for all apartments at once.""",
  "workedExample": {
    "title": "Lesson 0's hidden layer with @",
    "problem": "`X` is the apartment table `(5, 3)`, `W1` holds the 4 hidden neurons' weights `(4, 3)` (one row per neuron) and `b1` their biases `(4,)`. Compute the hidden layer `H` for all apartments, and check apartment 1.",
    "steps": [
      "We want every apartment dotted with every neuron. `X @ W1` fails: inner lengths 3 and 4 don't match.",
      "Transpose the weights so neurons become columns: `W1.T` is `(3, 4)`. Now `(5, 3) @ (3, 4)` → `(5, 4)`: the features are summed away.",
      "Add the biases: `(5, 4) + (4,)` broadcasts one bias per neuron to every apartment. Then ReLU: `H = np.maximum(X @ W1.T + b1, 0)`.",
      "Apartment 1, `[80, 3, 1.5]`, neuron 0, `[20, 100, -50]`: $1600 + 300 - 75 + 200 = 2025$. The full row is `H[1] = [2025, 150, 200, 50]`, matching your `hidden_layer` from the Vectorising drills."
    ]
  },
  "fadedExample": {
    "title": "One layer, many cities",
    "problem": "`x` has shape `(B, T, d) = (8, 16, 3)`: 8 cities, 16 apartments each, 3 features. A layer's weights `W` have shape `(3, 4)`. Apply $y_{btk} = \\sum_j x_{btj} W_{jk}$.",
    "steps": [
      step("`x @ W`: the last two axes of `x` are `(16, 3)`, and `W` is `(3, 4)`. The inner 3s match."),
      blank("`W` has no city axis, so it is reused for every city. The shape of `x @ W` is:", "(8,16,4)", ["(8, 16, 4)"]),
      blank("Fill in the einsum output letters: `np.einsum('btj,jk->???', x, W)`", "btk"),
      blank("How many multiplications does this take in total? (B · T · d · k)", "1536"),
      step("Same answer either way; `@` is usually faster, and einsum is clearer for unusual combinations."),
    ]
  },
  "practice": [
    M("es-p1", "What is the shape of `np.ones((3, 5)) @ np.ones((5, 2))`?", "(3,2)", accepted=["(3, 2)"],
      hints=["Inner lengths match and vanish."], solution="`(3, 2)`."),
    M("es-p3", "Does `np.ones((4, 3)) @ np.ones((4, 3))` work? Answer `yes` or `no`.", "no",
      hints=["Compare the first array's last length with the second's second-to-last."],
      solution="No: 3 vs 4. You probably meant `A @ B.T`, shape `(4, 4)`."),
    M("es-p2", "What is the shape of `np.ones((10, 4, 6)) @ np.ones((10, 6, 3))`?", "(10,4,3)", accepted=["(10, 4, 3)"],
      hints=["The leading 10 is a batch axis; the last two axes multiply as matrices."], solution="`(10, 4, 3)`."),
    C("es-d1",
      "**What it's for:** one neuron on every apartment, now with `@`. Write `predict_matmul(X, w, b)`.",
      """
      import numpy as np

      def predict_matmul(X, w, b):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      r = predict_matmul(X, np.array([20, 100, -50]), 200)
      assert r.shape == (5,), f'got shape {r.shape}'
      assert np.allclose(r, [1250, 2025, 975, 2700, 1600])
      """,
      """
      def predict_matmul(X, w, b):
          return X @ w + b
      """,
      hints=["Each prediction is a row of `X` dotted with `w`.", "`(N, d) @ (d,)` gives `(N,)`.", "`X @ w + b`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`."), ("w", "a 1-D NumPy array of shape `(d,)`."), ("b", "a number.")],
      returns="a 1-D NumPy array of shape `(N,)`: `X[i] @ w + b` for each row.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5]])", "predict_matmul(X, np.array([20, 100, -50]), 200)", "np.array([1250., 2025.])"),
      tools=["`A @ v` with `A` of shape `(N, d)` and `v` of shape `(d,)` dots every row of `A` with `v`."],
      note="**Walkthrough:** `(N, d) @ (d,)`: the `d`s match and vanish, leaving one number per row. Same as `(X * w).sum(axis=1)`, in one symbol.\n\n**Common mistake:** `X * w + b` (no sum) returns `(N, d)`, not one prediction per row."),
    C("es-d2",
      "**What it's for:** the hidden layer, the worked example from memory. Write `dense_relu(X, W, b)`.",
      """
      import numpy as np

      def dense_relu(X, W, b):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      W1 = np.array([[20, 100, -50], [0, 0, -100], [10, 0, 0], [0, 50, 0]], float)
      b1 = np.array([200, 300, -600, -100.])
      H = dense_relu(X, W1, b1)
      assert H.shape == (5, 4), f'got shape {H.shape}'
      assert np.allclose(H[1], [2025, 150, 200, 50]) and np.allclose(H[3], [2700, 0, 600, 100])
      """,
      """
      def dense_relu(X, W, b):
          return np.maximum(X @ W.T + b, 0)
      """,
      hints=["`W` has one row per neuron, so neurons must become columns.", "`X @ W.T` is `(N, k)`; then add `b`.", "Finish with `np.maximum(..., 0)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`."),
              ("W", "a 2-D NumPy array of shape `(k, d)`: one row of weights per neuron."),
              ("b", "a 1-D NumPy array of shape `(k,)`.")],
      returns="a 2-D NumPy array of shape `(N, k)`: ReLU of `X @ W.T + b`.",
      example=("X = np.array([[50, 2, 3.0]])\nW = np.array([[20, 100, -50],\n              [10, 0, 0]])\nb = np.array([200, -600])", "dense_relu(X, W, b)", "np.array([[1250., 0.]])"),
      tools=["`W.T` swaps rows and columns: `(k, d)` → `(d, k)`."],
      note="**Walkthrough:** `(N, d) @ (d, k)` gives every apartment-neuron dot product; the bias broadcasts per neuron; ReLU clips negatives.\n\n**Common mistake:** `X @ W` fails (`d` vs `k`), and `W @ X.T` gives the transposed `(k, N)` table."),
    C("es-d3",
      "**What it's for:** how similar every pair of examples is (the dot product is large when two rows point the same way). Write `all_pairs(X)` returning every row dotted with every row.",
      """
      import numpy as np

      def all_pairs(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[1., 0.], [0., 2.], [1., 1.]])
      G = all_pairs(X)
      assert G.shape == (3, 3), f'got shape {G.shape}'
      assert np.allclose(G, [[1, 0, 1], [0, 4, 2], [1, 2, 2]])
      """,
      """
      def all_pairs(X):
          return X @ X.T
      """,
      hints=["Entry `[i, j]` is row `i` dotted with row `j`.", "Rows of the first operand meet columns of the second.", "`X @ X.T`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`.")],
      returns="a 2-D NumPy array of shape `(N, N)`: entry `[i, j]` is `X[i] @ X[j]`.",
      example=("X = np.array([[1., 0.],\n              [1., 1.]])", "all_pairs(X)", "np.array([[1., 1.], [1., 2.]])"),
      tools=["`(N, d) @ (d, N)` gives `(N, N)`."],
      note="**Walkthrough:** `X.T` turns rows into columns, so `X @ X.T` dots every row with every row. The result is symmetric: `[i, j]` equals `[j, i]`.\n\n**Common mistake:** `X.T @ X` is `(d, d)`: it pairs up features, not examples."),
    M("es-p4", "For a square matrix `A`, the **trace** is the sum of its diagonal entries `A[0, 0] + A[1, 1] + ...`, and the **diagonal** is those entries as a list. What does `np.einsum('ii->', A)` compute? Answer `trace`, `sum` or `diagonal`.", "trace",
      hints=["Repeated letter `i` in one input picks the diagonal; missing from the output means summed."],
      solution="$\\sum_i A_{ii}$, the trace."),
    M("es-p7", "In `np.einsum('bij,bjk->bik', X, Y)`, which letter is summed over?", "j",
      hints=["Which letter appears in the inputs but not the output?"], solution="`j`. This is batched matrix multiplication."),
    C("es-d4",
      "**What it's for:** reading and writing einsum. Write `predict_einsum(X, w)` returning `X @ w` using a single `np.einsum` call.",
      """
      import numpy as np

      def predict_einsum(X, w):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5]])
      assert np.allclose(predict_einsum(X, np.array([20, 100, -50])), [1050, 1825])
      assert 'einsum' in predict_einsum.__code__.co_names, 'use np.einsum'
      """,
      """
      def predict_einsum(X, w):
          return np.einsum('ij,j->i', X, w)
      """,
      hints=["Name the axes: `X` is `ij` (apartment, feature), `w` is `j`.", "The output keeps the apartment axis `i`; `j` is summed.", "`np.einsum('ij,j->i', X, w)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`."), ("w", "a 1-D NumPy array of shape `(d,)`.")],
      returns="a 1-D NumPy array of shape `(N,)`, equal to `X @ w`.",
      example=("X = np.array([[50, 2, 3.0]])", "predict_einsum(X, np.array([20, 100, -50]))", "np.array([1050.])"),
      tools=["`np.einsum('letters,letters->letters', A, B)`: one letter per axis; letters missing after `->` are summed. Demo: `np.einsum('i,i->', a, b)` is the dot product of `a` and `b`."],
      note="**Walkthrough:** `j` appears in both inputs but not the output, so it's multiplied and summed; `i` survives.\n\n**Common mistake:** `'ij,j->ij'` keeps `j`, so nothing is summed: you get `X * w`, shape `(N, d)`."),
    C("es-d5",
      "**What it's for:** the faded example: one layer applied to many groups at once. Write `layer_per_city(x, W)` for `x` of shape `(B, T, d)` and `W` of shape `(d, k)`.",
      """
      import numpy as np

      def layer_per_city(x, W):
          pass
      """,
      """
      import numpy as np
      rng = np.random.default_rng(0)
      x = rng.normal(size=(8, 16, 3)); W = rng.normal(size=(3, 4))
      y = layer_per_city(x, W)
      assert y.shape == (8, 16, 4), f'got shape {y.shape}'
      assert np.allclose(y[5, 7], x[5, 7] @ W)
      """,
      """
      def layer_per_city(x, W):
          return x @ W   # or np.einsum('btj,jk->btk', x, W)
      """,
      hints=["`@` multiplies the last two axes and keeps the rest as a batch.", "`(B, T, d) @ (d, k)`: the `d`s match.", "`x @ W` (or `np.einsum('btj,jk->btk', x, W)`)."],
      inputs=[("x", "a NumPy array of shape `(B, T, d)`: `B` cities, `T` apartments each, `d` features."),
              ("W", "a NumPy array of shape `(d, k)`.")],
      returns="a NumPy array of shape `(B, T, k)`: `out[b, t] = x[b, t] @ W`.",
      example=("x = np.ones((2, 3, 2))\nW = np.array([[1., 2.],\n              [3., 4.]])", "layer_per_city(x, W)[0, 0]", "np.array([4., 6.])"),
      tools=["`(B, T, d) @ (d, k)` gives `(B, T, k)`: the 2-D `W` is reused for every `b`."],
      note="**Walkthrough:** `@` treats the leading `B` as a batch and multiplies each `(T, d)` slab by `W`.\n\n**Common mistake:** reshaping to 2-D first works too (`x.reshape(-1, d) @ W` then reshape back), but is easy to get wrong; let `@` batch for you."),
    C("es-p6",
      "**What it's for:** one dot product per pair of matching rows, e.g. each apartment against its own weight vector. Write `batched_dot(a, b)` returning, for `a` and `b` of shape `(N, D)`, the length-`N` vector of row-wise dot products. Use `np.einsum`.",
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
    C("es-d6",
      "**What it's for:** the whole lesson 0 network, for all apartments, in a few lines of `@`. Write `forward_all(X, W1, b1, w2, b2)`.",
      """
      import numpy as np

      def forward_all(X, W1, b1, w2, b2):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      W1 = np.array([[20, 100, -50], [0, 0, -100], [10, 0, 0], [0, 50, 0]], float)
      b1 = np.array([200, 300, -600, -100.]); w2 = np.array([1, 1, 0.5, -1]); b2 = 0
      r = forward_all(X, W1, b1, w2, b2)
      assert r.shape == (5,), f'got shape {r.shape}'
      assert np.allclose(r, [1250, 2225, 1225, 2900, 1725])
      """,
      """
      def forward_all(X, W1, b1, w2, b2):
          H = np.maximum(X @ W1.T + b1, 0)   # (N, 4)
          return H @ w2 + b2                 # (N,)
      """,
      hints=["Two steps: the hidden layer, then the output neuron.", "`H = np.maximum(X @ W1.T + b1, 0)` has shape `(N, 4)`.", "Then `H @ w2 + b2`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, 3)`: the apartments."),
              ("W1", "a 2-D NumPy array of shape `(4, 3)`: hidden weights, one row per neuron."),
              ("b1", "a 1-D NumPy array of shape `(4,)`."),
              ("w2", "a 1-D NumPy array of shape `(4,)`: output weights."),
              ("b2", "a number.")],
      returns="a 1-D NumPy array of shape `(N,)`: the network's guess for each apartment.",
      example=("X = np.array([[50, 2, 3.0]])\nW1 = np.array([[20, 100, -50], [0, 0, -100],\n               [10, 0, 0], [0, 50, 0]])\nb1 = np.array([200, 300, -600, -100])\nw2 = np.array([1, 1, 0.5, -1]); b2 = 0", "forward_all(X, W1, b1, w2, b2)", "np.array([1250.])"),
      tools=["`np.maximum(A, 0)` is ReLU on every entry."],
      note="**Walkthrough:** this is the exact code from lesson 0, now fully yours: a matmul, a broadcast bias, ReLU, another matmul.\n\n**Common mistake:** forgetting the transpose on `W1` (shape error), or applying ReLU to the output too, which would stop the network from ever guessing a negative number (fine for rent, wrong in general)."),
    C("es-p5",
      r"**What it's for:** a preview of stage 9, so the notation won't be new then. In attention, every word in a sentence asks \"which other words matter to me?\" by taking dot products: word $i$'s **query** vector against word $j$'s **key** vector, scaled by $1/\sqrt{D}$. With `B` sentences, `H` heads and `T` words, each vector of length `D`, the arrays have shape `(B, H, T, D)`. Write `attention_scores(q, k)` returning the scaled attention scores $S_{bhij} = \frac{1}{\sqrt{D}} \sum_d q_{bhid}\, k_{bhjd}$.",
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
    E("es-r5", "Explain how `@` handles arrays with more than two axes, using `(8, 16, 3) @ (3, 4)` (8 cities, 16 apartments, 3 features, a layer of 4 neurons) as your example.",
      ["The last two axes are treated as matrices and multiplied",
       "All leading axes are batch axes and broadcast",
       "Here the 8 is a batch axis: each (16, 3) slab is multiplied by the (3, 4) weights, which are reused for every city",
       "The inner 3s match and vanish; the result is (8, 16, 4)"],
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
