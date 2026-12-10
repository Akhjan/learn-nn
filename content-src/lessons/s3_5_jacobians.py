FILE = "lesson-calc-jacobians"
NET = "W1 = np.array([[20, 100, -50], [0, 0, -100], [10, 0, 0], [0, 50, 0.]])\nb1 = np.array([200, 300, -600, -100.])"
NETT = """
      import numpy as np
      W1 = np.array([[20, 100, -50], [0, 0, -100], [10, 0, 0], [0, 50, 0.]])
      b1 = np.array([200, 300, -600, -100.])"""
LESSON = {
  "topicID": "calc-jacobians",
  "masteryStreak": 8,
  "resources": [
    R("Parr & Howard, The Matrix Calculus You Need for Deep Learning: Jacobians, element-wise operations, the vector chain rule", "https://explained.ai/matrix-calculus/", "read",
      "Read first: the clearest written path from gradients to Jacobians of layers."),
    R("Stanford CS231n: Derivatives, backpropagation and vectorization (Justin Johnson's handout)", "https://cs231n.stanford.edu/handouts/derivatives.pdf", "read",
      "Go deeper: short notes on exactly the shapes in this lesson."),
    R("Andrew Ng, Neural Networks and Deep Learning, week 3: backpropagation intuition", "https://www.coursera.org/learn/neural-networks-deep-learning", "watch",
      "Go deeper: dW = dZ · Xᵀ worked through for a layer (free to audit)."),
    R("Mathematics for Machine Learning, ch. 5.3–5.4: gradients of vector-valued functions and matrices", "https://mml-book.github.io/book/mml-book.pdf", "read", "Optional, more formal."),
  ],
  "intro": r"""### Why you need this

The gradient handled "many numbers in, one number out" (weights in, loss out). But a layer is **many in, many out**: lesson 0's first layer takes 3 numbers and gives 4. To pass slopes backward through a layer, you need every output's slope with respect to every input: a grid of slopes. Good news: for a layer $Wx + b$ that grid is just $W$, and you never actually build it.

### The idea, with small numbers

Apartment 0, $x = (50, 2, 3)$, through lesson 0's first layer gives $z = W_1 x + b_1 = (1250, 0, -100, 0)$. Nudge the rooms input by 1. Neuron 0 moves by its rooms weight, 100; neuron 1 by 0; neuron 2 by 0; neuron 3 by 50. That's column 1 of $W_1$. Every input's nudge moves the outputs by one column of $W_1$, so the grid of slopes **is** $W_1$.

Now go backwards. Suppose the loss reacts to the four outputs by $g = (1, 0, 0, 0)$. How does it react to the rooms input? Add up each path: $1 \times 100 + 0 + 0 + 0 = 100$. Doing that for every input is $W_1^\top g$. A ReLU after the layer just multiplies each entry of $g$ by its own 0-or-1 slope.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $J$ | "the Jacobian" | grid of slopes: row $i$, column $j$ is $\partial z_i / \partial x_j$ | for $Wx + b$, $J = W$, shape $(4, 3)$ |
| $g = \frac{\partial L}{\partial z}$ | "upstream gradient" | how the loss reacts to the layer's outputs | $(1, 0, 0, 0)$ |
| $\frac{\partial L}{\partial x} = J^\top g$ | "vector-Jacobian product" | how the loss reacts to the layer's inputs | $W_1^\top g = (20, 100, -50)$ |
| $\frac{\partial L}{\partial W} = g\,x^\top$ | "outer product" | weight $W_{ij}$'s slope is $g_i x_j$ | shape $(4, 3)$, like $W$ |

### In NumPy

```python
z = W1 @ x + b1                      # (4,)  forward
g = np.array([1., 0, 0, 0])          # (4,)  dL/dz, from the layer above
dx = W1.T @ g                        # (3,)  [20, 100, -50]
dW = np.outer(g, x); db = g          # (4, 3) and (4,)
```

### Where this shows up in a neural network

These three lines are a layer's whole backward pass. With a batch the same rules become matrix products: $dW = G^\top X$, $dX = G W$. That's all backprop needs, apart from activations, which multiply entry by entry.""",
  "workedExample": {
    "title": "Backward through lesson 0's first layer and ReLU",
    "problem": "Apartment 0: $z = (1250, 0, -100, 0)$, $a = \\text{ReLU}(z)$, guess $= w_2 \\cdot a$ with $w_2 = (1, 1, 0.5, -1)$. Find how the guess reacts to each input feature.",
    "steps": [
      "Guess w.r.t. $a$: the gradient of $w_2 \\cdot a$ is $w_2 = (1, 1, 0.5, -1)$.",
      "Through ReLU: multiply entry by entry by ReLU's slopes $(1, 0, 0, 0)$ (only $z_0 > 0$; at 0 we use slope 0). So $g = (1, 0, 0, 0)$.",
      "Through the layer: $W_1^\\top g$ is row 0 of $W_1$: $(20, 100, -50)$.",
      "Read it: for this apartment only neuron 0 is active, so the network behaves like that one neuron: +20 per m², +100 per room, −50 per km."
    ]
  },
  "fadedExample": {
    "title": "A 2×2 Jacobian",
    "problem": "$f(x_1, x_2) = (x_1 x_2,\\; x_1 + 3x_2)$. Find the Jacobian at $(2, 5)$.",
    "steps": [
      step("Row 0 holds the slopes of $x_1 x_2$; row 1 those of $x_1 + 3x_2$."),
      blank("$\\partial(x_1x_2)/\\partial x_1 = x_2 = $", "5"),
      blank("$\\partial(x_1x_2)/\\partial x_2 = x_1 = $", "2"),
      blank("$\\partial(x_1 + 3x_2)/\\partial x_2 = $", "3"),
      step("So $J = \\begin{pmatrix} 5 & 2 \\\\ 1 & 3 \\end{pmatrix}$."),
    ]
  },
  "practice": [
    M("jac-p1", "A function takes 3 numbers and returns 4. What shape is its Jacobian? Write `m x n`.", "4x3",
      accepted=["4 x 3", "(4,3)", "4×3"], hints=["One row per output."], solution="$4 \\times 3$."),
    M("jac-p2", "For $z = Wx + b$ with $W = \\begin{pmatrix}1 & 2\\\\3 & 4\\end{pmatrix}$, what is $\\partial z_1/\\partial x_0$ (counting from 0)?", "3",
      hints=["The Jacobian is $W$; row 1, column 0."], solution="$W_{10} = 3$."),
    M("jac-p3", "Upstream gradient $g = (2, -1)$ arrives at $z = Wx + b$. What is $\\partial L/\\partial b_1$ (counting from 0)?", "-1",
      hints=["$\\partial L/\\partial b = g$."], solution="$-1$."),
    M("jac-p4", "$g = (2, -1)$, $x = (3, 4)$. What is $\\partial L / \\partial W_{01}$ for $z = Wx + b$?", "8",
      hints=["$g_0 x_1$."], solution="$2 \\times 4 = 8$."),
    C("jac-d1",
      "**What it's for:** the Jacobian built by nudging, the checking tool for everything in this lesson. Write `num_jacobian(f, x, h=1e-5)` where `f` maps a 1-D array to a 1-D array: return the grid with `J[i, j]` $= \\partial f_i / \\partial x_j$.",
      """
      import numpy as np

      def num_jacobian(f, x, h=1e-5):
          pass
      """,
      """
      import numpy as np
      f = lambda v: np.array([v[0] * v[1], v[0] + 3 * v[1]])
      J = num_jacobian(f, np.array([2., 5.]))
      assert J.shape == (2, 2) and np.allclose(J, [[5, 2], [1, 3]])
      W = np.arange(12.).reshape(4, 3)
      assert np.allclose(num_jacobian(lambda v: W @ v, np.ones(3)), W)
      """,
      """
      def num_jacobian(f, x, h=1e-5):
          cols = []
          for j in range(len(x)):
              e = np.zeros_like(x); e[j] = h
              cols.append((f(x + e) - f(x - e)) / (2 * h))
          return np.stack(cols, axis=1)
      """,
      hints=["Nudging input `j` moves every output: that's column `j`.", "For each `j`: `(f(x + e) - f(x - e)) / (2 * h)` is a whole column.", "Collect the columns and `np.stack(cols, axis=1)`."],
      inputs=[("f", "a function from a 1-D NumPy array `(n,)` to a 1-D NumPy array `(m,)`."), ("x", "a 1-D float NumPy array `(n,)`."), ("h", "nudge size.")],
      returns="a 2-D NumPy array `(m, n)`: the numerical Jacobian.",
      example=("f = lambda v: np.array([v[0] * v[1], v[0] + 3 * v[1]])", "num_jacobian(f, np.array([2., 5.])).round(6)", "np.array([[5., 2.], [1., 3.]])"),
      tools=["`np.stack(list_of_1d, axis=1)` puts 1-D arrays side by side as columns."],
      note="**Walkthrough:** each nudge gives a whole column at once; stacking as columns gives rows = outputs, columns = inputs.\n\n**Common mistake:** `axis=0` stacks them as rows and gives the transpose."),
    C("jac-d2",
      "**What it's for:** an elementwise activation's Jacobian is diagonal: output $i$ depends only on input $i$. Write `relu_jacobian(z)`: the square matrix with ReLU's slopes (1 if $z_i > 0$ else 0) on the diagonal and zeros elsewhere.",
      """
      import numpy as np

      def relu_jacobian(z):
          pass
      """,
      """
      import numpy as np
      J = relu_jacobian(np.array([1250., 0., -100., 0.]))
      assert J.shape == (4, 4) and np.allclose(J, np.diag([1., 0, 0, 0]))
      """,
      """
      def relu_jacobian(z):
          return np.diag((z > 0).astype(float))
      """,
      hints=["Slopes first: `(z > 0).astype(float)`.", "`np.diag(v)` puts a 1-D array on a diagonal.", "`np.diag((z > 0).astype(float))`."],
      inputs=[("z", "a 1-D NumPy array `(n,)`.")],
      returns="a 2-D NumPy array `(n, n)`: diagonal Jacobian of ReLU at `z`.",
      example=("", "relu_jacobian(np.array([2., -1.]))", "np.array([[1., 0.], [0., 0.]])"),
      tools=["`np.diag(v)` makes a square matrix with `v` on the diagonal. Demo: `np.diag([1, 2])` is `[[1, 0], [0, 2]]`."],
      note="**Walkthrough:** off-diagonal entries are 0 because nudging $z_j$ can't change $\\text{ReLU}(z_i)$ for $i \\ne j$.\n\n**Common mistake:** building this matrix in real code: it's mostly zeros. The next drill shows the shortcut."),
    C("jac-d3",
      "**What it's for:** the shortcut: multiplying by a diagonal Jacobian is just entry-by-entry multiplication. Write `relu_backward(z, g)` returning $\\partial L / \\partial z$ given $g = \\partial L / \\partial a$ for $a = \\text{ReLU}(z)$, without building a matrix.",
      """
      import numpy as np

      def relu_backward(z, g):
          pass
      """,
      """
      import numpy as np
      z = np.array([1250., 0., -100., 0.]); g = np.array([1., 1., 0.5, -1.])
      assert np.allclose(relu_backward(z, g), [1, 0, 0, 0])
      Z = np.array([[1., -2.], [-3., 4.]]); G = np.array([[5., 6.], [7., 8.]])
      assert np.allclose(relu_backward(Z, G), [[5, 0], [0, 8]])
      """,
      """
      def relu_backward(z, g):
          return g * (z > 0)
      """,
      hints=["Diagonal Jacobian times `g` multiplies each `g[i]` by slope `i`.", "Slopes: `z > 0`.", "`g * (z > 0)`."],
      inputs=[("z", "a NumPy array of any shape: the ReLU inputs saved from the forward pass."), ("g", "a NumPy array of the same shape: $\\partial L/\\partial a$.")],
      returns="a NumPy array of the same shape: $\\partial L / \\partial z$.",
      example=("", "relu_backward(np.array([1250., 0., -100., 0.]), np.array([1., 1., 0.5, -1.]))", "np.array([1., 0., 0., 0.])"),
      note="**Walkthrough:** the worked example's step 2. Booleans act as 0/1 in arithmetic, so `g * (z > 0)` zeroes the slopes of silent neurons.\n\n**Common mistake:** using `a > 0` from a saved output is fine for ReLU, but `g > 0` is wrong: the mask comes from the forward pass, not the gradient."),
    C("jac-d4",
      "**What it's for:** passing slopes back through a layer to its inputs. Write `layer_dx(W, g)` returning $\\partial L/\\partial x = W^\\top g$ for $z = Wx + b$.",
      """
      import numpy as np

      def layer_dx(W, g):
          pass
      """,
      NETT + """
      assert np.allclose(layer_dx(W1, np.array([1., 0, 0, 0])), [20, 100, -50])
      assert np.allclose(layer_dx(W1, np.array([0., 1, 1, 0])), [10, 0, -100])
      """,
      """
      def layer_dx(W, g):
          return W.T @ g
      """,
      hints=["Each input collects the slopes along every path to the outputs.", "Input $j$ gets $\\sum_i W_{ij} g_i$.", "`W.T @ g`."],
      inputs=[("W", "a 2-D NumPy array `(d_out, d_in)`: the layer's weights."), ("g", "a 1-D NumPy array `(d_out,)`: $\\partial L/\\partial z$.")],
      returns="a 1-D NumPy array `(d_in,)`.",
      example=(NET, "layer_dx(W1, np.array([1., 0, 0, 0]))", "np.array([20., 100., -50.])"),
      note="**Walkthrough:** shapes force the answer: `W` is `(4, 3)`, `g` is `(4,)`, and you need `(3,)`. Only `W.T @ g` fits.\n\n**Common mistake:** `W @ g` fails with a shape error; let shapes guide you."),
    C("jac-d5",
      "**What it's for:** the slope of every weight in a layer at once. Write `layer_dW(g, x)` returning $\\partial L/\\partial W = g\\,x^\\top$ for $z = Wx + b$: entry $(i, j)$ is $g_i x_j$.",
      """
      import numpy as np

      def layer_dW(g, x):
          pass
      """,
      """
      import numpy as np
      dW = layer_dW(np.array([1., 0, 0, 0]), np.array([50., 2, 3]))
      assert dW.shape == (4, 3) and np.allclose(dW[0], [50, 2, 3]) and np.allclose(dW[1:], 0)
      assert np.allclose(layer_dW(np.array([2., -1]), np.array([3., 4])), [[6, 8], [-3, -4]])
      """,
      """
      def layer_dW(g, x):
          return np.outer(g, x)
      """,
      hints=["Weight $W_{ij}$ multiplies $x_j$ into $z_i$, so its slope is $g_i x_j$.", "That's an outer product.", "`np.outer(g, x)`."],
      inputs=[("g", "a 1-D NumPy array `(d_out,)`: $\\partial L/\\partial z$."), ("x", "a 1-D NumPy array `(d_in,)`: the layer's input.")],
      returns="a 2-D NumPy array `(d_out, d_in)`, the same shape as `W`.",
      example=("", "layer_dW(np.array([2., -1]), np.array([3., 4]))", "np.array([[6., 8.], [-3., -4.]])"),
      tools=["`np.outer(a, b)` is the grid of all products `a[i] * b[j]`. Demo: `np.outer([1, 2], [3, 4])` is `[[3, 4], [6, 8]]`."],
      note="**Walkthrough:** only neuron 0 had a non-zero slope, so only row 0 of the weights changes, by the apartment's features.\n\n**Common mistake:** `np.outer(x, g)` gives the transposed shape `(3, 4)`, which doesn't match `W`."),
    C("jac-d6",
      "**What it's for:** a layer's complete backward pass. Write `layer_backward(W, x, g)` returning `(dx, dW, db)` for $z = Wx + b$.",
      """
      import numpy as np

      def layer_backward(W, x, g):
          pass
      """,
      NETT + """
      dx, dW, db = layer_backward(W1, np.array([50., 2, 3]), np.array([1., 0, 0, 0]))
      assert np.allclose(dx, [20, 100, -50]) and dW.shape == (4, 3) and np.allclose(db, [1, 0, 0, 0])
      assert np.allclose(dW[0], [50, 2, 3])
      """,
      """
      def layer_backward(W, x, g):
          return W.T @ g, np.outer(g, x), g
      """,
      hints=["Combine the last two drills.", "The bias adds 1 × itself, so its slope is just `g`.", "Return `W.T @ g, np.outer(g, x), g`."],
      inputs=[("W", "`(d_out, d_in)` NumPy array."), ("x", "`(d_in,)` NumPy array: the input saved from the forward pass."), ("g", "`(d_out,)` NumPy array: $\\partial L/\\partial z$.")],
      returns="a tuple: `dx` `(d_in,)`, `dW` `(d_out, d_in)`, `db` `(d_out,)`.",
      example=(NET, "layer_backward(W1, np.array([50., 2, 3]), np.array([1., 0, 0, 0]))[2]", "np.array([1., 0., 0., 0.])"),
      note="**Walkthrough:** every gradient has the shape of the thing it's for: `dx` like `x`, `dW` like `W`, `db` like `b`. That's a free check on any backward pass.\n\n**Common mistake:** returning `db = g.sum()`, a number; `b` has 4 entries, so `db` must too."),
    C("jac-d7",
      "**What it's for:** the batch version that real code uses. With inputs as rows, the layer is `Z = X @ W.T + b`. Write `batch_layer_backward(W, X, G)` returning `(dX, dW, db)` where `G` holds $\\partial L/\\partial Z$ row by row.",
      """
      import numpy as np

      def batch_layer_backward(W, X, G):
          pass
      """,
      NETT + """
      X = np.array([[50., 2, 3], [80, 3, 1.5]]); G = np.array([[1., 0, 0, 0], [0, 1, 0, 0]])
      dX, dW, db = batch_layer_backward(W1, X, G)
      assert dX.shape == (2, 3) and np.allclose(dX, [[20, 100, -50], [0, 0, -100]])
      assert dW.shape == (4, 3) and np.allclose(dW[:2], [[50, 2, 3], [80, 3, 1.5]])
      assert np.allclose(db, [1, 1, 0, 0])
      """,
      """
      def batch_layer_backward(W, X, G):
          return G @ W, G.T @ X, G.sum(axis=0)
      """,
      hints=["Each row is one apartment's `layer_backward`; weight and bias slopes add up over apartments.", "`dX`: row `n` is `W.T @ G[n]`, all at once `G @ W`.", "`dW = G.T @ X` sums the outer products; `db = G.sum(axis=0)`."],
      inputs=[("W", "`(d_out, d_in)` NumPy array."), ("X", "`(N, d_in)` NumPy array: `N` inputs as rows."), ("G", "`(N, d_out)` NumPy array: $\\partial L/\\partial Z$ for each row.")],
      returns="a tuple: `dX` `(N, d_in)`, `dW` `(d_out, d_in)`, `db` `(d_out,)`.",
      example=(NET, "batch_layer_backward(W1, np.array([[50., 2, 3]]), np.array([[1., 0, 0, 0]]))[0]", "np.array([[20., 100., -50.]])"),
      note="**Walkthrough:** shapes again pick the formula: `(N, 4) @ (4, 3)` gives `(N, 3)`; `(4, N) @ (N, 3)` gives `(4, 3)`. The `N` axis is summed inside `G.T @ X`, which adds every apartment's contribution to each weight.\n\n**Common mistake:** `G.mean(axis=0)` for `db`: if the loss is already a mean, `G` carries the 1/N; don't divide twice."),
    C("jac-d8",
      "**What it's for:** the chain rule for vectors: Jacobians multiply. For lesson 0's network, write `input_grad(W1, b1, w2, x)`: the gradient of the guess $w_2 \\cdot \\text{ReLU}(W_1 x + b_1)$ with respect to the apartment's features `x`.",
      """
      import numpy as np

      def input_grad(W1, b1, w2, x):
          pass
      """,
      NETT + """
      w2 = np.array([1., 1, 0.5, -1])
      assert np.allclose(input_grad(W1, b1, w2, np.array([50., 2, 3])), [20, 100, -50])
      assert np.allclose(input_grad(W1, b1, w2, np.array([120., 4, 6])), [25, 50, -50])
      """,
      """
      def input_grad(W1, b1, w2, x):
          z = W1 @ x + b1
          g = w2 * (z > 0)        # through ReLU
          return W1.T @ g         # through the layer
      """,
      hints=["Forward to `z` and keep it.", "Back through ReLU: `g = w2 * (z > 0)`.", "Back through the layer: `W1.T @ g`."],
      inputs=[("W1", "`(4, 3)` NumPy array."), ("b1", "`(4,)` NumPy array."), ("w2", "`(4,)` NumPy array: output weights."), ("x", "`(3,)` NumPy array: one apartment.")],
      returns="a 1-D NumPy array `(3,)`: how the guess reacts to each feature.",
      example=(NET + "\nw2 = np.array([1., 1, 0.5, -1])", "input_grad(W1, b1, w2, np.array([50., 2, 3]))", "np.array([20., 100., -50.])"),
      note="**Walkthrough:** apartment 3 (120 m², 4 rooms, 6 km) gives $z = (2700, -300, 600, 100)$, so neurons 0, 2 and 3 are active. Their rows of $W_1$, weighted by $w_2$: $(20, 100, -50) + 0.5\\cdot(10, 0, 0) - (0, 50, 0) = (25, 50, -50)$.\n\n**Common mistake:** forgetting the ReLU mask, which mixes in neurons that were silent."),
    C("jac-d9",
      "**What it's for:** the Jacobian of softmax (stage 1's \"turn scores into probabilities\"): $\\partial p_i/\\partial s_j = p_i(\\delta_{ij} - p_j)$, where $\\delta_{ij}$ is 1 if $i = j$ else 0. Write `softmax_jacobian(s)`: return `np.diag(p) - np.outer(p, p)` with `p = softmax(s)`.",
      """
      import numpy as np

      def softmax_jacobian(s):
          pass
      """,
      """
      import numpy as np
      J = softmax_jacobian(np.array([0., 0.]))
      assert np.allclose(J, [[0.25, -0.25], [-0.25, 0.25]])
      s = np.array([1., 2., 0.5]); h = 1e-5
      sm = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
      num = np.stack([(sm(s + h * e) - sm(s - h * e)) / (2 * h) for e in np.eye(3)], axis=1)
      assert np.allclose(softmax_jacobian(s), num, atol=1e-6)
      """,
      """
      def softmax_jacobian(s):
          e = np.exp(s - s.max())
          p = e / e.sum()
          return np.diag(p) - np.outer(p, p)
      """,
      hints=["Stable softmax from stage 1: subtract the max, exponentiate, normalise.", "Then the formula: `np.diag(p) - np.outer(p, p)`.", "Return the `(k, k)` matrix."],
      inputs=[("s", "a 1-D NumPy array `(k,)`: scores for `k` options, e.g. the 3 price bands.")],
      returns="a 2-D NumPy array `(k, k)`: the softmax Jacobian.",
      example=("", "softmax_jacobian(np.array([0., 0.]))", "np.array([[0.25, -0.25], [-0.25, 0.25]])"),
      note="**Walkthrough:** raising one score raises its own probability ($p_i(1 - p_i) > 0$) and lowers all the others ($-p_i p_j$), since they must still add to 1. Each row sums to 0.\n\n**Common mistake:** the plain sigmoid-like diagonal alone misses the coupling between options."),
    E("jac-p5", "Explain why the gradient of the loss with respect to a layer's input is Wᵀg, and why that's cheaper than building the Jacobian.",
      ["The Jacobian of z = Wx + b is W: nudging input j moves output i by W_ij",
       "Input j's slope adds up its paths: the sum over i of g_i W_ij",
       "That's Wᵀ g, shape (d_in,)",
       "You multiply by W directly, never forming or storing a separate grid of slopes; for elementwise functions you just multiply entry by entry"],
      hints=["Follow a nudge to one input through all four neurons."]),
  ],
  "reviewPool": [
    M("jac-r1", "Jacobian shape for a function from 784 numbers to 10?", "10x784", accepted=["10 x 784", "(10,784)", "10×784"], hints=["Rows are outputs."], solution="$10 \\times 784$."),
    M("jac-r2", "$f(x) = 3x$ entrywise on a vector of length 4. What is the trace (sum of the diagonal) of its Jacobian?", "12",
      hints=["Diagonal Jacobian with 3s."], solution="$3 \\cdot 4 = 12$."),
    M("jac-r3", "How many entries does $\\partial L/\\partial W_1$ have for lesson 0's first layer?", "12", hints=["Same shape as $W_1$."], solution="$4 \\times 3 = 12$."),
    C("jac-r4",
      "**What it's for:** the bias gradient over a batch. Write `batch_db(G)`: the sum of the rows of `G` (the slopes of the loss for each input, shape `(N, d_out)`).",
      """
      import numpy as np

      def batch_db(G):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(batch_db(np.array([[1., 0], [2, -1], [0, 3]])), [3, 2])
      """,
      """
      def batch_db(G):
          return G.sum(axis=0)
      """,
      hints=["Every input adds to the same bias.", "Collapse the `N` axis.", "`G.sum(axis=0)`."],
      inputs=[("G", "a 2-D NumPy array `(N, d_out)`.")],
      returns="a 1-D NumPy array `(d_out,)`.",
      example=("", "batch_db(np.array([[1., 0], [2, -1]]))", "np.array([3., -1.])"),
      note="**Walkthrough:** the bias is shared by all inputs, so their slopes add up.\n\n**Common mistake:** `axis=1` sums over neurons instead."),
    E("jac-r5", "Why must ∂L/∂W always have the same shape as W, and how does that help debug a backward pass?",
      ["L is one number, so there is one partial per weight", "Arranged like W, the gradient has W's shape", "The update W - lr·dW needs matching shapes", "A shape mismatch signals a wrong transpose or order"],
      hints=["What does the update step need?"]),
  ],
  "selfExplanation": {
    "prompt": "Explain how slopes pass backward through one layer z = Wx + b followed by ReLU, using apartment 0 in lesson 0's network.",
    "rubric": [
      "ReLU's Jacobian is diagonal, so multiply the upstream gradient by the 0/1 mask",
      "Through the layer, dx = Wᵀ g",
      "Weights get the outer product g xᵀ and biases get g",
      "For apartment 0 only neuron 0 is active, so dx is row 0 of W1: (20, 100, -50)"
    ]
  }
}
