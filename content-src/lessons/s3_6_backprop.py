FILE = "lesson-calc-backprop"
SET = """X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5],
              [120, 4, 6.0], [65, 2, 2.0]])
y = np.array([1200, 1900, 1100, 2300, 1500.])
W1 = np.array([[20, 100, -50], [0, 0, -100], [10, 0, 0], [0, 50, 0.]])
b1 = np.array([200, 300, -600, -100.])
w2 = np.array([1, 1, 0.5, -1]); b2 = 0.0"""
SETT = "\n" + "\n".join("      " + line for line in ("import numpy as np\n" + SET).split("\n"))
LESSON = {
  "topicID": "calc-backprop",
  "masteryStreak": 8,
  "resources": [
    R("3Blue1Brown: Backpropagation calculus", "https://www.3blue1brown.com/lessons/backpropagation-calculus", "watch",
      "Watch first: the chain rule through a whole network, drawn."),
    R("MIT 15.773 Hands-on Deep Learning (Ramakrishnan): training a network with gradient descent and backpropagation", "https://ocw.mit.edu/courses/15-773-hands-on-deep-learning-spring-2024/", "watch",
      "Go deeper: how backprop fits into training a real model."),
    R("Andrew Ng, Neural Networks and Deep Learning, week 3: gradient descent for neural networks", "https://www.coursera.org/learn/neural-networks-deep-learning", "watch",
      "Go deeper: the same forward/backward equations for a 2-layer network (free to audit)."),
    R("Michael Nielsen, Neural Networks and Deep Learning, ch. 2: How the backpropagation algorithm works", "https://neuralnetworksanddeeplearning.com/chap2.html", "read"),
  ],
  "intro": r"""### Why you need this

Lesson 0's network guesses $(1250, 2225, 1225, 2900, 1725)$ for rents $(1200, 1900, 1100, 2300, 1500)$. Its 21 numbers were made up. Now you have every piece needed to **train** it: gradients for a layer, for ReLU and for the squared error. Backpropagation is just running those pieces in reverse order, from the loss back to the first layer, and reusing the forward pass's saved values.

### The idea, with small numbers

Forward, keeping everything: $Z_1 = XW_1^\top + b_1$ (shape $(5, 4)$), $A_1 = \text{ReLU}(Z_1)$, guesses $\hat y = A_1 w_2 + b_2$ (shape $(5,)$), loss $L = $ mean of $(\hat y - y)^2 = 106875$.

Backward, one step per forward step, in reverse:

1. Loss → guesses: misses are $(50, 325, 125, 600, 225)$; each guess's slope is $2 \times \text{miss} / 5$: $(20, 130, 50, 240, 90)$.
2. Guesses → output weights: $A_1^\top$ times that (the layer rule). Guesses → $A_1$: each apartment's slope times $w_2$.
3. Through ReLU: zero out the silent neurons.
4. Through layer 1: $dW_1 = G^\top X$, $db_1 = $ column sums.

Every gradient comes out the same shape as its parameter. Then step every parameter downhill, and repeat.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $\delta = \frac{\partial L}{\partial \hat y}$ | "delta" | how the loss reacts to each guess | $\frac{2}{5}(50, 325, 125, 600, 225)$ |
| $G_1 = \frac{\partial L}{\partial Z_1}$ | "G one" | how the loss reacts to each hidden neuron, per apartment | shape $(5, 4)$ |
| cache | "the cache" | values saved in the forward pass for the backward pass | $Z_1$, $A_1$ |
| epoch / step | | one forward + backward + update | |

### In NumPy

```python
d   = 2 * (y_hat - y) / len(y)        # (5,)
dw2 = A1.T @ d;  db2 = d.sum()         # (4,), number
G1  = np.outer(d, w2) * (Z1 > 0)       # (5, 4): back through w2, then ReLU
dW1 = G1.T @ X;  db1 = G1.sum(axis=0)  # (4, 3), (4,)
```

### Where this shows up in a neural network

This is the whole of training, at small scale. PyTorch builds the backward pass for you from the forward pass you write, but it runs exactly these steps. When you meet `loss.backward()` in stage 8, you'll know what happens inside.""",
  "workedExample": {
    "title": "Slopes for the output layer",
    "problem": "With $\\delta = (20, 130, 50, 240, 90)$ and hidden outputs $A_1$, find $\\partial L/\\partial b_2$ and the slope for $w_2$'s first entry.",
    "steps": [
      "$b_2$ adds 1 × itself to every guess, so its slope is the sum of $\\delta$: $20 + 130 + 50 + 240 + 90 = 530$.",
      "$w_{2,0}$ multiplies neuron 0's output, which is $A_1[:, 0] = (1250, 2025, 975, 2700, 1600)$ (all active).",
      "Its slope is $\\sum_n \\delta_n A_1[n, 0] = 20 \\cdot 1250 + 130 \\cdot 2025 + 50 \\cdot 975 + 240 \\cdot 2700 + 90 \\cdot 1600 = 1129000$.",
      "Huge and positive: the guesses are all too high, and neuron 0 is the biggest contributor, so its output weight should drop first."
    ]
  },
  "fadedExample": {
    "title": "One hidden neuron's slope",
    "problem": "Apartment 3: $Z_1[3] = (2700, -300, 600, 100)$, $\\delta_3 = 240$, $w_2 = (1, 1, 0.5, -1)$. Find $G_1[3]$.",
    "steps": [
      blank("Back through $w_2$, neuron 2 gets $240 \\times 0.5 = $", "120"),
      blank("Neuron 1 has $Z = -300$, so after ReLU its slope is", "0"),
      blank("Neuron 3 gets $240 \\times (-1) = $", "-240"),
      step("So $G_1[3] = (240, 0, 120, -240)$."),
    ]
  },
  "practice": [
    M("bp-p1", "Lesson 0's network has $W_1$ $(4,3)$, $b_1$ $(4,)$, $w_2$ $(4,)$, $b_2$ (one number). How many gradient entries does one backward pass produce?", "21",
      hints=["One per parameter."], solution="$12 + 4 + 4 + 1 = 21$."),
    M("bp-p2", "Misses are $(50, 325, 125, 600, 225)$ and $L$ is the mean squared miss. What is $\\partial L / \\partial \\hat y_1$ (counting from 0)?", "130",
      hints=["$2 \\times \\text{miss} / N$."], solution="$2 \\times 325 / 5 = 130$."),
    M("bp-p3", "What is $\\partial L/\\partial b_2$ when $\\delta = (20, 130, 50, 240, 90)$?", "530", hints=["Sum."], solution="530."),
    M("bp-p4", "Apartment 0 has $Z_1[0] = (1250, 0, -100, 0)$. How many of its hidden neurons pass a slope back?", "1",
      hints=["Only $Z > 0$ counts."], solution="Only neuron 0."),
    C("bp-d1",
      "**What it's for:** the forward pass, saving the cache. Write `forward(X, W1, b1, w2, b2)` returning `(y_hat, Z1, A1)`.",
      """
      import numpy as np

      def forward(X, W1, b1, w2, b2):
          pass
      """,
      SETT + """
      y_hat, Z1, A1 = forward(X, W1, b1, w2, b2)
      assert np.allclose(y_hat, [1250, 2225, 1225, 2900, 1725])
      assert Z1.shape == (5, 4) and np.allclose(Z1[0], [1250, 0, -100, 0]) and np.allclose(A1[0], [1250, 0, 0, 0])
      """,
      """
      def forward(X, W1, b1, w2, b2):
          Z1 = X @ W1.T + b1        # (N, 4)
          A1 = np.maximum(Z1, 0)    # (N, 4)
          return A1 @ w2 + b2, Z1, A1
      """,
      hints=["Lesson 0's three lines.", "`Z1 = X @ W1.T + b1`, then `A1 = np.maximum(Z1, 0)`.", "Return `A1 @ w2 + b2, Z1, A1`."],
      inputs=[("X", "`(N, 3)` NumPy array: `N` apartments."), ("W1", "`(4, 3)`."), ("b1", "`(4,)`."), ("w2", "`(4,)`."), ("b2", "a number.")],
      returns="a tuple: guesses `(N,)`, `Z1` `(N, 4)`, `A1` `(N, 4)`.",
      example=(SET, "forward(X, W1, b1, w2, b2)[0]", "np.array([1250., 2225., 1225., 2900., 1725.])"),
      note="**Walkthrough:** same as lesson 0, but `Z1` and `A1` are returned too: the backward pass needs them.\n\n**Common mistake:** `X @ W1` fails: `W1` is `(d_out, d_in)`, so it needs `.T`."),
    C("bp-d2",
      "**What it's for:** the first backward step. Write `delta(y_hat, y)`: $\\partial L/\\partial \\hat y$ for $L = $ mean of $(\\hat y - y)^2$.",
      """
      import numpy as np

      def delta(y_hat, y):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(delta(np.array([1250, 2225, 1225, 2900, 1725.]), np.array([1200, 1900, 1100, 2300, 1500.])), [20, 130, 50, 240, 90])
      """,
      """
      def delta(y_hat, y):
          return 2 * (y_hat - y) / len(y)
      """,
      hints=["Each guess appears in one squared term, divided by `N`.", "Slope of $(\\hat y_n - y_n)^2/N$ is $2(\\hat y_n - y_n)/N$.", "`2 * (y_hat - y) / len(y)`."],
      inputs=[("y_hat", "`(N,)` NumPy array: guesses."), ("y", "`(N,)` NumPy array: rents.")],
      returns="a `(N,)` NumPy array.",
      example=("", "delta(np.array([1250., 2225.]), np.array([1200., 1900.]))", "np.array([50., 325.])"),
      note="**Walkthrough:** misses `[50, 325, 125, 600, 225]` times `2/5`.\n\n**Common mistake:** dropping `/ N`; then every gradient is 5 times too big."),
    C("bp-d3",
      "**What it's for:** the output layer's gradients. Write `output_grads(A1, d)` returning `(dw2, db2)` for $\\hat y = A_1 w_2 + b_2$, given `d` $= \\partial L/\\partial \\hat y$.",
      """
      import numpy as np

      def output_grads(A1, d):
          pass
      """,
      SETT + """
      A1 = np.maximum(X @ W1.T + b1, 0); d = np.array([20, 130, 50, 240, 90.])
      dw2, db2 = output_grads(A1, d)
      assert np.allclose(dw2, [1129000, 41000, 174500, 30500]) and np.isclose(db2, 530)
      """,
      """
      def output_grads(A1, d):
          return A1.T @ d, d.sum()
      """,
      hints=["Batch layer rule with one output: weights get `A1.T @ d`.", "The bias touches every guess with slope 1.", "Return `A1.T @ d, d.sum()`."],
      inputs=[("A1", "`(N, 4)` NumPy array: hidden outputs."), ("d", "`(N,)` NumPy array: $\\partial L/\\partial \\hat y$.")],
      returns="a tuple: `dw2` `(4,)` and `db2` a number.",
      example=("A1 = np.array([[1., 2, 0, 0], [3, 0, 1, 0]])", "output_grads(A1, np.array([1., 2.]))", "(np.array([7., 2., 2., 0.]), 3.0)"),
      note="**Walkthrough:** the worked example: 1129000 for neuron 0's output weight, 530 for the bias.\n\n**Common mistake:** `A1 @ d` has mismatched shapes; transpose first."),
    C("bp-d4",
      "**What it's for:** passing slopes into the hidden layer, through `w2` and then ReLU. Write `hidden_grad(d, w2, Z1)` returning $G_1 = \\partial L / \\partial Z_1$, shape `(N, 4)`.",
      """
      import numpy as np

      def hidden_grad(d, w2, Z1):
          pass
      """,
      SETT + """
      Z1 = X @ W1.T + b1; d = np.array([20, 130, 50, 240, 90.])
      G1 = hidden_grad(d, w2, Z1)
      assert G1.shape == (5, 4) and np.allclose(G1[3], [240, 0, 120, -240]) and np.allclose(G1[0], [20, 0, 0, 0])
      """,
      """
      def hidden_grad(d, w2, Z1):
          dA1 = np.outer(d, w2)      # (N, 4): back through w2
          return dA1 * (Z1 > 0)      # back through ReLU
      """,
      hints=["Apartment `n`, neuron `j` gets `d[n] * w2[j]`: an outer product.", "`dA1 = np.outer(d, w2)`.", "Multiply by the ReLU mask `(Z1 > 0)`."],
      inputs=[("d", "`(N,)` NumPy array."), ("w2", "`(4,)` NumPy array."), ("Z1", "`(N, 4)` NumPy array from the forward pass.")],
      returns="a `(N, 4)` NumPy array.",
      example=("", "hidden_grad(np.array([2.]), np.array([1., -1]), np.array([[5., -3.]]))", "np.array([[2., 0.]])"),
      note="**Walkthrough:** the faded example for apartment 3, done for all apartments at once.\n\n**Common mistake:** masking with `A1 > 0` is equivalent; masking with `dA1 > 0` is not."),
    C("bp-d5",
      "**What it's for:** the first layer's gradients. Write `first_layer_grads(G1, X)` returning `(dW1, db1)`.",
      """
      import numpy as np

      def first_layer_grads(G1, X):
          pass
      """,
      SETT + """
      Z1 = X @ W1.T + b1; d = np.array([20, 130, 50, 240, 90.])
      G1 = np.outer(d, w2) * (Z1 > 0)
      dW1, db1 = first_layer_grads(G1, X)
      assert dW1.shape == (4, 3) and np.allclose(dW1[0], [47800, 1620, 1900]) and np.allclose(db1, [530, 270, 230, -370])
      """,
      """
      def first_layer_grads(G1, X):
          return G1.T @ X, G1.sum(axis=0)
      """,
      hints=["The batch layer rule from the Jacobians lesson.", "`dW1 = G1.T @ X`, shapes `(4, N) @ (N, 3)`.", "`db1 = G1.sum(axis=0)`."],
      inputs=[("G1", "`(N, 4)` NumPy array: $\\partial L/\\partial Z_1$."), ("X", "`(N, 3)` NumPy array: the inputs.")],
      returns="a tuple: `dW1` `(4, 3)` and `db1` `(4,)`.",
      example=("", "first_layer_grads(np.array([[1., 0], [2., 1]]), np.array([[3., 4], [5., 6]]))", "(np.array([[13., 16.], [5., 6.]]), np.array([3., 1.]))"),
      note="**Walkthrough:** neuron 0 is active for every apartment, so its weights collect slope from all five: 47800 for the area weight.\n\n**Common mistake:** `X.T @ G1` gives the transpose, shape `(3, 4)`."),
    C("bp-d6",
      "**What it's for:** the whole backward pass in one function. Write `backward(X, y, W1, b1, w2, b2)` returning a dict with keys `'W1', 'b1', 'w2', 'b2'` holding each gradient.",
      """
      import numpy as np

      def backward(X, y, W1, b1, w2, b2):
          pass
      """,
      SETT + """
      g = backward(X, y, W1, b1, w2, b2)
      assert set(g) == {'W1', 'b1', 'w2', 'b2'}
      assert g['W1'].shape == (4, 3) and np.allclose(g['W1'][3], [-39200, -1350, -1635])
      assert np.allclose(g['w2'], [1129000, 41000, 174500, 30500]) and np.isclose(g['b2'], 530)
      """,
      """
      def backward(X, y, W1, b1, w2, b2):
          Z1 = X @ W1.T + b1
          A1 = np.maximum(Z1, 0)
          d = 2 * (A1 @ w2 + b2 - y) / len(y)
          G1 = np.outer(d, w2) * (Z1 > 0)
          return {'W1': G1.T @ X, 'b1': G1.sum(axis=0), 'w2': A1.T @ d, 'b2': d.sum()}
      """,
      hints=["Forward first, keeping `Z1` and `A1`.", "Then `d`, then the output grads, then `G1`, then the first-layer grads.", "Put them in a dict."],
      inputs=[("X", "`(N, 3)`."), ("y", "`(N,)`."), ("W1", "`(4, 3)`."), ("b1", "`(4,)`."), ("w2", "`(4,)`."), ("b2", "a number.")],
      returns="a dict of gradients with the same shapes as the parameters.",
      example=(SET, "backward(X, y, W1, b1, w2, b2)['b1']", "np.array([530., 270., 230., -370.])"),
      note="**Walkthrough:** five drills chained. Neuron 3's weights have negative slopes: its output weight is −1, so lowering the guess means *raising* that neuron.\n\n**Common mistake:** computing `G1` with the guesses instead of `d`."),
    C("bp-d7",
      "**What it's for:** proving the backward pass right. Write `check_W1(X, y, W1, b1, w2, b2, i, j)`: the central-difference slope of the loss with respect to the single weight `W1[i, j]` (h = 1e-4).",
      """
      import numpy as np

      def check_W1(X, y, W1, b1, w2, b2, i, j):
          pass
      """,
      SETT + """
      assert np.isclose(check_W1(X, y, W1, b1, w2, b2, 0, 0), 47800, rtol=1e-6)
      assert np.isclose(check_W1(X, y, W1, b1, w2, b2, 2, 0), 22525, rtol=1e-6)
      assert W1[0, 0] == 20, 'leave W1 unchanged'
      """,
      """
      def check_W1(X, y, W1, b1, w2, b2, i, j):
          def L(W):
              y_hat = np.maximum(X @ W.T + b1, 0) @ w2 + b2
              return ((y_hat - y) ** 2).mean()
          E = np.zeros_like(W1); E[i, j] = 1e-4
          return (L(W1 + E) - L(W1 - E)) / 2e-4
      """,
      hints=["Write the loss as a function of `W1` alone.", "Nudge one entry: `E = np.zeros_like(W1); E[i, j] = h`.", "`(L(W1 + E) - L(W1 - E)) / (2 * h)`."],
      inputs=[("X, y, W1, b1, w2, b2", "as in `backward`."), ("i", "int: row of `W1` (neuron)."), ("j", "int: column of `W1` (feature).")],
      returns="a number: approximately $\\partial L / \\partial W_1[i, j]$.",
      example=(SET, "round(check_W1(X, y, W1, b1, w2, b2, 0, 0))", "47800"),
      note="**Walkthrough:** the nudge test agrees with `backward` to many digits. Real projects run this check on a few weights whenever they write a backward pass by hand.\n\n**Common mistake:** nudging a neuron whose $Z$ is exactly 0: ReLU's corner makes the two sides disagree. Pick weights away from corners."),
    C("bp-d8",
      "**What it's for:** training lesson 0's network for real. Write `train(X, y, W1, b1, w2, b2, lr, steps)`: repeat forward, backward, update (every parameter minus `lr` times its gradient). Return the final loss and parameters as `(loss, W1, b1, w2, b2)`. Don't modify the arrays you were given.",
      """
      import numpy as np

      def train(X, y, W1, b1, w2, b2, lr, steps):
          pass
      """,
      SETT + """
      loss, *_ = train(X, y, W1, b1, w2, b2, 1e-6, 0)
      assert np.isclose(loss, 106875)
      loss, nW1, nb1, nw2, nb2 = train(X, y, W1, b1, w2, b2, 1e-6, 2000)
      assert loss < 12000, loss
      assert W1[0, 0] == 20 and nW1.shape == (4, 3)
      """,
      """
      def train(X, y, W1, b1, w2, b2, lr, steps):
          W1, b1, w2 = W1.copy(), b1.copy(), w2.copy()
          for _ in range(steps):
              Z1 = X @ W1.T + b1; A1 = np.maximum(Z1, 0)
              d = 2 * (A1 @ w2 + b2 - y) / len(y)
              G1 = np.outer(d, w2) * (Z1 > 0)
              W1 -= lr * (G1.T @ X); b1 -= lr * G1.sum(axis=0)
              w2 -= lr * (A1.T @ d); b2 -= lr * d.sum()
          y_hat = np.maximum(X @ W1.T + b1, 0) @ w2 + b2
          return ((y_hat - y) ** 2).mean(), W1, b1, w2, b2
      """,
      hints=["Copy the arrays first so updates don't change the caller's.", "Inside the loop: the `backward` steps, then four updates.", "After the loop, compute the loss once more and return it with the parameters."],
      inputs=[("X, y, W1, b1, w2, b2", "as in `backward`."), ("lr", "learning rate, e.g. `1e-6`."), ("steps", "int.")],
      returns="a tuple `(loss, W1, b1, w2, b2)` after training.",
      example=(SET, "round(train(X, y, W1, b1, w2, b2, 1e-6, 0)[0])", "106875"),
      tools=["`a.copy()` makes an independent array. Demo: `b = a.copy(); b[0] = 9` leaves `a` unchanged."],
      note="**Walkthrough:** 2000 steps take the loss from 106875 to about 11500: the average miss falls from about 327 to about 107. Try `lr = 3e-6`: the loss explodes past 2 million, the classic sign of a learning rate that's too big. Stage 5 handles this properly.\n\n**Common mistake:** `W1 -= ...` without copying first changes the caller's `W1` in place, so the second call starts from trained weights."),
    E("bp-p5", "Why does backprop go from the loss to the first layer rather than the other way, and what does the forward pass have to save?",
      ["Each layer's gradient needs the slope of the loss with respect to that layer's output",
       "That slope is only known once the layers after it have been handled",
       "Going backward computes each one once and reuses it for the layer before",
       "The forward pass saves the inputs to each layer and the pre-activations (Z1) for the ReLU mask"],
      hints=["What does `hidden_grad` need as input?"]),
  ],
  "reviewPool": [
    M("bp-r1", "In `G1 = np.outer(d, w2) * (Z1 > 0)`, what shape is `G1` for 32 apartments and 4 hidden neurons? Write `m x n`.", "32x4",
      accepted=["32 x 4", "(32,4)", "32×4"], hints=["`d` is `(32,)`, `w2` is `(4,)`."], solution="$32 \\times 4$."),
    M("bp-r2", "Doubling every miss doubles which of these: the loss or the gradients? Answer `loss` or `gradients`.", "gradients",
      accepted=["Gradients", "the gradients"], hints=["Loss is quadratic in the misses; $\\delta$ is linear."], solution="The gradients double (they are linear in the misses); the loss quadruples."),
    M("bp-r3", "Learning rate $10^{-6}$, gradient 47800. How much does $W_1[0, 0]$ change in one step?", "-0.0478",
      accepted=["−0.0478"], tol=1e-6, hints=["$-\\text{lr} \\times$ gradient."], solution="$-0.0478$."),
    C("bp-r4",
      "**What it's for:** a one-line sanity check that runs after any backward pass. Write `shapes_match(params, grads)`: True if every gradient in the dict `grads` has the same shape as the parameter with the same key in `params`.",
      """
      import numpy as np

      def shapes_match(params, grads):
          pass
      """,
      """
      import numpy as np
      p = {'W1': np.zeros((4, 3)), 'b2': 0.0}
      assert shapes_match(p, {'W1': np.ones((4, 3)), 'b2': 1.0}) is True
      assert shapes_match(p, {'W1': np.ones((3, 4)), 'b2': 1.0}) is False
      """,
      """
      def shapes_match(params, grads):
          return all(np.shape(params[k]) == np.shape(grads[k]) for k in params)
      """,
      hints=["Compare shapes key by key.", "`np.shape(v)` works for numbers too (it gives `()`).", "`all(... for k in params)`."],
      inputs=[("params", "a dict of NumPy arrays or numbers."), ("grads", "a dict with the same keys.")],
      returns="a bool.",
      example=("", "shapes_match({'w': np.zeros(3)}, {'w': np.ones(3)})", "True"),
      tools=["`all(gen)` is True if every item is True. Demo: `all(x > 0 for x in [1, 2])` is `True`."],
      note="**Walkthrough:** a transposed `dW` is the most common backprop bug; this check catches it before training goes wrong silently.\n\n**Common mistake:** `.shape` fails on a plain Python number; `np.shape` doesn't."),
    E("bp-r5", "A hidden neuron's Z is negative for all five apartments. What are its gradients, and what does that mean for training?",
      ["ReLU's mask is 0 for all apartments", "So its column of G1 is zero", "Its weights, bias and output weight get zero or no useful gradient", "It never changes: a dead neuron"],
      hints=["Look at the mask."]),
  ],
  "selfExplanation": {
    "prompt": "Walk through one training step for lesson 0's rent network: forward pass, each backward step in order, and the update.",
    "rubric": [
      "Forward pass computes Z1, A1, guesses and loss, saving Z1 and A1",
      "Backward starts from d = 2(y_hat - y)/N and gets the output-layer gradients A1ᵀd and sum(d)",
      "Slopes go back through w2 (outer product) and the ReLU mask to give G1",
      "First-layer gradients are G1ᵀX and the column sums; every parameter steps against its gradient"
    ]
  }
}
