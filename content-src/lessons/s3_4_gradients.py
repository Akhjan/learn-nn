FILE = "lesson-calc-gradients"
XY = "X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5],\n              [120, 4, 6.0], [65, 2, 2.0]])\ny = np.array([1200, 1900, 1100, 2300, 1500.])"
XYT = """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      y = np.array([1200, 1900, 1100, 2300, 1500.])"""
LESSON = {
  "topicID": "calc-gradients",
  "masteryStreak": 8,
  "resources": [
    R("Khan Academy, Multivariable calculus: partial derivatives and the gradient", "https://www.khanacademy.org/math/multivariable-calculus/multivariable-derivatives", "watch",
      "Watch first: short visual videos by Grant Sanderson (3Blue1Brown)."),
    R("Andrew Ng, Machine Learning Specialization course 1, week 2: gradient descent for multiple linear regression", "https://www.coursera.org/learn/supervised-machine-learning-regression-and-classification", "watch",
      "Go deeper: the same vectorised gradient on house prices (free to audit)."),
    R("Parr & Howard, The Matrix Calculus You Need for Deep Learning, sections on partial derivatives and gradients", "https://explained.ai/matrix-calculus/", "read",
      "Go deeper: written for exactly this step from one variable to many."),
    R("Mathematics for Machine Learning, ch. 5.2: Partial differentiation and gradients", "https://mml-book.github.io/book/mml-book.pdf", "read", "Optional, more formal."),
  ],
  "intro": r"""### Why you need this

So far the error depended on one weight. Lesson 0's first neuron has three weights (area, rooms, km) and a bias, and all four need adjusting at once. Which way should each one move, and by how much? Ask the one-weight question four times, each time nudging one weight and freezing the rest. The four answers, side by side, are the **gradient**.

### The idea, with small numbers

Apartment 0 is $x = (50, 2, 3)$, rent 1200. The neuron with weights $(20, 100, -50)$ and bias 200 guesses 1250: miss $+50$, squared error 2500.

Nudge only the area weight: the guess moves by $50$ per unit (the area), so the error's slope is $2 \times 50 \times 50 = 5000$. Nudge only the rooms weight: the guess moves by 2 per unit, slope $2 \times 50 \times 2 = 200$. The km weight: $2 \times 50 \times 3 = 300$. The bias: $2 \times 50 \times 1 = 100$.

So the gradient for the weights is $(5000, 200, 300)$, which is just $2 \times \text{miss} \times x$. All positive: the guess is too high, so every weight should drop, the area weight fastest because area is the biggest input.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $\frac{\partial L}{\partial w_1}$ | "partial L, partial w one" | slope of $L$ when only $w_1$ moves | $5000$ |
| $\nabla_w L$ | "grad L with respect to w" | all the partials in a vector, shape of $w$ | $(5000, 200, 300)$ |
| $X^\top$ | "X transpose" | from stage 2: rows become columns | shape $(d, N)$ |
| $\nabla_w \text{MSE} = \frac{2}{N} X^\top (Xw + b - y)$ | | the gradient over all $N$ apartments | shape $(d,)$ = $(3,)$ |

The gradient points in the direction that **raises** $L$ fastest. Training steps the other way: $w \leftarrow w - \text{lr} \cdot \nabla_w L$.

### In NumPy

```python
m = X @ w + b - y                 # (5,) misses: [50, 125, -125, 400, 100]
grad_w = 2 * X.T @ m / len(y)     # (3,)  [25050, 860, 1150]
grad_b = (2 * m).mean()           # 220
```

### Where this shows up in a neural network

Every parameter tensor in a network gets a gradient of exactly its own shape: a `(4, 3)` weight matrix gets a `(4, 3)` gradient. An optimiser is just a rule for using those gradients.""",
  "workedExample": {
    "title": "The gradient over all five apartments",
    "problem": "Same neuron, $w = (20, 100, -50)$, $b = 200$, all five apartments. Find $\\nabla_w$ of the mean squared error.",
    "steps": [
      "Forward: guesses $Xw + b = (1250, 2025, 975, 2700, 1600)$, misses $m = (50, 125, -125, 400, 100)$. Shapes: $(5, 3)(3,) \\to (5,)$.",
      "Each apartment $i$ contributes $2 m_i x_i$. Adding them up is $2 X^\\top m$: shapes $(3, 5)(5,) \\to (3,)$.",
      "$X^\\top m$: area column $50 \\cdot 50 + 80 \\cdot 125 + 35 \\cdot(-125) + 120 \\cdot 400 + 65 \\cdot 100 = 62625$; the other columns give 2150 and 2875.",
      "Times $2/N = 2/5$: $\\nabla_w = (25050, 860, 1150)$. All positive: the neuron guesses too high overall (mean miss 110), so all three weights should come down."
    ]
  },
  "fadedExample": {
    "title": "Partials of a two-variable function",
    "problem": "$f(x, y) = x^2 y$. Find the gradient at $(1, 3)$.",
    "steps": [
      step("For $\\partial f/\\partial x$, treat $y$ as a constant: $f = y \\cdot x^2$."),
      blank("$\\partial f / \\partial x = 2xy = $", "6"),
      step("For $\\partial f/\\partial y$, treat $x$ as a constant: $f = x^2 \\cdot y$."),
      blank("$\\partial f / \\partial y = x^2 = $", "1"),
      step("So $\\nabla f(1, 3) = (6, 1)$: moving in $x$ raises $f$ six times faster than moving in $y$."),
    ]
  },
  "practice": [
    M("grd-p1", "$f(x, y) = 3x + 4y$. What is $\\partial f/\\partial y$?", "4", hints=["Freeze $x$."], solution="4."),
    M("grd-p2", "The gradient of $3x + 4y$ is $(3, 4)$. What is its length?", "5", hints=["$\\sqrt{9 + 16}$."], solution="5."),
    M("grd-p3", "One apartment $x = (80, 3, 1.5)$ has miss $+125$. What is $\\partial L / \\partial w_{\\text{rooms}}$ for $L = $ miss²?", "750",
      hints=["$2 \\times \\text{miss} \\times x_{\\text{rooms}}$."], solution="$2 \\times 125 \\times 3 = 750$."),
    M("grd-p4", "A layer's weight matrix $W$ has shape $(4, 3)$. How many numbers are in $\\nabla_W L$?", "12",
      hints=["A gradient has the shape of what it's taken with respect to."], solution="12: one partial per weight."),
    C("grd-d1",
      "**What it's for:** a partial derivative is a nudge test on one input with the others frozen. Write `partial(f, v, j, h=1e-5)`: the central-difference slope of `f` at the point `v` when only entry `j` is nudged.",
      """
      import numpy as np

      def partial(f, v, j, h=1e-5):
          pass
      """,
      """
      import numpy as np
      f = lambda v: v[0] ** 2 * v[1]
      v = np.array([1., 3.])
      assert np.isclose(partial(f, v, 0), 6) and np.isclose(partial(f, v, 1), 1)
      assert np.allclose(v, [1, 3]), 'do not change v itself'
      """,
      """
      def partial(f, v, j, h=1e-5):
          e = np.zeros_like(v)
          e[j] = h
          return (f(v + e) - f(v - e)) / (2 * h)
      """,
      hints=["Build a nudge vector that is 0 everywhere except entry `j`.", "`e = np.zeros_like(v); e[j] = h`.", "`(f(v + e) - f(v - e)) / (2 * h)`."],
      inputs=[("f", "a function taking a 1-D NumPy array and returning a number."), ("v", "a 1-D float NumPy array `(n,)`: the point."), ("j", "an int: which entry to nudge (counting from 0)."), ("h", "the nudge size.")],
      returns="a number: approximately $\\partial f / \\partial v_j$ at `v`.",
      example=("f = lambda v: v[0] ** 2 * v[1]", "round(partial(f, np.array([1., 3.]), 0), 4)", "6.0"),
      tools=["`np.zeros_like(v)` is an array of zeros with `v`'s shape and type. Demo: `np.zeros_like(np.array([1., 3.]))` is `[0., 0.]`."],
      note="**Walkthrough:** `v + e` moves only coordinate `j`; the rest stay frozen, which is exactly what \"partial\" means.\n\n**Common mistake:** `v[j] += h` changes the caller's array and every later call sees the shifted point."),
    C("grd-d2",
      "**What it's for:** the full numerical gradient, used to check any formula. Write `num_grad(f, v, h=1e-5)`: an array of the partials of `f` at `v`, one per entry.",
      """
      import numpy as np

      def num_grad(f, v, h=1e-5):
          pass
      """,
      """
      import numpy as np
      g = num_grad(lambda v: v[0] ** 2 * v[1], np.array([1., 3.]))
      assert g.shape == (2,) and np.allclose(g, [6, 1])
      a = np.array([2., -1., 4.])
      assert np.allclose(num_grad(lambda v: a @ v, np.zeros(3)), a)
      """,
      """
      def num_grad(f, v, h=1e-5):
          g = np.zeros_like(v)
          for j in range(len(v)):
              e = np.zeros_like(v); e[j] = h
              g[j] = (f(v + e) - f(v - e)) / (2 * h)
          return g
      """,
      hints=["One partial per entry: loop over `j`.", "Reuse the nudge-vector idea from `partial`.", "Fill `g[j]` and return `g`."],
      inputs=[("f", "a function from a 1-D NumPy array to a number."), ("v", "a 1-D float NumPy array `(n,)`."), ("h", "the nudge size.")],
      returns="a 1-D NumPy array `(n,)`: the numerical gradient.",
      example=("", "num_grad(lambda v: v[0] ** 2 * v[1], np.array([1., 3.]))", "np.array([6., 1.])"),
      note="**Walkthrough:** a loop over coordinates is fine here: it's a checking tool, and each coordinate needs its own two evaluations. Note $a \\cdot v$ has gradient $a$: each weight's partial is its input.\n\n**Common mistake:** returning a Python list; tests compare shapes, so return an array."),
    C("grd-d3",
      "**What it's for:** the exact gradient for one apartment, the intro's calculation. For guess $= x \\cdot w + b$ and $L = $ miss², write `grad_one(w, b, x, y)` returning `(grad_w, grad_b)`.",
      """
      import numpy as np

      def grad_one(w, b, x, y):
          pass
      """,
      """
      import numpy as np
      gw, gb = grad_one(np.array([20., 100., -50.]), 200., np.array([50., 2., 3.]), 1200.)
      assert np.allclose(gw, [5000, 200, 300]) and np.isclose(gb, 100)
      """,
      """
      def grad_one(w, b, x, y):
          m = x @ w + b - y
          return 2 * m * x, 2 * m
      """,
      hints=["Miss: `x @ w + b - y`, one number.", "Each weight's partial is `2 * m` times its input.", "Return `2 * m * x, 2 * m`."],
      inputs=[("w", "a 1-D NumPy array `(d,)`: weights, `d` features."), ("b", "a number: bias."), ("x", "a 1-D NumPy array `(d,)`: one apartment."), ("y", "a number: its rent.")],
      returns="a tuple: `grad_w` of shape `(d,)` and `grad_b`, a number.",
      example=("", "grad_one(np.array([20., 100., -50.]), 200., np.array([50., 2., 3.]), 1200.)", "(np.array([5000., 200., 300.]), 100.0)"),
      note="**Walkthrough:** miss 50, so $2m = 100$; times $x = (50, 2, 3)$ gives $(5000, 200, 300)$.\n\n**Common mistake:** `2 * m * w`: the weight's own value isn't its slope; its input is."),
    C("grd-d4",
      "**What it's for:** the vectorised gradient for the whole table, the line inside every linear-regression trainer. Write `mse_grad(X, y, w, b)` returning `(grad_w, grad_b)` for the mean squared error of guesses `X @ w + b`.",
      """
      import numpy as np

      def mse_grad(X, y, w, b):
          pass
      """,
      XYT + """
      gw, gb = mse_grad(X, y, np.array([20., 100., -50.]), 200.)
      assert gw.shape == (3,) and np.allclose(gw, [25050, 860, 1150]) and np.isclose(gb, 220)
      """,
      """
      def mse_grad(X, y, w, b):
          m = X @ w + b - y                 # (N,)
          return 2 * X.T @ m / len(y), (2 * m).mean()
      """,
      hints=["Misses for all apartments: `m = X @ w + b - y`, shape `(N,)`.", "Summing `2 * m[i] * X[i]` over rows is `2 * X.T @ m`.", "Divide by `N` (`len(y)`); the bias gets `(2 * m).mean()`."],
      inputs=[("X", "a 2-D NumPy array `(N, d)`: `N` apartments, `d` features."), ("y", "a 1-D NumPy array `(N,)`: rents."), ("w", "a 1-D NumPy array `(d,)`."), ("b", "a number.")],
      returns="a tuple: `grad_w` shape `(d,)`, `grad_b` a number.",
      example=(XY, "mse_grad(X, y, np.array([20., 100., -50.]), 200.)", "(np.array([25050., 860., 1150.]), 220.0)"),
      tools=["`X.T @ m` with `X` `(N, d)` and `m` `(N,)` gives `(d,)`: entry `j` is $\\sum_i X_{ij} m_i$."],
      note="**Walkthrough:** `X.T @ m` adds up every apartment's miss times its features, all columns at once. Shapes: `(3, 5) @ (5,) -> (3,)`, matching `w`.\n\n**Common mistake:** `X @ m` fails (shapes `(5, 3)` and `(5,)` don't line up); the transpose is what makes the shapes work."),
    C("grd-d5",
      "**What it's for:** a gradient check, the standard test before trusting a gradient formula. Write `grad_check(X, y, w, b)`: compare `grad_w` from the formula with the numerical gradient of the MSE over `w` (h = 1e-5) and return the largest absolute difference.",
      """
      import numpy as np

      def grad_check(X, y, w, b):
          pass
      """,
      XYT + """
      assert grad_check(X, y, np.array([20., 100., -50.]), 200.) < 1e-2
      assert grad_check(X, y, np.array([0., 0., 0.]), 0.) < 1e-2
      """,
      """
      def grad_check(X, y, w, b):
          m = X @ w + b - y
          exact = 2 * X.T @ m / len(y)
          L = lambda v: ((X @ v + b - y) ** 2).mean()
          h, num = 1e-5, np.zeros_like(w)
          for j in range(len(w)):
              e = np.zeros_like(w); e[j] = h
              num[j] = (L(w + e) - L(w - e)) / (2 * h)
          return np.abs(exact - num).max()
      """,
      hints=["Two gradients: the formula (`mse_grad`) and nudges (`num_grad`).", "For the nudges, define `L = lambda v: ((X @ v + b - y) ** 2).mean()`.", "`np.abs(exact - num).max()`."],
      inputs=[("X", "`(N, d)` NumPy array."), ("y", "`(N,)` NumPy array."), ("w", "`(d,)` float NumPy array."), ("b", "a number.")],
      returns="a number: the worst disagreement (tiny if the formula is right).",
      example=(XY, "grad_check(X, y, np.array([20., 100., -50.]), 200.) < 1e-2", "True"),
      note="**Walkthrough:** both methods should agree to about 6 digits. The gap isn't exactly 0 because the nudge test has rounding error.\n\n**Common mistake:** a nudge `h` like 1e-10 makes rounding error *worse*, not better; 1e-5 is a good default."),
    C("grd-d6",
      "**What it's for:** the gradient's direction is the steepest way uphill. Write `steepest(g)`: the unit-length vector pointing the same way as `g`.",
      """
      import numpy as np

      def steepest(g):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(steepest(np.array([3., 4.])), [0.6, 0.8])
      u = steepest(np.array([5000., 200., 300.]))
      assert np.isclose(np.linalg.norm(u), 1)
      """,
      """
      def steepest(g):
          return g / np.linalg.norm(g)
      """,
      hints=["Divide by the length.", "Length from stage 2: `np.linalg.norm(g)`.", "`g / np.linalg.norm(g)`."],
      inputs=[("g", "a 1-D NumPy array `(n,)`, not all zeros: a gradient.")],
      returns="a 1-D NumPy array `(n,)` of length 1.",
      example=("", "steepest(np.array([3., 4.]))", "np.array([0.6, 0.8])"),
      note="**Walkthrough:** $(3, 4)$ has length 5, so the unit vector is $(0.6, 0.8)$. For apartment 0 the direction is almost pure 'area weight': the gradient is dominated by the biggest input.\n\n**Common mistake:** dividing by `g.sum()` doesn't give length 1."),
    C("grd-d7",
      "**What it's for:** how fast $L$ changes if you walk in any direction `u`: the dot product of the gradient with `u`. Write `directional(g, u)` returning $\\nabla L \\cdot u$ for a unit vector `u`.",
      """
      import numpy as np

      def directional(g, u):
          pass
      """,
      """
      import numpy as np
      g = np.array([3., 4.])
      assert np.isclose(directional(g, np.array([1., 0.])), 3)
      assert np.isclose(directional(g, np.array([0.6, 0.8])), 5)
      assert np.isclose(directional(g, np.array([-0.8, 0.6])), 0)
      """,
      """
      def directional(g, u):
          return g @ u
      """,
      hints=["It's a dot product.", "`g @ u`.", "Return it."],
      inputs=[("g", "a 1-D NumPy array `(n,)`: the gradient."), ("u", "a 1-D NumPy array `(n,)` of length 1: a direction.")],
      returns="a number: the slope of $L$ when walking along `u`.",
      example=("", "directional(np.array([3., 4.]), np.array([0.6, 0.8]))", "5.0"),
      note="**Walkthrough:** along the gradient the slope is its length (5): the steepest possible. At right angles it's 0: a contour line. Opposite, it's −5: steepest downhill, the direction training takes.\n\n**Common mistake:** forgetting `u` must have length 1; otherwise the answer is scaled."),
    C("grd-d8",
      "**What it's for:** one gradient-descent step on every parameter at once. Write `gd_step(X, y, w, b, lr)` returning the new `(w, b)` after one step against the MSE gradient.",
      """
      import numpy as np

      def gd_step(X, y, w, b, lr):
          pass
      """,
      XYT + """
      w, b = gd_step(X, y, np.array([20., 100., -50.]), 200., 1e-5)
      assert np.allclose(w, [19.7495, 99.9914, -50.0115]) and np.isclose(b, 199.9978)
      L = lambda w, b: ((X @ w + b - y) ** 2).mean()
      assert L(w, b) < L(np.array([20., 100., -50.]), 200.)
      """,
      """
      def gd_step(X, y, w, b, lr):
          m = X @ w + b - y
          gw, gb = 2 * X.T @ m / len(y), (2 * m).mean()
          return w - lr * gw, b - lr * gb
      """,
      hints=["Compute both gradients (`mse_grad`).", "Then subtract `lr` times each.", "Return `w - lr * gw, b - lr * gb`."],
      inputs=[("X", "`(N, d)` NumPy array."), ("y", "`(N,)` NumPy array."), ("w", "`(d,)` NumPy array."), ("b", "a number."), ("lr", "the learning rate, a small positive number.")],
      returns="a tuple: new `w` `(d,)` and new `b`.",
      example=(XY, "gd_step(X, y, np.array([20., 100., -50.]), 200., 1e-5)[1]", "199.9978"),
      note="**Walkthrough:** with lr 1e-5 the area weight drops by 0.25, the rest barely move; the loss goes down from 40750.\n\n**Common mistake:** updating `w` first and then computing the bias gradient from the *new* `w`; compute both gradients before changing anything."),
    C("grd-d9",
      "**What it's for:** why features get rescaled before training. Write `standardize(X)` returning `(X - mean) / std` per column (each feature then has mean 0 and spread 1).",
      """
      import numpy as np

      def standardize(X):
          pass
      """,
      XYT + """
      Z = standardize(X)
      assert Z.shape == (5, 3)
      assert np.allclose(Z.mean(axis=0), 0) and np.allclose(Z.std(axis=0), 1)
      assert np.isclose(Z[3, 0], 50 / 29.154759, atol=1e-5)
      """,
      """
      def standardize(X):
          return (X - X.mean(axis=0)) / X.std(axis=0)
      """,
      hints=["One mean and one std per column: `axis=0`.", "Broadcasting subtracts `(3,)` from `(5, 3)`.", "`(X - X.mean(axis=0)) / X.std(axis=0)`."],
      inputs=[("X", "a 2-D NumPy array `(N, d)` with no constant column.")],
      returns="a 2-D NumPy array `(N, d)`: each column with mean 0 and standard deviation 1.",
      example=(XY, "standardize(X)[:, 1].round(3)", "np.array([-0.392, 0.588, -1.373, 1.569, -0.392])"),
      tools=["`X.std(axis=0)` is each column's spread (standard deviation). Demo: `np.array([[1.], [3.]]).std(axis=0)` is `[1.]`."],
      note="**Walkthrough:** areas are in the tens, rooms in single digits, so the raw gradient is dominated by the area weight (25050 vs 860). After standardising, every feature is on the same scale and one learning rate suits all weights.\n\n**Common mistake:** `axis=1` standardises each apartment across its mixed features, which is meaningless."),
    C("grd-d10",
      "**What it's for:** a full linear-regression trainer, gradient descent only. Write `train_linear(X, y, lr, steps)`: standardise `X` (previous drill), start from zero weights and bias, take `steps` gradient-descent steps on the MSE, return `(w, b)` for the standardised features.",
      """
      import numpy as np

      def train_linear(X, y, lr, steps):
          pass
      """,
      XYT + """
      w, b = train_linear(X, y, 0.1, 5000)
      assert np.allclose(w, [483.782, 78.377, -146.109], atol=0.01) and np.isclose(b, 1600, atol=0.01)
      """,
      """
      def train_linear(X, y, lr, steps):
          Z = (X - X.mean(axis=0)) / X.std(axis=0)
          w, b = np.zeros(Z.shape[1]), 0.0
          for _ in range(steps):
              m = Z @ w + b - y
              w, b = w - lr * 2 * Z.T @ m / len(y), b - lr * (2 * m).mean()
          return w, b
      """,
      hints=["Standardise first, then the `gd_step` loop.", "Start with `w = np.zeros(d)`, `b = 0.0`.", "Loop `steps` times; return `(w, b)`."],
      inputs=[("X", "`(N, d)` NumPy array of raw features."), ("y", "`(N,)` NumPy array."), ("lr", "learning rate, e.g. `0.1`."), ("steps", "int.")],
      returns="a tuple: `w` `(d,)` and `b`, the trained weights for the standardised features.",
      example=(XY, "train_linear(X, y, 0.1, 5000)[1].round(2)", "1600.0"),
      note="**Walkthrough:** on standardised data the bias converges to the mean rent (1600) and the weights to the least-squares answer from stage 2: +484 rent per standard deviation of area, +78 per s.d. of rooms, −146 per s.d. of distance. Same answer, found by walking downhill.\n\n**Common mistake:** skipping standardisation with lr 0.1: the area weight's huge gradient makes the steps explode to `inf`."),
    E("grd-p5", "Why does the gradient point in the direction of steepest increase, and what does training do with it?",
      ["The slope in a direction u is the gradient dotted with u",
       "A dot product with a unit vector is largest when u points along the gradient",
       "So the gradient direction is steepest uphill and its length is that slope",
       "Training steps the opposite way, scaled by the learning rate"],
      hints=["Use the directional-slope drill."]),
  ],
  "reviewPool": [
    M("grd-r1", "$f(x, y) = xy + y^2$. What is $\\partial f / \\partial y$ at $(2, 1)$?", "4", hints=["$x + 2y$."], solution="$2 + 2 = 4$."),
    M("grd-r2", "$f(w) = a \\cdot w$ with $a = (2, -1, 4)$. What is $\\partial f/\\partial w_3$ (counting from 1)?", "4", hints=["The gradient of $a \\cdot w$ is $a$."], solution="4."),
    M("grd-r3", "Gradient $(3, 4)$. Slope when walking in the direction $(0, 1)$?", "4", hints=["Dot product."], solution="4."),
    C("grd-r4",
      "**What it's for:** the squared length $w \\cdot w$ (used to keep weights small) and its gradient $2w$. Write `sq_norm_and_grad(w)` returning `(w @ w, 2 * w)`.",
      """
      import numpy as np

      def sq_norm_and_grad(w):
          pass
      """,
      """
      import numpy as np
      v, g = sq_norm_and_grad(np.array([3., 4.]))
      assert np.isclose(v, 25) and np.allclose(g, [6, 8])
      """,
      """
      def sq_norm_and_grad(w):
          return w @ w, 2 * w
      """,
      hints=["$\\sum_j w_j^2$ is `w @ w`.", "Each partial is $2 w_j$.", "Return both."],
      inputs=[("w", "a 1-D NumPy array `(d,)`.")],
      returns="a tuple: a number and an array `(d,)`.",
      example=("", "sq_norm_and_grad(np.array([3., 4.]))", "(25.0, np.array([6., 8.]))"),
      note="**Walkthrough:** freezing all but $w_j$, the sum is $w_j^2 + $ constant, slope $2w_j$.\n\n**Common mistake:** returning `2 * w @ w`, a number, for the gradient."),
    E("grd-r5", "Why do raw features on very different scales make gradient descent awkward?",
      ["Each weight's gradient is scaled by its feature's size", "Big features get huge gradients, small ones tiny", "One learning rate is then too big for some weights and too small for others", "Standardising puts all features on the same scale"],
      hints=["Compare the area and rooms gradients."]),
  ],
  "selfExplanation": {
    "prompt": "Explain the gradient of the mean squared error for the rent model: what each entry means, why it's 2/N X^T (Xw + b - y), and how training uses it.",
    "rubric": [
      "Each entry is a partial derivative: one weight moves, the others are frozen",
      "One apartment contributes 2 × miss × its features",
      "Summing over apartments is X^T times the misses, divided by N",
      "Training moves w against the gradient by the learning rate"
    ]
  }
}
