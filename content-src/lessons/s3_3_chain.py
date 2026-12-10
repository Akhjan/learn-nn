FILE = "lesson-calc-chain"
A5 = "area = np.array([50, 80, 35, 120, 65.])\nrent = np.array([1200, 1900, 1100, 2300, 1500.])"
LESSON = {
  "topicID": "calc-chain",
  "masteryStreak": 8,
  "resources": [
    R("3Blue1Brown, Essence of Calculus ch. 4: Visualizing the chain rule and product rule", "https://www.3blue1brown.com/lessons/chain-rule-and-product-rule", "watch",
      "Watch first: nudges passing through a chain of functions."),
    R("Andrew Ng, Neural Networks and Deep Learning, week 2: computation graph and derivatives with a computation graph", "https://www.coursera.org/learn/neural-networks-deep-learning", "watch",
      "Go deeper: the left-to-right then right-to-left picture this lesson uses (free to audit)."),
    R("Andrej Karpathy, The spelled-out intro to neural networks and backpropagation: building micrograd", "https://www.youtube.com/watch?v=VMj-3S1tku0", "watch",
      "Go deeper: builds this lesson's graph idea into a tiny autograd engine, line by line."),
    R("Stanford CS231n notes: Backpropagation, intuitions", "https://cs231n.github.io/optimization-2/", "read"),
  ],
  "intro": r"""### Why you need this

The rent error isn't one function; it's a chain. The weight makes a guess, the guess makes a miss, the miss makes a squared error. Lesson 0's network is a longer chain: layer, ReLU, layer, error. You don't want a new formula for every chain. The **chain rule** says: find the slope of each link on its own, then multiply.

### The idea, with small numbers

Apartment 0, weight 20. Follow the numbers forward, and next to each step write how much it reacts to a nudge in the step before:

| Step | Value | Reacts to the step before by |
|---|---|---|
| guess $= 50w$ | 1000 | ×50 (each unit of $w$ adds 50) |
| miss $=$ guess $- 1200$ | −200 | ×1 |
| error $=$ miss² | 40000 | ×(2 × miss) = ×(−400) |

Nudge $w$ by 0.01: the guess moves 0.5, the miss moves 0.5, the error moves $0.5 \times (-400) = -200$. Per unit of $w$: $50 \times 1 \times (-400) = -20000$. The same answer as the nudge test, from three easy slopes **multiplied together**.

Doing it in that order, values forward, then slopes multiplied from the error back to the weight, is called the **forward pass** and the **backward pass**. The drawing of the steps is a **computation graph**.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $f(g(x))$ | "f of g of x" | do $g$, then feed its output to $f$ | error(miss(guess($w$))) |
| local slope | "local slope" | how one step reacts to its own input | 50, 1, −400 |
| $\frac{dL}{dw} = \frac{dL}{dm}\cdot\frac{dm}{dg}\cdot\frac{dg}{dw}$ | "d L d w equals ..." | multiply local slopes along the chain | $(-400)(1)(50)$ |
| $L$ | "L, the loss" | the error number training shrinks | 40000 |

### In NumPy

```python
w, a, y = 20.0, 50.0, 1200.0
g = w * a; m = g - y; L = m ** 2          # forward: 1000, -200, 40000
dL_dm = 2 * m; dL_dg = dL_dm * 1; dL_dw = dL_dg * a   # backward: -20000
```

### Where this shows up in a neural network

This *is* backpropagation. A network is a long computation graph; the backward pass walks it from the loss to every weight, multiplying local slopes. PyTorch's `loss.backward()` does exactly this.""",
  "workedExample": {
    "title": "A ReLU neuron, forward then backward",
    "problem": "Lesson 0's 'near the centre' neuron: $z = 300 - 100k$, output $a = \\text{ReLU}(z)$, for $k = 0.5$ km. Suppose the loss is $L = (a - 200)^2$. Find $dL/dk$.",
    "steps": [
      "Forward: $z = 300 - 50 = 250$; $a = 250$; miss $= 50$; $L = 2500$.",
      "Local slopes: $dL/da = 2 \\times 50 = 100$; $da/dz = 1$ because $z > 0$; $dz/dk = -100$.",
      "Multiply: $dL/dk = 100 \\times 1 \\times (-100) = -10000$: moving further out lowers this neuron's output, which lowers the loss.",
      "If $k$ were 6, $z = -300$, ReLU's slope is 0 and $dL/dk = 0$: a silent neuron passes no slope back."
    ]
  },
  "fadedExample": {
    "title": "Chain rule on a squared line",
    "problem": "Find the slope of $(3x + 1)^2$ at $x = 1$.",
    "steps": [
      step("Inner: $u = 3x + 1$. Outer: $u^2$."),
      blank("At $x = 1$, $u = $", "4"),
      blank("Outer slope $2u = $", "8"),
      blank("Inner slope $du/dx = $", "3"),
      blank("Multiply: slope $= $", "24"),
    ]
  },
  "practice": [
    M("chn-p1", "Three steps have local slopes 2, −3 and 0.5. What is the slope of the whole chain?", "-3",
      hints=["Multiply them."], solution="$2 \\times (-3) \\times 0.5 = -3$."),
    M("chn-p2", "Slope of $e^{2x}$ at $x = 0$?", "2", hints=["Outer $e^u$ has slope $e^u$; inner $2x$ has slope 2."], solution="$e^0 \\cdot 2 = 2$."),
    M("chn-p3", "Apartment 1: area 80, rent 1900, weight 25. Using $dL/dw = 2 \\cdot \\text{miss} \\cdot \\text{area}$, what is $dL/dw$ for $L = $ miss²?", "16000",
      hints=["Guess 2000, miss 100."], solution="$2 \\times 100 \\times 80 = 16000$."),
    M("chn-p4", "A ReLU neuron has $z = -40$. Whatever comes after it, what is the slope of the loss with respect to its weights?", "0",
      hints=["ReLU's slope at a negative input."], solution="0: the chain contains the factor ReLU'(−40) = 0."),
    C("chn-d1",
      "**What it's for:** the chain rule as a function. Write `chain_slope(df, g, dg, x)`: the slope of $f(g(x))$ at `x`, given the outer slope function `df`, the inner function `g` and its slope `dg`.",
      """
      def chain_slope(df, g, dg, x):
          pass
      """,
      """
      assert chain_slope(lambda u: 2 * u, lambda x: 3 * x + 1, lambda x: 3, 1) == 24
      import math
      assert abs(chain_slope(math.exp, lambda x: 2 * x, lambda x: 2, 0) - 2) < 1e-12
      """,
      """
      def chain_slope(df, g, dg, x):
          return df(g(x)) * dg(x)
      """,
      hints=["Evaluate the outer slope at the inner *output*.", "Outer: `df(g(x))`; inner: `dg(x)`.", "Multiply them."],
      inputs=[("df", "a function: the slope of the outer function $f$."), ("g", "a function: the inner function."), ("dg", "a function: the slope of $g$."), ("x", "a number.")],
      returns="a number: $f'(g(x)) \\cdot g'(x)$.",
      example=("", "chain_slope(lambda u: 2 * u, lambda x: 3 * x + 1, lambda x: 3, 1)", "24"),
      note="**Walkthrough:** $g(1) = 4$, outer slope at 4 is 8, inner slope 3, product 24 (the faded example).\n\n**Common mistake:** `df(x)` evaluates the outer slope at the input instead of at $g(x)$."),
    C("chn-d2",
      "**What it's for:** a sigmoid neuron's slope with respect to its input. Write `sig_lin_slope(w, b, x)`: the slope of $\\sigma(wx + b)$ with respect to `x`.",
      """
      import numpy as np

      def sig_lin_slope(w, b, x):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(sig_lin_slope(3, 0, 0), 0.75)
      assert np.isclose(sig_lin_slope(1, -2, 2), 0.25)
      assert np.isclose(sig_lin_slope(2, 0, 1), 2 * 0.880797 * 0.119203, atol=1e-6)
      """,
      """
      def sig_lin_slope(w, b, x):
          s = 1 / (1 + np.exp(-(w * x + b)))
          return s * (1 - s) * w
      """,
      hints=["Inner $z = wx + b$ has slope `w`.", "Outer sigmoid slope is `s * (1 - s)` with `s = sigmoid(z)`.", "Multiply: `s * (1 - s) * w`."],
      inputs=[("w", "a number: weight."), ("b", "a number: bias."), ("x", "a number: input.")],
      returns="a number: $\\sigma'(wx+b) \\cdot w$.",
      example=("", "sig_lin_slope(3, 0, 0)", "0.75"),
      tools=["Sigmoid's slope from the last lesson: $\\sigma(z)(1 - \\sigma(z))$."],
      note="**Walkthrough:** at $z = 0$ sigmoid's slope is 0.25; the inner line multiplies it by $w = 3$.\n\n**Common mistake:** forgetting the inner factor `w`."),
    C("chn-d3",
      "**What it's for:** the forward pass, saving every value the backward pass will need. Write `forward(w, a, y)` for guess $= w a$, miss $=$ guess $- y$, $L = $ miss², returning `(guess, miss, L)`.",
      """
      def forward(w, a, y):
          pass
      """,
      """
      assert forward(20, 50, 1200) == (1000, -200, 40000)
      assert forward(25, 80, 1900) == (2000, 100, 10000)
      """,
      """
      def forward(w, a, y):
          guess = w * a
          miss = guess - y
          return guess, miss, miss ** 2
      """,
      hints=["Three lines, one per step.", "`guess = w * a`, `miss = guess - y`.", "Return `guess, miss, miss ** 2`."],
      inputs=[("w", "a number: weight."), ("a", "a number: area of one apartment."), ("y", "a number: its rent.")],
      returns="a tuple of three numbers: guess, miss, loss.",
      example=("", "forward(20, 50, 1200)", "(1000, -200, 40000)"),
      note="**Walkthrough:** the table in the intro, as code. Keeping `miss` around matters: the backward pass needs it.\n\n**Common mistake:** returning only `L`; the intermediate values are what make backward cheap."),
    C("chn-d4",
      "**What it's for:** the backward pass for the same graph. Write `backward(w, a, y)` returning $dL/dw$ by multiplying local slopes from the loss back: $dL/dm = 2m$, $dm/dg = 1$, $dg/dw = a$.",
      """
      def backward(w, a, y):
          pass
      """,
      """
      assert backward(20, 50, 1200) == -20000
      assert backward(25, 80, 1900) == 16000
      assert backward(23.75, 80, 1900) == 0
      """,
      """
      def backward(w, a, y):
          m = w * a - y          # forward, keep the miss
          dL_dm = 2 * m
          dL_dg = dL_dm * 1
          return dL_dg * a
      """,
      hints=["Run the forward pass to get the miss.", "Start at the loss: `dL_dm = 2 * m`.", "Multiply by 1, then by `a`."],
      inputs=[("w", "a number."), ("a", "a number: area."), ("y", "a number: rent.")],
      returns="a number: $dL/dw$.",
      example=("", "backward(20, 50, 1200)", "-20000"),
      note="**Walkthrough:** −400 at the loss, still −400 after the subtraction, ×50 at the multiply: −20000.\n\n**Common mistake:** multiplying by `w` at the last step; the slope of $w a$ with respect to $w$ is $a$."),
    C("chn-d5",
      "**What it's for:** the bias gets a slope too. For guess $= wa + b$ and $L = (\\text{guess} - y)^2$, write `grads_one(w, b, a, y)` returning `(dL_dw, dL_db)`.",
      """
      def grads_one(w, b, a, y):
          pass
      """,
      """
      assert grads_one(20, 250, 50, 1200) == (5000, 100)
      assert grads_one(20, 0, 50, 1200) == (-20000, -400)
      """,
      """
      def grads_one(w, b, a, y):
          m = w * a + b - y
          return 2 * m * a, 2 * m
      """,
      hints=["The miss is now `w * a + b - y`.", "Both share `2 * m`; the guess reacts to `w` by `a` and to `b` by 1.", "Return `2 * m * a, 2 * m`."],
      inputs=[("w", "a number: weight."), ("b", "a number: bias."), ("a", "a number: area."), ("y", "a number: rent.")],
      returns="a tuple `(dL_dw, dL_db)`.",
      example=("", "grads_one(20, 250, 50, 1200)", "(5000, 100)"),
      note="**Walkthrough:** with bias 250 the guess is $1000 + 250 = 1250$, miss 50, so $2m = 100$. The weight's slope is $100 \\times 50 = 5000$ (too big: lower $w$); the bias's slope is $100 \\times 1 = 100$.\n\n**Common mistake:** giving the bias the factor `a`; a bias adds the same amount to every guess, so its local slope is 1."),
    C("chn-d6",
      "**What it's for:** a slope through ReLU, the step every hidden neuron adds. For $z = wx + b$, $a = \\text{ReLU}(z)$, $L = (a - y)^2$, write `relu_neuron_grads(w, b, x, y)` returning `(dL_dw, dL_db)`.",
      """
      def relu_neuron_grads(w, b, x, y):
          pass
      """,
      """
      assert relu_neuron_grads(-100, 300, 0.5, 200) == (50.0, 100.0)
      assert relu_neuron_grads(-100, 300, 6.0, 200) == (0.0, 0.0)
      """,
      """
      def relu_neuron_grads(w, b, x, y):
          z = w * x + b
          a = max(z, 0)
          dL_dz = 2 * (a - y) * (1.0 if z > 0 else 0.0)
          return dL_dz * x, dL_dz
      """,
      hints=["Forward: `z`, then `a = max(z, 0)`.", "Backward: `2 * (a - y)` times ReLU's slope (1 if `z > 0` else 0).", "Then times `x` for `w`, times 1 for `b`."],
      inputs=[("w", "a number."), ("b", "a number."), ("x", "a number: the input (km to centre)."), ("y", "a number: the target output.")],
      returns="a tuple of two floats `(dL_dw, dL_db)`.",
      example=("", "relu_neuron_grads(-100, 300, 0.5, 200)", "(50.0, 100.0)"),
      tools=["`max(z, 0)` is the plain-Python ReLU of one number."],
      note="**Walkthrough:** $z = 250$, $a = 250$, $dL/da = 2 \\times 50 = 100$, ReLU slope 1, so $dL/dz = 100$. The weight multiplies $x = 0.5$, so $dL/dw = 50$; the bias gets 100. (The worked example took the slope with respect to the *input* $k$ instead, which multiplies by $w = -100$.)\n\n**Common mistake:** forgetting the ReLU factor: at 6 km the neuron is silent and both slopes must be 0."),
    C("chn-d7",
      "**What it's for:** a training gradient uses every apartment, not one. For guess $= w\\cdot\\text{area} + b$ and $L = $ mean of squared misses, write `batch_grads(w, b, area, rent)` returning `(dL_dw, dL_db)`: the mean over apartments of each one's slopes.",
      """
      import numpy as np

      def batch_grads(w, b, area, rent):
          pass
      """,
      """
      import numpy as np
      area = np.array([50, 80, 35, 120, 65.]); rent = np.array([1200, 1900, 1100, 2300, 1500.])
      dw, db = batch_grads(20, 0, area, rent)
      assert np.isclose(dw, -19600) and np.isclose(db, -400)
      dw, db = batch_grads(10, 600, area, rent)
      h = 1e-4; L = lambda w, b: ((w * area + b - rent) ** 2).mean()
      assert np.isclose(dw, (L(10 + h, 600) - L(10 - h, 600)) / (2 * h), atol=1e-3)
      assert np.isclose(db, (L(10, 600 + h) - L(10, 600 - h)) / (2 * h), atol=1e-3)
      """,
      """
      def batch_grads(w, b, area, rent):
          m = w * area + b - rent           # (N,) misses
          return (2 * m * area).mean(), (2 * m).mean()
      """,
      hints=["Same slopes as `grads_one`, for all apartments at once.", "`m = w * area + b - rent` is an array of misses.", "Average `2 * m * area` and `2 * m`."],
      inputs=[("w", "a number."), ("b", "a number."), ("area", "a 1-D NumPy array `(N,)`."), ("rent", "a 1-D NumPy array `(N,)`.")],
      returns="a tuple of two numbers: the slopes of the mean squared error with respect to `w` and `b`.",
      example=(A5, "batch_grads(20, 0, area, rent)", "(-19600.0, -400.0)"),
      note="**Walkthrough:** the slope of a mean is the mean of the slopes, so vectorise `grads_one` and average. Both slopes are negative at $w = 20, b = 0$: raise both.\n\n**Common mistake:** summing instead of averaging: the direction is right but the size is $N$ times too big."),
    C("chn-d8",
      "**What it's for:** a chain of three links. Write `bump_slope(x)`: the slope of $e^{-x^2}$, a bell-shaped bump, using inner $u = -x^2$ (slope $-2x$) and outer $e^u$ (slope $e^u$).",
      """
      import numpy as np

      def bump_slope(x):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(bump_slope(0.0), 0)
      assert np.isclose(bump_slope(1.0), -2 / np.e)
      xs = np.array([-1.5, 0.5, 2.0]); h = 1e-5
      assert np.allclose(bump_slope(xs), (np.exp(-(xs + h) ** 2) - np.exp(-(xs - h) ** 2)) / (2 * h))
      """,
      """
      def bump_slope(x):
          return np.exp(-x ** 2) * (-2 * x)
      """,
      hints=["Outer slope evaluated at the inner output: `np.exp(-x ** 2)`.", "Inner slope: `-2 * x`.", "Multiply them."],
      inputs=[("x", "a number or a NumPy array of any shape.")],
      returns="the slope of $e^{-x^2}$ at `x` (same shape as `x`).",
      example=("", "round(bump_slope(1.0), 4)", "-0.7358"),
      note="**Walkthrough:** at $x = 1$: $e^{-1} \\times (-2) \\approx -0.736$. At 0 the bump is at its peak, slope 0.\n\n**Common mistake:** `np.exp(-x) ** 2` is $e^{-2x}$, a different function."),
    C("chn-d9",
      "**What it's for:** when a value feeds two places, their slopes **add**. For $q = wx$ and $L = q + q^2$ ($q$ is used twice), write `two_paths(w, x)` returning $dL/dw$.",
      """
      def two_paths(w, x):
          pass
      """,
      """
      assert two_paths(2, 3) == 39
      assert two_paths(0, 5) == 5
      """,
      """
      def two_paths(w, x):
          q = w * x
          dL_dq = 1 + 2 * q          # slope via the 'q' path plus via the 'q**2' path
          return dL_dq * x
      """,
      hints=["$L$ reacts to $q$ through two terms.", "Slope through `q` is 1; through `q ** 2` it is `2 * q`. Add them.", "Then multiply by `x`, the slope of $q$ with respect to $w$."],
      inputs=[("w", "a number."), ("x", "a number.")],
      returns="a number: $dL/dw = (1 + 2q)\\,x$.",
      example=("", "two_paths(2, 3)", "39"),
      note="**Walkthrough:** $q = 6$; the two paths give $1 + 12 = 13$; times $x = 3$ is 39. In a network, an input that feeds four neurons collects four slopes and adds them.\n\n**Common mistake:** keeping only one path and getting 3 or 36."),
    C("chn-d10",
      "**What it's for:** training the rent model with exact slopes (rent $= w\\cdot$area $+ b$). Write `fit(area, rent, lr_w, lr_b, steps)`: start from $w = 0, b = 0$; each step compute `batch_grads` and move each parameter against its slope with its own learning rate. Return `(w, b)`.",
      """
      import numpy as np

      def fit(area, rent, lr_w, lr_b, steps):
          pass
      """,
      """
      import numpy as np
      area = np.array([50, 80, 35, 120, 65.]); rent = np.array([1200, 1900, 1100, 2300, 1500.])
      w, b = fit(area, rent, 1e-4, 0.1, 20000)
      assert abs(w - 15.06) < 0.05 and abs(b - 545.9) < 2, (w, b)
      assert fit(area, rent, 1e-4, 0.1, 0) == (0.0, 0.0)
      """,
      """
      def fit(area, rent, lr_w, lr_b, steps):
          w, b = 0.0, 0.0
          for _ in range(steps):
              m = w * area + b - rent
              dw, db = (2 * m * area).mean(), (2 * m).mean()
              w, b = w - lr_w * dw, b - lr_b * db
          return w, b
      """,
      hints=["Loop `steps` times.", "Inside: misses, then the two slopes (as in `batch_grads`).", "Update both at once: `w, b = w - lr_w * dw, b - lr_b * db`."],
      inputs=[("area", "1-D NumPy array `(N,)`."), ("rent", "1-D NumPy array `(N,)`."), ("lr_w", "learning rate for `w`."), ("lr_b", "learning rate for `b`."), ("steps", "int: number of updates.")],
      returns="a tuple `(w, b)` of floats after training.",
      example=(A5, "[round(v) for v in fit(area, rent, 1e-4, 0.1, 20000)]", "[15, 546]"),
      note="**Walkthrough:** the same loop as last lesson's `train`, with exact slopes instead of nudges. It lands near 15.06 per m² plus 546: the least-squares line from stage 2, found by walking downhill.\n\n**Common mistake:** one learning rate for both: area is in the tens, so `w`'s slope is huge and `b`'s is small; a rate that suits one breaks the other. Stage 5 fixes this properly (scaling features, Adam)."),
    E("chn-p5", "Explain why the backward pass multiplies local slopes, using the rent chain weight → guess → miss → error.",
      ["A nudge to the weight changes the guess by its local slope (the area)",
       "That change passes to the miss (slope 1) and then the error (slope 2 × miss)",
       "Each step scales the nudge, so the total effect is the product",
       "Going backwards from the loss lets one pass reuse these products for every weight"],
      hints=["Follow a nudge of 0.01 through the table."]),
  ],
  "reviewPool": [
    M("chn-r1", "Slope of $(2x - 1)^2$ at $x = 2$?", "12", hints=["$2(2x - 1) \\cdot 2$."], solution="$2 \\cdot 3 \\cdot 2 = 12$."),
    M("chn-r2", "Slope of $\\sigma(4x)$ at $x = 0$?", "1", hints=["$\\sigma'(0) = 0.25$, times 4."], solution="$0.25 \\times 4 = 1$."),
    M("chn-r3", "Slope of $\\ln(x^2)$ at $x = 2$?", "1", hints=["$\\frac{1}{x^2} \\cdot 2x$."], solution="$\\frac{1}{4} \\cdot 4 = 1$."),
    C("chn-r4",
      "**What it's for:** the forward and backward pass together, the shape of every training step. Write `loss_and_grad(w, a, y)` returning `(L, dL_dw)` for $L = (wa - y)^2$.",
      """
      def loss_and_grad(w, a, y):
          pass
      """,
      """
      assert loss_and_grad(20, 50, 1200) == (40000, -20000)
      assert loss_and_grad(24, 50, 1200) == (0, 0)
      """,
      """
      def loss_and_grad(w, a, y):
          m = w * a - y
          return m ** 2, 2 * m * a
      """,
      hints=["Compute the miss once.", "Loss: `m ** 2`.", "Slope: `2 * m * a`."],
      inputs=[("w", "a number."), ("a", "a number: area."), ("y", "a number: rent.")],
      returns="a tuple: the loss and its slope with respect to `w`.",
      example=("", "loss_and_grad(20, 50, 1200)", "(40000, -20000)"),
      note="**Walkthrough:** one forward value (`m`) serves both outputs. At $w = 24$ the guess is exact: loss 0, slope 0.\n\n**Common mistake:** recomputing everything twice; harmless here, costly in a big network."),
    E("chn-r5", "A neuron's ReLU input is negative for every training example. What happens to its weights during training, and why?",
      ["ReLU's slope is 0 for negative inputs", "The chain rule multiplies by that 0", "So the weights' slopes are 0 and they never change", "The neuron stays silent ('dead')"],
      hints=["What factor does ReLU contribute to the chain?"]),
  ],
  "selfExplanation": {
    "prompt": "Explain the chain rule and the forward/backward pass using apartment 0 (area 50, rent 1200) at weight 20.",
    "rubric": [
      "Forward: guess 1000, miss -200, loss 40000, saving the values",
      "Local slopes: 50, 1 and 2 × miss = -400",
      "Backward: multiply from the loss back, giving -20000",
      "A value feeding several places adds the slopes from each path"
    ]
  }
}
