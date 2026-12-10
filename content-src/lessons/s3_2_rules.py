FILE = "lesson-calc-rules"
A5 = "area = np.array([50, 80, 35, 120, 65.])\nrent = np.array([1200, 1900, 1100, 2300, 1500.])"
LESSON = {
  "topicID": "calc-rules",
  "masteryStreak": 8,
  "resources": [
    R("3Blue1Brown, Essence of Calculus ch. 3: Derivative formulas through geometry", "https://www.3blue1brown.com/topics/calculus", "watch",
      "Watch first: why the slope of x² is 2x, drawn as a growing square."),
    R("3Blue1Brown, Essence of Calculus ch. 5: What's so special about Euler's number e?", "https://www.3blue1brown.com/topics/calculus", "watch", "Optional: why eˣ is its own slope."),
    R("Andrew Ng, Neural Networks and Deep Learning, week 3: derivatives of activation functions", "https://www.coursera.org/learn/neural-networks-deep-learning", "watch",
      "Go deeper: the sigmoid, tanh and ReLU slopes this lesson derives (free to audit)."),
    R("Dive into Deep Learning, 5.1: Multilayer perceptrons (activation functions and their derivatives)", "https://d2l.ai/chapter_multilayer-perceptrons/mlp.html", "read"),
  ],
  "intro": r"""### Why you need this

The nudge test costs two runs of the network per weight. Lesson 0's network has 21 weights; a language model has billions. We need a way to write the slope down **exactly**, from a formula, for every function a network uses: squares (in the error), ReLU, the S-shaped sigmoid. A handful of rules covers all of them.

### The idea, with small numbers

Run the nudge test on $x^2$ at a few points: the slope is 2 at $x=1$, 4 at $x=2$, 6 at $x=3$. Always **twice** $x$. For $x^3$ you get 3, 12, 27: always $3x^2$. The pattern: bring the power down in front and lower it by one.

Two more rules make most formulas easy. **Constants scale slopes:** $5x^2$ climbs 5 times as fast as $x^2$, so its slope is $10x$. **Sums add slopes:** the slope of $x^2 + 3x$ is $2x + 3$.

ReLU is the easiest of all: on the right it is the line $z$ (slope 1), on the left it is flat at 0 (slope 0). So ReLU's slope is 1 where $z > 0$ and 0 where $z < 0$. (At exactly 0 we just pick 0.)

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $\frac{d}{dx}x^n = n x^{n-1}$ | "power rule" | power comes down, drops by one | $\frac{d}{dx}x^3 = 3x^2$, which is 12 at $x = 2$ |
| $e^x$, $\ln x$ | "e to the x", "log x" | exponential and natural log | slopes $e^x$ and $1/x$ |
| $\sigma(z) = \frac{1}{1 + e^{-z}}$ | "sigmoid of z" | squashes any number into $(0, 1)$ | $\sigma(0) = 0.5$ |
| $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ | "sigmoid prime" | sigmoid's slope, from its own output | $\sigma'(0) = 0.25$ |
| $\tanh'(z) = 1 - \tanh(z)^2$ | "tanh prime" | the slope of tanh, another S-curve, from $-1$ to $1$ | $\tanh'(0) = 1$ |

### In NumPy

```python
z = np.array([-2., 0.5, 3.])
relu_slope = (z > 0).astype(float)        # [0., 1., 1.]
s = 1 / (1 + np.exp(-z)); s * (1 - s)     # sigmoid slopes, all <= 0.25
```

### Where this shows up in a neural network

When a network learns, each activation function passes back its slope. ReLU passes back 1 or 0, which is cheap and never fades. Sigmoid's slope is at most 0.25 and nearly 0 for big $|z|$, which is why deep networks of sigmoids learn slowly.""",
  "workedExample": {
    "title": "The slope of a squared miss",
    "problem": "Apartment 0: area 50, rent 1200. The error is $f(w) = (50w - 1200)^2 = 2500w^2 - 120000w + 1440000$. Find $f'(w)$ and evaluate it at $w = 20$.",
    "steps": [
      "Power rule on each term: $\\frac{d}{dw}2500w^2 = 5000w$, $\\frac{d}{dw}(-120000w) = -120000$, and the constant has slope 0.",
      "Sum rule: $f'(w) = 5000w - 120000$.",
      "At $w = 20$: $100000 - 120000 = -20000$. Exactly what the nudge test from the last lesson estimated.",
      "Tidier form: $5000w - 120000 = 2 \\cdot 50 \\cdot (50w - 1200)$, that is $2 \\times \\text{area} \\times \\text{miss}$. The next lesson shows why that shape keeps appearing."
    ]
  },
  "fadedExample": {
    "title": "Sigmoid's slope at 0",
    "problem": "Find $\\sigma'(0)$ using $\\sigma'(z) = \\sigma(z)(1 - \\sigma(z))$.",
    "steps": [
      step("$e^{0} = 1$."),
      blank("$\\sigma(0) = 1/(1 + 1) = $", "0.5", accepted=["1/2"]),
      blank("$1 - \\sigma(0) = $", "0.5", accepted=["1/2"]),
      blank("$\\sigma'(0) = $", "0.25", accepted=["1/4"]),
      step("0.25 is the steepest sigmoid ever gets; everywhere else its slope is smaller."),
    ]
  },
  "practice": [
    M("rul-p1", "Slope of $x^3$ at $x = 2$?", "12", hints=["Power rule: $3x^2$."], solution="$3 \\cdot 4 = 12$."),
    M("rul-p2", "Slope of $4x^2 + 3x - 7$ at $x = 1$?", "11", hints=["$8x + 3$."], solution="$8 + 3 = 11$."),
    M("rul-p3", "ReLU's slope at $z = -3$?", "0", hints=["On the left, ReLU is flat."], solution="0: nudging a negative input leaves the output at 0."),
    M("rul-p4", "Slope of $\\ln x$ at $x = 4$?", "0.25", accepted=["1/4"], hints=["$\\frac{d}{dx}\\ln x = 1/x$."], solution="$1/4$."),
    C("rul-d1",
      "**What it's for:** the power rule as code. Write `power_slope(c, n, x)`: the slope of $c\\,x^n$ at `x`.",
      """
      def power_slope(c, n, x):
          pass
      """,
      """
      assert power_slope(1, 3, 2) == 12
      assert power_slope(5, 2, 1) == 10
      assert power_slope(7, 0, 3) == 0
      """,
      """
      def power_slope(c, n, x):
          return c * n * x ** (n - 1)
      """,
      hints=["Bring the power down, lower it by one.", "Slope of $x^n$ is `n * x ** (n - 1)`.", "Multiply by `c`."],
      inputs=[("c", "a number: the constant in front."), ("n", "an int: the power."), ("x", "a number: where to take the slope.")],
      returns="a number: $c \\, n \\, x^{n-1}$.",
      example=("", "power_slope(1, 3, 2)", "12"),
      tools=["`x ** k` is $x$ to the power $k$. Demo: `2 ** 3` is `8`."],
      note="**Walkthrough:** for $x^3$ at 2: $1 \\cdot 3 \\cdot 2^2 = 12$.\n\n**Common mistake:** `x ** n - 1` means $x^n - 1$; the brackets in `x ** (n - 1)` matter."),
    C("rul-d2",
      "**What it's for:** the power rule on a whole polynomial in one go. A polynomial is stored as coefficients from the constant up: `[a0, a1, a2]` means $a_0 + a_1 x + a_2 x^2$. Write `poly_deriv(coeffs)` returning the derivative's coefficients in the same layout.",
      """
      import numpy as np

      def poly_deriv(coeffs):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(poly_deriv(np.array([-7., 3., 4.])), [3., 8.])
      assert np.allclose(poly_deriv(np.array([1440000., -120000., 2500.])), [-120000., 5000.])
      assert np.allclose(poly_deriv(np.array([0., 0., 0., 1.])), [0., 0., 3.])
      """,
      """
      def poly_deriv(coeffs):
          n = np.arange(1, len(coeffs))
          return n * coeffs[1:]
      """,
      hints=["The constant term disappears; the term $a_k x^k$ becomes $k a_k x^{k-1}$.", "Drop the first coefficient with `coeffs[1:]`, then multiply by the powers 1, 2, 3, ...", "`np.arange(1, len(coeffs)) * coeffs[1:]`."],
      inputs=[("coeffs", "a 1-D NumPy array of shape `(k+1,)`: coefficients $a_0, a_1, \\dots, a_k$ of $a_0 + a_1x + \\dots + a_kx^k$.")],
      returns="a 1-D NumPy array of shape `(k,)`: coefficients of the derivative, constant first.",
      example=("", "poly_deriv(np.array([-7., 3., 4.]))", "np.array([3., 8.])"),
      tools=["`np.arange(1, m)` is `[1, 2, ..., m-1]`. Demo: `np.arange(1, 4)` is `[1, 2, 3]`."],
      note="**Walkthrough:** $-7 + 3x + 4x^2$ has slope $3 + 8x$. `coeffs[1:]` is `[3, 4]`, times `[1, 2]` gives `[3, 8]`.\n\n**Common mistake:** `np.arange(len(coeffs))` starts at 0 and gives one entry too many."),
    C("rul-d3",
      "**What it's for:** ReLU and its slope, the pair every hidden layer of lesson 0's network uses. Write `relu_and_slope(z)` returning a tuple `(relu(z), slope)` for an array `z`; use slope 0 at exactly 0.",
      """
      import numpy as np

      def relu_and_slope(z):
          pass
      """,
      """
      import numpy as np
      out, s = relu_and_slope(np.array([-2., 0., 0.5, 3.]))
      assert np.allclose(out, [0, 0, 0.5, 3]) and np.allclose(s, [0, 0, 1, 1])
      out, s = relu_and_slope(np.array([[1250., -300.]]))
      assert out.shape == (1, 2) and np.allclose(s, [[1, 0]])
      """,
      """
      def relu_and_slope(z):
          return np.maximum(z, 0), (z > 0).astype(float)
      """,
      hints=["ReLU from lesson 0: `np.maximum(z, 0)`.", "The slope is 1 exactly where `z > 0`.", "`(z > 0).astype(float)` turns True/False into 1.0/0.0."],
      inputs=[("z", "a NumPy array of any shape: pre-activation values.")],
      returns="a tuple of two arrays with `z`'s shape: ReLU of `z`, and ReLU's slope at `z`.",
      example=("", "relu_and_slope(np.array([-2., 3.]))", "(np.array([0., 3.]), np.array([0., 1.]))"),
      tools=["`.astype(float)` converts booleans to numbers. Demo: `np.array([True, False]).astype(float)` is `[1., 0.]`."],
      note="**Walkthrough:** the mask `z > 0` is the slope: where ReLU passes its input through, a nudge passes through too.\n\n**Common mistake:** `np.max(z, 0)` reduces along axis 0 instead of comparing each entry with 0."),
    C("rul-d4",
      "**What it's for:** the S-curve used to turn a score into a probability, and its slope. Write `sigmoid_and_slope(z)` returning `(s, s * (1 - s))` where $s = \\sigma(z) = 1/(1 + e^{-z})$.",
      """
      import numpy as np

      def sigmoid_and_slope(z):
          pass
      """,
      """
      import numpy as np
      s, d = sigmoid_and_slope(np.array([0., 2., -2.]))
      assert np.allclose(s, [0.5, 0.880797, 0.119203], atol=1e-6)
      assert np.allclose(d, [0.25, 0.104994, 0.104994], atol=1e-6)
      """,
      """
      def sigmoid_and_slope(z):
          s = 1 / (1 + np.exp(-z))
          return s, s * (1 - s)
      """,
      hints=["Compute `s` once and reuse it.", "`s = 1 / (1 + np.exp(-z))`.", "Return `s, s * (1 - s)`."],
      inputs=[("z", "a NumPy array of any shape.")],
      returns="a tuple of two arrays with `z`'s shape: $\\sigma(z)$ and $\\sigma'(z)$.",
      example=("", "sigmoid_and_slope(np.array([0.]))", "(np.array([0.5]), np.array([0.25]))"),
      tools=["`np.exp(a)` is $e^a$ for every entry. Demo: `np.exp(np.array([0.]))` is `[1.]`."],
      note="**Walkthrough:** the slope reuses the forward output, so it costs one multiply. At $z = \\pm 2$ the slope is already down to about 0.105.\n\n**Common mistake:** `np.exp(z)` instead of `np.exp(-z)` gives $1/(1 + e^z) = \\sigma(-z)$, the curve flipped."),
    C("rul-d5",
      "**What it's for:** the slope of tanh, the S-curve from −1 to 1. Write `tanh_slope(z)`: $1 - \\tanh(z)^2$.",
      """
      import numpy as np

      def tanh_slope(z):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(tanh_slope(np.array([0., 1., -1.])), [1, 0.419974, 0.419974], atol=1e-6)
      """,
      """
      def tanh_slope(z):
          return 1 - np.tanh(z) ** 2
      """,
      hints=["NumPy has `np.tanh`.", "Square it.", "`1 - np.tanh(z) ** 2`."],
      inputs=[("z", "a NumPy array of any shape.")],
      returns="an array with `z`'s shape: the slope of tanh at each entry.",
      example=("", "tanh_slope(np.array([0.]))", "np.array([1.])"),
      tools=["`np.tanh(a)` applies tanh to every entry. Demo: `np.tanh(0.)` is `0.0`."],
      note="**Walkthrough:** tanh is steepest at 0 (slope 1, four times sigmoid's best) and flattens out on both sides.\n\n**Common mistake:** `np.tanh(z ** 2)` squares the input instead of the output."),
    C("rul-d6",
      "**What it's for:** a gradient check: trust a formula only after the nudge test agrees. Write `max_gap(f, df, xs)`: the largest absolute difference between the formula `df(xs)` and the central difference of `f` (h = 1e-5) over the points `xs`.",
      """
      import numpy as np

      def max_gap(f, df, xs):
          pass
      """,
      """
      import numpy as np
      xs = np.linspace(-3, 3, 13)
      assert max_gap(lambda x: x ** 3, lambda x: 3 * x ** 2, xs) < 1e-5
      assert max_gap(lambda x: x ** 3, lambda x: 2 * x ** 2, xs) > 5
      """,
      """
      def max_gap(f, df, xs):
          h = 1e-5
          numeric = (f(xs + h) - f(xs - h)) / (2 * h)
          return np.abs(df(xs) - numeric).max()
      """,
      hints=["Two arrays of slopes: from the formula and from nudging.", "`numeric = (f(xs + h) - f(xs - h)) / (2 * h)`.", "`np.abs(df(xs) - numeric).max()`."],
      inputs=[("f", "a function on NumPy arrays."), ("df", "a function on NumPy arrays: a claimed formula for the slope of `f`."), ("xs", "a 1-D NumPy array `(n,)` of test points.")],
      returns="a number: the worst disagreement between `df` and the nudge test.",
      example=("xs = np.array([0., 1., 2.])", "max_gap(lambda x: x ** 3, lambda x: 3 * x ** 2, xs) < 1e-5", "True"),
      note="**Walkthrough:** a correct formula leaves only rounding noise (around 1e-10); a wrong one ($2x^2$) is off by $x^2$, which is 9 at $x = 3$.\n\n**Common mistake:** comparing without `np.abs`: negative gaps hide behind `.max()`."),
    C("rul-d7",
      "**What it's for:** the exact slope of the rent error, replacing last lesson's nudge test. For the model rent $= w \\times$ area, the MSE's slope is the mean of $2 \\cdot \\text{area} \\cdot (w \\cdot \\text{area} - \\text{rent})$. Write `mse_slope(w, area, rent)`.",
      """
      import numpy as np

      def mse_slope(w, area, rent):
          pass
      """,
      """
      import numpy as np
      area = np.array([50, 80, 35, 120, 65.]); rent = np.array([1200, 1900, 1100, 2300, 1500.])
      assert np.isclose(mse_slope(20, area, rent), -19600)
      assert np.isclose(mse_slope(21.704347826, area, rent), 0, atol=1e-4)
      """,
      """
      def mse_slope(w, area, rent):
          miss = w * area - rent
          return (2 * area * miss).mean()
      """,
      hints=["Each apartment's squared miss has slope $2 \\cdot \\text{area} \\cdot \\text{miss}$ (worked example).", "`miss = w * area - rent`.", "`(2 * area * miss).mean()`."],
      inputs=[("w", "a number."), ("area", "a 1-D NumPy array `(N,)`."), ("rent", "a 1-D NumPy array `(N,)`.")],
      returns="a number: the exact derivative of the mean squared error with respect to `w`.",
      example=(A5, "mse_slope(20, area, rent)", "-19600.0"),
      note="**Walkthrough:** misses `[-200, -300, -400, 100, -200]`; times `2 * area` gives `[-20000, -48000, -28000, 24000, -26000]`; mean −19600. Same as the nudge test, at a fraction of the cost.\n\n**Common mistake:** forgetting the factor 2, or dividing by `N` twice."),
    C("rul-d8",
      "**What it's for:** a smooth cousin of ReLU, and a neat rule: its slope is the sigmoid. Softplus is $\\ln(1 + e^z)$. Write `softplus_and_slope(z)` returning `(softplus, slope)`, with slope $= \\sigma(z)$.",
      """
      import numpy as np

      def softplus_and_slope(z):
          pass
      """,
      """
      import numpy as np
      z = np.linspace(-4, 4, 9)
      sp, d = softplus_and_slope(z)
      assert np.allclose(sp, np.log1p(np.exp(z)))
      h = 1e-5; num = (np.log1p(np.exp(z + h)) - np.log1p(np.exp(z - h))) / (2 * h)
      assert np.allclose(d, num, atol=1e-6)
      """,
      """
      def softplus_and_slope(z):
          return np.log(1 + np.exp(z)), 1 / (1 + np.exp(-z))
      """,
      hints=["Forward: `np.log(1 + np.exp(z))`.", "Slope of $\\ln u$ is $1/u$, times the slope of $u = 1 + e^z$, which is $e^z$: $e^z/(1 + e^z) = \\sigma(z)$.", "Return the pair."],
      inputs=[("z", "a NumPy array of any shape (values between about −30 and 30).")],
      returns="a tuple of two arrays shaped like `z`: softplus and its slope.",
      example=("", "softplus_and_slope(np.array([0.]))", "(np.array([0.693147]), np.array([0.5]))"),
      tools=["`np.log(a)` is the natural log of every entry. Demo: `np.log(np.e)` is `1.0`."],
      note="**Walkthrough:** softplus is about 0 far left and about $z$ far right, like ReLU but without the corner, so its slope slides smoothly from 0 to 1: the sigmoid.\n\n**Common mistake:** using `np.log10`; calculus rules here are for the natural log."),
    C("rul-d9",
      "**What it's for:** a ReLU variant whose slope is never exactly 0, so no neuron goes completely silent. Leaky ReLU is $z$ for $z > 0$ and $0.01 z$ otherwise. Write `leaky_slope(z, a=0.01)` returning its slope: 1 where $z > 0$, `a` elsewhere.",
      """
      import numpy as np

      def leaky_slope(z, a=0.01):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(leaky_slope(np.array([-5., 0., 2.])), [0.01, 0.01, 1])
      assert np.allclose(leaky_slope(np.array([-1., 1.]), a=0.2), [0.2, 1])
      """,
      """
      def leaky_slope(z, a=0.01):
          return np.where(z > 0, 1.0, a)
      """,
      hints=["Pick between two values per entry.", "`np.where(condition, if_true, if_false)`.", "`np.where(z > 0, 1.0, a)`."],
      inputs=[("z", "a NumPy array of any shape."), ("a", "a small positive number, the slope on the left (default 0.01).")],
      returns="an array shaped like `z` of slopes (1 or `a`).",
      example=("", "leaky_slope(np.array([-5., 2.]))", "np.array([0.01, 1.])"),
      tools=["`np.where(cond, x, y)` takes `x` where `cond` is True, else `y`. Demo: `np.where(np.array([True, False]), 1, 0)` is `[1, 0]`."],
      note="**Walkthrough:** one comparison builds the mask; `np.where` fills in 1 or `a`.\n\n**Common mistake:** returning `a * z` (the leaky ReLU's *output*) instead of its slope."),
    E("rul-p5", "A network of sigmoid layers learns very slowly in its early layers. Use sigmoid's slope to explain why, and why ReLU helps.",
      ["Sigmoid's slope is at most 0.25 and near 0 for large |z|",
       "Each layer multiplies the signal passed back by that slope",
       "Many small factors multiply to almost nothing for early layers",
       "ReLU's slope is exactly 1 for positive inputs, so it doesn't shrink the signal"],
      hints=["What do you get multiplying many numbers below 0.25?"]),
  ],
  "reviewPool": [
    M("rul-r1", "Slope of $3x^2$ at $x = 5$?", "30", hints=["$6x$."], solution="30."),
    M("rul-r2", "Slope of $e^x$ at $x = 0$?", "1", hints=["$e^x$ is its own slope."], solution="$e^0 = 1$."),
    M("rul-r3", "$\\sigma(z) = 0.9$. What is $\\sigma'(z)$?", "0.09", tol=1e-6, hints=["$\\sigma(1 - \\sigma)$."], solution="$0.9 \\times 0.1 = 0.09$."),
    M("rul-r4", "$\\tanh(z) = 0.6$. What is the slope of tanh there?", "0.64", tol=1e-6, hints=["$1 - 0.36$."], solution="0.64."),
    C("rul-r5",
      "**What it's for:** applying the power rule to many points. Write `cube_slopes(xs)`: the slope of $x^3$ at each point of `xs`.",
      """
      import numpy as np

      def cube_slopes(xs):
          pass
      """,
      """
      import numpy as np
      assert np.allclose(cube_slopes(np.array([1., 2., -3.])), [3, 12, 27])
      """,
      """
      def cube_slopes(xs):
          return 3 * xs ** 2
      """,
      hints=["Power rule: $3x^2$.", "Works on the whole array.", "`3 * xs ** 2`."],
      inputs=[("xs", "a 1-D NumPy array `(n,)`.")],
      returns="a 1-D NumPy array `(n,)`: $3x^2$ for each entry.",
      example=("", "cube_slopes(np.array([2.]))", "np.array([12.])"),
      note="**Walkthrough:** slope of $x^3$ is $3x^2$, applied entry by entry; note $-3$ gives $+27$.\n\n**Common mistake:** `(3 * xs) ** 2` squares the 3 as well."),
    E("rul-r6", "Why does the derivative of ReLU make it cheap to train with?",
      ["Its slope is just 1 or 0", "Computing it is a single comparison", "It doesn't shrink the signal passed back for active neurons", "Inactive neurons pass back 0"],
      hints=["Compare with sigmoid's slope."]),
  ],
  "selfExplanation": {
    "prompt": "Explain the power rule, the sum rule and ReLU's slope, and use them to find the slope of apartment 0's squared error at weight 20.",
    "rubric": [
      "Power rule: bring the power down, lower it by one",
      "Sum rule: slopes of added terms add; constants have slope 0",
      "ReLU's slope is 1 for positive inputs and 0 for negative",
      "Expanding (50w - 1200)^2 gives slope 5000w - 120000, which is -20000 at w = 20"
    ]
  }
}
