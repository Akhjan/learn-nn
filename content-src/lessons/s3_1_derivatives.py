FILE = "lesson-calc-derivatives"
A5 = "area = np.array([50, 80, 35, 120, 65.])\nrent = np.array([1200, 1900, 1100, 2300, 1500.])"
LESSON = {
  "topicID": "calc-derivatives",
  "masteryStreak": 8,
  "resources": [
    R("3Blue1Brown, Essence of Calculus ch. 2: The paradox of the derivative", "https://www.3blue1brown.com/topics/calculus", "watch",
      "Watch first: the derivative as a ratio of tiny nudges, drawn."),
    R("Andrew Ng, Neural Networks and Deep Learning, week 2: derivatives (optional videos)", "https://www.coursera.org/learn/neural-networks-deep-learning", "watch",
      "Go deeper: 'nudge the input by 0.001 and watch the output', the way this lesson does it (free to audit)."),
    R("Dive into Deep Learning, 2.4: Calculus", "https://d2l.ai/chapter_preliminaries/calculus.html", "read",
      "Go deeper: the same ideas with code, a little more formal."),
    R("Mathematics for Machine Learning, ch. 5.1: Differentiation of univariate functions", "https://mml-book.github.io/book/mml-book.pdf", "read", "Optional, more formal."),
  ],
  "intro": r"""### Why you need this

Lesson 0's network used made-up weights, and its guesses were off. Training means *improving* the weights. Take the simplest model: rent $=$ (a weight) $\times$ area. If the weight is 20, apartment 0 (50 m², rent 1200) is guessed at 1000. Should the weight go up or down, and how strongly does the error react? The **derivative** answers exactly that question, for any weight, in any network.

### The idea, with small numbers

Measure the miss as the squared error: $(1000 - 1200)^2 = 40000$. Now nudge the weight from 20 to 20.01. The guess becomes 1000.5 and the squared error 39800.25. So a nudge of $+0.01$ changed the error by $-199.75$:

$$\frac{-199.75}{0.01} \approx -20000$$

That ratio is the derivative at weight 20. Its **sign** says the error goes *down* if the weight goes up. Its **size** says the error is very sensitive here: each extra 0.01 of weight buys about 200 less error. Make the nudge smaller and the ratio settles on exactly $-20000$.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $f(x)$ | "f of x" | a function: a number in, a number out | $f(w) = (50w - 1200)^2$ |
| $h$ | "h" | a tiny nudge to the input | $0.01$ |
| $\frac{f(x+h) - f(x)}{h}$ | "rise over run" | how much the output moved per unit of nudge | $-19975$ |
| $f'(x)$ or $\frac{df}{dx}$ | "f prime of x", "d f d x" | that ratio as $h$ shrinks to 0: the **derivative** | $f'(20) = -20000$ |

The derivative has units: error per unit of weight here, rent per m² if $f$ were a rent model.

### In NumPy

```python
def f(w): return (50 * w - 1200) ** 2
h = 1e-5
(f(20 + h) - f(20 - h)) / (2 * h)     # -20000.0, the "central difference"
```

Nudging both ways and dividing by $2h$ is much more accurate than nudging one way.

### Where this shows up in a neural network

Every training step asks this question of every weight: "if I nudge you, how does the error change?" Then it moves each weight a little in the direction that lowers the error. Frameworks compute derivatives exactly with rules (next lessons), and use this nudge test to check them.""",
  "workedExample": {
    "title": "Reading a derivative off the nudge test",
    "problem": "The model guesses rent $= w \\times$ area for apartment 1 (80 m², rent 1900). Error $f(w) = (80w - 1900)^2$. Is $w = 25$ too big or too small?",
    "steps": [
      "At $w = 25$: guess $80 \\cdot 25 = 2000$, miss $100$, error $f(25) = 10000$.",
      "Nudge to $w = 25.01$: guess $2000.8$, miss $100.8$, error $10160.64$.",
      "Rise over run: $\\frac{10160.64 - 10000}{0.01} = 16064$, close to the exact derivative $16000$.",
      "Positive derivative: raising $w$ raises the error. So $w = 25$ is too big; move it down. The best weight for this apartment alone is $1900 / 80 = 23.75$, where the derivative is 0."
    ]
  },
  "fadedExample": {
    "title": "Nudge test on a square",
    "problem": "Estimate the derivative of $f(x) = x^2$ at $x = 3$ with $h = 0.1$ (one-sided).",
    "steps": [
      blank("$f(3) = $", "9"),
      blank("$f(3.1) = $", "9.61", tol=1e-6),
      blank("Rise over run $= (9.61 - 9) / 0.1 = $", "6.1", tol=1e-6),
      step("The exact derivative is 6. A smaller $h$ (or nudging both ways) gets closer: with $h = 0.1$ both ways, $(9.61 - 8.41)/0.2 = 6$ exactly."),
    ]
  },
  "practice": [
    M("der-p1", "A line goes through $(1, 3)$ and $(4, 9)$. What is its slope (rise over run)?", "2",
      hints=["Rise is $9 - 3$, run is $4 - 1$."], solution="$6 / 3 = 2$."),
    M("der-p2", "For $f(x) = 5x + 2$, what is $f'(x)$ at $x = 100$?", "5",
      hints=["A straight line has the same slope everywhere."], solution="A nudge of $h$ always moves the output by $5h$, so $f'(x) = 5$ everywhere."),
    M("der-p3", "A rent model gives $f(\\text{area})$ with $f'(60) = 18$, area in m². Roughly how much more rent does 61 m² get than 60 m²?", "18",
      hints=["The derivative is rent per extra m², near 60."], solution="About 18 per extra m² near 60, so about 18 more."),
    M("der-p4", "The error $f(w)$ has $f'(w) = -300$ at the current weight. To lower the error, should $w$ go up or down? Answer `up` or `down`.", "up",
      accepted=["Up", "UP"], hints=["Negative slope: going right goes downhill."], solution="Up: the error falls as $w$ grows, here."),
    C("der-d1",
      "**What it's for:** rise over run between two points, the seed of every derivative. Write `secant_slope(f, a, b)`: the slope of the straight line from $(a, f(a))$ to $(b, f(b))$.",
      """
      def secant_slope(f, a, b):
          pass
      """,
      """
      assert secant_slope(lambda x: x ** 2, 1, 3) == 4
      assert abs(secant_slope(lambda x: 5 * x + 2, 0, 10) - 5) < 1e-12
      """,
      """
      def secant_slope(f, a, b):
          return (f(b) - f(a)) / (b - a)
      """,
      hints=["Rise is the change in output.", "Rise: `f(b) - f(a)`. Run: `b - a`.", "`return (f(b) - f(a)) / (b - a)`."],
      inputs=[("f", "a Python function that takes one number and returns one number."), ("a", "a number."), ("b", "a number different from `a`.")],
      returns="a number: $\\frac{f(b) - f(a)}{b - a}$.",
      example=("", "secant_slope(lambda x: x ** 2, 1, 3)", "4.0"),
      tools=["`lambda x: x ** 2` is a one-line function. Demo: `(lambda x: x ** 2)(3)` is `9`."],
      note="**Walkthrough:** $f(3) = 9$, $f(1) = 1$; rise 8 over run 2 is 4.\n\n**Common mistake:** `f(b - a)` evaluates the function once at the gap instead of subtracting two outputs."),
    C("der-d2",
      "**What it's for:** the nudge test from the intro, one-sided. Write `forward_diff(f, x, h)`: $\\frac{f(x+h) - f(x)}{h}$.",
      """
      def forward_diff(f, x, h):
          pass
      """,
      """
      assert abs(forward_diff(lambda x: x ** 2, 3, 0.1) - 6.1) < 1e-9
      assert abs(forward_diff(lambda w: (50 * w - 1200) ** 2, 20, 0.01) + 19975) < 1e-6
      """,
      """
      def forward_diff(f, x, h):
          return (f(x + h) - f(x)) / h
      """,
      hints=["It's `secant_slope` with `a = x`, `b = x + h`.", "Rise: `f(x + h) - f(x)`.", "Divide by `h`."],
      inputs=[("f", "a function of one number."), ("x", "the point (a number)."), ("h", "the nudge, a small positive number such as `0.01`.")],
      returns="a number: the forward-difference estimate of $f'(x)$.",
      example=("", "forward_diff(lambda x: x ** 2, 3, 0.1)", "6.1"),
      note="**Walkthrough:** $(9.61 - 9)/0.1 = 6.1$, a bit above the true 6 because the curve bends upward over the step.\n\n**Common mistake:** dividing by `x` instead of `h`."),
    C("der-d3",
      "**What it's for:** the accurate nudge test that frameworks use for checking. Write `central_diff(f, x, h=1e-5)`: $\\frac{f(x+h) - f(x-h)}{2h}$.",
      """
      def central_diff(f, x, h=1e-5):
          pass
      """,
      """
      assert abs(central_diff(lambda x: x ** 2, 3) - 6) < 1e-6
      assert abs(central_diff(lambda w: (50 * w - 1200) ** 2, 20) + 20000) < 1e-3
      assert abs(central_diff(lambda x: x ** 3, 2, 0.1) - 12.01) < 1e-9
      """,
      """
      def central_diff(f, x, h=1e-5):
          return (f(x + h) - f(x - h)) / (2 * h)
      """,
      hints=["Nudge both ways.", "Rise: `f(x + h) - f(x - h)`; run: `2 * h`.", "`return (f(x + h) - f(x - h)) / (2 * h)`."],
      inputs=[("f", "a function of one number."), ("x", "a number."), ("h", "the nudge (default `1e-5`).")],
      returns="a number: the central-difference estimate of $f'(x)$.",
      example=("", "round(central_diff(lambda w: (50 * w - 1200) ** 2, 20))", "-20000"),
      tools=["`1e-5` is 0.00001."],
      note="**Walkthrough:** the run is $2h$ because the two points are $2h$ apart. The upward and downward bends cancel, so the error shrinks like $h^2$ instead of $h$.\n\n**Common mistake:** dividing by `h` instead of `2 * h` doubles the answer."),
    C("der-d4",
      "**What it's for:** derivatives at many points at once, no loop. Write `slopes(f, xs, h=1e-5)` where `f` works on whole NumPy arrays: return the central-difference slope at every point of `xs`.",
      """
      import numpy as np

      def slopes(f, xs, h=1e-5):
          pass
      """,
      """
      import numpy as np
      s = slopes(lambda x: x ** 2, np.array([0., 1., 2., 3.]))
      assert s.shape == (4,) and np.allclose(s, [0, 2, 4, 6], atol=1e-5)
      assert np.allclose(slopes(np.sin, np.array([0.])), [1], atol=1e-6)
      """,
      """
      def slopes(f, xs, h=1e-5):
          return (f(xs + h) - f(xs - h)) / (2 * h)
      """,
      hints=["The central-difference formula already works on arrays.", "`xs + h` nudges every point.", "`(f(xs + h) - f(xs - h)) / (2 * h)`."],
      inputs=[("f", "a function that takes a NumPy array and applies itself to every entry, e.g. `np.sin` or `lambda x: x ** 2`."), ("xs", "a 1-D NumPy array of shape `(n,)`: the points."), ("h", "the nudge.")],
      returns="a 1-D NumPy array of shape `(n,)`: the slope at each point.",
      example=("", "slopes(lambda x: x ** 2, np.array([1., 3.]))", "np.array([2., 6.])"),
      note="**Walkthrough:** broadcasting adds `h` to every entry, so one line evaluates all the nudges. For $x^2$ the slopes are $2x$: a pattern the next lesson proves.\n\n**Common mistake:** writing a Python loop: correct, but the whole point of stage 1 was not to."),
    C("der-d5",
      "**What it's for:** the error the derivative will help shrink. The one-weight model guesses rent $= w \\times$ area. Write `mse(w, area, rent)`: the mean of the squared misses.",
      """
      import numpy as np

      def mse(w, area, rent):
          pass
      """,
      """
      import numpy as np
      area = np.array([50, 80, 35, 120, 65.]); rent = np.array([1200, 1900, 1100, 2300, 1500.])
      assert np.isclose(mse(20, area, rent), 68000)
      assert np.isclose(mse(0, area[:1], rent[:1]), 1440000)
      """,
      """
      def mse(w, area, rent):
          return ((w * area - rent) ** 2).mean()
      """,
      hints=["Guesses: `w * area`.", "Misses: guesses minus `rent`.", "`((w * area - rent) ** 2).mean()`."],
      inputs=[("w", "a number: the weight (rent per m²)."), ("area", "a 1-D NumPy array of shape `(N,)`: areas in m², `N` apartments."), ("rent", "a 1-D NumPy array of shape `(N,)`: true rents.")],
      returns="a number: mean squared error of the guesses `w * area`.",
      example=(A5, "mse(20, area, rent)", "68000.0"),
      note="**Walkthrough:** at $w = 20$ the guesses are `[1000, 1600, 700, 2400, 1300]`, misses `[-200, -300, -400, 100, -200]`, squares average to 68000.\n\n**Common mistake:** squaring before subtracting (`w * area ** 2 - rent`)."),
    C("der-d6",
      "**What it's for:** \"which way should the weight move?\" answered numerically. Write `loss_slope(w, area, rent)`: the central-difference derivative of `mse` (previous drill) with respect to `w`, with `h = 1e-4`.",
      """
      import numpy as np

      def loss_slope(w, area, rent):
          pass
      """,
      """
      import numpy as np
      area = np.array([50, 80, 35, 120, 65.]); rent = np.array([1200, 1900, 1100, 2300, 1500.])
      assert np.isclose(loss_slope(20, area, rent), -19600, atol=0.01)
      assert np.isclose(loss_slope(21.7043478, area, rent), 0, atol=0.01)
      """,
      """
      def loss_slope(w, area, rent):
          def L(v):
              return ((v * area - rent) ** 2).mean()
          h = 1e-4
          return (L(w + h) - L(w - h)) / (2 * h)
      """,
      hints=["Define the loss as a function of the weight alone.", "Inside: `def L(v): return ((v * area - rent) ** 2).mean()`.", "Then the central difference of `L` at `w`."],
      inputs=[("w", "a number: the current weight."), ("area", "a 1-D NumPy array `(N,)`."), ("rent", "a 1-D NumPy array `(N,)`.")],
      returns="a number: approximately $\\frac{d\\,\\text{mse}}{dw}$ at `w`.",
      example=(A5, "round(loss_slope(20, area, rent))", "-19600"),
      tools=["A function can be defined inside another and can use the outer function's arguments. Demo: inside `def outer(a):` write `def g(v): return v + a` and `return g(1)`; then `outer(5)` is `6`."],
      note="**Walkthrough:** the inner `L` freezes the data so only the weight varies. At 20 the slope is −19600: raise the weight. At about 21.70 it is 0: the bottom of the valley.\n\n**Common mistake:** nudging `area` instead of `w`; that answers a different question."),
    C("der-d7",
      "**What it's for:** one training step, the move every optimiser makes. Write `step(w, slope, lr)`: move `w` against the slope by `lr` times the slope.",
      """
      def step(w, slope, lr):
          pass
      """,
      """
      assert abs(step(20, -19600, 1e-4) - 21.96) < 1e-9
      assert step(5, 0, 0.1) == 5
      assert abs(step(3, 6, 0.1) - 2.4) < 1e-12
      """,
      """
      def step(w, slope, lr):
          return w - lr * slope
      """,
      hints=["Negative slope means go up; positive means go down.", "Subtracting the slope does both.", "`return w - lr * slope`."],
      inputs=[("w", "a number: current weight."), ("slope", "a number: the derivative of the loss at `w`."), ("lr", "a small positive number, the **learning rate**: how big a step to take.")],
      returns="a number: the new weight $w - \\text{lr} \\cdot \\text{slope}$.",
      example=("", "step(20, -19600, 1e-4)", "21.96"),
      note="**Walkthrough:** slope −19600 times 0.0001 is −1.96; subtracting it raises $w$ from 20 to 21.96.\n\n**Common mistake:** `w + lr * slope` walks uphill and the error grows."),
    C("der-d8",
      "**What it's for:** training the one-weight rent model with nothing but nudge tests (a preview of stage 5). Write `train(area, rent, w0, lr, steps)`: repeat `steps` times: compute the central-difference slope of the MSE at the current `w` (h = 1e-4), then step against it. Return the final `w`.",
      """
      import numpy as np

      def train(area, rent, w0, lr, steps):
          pass
      """,
      """
      import numpy as np
      area = np.array([50, 80, 35, 120, 65.]); rent = np.array([1200, 1900, 1100, 2300, 1500.])
      assert np.isclose(train(area, rent, 0.0, 1e-4, 200), 21.7043, atol=1e-3)
      assert train(area, rent, 20.0, 1e-4, 0) == 20.0
      """,
      """
      def train(area, rent, w0, lr, steps):
          def L(v):
              return ((v * area - rent) ** 2).mean()
          w, h = w0, 1e-4
          for _ in range(steps):
              slope = (L(w + h) - L(w - h)) / (2 * h)
              w = w - lr * slope
          return w
      """,
      hints=["Combine `loss_slope` and `step` in a loop.", "`for _ in range(steps):` then compute `slope`, then update `w`.", "Start from `w = w0`; return `w` after the loop."],
      inputs=[("area", "1-D NumPy array `(N,)`."), ("rent", "1-D NumPy array `(N,)`."), ("w0", "a number: the starting weight."), ("lr", "the learning rate, e.g. `1e-4`."), ("steps", "an int: how many updates.")],
      returns="a number: the weight after `steps` updates.",
      example=(A5, "round(train(area, rent, 0.0, 1e-4, 200), 2)", "21.7"),
      note="**Walkthrough:** each pass asks the nudge question and takes a small step downhill. It settles at about 21.70 per m², the weight with the smallest mean squared error. A loop over *steps* is fine: each step depends on the last.\n\n**Common mistake:** a learning rate like `0.01` is too big here: steps overshoot the valley and `w` blows up. Try it and watch."),
    E("der-p5", "In your own words: what does the sign of the derivative of the error tell you, and what does its size tell you?",
      ["Sign: whether the error rises or falls as the weight increases",
       "So you move the weight opposite to the sign",
       "Size: how sensitive the error is to that weight right now",
       "Near the best weight the derivative is close to 0"],
      hints=["Think of standing on a hillside."]),
  ],
  "reviewPool": [
    M("der-r1", "Slope of the line through $(0, 1)$ and $(2, 7)$?", "3", hints=["Rise 6, run 2."], solution="3."),
    M("der-r2", "Forward difference of $f(x) = x^2$ at $x = 1$ with $h = 1$?", "3",
      hints=["$(f(2) - f(1))/1$."], solution="$(4 - 1)/1 = 3$; the true slope is 2. Big $h$, big error."),
    M("der-r3", "Central difference of $f(x) = x^2$ at $x = 1$ with $h = 1$?", "2",
      hints=["$(f(2) - f(0))/2$."], solution="$(4 - 0)/2 = 2$: exact, because the bends cancel for a parabola."),
    C("der-r4",
      "**What it's for:** finding where a curve is flattest, the place training aims for. Write `flattest(f, xs)`: the point in `xs` where the central-difference slope (h = 1e-5) is closest to 0.",
      """
      import numpy as np

      def flattest(f, xs):
          pass
      """,
      """
      import numpy as np
      xs = np.linspace(-3, 3, 61)
      assert np.isclose(flattest(lambda x: (x - 1) ** 2, xs), 1.0)
      assert np.isclose(flattest(lambda x: (x + 2) ** 2 + 5, xs), -2.0)
      """,
      """
      def flattest(f, xs):
          h = 1e-5
          s = (f(xs + h) - f(xs - h)) / (2 * h)
          return xs[np.abs(s).argmin()]
      """,
      hints=["Slopes at every point first (drill `slopes`).", "Closest to 0 means smallest `np.abs`.", "`xs[np.abs(s).argmin()]`."],
      inputs=[("f", "a function that works on NumPy arrays."), ("xs", "a 1-D NumPy array `(n,)` of candidate points.")],
      returns="a number: the entry of `xs` with the smallest absolute slope.",
      example=("xs = np.array([-1., 0., 1., 2.])", "flattest(lambda x: (x - 1) ** 2, xs)", "1.0"),
      note="**Walkthrough:** slopes of $(x-1)^2$ are $2(x-1)$; the absolute value is smallest at $x = 1$.\n\n**Common mistake:** `s.argmin()` without `abs` picks the most negative slope, the steepest downhill point."),
    E("der-r5", "Why is the central difference more accurate than the forward difference?",
      ["Forward difference only looks to one side, so curvature biases it",
       "Central difference looks equally to both sides",
       "The curvature errors from each side cancel",
       "Its error shrinks like h squared rather than h"],
      hints=["Try both on $x^2$ with $h = 1$."]),
  ],
  "selfExplanation": {
    "prompt": "Explain to a friend how a derivative tells you whether to raise or lower a weight, using the rent example with weight 20.",
    "rubric": [
      "Nudge the weight a little and see how the error changes",
      "The ratio change-in-error over nudge is the derivative",
      "At weight 20 it is about -20000 for apartment 0, so raise the weight",
      "Training repeats this for every weight and steps downhill"
    ]
  }
}
