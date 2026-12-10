FILE = "lesson-calc-autodiff"

BASE = '''
class Value:
    """A number that remembers how it was made, so slopes can flow back."""
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self._parents = parents
        self._backward = lambda: None

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out
'''

FULL = BASE + '''
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + (other * -1 if isinstance(other, Value) else Value(-other))

    def __pow__(self, n):
        out = Value(self.data ** n, (self,))
        def _backward():
            self.grad += n * self.data ** (n - 1) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        order, seen = [], set()
        def visit(v):
            if id(v) not in seen:
                seen.add(id(v))
                for p in v._parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            v._backward()
'''


def ind(code):
    return "\n".join(("      " + l) if l else "" for l in code.strip("\n").split("\n"))


def with_cls(code, cls=BASE):
    """Starter/solution text: the given class, then the learner's function."""
    return "\n" + ind(cls) + "\n\n" + code.lstrip("\n")


def tests(cls, body):
    return "\n" + ind(cls) + "\n" + body


LESSON = {
  "topicID": "calc-autodiff",
  "masteryStreak": 8,
  "resources": [
    R("Andrej Karpathy, The spelled-out intro to neural networks and backpropagation: building micrograd", "https://www.youtube.com/watch?v=VMj-3S1tku0", "watch",
      "Watch first: this lesson's Value class, built live in about two hours."),
    R("micrograd on GitHub (Karpathy)", "https://github.com/karpathy/micrograd", "practice",
      "Go deeper: about 100 lines of autograd engine plus a small neural-net library on top."),
    R("Dive into Deep Learning, 2.5: Automatic differentiation", "https://d2l.ai/chapter_preliminaries/autograd.html", "read",
      "Go deeper: the same idea in PyTorch, which you'll use from stage 8."),
  ],
  "intro": r"""### Why you need this

Last lesson you wrote lesson 0's backward pass by hand: five careful steps, and a gradient check to be sure. Change the network (add a layer, swap ReLU for tanh) and you'd write it again. **Automatic differentiation** removes that work: every number remembers which operation made it and from what, so the backward pass can be run mechanically, for any network you write.

### The idea, with small numbers

Redo apartment 0 with "smart numbers". $w = 20$. Computing $g = w \times 50$ makes a new number 1000 that remembers "I am a product of $w$ and 50". Then $m = g - 1200 = -200$ remembers "I came from $g$". Then $L = m^2 = 40000$ remembers "I am $m$ squared". That chain of memories is the computation graph, built automatically as you compute.

To get slopes: give $L$ a slope of 1, then visit the numbers from last to first. Each one passes its slope to its parents using only its own local rule: a square passes back $2m \times$ its slope ($-400$), a subtraction passes it straight through ($-400$), a product passes back the *other* factor times its slope ($50 \times -400 = -20000$ for $w$). No hand-derived formula anywhere.

One subtlety: when a number feeds two places, slopes from both arrive, so each parent **adds** (`+=`) rather than overwrites.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| `Value` | "a value node" | a number plus its parents and how to pass slopes back | `Value(20)` |
| `.grad` | "its grad" | $\partial L / \partial$ this number, filled in by the backward pass | $w$.grad $= -20000$ |
| `_backward` | "local backward" | the node's own rule for sending slope to its parents | for $a \times b$: $a$.grad += $b \cdot$ out.grad |
| topological order | "parents before children" | an order where every number comes after the numbers it was made from | $w, 50, g, 1200, m, L$ |

### In NumPy (well, plain Python)

```python
w = Value(20.0)
L = (w * 50 - 1200) ** 2      # builds the graph while computing 40000
L.backward()                  # visits nodes in reverse order
w.grad                        # -20000.0
```

### Where this shows up in a neural network

PyTorch's tensors are this `Value` idea, with whole arrays instead of single numbers and hundreds of operations instead of four. `loss.backward()` in stage 8 runs exactly this reverse visit, filling `.grad` on every weight.""",
  "workedExample": {
    "title": "Slopes from local rules only",
    "problem": "$a = 2$, $b = -3$, $c = 10$. $e = a \\times b$, $d = e + c$, $L = d \\times f$ with $f = -2$. Find every slope.",
    "steps": [
      "Forward: $e = -6$, $d = 4$, $L = -8$.",
      "$L$.grad $= 1$. Product rule: $d$.grad $= f \\times 1 = -2$, $f$.grad $= d \\times 1 = 4$.",
      "Addition passes straight through: $e$.grad $= -2$, $c$.grad $= -2$.",
      "Product again: $a$.grad $= b \\times e$.grad $= (-3)(-2) = 6$; $b$.grad $= a \\times e$.grad $= 2 \\times (-2) = -4$. (This is the example from Karpathy's micrograd video.)"
    ]
  },
  "fadedExample": {
    "title": "A value used twice",
    "problem": "$b = a \\times a$ with $a = 3$. Find $a$.grad after `b.backward()`.",
    "steps": [
      step("The product node has two parents, and both are $a$."),
      blank("First parent receives other × out.grad $= 3 \\times 1 = $", "3"),
      blank("Second parent receives $3 \\times 1 = $", "3"),
      blank("With `+=`, $a$.grad ends at", "6"),
      step("Correct: the slope of $a^2$ is $2a = 6$. With `=` instead of `+=`, it would wrongly be 3."),
    ]
  },
  "practice": [
    M("ad-p1", "A product node $c = a \\times b$ with $a = 4$, $b = 5$ receives $c$.grad $= 2$. What does $a$ receive?", "10",
      hints=["The other factor times the incoming slope."], solution="$5 \\times 2 = 10$."),
    M("ad-p2", "A sum node $c = a + b$ receives $c$.grad $= -7$. What does $b$ receive?", "-7", hints=["Sums pass slopes straight through."], solution="$-7$."),
    M("ad-p3", "A node $c = a^3$ with $a = 2$ receives $c$.grad $= 1$. What does $a$ receive?", "12", hints=["Power rule $3a^2$."], solution="$3 \\cdot 4 = 12$."),
    M("ad-p4", "In the worked example, what is $c$.grad?", "-2", hints=["Addition passes $d$.grad through."], solution="$-2$."),
    C("ad-d1",
      "**What it's for:** the product node's local rule, by itself. Write `mul_local(a, b, g)`: for $c = a \\times b$ receiving slope `g`, return `(slope for a, slope for b)`.",
      """
      def mul_local(a, b, g):
          pass
      """,
      """
      assert mul_local(4, 5, 2) == (10, 8)
      assert mul_local(20, 50, -400) == (-20000, -8000)
      """,
      """
      def mul_local(a, b, g):
          return b * g, a * g
      """,
      hints=["Nudging `a` moves `c` by `b` per unit.", "So `a` gets `b * g`; `b` gets `a * g`.", "Return the pair."],
      inputs=[("a", "a number: first factor."), ("b", "a number: second factor."), ("g", "a number: the slope arriving at $c$.")],
      returns="a tuple of two numbers.",
      example=("", "mul_local(4, 5, 2)", "(10, 8)"),
      note="**Walkthrough:** each factor gets the *other* factor times the incoming slope. For the rent graph, $w$ gets $50 \\times (-400)$.\n\n**Common mistake:** giving `a` its own value times `g`."),
    C("ad-d2",
      "**What it's for:** the power node's local rule. Write `pow_local(a, n, g)`: for $c = a^n$ receiving slope `g`, the slope for `a`.",
      """
      def pow_local(a, n, g):
          pass
      """,
      """
      assert pow_local(2, 3, 1) == 12
      assert pow_local(-200, 2, 1) == -400
      """,
      """
      def pow_local(a, n, g):
          return n * a ** (n - 1) * g
      """,
      hints=["Power rule, times the incoming slope.", "`n * a ** (n - 1)` is the local slope.", "Multiply by `g`."],
      inputs=[("a", "a number."), ("n", "a number: the power."), ("g", "a number: incoming slope.")],
      returns="a number.",
      example=("", "pow_local(2, 3, 1)", "12"),
      note="**Walkthrough:** for $m^2$ with $m = -200$: $2 \\times (-200) = -400$, the start of the rent backward pass.\n\n**Common mistake:** forgetting `* g`: correct only when the node is the loss itself."),
    C("ad-d3",
      "**What it's for:** adding an operation to the engine. The `Value` class below already supports `*`. Write a function `add(a, b)` that returns a new `Value` for `a.data + b.data` with parents `(a, b)` and a `_backward` that sends its slope to both parents (with `+=`).",
      with_cls("""
      def add(a, b):
          pass
      """),
      tests(BASE, """
      a, b = Value(2.0), Value(-3.0)
      c = add(a, b)
      assert c.data == -1.0 and c._parents == (a, b)
      c.grad = 5.0; c._backward()
      assert a.grad == 5.0 and b.grad == 5.0
      x = Value(4.0); y = add(x, x); y.grad = 1.0; y._backward()
      assert x.grad == 2.0, 'use += so both paths count'
      """),
      with_cls("""
      def add(a, b):
          out = Value(a.data + b.data, (a, b))
          def _backward():
              a.grad += out.grad
              b.grad += out.grad
          out._backward = _backward
          return out
      """),
      hints=["Copy the shape of `__mul__`.", "`out = Value(a.data + b.data, (a, b))`, then define `_backward` inside.", "In `_backward`: `a.grad += out.grad` and `b.grad += out.grad`; attach it with `out._backward = _backward`."],
      inputs=[("a", "a `Value`."), ("b", "a `Value`.")],
      returns="a new `Value` holding the sum, wired for the backward pass.",
      example=("", "add(Value(2.0), Value(-3.0)).data", "-1.0"),
      tools=["A function defined inside another can read and change the outer function's variables later. Demo: `_backward` still sees `a`, `b` and `out` when it's called long after `add` returned."],
      note="**Walkthrough:** the node computes its value now and stores *how to pass slopes back* for later. The closure remembers `a`, `b` and `out`.\n\n**Common mistake:** `a.grad = out.grad` overwrites; `add(x, x)` then gives 1 instead of 2."),
    C("ad-d4",
      "**What it's for:** ReLU as an engine operation. Write `relu(a)`: a new `Value` with data `max(a.data, 0)`, parent `(a,)`, whose `_backward` passes the slope only if `a.data > 0`.",
      with_cls("""
      def relu(a):
          pass
      """),
      tests(BASE, """
      a = Value(250.0); r = relu(a); r.grad = 3.0; r._backward()
      assert r.data == 250.0 and a.grad == 3.0
      b = Value(-300.0); s = relu(b); s.grad = 3.0; s._backward()
      assert s.data == 0 and b.grad == 0.0
      """),
      with_cls("""
      def relu(a):
          out = Value(max(a.data, 0), (a,))
          def _backward():
              a.grad += (1.0 if a.data > 0 else 0.0) * out.grad
          out._backward = _backward
          return out
      """),
      hints=["Same pattern as `add`, one parent.", "Data: `max(a.data, 0)`.", "In `_backward`: `a.grad += (1.0 if a.data > 0 else 0.0) * out.grad`."],
      inputs=[("a", "a `Value`.")],
      returns="a new `Value`.",
      example=("", "relu(Value(-300.0)).data", "0"),
      note="**Walkthrough:** the 'near the centre' neuron at 6 km has $z = -300$; it outputs 0 and passes back no slope.\n\n**Common mistake:** checking `out.grad > 0` instead of `a.data > 0`."),
    C("ad-d5",
      "**What it's for:** the order of the backward visit. Write `topo(root)`: a list of every `Value` reachable from `root` through `_parents`, each appearing once, with every node *after* all of its parents (so `root` is last).",
      with_cls("""
      def topo(root):
          pass
      """),
      tests(BASE, """
      w = Value(20.0); g = w * 50; m = g * 1; L = m * m
      order = topo(L)
      assert order[-1] is L and len(order) == len({id(v) for v in order}) == 6
      pos = {id(v): i for i, v in enumerate(order)}
      assert all(pos[id(p)] < pos[id(v)] for v in order for p in v._parents)
      """),
      with_cls("""
      def topo(root):
          order, seen = [], set()
          def visit(v):
              if id(v) not in seen:
                  seen.add(id(v))
                  for p in v._parents:
                      visit(p)
                  order.append(v)
          visit(root)
          return order
      """),
      hints=["Visit a node's parents before adding the node itself (depth-first).", "Keep a `seen` set of `id(v)` so shared nodes appear once.", "A nested `visit(v)` that recurses into `v._parents`, then `order.append(v)`."],
      inputs=[("root", "a `Value`: usually the loss.")],
      returns="a list of `Value`s: parents before children, `root` last.",
      example=("w = Value(20.0); L = w * 50", "len(topo(L))", "3"),
      tools=["`id(v)` is a number unique to each object, handy for a `set` of visited nodes."],
      note="**Walkthrough:** depth-first: before appending a node, append everything it came from. Here: `w`, `50`, `g`, `1`, `m`, `L` (the `m * m` node lists `m` twice but it's added once).\n\n**Common mistake:** appending before recursing gives children before parents, and the backward pass then runs in the wrong order."),
    C("ad-d6",
      "**What it's for:** the engine's main switch. Write `backprop(root)`: set `root.grad = 1.0`, then call `_backward()` on every node in **reverse** topological order.",
      with_cls("""
      def backprop(root):
          pass
      """),
      tests(BASE, """
      def topo(root):
          order, seen = [], set()
          def visit(v):
              if id(v) not in seen:
                  seen.add(id(v)); [visit(p) for p in v._parents]; order.append(v)
          visit(root); return order
      w = Value(20.0); g = w * 50; m = Value(-1200.0); L = (g * 1) * (g * 1)
      backprop(L)
      assert L.grad == 1.0 and w.grad == 2 * 1000 * 50
      a = Value(3.0); b = a * a; backprop(b); assert a.grad == 6.0
      """),
      with_cls("""
      def backprop(root):
          order, seen = [], set()
          def visit(v):
              if id(v) not in seen:
                  seen.add(id(v))
                  for p in v._parents:
                      visit(p)
                  order.append(v)
          visit(root)
          root.grad = 1.0
          for v in reversed(order):
              v._backward()
      """),
      hints=["Build the order with `topo` (copy it in).", "Start with `root.grad = 1.0`: the loss's slope with respect to itself.", "`for v in reversed(order): v._backward()`."],
      inputs=[("root", "a `Value`: the loss.")],
      returns="nothing; afterwards every node's `.grad` holds $\\partial \\text{root}/\\partial$ node.",
      example=("a = Value(3.0); b = a * a; backprop(b)", "a.grad", "6.0"),
      tools=["`reversed(lst)` walks a list from the end. Demo: `list(reversed([1, 2, 3]))` is `[3, 2, 1]`."],
      note="**Walkthrough:** reverse order guarantees a node has received slope from *all* its children before it passes slope on to its parents.\n\n**Common mistake:** forgetting `root.grad = 1.0`: every slope then stays 0."),
    C("ad-d7",
      "**What it's for:** using the finished engine. With the full `Value` class (it supports `+`, `-`, `*`, `**` and `.backward()`), write `rent_grad(w, area, rent)`: build $L = (w \\cdot \\text{area} - \\text{rent})^2$ from `Value`s, run the backward pass, return `(L.data, w_grad)`.",
      with_cls("""
      def rent_grad(w, area, rent):
          pass
      """, FULL),
      tests(FULL, """
      assert rent_grad(20.0, 50.0, 1200.0) == (40000.0, -20000.0)
      assert rent_grad(25.0, 80.0, 1900.0) == (10000.0, 16000.0)
      """),
      with_cls("""
      def rent_grad(w, area, rent):
          wv = Value(w)
          L = (wv * area - rent) ** 2
          L.backward()
          return L.data, wv.grad
      """, FULL),
      hints=["Wrap the weight: `wv = Value(w)`.", "Write the formula normally: `L = (wv * area - rent) ** 2`.", "`L.backward()`, then return `L.data, wv.grad`."],
      inputs=[("w", "a float: the weight."), ("area", "a float."), ("rent", "a float.")],
      returns="a tuple: the loss and its slope with respect to `w`.",
      example=("", "rent_grad(20.0, 50.0, 1200.0)", "(40000.0, -20000.0)"),
      note="**Walkthrough:** you wrote only the forward formula; the engine produced −20000, matching every earlier lesson.\n\n**Common mistake:** returning `L.grad` (always 1) instead of the weight's grad."),
    C("ad-d8",
      "**What it's for:** a whole batch, no hand-derived gradient. Using the full `Value` class, write `batch_grads(w, b, area, rent)`: the mean squared error of guesses `w * area[i] + b` over all apartments, and the slopes for `w` and `b`. Return `(loss, w_grad, b_grad)`.",
      with_cls("""
      def batch_grads(w, b, area, rent):
          pass
      """, FULL),
      tests(FULL, """
      area = [50, 80, 35, 120, 65.]; rent = [1200, 1900, 1100, 2300, 1500.]
      L, gw, gb = batch_grads(20.0, 0.0, area, rent)
      assert abs(L - 68000) < 1e-6 and abs(gw + 19600) < 1e-6 and abs(gb + 400) < 1e-6
      """),
      with_cls("""
      def batch_grads(w, b, area, rent):
          wv, bv = Value(w), Value(b)
          total = Value(0.0)
          for a, y in zip(area, rent):
              total = total + (wv * a + bv - y) ** 2
          L = total * (1 / len(area))
          L.backward()
          return L.data, wv.grad, bv.grad
      """, FULL),
      hints=["Wrap `w` and `b` once; reuse them for every apartment.", "Accumulate `total = total + (wv * a + bv - y) ** 2` in a loop, then multiply by `1 / N`.", "`L.backward()`; return the data and both grads."],
      inputs=[("w", "float."), ("b", "float."), ("area", "a list of `N` floats."), ("rent", "a list of `N` floats.")],
      returns="a tuple of three floats: loss, slope for `w`, slope for `b`.",
      example=("area = [50, 80, 35, 120, 65.]; rent = [1200, 1900, 1100, 2300, 1500.]", "[round(v) for v in batch_grads(20.0, 0.0, area, rent)]", "[68000, -19600, -400]"),
      tools=["`zip(xs, ys)` walks two lists in step. Demo: `list(zip([1, 2], [3, 4]))` is `[(1, 3), (2, 4)]`."],
      note="**Walkthrough:** `wv` feeds five products, so five slopes arrive and `+=` adds them: −19600, exactly the vectorised formula from the chain-rule lesson.\n\n**Common mistake:** creating `Value(w)` inside the loop makes five separate weights, each with a fifth of the gradient."),
    C("ad-d9",
      "**What it's for:** proving the engine on something you can check by hand. Write `check_engine(x)`: with the full `Value` class, build $f = x^3 - 2x^2 + x$ at `x`, run backward, and return `(f.data, grad, expected)` where `expected` is the power-rule slope $3x^2 - 4x + 1$.",
      with_cls("""
      def check_engine(x):
          pass
      """, FULL),
      tests(FULL, """
      v, g, e = check_engine(2.0)
      assert v == 2.0 and g == 5.0 and e == 5.0
      v, g, e = check_engine(-1.0)
      assert abs(g - 8.0) < 1e-12 and e == 8.0
      """),
      with_cls("""
      def check_engine(x):
          xv = Value(x)
          f = xv ** 3 - xv ** 2 * 2 + xv
          f.backward()
          return f.data, xv.grad, 3 * x ** 2 - 4 * x + 1
      """, FULL),
      hints=["`xv = Value(x)`; write the polynomial with `**`, `*`, `-`, `+`.", "Put the `Value` on the left: `xv ** 2 * 2`, not `2 * xv ** 2` (this class has no right-hand multiply).", "`f.backward()`; return the three numbers."],
      inputs=[("x", "a float.")],
      returns="a tuple: $f(x)$, the engine's slope, the power-rule slope.",
      example=("", "check_engine(2.0)", "(2.0, 5.0, 5.0)"),
      note="**Walkthrough:** `xv` is used three times, so three slopes add up: $12 - 8 + 1 = 5$ at $x = 2$.\n\n**Common mistake:** `2 * xv ** 2` raises a TypeError: Python asks the number `2` how to multiply a `Value`, and it doesn't know. Real libraries add `__rmul__` for this."),
    E("ad-p5", "Why does each node add (+=) to its parents' grads instead of setting them, and why must nodes be visited in reverse topological order?",
      ["A value can feed several later operations", "Its total slope is the sum over all those paths, so contributions must accumulate",
       "A node may only pass slope on once it has received slope from every child", "Reverse topological order guarantees all children are processed first"],
      hints=["Think of `a * a` and of `w` feeding five apartments."]),
  ],
  "reviewPool": [
    M("ad-r1", "In $L = (w \\cdot 50 - 1200)^2$ at $w = 20$, what grad does the subtraction node pass to the product node?", "-400",
      hints=["Subtraction passes its slope straight through."], solution="$-400$."),
    M("ad-r2", "A node $c = a \\times b$ with $a = 3$, $b = 7$ receives slope 1. What does $b$ receive?", "3", hints=["The other factor."], solution="3."),
    M("ad-r3", "How many `Value` nodes does `(w * 50 - 1200) ** 2` create, counting `w` and the constants it wraps? (`a - k` is built as `a + Value(-k)`.)", "6",
      hints=["w, 50, the product, −1200, the sum, the square."], solution="6."),
    C("ad-r4",
      "**What it's for:** a node with a different local rule. Write `square_local(a, g)`: the slope sent to `a` by $c = a^2$ receiving slope `g`.",
      """
      def square_local(a, g):
          pass
      """,
      """
      assert square_local(-200, 1) == -400 and square_local(3, 2) == 12
      """,
      """
      def square_local(a, g):
          return 2 * a * g
      """,
      hints=["Slope of $a^2$ is $2a$.", "Times the incoming slope.", "`2 * a * g`."],
      inputs=[("a", "a number."), ("g", "a number: incoming slope.")],
      returns="a number.",
      example=("", "square_local(3, 2)", "12"),
      note="**Walkthrough:** local slope times incoming slope, as for every node.\n\n**Common mistake:** `a ** 2 * g` sends back the value, not the slope."),
    E("ad-r5", "What does an automatic-differentiation engine record during the forward pass, and why does that remove the need to derive gradients by hand?",
      ["Each result records its parents and the operation that made it", "Each operation knows its own local slope rule",
       "The backward pass applies the chain rule mechanically through the recorded graph", "So any composition of known operations gets exact gradients automatically"],
      hints=["What would change if you swapped ReLU for tanh?"]),
  ],
  "selfExplanation": {
    "prompt": "Explain how a micrograd-style engine computes the slope of (w·50 − 1200)² with respect to w, from building the graph to the final grad.",
    "rubric": [
      "Each operation creates a Value that remembers its parents and local backward rule",
      "backward() sets the loss's grad to 1 and visits nodes in reverse topological order",
      "Each node sends local slope × its grad to its parents, adding with +=",
      "The square sends -400, the subtraction passes it on, the product sends 50 × -400 = -20000 to w"
    ]
  }
}
