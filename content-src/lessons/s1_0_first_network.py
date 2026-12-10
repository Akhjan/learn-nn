FILE = "lesson-first-network"
LESSON = {
  "topicID": "py-first-network",
  "masteryStreak": 7,
  "resources": [
    R("3Blue1Brown: But what is a neural network?", "https://www.3blue1brown.com/lessons/neural-networks", "watch",
      "Watch first: the same idea with handwritten digits."),
    R("MIT 15.773 Hands-on Deep Learning (Ramakrishnan), lecture 1: intro to neural networks",
      "https://ocw.mit.edu/courses/15-773-hands-on-deep-learning-spring-2024/", "watch",
      "Go deeper: a working network on real data before the pieces, the approach this lesson follows."),
    R("Andrew Ng, Neural Networks and Deep Learning, week 1: what is a neural network?",
      "https://www.coursera.org/learn/neural-networks-deep-learning", "watch",
      "Go deeper: the house-price version of this lesson (free to audit)."),
  ],
  "intro": r"""### Why you need this

You have 5 apartments. For each one you know three numbers: its floor area in m², its number of rooms and how many km it is from the city centre. You also know its monthly rent. A new apartment comes up: 70 m², 3 rooms, 2 km out. **What rent should you expect?** A neural network is a machine for exactly this kind of guess. This lesson shows you one working end to end, before we learn its pieces.

| Apartment | Area (m²) | Rooms | km to centre | Rent |
|---|---|---|---|---|
| 0 | 50 | 2 | 3.0 | 1200 |
| 1 | 80 | 3 | 1.5 | 1900 |
| 2 | 35 | 1 | 0.5 | 1100 |
| 3 | 120 | 4 | 6.0 | 2300 |
| 4 | 65 | 2 | 2.0 | 1500 |

### The idea, with small numbers

The smallest piece of a network is a **neuron**. It multiplies each input by a number it holds, adds the results up, and adds one more number. Take apartment 0, and a neuron holding the numbers 20, 100 and −50, plus 200:

20 × 50 + 100 × 2 + (−50) × 3 + 200 = 1000 + 200 − 150 + 200 = **1250**

So this neuron guesses 1250. The real rent is 1200: not bad. Reading the numbers: each m² adds 20, each room adds 100, each km from the centre takes off 50, and every apartment starts from 200.

A network puts several neurons side by side (a **layer**). Each one looks at the same three inputs with its own numbers, so each can pick up a different pattern. Between layers sits a tiny rule called **ReLU**: if a neuron's result is negative, replace it with 0; otherwise keep it. A second layer then combines the first layer's outputs into the final guess.

### Naming it

| Symbol | Say it as | Means | In our example |
|---|---|---|---|
| $x$ | "x" | the inputs for one apartment | $(50, 2, 3)$ |
| $w$ | "w", the weights | the numbers a neuron multiplies the inputs by | $(20, 100, -50)$ |
| $b$ | "b", the bias | the number the neuron adds at the end | $200$ |
| $\hat y$ | "y-hat" | the network's guess | $1250$ |
| $y$ | "y" | the true answer | $1200$ |
| $\text{ReLU}(z)$ | "relu of z" | $z$ if $z$ is positive, else $0$ | $\text{ReLU}(-150) = 0$ |

With these names one neuron computes $\hat y = w_1 x_1 + w_2 x_2 + w_3 x_3 + b$, where $x_1$ is the first input (counting from 1 in maths), $w_1$ is its weight, and so on. With our numbers that's $20 \cdot 50 + 100 \cdot 2 - 50 \cdot 3 + 200 = 1250$.

### In NumPy

```python
import numpy as np
x = np.array([50, 2, 3.0])      # one apartment, shape (3,)
w = np.array([20, 100, -50])    # the neuron's weights, shape (3,)
b = 200
y_hat = (w * x).sum() + b       # w * x multiplies matching entries -> 1250.0
```

Here is the whole network, all 5 apartments at once. **You don't need to follow every line yet**: each of the next lessons explains one of them.

```python
X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5],
              [120, 4, 6.0], [65, 2, 2.0]])          # (5, 3): 5 apartments, 3 numbers each
W1 = np.array([[20, 100, -50], [0, 0, -100],
               [10, 0, 0], [0, 50, 0]])              # (4, 3): 4 neurons, 3 weights each
b1 = np.array([200, 300, -600, -100])                # (4,): one bias per neuron
w2 = np.array([1, 1, 0.5, -1]); b2 = 0               # the output neuron
H = np.maximum(X @ W1.T + b1, 0)                     # (5, 4): layer 1, then ReLU
y_hat = H @ w2 + b2                                  # (5,): one guess per apartment
# y_hat is [1250, 2225, 1225, 2900, 1725]; the true rents are [1200, 1900, 1100, 2300, 1500]
```

The guesses are off because we made the weights up. **Training** a network means finding better weights automatically from the data; that's stage 7.

### Where this goes next

Every line above uses something stage 1 teaches: storing the table as an array and reading its shape (Arrays), pulling out rows and columns (Indexing), adding `b1` to every row (Broadcasting), `np.maximum` and sums (Reductions), doing all 5 apartments without a loop (Vectorising), and `X @ W1.T` (Matmul). Come back to this lesson whenever you want to see where a piece fits.""",
  "workedExample": {
    "title": "One neuron, apartment 1",
    "problem": "A neuron has weights $w = (20, 100, -50)$ and bias $b = 200$. Apartment 1 has $x = (80, 3, 1.5)$: 80 m², 3 rooms, 1.5 km out. What does the neuron guess, and how far off is it from the real rent of 1900?",
    "steps": [
      "Multiply each input by its weight: $20 \\times 80 = 1600$, $100 \\times 3 = 300$, $-50 \\times 1.5 = -75$.",
      "Add them up: $1600 + 300 - 75 = 1825$.",
      "Add the bias: $\\hat y = 1825 + 200 = 2025$.",
      "Error = guess minus truth: $\\hat y - y = 2025 - 1900 = 125$. Positive means the neuron guessed too high.",
      "In NumPy: `(np.array([20, 100, -50]) * np.array([80, 3, 1.5])).sum() + 200` gives `2025.0`."
    ]
  },
  "fadedExample": {
    "title": "Now you try: apartment 2",
    "problem": "Same neuron, $w = (20, 100, -50)$ and $b = 200$. Apartment 2 has $x = (35, 1, 0.5)$ and real rent $y = 1100$.",
    "steps": [
      blank("First product, area times its weight, $20 \\times 35$:", "700"),
      step("The other two products are $100 \\times 1 = 100$ and $-50 \\times 0.5 = -25$."),
      blank("Add the three products and the bias 200 to get $\\hat y$:", "975"),
      blank("Error $\\hat y - y$:", "-125"),
      step("Negative: the neuron guessed too low. Small, central apartments rent for more than this neuron expects."),
    ]
  },
  "practice": [
    M("fn-p1", "Same neuron, $w = (20, 100, -50)$, $b = 200$. Apartment 4 is $x = (65, 2, 2)$. What is $\\hat y$?", "1600",
      hints=["Multiply each input by its weight, add up, then add $b$."],
      solution="$20 \\cdot 65 + 100 \\cdot 2 - 50 \\cdot 2 + 200 = 1300 + 200 - 100 + 200 = 1600$."),
    M("fn-p2", "What is $\\text{ReLU}(-300)$?", "0",
      hints=["ReLU keeps positive numbers and replaces negative ones with 0."],
      solution="$-300$ is negative, so ReLU gives $0$."),
    M("fn-p3", "A \"near the centre\" neuron has weights $w = (0, 0, -100)$ and bias $b = 300$, followed by ReLU. What does it output for an apartment 0.5 km from the centre (any area, any rooms)?", "250",
      hints=["The zero weights ignore area and rooms.", "$-100 \\times 0.5 + 300$, then ReLU."],
      solution="$-100 \\cdot 0.5 + 300 = 250$, which is positive, so ReLU keeps $250$. Past 3 km the result goes negative and ReLU gives $0$: the neuron only \"fires\" for central apartments."),
    M("fn-p4", "A layer has 4 neurons, and each one looks at the same 3 inputs. Each neuron has one weight per input and one bias. How many numbers does the layer hold in total?", "16",
      hints=["Each neuron: 3 weights + 1 bias."],
      solution="Each neuron holds $3 + 1 = 4$ numbers, and there are 4 neurons: $4 \\times 4 = 16$."),
    C("fn-p5",
      "Write `neuron(x, w, b)` that computes one neuron's output (no ReLU).",
      """
      import numpy as np

      def neuron(x, w, b):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(neuron(np.array([50, 2, 3.0]), np.array([20, 100, -50]), 200), 1250)
      assert np.isclose(neuron(np.array([1.0, 1.0]), np.array([2.0, -3.0]), 0.5), -0.5)
      assert np.isclose(neuron(np.array([4.0]), np.array([0.5]), 0), 2)
      """,
      """
      def neuron(x, w, b):
          return (w * x).sum() + b
      """,
      hints=["Multiply matching entries of `w` and `x`, add them up, add `b`."],
      inputs=[("x", "a 1-D NumPy array of shape `(d,)`: the `d` inputs for one example (for the apartments, `d = 3`)."),
              ("w", "a 1-D NumPy array of shape `(d,)`: one weight per input."),
              ("b", "a number: the bias.")],
      returns="a number: $w_1 x_1 + \\dots + w_d x_d + b$.",
      example=("", "neuron(np.array([50, 2, 3.0]), np.array([20, 100, -50]), 200)", "1250.0"),
      tools=["`w * x` multiplies matching entries of two arrays of the same shape. Demo: `np.array([1, 2]) * np.array([3, 4])` is `array([3, 8])`.",
             "`a.sum()` adds up every entry of `a`. Demo: `np.array([3, 8]).sum()` is `11`."],
      note="**Walkthrough:** `w * x` gives the three products `[1000, 200, -150]`, `.sum()` adds them to 1050, and `+ b` makes 1250.\n\n**Common mistake:** `w * x + b` without `.sum()` returns an array of three numbers instead of one guess."),
    C("fn-d1",
      "**What it's for:** to know how good a guess is, you compare it with the truth. Write `error(y_hat, y)` that returns guess minus truth.",
      """
      import numpy as np

      def error(y_hat, y):
          pass
      """,
      """
      assert error(1250, 1200) == 50
      assert error(975, 1100) == -125
      assert error(3.5, 3.5) == 0
      """,
      """
      def error(y_hat, y):
          return y_hat - y
      """,
      hints=["Which one comes first?", "Guess minus truth: positive means the guess was too high.", "`y_hat - y`."],
      inputs=[("y_hat", "a number: the model's guess."), ("y", "a number: the true answer.")],
      returns="a number: `y_hat - y`. Positive means the guess was too high, negative too low.",
      example=("", "error(2025, 1900)", "125"),
      note="**Walkthrough:** one subtraction. The sign carries meaning: `+125` means 125 too high.\n\n**Common mistake:** `y - y_hat` flips the sign. Both conventions exist, so always check which one a formula uses; this course uses guess minus truth."),
    C("fn-d2",
      "**What it's for:** a hidden neuron is a weighted sum followed by ReLU. Write `neuron_relu(x, w, b)` that computes one neuron's output and then applies ReLU.",
      """
      import numpy as np

      def neuron_relu(x, w, b):
          pass
      """,
      """
      import numpy as np
      assert np.isclose(neuron_relu(np.array([50, 2, 0.5]), np.array([0, 0, -100]), 300), 250)
      assert np.isclose(neuron_relu(np.array([50, 2, 6.0]), np.array([0, 0, -100]), 300), 0)
      assert np.isclose(neuron_relu(np.array([50, 2, 3.0]), np.array([20, 100, -50]), 200), 1250)
      """,
      """
      def neuron_relu(x, w, b):
          z = (w * x).sum() + b
          return max(z, 0)
      """,
      hints=["Two steps: the weighted sum plus bias, then ReLU.", "Store the first step in a variable, say `z`.", "ReLU of one number is `max(z, 0)`."],
      inputs=[("x", "a 1-D NumPy array of shape `(d,)`: one example's inputs."),
              ("w", "a 1-D NumPy array of shape `(d,)`: the neuron's weights."),
              ("b", "a number: the bias.")],
      returns="a number: $\\text{ReLU}(w_1 x_1 + \\dots + w_d x_d + b)$, so never negative.",
      example=("x = np.array([50, 2, 0.5])   # 0.5 km from the centre", "neuron_relu(x, np.array([0, 0, -100]), 300)", "250.0"),
      tools=["Python's `max(a, b)` returns the larger of two numbers. Demo: `max(-150, 0)` is `0`."],
      note="**Walkthrough:** `z` is the plain neuron output from the first drill; `max(z, 0)` keeps it if positive and gives 0 otherwise.\n\n**Common mistake:** `max(w * x)` takes the largest *product* instead of applying ReLU to the sum."),
    C("fn-d3",
      "**What it's for:** a layer is several neurons reading the same input, each with its own weights. Write `layer(x, W, b)` that runs every neuron (no ReLU) and returns all their outputs. A loop is fine.",
      """
      import numpy as np

      def layer(x, W, b):
          pass
      """,
      """
      import numpy as np
      W1 = np.array([[20, 100, -50], [0, 0, -100], [10, 0, 0], [0, 50, 0]])
      b1 = np.array([200, 300, -600, -100])
      r = np.asarray(layer(np.array([50, 2, 3.0]), W1, b1))
      assert r.shape == (4,), f'got shape {r.shape}: one output per neuron'
      assert np.allclose(r, [1250, 0, -100, 0])
      assert np.allclose(layer(np.array([1.0]), np.array([[2.0], [3.0]]), np.array([0.0, 1.0])), [2, 4])
      """,
      """
      def layer(x, W, b):
          return np.array([(w * x).sum() + b_k for w, b_k in zip(W, b)])
      """,
      hints=["Row `k` of `W` holds neuron `k`'s weights, and `b[k]` is its bias.", "Loop over neurons with `for w, b_k in zip(W, b):`.", "For each neuron compute `(w * x).sum() + b_k`, collect them in a list and return `np.array(...)` of it."],
      inputs=[("x", "a 1-D NumPy array of shape `(d,)`: one example's inputs."),
              ("W", "a 2-D NumPy array of shape `(k, d)`: row `j` holds neuron `j`'s `d` weights, for `k` neurons."),
              ("b", "a 1-D NumPy array of shape `(k,)`: one bias per neuron.")],
      returns="a 1-D NumPy array of shape `(k,)`: entry `j` is neuron `j`'s output, `(W[j] * x).sum() + b[j]`.",
      example=("x = np.array([50, 2, 3.0])\nW = np.array([[20, 100, -50],\n              [0, 0, -100]])\nb = np.array([200, 300])", "layer(x, W, b)", "np.array([1250., 0.])"),
      tools=["`zip(W, b)` walks through rows of `W` and entries of `b` together. Demo: `list(zip([[1, 2], [3, 4]], [10, 20]))` is `[([1, 2], 10), ([3, 4], 20)]`.",
             "`[expr for item in items]` builds a list in one line; `np.array(that_list)` turns it into an array."],
      note="**Walkthrough:** each pass of the loop is the `neuron` drill on one row of `W`. Four neurons give four numbers.\n\n**Common mistake:** looping over `x` instead of over the rows of `W`. In the Matmul lesson this whole function becomes `W @ x + b`."),
    C("fn-d4",
      "**What it's for:** this is the rent network from the intro, built from your own pieces: a layer, ReLU, then one output neuron. Write `forward(x, W1, b1, w2, b2)` that returns the network's guess for one apartment.",
      """
      import numpy as np

      def forward(x, W1, b1, w2, b2):
          pass
      """,
      """
      import numpy as np
      W1 = np.array([[20, 100, -50], [0, 0, -100], [10, 0, 0], [0, 50, 0]])
      b1 = np.array([200, 300, -600, -100]); w2 = np.array([1, 1, 0.5, -1]); b2 = 0
      assert np.isclose(forward(np.array([50, 2, 3.0]), W1, b1, w2, b2), 1250)
      assert np.isclose(forward(np.array([80, 3, 1.5]), W1, b1, w2, b2), 2225)
      assert np.isclose(forward(np.array([120, 4, 6.0]), W1, b1, w2, b2), 2900)
      """,
      """
      def forward(x, W1, b1, w2, b2):
          h = np.array([(w * x).sum() + b_k for w, b_k in zip(W1, b1)])  # layer 1, shape (4,)
          h = np.maximum(h, 0)                                            # ReLU
          return (w2 * h).sum() + b2                                      # output neuron
      """,
      hints=["Three steps: layer 1, ReLU on every entry, then one neuron on the result.", "Reuse your `layer` code for step 1; the result `h` has shape `(4,)`.", "`h = np.maximum(h, 0)`, then `(w2 * h).sum() + b2`."],
      inputs=[("x", "a 1-D NumPy array of shape `(3,)`: one apartment (area, rooms, km)."),
              ("W1", "a 2-D NumPy array of shape `(4, 3)`: the 4 hidden neurons' weights, one row each."),
              ("b1", "a 1-D NumPy array of shape `(4,)`: the hidden neurons' biases."),
              ("w2", "a 1-D NumPy array of shape `(4,)`: the output neuron's weights, one per hidden neuron."),
              ("b2", "a number: the output neuron's bias.")],
      returns="a number: the network's rent guess for this apartment.",
      example=("x = np.array([50, 2, 3.0])\nW1 = np.array([[20, 100, -50], [0, 0, -100],\n               [10, 0, 0], [0, 50, 0]])\nb1 = np.array([200, 300, -600, -100])\nw2 = np.array([1, 1, 0.5, -1]); b2 = 0", "forward(x, W1, b1, w2, b2)", "1250.0"),
      tools=["`np.maximum(h, 0)` applies ReLU to every entry of `h` at once. Demo: `np.maximum(np.array([1250, -100]), 0)` is `array([1250, 0])`."],
      note="**Walkthrough:** for apartment 0, layer 1 gives `[1250, 0, -100, 0]`. ReLU turns the `-100` into `0`, and the output neuron gives `1·1250 + 1·0 + 0.5·0 − 1·0 + 0 = 1250`.\n\n**Common mistake:** skipping ReLU. Then the `-100` counts as `0.5 × (−100) = −50` and the guess becomes 1200. It happens to be right for this apartment, but without ReLU a stack of layers collapses into a single neuron (stage 7 shows why)."),
    E("fn-p6", "In your own words: what does one neuron compute from its inputs, and what does ReLU do to the result?",
      ["A neuron multiplies each input by its own weight",
       "It adds those products up and adds a bias",
       "ReLU keeps the result if it is positive and replaces it with 0 if it is negative",
       "So a neuron followed by ReLU only passes a signal on when its pattern is present"],
      hints=["Use apartment 0 and the weights (20, 100, −50) as your example."]),
  ],
  "reviewPool": [
    M("fn-r1", "Neuron $w = (20, 100, -50)$, $b = 200$. Apartment 3 is $x = (120, 4, 6)$. What is $\\hat y$?", "2700",
      hints=["$20 \\cdot 120 + 100 \\cdot 4 - 50 \\cdot 6 + 200$."],
      solution="$2400 + 400 - 300 + 200 = 2700$."),
    M("fn-r2", "That neuron guesses 2700 for apartment 3, whose real rent is 2300. What is the error $\\hat y - y$?", "400",
      hints=["Guess minus truth."], solution="$2700 - 2300 = 400$: too high."),
    M("fn-r3", "A network takes 3 inputs, has a layer of 4 neurons, then 1 output neuron that reads the 4 outputs. Counting **weights only** (no biases), how many are there?", "16",
      hints=["Layer 1: each of 4 neurons has 3 weights. Output: 1 neuron with 4 weights."],
      solution="$4 \\cdot 3 + 1 \\cdot 4 = 12 + 4 = 16$ weights."),
    C("fn-r4",
      "Write `relu(z)` that applies ReLU to every entry of an array.",
      """
      import numpy as np

      def relu(z):
          pass
      """,
      """
      import numpy as np
      r = relu(np.array([-2.0, 0.0, 3.5]))
      assert r.shape == (3,), r.shape
      assert np.allclose(r, [0, 0, 3.5])
      assert np.allclose(relu(np.array([[1.0, -1.0], [-5.0, 2.0]])), [[1, 0], [0, 2]])
      """,
      """
      def relu(z):
          return np.maximum(z, 0)
      """,
      hints=["Each entry becomes the larger of itself and 0."],
      inputs=[("z", "a NumPy array of any shape.")],
      returns="a NumPy array of the same shape as `z`: each entry is kept if positive, else replaced by `0`.",
      example=("", "relu(np.array([-150., 250.]))", "np.array([0., 250.])"),
      tools=["`np.maximum(a, 0)` compares every entry of `a` with 0 and keeps the larger one."]),
    C("fn-r5",
      "Write `predict_all(X, w, b)` that runs one neuron on every apartment. A Python loop is fine here; the Vectorising lesson shows how to drop it.",
      """
      import numpy as np

      def predict_all(X, w, b):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5], [120, 4, 6.0], [65, 2, 2.0]])
      r = np.asarray(predict_all(X, np.array([20, 100, -50]), 200))
      assert r.shape == (5,), r.shape
      assert np.allclose(r, [1250, 2025, 975, 2700, 1600])
      """,
      """
      def predict_all(X, w, b):
          return np.array([(w * x).sum() + b for x in X])
      """,
      hints=["`for x in X:` gives you one row (one apartment) at a time.", "Collect the guesses in a list, then turn it into an array."],
      inputs=[("X", "a NumPy array of shape `(N, d)`: `N` apartments (one per row), each with `d` inputs."),
              ("w", "a NumPy array of shape `(d,)`: the neuron's weights."),
              ("b", "a number: the bias.")],
      returns="a NumPy array of shape `(N,)`: the neuron's guess for each apartment, in row order.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5]])", "predict_all(X, np.array([20, 100, -50]), 200)", "np.array([1250., 2025.])"),
      tools=["`for x in X:` loops over the rows of a 2-D array; each `x` has shape `(d,)`.",
             "`np.array(list_of_numbers)` turns a Python list into a 1-D array."]),
    E("fn-r6", "Why does a neuron have a bias $b$ at all? Use the apartments to explain what would go wrong without it.",
      ["The bias is a starting value added no matter what the inputs are",
       "Without it, inputs of all zeros would always give a guess of 0",
       "Rents have a baseline that doesn't come from area, rooms or distance alone",
       "The bias lets the neuron shift its whole guess up or down"],
      hints=["What would the neuron guess for a 0 m², 0-room apartment at the centre?"]),
  ],
  "selfExplanation": {
    "prompt": "Describe the rent network from start to finish: what goes in, what the first layer of 4 neurons does, what ReLU does, and how the final guess is made. Why are its guesses wrong right now?",
    "rubric": [
      "Three numbers per apartment go in (area, rooms, km)",
      "Each of the 4 neurons computes a weighted sum plus bias, so each can pick up a different pattern",
      "ReLU replaces negative results with 0",
      "An output neuron combines the 4 results into one guess",
      "The weights were made up; training finds better ones from the data"
    ]
  }
}
