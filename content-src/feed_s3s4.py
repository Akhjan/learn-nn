"""Feed cards for stages 3 (calculus) and 4 (probability), in the running-example style.

Writes LearnNN/Content/Feed/feed-s3-calculus.json and feed-s4-probability.json. Every quiz with
`check=` runs its code and asserts the marked option is the right answer.
Run: .venv/bin/python feed_s3s4.py
"""
import json, pathlib, numpy as np

FEED = pathlib.Path(__file__).resolve().parent.parent / "LearnNN/Content/Feed"
A5 = "area = np.array([50, 80, 35, 120, 65.])\nrent = np.array([1200, 1900, 1100, 2300, 1500.])"
X = "X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5],\n              [120, 4, 6.0], [65, 2, 2.0]])"
Y = "y = np.array([1200, 1900, 1100, 2300, 1500.])"
decks = {"s3": [], "s4": []}


def T(id, topic, stage, title, body, code=None, formula=None):
    c = {"id": id, "kind": "tidbit", "topicID": topic, "stageID": stage, "title": title, "body": body}
    if code: c["code"] = code
    if formula: c["formula"] = formula
    decks[stage].append(c)


def Q(id, topic, stage, title, options, answer, explanation, code=None, check=None):
    c = {"id": id, "kind": "quiz", "topicID": topic, "stageID": stage, "title": title}
    if code: c["code"] = code
    c.update(options=options, answer=answer, explanation=explanation)
    if check is not None:   # (setup, expression): result must equal options[answer]
        ns = {"np": np}; exec(check[0], ns); got = eval(check[1], ns)
        want = eval(options[answer], {"np": np, "array": np.array})
        assert np.allclose(np.asarray(got, float), np.asarray(want, float)) and np.shape(got) == np.shape(want), (id, got, want)
    decks[stage].append(c)


s3, s4 = "s3", "s4"
# ---------------- stage 3: calculus
T("c3-der-nudge", "calc-derivatives", s3, "A derivative is a nudge test",
  "Model: rent = w × area. At w = 20, apartment 0 (50 m², 1200) is guessed at 1000, squared error 40000. Nudge w to 20.01: error 39800.25. Change −199.75 over a nudge of 0.01 is about **−20000**: raise w, the error falls fast.",
  formula="f′(x) ≈ (f(x+h) − f(x)) / h")
Q("c3-der-q-central", "calc-derivatives", s3, "What does this print?",
  ["6.0", "6.1", "9.0", "3.0"], 0,
  "Nudging both ways, (3.1² − 2.9²) / 0.2 = (9.61 − 8.41) / 0.2 = **6.0**: exact for a parabola. The one-sided version gives 6.1.",
  code="f = lambda x: x ** 2\nh = 0.1\nround((f(3 + h) - f(3 - h)) / (2 * h), 6)",
  check=("f = lambda x: x ** 2; h = 0.1", "round((f(3 + h) - f(3 - h)) / (2 * h), 6)"))
T("c3-der-sign", "calc-derivatives", s3, "Sign says which way, size says how much",
  "If the error's slope at the current weight is negative, raising the weight lowers the error; positive, lower it. A big slope means the error is very sensitive there. At the best weight the slope is 0: the bottom of the valley.")
Q("c3-der-q-step", "calc-derivatives", s3, "Slope −19600, learning rate 0.0001, w = 20. New w?",
  ["21.96", "18.04", "19.998", "-1940"], 0,
  "w − lr × slope = 20 − 0.0001 × (−19600) = 20 + 1.96 = **21.96**. Subtracting the slope always walks downhill.")
T("c3-rul-power", "calc-rules", s3, "Power rule: bring it down, lower it by one",
  "The slope of x² is 2x, of x³ is 3x². Apartment 0's error (50w − 1200)² expands to 2500w² − 120000w + …, slope 5000w − 120000, which is **−20000** at w = 20. The nudge test agrees.",
  formula="d/dx xⁿ = n xⁿ⁻¹")
Q("c3-rul-q-relu", "calc-rules", s3, "What does this print?",
  ["[0, 1, 1]", "[0, 0.5, 3]", "[1, 1, 1]", "[0, 0, 1]"], 0,
  "ReLU's slope is 1 where z > 0 and 0 elsewhere: **[0, 1, 1]**. The output would be [0, 0.5, 3].",
  code="z = np.array([-2., 0.5, 3.])\n(z > 0).astype(float)", check=("z = np.array([-2., 0.5, 3.])", "(z > 0).astype(float)"))
T("c3-rul-sigmoid", "calc-rules", s3, "Sigmoid's slope is never more than 0.25",
  "σ′(z) = σ(z)(1 − σ(z)), at most 0.5 × 0.5 = 0.25 at z = 0, and nearly 0 for big |z|. Stack ten sigmoid layers and the slope passed back can shrink by 0.25¹⁰, about one in a million. That's why hidden layers use ReLU.",
  formula="σ′(z) = σ(z)(1 − σ(z))")
T("c3-chn-multiply", "calc-chain", s3, "Chain rule: multiply the local slopes",
  "weight → guess (×50) → miss (×1) → error (×2·miss = ×−400). Total: 50 × 1 × (−400) = **−20000**. Each step only needs its own slope; the chain multiplies them. That's all backpropagation is.",
  formula="dL/dw = dL/dm · dm/dg · dg/dw")
Q("c3-chn-q-chain", "calc-chain", s3, "Slope of (3x + 1)² at x = 1?",
  ["24", "16", "8", "6"], 0,
  "Outer slope 2u at u = 4 is 8; inner slope 3. Multiply: **24**. Forgetting the inner 3 gives 8.")
T("c3-chn-paths", "calc-chain", s3, "Two paths? Add them",
  "If a number feeds two places, a nudge to it travels both ways, so their slopes add. In a network each input feeds every first-layer neuron, and its gradient is the sum over all of them.")
T("c3-grd-vector", "calc-gradients", s3, "The gradient: one slope per weight",
  "Apartment 0 with weights (20, 100, −50), bias 200 is guessed at 1250, a miss of +50. Each weight's slope is 2 × miss × its input: **(5000, 200, 300)**. The area weight moves fastest because area is the biggest input.",
  formula="∇_w L = 2 · miss · x")
Q("c3-grd-q-shape", "calc-gradients", s3, "Shape of the gradient?",
  ["(3,)", "(5,)", "(5, 3)", "()"], 0,
  "`X.T @ m` is (3, 5) @ (5,) → **(3,)**: one slope per weight, the same shape as w. Every gradient has the shape of what it's for.",
  code=X + "\nm = np.ones(5)\n(2 * X.T @ m / 5).shape", check=(X + "\nm = np.ones(5)", "(2 * X.T @ m / 5).shape"))
T("c3-grd-scale", "calc-gradients", s3, "Why features get standardised",
  "Areas are in the tens, rooms in single digits, so the area weight's slope is about 30 times the rooms weight's. One learning rate can't suit both. Subtracting each column's mean and dividing by its spread puts every feature on the same scale.")
T("c3-jac-layer", "calc-jacobians", s3, "A layer's backward pass is three lines",
  "For z = Wx + b with upstream slope g: dx = Wᵀg, dW = g xᵀ, db = g. The grid of slopes of a layer is just W, so you never build it: you multiply by Wᵀ.",
  code="dx = W1.T @ g          # (3,)\ndW = np.outer(g, x)    # (4, 3)\ndb = g                 # (4,)")
Q("c3-jac-q-outer", "calc-jacobians", s3, "What does this print?",
  ["[[6, 8], [-3, -4]]", "[[6, -3], [8, -4]]", "2", "[3, 4]"], 0,
  "dW[i, j] = g[i] × x[j]: row 0 is 2 × (3, 4), row 1 is −1 × (3, 4). Same shape as W, as every weight gradient must be.",
  code="g = np.array([2., -1.]); x = np.array([3., 4.])\nnp.outer(g, x)",
  check=("g = np.array([2., -1.]); x = np.array([3., 4.])", "np.outer(g, x)"))
T("c3-bp-train", "calc-backprop", s3, "Lesson 0's network, trained",
  "Its made-up weights give a mean squared error of 106875 (typical miss about 327). 2000 backprop steps with learning rate 0.000001 bring it to about 11500 (typical miss about 107). Triple the learning rate and the loss explodes past 2 million.")
Q("c3-bp-q-db2", "calc-backprop", s3, "Misses (50, 325, 125, 600, 225), loss = mean squared miss. Slope for the output bias?",
  ["530", "1325", "265", "106875"], 0,
  "Each guess's slope is 2 × miss / 5: (20, 130, 50, 240, 90). The bias adds to every guess, so its slope is their sum, **530**.")
T("c3-bp-dead", "calc-backprop", s3, "Dead neurons",
  "If a ReLU neuron's input is negative for every training example, the ReLU mask zeroes its slope everywhere and its weights never move again. Careful initialisation and learning rates (stage 8) keep that rare.")
T("c3-ad-value", "calc-autodiff", s3, "Numbers that remember where they came from",
  "In an autograd engine, `w * 50` returns a value that remembers its parents and how to pass slopes back. `loss.backward()` visits everything in reverse, applying each local rule. You write only the forward pass.",
  code="w = Value(20.0)\nL = (w * 50 - 1200) ** 2\nL.backward()\nw.grad   # -20000.0")
Q("c3-ad-q-twice", "calc-autodiff", s3, "b = a * a with a = 3. After b.backward(), a.grad is…",
  ["6", "3", "9", "1"], 0,
  "Both parents of the product are a, and each receives 3 × 1. With `+=` they add to **6** = 2a. With `=` you'd wrongly get 3, which is why engines accumulate.")

# ---------------- stage 4: probability (filled in below)
exec(open(pathlib.Path(__file__).with_name("feed_s4_cards.py")).read()) if pathlib.Path(__file__).with_name("feed_s4_cards.py").exists() else None

names = {"s3": "feed-s3-calculus.json", "s4": "feed-s4-probability.json"}
ids = set()
for st, cards in decks.items():
    for c in cards:
        assert c["id"] not in ids, c["id"]; ids.add(c["id"])
    if cards:
        (FEED / names[st]).write_text(json.dumps({"cards": cards}, indent=2, ensure_ascii=False) + "\n")
        print(f"{names[st]}: {len(cards)} cards ({sum(c['kind'] == 'quiz' for c in cards)} quizzes)")
