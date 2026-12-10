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
T("c4-pb-fraction", "prob-basics", s4, "Probability is a fraction of possibilities",
  "Pick one of the 5 apartments at random: rent over 1500 has chance 2/5 = 0.4; under 2 km also 0.4; both only 1/5. Since 0.4 × 0.4 = 0.16 ≠ 0.2, being central and being pricey are linked: not independent.",
  formula="P(A or B) = P(A) + P(B) − P(A and B)")
Q("c4-pb-q-mask", "prob-basics", s4, "What does this print?", ["0.6", "0.4", "0.2", "0.8"], 0,
  "`|` means 'or': apartments 1, 2 and 3 qualify, 3 of 5 = **0.6** = 0.4 + 0.4 − 0.2.",
  code=X + "\n" + Y + "\n((y > 1500) | (X[:, 2] < 2)).mean()", check=(X + "\n" + Y, "((y > 1500) | (X[:, 2] < 2)).mean()"))
T("c4-pb-batch", "prob-basics", s4, "Mini-batches are random draws",
  "`rng.choice(N, size=32, replace=False)` picks 32 different rows, each with the same chance. Shuffling the data and drawing batches like this is why two training runs never follow exactly the same path.")
Q("c4-pb-q-atleast", "prob-basics", s4, "Each batch contains a given apartment with chance 0.2. Chance it appears in at least one of 3 batches?",
  ["0.488", "0.6", "0.008", "0.512"], 0,
  "'At least once' is 'not never': 1 − 0.8³ = 1 − 0.512 = **0.488**. Adding 0.2 three times would overcount.")
T("c4-ex-mean", "prob-expectation", s4, "Expected value is a weighted average",
  "Cheap (1000) with chance 0.3, mid (1600) with 0.5, pricey (2400) with 0.2: expected rent 300 + 800 + 480 = **1580**. For a random one of our 5 apartments it's just the mean, 1600.",
  formula="E[R] = Σ pᵢ rᵢ")
Q("c4-ex-q-var", "prob-expectation", s4, "What does this print?", ["200000.0", "447.2", "1600.0", "40000.0"], 0,
  "Misses from 1600 are −400, 300, −500, 700, −100; their squares average to **200000**. Its square root, about 447, is the standard deviation.",
  code=Y + "\ny.var()", check=(Y, "y.var()"))
T("c4-ex-sqrt", "prob-expectation", s4, "Batch noise shrinks like 1/√k",
  "A batch gradient is an average of k per-example gradients: right on average, but noisy. Its spread is σ/√k, so 4× the batch only halves the noise. That's the speed-versus-noise trade-off of mini-batch training.",
  formula="spread of the mean = σ / √k")
Q("c4-ex-q-best", "prob-expectation", s4, "Best single guess for all 5 rents under squared error?",
  ["1600 (the mean)", "1500 (the median)", "1100 (the minimum)", "1700 (the middle of the range)"], 0,
  "Mean squared error of a constant c is variance + (mean − c)², smallest at c = mean = **1600**. Under absolute error the median would win.")
T("c4-ds-three", "prob-distributions", s4, "Three shapes of chance",
  "Yes/no (pricey?) is **Bernoulli**, a sigmoid output. One of several options (price band) is **categorical**, a softmax output. A wobble around a value (misses of a rent model, about ±85) is **Gaussian**.")
Q("c4-ds-q-68", "prob-distributions", s4, "Roughly what fraction of Gaussian draws land within 1σ of the mean?",
  ["68%", "50%", "95%", "99.7%"], 0,
  "About **68%** within 1σ, 95% within 2σ, 99.7% within 3σ. Our rent model's misses (σ ≈ 85) are mostly within ±85.")
T("c4-ds-init", "prob-distributions", s4, "Random weights, carefully spread",
  "A layer with 500 inputs starts its weights as Gaussian draws with σ = √(2/500) ≈ 0.063 (He initialisation). Each neuron sums 500 random products; the 1/√500 keeps that sum from blowing up, and the 2 makes up for ReLU silencing half the outputs.")
T("c4-by-shrink", "prob-bayes", s4, "Conditioning shrinks the world",
  "100 listings: 40 pricey (30 with balconies), 60 not (15 with balconies). Among the 45 balcony listings, 30 are pricey: P(pricey | balcony) = **0.67**, up from 0.40. Learning something = keep only the matching cases and count again.",
  formula="P(A | B) = P(B | A) P(A) / P(B)")
Q("c4-by-q-scam", "prob-bayes", s4, "1% of listings are scams. A filter flags 90% of scams and 5% of honest ones. A flagged listing is a scam with chance about…",
  ["15%", "90%", "50%", "95%"], 0,
  "Per 10,000: 90 flagged scams versus 495 flagged honest listings. 90 / 585 ≈ **15%**. The rare prior dominates; P(scam | flag) ≠ P(flag | scam).")
T("c4-by-softmax", "prob-bayes", s4, "Softmax is Bayes' normalising step",
  "Bayes multiplies prior by likelihood for each option, then divides by the total. In logs, multiplying becomes adding scores; exponentiating and dividing by the total is exactly softmax.")
T("c4-ml-coin", "prob-mle", s4, "Maximum likelihood: make the data most likely",
  "2 of 5 apartments are pricey. Under a 'pricey with chance p' model, the data's chance is p²(1−p)³: 0.0205 at p = 0.2, **0.0346** at 0.4, 0.0313 at 0.5. The best p is the observed fraction, 0.4.")
Q("c4-ml-q-mse", "prob-mle", s4, "Squared error is the maximum-likelihood loss when the misses are…",
  ["Gaussian", "Bernoulli", "uniform", "categorical"], 0,
  "Gaussian NLL = constant + Σ miss² / 2σ². Minimising it over the weights is least squares. Bernoulli outcomes give cross-entropy instead.")
Q("c4-ml-q-bce", "prob-mle", s4, "What does this print (rounded)?", ["2.303", "0.105", "0.9", "0.1"], 0,
  "The truth was 'no' (t = 0), so the loss is −ln(1 − 0.9) = −ln 0.1 ≈ **2.303**. A confident wrong answer is expensive.",
  code="p, t = 0.9, 0\nround(-(t * np.log(p) + (1 - t) * np.log(1 - p)), 3)",
  check=("p, t = 0.9, 0", "round(-(t * np.log(p) + (1 - t) * np.log(1 - p)), 3)"))
T("c4-ce-loss", "prob-crossentropy", s4, "Cross-entropy: −log of the truth's probability",
  "Scores (1, 2, 0.5) for (cheap, mid, pricey) give softmax ≈ (0.23, 0.63, 0.14). True band mid: loss −ln 0.63 ≈ **0.46**. True band pricey: −ln 0.14 ≈ 1.96. Perfect: 0.")
Q("c4-ce-q-grad", "prob-crossentropy", s4, "Probabilities (0.23, 0.63, 0.14), true band mid. Gradient with respect to the scores?",
  ["(0.23, −0.37, 0.14)", "(0.23, 0.63, 0.14)", "(0, −1, 0)", "(−0.23, 0.37, −0.14)"], 0,
  "p − one-hot = (0.23, 0.63 − 1, 0.14). Raise the true score, lower the others, in proportion to the error. Every classifier's backward pass starts here.")
T("c4-ce-lm", "prob-crossentropy", s4, "Language models use the same loss",
  "Preview of stage 10: a language model scores every word in its vocabulary (about 50,000 options) for the next position, applies softmax, and pays −log of the probability it gave the real next word. Same three lines, a much bigger k.")

names = {"s3": "feed-s3-calculus.json", "s4": "feed-s4-probability.json"}
ids = set()
for st, cards in decks.items():
    for c in cards:
        assert c["id"] not in ids, c["id"]; ids.add(c["id"])
    if cards:
        (FEED / names[st]).write_text(json.dumps({"cards": cards}, indent=2, ensure_ascii=False) + "\n")
        print(f"{names[st]}: {len(cards)} cards ({sum(c['kind'] == 'quiz' for c in cards)} quizzes)")
