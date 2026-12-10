import json, pathlib, numpy as np
X = "X = np.array([[50, 2, 3.0], [80, 3, 1.5], [35, 1, 0.5],\n              [120, 4, 6.0], [65, 2, 2.0]])"
Y = "y = np.array([1200, 1900, 1100, 2300, 1500])"
NET = "W1 = np.array([[20, 100, -50], [0, 0, -100], [10, 0, 0], [0, 50, 0]])\nb1 = np.array([200, 300, -600, -100])"
cards = []
def T(id, topic, stage, title, body, kind="tidbit", code=None, formula=None):
    c = {"id": id, "kind": kind, "topicID": topic, "stageID": stage, "title": title, "body": body}
    if code: c["code"] = code
    if formula: c["formula"] = formula
    cards.append(c)
def Q(id, topic, stage, title, options, answer, explanation, code=None, check=None):
    c = {"id": id, "kind": "quiz", "topicID": topic, "stageID": stage, "title": title}
    if code: c["code"] = code
    c.update(options=options, answer=answer, explanation=explanation)
    if check is not None:   # (setup_code, expression): result must equal options[answer] when evaluated
        ns = {"np": np}; exec(check[0], ns); got = eval(check[1], ns)
        want = eval(options[answer], {"np": np, "array": np.array})
        assert np.allclose(np.asarray(got, float), np.asarray(want, float)) and np.shape(got) == np.shape(want), (id, got, want)
    cards.append(c)

s1, s2 = "s1", "s2"
# ---- lesson 0
T("st-fn-neuron", "py-first-network", s1, "A neuron is a weighted vote",
  "Apartment 0 is 50 m², 2 rooms, 3 km out. A neuron with weights 20, 100, −50 and bias 200 says: 20·50 + 100·2 − 50·3 + 200 = **1250**. Each weight is how much one feature counts; the bias is the starting point.",
  formula="ŷ = w₁x₁ + w₂x₂ + w₃x₃ + b")
Q("st-fn-q-neuron", "py-first-network", s1, "What does this neuron guess?",
  ["1825", "2025", "2125", "1900"], 1,
  "20·80 + 100·3 − 50·1.5 = 1600 + 300 − 75 = 1825, then **+ 200** bias = 2025. Forgetting the bias is the classic slip.",
  code="x = np.array([80, 3, 1.5])\nw = np.array([20, 100, -50])\n(w * x).sum() + 200",
  check=("x = np.array([80, 3, 1.5]); w = np.array([20, 100, -50])", "(w * x).sum() + 200"))
T("st-fn-relu", "py-first-network", s1, "ReLU: negative becomes 0",
  "The \"near the centre\" neuron computes 300 − 100 × km. At 0.5 km it gives 250; at 6 km it gives −300, and ReLU turns that into **0**: the neuron stays silent unless its pattern is present. Without ReLU, stacked layers collapse into one.",
  formula="ReLU(z) = max(0, z)")
Q("st-fn-q-params", "py-first-network", s1, "How many weights and biases in a 3 → 4 → 1 network?",
  ["16", "19", "21", "12"], 2,
  "Layer 1: 4 neurons × (3 weights + 1 bias) = 16. Output: 4 weights + 1 bias = 5. Total **21**. A big language model has billions, built the same way.")
T("st-fn-training", "py-first-network", s1, "Training = finding better weights",
  "Lesson 0's weights were made up, so the guesses are off: 2900 for an apartment that rents for 2300. Training nudges every weight a little to shrink the misses, thousands of times. Stages 1 to 5 build the tools; stage 7 does it for real.")
# ---- arrays
T("st-arr-table", "py-np-arrays", s1, "A table is an array with a shape",
  "5 apartments × 3 features is shape `(5, 3)`: rows first, then columns. The 5 rents alone are `(5,)`. Before you ask what's *in* an array, ask its shape: almost every ML bug is a shape bug.", code=X + "\nX.shape   # (5, 3)")
Q("st-arr-q-row", "py-np-arrays", s1, "What is X[1]?", ["[50, 80, 35, 120, 65]", "[80, 3, 1.5]", "[2, 3, 1, 4, 2]", "80"], 1,
  "One integer index picks a **row**: apartment 1, all three features. Column 1 (all the rooms) would be `X[:, 1]`.", code=X + "\nX[1]")
Q("st-arr-q-col-shape", "py-np-arrays", s1, "Shape of X[:, 0]?", ["(5,)", "(1, 5)", "(5, 1)", "(3,)"], 0,
  "`:` keeps all 5 rows, the integer `0` picks one column and **removes** that axis: `(5,)`, all the areas. A slice `X[:, 0:1]` would keep it: `(5, 1)`.",
  code=X + "\nX[:, 0].shape")
T("st-arr-flatten", "py-np-arrays", s1, "Why networks flatten images",
  "A 28 × 28 digit image is a grid, but lesson 0's kind of network wants one row of numbers. `img.reshape(-1)` lays the 784 pixels out row by row; `-1` means \"work this length out\".", code="img = np.zeros((28, 28))\nimg.reshape(-1).shape   # (784,)")
# ---- indexing
Q("st-ix-q-mask", "py-np-indexing", s1, "Average rent under 2 km?", ["1500.0", "1600.0", "1433.3", "1100.0"], 0,
  "The distances are `[3, 1.5, 0.5, 6, 2]`; `< 2` is True for apartments 1 and 2 only (2 is not < 2). Their rents average (1900 + 1100) / 2 = **1500**.",
  code=X + "\n" + Y + "\ny[X[:, 2] < 2].mean()", check=(X + "\n" + Y, "y[X[:, 2] < 2].mean()"))
T("st-ix-mask-idea", "py-np-indexing", s1, "A mask is a question asked of every row",
  "`X[:, 2] < 2` asks \"under 2 km?\" of all 5 apartments at once: `[False, True, True, False, False]`. Use it as an index on `X` or `y` and only the True rows survive. `.sum()` on it counts them, because True is 1.")
Q("st-ix-q-count", "py-np-indexing", s1, "How many apartments rent for more than 1500?", ["1", "2", "3", "4"], 1,
  "`y > 1500` is `[F, T, F, T, F]`: 1900 and 2300. Summing booleans counts the Trues: **2**. (1500 itself is not > 1500.)",
  code=Y + "\n(y > 1500).sum()", check=(Y, "(y > 1500).sum()"))
T("st-ix-batch", "py-np-indexing", s1, "Training reads data in slices",
  "With a million apartments you train on 32 at a time: `X[i:i+32]`. The stop is not included, so you get exactly 32 rows, and a slice is a view: no copying, however big `X` is.")
# ---- broadcasting
T("st-bc-centre", "py-np-broadcasting", s1, "Centring the apartments in one line",
  "Average area 70, rooms 2.4, km 2.6. `X - X.mean(axis=0)` subtracts those 3 numbers from all 5 rows: `(5, 3) − (3,)` stretches the averages down the rows. Apartment 3 becomes `[50, 1.6, 3.4]`: bigger, roomier, further out than average.")
Q("st-bc-q-bias", "py-np-broadcasting", s1, "Lesson 0's layer adds b1 (4 biases) to a (5, 4) table. Result shape?", ["(5, 4)", "(4, 5)", "(5, 4, 4)", "error"], 0,
  "Line up from the right: `(5, 4)` and `(4,)`. The 4s match; the missing axis stretches over the 5 apartments. Every apartment gets the same 4 biases: **(5, 4)**.")
Q("st-bc-q-trap", "py-np-broadcasting", s1, "Shape of y - y_hat when y is (5,) and y_hat is (5, 1)?", ["(5,)", "(5, 1)", "(5, 5)", "error"], 2,
  "The silent killer: `(5,)` vs `(5, 1)` broadcasts to **(5, 5)**, every rent minus every guess. No error, wrong answer. Always check that both are 1-D.",
  code="y = np.zeros(5); y_hat = np.zeros((5, 1))\n(y - y_hat).shape")
T("st-bc-nn", "py-np-broadcasting", s1, "Nearest neighbour is broadcasting",
  "Guess a new apartment's rent from the most similar known one: `((X - x_new) ** 2).sum(axis=1)` is the distance to every apartment at once, and `.argmin()` picks the closest. A whole prediction method in one line.")
# ---- reductions
Q("st-rd-q-means", "py-np-reductions", s1, "X.mean(axis=0) for the apartments?", ["[70, 2.4, 2.6]", "[1.7, 28.5, 12.3, 43.3, 23.0]", "1600", "[350, 12, 13]"], 0,
  "`axis=0` is the apartment axis, so it **disappears**: one average per feature, area 70, rooms 2.4, km 2.6. `axis=1` would average each apartment's mixed-up features.",
  code=X + "\nX.mean(axis=0)", check=(X, "X.mean(axis=0)"))
T("st-rd-rule", "py-np-reductions", s1, "The axis you name is the one that disappears",
  "`(5, 3).sum(axis=0)` → `(3,)`: a total per feature. `(5, 3).sum(axis=1)` → `(5,)`: a total per apartment. Say \"collapse axis k\" out loud and you'll never mix them up.")
Q("st-rd-q-argmin", "py-np-reductions", s1, "What does y.argmin() return?", ["1100", "2", "0", "1"], 1,
  "`argmin` gives the **position** of the smallest value, not the value: apartment **2** rents for 1100. `y.min()` would give 1100.",
  code=Y + "\ny.argmin()", check=(Y, "y.argmin()"))
Q("st-rd-q-mae", "py-np-reductions", s1, "Lesson 0's neuron guesses [1250, 2025, 975, 2700, 1600]. Mean absolute error?", ["90", "160", "400", "800"], 1,
  "Errors `[50, 125, −125, 400, 100]`; their sizes average 800 / 5 = **160**. Without `abs` they'd partly cancel to 90, hiding how wrong it is.",
  code=Y + "\ny_hat = np.array([1250, 2025, 975, 2700, 1600])\nnp.abs(y_hat - y).mean()", check=(Y + "\ny_hat = np.array([1250, 2025, 975, 2700, 1600])", "np.abs(y_hat - y).mean()"))
# ---- vectorize
T("st-vz-loop", "py-np-vectorize", s1, "From loop to one line",
  "Lesson 0 predicted rents with a `for` loop over apartments. The formula is ŷᵢ = Σⱼ wⱼXᵢⱼ + b: give `i` and `j` their own axes and turn Σⱼ into `.sum(axis=1)`: `(X * w).sum(axis=1) + b`. Same numbers, often 100× faster.")
Q("st-vz-q-where", "py-np-vectorize", s1, "10% off for apartments over 5 km. New rents?", ["[1200, 1900, 1100, 2070, 1500]", "[1080, 1710, 990, 2070, 1350]", "[1200, 1900, 1100, 2300, 1500]", "[2070]"], 0,
  "`np.where(cond, a, b)` is an if/else for every entry: only apartment 3 is over 5 km, so only its 2300 becomes **2070**.",
  code=X + "\n" + Y + "\nnp.where(X[:, 2] > 5, y * 0.9, y)", check=(X + "\n" + Y, "np.where(X[:, 2] > 5, y * 0.9, y)"))
Q("st-vz-q-mse", "py-np-vectorize", s1, "Which line computes mean squared error?", ["((y_hat - y) ** 2).mean()", "(y_hat - y).mean() ** 2", "((y_hat - y).mean()) ** 0.5", "(y_hat ** 2 - y ** 2).mean()"], 0,
  "Square each miss, **then** average. Averaging first lets +50 and −50 cancel to a perfect-looking 0.")
# ---- axes
Q("st-ax-q-addrow", "py-np-axes", s1, "Add apartment [70, 3, 2.0] to X (5, 3). Which works?", ["np.concatenate([X, x[None, :]])", "np.concatenate([X, x])", "np.stack([X, x])", "X + x"], 0,
  "Concatenate needs the same number of axes: `x[None, :]` makes the new apartment `(1, 3)`, and joining on axis 0 gives `(6, 3)`. `X + x` would add it to every row instead.")
T("st-ax-bias-trick", "py-np-axes", s1, "The bias trick",
  "Glue a column of 1s onto `X` and the bias becomes just another weight: `[50, 2, 3, 1] · [20, 100, −50, 200] = 1250`. Least squares uses exactly this to fit a bias.", code="X1 = np.concatenate([X, np.ones((len(X), 1))], axis=1)   # (5, 4)")
Q("st-ax-q-stack", "py-np-axes", s1, "Shape of np.stack(images) for 32 images of (28, 28)?", ["(32, 28, 28)", "(896, 28)", "(28, 28, 32)", "(32, 784)"], 0,
  "`stack` adds a **new** axis that counts the images: `(32, 28, 28)`. `concatenate` would glue them into one tall `(896, 28)` image.")
# ---- einsum / matmul
T("st-es-layer", "py-np-einsum", s1, "A whole layer is one @",
  "`X @ W1.T + b1`: `(5, 3) @ (3, 4)` dots every apartment with every neuron (the 3 features are summed away), giving `(5, 4)`. Add biases, ReLU, then `H @ w2 + b2` and you have lesson 0's network in two lines.", code="H = np.maximum(X @ W1.T + b1, 0)   # (5, 4)\ny_hat = H @ w2 + b2              # (5,)")
Q("st-es-q-shape", "py-np-einsum", s1, "(5, 3) @ (4, 3) gives…", ["(5, 4)", "(5, 3)", "(4, 5)", "error"], 3,
  "The inner lengths must match: 3 vs **4**, so it's an **error**. That's why lesson 0 writes `X @ W1.T`: `(5, 3) @ (3, 4)`.")
Q("st-es-q-h1", "py-np-einsum", s1, "What is H[1] (apartment 1's hidden layer)?", ["[2025, 150, 200, 50]", "[2025, 0, 200, 50]", "[1250, 0, 0, 0]", "[1825, -150, 800, 150]"], 0,
  "Apartment 1 is `[80, 3, 1.5]`: neuron 0 gives 1600 + 300 − 75 + 200 = 2025; neuron 1: 300 − 150 = 150; neuron 2: 800 − 600 = 200; neuron 3: 150 − 100 = 50. All positive, so ReLU keeps them: **[2025, 150, 200, 50]**.",
  code=X + "\n" + NET + "\nH = np.maximum(X @ W1.T + b1, 0)\nH[1]", check=(X + "\n" + NET, "np.maximum(X @ W1.T + b1, 0)[1]"))
Q("st-es-q-letters", "py-np-einsum", s1, "In np.einsum('ij,kj->ik', X, W1), which letter is summed?", ["i", "j", "k", "none"], 1,
  "`j` appears in both inputs but not after `->`, so it's multiplied and summed: the **features**. The result is `X @ W1.T`.")
# ---- stability
T("st-st-softmax", "py-np-stability", s1, "Softmax turns scores into shares",
  "Scores `[2, 1, 0]` for cheap / mid / pricey. Exponentiate: `[7.39, 2.72, 1]`; divide by the total 11.11: `[0.665, 0.245, 0.090]`. Positive, adding to 1, biggest score biggest share.", formula="softmax(z)ᵢ = eᶻⁱ / Σⱼ eᶻʲ")
Q("st-st-q-nan", "py-np-stability", s1, "What does the naive softmax give here?", ["[0.09, 0.245, 0.665]", "[nan, nan, nan]", "[0, 0, 1]", "an exception"], 1,
  "e¹⁰⁰⁰ overflows to inf, and inf / inf is **nan** (NumPy only warns). Subtract the max first, `z - z.max()`, and you get [0.09, 0.245, 0.665].",
  code="z = np.array([1000., 1001., 1002.])\nnp.exp(z) / np.exp(z).sum()")
Q("st-st-q-ce", "py-np-stability", s1, "The model gives the true band probability 0.5. Cross-entropy for that apartment?", ["0.5", "0.693", "−0.693", "2"], 1,
  "Cross-entropy is −log(probability of the truth): −log 0.5 ≈ **0.693**. At 1.0 it's 0; at 0.01 it's 4.6: confidently wrong is punished hard.")
# ---- vectors
T("st-v-arrow", "la-vectors", s2, "Two apartments, two arrows",
  "With area (tens of m²) and rooms, apartment 0 is the arrow (5, 2) and apartment 1 is (8, 3). Their cosine similarity is 0.999: nearly the same direction, the same kind of apartment, just different sizes.", formula="cos θ = u·v / (|u| |v|)")
Q("st-v-q-dot", "la-vectors", s2, "(5, 2) · (8, 3) = ?", ["46", "13", "(40, 6)", "34"], 0,
  "Multiply matching entries and add: 5·8 + 2·3 = **46**. `(40, 6)` is the list of products before adding (`u * v`).",
  code="np.array([5, 2]) @ np.array([8, 3])", check=("", "np.array([5, 2]) @ np.array([8, 3])"))
T("st-v-neuron", "la-vectors", s2, "What a neuron is looking for",
  "w · x is largest when x points the same way as w. So a neuron's weights are the pattern it responds to: weights (20, 100, −50) fire for big, roomy, central apartments, and stay quiet for small far-out ones.")
Q("st-v-q-similar", "la-vectors", s2, "Most similar to (10, 4) by cosine: (5, 2), (8, 3) or (12, 4)?", ["(5, 2)", "(8, 3)", "(12, 4)", "all equal"], 0,
  "(10, 4) is exactly 2 × (5, 2): same direction, cosine **1**. Ranking by the raw dot product would pick the longest arrow, (12, 4), instead.")
# ---- matmul (maps)
T("st-mm-columns", "la-matmul", s2, "The columns are where the axes land",
  "A = [[2, 1], [0, 1]] sends (1, 0) to its first column (2, 0) and (0, 1) to its second (1, 1). Every other arrow follows the same recipe: (3, 2) ↦ 3·(2, 0) + 2·(1, 1) = (8, 2).")
Q("st-mm-q-order", "la-matmul", s2, "\"Stretch S, then rotate R\" is which matrix?", ["R @ S", "S @ R", "R + S", "either, same thing"], 0,
  "The rightmost matrix acts first: (R @ S) x = R(S x). Order matters: stretch-then-rotate and rotate-then-stretch send (1, 0) to different places.")
T("st-mm-collapse", "la-matmul", s2, "Why networks need ReLU",
  "Two layers without ReLU, W₂(W₁x), are just one matrix W₂W₁. Stack a hundred and it's still one matrix: no extra power. The small kink of ReLU between layers is what makes depth worth anything.")
# ---- systems
T("st-sy-weights", "la-systems", s2, "Solving for the weights",
  "50 m² + 2 rooms rents for 1200; 80 m² + 3 rooms for 1900. Two equations, two unknown weights. Elimination gives 100 per room and 20 per m²: the neuron from lesson 0, recovered from data.", code="np.linalg.solve([[50, 2], [80, 3]], [1200, 1900])   # [ 20. 100.]")
Q("st-sy-q-det", "la-systems", s2, "Apartment 2 is apartment 1 doubled: [[50, 2], [100, 4]]. Unique weights?", ["Yes", "No: ad − bc = 0", "Only if rents are doubled too", "Yes, w = (20, 100)"], 1,
  "50·4 − 2·100 = **0**: the second equation adds no information, so there are no unique weights. That's a singular matrix.")
Q("st-sy-q-inv", "la-systems", s2, "Why use np.linalg.solve(A, b) instead of inv(A) @ b?", ["solve is faster and more accurate", "inv is wrong for 2×2", "solve works without A", "They differ only in style"], 0,
  "`solve` eliminates directly on b; building the full inverse does extra work and adds rounding error. Same answer in exact maths, worse in floating point.")
# ---- rank
T("st-rk-ft2", "la-rank", s2, "Square feet adds nothing",
  "Add area in ft² next to area in m² and the table looks bigger, but the rank stays the same: one column is 10.764 × the other. Any weight split between them gives identical predictions, so there's no single best answer.")
Q("st-rk-q-null", "la-rank", s2, "With columns [m², ft², rooms], which weight change leaves every prediction unchanged?", ["(10.764, −1, 0)", "(1, 1, 1)", "(0, 0, 1)", "(1, 10.764, 0)"], 0,
  "+10.764 per m² and −1 per ft² cancel exactly, since ft² = 10.764 × m². That direction is the **null space**: Xn = 0.")
Q("st-rk-q-rank", "la-rank", s2, "Rank of [[1, 2, 1], [2, 4, 2], [1, 2, 1]]?", ["1", "2", "3", "0"], 0,
  "Every row is a multiple of (1, 2, 1): one independent direction, rank **1**.",
  code="np.linalg.matrix_rank(np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]))", check=("", "np.linalg.matrix_rank(np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]))"))
# ---- determinant
T("st-dt-area", "la-determinant", s2, "The determinant is an area factor",
  "[[3, 1], [0, 2]] turns the unit square into a parallelogram of base 3 and height 2: area 6, so det = 6. Columns pointing the same way squash it flat: det 0, information lost.", formula="det [[a, b], [c, d]] = ad − bc")
Q("st-dt-q-area", "la-determinant", s2, "A map with det −2 turns a shape of area 5 into area…", ["10", "−10", "2.5", "3"], 0,
  "Size scales by |det| = 2, so **10**. The minus sign only means the shape is mirrored.")
Q("st-dt-q-tri", "la-determinant", s2, "det of [[2, 1, 1], [0, 1, 1], [0, 0, 2]]?", ["4", "5", "8", "2"], 0,
  "Triangular: multiply the diagonal, 2 · 1 · 2 = **4**. That's why elimination is how computers find determinants.",
  code="np.linalg.det(np.array([[2, 1, 1], [0, 1, 1], [0, 0, 2]]))", check=("", "np.linalg.det(np.array([[2., 1, 1], [0, 1, 1], [0, 0, 2]]))"))
# ---- least squares
T("st-ls-answer", "la-leastsquares", s2, "Lesson 0's question, answered",
  "What should a 70 m², 3-room, 2 km apartment cost? Least squares on the 5 apartments (plus a bias) gives about 16.6 per m², 77 per room, −78 per km, bias 456, so about **1693**. Learned weights, not made-up ones.")
Q("st-ls-q-mean", "la-leastsquares", s2, "Best constant guess for rents [1200, 1900, 1100, 2300, 1500] (least squares)?", ["1600", "1500", "1100", "2300"], 0,
  "Fitting y = c by least squares always gives the **mean**: 8000 / 5 = 1600. Minimising squared error leads back to the average.",
  code=Y + "\nnp.linalg.lstsq(np.ones((5, 1)), y, rcond=None)[0][0]", check=(Y, "np.linalg.lstsq(np.ones((5, 1)), y, rcond=None)[0][0]"))
T("st-ls-shadow", "la-leastsquares", s2, "The best fit is a shadow",
  "All possible predictions Ax form a flat sheet; the real rents b stick out of it. The best fit is b's shadow on the sheet, so the leftover miss stands at right angles to every column of A. Write that down and you get AᵀAx = Aᵀb.")
Q("st-ls-q-design", "la-leastsquares", s2, "Fitting rent = c + m·area: what goes in each row of A?", ["[1, area]", "[area]", "[area, rent]", "[1, rent]"], 0,
  "One column per unknown: a 1 for the intercept c and the area for the slope m. Leave out the 1s and the line is forced through the origin.")
# ---- eigen
T("st-eg-power", "la-eigen", s2, "Repeat a matrix and one direction wins",
  "A = [[2, 1], [1, 2]] stretches (1, 1) by 3 and leaves (1, −1) alone. Apply it 10 times to (1, 0) and you get (29525, 29524): huge, and almost exactly along (1, 1). That's why deep stacks explode or vanish.")
Q("st-eg-q-check", "la-eigen", s2, "Is (1, 1) an eigenvector of [[2, 1], [1, 2]]?", ["Yes, λ = 3", "Yes, λ = 2", "No", "Yes, λ = 1"], 0,
  "A(1, 1) = (3, 3) = **3**·(1, 1): same direction, stretched by 3.",
  code="np.array([[2, 1], [1, 2]]) @ np.array([1, 1])")
Q("st-eg-q-tracedet", "la-eigen", s2, "Eigenvalues sum to the trace and multiply to the determinant. For [[2, 1], [1, 2]]: trace 4, det 3. Eigenvalues?", ["3 and 1", "2 and 2", "4 and 3", "−3 and −1"], 0,
  "Two numbers adding to 4 and multiplying to 3: **3 and 1**.")
# ---- svd
T("st-sv-pieces", "la-svd", s2, "Any matrix is a sum of simple pieces",
  "The tiny image [[1, 2, 1], [2, 4, 2], [1, 2, 1]] is one column times one row: store 6 numbers instead of 9. The SVD writes *any* matrix as such pieces, most important first; keep a few and you've compressed it.", formula="A = σ₁u₁v₁ᵀ + σ₂u₂v₂ᵀ + …")
Q("st-sv-q-sv", "la-svd", s2, "Singular values of [[-3, 0], [0, 2]]?", ["[3, 2]", "[-3, 2]", "[2, -3]", "[9, 4]"], 0,
  "Singular values are never negative (the sign goes into U) and come largest first: **[3, 2]**.",
  code="np.linalg.svd(np.array([[-3., 0], [0, 2]]), compute_uv=False)", check=("", "np.linalg.svd(np.array([[-3., 0], [0, 2]]), compute_uv=False)"))
Q("st-sv-q-err", "la-svd", s2, "Singular values (5, 4, 2, 1). Squared error of the best rank-2 copy?", ["5", "41", "1", "3"], 0,
  "Add the squares of what you drop: 2² + 1² = **5**. You know the cost before you compress.")
# ---- pca
T("st-pc-size", "la-pca", s2, "PCA finds \"size\"",
  "Area and rooms rise together: centred, the apartments lie near one line through (2, 1). Describe each by its position on that line and one number does the work of two. That line is the first principal component.")
Q("st-pc-q-ratio", "la-pca", s2, "Singular values of the centred data are (3, 1). Share of spread on PC1?", ["0.9", "0.75", "0.5", "3"], 0,
  "Use squares: 3² / (3² + 1²) = 9 / 10 = **0.9**. Forgetting to square gives 0.75.")
T("st-pc-plot", "la-pca", s2, "Seeing 784-D data in 2-D",
  "Centre the digit images, take the SVD, and project onto the first two rows of Vᵀ: `Xc @ Vt[:2].T`. Each image becomes a dot on a page, and similar digits land near each other.", code="Xc = X - X.mean(axis=0)\nU, s, Vt = np.linalg.svd(Xc, full_matrices=False)\nZ = Xc @ Vt[:2].T   # (N, 2)")

out = pathlib.Path.home() / "Projects/mobile/LearnNN/LearnNN/Content/Feed/feed-story.json"
ids = [c["id"] for c in cards]; assert len(ids) == len(set(ids))
for c in cards:
    if c["kind"] == "quiz": assert 0 <= c["answer"] < len(c["options"])
out.write_text(json.dumps({"cards": cards}, indent=2, ensure_ascii=False) + "\n")
print(len(cards), "cards,", sum(c["kind"] == "quiz" for c in cards), "quizzes")
