FILE = "lesson-np-axes"
LESSON = {
  "topicID": "py-np-axes",
  "masteryStreak": 8,
  "resources": [
    R("Python for Data Analysis, appendix A.2: Reshaping, concatenating and splitting arrays",
      "https://wesmckinney.com/book/advanced-numpy.html", "read"),
    R("Python for Data Analysis, ch. 4.1: Transposing arrays and swapping axes",
      "https://wesmckinney.com/book/numpy-basics.html", "read"),
    R("Tensor Puzzles (Sasha Rush)", "https://github.com/srush/Tensor-Puzzles", "practice"),
    R("MIT 15.773 Hands-on Deep Learning (Ramakrishnan): tensors in Keras", "https://ocw.mit.edu/courses/15-773-hands-on-deep-learning-spring-2024/", "watch",
      "Go deeper: how batches of images flow through a real model."),
  ],
  "intro": r"""### Why you need this

Data rarely arrives in the exact layout a model wants. A new apartment needs adding to the table; a new feature (say, has a balcony: 1 or 0) needs adding as a column; 32 separate digit images need packing into one batch; an image library stores colour last when your model wants it first. Each of these is a small move of axes, and getting one wrong scrambles the data silently. This lesson gives you the five tools and the two facts that keep them safe.

### The idea, with small numbers

Start from two apartments, `X` of shape `(2, 3)`, and one more, `x6 = [70, 3, 2.0]`:

- **Concatenate** joins along an axis that already exists. Adding `x6` as a row: shapes `(2, 3)` and `(1, 3)` become `(3, 3)`. Lengths add up along the join axis; every other axis must match.
- **Stack** joins along a **new** axis. Three images of shape `(4, 4)` stacked become one batch `(3, 4, 4)`.
- **Transpose** reorders axes without changing any number. A `(4, 4, 3)` colour image (height, width, colour) transposed to colour-first is `(3, 4, 4)`.
- **Reshape** regroups the same numbers in reading order. A `(4, 4)` image as `(2, 2, 4)` is "top half, bottom half", each 2 rows of 4.

### Naming it

| Tool | Say it as | What it does | Shape example |
|---|---|---|---|
| `np.concatenate([a, b], axis=k)` | "concatenate along k" | joins along an **existing** axis | `(2, 3)` + `(1, 3)` on axis 0 → `(3, 3)` |
| `np.stack([a, b, ...], axis=k)` | "stack" | joins along a **new** axis | three `(4, 4)` → `(3, 4, 4)` |
| `a.transpose(p)` | "transpose by p" | new axis `k` is old axis `p[k]` | `(4, 4, 3).transpose(2, 0, 1)` → `(3, 4, 4)` |
| `np.swapaxes(a, i, j)` | "swap axes i and j" | swaps two axes | `(2, 5, 3)`, swap 0 and 2 → `(3, 5, 2)` |
| `a.reshape(...)` | "reshape" | same numbers, new grouping, in **reading order** | `(4, 4)` → `(2, 2, 4)` |

### In NumPy

```python
X3 = np.concatenate([X, x6[None, :]], axis=0)   # (2, 3) + (1, 3) -> (3, 3)
batch = np.stack([img0, img1, img2])            # three (4, 4) -> (3, 4, 4)
chw = img_hwc.transpose(2, 0, 1)                # (4, 4, 3) -> (3, 4, 4)
halves = batch.reshape(3, 2, 2, 4)              # each image split into top/bottom halves
```

Two facts prevent most bugs:

1. **`transpose(p)` puts old axis `p[k]` at position `k`.** For shape `(2, 3, 4)`, `transpose(2, 0, 1)` gives `(4, 2, 3)`.
2. **`reshape` never moves data, it only regroups it in reading order.** Splitting an axis into neighbouring pieces is safe. To bring a group axis to the front you must **transpose** after reshaping; reshaping straight to the final shape gives the right shape with scrambled contents.

### Where this shows up in a neural network

Batches are built with `stack`; image models want colour first; and in stage 9 the attention layers split each token's numbers into groups ("heads") with exactly the reshape-then-transpose move from the worked example.""",
  "workedExample": {
    "title": "Grouping image halves together",
    "problem": "`batch` has shape `(B, H, W) = (2, 4, 4)`: 2 tiny images. You want all **top halves** together and all **bottom halves** together: shape `(2, B, 2, 4)` = (half, image, row within half, column).",
    "steps": [
      "Split the height axis into (half, row within half): `batch.reshape(2, 2, 2, 4)`, i.e. `(B, half, row, W)`. This is safe: rows 0-1 and rows 2-3 are neighbours in reading order, so half 0 gets rows 0-1.",
      "Now the shape is `(image, half, row, W)`, but we want `half` first.",
      "Transpose with `(1, 0, 2, 3)`: new axis 0 is old axis 1 (half), new axis 1 is old axis 0 (image). Result `(2, 2, 2, 4)`, and `out[0]` holds both top halves.",
      "Writing `batch.reshape(2, 2, 2, 4)` and calling the first axis `half` would be wrong: it reads image 0 as \"half 0\". Same shape, scrambled meaning. Reshape regroups; only transpose moves an axis."
    ]
  },
  "fadedExample": {
    "title": "Building a batch",
    "problem": "You have a list of 32 digit images, each of shape `(28, 28)` (the size of the classic MNIST handwritten digits). Lesson 0's kind of network wants each image as one row of numbers: one array of shape `(N, 784)`.",
    "steps": [
      blank("`batch = np.stack(images)` adds a new leading axis. Its shape is:", "(32,28,28)", ["(32, 28, 28)"]),
      blank("`np.concatenate(images)` instead joins along axis 0 without a new axis. Its shape is:", "(896,28)", ["(896, 28)"]),
      step("`stack` is what we want. Now flatten each image while keeping the batch axis."),
      blank("`batch.reshape(32, -1)` lets NumPy infer the `-1`. The result's shape is:", "(32,784)", ["(32, 784)"]),
      step("The `-1` is safe because each image's 784 pixels are contiguous in row-major order."),
    ]
  },
  "practice": [
    M("ax-p1", "`a` has shape `(2, 3, 4)`. What is the shape of `a.transpose(1, 2, 0)`?", "(3,4,2)", accepted=["(3, 4, 2)"],
      hints=["New axis $k$ is old axis `p[k]`."], solution="Old axes 1, 2, 0 have lengths 3, 4, 2: `(3, 4, 2)`."),
    M("ax-p2", "What is the shape of `np.concatenate([np.ones((2, 5)), np.ones((2, 3))], axis=1)`?", "(2,8)", accepted=["(2, 8)"],
      hints=["Concatenate adds lengths along the chosen axis; the other axes must match."], solution="`(2, 5 + 3) = (2, 8)`."),
    M("ax-p3", "What is the shape of `np.stack([np.ones((4, 3))] * 5, axis=1)`?", "(4,5,3)", accepted=["(4, 5, 3)"],
      hints=["`stack` inserts a new axis of length 5 at position 1."], solution="`(4, 5, 3)`."),
    M("ax-p4", "`x = np.arange(6).reshape(2, 3)`. What is `x.T[2, 1]`?", "5",
      hints=["`x.T[i, j] == x[j, i]`.", "`x` is `[[0, 1, 2], [3, 4, 5]]`."], solution="`x.T[2, 1] = x[1, 2] = 5`."),
    C("ax-d1",
      "**What it's for:** new data arrives one example at a time. Write `add_row(X, x)` that appends one apartment `x` as a new last row of `X`.",
      """
      import numpy as np

      def add_row(X, x):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5]])
      r = add_row(X, np.array([70, 3, 2.0]))
      assert r.shape == (3, 3), f'got shape {r.shape}'
      assert np.allclose(r[-1], [70, 3, 2.0]) and np.allclose(r[0], X[0])
      """,
      """
      def add_row(X, x):
          return np.concatenate([X, x[None, :]], axis=0)
      """,
      hints=["Concatenate needs both pieces to have the same number of axes.", "`x` is `(d,)`; make it `(1, d)` with `x[None, :]`.", "`np.concatenate([X, x[None, :]], axis=0)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`."), ("x", "a 1-D NumPy array of shape `(d,)`: one new example.")],
      returns="a 2-D NumPy array of shape `(N + 1, d)`: the rows of `X`, then `x`.",
      example=("X = np.array([[50, 2, 3.0]])", "add_row(X, np.array([70, 3, 2.0]))", "np.array([[50., 2., 3.], [70., 3., 2.]])"),
      tools=["`np.concatenate([a, b], axis=0)` joins along the rows; other axes must match.", "`x[None, :]` turns `(d,)` into `(1, d)`."],
      note="**Walkthrough:** `(N, d)` and `(1, d)` agree on axis 1, so joining along axis 0 gives `(N + 1, d)`.\n\n**Common mistake:** `np.concatenate([X, x])` with a 1-D `x` raises an error: the number of axes differs."),
    C("ax-d2",
      "**What it's for:** adding a feature. Write `add_column(X, f)` that appends `f` (e.g. balcony: 1 or 0) as a new last column.",
      """
      import numpy as np

      def add_column(X, f):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5]])
      r = add_column(X, np.array([1, 0]))
      assert r.shape == (2, 4), f'got shape {r.shape}'
      assert np.allclose(r[:, -1], [1, 0]) and np.allclose(r[:, :3], X)
      """,
      """
      def add_column(X, f):
          return np.concatenate([X, f[:, None]], axis=1)
      """,
      hints=["This time you join along axis 1.", "`f` must become a column: shape `(N, 1)`.", "`np.concatenate([X, f[:, None]], axis=1)`."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`."), ("f", "a 1-D NumPy array of shape `(N,)`: one new value per row.")],
      returns="a 2-D NumPy array of shape `(N, d + 1)`: `X` with `f` as its last column.",
      example=("X = np.array([[50, 2, 3.0],\n              [80, 3, 1.5]])", "add_column(X, np.array([1, 0]))", "np.array([[50., 2., 3., 1.], [80., 3., 1.5, 0.]])"),
      tools=["`f[:, None]` turns `(N,)` into a column `(N, 1)`."],
      note="**Walkthrough:** `(N, d)` and `(N, 1)` agree on axis 0, so joining along axis 1 gives `(N, d + 1)`.\n\n**Common mistake:** `f[None, :]` makes a row `(1, N)`, which only fits along axis 0."),
    C("ax-d3",
      "**What it's for:** models take one array, not a list. Write `make_batch(images)` that packs a list of same-shape images into one batch array.",
      """
      import numpy as np

      def make_batch(images):
          pass
      """,
      """
      import numpy as np
      imgs = [np.full((4, 4), k) for k in range(3)]
      b = make_batch(imgs)
      assert b.shape == (3, 4, 4), f'got shape {b.shape}'
      assert (b[2] == 2).all()
      """,
      """
      def make_batch(images):
          return np.stack(images)
      """,
      hints=["You need a new leading axis for the image number.", "That's `stack`, not `concatenate`.", "`np.stack(images)`."],
      inputs=[("images", "a Python list of `B` NumPy arrays, each of shape `(H, W)`.")],
      returns="a NumPy array of shape `(B, H, W)`; `out[k]` is `images[k]`.",
      example=("images = [np.zeros((2, 2)), np.ones((2, 2))]", "make_batch(images)", "np.array([[[0., 0.], [0., 0.]], [[1., 1.], [1., 1.]]])"),
      tools=["`np.stack(list)` adds a new axis 0 that counts the items. Demo: stacking two `(2, 2)` arrays gives `(2, 2, 2)`."],
      note="**Walkthrough:** `stack` creates the batch axis; each image keeps its own `(H, W)`.\n\n**Common mistake:** `np.concatenate(images)` glues the images top to bottom into one tall `(B*H, W)` image."),
    C("ax-d4",
      "**What it's for:** some image libraries store pixels with colour last, `(H, W, C)`; many models want colour first. Write `to_colour_first(img)` converting one image from `(H, W, C)` to `(C, H, W)`.",
      """
      import numpy as np

      def to_colour_first(img):
          pass
      """,
      """
      import numpy as np
      img = np.arange(4 * 5 * 3).reshape(4, 5, 3)
      r = to_colour_first(img)
      assert r.shape == (3, 4, 5), f'got shape {r.shape}'
      assert r[2, 1, 4] == img[1, 4, 2]
      """,
      """
      def to_colour_first(img):
          return img.transpose(2, 0, 1)
      """,
      hints=["Which old axis should become new axis 0?", "Old axis 2 (colour) goes first, then old 0 and old 1.", "`img.transpose(2, 0, 1)`."],
      inputs=[("img", "a NumPy array of shape `(H, W, C)`: height, width, colour channels.")],
      returns="a NumPy array of shape `(C, H, W)` with `out[c, i, j] == img[i, j, c]`.",
      example=("img = np.zeros((4, 5, 3))", "to_colour_first(img).shape", "(3, 4, 5)"),
      tools=["`a.transpose(p)`: new axis `k` is old axis `p[k]`. Demo: `np.zeros((2, 3, 4)).transpose(2, 0, 1).shape` is `(4, 2, 3)`."],
      note="**Walkthrough:** list the new order by old axis number: colour (2), height (0), width (1).\n\n**Common mistake:** `img.reshape(C, H, W)` has the right shape but regroups pixels in reading order, mixing colours and positions."),
    C("ax-d5",
      "**What it's for:** the \"bias trick\": appending a column of ones lets a model treat its bias as just another weight. Write `add_ones(X)`.",
      """
      import numpy as np

      def add_ones(X):
          pass
      """,
      """
      import numpy as np
      X = np.array([[50, 2, 3.0], [80, 3, 1.5]])
      r = add_ones(X)
      assert r.shape == (2, 4), f'got shape {r.shape}'
      assert np.allclose(r[:, -1], 1) and np.allclose(r[:, :3], X)
      w = np.array([20, 100, -50, 200])
      assert np.allclose((r * w).sum(axis=1), [1250, 2025])
      """,
      """
      def add_ones(X):
          ones = np.ones((X.shape[0], 1))
          return np.concatenate([X, ones], axis=1)
      """,
      hints=["Make a column of ones with as many rows as `X`.", "`np.ones((N, 1))` where `N = X.shape[0]`.", "Concatenate along axis 1."],
      inputs=[("X", "a 2-D NumPy array of shape `(N, d)`.")],
      returns="a 2-D NumPy array of shape `(N, d + 1)`: `X` with a last column of 1s.",
      example=("X = np.array([[50, 2, 3.0]])", "add_ones(X)", "np.array([[50., 2., 3., 1.]])"),
      tools=["`np.ones((N, 1))` is a column of `N` ones."],
      note="**Walkthrough:** with the ones column, `w = [20, 100, -50, 200]` gives `20·50 + 100·2 − 50·3 + 200·1 = 1250`: the bias rides along as the last weight. The test checks exactly that.\n\n**Common mistake:** `np.ones(N)` is 1-D and won't concatenate with a 2-D array."),
    C("ax-d6",
      "**What it's for:** the worked example as a function: split an axis into groups, then bring the group axis to the front. (Stage 9's attention heads are this move.) Write `halves_first(batch)`.",
      """
      import numpy as np

      def halves_first(batch):
          pass
      """,
      """
      import numpy as np
      b = np.arange(2 * 4 * 3).reshape(2, 4, 3)
      r = halves_first(b)
      assert r.shape == (2, 2, 2, 3), f'got shape {r.shape}'
      assert np.array_equal(r[0, 1], b[1, :2]), 'r[0, 1] should be the top half of image 1'
      assert np.array_equal(r[1, 0], b[0, 2:]), 'r[1, 0] should be the bottom half of image 0'
      """,
      """
      def halves_first(batch):
          B, H, W = batch.shape
          return batch.reshape(B, 2, H // 2, W).transpose(1, 0, 2, 3)
      """,
      hints=["Step 1: split the height axis into (2 halves, `H // 2` rows): `(B, 2, H // 2, W)`.", "Step 2: move the halves axis (now axis 1) to the front.", "`.transpose(1, 0, 2, 3)`."],
      inputs=[("batch", "a NumPy array of shape `(B, H, W)` with `H` even: `B` images.")],
      returns="a NumPy array of shape `(2, B, H // 2, W)`: `out[0, k]` is the top half of image `k` (rows `0` to `H//2 - 1`), `out[1, k]` its bottom half.",
      example=("batch = np.arange(8).reshape(1, 4, 2)   # one 4x2 image", "halves_first(batch)", "np.array([[[[0, 1], [2, 3]]], [[[4, 5], [6, 7]]]])"),
      tools=["`B, H, W = batch.shape` unpacks the shape.", "`H // 2` is whole-number division."],
      note="**Walkthrough:** the reshape only regroups neighbouring rows (safe); the transpose is what moves the halves axis forward.\n\n**Common mistake:** `batch.reshape(2, B, H // 2, W)` has the right shape but puts image 0's top *and* bottom half under \"half 0\"."),
    C("ax-p5",
      "**What it's for:** a preview of stage 9. A language model stores each word (\"token\") as a list of `C` numbers (\"channels\"); a batch of `B` sentences of `T` tokens has shape `(B, T, C)`. Attention splits each token's `C` numbers into `H` equal groups called **heads** and brings the head axis forward, the same move as `halves_first`. Write `split_heads(x, H)`.",
      """
      import numpy as np

      def split_heads(x, H):
          pass
      """,
      """
      import numpy as np
      x = np.arange(2 * 5 * 12).reshape(2, 5, 12)
      y = split_heads(x, 3)
      assert y.shape == (2, 3, 5, 4), y.shape
      assert np.array_equal(y[1, 2, 3], x[1, 3, 8:12])
      assert np.array_equal(y[0, 0, :, 0], x[0, :, 0])
      """,
      """
      def split_heads(x, H):
          B, T, C = x.shape
          return x.reshape(B, T, H, C // H).transpose(0, 2, 1, 3)
      """,
      hints=["First reshape the last axis into `(H, D)`.", "Then swap the `T` and `H` axes."],
      inputs=[('x', 'a NumPy array of shape `(B, T, C)`: a batch of `B` sequences, each with `T` tokens, each token a vector of `C` channels.'),
              ('H', 'a Python `int`, the number of heads. `C` divides evenly by `H`, and each head gets `D = C // H` channels.')],
      returns="a NumPy array of shape `(B, H, T, D)`, where `out[b, h, t]` equals `x[b, t, h*D : (h+1)*D]`: head `h` of token `t` holds that token's channels `h*D` to `h*D + D - 1`.",
      example=('x = np.array([[[0, 1, 2, 3],\n               [4, 5, 6, 7]]])   # B=1, T=2, C=4', 'split_heads(x, 2)', 'np.array([[[[0, 1], [4, 5]], [[2, 3], [6, 7]]]])'),
      tools=['`B, T, C = x.shape` unpacks the shape into three numbers.'],
      note="**Walkthrough:** `reshape(B, T, H, D)` splits each token's channels into neighbouring groups (safe), then `transpose(0, 2, 1, 3)` swaps `T` and `H`.\n\n**Common mistake:** `x.reshape(B, H, T, D)` directly: right shape, but it groups consecutive *tokens* into fake heads."),
    C("ax-p6",
      "**What it's for:** after attention, the heads are glued back together. Write `merge_heads(y)`, the inverse of `split_heads`: from shape `(B, H, T, D)` back to `(B, T, H * D)`.",
      """
      import numpy as np

      def merge_heads(y):
          pass
      """,
      """
      import numpy as np
      x = np.arange(2 * 5 * 12).reshape(2, 5, 12)
      y = x.reshape(2, 5, 3, 4).transpose(0, 2, 1, 3)
      z = merge_heads(y)
      assert z.shape == (2, 5, 12), z.shape
      assert np.array_equal(z, x)
      """,
      """
      def merge_heads(y):
          B, H, T, D = y.shape
          return y.transpose(0, 2, 1, 3).reshape(B, T, H * D)
      """,
      hints=["Undo the steps in reverse order: transpose first, then reshape."],
      inputs=[('y', 'a NumPy array of shape `(B, H, T, D)`, laid out exactly like the output of `split_heads`.')],
      returns="a NumPy array of shape `(B, T, H * D)`: each token's `H` heads placed side by side, so `out[b, t, h*D : (h+1)*D]` equals `y[b, h, t]`.",
      example=('y = np.array([[[[0, 1], [4, 5]],\n               [[2, 3], [6, 7]]]])   # B=1, H=2, T=2, D=2', 'merge_heads(y)', 'np.array([[[0, 1, 2, 3], [4, 5, 6, 7]]])')),
    E("ax-p7", "Explain why `x.reshape(B, H, T, D)` is wrong for splitting `x` of shape `(B, T, C)` into heads, even though the shape is right.",
      ["reshape keeps row-major element order and never moves data",
       "Within each batch element the data is ordered token by token, channels innermost",
       "Reshaping straight to (H, T, D) groups consecutive chunks of tokens into fake 'heads'",
       "Correct way: reshape to (B, T, H, D) then transpose to swap T and H"],
      hints=["List the first few elements in memory order and see where they land."]),
  ],
  "reviewPool": [
    M("ax-r1", "`a` has shape `(5, 6, 7)`. What is the shape of `np.swapaxes(a, 0, 2)`?", "(7,6,5)", accepted=["(7, 6, 5)"],
      hints=["Swap the first and last lengths."], solution="`(7, 6, 5)`."),
    M("ax-r2", "What is the shape of `np.arange(24).reshape(2, -1, 4)`?", "(2,3,4)", accepted=["(2, 3, 4)"],
      hints=["$24 / (2 \\cdot 4)$."], solution="`-1` becomes 3: `(2, 3, 4)`."),
    M("ax-r3", "Two arrays of shape `(3, 4)`: what's the shape of `np.stack([a, b], axis=-1)`?", "(3,4,2)", accepted=["(3, 4, 2)"],
      hints=["The new axis goes last."], solution="`(3, 4, 2)`."),
    M("ax-r4", "`x = np.arange(12).reshape(3, 4)`. What is `x.reshape(4, 3)[1, 0]`?", "3",
      hints=["Reshape reads elements in the original order: 0, 1, 2, ..."], solution="Row 1 of the `(4, 3)` view starts at element 3."),
    C("ax-r5",
      "Write `to_channels_first(imgs)` converting a batch of images from `(N, H, W, C)` to `(N, C, H, W)`.",
      """
      import numpy as np

      def to_channels_first(imgs):
          pass
      """,
      """
      import numpy as np
      x = np.random.default_rng(5).random((2, 4, 6, 3))
      y = to_channels_first(x)
      assert y.shape == (2, 3, 4, 6), y.shape
      assert y[1, 2, 3, 5] == x[1, 3, 5, 2]
      """,
      """
      def to_channels_first(imgs):
          return imgs.transpose(0, 3, 1, 2)
      """,
      hints=["New order of old axes: N (0), C (3), H (1), W (2)."],
      inputs=[('imgs', 'a NumPy array of shape `(N, H, W, C)`: `N` images, each `H` pixels tall and `W` pixels wide, with `C` colour channels per pixel.')],
      returns='the same numbers as an array of shape `(N, C, H, W)`, with `out[n, c, i, j] == imgs[n, i, j, c]`.',
      example=('imgs = np.zeros((2, 4, 6, 3))', 'to_channels_first(imgs).shape', '(2, 3, 4, 6)')),
    E("ax-r6", "What's the difference between `np.stack` and `np.concatenate`? Give an example where each is the right choice.",
      ["concatenate joins along an existing axis, so that axis's length grows",
       "stack creates a new axis, so all inputs must have the same shape",
       "A correct example for each (e.g. stack images into a batch; concatenate two batches)"],
      hints=["Does the number of axes change?"]),
  ],
  "selfExplanation": {
    "prompt": "Explain how multi-head attention reshapes `(B, T, C)` into `(B, H, T, D)` and back. Say why it's reshape-then-transpose and not a single reshape.",
    "rubric": [
      "Reshape splits C into (H, D) because each token's channels are contiguous",
      "Transpose (0, 2, 1, 3) moves H in front of T",
      "A single reshape would mix tokens and heads because reshape keeps element order",
      "The inverse is transpose back, then reshape to (B, T, C)"
    ]
  }
}
