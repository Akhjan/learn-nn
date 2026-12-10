FILE = "lesson-np-axes"
LESSON = {
  "topicID": "py-np-axes",
  "masteryStreak": 3,
  "resources": [
    R("Python for Data Analysis, appendix A.2: Reshaping, concatenating and splitting arrays",
      "https://wesmckinney.com/book/advanced-numpy.html", "read"),
    R("Python for Data Analysis, ch. 4.1: Transposing arrays and swapping axes",
      "https://wesmckinney.com/book/numpy-basics.html", "read"),
    R("Tensor Puzzles (Sasha Rush)", "https://github.com/srush/Tensor-Puzzles", "practice"),
  ],
  "intro": r"""Transformer code is mostly moving axes around. The tools:

| Operation | What it does | Shape example |
|---|---|---|
| `np.concatenate([a, b], axis=k)` | joins along an **existing** axis | `(2,3)+(4,3)` on axis 0 → `(6,3)` |
| `np.stack([a, b], axis=k)` | joins along a **new** axis | two `(2,3)` → `(2,2,3)` on axis 0 |
| `a.T` / `a.transpose(p)` | reorders axes by permutation `p` | `(B,T,C).transpose(0,2,1)` → `(B,C,T)` |
| `np.swapaxes(a, i, j)` | swaps two axes | |
| `a.reshape(...)` | regroups elements in **row-major order** | `(B,T,C)` → `(B,T,H,C//H)` |

Two facts that prevent most bugs:

1. **`transpose(p)` puts old axis `p[k]` at position `k`.** So for shape `(2, 3, 4)`, `transpose(2, 0, 1)` gives `(4, 2, 3)`.
2. **`reshape` never moves data; it only reinterprets the order.** Splitting the last axis `C` into `(H, D)` is safe because those numbers are adjacent in memory. To bring `H` forward you must **transpose**, not reshape.

That pair, reshape then transpose, is how multi-head attention splits `(B, T, C)` into `(B, H, T, D)`.""",
  "workedExample": {
    "title": "Splitting into attention heads",
    "problem": "`x` has shape `(B, T, C) = (2, 5, 12)`. Split the 12 channels into `H = 3` heads of size `D = 4` and get shape `(B, H, T, D)`.",
    "steps": [
      "Split the last axis: `x.reshape(2, 5, 3, 4)`. This is safe because channels 0–3, 4–7 and 8–11 are adjacent within each token, so head $h$ gets channels $4h$ to $4h+3$.",
      "Now the shape is `(B, T, H, D)`, but we want `H` before `T` so each head sees its own `(T, D)` matrix.",
      "Transpose with `(0, 2, 1, 3)`: new axis 1 is old axis 2 (`H`), new axis 2 is old axis 1 (`T`). Result `(2, 3, 5, 4)`.",
      "Undo later with `.transpose(0, 2, 1, 3).reshape(2, 5, 12)`. Writing `x.reshape(2, 3, 5, 4)` directly would give the right shape but scramble tokens and heads together."
    ]
  },
  "fadedExample": {
    "title": "Building a batch",
    "problem": "You have a list of 32 images, each of shape `(28, 28)`. You want one array for a model that expects `(N, 784)`.",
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
    C("ax-p5",
      "Write `split_heads(x, H)` that splits each token's channels into `H` equal heads, as in the worked example.",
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
      tools=['`B, T, C = x.shape` unpacks the shape into three numbers.']),
    C("ax-p6",
      "Write `merge_heads(y)`, the inverse of `split_heads`: from shape `(B, H, T, D)` back to `(B, T, H * D)`.",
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
