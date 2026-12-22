# How the Lossless Codec Works

This document follows `enen_gate`, which compresses an image so that every pixel
can be restored. The [main README](../README.md#compress-without-losing-a-pixel)
shows how to run it. Sections 1 to 3 describe the ENL1 file format completely
enough to write another decoder. Section 4 covers how the encoder finds a small
file, and section 5 whether the network earns its place.

The [image demo](../README.md#compress-an-image-in-the-terminal) asks a network to
remember a whole picture, and gets back something close to it. Here the network
has a smaller job. Conventional prediction handles the pixels, and a network of
nine bytes may choose which of two prediction rules to use where. Its weights are
stored only if they make the complete file smaller.

## 1. Predict each pixel and store the residual

Pixels are visited row by row, from left to right. When the decoder reaches a
pixel, it already knows the left neighbor L, the upper neighbor U, and the
upper-left neighbor D. Neighbors outside the image count as zero. There are five
ways to predict the pixel:

| ID | Prediction | Good for |
|---:|---|---|
| 0 | The median of L, U and L + U − D | Edges in either direction |
| 1 | L | Rows of similar pixels |
| 2 | U | Columns of similar pixels |
| 3 | L + U − D, limited to 0…255 | Gradients |
| 4 | 0 | Pixels close to black or white |

The file stores the residual, `pixel - prediction`. Pixels wrap around at 256, so
the residual is taken modulo 256 and read as a number from −128 to 127. Residuals
0, −1, 1, −2, 2 are folded into u = 0, 1, 2, 3, 4, and so on, which puts small
ones of either sign first. A [Rice code](../src/enl_rice.c) with a parameter k
from 0 to 7 then writes u:

- If `q = u >> k` is below 8: q zero bits, a one bit, and the low k bits of u.
  This takes q + 1 + k bits.
- Otherwise: eight zero bits and all eight bits of u. No pixel takes more than
  these 16 bits.

A predictor and a k together make a **rule**, numbered `8 * predictor + k`. There
are 40 of them.

For example, let L be 100, U be 112, and the pixel be 101. With k = 1, copying
from the left and copying from above give very different results:

| Rule | Prediction | Residual | u | Bits |
|---|---:|---:|---:|---:|
| 9, copy left | 100 | 1 | 2 | 3 |
| 17, copy above | 112 | −11 | 21 | 16 |

The encoder can see that rule 9 saves 13 bits. The decoder has not read the pixel
yet, so it cannot. It must reach the same choice from what it already knows.

## 2. Choose between two rules

Most modes switch between two rules, A and B. They combine up to three ways of
choosing.

**The neighbors vote.** Work out what A and B would each have cost at the left and
upper pixels, whichever rule really wrote them. Neighbors outside the image do not
vote. Let d be the cost of A minus the cost of B, summed over the two. A positive
d means that B would have been cheaper. The vote takes no space in the file.

**A threshold decides.** Use B where one feature of the pixel's surroundings is
greater than a stored threshold, and A elsewhere:

| ID | Feature | | ID | Feature |
|---:|---|---|---:|---|
| 0 | x, the column | | 4 | L |
| 1 | y, the row | | 5 | U |
| 2 | the difference between L and U | | 6 | x + y |
| 3 | the largest of L, U and D minus the smallest | | 7 | x − y + 63 |

**A network decides.** It sees only the position of the pixel. Integer division
stretches each coordinate to −16…16, whatever the size of the image:
`32 * coordinate / (side - 1) - 16`. Four hidden units feed one output:

```text
h[j]  = max(0, wx[j] * x + wy[j] * y + 8 * b[j])
score = 64 * output_bias + sum(v[j] * h[j])
```

Use B where the score is positive, and A elsewhere. The 17 weights are integers
from −8 to 7, so they fit in nine bytes and every machine computes the same score.
With floating point, one score rounded differently could make a decoder pick the
wrong rule and misread the rest of the file.

## 3. The file

| Bytes | Content |
|---:|---|
| 4 | `ENL1` |
| 1 | Side of the square image, 2 to 64 |
| 1 | Mode |
| 4 | CRC-32 of the pixels, least significant byte first |
| 0 to 11 | What the mode records |
| the rest | Payload |

| Mode | Name | Payload | Records | Bytes before payload |
|---:|---|---|---|---:|
| 0 | Raw | The pixels | | 10 |
| 1 | zlib | zlib level 9 on the pixels | | 10 |
| 2 | zlib on residuals | zlib level 9 on the residuals of predictor 0, one byte each, modulo 256 | | 10 |
| 3 | One rule | Rice codes, rule A everywhere | A | 11 |
| 4 | One threshold | Rice codes, the threshold decides | A, B, feature, threshold | 14 |
| 5 | Local | Rice codes, B if d > 0 | A, B | 12 |
| 6 | Local + threshold | Rice codes, B if d > 3, A if d < −3, otherwise the threshold decides | A, B, feature, threshold | 14 |
| 7 | Network | Rice codes, the network decides | A, B, weights | 21 |
| 8 | Hybrid | Rice codes, B if d > 3, A if d < −3, otherwise the network decides | A, B, weights | 21 |

Rules, features and thresholds take one byte each. The weights are wx, wy, b and v
for each hidden unit in turn, then the output bias, as four-bit two's complement
numbers. The first of each two goes into the low half of its byte. The unused high
half of the ninth byte is zero.

Rice codes are packed with the most significant bit first, and zero bits fill the
last byte. A decoder rejects a file if anything is missing, left over, or out of
range, or if the checksum does not match.

Only the size and the pixel values are stored. A restored PGM always starts with
the same short header, so comments in the original header are lost.

## 4. Find a small file

[enl_search.c](../src/enl_search.c) tries every mode and keeps the smallest file.

Predictions use the pixels themselves. What a rule costs at one pixel therefore
never depends on which rules wrote its neighbors, and one table of 40 costs per
pixel serves every way of combining them. With that table, the encoder can afford
to try all 780 pairs of rules with every feature and threshold. Modes 3 to 6 always
get their best possible settings.

For the network that is out of reach, because 17 weights with 16 values each have
about 3 × 10²⁰ combinations. It has to be trained, in an unusual way:

- **The loss is the size of the file.** Giving a pixel to B adds the cost of B
  minus the cost of A, in bits. A choice that wastes 13 bits counts thirteen times
  as much as one that wastes a single bit, and a tie does not count at all.
- **There is no gradient.** The loss moves in whole bits. So the encoder tries all
  16 values of one weight while the others stay fixed, keeps the best, and moves on
  to the next. It sweeps over all the weights up to four times and stops early when
  nothing improves.
- **Nothing is rounded afterwards.** The search only ever uses the four-bit numbers
  that the file will hold. Rounding a network after training is much harsher, as
  [the notes](NOTES.md) on the image demo show.
- **It starts four times**, with B outside or inside a diamond or a square in the
  middle of the image.

**Training can be a waste of time, and that can be proved in advance.** Pretend
that a perfect network picks the cheaper rule at every pixel it decides. No real
network can make a smaller file:

```text
bound = 21 + ceil((voted_bits + sum(min(cost_A, cost_B))) / 8)
```

If the bound for a pair is no better than the smallest file so far, the pair is
skipped. For the 32×32 heart the bounds are 292 bytes for mode 7 and 333 for mode 8.
zlib needs only 257, so `compress` trains nothing at all. `probe` trains anyway to
show how close a network comes, and writes the same file.

The bound never skips a winner. A second shortcut can: only the eight pairs with
the lowest bounds are trained, and the best network may belong to another one.

Finally, the encoder decodes every file it considers and compares all the pixels.

## 5. What do nine bytes of network buy?

`enen_gate bench` prints complete file sizes in bytes:

| Image | Best of modes 0 to 6 | Network | Hybrid | Winner |
|---|---:|---:|---:|---|
| Heart, 32×32 | 257 | 458 | 379 | zlib |
| Rings, 32×32 | 526 | 971 | 955 | zlib |
| Horizontal boundary, 64×64 | 1,648 | 1,655 | 1,662 | One threshold |
| Diagonal boundary, 64×64 | 1,645 | 1,701 | 1,755 | One threshold |
| Diamond, 64×64 | 1,757 | 1,803 | 1,759 | Local + threshold |
| Circle, 64×64 | 1,735 | 1,845 | 1,730 | Hybrid |
| Checkerboard, 64×64 | 1,877 | 2,469 | 1,879 | Local |
| Noise, 64×64 | 4,106 | 4,351 | 4,353 | Raw |

The five patterns between the rings and the noise are made for this test. In some
regions each pixel copies its left neighbor, in the others its upper one, with
noise from −2 to 2 added. The best rule depends on the position, which is all the
network sees. Even so, one threshold describes a straight boundary for less, and
the neighbors usually notice a boundary by themselves. Only on the circle does the
network pay for its weights, with five bytes to spare. Over seeds 1 to 16 of the
circle, the hybrid mode takes 27,558 bytes instead of 27,753, a saving of 0.70%.

Real images are less kind. On the 1,797 digits of the UCI test set, each an 8×8
image with its intensities multiplied by 16 and capped at 255, a network won once,
by a single byte. Nothing here shows that it helps on photographs, or how ENL1
compares with formats such as PNG and JPEG XL.

## Sources

- Hinton and van Camp,
  [Keeping Neural Networks Simple](https://www.cs.toronto.edu/~hinton/absps/colt93.pdf):
  count the bits for the weights together with the bits for the errors.
- [LOCO-I](https://www.sfu.ca/~jiel/courses/861/ref/LOCOI.pdf), the basis of
  JPEG-LS: the median predictor and Golomb-Rice codes with a length limit.
- [JPEG XL's modular mode](https://cloudinary.com/blog/jpeg-xls-modular-mode-explained):
  small decision trees that select predictors.
