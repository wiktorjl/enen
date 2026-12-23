# How the Lossless Codec Works

This document follows `enen_gate`, which compresses an image so that every pixel
can be restored. The [main README](../README.md#compress-without-losing-a-pixel)
shows how to run it, and [Lossless Compression, Step by Step](LOSSLESS_TUTORIAL.md)
is a gentler introduction. Sections 1 to 3 describe the ENL1 file format completely
enough to write another decoder. Section 4 covers how the encoder finds a small
file. Section 5 compares the files with other formats, section 6 shows whether the
network earns its place, and section 7 lists what to try next.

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
range, if a residual is written in full although the short form fits, or if the
checksum does not match.

Only the size and the pixel values are stored. A restored PGM always starts with
the same short header, so comments in the original file are lost.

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
- **It starts four times from random weights.** The search stops at the first
  network that no single change improves, and another start may lead to a better
  one. The random numbers are always the same, so an image always gives the same
  file with the same version of zlib. Another version may compress differently,
  which changes the files of modes 1 and 2 and can change which mode wins. Any
  version can read them all.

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

## 5. How small are the files?

The comparison uses the 24 photographs of the
[Kodak test set](https://r0k.us/graphics/kodak/) in grayscale, prepared in three
ways: cut into 2,304 tiles of 64×64, shrunk to 64×64 with the sides cropped, and
shrunk to 64×64 with black bars instead. These are complete file sizes in bytes,
added up over all images:

| Format | Tiles | Shrunk, cropped | Shrunk, black bars |
|---|---:|---:|---:|
| The pixels alone | 9,437,184 | 98,304 | 98,304 |
| gzip | 6,822,135 | 85,985 | 60,540 |
| PNG | 5,606,314 | 67,977 | 48,533 |
| JPEG-LS | 5,410,741 | 66,349 | 48,190 |
| WebP | 5,326,924 | 65,284 | 47,074 |
| **ENL1** | **5,297,971** | **63,769** | **49,292** |
| JPEG XL | 5,163,941 | 63,116 | 45,075 |

PNG was optimized with every filter and Zopfli. WebP ran at its highest effort, and
JPEG XL at effort 7, 9 or 10, whichever gave the smallest file. Every file was
decoded and compared with the original.

ENL1 does well for something this simple, within two limits:

- **It suits small images.** It spends 10 to 21 bytes before the payload, while PNG
  needs 57, and the other formats gain more from a larger image. For the complete
  768×512 photographs, PNG takes 5,449,694 bytes, JPEG-LS 5,117,811, WebP 5,087,046
  and JPEG XL 4,872,855. Against those, ENL1 in tiles is 3% smaller than PNG and 4
  to 9% larger than the other three.
- **It has no short code for flat areas.** A Rice code takes at least one bit per
  pixel, even in a black bar. That is why PNG is smaller in the last column.

The saving on the tiles builds up step by step. Each row may also use everything
above it:

| Step | Bytes | Saving |
|---|---:|---:|
| zlib on the pixels | 6,748,249 | |
| Prediction, with zlib on the residuals | 5,878,214 | 12.9% |
| Rice codes, with one rule | 5,515,876 | 6.2% |
| Two rules, chosen by a threshold or the neighbors | 5,300,026 | 3.9% |
| Two rules, chosen by a network | 5,297,971 | 0.04% |

## 6. What do nine bytes of network buy?

On photographs, very little. A network wins 244 of the 2,304 tiles, but half of
those wins save 6 bytes or less.

`enen_gate bench` shows when a network pays. These are complete file sizes in bytes
for the built-in images:

| Image | Best of modes 0 to 6 | Network | Hybrid | Winner |
|---|---:|---:|---:|---|
| Heart, 32×32 | 257 | 431 | 381 | zlib |
| Rings, 32×32 | 526 | 979 | 956 | zlib |
| Horizontal boundary, 64×64 | 1,648 | 1,663 | 1,661 | One threshold |
| Diagonal boundary, 64×64 | 1,645 | 1,701 | 1,753 | One threshold |
| Diamond, 64×64 | 1,757 | 1,816 | 1,759 | Local + threshold |
| Circle, 64×64 | 1,735 | 1,827 | 1,733 | Hybrid |
| Checkerboard, 64×64 | 1,877 | 2,464 | 1,877 | Local |
| Noise, 64×64 | 4,106 | 4,351 | 4,352 | Raw |

The five patterns between the rings and the noise are made for this test. In some
regions each pixel copies its left neighbor, in the others its upper one, with
noise from −2 to 2 added. The best rule depends on the position, which is all the
network sees. Even so, one threshold describes a straight boundary for less, and
the neighbors usually notice a boundary by themselves. Only on the circle does the
network pay for its weights, with two bytes to spare. Over seeds 1 to 16 of the
circle, the hybrid mode takes 27,576 bytes instead of 27,753, a saving of 0.64%.

## 7. What to try next

1. **A short code for flat areas.** Every pixel has a code of its own, so a run of
   100 exact predictions costs at least 100 bits. A single code for the whole run
   would help where ENL1 does worst. On the photographs with black bars, 16 of the
   24 files fall back to zlib on residuals, and PNG is smaller overall. This needs
   a new mode, so files in the current ones stay readable. It also needs its own
   search, because the table of costs per pixel and the bound in section 4 do not
   cover a code for several pixels.
2. **Other ways to choose between two rules.** Give a small decision tree, or a
   coarse map of the image, the same nine bytes. Or show the network more than the
   position, such as how clearly the neighbors voted.
3. **The image demo's network as a predictor.** Predict pixels from what it
   remembers of the picture, and count the whole model in the file size.
4. **Other kinds of images.** Section 5 only covers photographs. Icons, diagrams,
   textures and noisy images have not been compared with other formats, and
   neither has the speed.

## Sources

- Hinton and van Camp,
  [Keeping Neural Networks Simple](https://www.cs.toronto.edu/~hinton/absps/colt93.pdf):
  count the bits for the weights together with the bits for the errors.
- [LOCO-I](https://www.sfu.ca/~jiel/courses/861/ref/LOCOI.pdf), the basis of
  JPEG-LS: the median predictor and Golomb-Rice codes with a length limit.
- [JPEG XL's modular mode](https://cloudinary.com/blog/jpeg-xls-modular-mode-explained):
  small decision trees that select predictors.
