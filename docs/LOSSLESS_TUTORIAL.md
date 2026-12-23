# Lossless Compression, Step by Step

`enen_gate` stores a square grayscale image of up to 64×64 pixels in a smaller
file, and restores every pixel exactly. This document explains how, from a single
pixel to the finished file, for readers who have not met image compression before.
[LOSSLESS.md](LOSSLESS.md) is the reference for the exact file format and the
measurements. The [main README](../README.md#compress-without-losing-a-pixel) shows
how to run the program.

The repository's [image demo](../README.md#compress-an-image-in-the-terminal)
compresses images too, but in another way: a network learns the whole picture and
gives back something close to it. Here nothing is lost, and a network plays only a
small, optional part.

## The idea in short

In most images, a pixel looks much like the pixels next to it. So the encoder
predicts each pixel from the ones before it, and stores only how far off the
prediction was. Most of these errors are small, and small numbers can be written
with few bits. The decoder makes the same predictions, adds the stored errors, and
gets the original pixels back.

There are four parts to this:

1. **Predict** each pixel from its neighbors.
2. **Write the errors** in a code that is short for small numbers.
3. **Switch between two rules.** A rule is one way of doing the first two steps, and
   one rarely suits the whole image. The file does not say which rule was used
   where. The decoder works it out.
4. **Try many combinations** and keep the smallest file.

This is what the steps do for the built-in 64×64 circle. The first two rows are for
comparison.

| What the file holds | Bytes |
|---|---:|
| The pixels as they are | 4,106 |
| The pixels, compressed by zlib | 3,521 |
| Prediction errors, with one rule for the whole image | 1,902 |
| Prediction errors, with two rules, chosen by looking at the neighbors | 1,735 |
| The same, with a network for the unclear cases | 1,733 |

`enen_gate draw circle circle.pgm` saves this image, a test pattern made to suit
these rules, and `enen_gate probe circle.pgm circle.enl` prints the sizes. Each one
includes a header of at least 10 bytes.

## 1. Predict each pixel

Encoder and decoder visit the pixels row by row, from left to right. When the
decoder gets to a pixel, it has already restored the left neighbor L, the upper
neighbor U, and the upper-left neighbor D:

```text
D U
L ?
```

There are five ways to predict the pixel. Neighbors outside the image count as 0.

| ID | Prediction | Good for |
|---:|---|---|
| 0 | The median of L, U and L + U − D | Edges |
| 1 | L | Rows of similar pixels |
| 2 | U | Columns of similar pixels |
| 3 | L + U − D, limited to 0…255 | Gradients |
| 4 | 0 | Pixels close to black or white |

The median, the middle one of the three values, can follow an edge. Take the first
bright pixel to the right of a dark area. L and D are dark and U is bright, so
L + U − D is about as bright as U. Two of the three values are bright, and so is
the median.

The error is called the **residual**: `pixel - prediction`. The decoder adds it to
its own prediction to get the pixel back. Both count modulo 256, like a byte that
overflows, so a residual always fits between −128 and 127. A white pixel, 255, that
was predicted as 0 has the residual −1.

A bad prediction never damages the image, because the residual corrects it. It only
makes the file longer.

## 2. Write small numbers with few bits

Uncompressed, every pixel takes 8 bits. To save space, common residuals need
shorter codes, and rare ones pay for it with longer codes. Good predictions make
small residuals common, so those get the short codes.

First, residuals 0, −1, 1, −2, 2 are renumbered as u = 0, 1, 2, 3, 4, and so on.
Small residuals of either sign now have a small u. A
[Rice code](../src/enl_rice.c) then writes u. It has a parameter k from 0 to 7:

- Split the bits of u into the lowest k and the rest, which form the number q.
- Write q zeros, a one, and then the lowest k bits.
- If q is 8 or more, write eight zeros and then all eight bits of u instead. No
  pixel takes more than these 16 bits.

The decoder counts the zeros. After a one it reads k more bits, and after eight
zeros it reads eight, so it always knows where a code ends.

| Residual | u | k = 0 | k = 1 | k = 2 | k = 4 |
|---:|---:|---|---|---|---|
| 0 | 0 | `1` | `10` | `100` | `10000` |
| −1 | 1 | `01` | `11` | `101` | `10001` |
| 1 | 2 | `001` | `010` | `110` | `10010` |
| −2 | 3 | `0001` | `011` | `111` | `10011` |
| 2 | 4 | `00001` | `0010` | `0100` | `10100` |
| 10 | 20 | 16 bits | 16 bits | `00000100` | `010100` |
| 40 | 80 | 16 bits | 16 bits | 16 bits | `0000010000` |

With k = 0, an exact prediction takes a single bit, but one that is off by 10 takes
16. With k = 4, they take 5 and 6. So a small k suits areas that are easy to
predict, and a large k areas that are not.

A predictor and a k together are called a **rule**. Five predictors and eight
values of k make 40 rules.

## 3. From pixels to a file

This 6×6 image is dark on the left and bright on the right. Its smallest file uses
one rule for every pixel: the median, with k = 0. As the table above shows, that k
writes residual 0 as `1` and residual 1 as `001`.

```text
Pixels                      Residuals
60  61  62 183 184 185      60   1   1 121   1   1
60  62  62 183 185 185       0   1   0   0   1   0
61  63  63 184 185 186       1   1   0   1   0   1
62  63  64 185 185 187       1   0   1   1   0   1
62  63  64 185 186 187       0   0   0   0   1   0
62  63  64 185 186 187       0   0   0   0   0   0
```

Two residuals are large and take 16 bits each. The first pixel has no neighbors, so
its prediction is 0. And in the first row, nothing announces the edge. In the rows
below, the median expects it, and the other 34 pixels take 64 bits together.

The complete file has 23 bytes, for 36 pixels:

```text
45 4e 4c 31                            "ENL1", the name of the format
06                                     the image has 6 pixels per side
03                                     mode 3: one rule for every pixel
3e 50 22 0c                            checksum of the pixels
00                                     the rule: median, k = 0
00 78 24 03 c8 99 cc 99 93 26 7c ff    the codes, one per pixel
```

The codes start with 60 (`00000000 01111000`), then 1 and 1 (`001 001`), then 121
(`00000000 11110010`). The last seven pixels are all predicted exactly and take one
bit each. To make this file yourself, save the pixels in `edge.pgm` below the line
`P2 6 6 255`, and run `enen_gate compress edge.pgm edge.enl`.

## 4. Switch between two rules

One rule for the whole image is a compromise. In some places the left neighbor is
the better guide, in others the upper one. And even where one predictor is best
everywhere, calm areas want a small k and busy ones a large k. So most files name
two rules, A and B, and use one or the other at each pixel. For 44% of the UCI test
digits, the two share a predictor and differ only in k. (Their values v run from 0
to 16, and were stored as 16v, limited to 255. Other ways to scale them give other
shares.)

Suppose L is 100, U is 112, and the pixel is 101. A copies the left neighbor, B the
upper one, and both use k = 1:

| Rule | Prediction | Residual | u | Code | Bits |
|---|---:|---:|---:|---|---:|
| A, copy left | 100 | 1 | 2 | `010` | 3 |
| B, copy above | 112 | −11 | 21 | `00000000 00010101` | 16 |

The encoder can see that A saves 13 bits. The decoder cannot, because it does not
know the pixel yet. Storing the answer would take one bit per pixel, which is 512
bytes for a 64×64 image. On the circle, even perfect choices save less than 300.
Instead, both sides work out the choice from what the decoder already knows. There
are three ways to do that.

**Let the neighbors vote.** The decoder knows the left and the upper pixel, and
their neighbors too. So it can work out what A and B would each have cost there,
whichever rule was really used. The rule that is cheaper for the two together wins,
because what worked next door will probably work here. Here are the pixels around
the one from the example:

```text
         130
    111  112
 99 100    ?
```

For the left pixel, 100, A would have predicted 99 and B 111. For the upper pixel,
112, A would have predicted 111 and B 130. A costs 3 bits each time and B 16, so A
wins the vote by 26 bits. That is the right choice for the 101 that follows, and it
takes no space in the file.

**Compare with a threshold.** The file names a feature and a number, and B is used
where the feature is greater than the number. The feature says where the pixel is or
what surrounds it: the column, the row, their sum or difference, L, U, the
difference between L and U, or the range of L, U and D. The built-in horizontal
image, for example, was made by copying from the left in its upper half and from
above in its lower half. The encoder finds exactly that: B where the row is greater
than 31.

**Ask a network.** It has two inputs, four hidden units and one output, and it sees
only the position of the pixel:

```text
h[j]  = max(0, wx[j] * x + wy[j] * y + 8 * b[j])
score = 64 * output_bias + sum(v[j] * h[j])
```

B is used where the score is positive. x and y are scaled to run from −16 to 16,
whatever the size of the image. Each hidden unit is zero on one side of a straight
line and grows on the other, so four of them can outline a rough shape. The 17
weights are whole numbers from −8 to 7. They need four bits each, or nine bytes in
all. Whole numbers also keep the decoder in step: with floating point, another
machine might round a score differently, pick the other rule, and misread the rest
of the file.

The vote can be combined with either of the others. If it is won by more than three
bits, it counts. If it is closer, the threshold or the network decides.

Together with some simpler ways to store an image, that makes nine **modes**. The
header says which one a file uses.

| Mode | Name | Contents | Who chooses between A and B |
|---:|---|---|---|
| 0 | Raw | The pixels as they are | |
| 1 | zlib | The pixels, compressed by zlib | |
| 2 | zlib on residuals | The median's residuals, compressed by zlib | |
| 3 | One rule | Rice codes | Nobody, A is used everywhere |
| 4 | One threshold | Rice codes | A threshold |
| 5 | Local | Rice codes | The neighbors |
| 6 | Local + threshold | Rice codes | The neighbors, or a threshold if the vote is close |
| 7 | Network | Rice codes | A network |
| 8 | Hybrid | Rice codes | The neighbors, or a network if the vote is close |

zlib is a general-purpose compressor that uses the same method as gzip and PNG. It
finds stretches of bytes that occur again, which the rules cannot do. That makes it
the best mode for the built-in heart, with its long stretches of black, and for the
rings, whose lower half repeats the rows of the upper half. Raw is for noise, which
no mode can shrink. Thanks to it, no file is more than 10 bytes larger than its
pixels.

## 5. Restore the image

In modes 3 to 8, the decoder repeats one loop:

```text
for each pixel, row by row:
    rule       = A or B, chosen as described above
    prediction = the rule's prediction from L, U and D
    residual   = the next code in the file, read with the rule's k
    pixel      = prediction + residual, modulo 256
```

Every restored pixel helps to predict the next ones and to choose their rules. The
encoder runs the same loop, except that it writes a code where the decoder reads
one. Both call the same `choose_rule()` and `predict()` in [enl.c](../src/enl.c), so
they cannot disagree.

The price is that one damaged bit can spoil everything after it. The decoder
therefore computes the checksum of the restored pixels. It rejects the file if that
differs from the one in the header, or if any bits are missing or left over.

## 6. Find the smallest file

The decoder follows the file. The encoder has to find the best one to write, and
that is most of the work. [enl_search.c](../src/enl_search.c) looks for the best
settings of every mode and keeps the smallest file.

**One table makes the search affordable.** Nothing is lost, so predictions always
start from the original pixels, whichever rules wrote them. What a rule costs at a
pixel therefore never changes. The encoder works out the cost of all 40 rules at
every pixel once, and after that, trying two rules together only means adding up
numbers from the table. That is fast enough to try all 780 pairs with every feature
and every threshold, so modes 3 to 6 always get their best settings.

**The network has to be trained.** It is trained on the one image being compressed,
and belongs to that file alone. Its weights can be set in about 3 × 10²⁰ ways, too
many to try them all. Training it differs from training the other networks in this
repository:

- The loss is the size of the file. A wrong choice that wastes 13 bits counts
  thirteen times as much as one that wastes a single bit.
- The loss moves in whole bits, so it has no gradient, and backpropagation cannot
  help. Instead, the encoder tries all 16 values of one weight, keeps the best, and
  moves on to the next. It goes through all 17 weights up to four times.
- This can get stuck, so it starts four times from different random weights. For one
  pair of rules on the circle, the four starts in mode 7 led to files of 1,876,
  3,035, 3,437 and 2,192 bytes. The random numbers are the same in every run, so an
  image always gives the same file, as long as the version of zlib is the same too.

**Training is skipped where it cannot win.** The encoder first pretends that a
network makes the best choice at every pixel it decides, and works out the size of
that file. No real network can beat it. For the heart, that file would have 292
bytes in mode 7 and 333 in mode 8. zlib needs only 257, so `compress` does not train
at all. Where a network could win, the encoder trains one for each of the most
promising pairs of rules, eight at most. That is a shortcut, so modes 7 and 8 may
miss their best settings.

Before it saves anything, the encoder decodes the best file of each mode and
compares every pixel with the original.

## 7. What does the network add?

Not much. On the circle, it makes the codes 11 bytes shorter than the neighbors'
vote does alone. Its weights take 9 bytes, so the file gets 2 bytes smaller. On the
other seven built-in images it saves nothing, and the encoder leaves it out.

In the circle's file, the neighbors settle 3,539 of the 4,096 pixels, and the
network gets the 557 where the vote is close. `#` stands for copying from the left
and `.` for copying from above, at every second column and every fourth row:

```text
What the network says               What the file uses
....############################    ................................
....############################    ................................
.....##########################.    ...........#########.#..........
.....#########################..    .........################.......
.....#######################....    .......####################.....
.....######################.....    .....######################.....
.....####################.......    .....#######################....
.....###################........    #....#######################....
.....#################..........    .....#######################....
.....################...........    .....#######################....
.....##############.............    ......######################....
.....#############..............    ......#################.##......
........########................    ........################........
............###.................    ............##########..........
................................    ................................
................................    ................................
```

The image was made by copying from the left inside the circle and from above outside
it, with some noise added. The network has only a crude idea of that shape. This
does no harm, because it was trained only for the pixels it decides, and nobody asks
it about the others.

[LOSSLESS.md](LOSSLESS.md) has the results for the other images.

## Where to read next

| Question | Source |
|---|---|
| How does the decoder predict a pixel and choose its rule? | [enl.c](../src/enl.c) |
| How are residuals packed into bits? | [enl_rice.c](../src/enl_rice.c) |
| How does the encoder find good settings and train the network? | [enl_search.c](../src/enl_search.c) |
| What does a file in each mode look like? | [test_enl.c](../tests/test_enl.c) has one for each, and damaged ones that must be rejected. |
| What is the exact format? | [LOSSLESS.md](LOSSLESS.md) |

To see how each mode does on your own image, run
`enen_gate probe image.pgm image.enl`.
