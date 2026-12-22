# Notes

## Follow-ups

### Quantization-aware training for 4-bit storage

**Problem.** Rounding a trained network to 4 bits after training destroys most
of what it learned. Each weight matrix or bias vector gets one scale and only
15 integer levels. Measured on a 32×32 photo with the 881-parameter network
`14 → 24 → 20 → 1`:

| Saved as | MSE |
|---|---|
| 64-bit doubles (as trained) | 0.00017 |
| 8-bit integers | 0.00026 |
| 6-bit integers | 0.0016 |
| 4-bit integers | 0.035 (0.020 in the browser build) |
| 4-bit, one scale per neuron | 0.019 |

Finer scales alone do not rescue 4 bits, and 8 bits is the practical floor for
post-training rounding today. The image page shows this directly: the trained
network looks right, and the saved 4-bit file does not.

**Idea.** Train the network while it experiences the rounding, so it learns
weights that survive it:

- Keep full-precision "master" weights in doubles.
- For each training step, round the master weights to the target precision,
  run the forward and backward passes with the rounded weights, and apply the
  update to the master weights (the straight-through estimator).
- Possibly only for the last part of training: train normally, then fine-tune
  with rounding for the final epochs.

This can live outside [nn.c](../src/nn.c). Before each step, copy the rounded
master weights into the network and let `backward_pass()` update them. Then add
the change it made to the master copy. Rounding every parameter once per
sample costs about as much as a forward pass, so expect training to take
roughly twice as long.

**Measure.** Compare file MSE at 4 and 3 bits, with and without
quantization-aware training, on the heart and on a detailed photo. Check
whether the digit classifier holds its accuracy at 3 bits. Today, rounding
after training costs about 5 points of accuracy at 3 bits and is fine at 4.

**Page.** Add a "train for the chosen precision" option to the image page,
next to the weight precision setting.
