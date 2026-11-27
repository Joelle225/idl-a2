# Report notes: Text-to-Image RNN (Task III)

Working notes for the report. Results from the final training run will be added to the **Results** section later.

## To do

- [ ] Combine my notebook and my teammate's notebook into one
- [ ] Export the notebooks to `.py` files
- [ ] Make the Overleaf project
- [ ] Draft the report as bullet points for each section I have to write
- [x] Fill in the results from the 50/50, 100-epoch run (section 8 and the Text2Image row in 6b)
- [x] 2.5: run the depth grid (notebook section IV) and fill in section 12
- [ ] 2.5: check with the teammate that their split call matches ours (11.2)

---

## 1. Task

- **Input:** a text query of 5 characters such as `"53+25"` or `"5+57 "`, padded on the right with spaces. It is one-hot encoded over 13 characters (`0-9`, `+`, `-`, space), giving a tensor of shape `(5, 13)`.
- **Output:** a sequence of 3 images, each 28×28 (`(3, 28, 28)`), showing the answer padded on the right, e.g. `"78 "` or `"-22"`.
- **Targets:** each answer character is a **randomly chosen** MNIST image of that digit. `-` comes from 50 synthetic OpenCV images and a space is an all-black image. Pixels are scaled to [0, 1].
- **Data:** 20,000 queries (every pair of integers 0–99 with `+` and `-`), split 80/20 into train/test (`random_state=42`).

## 2. Architecture (`Text2ImageRNN`)

This is the text-to-text model with its output layer replaced by an image decoder.

| Part | Layer | Output shape | Params |
|---|---|---|---|
| Encoder | `LSTM(13 → 256)`, keeps the last hidden state as the context vector | `(B, 256)` | 277,504 |
| Repeat | context repeated for T = 3 output steps | `(B, 3, 256)` | 0 |
| Decoder | `LSTM(256 → 256)` | `(B, 3, 256)` | 526,336 |
| Projection | `Linear(256 → 64·7·7)`, reshaped to a feature map | `(B·3, 64, 7, 7)` | 805,952 |
| Upsampling | ReLU → `ConvTranspose2d(64→32, k=4, s=2, p=1)` → BatchNorm → ReLU | `(B·3, 32, 14, 14)` | |
| Upsampling | `ConvTranspose2d(32→1, k=4, s=2, p=1)`, outputs logits | `(B·3, 1, 28, 28)` | 33,377 (both) |
| Output | reshaped back | `(B, 3, 28, 28)` | |
| **Total** | | | **1,643,169** |

Points to mention:
- **The image decoder is shared across the 3 time steps.** The batch and time dimensions are merged (`B·3`), so the same ConvTranspose stack draws every character. Which character to draw is decided entirely by the decoder LSTM's hidden state at that step.
- **ConvTranspose2d upsampling:** with kernel 4, stride 2 and padding 1, each layer exactly doubles the spatial size: out = (in − 1)·2 − 2·1 + 4 = 2·in. So 7 → 14 → 28.
- **Most parameters (~49%) are in the projection layer** (`Linear 256 → 3136`), not in the recurrent parts.
- **The decoder gets the same input at every step** (the repeated context). Its position in the answer (1st, 2nd or 3rd character) comes only from the LSTM's internal state. There is no teacher forcing and the previous output is not fed back in, same as the provided text-to-text model.
- **Information bottleneck:** the whole query is compressed into one 256-dimensional vector before decoding. This is the same as in Task I.

## 3. Training setup

- **Loss:** `BCEWithLogitsLoss`, a per-pixel binary cross-entropy averaged over all 3×28×28 pixels. Targets are in [0, 1], so each pixel is treated as a Bernoulli probability. Applying the sigmoid inside the loss is numerically more stable than a sigmoid layer followed by `BCELoss`. MSE would have been a reasonable alternative (see caveat 4.1).
- **Optimiser:** Adam, lr = 1e-3, batch size 128.
- **Epochs:** 20 in the draft; the final run uses: `TODO`.
- **Test-set monitoring:** test BCE is computed every epoch but is not used for early stopping or model selection.
- **Inference:** `torch.sigmoid(logits)` gives pixel intensities for display.

## 4. Caveats and things worth discussing

### 4.1 The model learns an "average digit", which makes outputs blurry
The target images are random MNIST samples, so one query (`"53+25"`) can correspond to many valid target images of "78". A model trained with a per-pixel loss (BCE or MSE) gives no output noise or randomness, so the loss-minimising output is the **pixel-wise mean** of all handwritten versions of that digit. That mean is a blurry, average-looking digit. This is a property of the setup, not a bug, and training longer won't fix it.
- **This also means the model's output has no variety:** the same query always produces exactly the same images.
- **Possible fixes (beyond scope):** a probabilistic generator such as a conditional VAE or GAN, or diffusion, which samples one specific handwriting style instead of averaging. Alternatively, a fixed template image per digit as the target, which would make the mapping deterministic and the outputs sharp.

### 4.2 The loss value is hard to interpret
- The test BCE plateaus at a **non-zero floor**, because even a perfect "average digit" differs from any particular random target image.
- A low BCE does **not** prove the right digit was drawn. An image that draws a wrong digit in the right place can score a similar loss. Most pixels are black, so getting the background right already lowers BCE a lot.
- This is why a classifier-based evaluation was added (see 5).

### 4.3 Generalisation and the train/test split
- The split uses the same `random_state=42` and the same number of samples (N = 20,000) as the notebook's starter Text2Text cell (80/20), so it assigns the same test queries. **However, the teammate's 2.2/2.3 results use 50/50 splits**, so those test sets differ from ours (see 6b).
- **Possible overlap between train and test:** `a+b` and `b+a` have the same answer, and are probably split randomly between train and test. A test query is therefore often not a "new" problem. Some of the test performance may come from memorising the answer of the swapped query rather than learning to add. This applies to all three tasks and is worth one sentence.
- The answer images for each query are drawn **once** when the dataset is created and stay fixed during training. The model could in principle memorise specific training images. Test images are different random samples, so this shows up as a gap between train and test loss.

### 4.4 Reproducibility
- `train_test_split` is seeded, but `np.random` (used to pick MNIST samples in `create_data`) and `torch` (weight initialisation, data order) are **not**. The dataset images, the trained model and the evaluation numbers will vary slightly between runs.
- If needed, add `np.random.seed(...)`, `random.seed(...)` and `torch.manual_seed(...)` at the top, and report the seed. Otherwise mention that the results come from a single run.

### 4.5 BatchNorm detail
The BatchNorm in the decoder normalises across all `B·3` images in a batch. That includes the blank images (padding spaces), which are common because 2-digit answers are common. This is fine, but it means the batch statistics are a mix of "draw a digit" and "draw nothing".

## 5. Evaluation method (helper classifier)

- **Why:** see 4.2. We want to know whether the generated images show the **correct characters**, which pixel loss can't tell us.
- **How:** a small CNN (`CharClassifier`: Conv32 → pool → Conv64 → pool → FC128 → 13 classes, 422,029 parameters) is trained for 3 epochs on the **real** answer-character images from the **training split only**. No test images are used, so nothing leaks from the test set. The classifier then reads each generated image as a character. We report:
  - **Character accuracy:** the fraction of the 3 × N_test generated characters classified as the true character.
  - **Sequence accuracy:** the fraction of answers where all 3 characters are correct. This is the same metric as in Task I, so the results can be compared directly.
- **Sanity check:** the classifier's accuracy on real test answer images (~98.5% in the draft run). This is the upper limit of what the metric can measure.
- **Background:** using a classifier trained on real data to judge generated samples is standard practice. Inception Score and FID both use a pretrained Inception-v3 network, and AC-GAN (Odena et al., 2017) checks whether generated samples are recognised as their intended class.

### Caveats of this evaluation
- **It is a proxy:** it measures whether the digits can be recognised, not image quality, sharpness or variety.
- **Distribution shift:** the classifier never saw blurry images during training. Generated "average" digits are out of distribution, and the classifier may read them confidently but wrongly. Ambiguous blobs tend to be read as 8, 3 or 9. This can lower the accuracy (a correct but blurry digit gets misread) or raise it (a vague blob happens to be read as correct).
- The classifier is only as good as its ~1.5% error on real images. That error is small, but it slightly lowers the sequence accuracy.
- **Character accuracy is inflated by easy positions:** blank padding and the `-` sign are much easier to generate and classify than digits. Consider also reporting **accuracy per position** or **digits-only accuracy** (computed for the 50/50 run in `t2i_5050_100ep_eval_recovered.txt`; not yet in the notebook).

## 6. Preliminary observations (draft run: 80/20 split, 20 epochs = 2,500 updates)

**Superseded by the final run (section 8).** The draft was **undertrained**: with 7,900 updates, sequence accuracy rose from 8% to 78%. Keep this section only as the "early in training" comparison point.

- Test BCE: 0.2114 after epoch 1, then ~0.176 by epoch 20. It had mostly flattened by epoch ~15.
- Helper classifier on real test images: 98.50% character accuracy.
- Generated test images: **60.17% character accuracy, 8.15% sequence accuracy**.
- After 2 epochs the model drew almost only blurry "8"-like blobs (38.9% character accuracy, 0.5% sequence accuracy). Structure is learned before digit identity.
- **Qualitative (sample grid):**
  - **Structure is learned well:** the `-` sign for negative answers, the answer length (blank third position for 2-digit answers) and the leading `1` of 3-digit sums are almost always correct and fairly sharp.
  - **Digit identity is learned less well:** the digits in the middle and last positions are blurry and often look like an average of several digits.
  - Errors in the sample readouts were often in the **last digit** with the first digit correct, e.g. `53+25`: `73` vs `78`, `69+51`: `129` vs `120`, `59-81`: `-23` vs `-22`. The last digit of a sum depends on both operands' last digits; confirm this with per-position accuracy before claiming it.
- **Comparison with Text2Text:** see section 6b.

## 6b. Comparison with the teammate's Text2Text (2.2) and Image2Text (2.3) results

Teammate's setup: a random split with seed 42 and **equal weight updates (7,900)** for every run. A fixed number of epochs is unfair when training-set sizes differ.

| Model | Split | Params | Updates | Test char acc | Test seq acc |
|---|---|---|---|---|---|
| Text2Text | 50/50 | 807,181 | 7,900 | 0.993 | 0.979 |
| Text2Text | 25/75 | 807,181 | 7,900 | 0.976 | 0.932 |
| Text2Text | 10/90 | 807,181 | 7,900 | 0.758 | 0.390 |
| Image2Text | 50/50 | 1,130,573 | 7,900 | 0.877 | 0.692 |
| **Text2Image (ours)** | 50/50 | 1,643,169 | 7,900 | 0.924 (via checker CNN) | 0.782 (via checker CNN) |
| **Text2Image (ours), continued** | 80/20 | 1,643,169 | 7,875 | 0.977 (via checker CNN) | **0.931** (via checker CNN) |

*Note:* the two Text2Image rows were scored by different checker CNNs. Under one consistent evaluation (section 10), they are 0.766 vs 0.892 sequence accuracy: the same ~12-point improvement.

**Comparability caveats:**
- Our draft used an **80/20 split**: 125 updates/epoch, so 20 epochs = 2,500 updates and **~63 epochs ≈ 7,900 updates**. The test sets also differ. For a strictly fair row, rerun with `test_size=0.5` and 100 epochs (7,900 updates, ~20 min on CPU).
- Teammate: learning "stays low for a while, then jumps". A run with too few updates may not have reached the jump yet. Check that our test loss has flattened before blaming the architecture.
- Our metric goes through the checker CNN (~1.5% error per character on real images), so our full-answer accuracy can't go much above about 95%.

**Update after the final run:** the last-digit "blob" from the 20-epoch draft was **mostly undertraining**, consistent with the teammate's "stays low, then jumps". With equal updates (7,900), Text2Image reaches 78.2% sequence accuracy, between Image2Text (69.2%) and Text2Text (97.9%). The last digit is still the weakest position: units digit 83.3% vs 92–94% for the other positions. The points below still explain why the **remaining** gap exists and why learning is slower, but they no longer explain a failure to learn the last digit at all.

**Interpretation, i.e. why the last digit is hardest and learning is slower (originally written for the 20-epoch blob):**
- Our encoder and decoder LSTMs are **identical** to Text2Text's. Text2Text's 807,181 params = our encoder (277,504) + decoder (526,336) + `Linear(256→13)` (3,341). Text2Text reaches 97.9% full-answer accuracy, so **the bottleneck can carry the exact last digit**. The arithmetic is learnable with this architecture.
- So the main cause is the **weak supervision signal from pixel BCE**. A wrong digit costs only a few hundred pixels' worth of small differences. That is small compared with the blank background, sign and answer length, and the random target handwriting adds noise on top. When the model is uncertain, the loss-minimising output is a mix of the candidate digits' average shapes. A blob that barely changes between queries means the model is close to the overall average of all 10 digits, i.e. it hasn't learned that position.
- **The last digit is the hardest part even with a strong signal.** In Text2Text, 76–90% of wrong answers are off by exactly 1 or 10 (one digit wrong). The last digit, (a mod 10 ± b mod 10) mod 10, jumps between neighbouring queries, whereas the sign, length and first digit follow the size of the answer smoothly. Text2Text gets past this with cross-entropy; our model can't with pixel BCE.
- **Mirror image of Image2Text:** there, the CNN learned digits only through the final answer, and image *reading* was the bottleneck (≈ p⁴ → ~91% per digit). Here, digits are learned only through pixel matching, and image *drawing* is the bottleneck. In both, the arithmetic core works and the image side is the weak link.

**Experiments that would test this (if time allows):**
- **Extra cross-entropy loss:** add `Linear(256→13)` on the decoder's hidden states, trained with cross-entropy alongside the BCE. If the last-digit blobs turn into correct digits, the weak signal was the cause.
- **Pre-trained start:** initialise our encoder and decoder from a trained Text2Text model and train only the image decoder at first.

## 7. Practical notes

- **Hardware:** the installed PyTorch (`2.15.0+cu132`) has no kernels for the Quadro P1000 (compute capability 6.1). Using CUDA gives `AcceleratorError: CUDA error: no kernel image is available for execution on the device` / cuDNN errors. Solutions: run on CPU (`device = torch.device('cpu')`), use a GTX 1660 Super (compute capability 7.5, supported), or install a cu126 build of PyTorch.
- **CPU training time:** ~12.7 s per epoch on a 12-core CPU, so ~11 min for 50 epochs and ~45 min for 200 epochs.
- Training for many more epochs is unlikely to change the results much (see 4.1). A lower learning rate or a learning-rate scheduler would probably be more useful than extra epochs.

## 8. Results (final run: 50/50 split, 100 epochs = 7,900 updates)

> Training continued with an 80/20 split; that run is clearly better. See **section 10**.

Raw numbers: `t2i_5050_100ep_eval_recovered.txt`.

- **Setup / runtime:** 50/50 split (`random_state=42`), 100 epochs, batch 128, 7,900 updates. CPU, 18:05 training time. Weights and history are in `t2i_5050_100ep.pt` (**epoch-100 weights only**).
- **BCE:** final train 0.1306 and final test 0.1986. **Minimum test BCE was 0.1677 at epoch 60**, after which test BCE rises while train BCE keeps falling. Figure: `loss-plot-t2i5050.png`.
- **Checker CNN on real test images:** 97.80% character accuracy (per position 97.6 / 97.2 / 98.6%). This sets the ceiling on what the metric can show.
- **Generated test images:** **92.36% character accuracy, 78.19% sequence accuracy.**
  - Per position: 92.7 / 90.0 / 94.4%. Digits only: 89.4%. **Units (last) digit: 83.3%**, the weakest; only 0.2% of units digits are read as blank.
  - Addition 83.7% vs **subtraction 72.6%** sequence accuracy. Subtraction is harder, matching the teammate's Text2Text finding.
- **Generated train images:** 97.55% character accuracy, 92.75% sequence accuracy. That's a train/test gap of ~15 points in sequence accuracy, so the model memorises part of the training set (as Image2Text does).
- **Figures:** `gen-sequences-5050split.png` (final) and `gen-sequences-8020split.png` (80/20, 20 epochs; the loss plot `loss-plot-t2i8020.png` belongs to the same run) for a before/after comparison. In the final grid, the digits are recognisable and mostly correct, though still soft (handwriting averaging, 4.1). In the 20-epoch grid, the sign, length and leading `1` are right, but the last digit is a near-identical blob in every row.

**Partial data: 80/20 split, 50 epochs (6,250 updates).** Only the 10 sample readouts were kept (`t2i_8020_50ep_sample_readouts.txt`); the weights and aggregate accuracies were not saved. All 10 were wrong, and the readouts often show the **last digit (sometimes the middle one too) read as blank**, e.g. `53+25 → '1  '`, `5+57 → '   '`. The same 10 queries are 8/10 correct in the 50/50 run. Don't draw conclusions from 10 samples; the planned 80/20 rerun replaces this.

**Points for the discussion:**
- **Rising test BCE ≠ worse digits.** Test BCE goes up after epoch 60, yet the epoch-100 model reaches 78% sequence accuracy with clearly drawn digits. Likely reason: as outputs get sharper and more confident, every pixel where the model's stroke differs from the random target handwriting costs more. So BCE punishes sharpness even when the digit is right. This is another sign that pixel loss is a poor metric here (4.2). *Caveat:* only the epoch-100 weights were saved, so we can't check whether epoch 60 had higher or lower accuracy. Say so in the report.
- **Ranking with equal updates:** Text2Text 97.9% > **Text2Image 78.2%** > Image2Text 69.2%. Generating digits worked better than reading them in this setup, though the metrics differ: ours goes through a checker CNN, theirs is exact text matching.
- **Remaining gap to Text2Text:** part of it is the checker's own error (sequence-accuracy ceiling roughly 93–94%). The rest is the weaker pixel-loss signal and the hard units digit (6b).

**Data caveat:** the evaluation was recovered after the run. The dataset was regenerated with new random MNIST answer images and the checker CNN retrained. Queries, labels, split and model weights are identical, so the generated images are the same. Only the checker can differ slightly between retrainings.

## 9. Possible improvements (for the discussion section)

- **Probabilistic decoder** (conditional VAE or GAN) for sharp, varied handwriting.
- **Fixed target per digit** for a deterministic mapping and sharp outputs, which shows that the blurriness comes from the random targets.
- **Autoregressive decoding** with teacher forcing (feeding the previous character back into the decoder) or **attention** over the encoder outputs to ease the single-vector bottleneck.
- **Training the image decoder in two stages:** first train the decoder as an autoencoder or digit-conditional generator, then attach the RNN to it.
- **Wider or deeper ConvTranspose stack**, or adding a perceptual or classifier-based loss term so the model is rewarded for recognisable digits rather than pixel matches.
- **Learning-rate scheduling** and early stopping on a validation split taken from the training set, instead of watching the test set.

---

## 10. Continued training: 80/20 split, 63 epochs (7,875 updates)

**Why this run:** to test the split while keeping the amount of training equal. 80/20 has 125 updates/epoch, so 63 epochs ≈ 7,875 updates, about the same as the 50/50 run's 7,900. The **training-set size** is the main thing that changes (10,000 → 16,000 queries), and with it how often each query is seen (100× → 63×).

Files:
- Checkpoint: `t2i_8020_63ep.pt` (weights + history)
- Loss plot: `loss-plot-t2i8020-63e.png`
- Sample grid: `gen-sequences-8020split63e.png`
- Notebook printout: `t2i_8020_63e_sample_readouts.txt`
- Consistent comparison of both runs: `t2i_eval_both_runs_consistent.txt`

### Results (notebook evaluation, the run's own reported numbers)
- **Runtime:** 13:30 on CPU (12.9 s/epoch).
- **BCE:** final train 0.1512 and final test 0.1639. **Minimum test BCE 0.1606 at epoch 44**, then a slight rise (+0.003). That's much milder than the 50/50 run's rise from 0.168 to 0.199.
- **Checker CNN on real test images:** 98.62%.
- **Generated test images: 97.68% character accuracy, 93.12% sequence accuracy.** The same 10 sample queries are **10/10 correct**, including all last digits. The 50/50 run got 8/10.

### Consistent comparison of the two runs
Both checkpoints were scored on one regenerated dataset, with the checker trained on each run's own training split, repeated over 3 checker seeds. Values are mean ± std in %.

| Metric | 50/50, 100 ep | 80/20, 63 ep | Change |
|---|---|---|---|
| Test char acc | 91.74 ± 0.30 | 96.28 ± 0.25 | +4.5 |
| **Test seq acc** | 76.60 ± 0.75 | **89.15 ± 0.80** | **+12.6** |
| Digits-only acc | 88.55 ± 0.42 | 94.82 ± 0.35 | +6.3 |
| **Units (last) digit acc** | 82.39 ± 0.44 | **92.48 ± 0.48** | **+10.1** |
| Position 1 / 2 / 3 | 91.9 / 89.5 / 93.9 | 94.6 / 95.6 / 98.6 | |
| Seq acc, addition | 81.55 ± 0.79 | 93.63 ± 0.49 | +12.1 |
| Seq acc, subtraction | 71.57 ± 0.78 | 84.70 ± 1.28 | +13.1 |
| Train seq acc | 90.79 ± 0.74 | 91.66 ± 0.55 | |
| **Train − test gap (seq)** | **14.2** | **2.5** | |
| Checker on real test images | 98.04 | 98.22 | |

### Points for the discussion
- **The last digit is learned.** Units-digit accuracy rose from 82% to 92%, and the sample grid shows clearly correct last digits. The earlier "average blob" was undertraining (20-epoch draft) and then overfitting (50/50 run), **not** a fundamental limit of the pixel loss.
- **More training data, not more updates, made the difference.** With equal updates, going from 10k to 16k training queries cut the train/test gap from 14 points to 2.5. This matches the teammate's Text2Text split experiment (50% → 25% → 10% training data: 97.9 → 93.2 → 39.0% sequence accuracy) and memorisation in Image2Text. With fewer distinct queries, the model memorises answers instead of learning the arithmetic. The 50/50 run also saw each query 100× vs 63×.
- **The arithmetic gets harder in the same order as before:** subtraction is still harder than addition (84.7 vs 93.6%), and the units digit is still the hardest digit. Position 1 is now the weakest position (94.6%): it holds the sign, the leading `1` or the first digit, depending on the answer.
- **Test BCE again bottoms out before the final epoch (44 of 63)** while accuracy is high at epoch 63. This adds to the point that BCE is a poor guide here (section 8). Only the final weights were kept, so accuracy at epoch 44 is unknown.
- **The checker metric depends on the checker:**
  - The **same 80/20 weights** score 93.12% (notebook) vs 89.15% (consistent evaluation). The checkers were trained on different random answer images.
  - Over the checker's random seed alone, the spread is only ±0.8 points. So the larger variation comes from which handwriting samples the checker was trained on.
  - **In the report:** give the notebook number as the result, and use the consistent evaluation for comparing runs. Mention the ~4-point uncertainty of the metric.
- **Comparison with the teammate is not 1:1:** our best run uses an 80/20 split, theirs 50/50. Our 50/50 run (76.6–78.2%) is the like-for-like comparison with Text2Text 97.9% and Image2Text 69.2%. An 80/20 Text2Text run would be needed to compare our best model fairly.

---

# Part 2.5: Multi-layer architectures (stacked LSTM encoder)

Assignment text: *"Experiment with stacking multiple recurrent layers (num_layers=2 in nn.LSTM) in the encoder and examine how depth impacts representation learning and generalization."*

Notebook: section **IV** (cells after the Text2Image evaluation). Outputs are written to the project folder:
- `t2t_depth_runs/`: one checkpoint per run (weights, learning curve, final metrics, config)
- `t2t_depth_summary.md`: generalisation table
- `t2t_depth_learning_curves.png`: learning curves
- `t2t_depth_probes.md` and `t2t_depth_probes.png`: probe results

## 11. Experiment design and the reasons behind each choice

### 11.1 Model: Text2Text with a stacked encoder (`Text2TextDeepRNN`)
- **Which model:** Text2Text, not Text2Image or Image2Text.
  - It is cheap to train and scored **exactly** (no checker CNN with its ~4-point uncertainty, see section 10).
  - The teammate's 2.2 results give 1-layer reference numbers with the same protocol.
  - In Image2Text, the CNN's digit reading is the bottleneck (2.3), so an encoder-depth effect would be hidden.
- **Only the encoder changes:** `nn.LSTM(..., num_layers=L)`. The decoder (1-layer LSTM), output layer, hidden size (256) and optimiser are identical. With `L=1` the model is exactly the starter `Text2TextRNN` (807,181 parameters).
- **How stacking works:** layer 1 reads the one-hot characters. Layer 2 reads the **sequence of layer-1 hidden states** (all 5 time steps), not the characters. Each extra layer adds another processing stage between reading the query and producing the context vector.
- **Only the top layer feeds the decoder:** with `num_layers=2`, `h_n` has shape `(2, B, 256)`, with one final state per layer. The decoder gets **only the top layer's state** `h_n[-1]` (this is the standard choice). The starter code's `h_n.permute(1, 0, 2)` would give `(B, 2, 256)` and after `repeat` a 6-step decoder input, which crashes the loss on a shape mismatch. That's why the forward pass was rewritten. The cell state `c_n` is not passed on, same as the starter model.
- **No dropout between layers** (`dropout=0`, PyTorch's default). `nn.LSTM`'s `dropout` only acts *between* stacked layers, so turning it on would change two things at once (depth and regularisation). It could be a follow-up experiment.

### 11.2 Training protocol (matches 2.2/2.3)
- **Same number of weight updates for every run: 7,900**, the teammate's protocol. With a fixed number of epochs, smaller training sets would get fewer updates; the teammate showed this distorts results (25% split: 12% vs 93% test sequence accuracy).
  - Implemented as a loop over **steps** that stops at exactly 7,900, rather than a number of epochs. The teammate used whole epochs (e.g. 198 epochs at 25% = 7,920 updates). The difference is under one epoch.
- Adam, lr 1e-3, batch 128, cross-entropy over the 3 output characters, as in the starter code.
- **Train/test split:** `train_test_split(all_idx, test_size=1-train_frac, random_state=42)`. The split is **the same for every seed and depth**, so models are always compared on identical test queries.
  - **Check with the teammate** that this is the same call they used. If so, our 1-layer numbers should land close to theirs (50%: 0.979, 25%: 0.932, 10%: 0.390), which is a useful sanity check.

### 11.3 Grid: depth {1, 2} × training fraction {50, 25, 10%} × 3 seeds = 18 runs
- **Why rerun 1-layer instead of reusing the teammate's numbers:**
  1. **Seeds.** The teammate has one run per setting, and learning "stays low, then jumps" at a seed-dependent moment. A single run can't separate a depth effect from luck.
  2. **The trained weights** are needed for the probes (11.5).
  3. **Identical code**, so `num_layers` is the only difference.
- **Seeds 0, 1, 2** control the weight initialisation and the order of training batches (`torch.manual_seed`, a seeded `DataLoader` generator). The split stays fixed (`random_state=42`).
- **Why these training fractions:** the teammate found 50% and 25% **generalise** (98% / 93%) while 10% **memorises** (39%). Depth is most likely to matter at 10%: an extra layer might help find the arithmetic rule, or make memorising even easier.
- **Not done (time):** 3 layers, and a wider 1-layer control with matched parameters (see 11.6).

### 11.4 Generalisation metrics
- Final **train and test** character accuracy and full-answer (sequence) accuracy.
- **Generalisation gap** = train − test sequence accuracy. This is the memorisation measure.
- **Learning curve:** test sequence accuracy logged every 100 updates (79 points per run), plotted as mean over seeds with the min–max range shaded.
- **Jump step:** the first logged update at which test sequence accuracy reaches **50%**. This measures *when* the model starts to really solve the task. Deeper LSTMs are often slower to get going, and this shows that. "Never" means the run didn't reach 50% within 7,900 updates (expected at 10%).
- Reported as **mean ± std over 3 seeds**.

### 11.5 Representation metrics: linear probes
- **Question:** what does the encoder's final hidden state (the context vector) contain, and does depth change it?
- **Method:**
  1. For each trained model, collect the **final hidden state of each encoder layer** for 5,000 *test* queries of that run's split. Test queries avoid states the model memorised.
  2. Train a **logistic-regression probe** (standardised features, sklearn) on half of them and measure its accuracy on the other half (stratified split, `random_state=0`).
- **Why a linear probe:** it can only read information that's already there in a simple form. It can't do the arithmetic itself, the way a bigger network could.
- **Probe targets (8):**
  - *Input facts:* operator; tens and units digit of *a*; tens and units digit of *b*.
  - *Computed facts:* answer sign; answer tens digit; answer units digit. For |answer| ≥ 100, the tens digit is (|ans| // 10) mod 10.
- **Layers probed:**
  - 1-layer model: layer 1 (= the context vector).
  - 2-layer model: layer 1 **and** layer 2. Only layer 2 is fed to the decoder; layer 1 shows what the first stage computes.
- **Baseline: untrained (randomly initialised) encoders** of both depths, top layer only. An LSTM's final state already reflects the *last* characters it read even without training, so some facts are readable without any learning. Only accuracy **above** this baseline counts as learned.
  - The smoke test showed this clearly: *b*'s units digit, the last character, is ~100% readable from an untrained encoder.
- **Chance levels:** 50% for operator and sign; ~10% for digits. The class distributions aren't perfectly uniform; e.g. the answer tens digit is skewed, so compare against the untrained baseline rather than exactly 10%.
- **How to read the results:**
  - If, in trained models, **computed facts** (answer digits) become readable above the baseline, the encoder already does part of the arithmetic.
  - If **only input facts** are readable, the encoder mostly stores the query and leaves the arithmetic to the decoder.
  - Compare 1-layer vs 2-layer (layer 2), and layer 1 vs layer 2 within the 2-layer model.

### 11.6 Limitations and caveats to mention
- **Depth and size are confounded:** the second encoder layer adds **526,336 parameters** (807,181 → 1,333,517, +65%). Any effect could come from the extra capacity, not depth as such. A matched control would be a 1-layer encoder with a larger hidden size (~360). But that also changes the decoder's input size, so it was left out for time.
- **One fixed training budget** (7,900 updates). A deeper model that starts learning later might catch up with more updates. The learning curves show whether it was still improving at the end.
- **3 seeds** give a rough spread, not a significance test.
- **Probe results depend on the probe:** a linear probe measures what is *linearly* readable. Information stored non-linearly would be missed. The probes use 5,000 test queries of each run's own split, so the probe data differs between splits; compare **within** a split.
- Only the final hidden state `h` is probed, not the cell state `c` or the states at earlier time steps.

### 11.7 Implementation details
- **Resumable:** `run_or_load` saves each finished run to `t2t_depth_runs/t2t_L{layers}_train{pct}_s{seed}.pt` and loads it instead of retraining. An interrupted grid can be restarted without losing finished runs (lesson learnt from the Text2Image runs).
- **Timing cell:** the most expensive configuration (2 layers, 10% training, because it has the largest test set to evaluate every 100 updates) runs first. It is saved, so the grid doesn't repeat it.
- **Smoke-tested:** every new cell ran end to end with a 200-update budget before the real runs.
- **Timing (CPU):** one 2-layer, 10% run (the most expensive configuration): **4.1 min** (measured outside the notebook, peak memory ~2.8 GB including data creation). Full grid: **at most ~73 min** (18 × 4.1); probably ~50–60 min, because 1-layer runs and the larger training splits (smaller test sets to evaluate) are cheaper. Probing all models (360 logistic-regression fits, CPU only): the first estimate of ~5–10 min (timed on synthetic features) was too low. Real encoder states converge more slowly. Actual time on the 1660 Super machine: **67.5 min** (~11 s per fit).

## 12. Results (2.5)

Files: `t2t_depth_summary.md`, `t2t_depth_learning_curves.png`, `t2t_depth_probes.md`, `t2t_depth_probes.png`, and checkpoints in `t2t_depth_runs/`. All values are mean ± std over 3 seeds, 7,900 updates each.

### 12.1 Generalisation

| Train frac | Layers | Train seq acc | Test char acc | Test seq acc | Gap (seq) | Jump step (≥50%) |
|---|---|---|---|---|---|---|
| 50% | 1 | 0.992 ± 0.006 | 0.988 ± 0.004 | 0.966 ± 0.010 | 0.025 ± 0.004 | 3733 ± 189 |
| 50% | 2 | 1.000 ± 0.000 | 0.998 ± 0.000 | **0.994 ± 0.001** | 0.006 ± 0.001 | 3567 ± 125 |
| 25% | 1 | 0.998 ± 0.001 | 0.968 ± 0.002 | 0.910 ± 0.004 | 0.088 ± 0.004 | 3400 ± 141 |
| 25% | 2 | 0.998 ± 0.002 | 0.985 ± 0.003 | **0.957 ± 0.007** | 0.041 ± 0.006 | 3667 ± 249 |
| 10% | 1 | 1.000 ± 0.000 | 0.746 ± 0.006 | 0.359 ± 0.013 | 0.641 ± 0.013 | never |
| 10% | 2 | 1.000 ± 0.000 | 0.781 ± 0.020 | **0.436 ± 0.051** | 0.564 ± 0.051 | never |

**Findings:**
- **2 layers generalise better at every split:** test sequence accuracy +2.8 points at 50%, +4.7 at 25% and +7.7 at 10%. Each difference is larger than the seed spread, except at 10%, where the 2-layer spread is ±5.1.
- **The generalisation gap shrinks with depth:** 2.5 → 0.6 points at 50% and 8.8 → 4.1 at 25%. Both depths reach ~100% on the training set, so the improvement is entirely on unseen queries. The extra layer leads to a solution that transfers better; it doesn't just fit the training set better.
- **With too little data, depth doesn't rescue the model.** At 10%, both depths memorise: 100% train vs 36–44% test, and neither ever reaches 50%. 2 layers memorise slightly less, but the gap stays huge (56 vs 64 points). Data quantity matters more than depth.
- **Depth doesn't slow down learning here.** The jump steps overlap (3,400–3,733 updates for both depths, std 125–250). In the learning curves, the 2-layer model is ahead from ~3,500 updates at 50%. At 25% it lags briefly (~3,000–3,700) and then overtakes. At 10%, both curves flatten at ~4,000–5,000 updates, once training accuracy hits 100%: nothing is left to learn from the training set.
- **Note:** both depths show occasional sharp single-evaluation dips (e.g. 2 layers at 25%, ~5,900 updates). These look like brief training instabilities (Adam at lr 1e-3), not a depth effect.

**Sanity check against the teammate's 2.2 (1 layer, 1 seed):**

| Split | Ours, 1L (3 seeds) | Teammate, 1L |
|---|---|---|
| 50% | 0.966 ± 0.010 | 0.979 |
| 25% | 0.910 ± 0.004 | 0.932 |
| 10% | 0.359 ± 0.013 | 0.390 |

- Ours are consistently 1–3 points lower but in the same range, with the same pattern: generalises at 50% and 25%, memorises at 10%. Differences in the split call and step-based vs epoch-based stopping would explain this.
  - *Still to do:* confirm the split call with the teammate (11.2). If they match exactly, their single run was probably on the lucky side of the seed spread.
- **For the report:** compare 1L vs 2L only *within* our grid, since both come from the same code and the same seeds.

### 12.2 Representation (linear probes)

Probe accuracy on the final hidden state; chance ≈ 0.10–0.15 for digits and 0.5 for operator/sign. **50% split** (the other splits show the same pattern, see `t2t_depth_probes.md`):

| Target | 1L untrained | 1L trained | 2L untrained (top) | 2L trained, layer 1 | **2L trained, layer 2 (→ decoder)** |
|---|---|---|---|---|---|
| operator | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| a: tens | 0.795 | 0.984 | 0.998 | 0.928 | 0.969 |
| a: units | 0.803 | 0.968 | 0.817 | 0.922 | 0.906 |
| b: tens | 0.936 | 0.979 | 0.949 | 0.981 | 0.924 |
| b: units | 1.000 | 0.976 | 1.000 | 0.996 | **0.803** |
| answer: sign | 0.946 | 0.999 | 0.966 | 0.997 | 1.000 |
| answer: tens | 0.143 | 0.579 | 0.143 | 0.403 | **0.885** |
| answer: units | 0.108 | 0.391 | 0.105 | 0.280 | **0.872** |

(std over seeds ≤ 0.021 everywhere in this table)

**Findings:**
- **Untrained baselines are high for input facts:** the operator and *b*'s units digit (the last character) are 100% readable from a *random* LSTM, and *a*'s tens digit reaches 0.80–1.00. So input-fact accuracy says little on its own; the **answer digits** are the informative targets. Untrained encoders are at chance for those (0.11–0.15), so the probes don't "solve" the arithmetic themselves.
- **The 1-layer context vector mostly stores the inputs** (all digits ≥ 0.97) and has only **partially computed** the answer (tens 0.58, units 0.39, well above chance but far from perfect). So the 1-layer model leaves much of the arithmetic to the decoder.
- **The 2-layer model divides the work between its layers:**
  - **Layer 1 reads the input:** input facts are high (0.92–1.00), and answer digits are *lower* than in the 1-layer model (0.40 / 0.28).
  - **Layer 2 computes the answer:** answer tens and units digits are linearly readable at **0.885 / 0.872**, while raw input facts *drop* (*b*'s units digit 1.00 → 0.80). The top layer trades raw input information for the computed result.
  - The context vector the decoder receives is therefore much closer to "the answer" than "the question".
- **The units digit gains the most:** 0.39 (1L) → 0.87 (2L, layer 2) at 50%. This is the hardest digit in every model so far: Text2Text errors off by 1, and the Text2Image last-digit blob. Depth gives the encoder a stage to compute it.
- **The representation predicts generalisation:** at 10%, layer 2's answer units digit is only **0.477 ± 0.052** and answer tens 0.677, and the 1-layer model reaches 0.25 / 0.47. The memorising models have computed much less of the answer, which matches their low test accuracy. The 2-layer model's larger seed spread here (±0.052) matches its larger spread in test accuracy (±0.051).

### 12.3 Interpretation for the report
- **Main message:** a second encoder layer improves generalisation (more at smaller training sets) without slowing down learning. The probes suggest why: layer 2 turns the stored input digits into an explicit representation of the answer, including the hard units digit. The decoder then only needs to read the answer out.
- **Limits:**
  - **Depth and size are confounded:** +526k parameters (+65%), so the gain could partly come from capacity. A width-matched 1-layer control is the obvious next experiment.
  - **Only 3 seeds**, and one training budget.
  - **Linear probes only show linearly readable information:** the 1-layer model may store more of the answer non-linearly.
  - **Probes at 10%** use test queries of a memorising model, so the representation there is partly memorised, not computed.
- **Link to Text2Image (2.4):** our Text2Image model uses the 1-layer encoder, and its last digit was its weakest position. A 2-layer encoder there is a natural follow-up: the probes suggest it would give the image decoder a context vector in which the units digit is already explicit. This is untested; present it as a hypothesis only.
- **Practical:** probing took 67.5 min (logistic regression on CPU). If it's rerun, fit fewer probes or use a GPU-based linear probe.
