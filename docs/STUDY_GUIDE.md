# Deep Impressions: how it works, for study

A walk through every technical part of the project, in the order the work was done: the question, the data and its traps, the split, the metric and baseline, the three models, the final test, and the app and its deployment. Each part says **what** was done, **how**, and **why it was done that way**, because the *why* is what questions usually probe. Practice questions with answers are at the end.

---

## 1. The big picture

Deep Impressions is a **multi-class image classifier**: given a picture of a painting, it names which of six painters made it. The final model is a MobileNetV2 pretrained on ImageNet, with its last four blocks fine-tuned on paintings from WikiArt.

```text
  WikiArt (wikiartcrawler) ─► data/raw/<painter>/*.jpg ─► build_dataframe ─► 5,770 rows
                                                                               │
                                          perceptual hashing (PHash, imagededup)│
                                                                               ▼
                                                   remove 87 near-duplicates ─► 5,683 rows
                                                                               │
                              StratifiedGroupKFold (by painter, grouped by title)
                                                                               ▼
                                          train 4,059  ·  validation 812  ·  test 812
                                                                               │
       ┌───────────────────────────────┬───────────────────────────────┬───────┘
       ▼                               ▼                               ▼
  CNN from scratch            MobileNetV2, frozen            MobileNetV2, fine-tuned
  val macro-F1 0.51           val macro-F1 0.77               val macro-F1 0.82  ◄── chosen
                                                                               │
                                                        test once: macro-F1 0.806
                                                                               │
                                                                               ▼
                                     model_mobilenet_tuned.pt ─► Streamlit app (CPU)
```

**Key numbers to remember**

| | |
|---|---|
| Painters (classes) | 6: Cézanne, Manet, Monet, Morisot, Renoir, Van Gogh |
| Images downloaded | 5,770 |
| Near-duplicates removed | 87 (173 images had a match) |
| Images used | 5,683 |
| Split (train / validation / test) | 4,059 / 812 / 812 |
| Imbalance | about 8 to 1 (Van Gogh 33% against Manet 4%) |
| Main metric | macro-averaged F1 |
| Baseline (always "Van Gogh") | accuracy 0.335, macro-F1 0.084 |
| Final model, test | accuracy 0.873, macro-F1 0.806 |
| 95% bootstrap interval, test macro-F1 | 0.766 to 0.840 |
| Top-2 accuracy, test | 0.950 |
| Input size | 224 × 224 RGB |
| Framework | PyTorch (trained on Apple Silicon with MPS) |
| Live app | [deep-impressions.streamlit.app](https://deep-impressions.streamlit.app) |

---

## 2. The question

### What is predicted

The **target** is the painter's name, a categorical variable with 6 classes, so this is **multi-class classification**. There is no single positive class: each painter is treated as positive in turn (**one-vs-rest**) to compute per-class precision, recall and F1.

### Why these six painters

They form a **continuum of neighboring styles**, which is what makes the task hard and interesting:

| Style | Painters | Note |
|---|---|---|
| Realism → Impressionism | Manet | The bridge: never exhibited with the group, but inspired it |
| Impressionism | Monet, Renoir, Morisot | The core of the movement |
| Post-Impressionism | Cézanne, Van Gogh | Kept the bright color; pushed toward structure (Cézanne) and emotion (Van Gogh) |

Six very different painters (say, Rembrandt against Pollock) would be easy and prove little. Six neighbors test whether the model learns **style**, not just color or subject.

### For whom

Catalogers with unlabeled or doubtful entries, museum visitors who want a hint, and art students training their eye. In every case **the model proposes and a person confirms**. It is a shortlist generator, not an authority, so a wrong suggestion is caught in review. These are the scenarios it was designed for, not users it was tested with.

### Which mistake costs more

- No painter's error is more costly than another's, so the metric is not weighted toward any class.
- A **confidently wrong** attribution is worse than an uncertain one, because it misleads. That is why the evaluation also looks at the model's confidence on its errors.
- Confusing neighbors (Monet and Renoir) is understandable, even for experts. Confusing very different painters (Van Gogh and Morisot) would suggest the model relies on something other than style.

---

## 3. The data

### Source and license

- **WikiArt**, an online art encyclopedia where each artwork is labeled with its artist, style and genre.
- Downloaded with the open-source **WikiART Crawler** (`wikiartcrawler`), which fetches one artist at a time and caches the images locally. The label comes from **which artist the image was requested for**.
- Only **public-domain** paintings were kept. The images stay subject to WikiArt's terms, so they are **not in the repository**: anyone reproducing the project downloads them.

### What one row is

One painting image, built by `build_dataframe` from the folder structure `data/raw/<painter>/<image>`:

| Column | Type | Role |
|---|---|---|
| `path` | text | File location: the model's input |
| `artist` | text | The painter: **the target** |
| `title` | text | Metadata only, **never** an input |

### Size and balance

| Painter | Images | Share |
|---|---:|---:|
| Van Gogh | 1,929 | 33.4% |
| Renoir | 1,412 | 24.5% |
| Monet | 1,365 | 23.7% |
| Cézanne | 587 | 10.2% |
| Morisot | 242 | 4.2% |
| Manet | 235 | 4.1% |

Three painters make up 81.6% of the data; Manet and Morisot together only 8.3%. A model that handled the big three perfectly and ignored the other three would still reach about 82% accuracy, but a macro-F1 of at most about 0.5.

### Trap 1: the same work appears more than once

**What:** painters repeated scenes (Monet's haystacks and Rouen Cathedral, Van Gogh's *Sunflowers*, Cézanne's Mont Sainte-Victoire), and WikiArt also holds sketches, studies and rescans of the same painting.

**Why it matters:** if one version lands in training and another in the test set, the model is tested on a scene it has already seen. It can score well by recognizing the **composition** instead of the **style**, and the score looks better than it should. This is **data leakage**.

**How it was handled: perceptual hashing (PHash, from `imagededup`)**

1. Each image is shrunk, passed through a frequency transform (a discrete cosine transform), and its low frequencies are encoded as a 64-bit fingerprint. Visually similar images get similar fingerprints even if they differ in size, compression or slight color.
2. Two images are near-duplicates when the **Hamming distance** between their fingerprints (the number of differing bits) is at most **9**.
3. Result: **173 images had at least one match**.
4. `remove_phash_duplicates` treats the matches as a **graph** and finds its connected components with **union-find**, so A≈B and B≈C put A, B and C in one group even if A and C were not matched directly.
5. Each group keeps **one** image: from the group's most common artist (in case labels conflict), then the **highest resolution**, then by path, so the result is deterministic.
6. **87 images removed, 5,683 remain.** Removed rows are kept in `removed_phash_rows` for inspection.

### Trap 2: the title gives the answer away

*Water Lilies* or *Sunflowers* names the painter almost by itself, and a new, unlabeled painting would have no title. So the title is **never an input**. It is used only to keep related images together when splitting (next section).

### Trap 3: class imbalance

Handled in two places: a **class-weighted loss** in training (section 6) and **macro-F1** as the metric (section 5). No data was thrown away (no undersampling).

---

## 4. The split

### How

`data_split` uses scikit-learn's **`StratifiedGroupKFold`** twice:

- **Stratified** by painter, so every split has the same class proportions.
- **Grouped by title**, so all images that share a title land in the **same** split. This catches series and variants that PHash missed (two different *Water Lilies* canvases have different pixels but related titles). An assertion checks that no title appears in more than one split.
- The outer split picks one fold as the **test** set; an inner split of the rest picks the **validation** set. The fold counts are chosen to come closest to the requested 70 / 15 / 15.

**Actual result:** 4,059 / 812 / 812 (71.4% / 14.3% / 14.3%). Folds are discrete and groups can't be broken, so the shares are the closest achievable, not exact. The test set holds 272 Van Gogh, 198 Renoir, 191 Monet, 83 Cézanne, 35 Morisot and 33 Manet.

### Why save the split

The three sets are written to `data/split/split_{train,val,test}.csv`, and every notebook reads them with `read_split`. The files store image paths relative to `data/raw`, so they keep working if the project folder moves. Every model is trained and compared on **exactly** the same images, so differences come from the models, not from a different random split.

### The role of each set

| Set | Used for |
|---|---|
| Training | Updating the weights |
| Validation | Early stopping, comparing models, choosing the final one |
| Test | **One** evaluation of the chosen model, at the very end |

Because the validation set was used for decisions, its scores are slightly optimistic. The test set was never used for a decision, so its score is the honest one.

---

## 5. Metric and baseline

### Macro-F1, and why

- **Precision** for a painter: of the paintings labeled with that painter, how many really are theirs.
- **Recall**: of that painter's paintings, how many were found.
- **F1**: the harmonic mean of the two, 2 · P · R / (P + R). It is low if either one is low.
- **Macro-F1**: the plain average of the six F1 scores. Manet (4% of the data) counts as much as Van Gogh (33%).

Accuracy is dominated by the large classes; macro-F1 is not. Accuracy is reported only for reference and next to the baseline.

### The baseline

A `DummyClassifier` that ignores the image entirely.

| Baseline | Accuracy | Macro-F1 |
|---|---:|---:|
| Most frequent (always Van Gogh), 5-fold CV on training | 0.335 ± 0.001 | 0.084 ± 0.000 |
| Most frequent, test | 0.335 | 0.084 |
| Stratified (guess by class share), test | 0.246 | 0.166 |

**Where the numbers come from (worth being able to derive):**

- *Always Van Gogh:* accuracy = Van Gogh's share, 0.335. For Van Gogh, precision 0.335 and recall 1, so F1 = 2 · 0.335 / 1.335 ≈ 0.50. The other five score 0. Macro-F1 = 0.50 / 6 ≈ **0.084**.
- *Stratified:* the chance that a random guess matches is the sum of the squared class shares: 0.334² + 0.245² + 0.237² + 0.102² + 0.042² + 0.041² ≈ **0.24**. Its macro-F1 is close to 1/6.

The gap between 0.335 accuracy and 0.084 macro-F1 is the whole argument for macro-F1: a model with no knowledge of style looks respectable by accuracy and is exposed by macro-F1.

The cross-validation used `StratifiedGroupKFold` grouped by title, the same logic as the split.

---

## 6. The models

### What all three share

Every model is trained under identical conditions, so the comparison is fair:

| Setting | Value | Why |
|---|---|---|
| Input | 224 × 224 RGB: resize the shorter side to 224, then center-crop | The size MobileNetV2 was pretrained on |
| Augmentation (training only) | Horizontal flip (p = 0.5), rotation up to ±18°, zoom up to ±10% | More variety without changing the label; small ranges so composition survives |
| Loss | Cross-entropy, **class-weighted** | Counters the imbalance |
| Optimizer | AdamW, weight decay 1e-4 | Adaptive step sizes, plus a small penalty on large weights |
| Batch size | 8 | |
| Stopping | **Early stopping** on validation loss, patience 5, best weights restored | Stops before overfitting; returns the best epoch, not the last |
| Device | Apple GPU through PyTorch's MPS backend | |

**Class weights.** Each class gets weight n / (k · n_c), where n is the number of training images, k = 6 classes and n_c the class's count. From the training set only: Van Gogh (1,361 images) gets about 0.50 and Manet (166) about 4.08, so **missing a Manet costs about 8 times more** than missing a Van Gogh.

**Augmentation is built into the model.** `RandomFlip`, `RandomRotation` and `RandomZoom` are custom `nn.Module` layers (in `src/nn_functions.py`) that run on the GPU, on a whole batch at once, using affine matrices with `affine_grid` and `grid_sample`. Each image gets its own random angle and zoom. They check `self.training` and do nothing in evaluation mode, so validation, test and the app are never random.

**Pixels stay 0–255 until the model.** `PaintingDataset` only resizes, crops and converts to a tensor; the scaling to 0–1 (and, for MobileNetV2, the ImageNet normalization) happens **inside** the model. Training and inference therefore follow the same code path, and there is no way to forget a preprocessing step in the app.

**The training loop (`fit`)** runs a training pass, then a validation pass, each epoch. `EarlyStopping` keeps a deep copy of the weights whenever the validation loss improves, counts epochs without improvement, stops at 5, and restores the best copy.

**Why monitor the loss and not macro-F1?** The loss is smooth and uses every probability, so it is a steadier signal. Macro-F1 jumps whenever a few Manet or Morisot predictions change class.

### Model 1: a CNN from scratch (`ArtistCNN`)

**What:** a small convolutional network, learned entirely from the paintings. It serves as the "no transfer learning" reference.

| Stage | Layers | Output (224 input) | Parameters |
|---|---|---|---:|
| Preprocess | Flip, rotation, zoom, rescale to 0–1 | 3 × 224 × 224 | 0 |
| Block 1 | Conv 3×3 (3 → 32), ReLU, MaxPool 2×2 | 32 × 112 × 112 | 896 |
| Block 2 | Conv 3×3 (32 → 64), ReLU, MaxPool | 64 × 56 × 56 | 18,496 |
| Block 3 | Conv 3×3 (64 → 128), ReLU, MaxPool | 128 × 28 × 28 | 73,856 |
| Pool | Global average pooling | 128 | 0 |
| Head | Flatten, Dropout 0.4, Linear 128 → 6 | 6 | 774 |
| **Total** | | | **94,022** |

**Design choices, and why:**

- Channels double while the image halves at each block: trading spatial detail for richer features.
- **Global average pooling** instead of a big fully connected layer: far fewer parameters, less overfitting, and it measures *how much* of each pattern appears *anywhere*, which suits style (texture matters more than position).
- The output is **logits**, not probabilities: `CrossEntropyLoss` applies the softmax itself, which is numerically more stable.
- Learning rate 1e-3, up to 50 epochs.

**Result (validation):** accuracy 0.64, **macro-F1 0.51**, best epoch 25 of 30.

**What it learned and where it failed:**

- It relies on **coarse cues** such as color and how bold the strokes are.
- **Van Gogh is an attractor:** 369 predictions, 131 of them wrong; 45 of 83 Cézanne paintings go to Van Gogh.
- **Morisot is over-predicted** (precision 0.23), an effect of her large class weight.
- The training curve was **still improving** when it stopped, and training scores were not above validation: the model **underfits**. It is limited by its small capacity and the small dataset, not by overfitting.

### Model 2: MobileNetV2 with a frozen backbone (`TransferNet`)

**What is transfer learning?** ImageNet is about 1.2 million photographs in 1,000 everyday categories. A network pretrained on it has never seen art, but its layers already detect edges, textures, color contrasts and shapes. With a few thousand paintings (and only about 170 training images each for Manet and Morisot), **reusing** those features works far better than learning them from nothing.

**The network:**

| Stage | What it does | Output | Parameters | Trained? |
|---|---|---|---:|---|
| Scale | Divide by 255 | 3 × 224 × 224 | 0 | |
| Augment | Flip, rotation, zoom (training only) | 3 × 224 × 224 | 0 | |
| Normalize | Subtract the ImageNet mean, divide by its standard deviation, per channel | 3 × 224 × 224 | 0 | |
| `base` | MobileNetV2 `features`: a stem, 17 inverted residual blocks, a final 1×1 conv | 1280 × 7 × 7 | 2,223,872 | **No (frozen)** |
| Pool | Global average pooling | 1280 | 0 | |
| Head | Flatten, Dropout 0.3, Linear 1280 → 6 | 6 | 7,686 | **Yes** |

**MobileNetV2 in one paragraph.** It was designed for phones. Its **inverted residual blocks** expand the channels with a 1×1 convolution, filter them with a cheap 3×3 **depthwise** convolution (one filter per channel instead of one per channel pair), and compress them again with a linear 1×1 convolution; a skip connection adds the input back when shapes match. Depthwise convolutions are why the whole feature extractor has only about 2.2 million parameters. It shrinks the image 32 times, from 224 to 7.

**Implementation details worth knowing:**

- The ImageNet mean and standard deviation are stored as **buffers**: they move to the GPU with the model and are saved in its weights file, but they are not trained.
- The pretrained network expects inputs normalized this way. Feeding it raw 0–1 images would shift every activation.
- **BatchNorm stays in evaluation mode.** The overridden `train()` method calls `self.base.eval()`. Otherwise BatchNorm layers would update their running statistics on the paintings during training, quietly changing the "frozen" features.
- Only the head's 7,686 weights are given to the optimizer (learning rate 1e-3).

**Result (validation):** accuracy 0.842, **macro-F1 0.774**, best epoch 11 of 16.

- Every painter improves, most of all where the CNN failed: Cézanne 0.31 → 0.79, Morisot 0.30 → 0.73.
- Validation macro-F1 passes 0.75 by epoch 3, then **plateaus** from about epoch 9. A single linear layer on frozen features can only do as well as those features separate the styles.
- The gap between training and validation is small and stable: no real overfitting.
- **Manet is the weak point** (F1 0.50, precision 0.43).

### Model 3: MobileNetV2, fine-tuned (the final model)

**What:** start from the trained frozen model and **unfreeze the last 4 of the 19 feature blocks**, so the deepest, most task-specific features can adapt from photographs to paintings. The early blocks (edges, generic textures) stay frozen.

**Settings, and why each one:**

| Choice | Why |
|---|---|
| Start from the **already trained head** | A random head would send large, meaningless gradients into the pretrained blocks and damage them |
| Learning rate **1e-5** (100 times lower) | Each update only nudges the pretrained weights, so they are not destroyed (**catastrophic forgetting**) |
| A new optimizer over the newly trainable parameters | The old one only knew the head |
| **BatchNorm scale and shift stay frozen**, and BatchNorm stays in evaluation mode | Batches of 8 give noisy statistics; this keeps the pretrained normalization |
| Only the last **4** blocks | A compromise between adaptation and overfitting |
| Up to 15 epochs, same early stopping | Same rules as before, so the comparison is fair |

**Size of the change:** those 4 blocks hold **1,510,720** weights, because the channels are widest at the end of the network. With the head, **1,518,406 trainable parameters, 68% of the network**, about 200 times more than the frozen phase.

**Result (validation):**

| | Val loss | Val accuracy | Val macro-F1 |
|---|---:|---:|---:|
| Frozen | 0.454 | 0.842 | 0.774 |
| Fine-tuned | 0.403 | 0.878 | **0.820** |
| Change | −0.051 | +0.036 | +0.046 |

| Painter | Frozen F1 | Fine-tuned F1 | Change |
|---|---:|---:|---:|
| Van Gogh | 0.904 | 0.925 | +0.021 |
| Renoir | 0.875 | 0.911 | +0.036 |
| Monet | 0.843 | 0.888 | +0.045 |
| Cézanne | 0.785 | 0.821 | +0.036 |
| Morisot | 0.734 | 0.827 | +0.093 |
| Manet | 0.500 | 0.548 | +0.048 |

**How to read it:**

- **No class got worse.** Morisot gained the most (+0.093, about twice any other painter); Van Gogh, already the best recognized, gained the least. The gain leans toward the small classes, which is why macro-F1 rose more than accuracy.
- **Manet is still the weak point**: +0.048, to 0.548.
- 29 more validation images are classified correctly; the error rate falls from 15.8% to 12.2%, almost a quarter fewer mistakes.
- **Watch out for older numbers.** An earlier version of the notebook compared against a different run of the frozen model (0.835 accuracy, 0.76 macro-F1) and reported a gain of +0.06, largest for Manet. The corrected comparison, against the saved frozen model, is the one above. Check the slides for the old figures.
- **The price is overfitting.** Training macro-F1 reached about 0.94 against about 0.81 on validation (a gap of 0.14, up from 0.06 when frozen). Validation loss **plateaued**, it did not rise: the model started memorizing, but early stopping kept the best epoch.
- The phase ran all 15 epochs (ended by the limit, not by patience); the restored weights are from the epoch with the lowest validation loss.
- Picking the best of many noisy epochs biases the selected score upward, which is one reason the test set is needed.

### The comparison in one table

| Model | Trainable parameters | Val accuracy | Val macro-F1 |
|---|---:|---:|---:|
| Baseline | 0 | 0.335 | 0.084 |
| CNN from scratch | 94,022 | 0.64 | 0.51 |
| MobileNetV2, frozen | 7,686 | 0.842 | 0.774 |
| **MobileNetV2, fine-tuned** | 1,518,406 | **0.878** | **0.82** |

**The story:** pretrained features are the big jump (+0.26 macro-F1); fine-tuning adds a smaller, consistent gain (+0.05) with a clear overfitting cost.

### PyTorch, not Keras

PyTorch has become the dominant framework, with more current tutorials and pretrained models (torchvision's MobileNetV2). It runs on the Apple GPU (MPS) with a standard install, while TensorFlow needed the fragile `tensorflow-metal` plugin and did not support the newer Python. And its explicit training loop gave control over details such as early stopping, the weighted loss and keeping the frozen backbone in evaluation mode. The layer names (`RandomFlip`, `Rescaling`, `include_top=False`) deliberately mirror their Keras equivalents, so the code reads like the Keras version of the same model.

---

## 7. The final evaluation

### Test once

The test set was evaluated **once**, after the model, the stopping point and every setting had been chosen.

| | Accuracy | Macro-F1 | Loss |
|---|---:|---:|---:|
| Validation | 0.878 | 0.820 | 0.403 |
| **Test** | **0.873** | **0.806** | 0.397 |
| Baseline, most frequent (test) | 0.335 | 0.084 | n/a |
| Baseline, stratified (test) | 0.246 | 0.166 | n/a |

- **The validation estimate was honest.** Test macro-F1 is only 0.014 below validation. A large drop would have pointed to leakage or to overfitting the validation set.
- **Loss and macro-F1 moved in opposite directions** (test loss slightly lower, test macro-F1 slightly lower). Not a contradiction: the loss is dominated by the big classes, while macro-F1 is sensitive to a handful of Manet and Morisot images. Both differences are small.
- The dummy has no loss because it outputs no probabilities.

### The bootstrap confidence interval

**How:** resample the 812 test predictions **with replacement** 1,000 times, recompute macro-F1 each time, and take the 2.5th and 97.5th percentiles.

**Result:** 95% interval **0.766 to 0.840**. The validation score (0.820) falls inside it, so the validation–test difference is within sampling noise.

### Top-2 accuracy

The secondary measure set in notebook 01: is the right painter among the model's two most probable? **0.950** on the test set, against 0.873 for the first choice alone. So (0.950 − 0.873) / (1 − 0.873) ≈ **three in five errors are near misses**, where the right painter is the runner-up. Showing the top two with their probabilities makes the model more useful as a suggestion tool.

**Why so wide (about ±0.04)?** Macro-F1 gives Manet (33 test images) and Morisot (35) the same weight as Van Gogh (272), and with 33 images each misclassified painting moves Manet's recall by 3 points. Even the lower bound is far above every baseline and the CNN.

### Per painter (test)

| Painter | Test images | Times predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Van Gogh | 272 | 260 | 0.96 | 0.92 | 0.94 |
| Renoir | 198 | 188 | 0.94 | 0.89 | 0.91 |
| Monet | 191 | 186 | 0.88 | 0.85 | 0.86 |
| Cézanne | 83 | 90 | 0.78 | 0.84 | 0.81 |
| Morisot | 35 | 41 | 0.68 | 0.80 | 0.74 |
| Manet | 33 | 47 | 0.49 | 0.70 | 0.58 |

### Where it goes wrong

- **Errors happen between neighbors.** The largest error types: Renoir → Monet (10), Van Gogh → Monet (10), Van Gogh → Cézanne (8), Monet → Cézanne, Manet and Morisot (7 each), Renoir → Manet (7), Morisot → Manet (5).
- **Manet is the catch-all.** Predicted 47 times for 33 real paintings, so 24 of the 47 are false alarms (precision 0.49). Two causes: his range (flat, dark early work to loose outdoor scenes) makes him resemble everyone, and his large class weight pushes the model to predict him rather than miss him. Morisot shows the same effect, milder.
- **Monet's errors are spread across all five others.** He is the reference point of the style and shares traits with each.
- **Manet and Morisot confuse each other** most relative to their size (5 and 4 images): both paint loose, sketch-like figures, and both are small classes.
- **Recall is above precision for the small classes**: the class weights make missing a rare painter costlier than a false alarm, so the model errs toward predicting them.

### The model is overconfident

| | Mean confidence |
|---|---:|
| Correct predictions | 0.86 to 0.97, depending on the painter |
| **Wrong** predictions | **0.67 to 0.72**, in every class |

A wrong answer still typically carries about 70% confidence, so a confidence cutoff would let most errors through. Likely causes: fine-tuning drove the training loss very low, and the probabilities were never **calibrated**.

---

## 8. The app and deployment

### What it does

[deep-impressions.streamlit.app](https://deep-impressions.streamlit.app): upload a JPG, PNG or WebP, and it shows the predicted painter, the confidence, and the probabilities for all six as a bar chart and a table, with a "How to read this result" note on the model's limits.

### How it works (`app.py`)

1. **The model is redefined for inference.** `app.py` has its own `TransferNet` with the same layers and names, minus the augmentation layers. They have no weights, so the saved weights load unchanged. It builds MobileNetV2 with `weights=None`: there is no need to download ImageNet weights, since every weight comes from the checkpoint.
2. **Loading once.** `load_model` is wrapped in `@st.cache_resource`, so the checkpoint is read once per server, not on every click. It accepts both a checkpoint dictionary (`model_state` plus `classes` and `variant`) and a plain state dict, and takes the class list from the checkpoint, so labels can't get out of order.
3. **The same preprocessing as training**: `ImageOps.exif_transpose` (phone photos carry their rotation in metadata), convert to RGB, resize the shorter side to 224, center-crop, tensor of 0–255. The model does the rest.
4. **Prediction** in evaluation mode, without gradients, on the **CPU**, then a softmax.

**How Streamlit works:** the whole script re-runs top to bottom on every interaction. That is why the model load must be cached, and why the script can simply `st.stop()` when no file has been uploaded yet.

### Deployment (Streamlit Community Cloud)

| Piece | Why |
|---|---|
| `models/model_mobilenet_tuned.pt` committed (9 MB) | Models are otherwise ignored in git; the app needs this one. Under GitHub's 100 MB limit, so no Git LFS |
| `requirements.txt`: app-only packages, CPU-only PyTorch | Streamlit Cloud installs this file. Linux PyTorch from PyPI bundles several GB of CUDA libraries the app doesn't need |
| `requirements-notebooks.txt` | The full environment for the notebooks (scikit-learn, imagededup, Jupyter...) |
| `.streamlit/config.toml` | The light theme with black accents, the look of the title slide |
| Checkpoint path resolved against `app.py`'s folder | Works whatever folder the app is started from |

**The page's look** follows the title slide: Bodoni Moda for titles, IM Fell Double Pica italic for subtitles, EB Garamond for text, loaded from Google Fonts.

---

## 9. Limitations and next steps

### Limitations

- **Closed set.** It must pick one of six, so a Degas, Pissarro or Sisley becomes a confident Monet or Renoir.
- **Reproductions only.** Trained and tested on clean WikiArt images. Photos of framed paintings, angles, poor light, sketches, drawings and heavy crops are outside what it has seen.
- **224 × 224 compresses brushwork**, and the center crop cuts the edges of wide or tall paintings.
- **Small test classes.** Manet's and Morisot's scores could move several points on another sample.
- **Validation was used for decisions**, so its scores are slightly optimistic. The test result is the one to quote.
- **Interpretation is inferred, not proven.** "It reads brushwork and texture, not only color" comes from the error patterns; there are no saliency maps (such as Grad-CAM) to show what it looks at.
- **Labels may be imperfect.** WikiArt attributions and near-duplicates PHash missed can add noise.
- **Not for authentication or valuation.** 87% is not enough when a wrong answer has legal or financial consequences, and the model sees broad style, not an expert's evidence.

### With more time

1. **Calibrate** the probabilities (for example temperature scaling), draw a reliability diagram, and choose a confidence cutoff on validation data. Show the top 2 predictions.
2. **Improve Manet and Morisot:** tune the class weights, stronger augmentation for those classes, and inspect the most confident errors for sketches, duplicates or label noise.
3. **Higher-resolution inputs** to keep brushwork.
4. **Other backbones:** EfficientNet, or CLIP embeddings with a logistic regression.
5. **Unfreeze fewer blocks** (2 instead of 4) with more regularization, since training F1 ran far above validation.
6. **Test outside WikiArt:** museum open-access collections and photos of paintings.
7. **Grad-CAM** to check what the model actually looks at.

---

## 10. Likely questions, with answers

**Why macro-F1 and not accuracy?**
The classes are imbalanced 8 to 1. Always answering "Van Gogh" gets 33.5% accuracy but 0.084 macro-F1. Macro-F1 weighs every painter equally, so the model can't look good by ignoring Manet and Morisot.

**What's your baseline, and why that one?**
A `DummyClassifier` that always predicts the most frequent painter, cross-validated on the training set (0.335 accuracy, 0.084 macro-F1). It shows what the class distribution alone gives, so any real model must clearly beat it. A stratified dummy (0.166 macro-F1) is reported too, as the "random guessing" level.

**How did you prevent data leakage?**
Three ways. Near-duplicates were removed with perceptual hashing (87 images). The split groups images by title, so variants of one work can't be on both sides. And the class weights were computed from the training set only. The evidence it worked: the test score is within 0.014 of validation.

**What is perceptual hashing?**
A fingerprint of an image's overall structure: shrink it, take a frequency transform, encode the low frequencies as 64 bits. Similar-looking images get similar fingerprints even after resizing or recompression. Two images within 9 differing bits (Hamming distance) were treated as duplicates.

**Why not just use accuracy with balanced classes, by undersampling?**
Undersampling to Manet's 235 images would throw away about three quarters of the data (keeping 6 × 235 = 1,410 of 5,770). A class-weighted loss keeps every image and makes errors on the rare painters cost more.

**How do class weights work here?**
Each class's weight is n / (6 · n_c), from the training counts. A missed Manet costs about 8 times a missed Van Gogh. The side effect: the model predicts the rare painters more readily, so their recall is above their precision.

**Why transfer learning?**
A few thousand paintings, and about 170 training images for Manet and Morisot, are too few to learn good visual features from scratch. ImageNet features already detect edges, textures and patterns. The result: macro-F1 0.51 from scratch against 0.77 with only a new final layer.

**ImageNet is photographs. Why would it help with paintings?**
The early and middle layers detect generic things, such as edges, color contrasts and textures, that paintings have too. Only the deepest layers are specific to objects in photos, and those are the ones that were fine-tuned.

**Why freeze first, then fine-tune?**
Training only the head is fast, stable and hard to overfit, and it gives the head sensible weights. Fine-tuning then starts from there: a random head would send large, meaningless gradients into the pretrained blocks and damage them.

**Why such a low learning rate for fine-tuning?**
1e-5, 100 times lower than for the head, so the pretrained weights are only nudged. A high rate would overwrite what they learned on ImageNet (catastrophic forgetting).

**Why keep BatchNorm frozen?**
BatchNorm normalizes with running averages learned on ImageNet. With batches of 8 paintings, updating them would be noisy and would shift the features the rest of the network relies on. So BatchNorm stays in evaluation mode and its scale and shift are not trained.

**Why only the last four blocks?**
A compromise. They hold the most task-specific features and about two thirds of the weights. Unfreezing more adds capacity and overfitting risk; the training–validation gap already grew to 0.14 with four.

**Is the model overfitting?**
The fine-tuned one somewhat: training macro-F1 about 0.94 against 0.81 on validation. But validation loss plateaued rather than rose, early stopping kept the best epoch, and the test score matches validation. So it overfits the training set without that hurting its performance on new paintings.

**How do you know the test result is reliable?**
The test set was used once, after every decision. It agrees with validation within 0.014, and the validation score lies inside the test's 95% bootstrap interval (0.766 to 0.840).

**What is the bootstrap interval, and why is it so wide?**
Resample the test predictions with replacement 1,000 times and recompute macro-F1; the middle 95% of the results is the interval. It's about ±0.04 because Manet and Morisot have only about 33 and 35 test images, and macro-F1 weighs them as much as Van Gogh.

**Why is Manet the weakest painter?**
Three reasons: the fewest images; a style that ranges from flat, dark early work to near-Impressionist outdoor scenes, so he resembles several painters; and the class weight, which makes the model use his name for ambiguous paintings. He's predicted 47 times for 33 paintings.

**What is top-2 accuracy, and why report it?**
The share of paintings whose real painter is among the model's two most probable: 0.950 on the test set, against 0.873 for the first choice. For a suggestion tool, a right answer in second place is still useful, and it shows most errors are near misses between neighbors.

**What does "overconfident" mean, and why does it matter?**
Wrong predictions still average about 70% confidence. So a user can't trust a high probability, and a confidence cutoff wouldn't filter out most errors. The fix is calibration, for example temperature scaling, tuned on validation data.

**What happens with a painting by someone else?**
It's a closed-set classifier: the softmax always sums to 1 over the six painters, so it names one of them, usually a stylistic neighbor, often with high confidence. The app says so in its notes.

**Why MobileNetV2 and not a bigger network?**
It's small (2.2 million parameters in the feature extractor), fast to train on a laptop GPU and fast to run on a CPU in the app, and its pretrained weights ship with torchvision. With more time, EfficientNet or CLIP embeddings would be worth comparing.

**Why augmentation, and why such mild ranges?**
It shows the network slightly different versions of each painting, a regularizer against memorizing. The ranges are small (±18°, ±10% zoom) because strong rotations or crops change the composition. Flipping keeps the style intact. It runs only in training.

**Why center-crop instead of resizing the whole painting to a square?**
Squashing would distort the brushwork and proportions, which are style signals. The cost: the edges of very wide or tall paintings are cut off.

**How does the app make sure preprocessing matches training?**
Scaling and normalization live inside the model, and the app uses the same resize and crop as the training dataset. The class order comes from the checkpoint itself.

**How is the app deployed?**
Streamlit Community Cloud, from the GitHub repo. The 9 MB checkpoint is committed; `requirements.txt` holds only the app's packages with CPU-only PyTorch; the model loads once per server with `st.cache_resource`.

**What would you improve next?**
Calibrate the probabilities and show the top 2; improve Manet and Morisot; try higher resolution and other backbones; test on museum collections and photos of paintings; use Grad-CAM to see what the model looks at.

---

## 11. Glossary

- **Multi-class classification**: predicting one label out of more than two.
- **One-vs-rest**: scoring each class as "this class against all others" to get per-class precision, recall and F1.
- **Precision / recall**: of the predictions for a class, how many are right / of a class's real examples, how many were found.
- **F1**: the harmonic mean of precision and recall.
- **Macro-F1**: the unweighted average of the per-class F1 scores.
- **Confusion matrix**: a table of true class (rows) against predicted class (columns); the diagonal is correct.
- **Data leakage**: information from the test set reaching training, which inflates scores.
- **Perceptual hash (PHash)**: a short fingerprint of an image's look; similar images get similar hashes.
- **Hamming distance**: the number of bits that differ between two fingerprints.
- **Union-find**: an algorithm that merges linked items into groups (connected components).
- **StratifiedGroupKFold**: folds that keep class proportions and never split a group across folds.
- **Convolution**: a small filter slid over the image, responding to a local pattern.
- **Max pooling / global average pooling**: keep the strongest value in each small window / average each feature map to one number.
- **Dropout**: randomly zeroing features during training so the network can't rely on any single one.
- **Logits**: raw scores before the softmax.
- **Softmax**: turns logits into probabilities that sum to 1.
- **Cross-entropy loss**: penalizes low probability on the true class; class weights scale it per class.
- **AdamW**: an optimizer with per-parameter step sizes and decoupled weight decay.
- **Weight decay**: a small penalty that shrinks weights toward zero, limiting overfitting.
- **Early stopping**: stop when the validation loss stops improving, and keep the best weights.
- **Transfer learning**: reusing a network trained on one task (ImageNet) as the starting point for another.
- **Fine-tuning**: unfreezing some pretrained layers and training them further, at a low learning rate.
- **Catastrophic forgetting**: losing what a pretrained network knew because training overwrote it.
- **Depthwise convolution**: one filter per channel, far cheaper than a standard convolution.
- **Inverted residual block**: MobileNetV2's expand → depthwise → compress block, with a skip connection.
- **BatchNorm**: normalizes activations with running statistics; frozen here to keep ImageNet's.
- **Buffer (PyTorch)**: a tensor saved with the model but not trained, such as the ImageNet mean.
- **MPS**: Apple's GPU backend for PyTorch.
- **Bootstrap**: resampling with replacement to estimate a statistic's uncertainty.
- **Calibration**: making predicted probabilities match how often the model is actually right.
- **Closed-set classifier**: one that must always choose among its known classes.
- **Grad-CAM**: a heat map of which image regions drove a prediction.
- **`st.cache_resource`**: Streamlit's cache for objects shared across visitors, such as a loaded model.
