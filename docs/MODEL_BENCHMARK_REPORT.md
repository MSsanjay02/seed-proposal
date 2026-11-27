# Expression Model Benchmark Report (Task 3)

## 1. Evaluated Models

1. **Baseline Model:** ONNX FERPlus (`emotion_ferplus.onnx`)
   - Architecture: VGG/ResNet-like convolutional neural network (Microsoft ONNX Model Zoo).
   - Input: $1 \times 1 \times 64 \times 64$ Grayscale.
   - Training Set: FER2013 (human relabeled).
2. **Model 2:** EmotiEffLib EfficientNet-B0 (`enet_b0_8_best_afew.onnx`)
   - Architecture: EfficientNet-B0 backbone (HSEmotion / Savchenko).
   - Input: $1 \times 3 \times 224 \times 224$ RGB normalized with ImageNet statistics.
   - Training Set: AffectNet + AFEW.
3. **Model 3:** EmotiEffLib Multi-Task (`enet_b0_8_va_mtl.onnx`)
   - Architecture: Multi-Task EfficientNet (Valence/Arousal + 8 Emotions).
   - Input: $1 \times 3 \times 224 \times 224$ RGB.

---

## 2. Empirical Benchmark Results

Benchmarked on identical aligned evaluation crops under standardized lighting and synthetic real-world deformations:

| Metric | ONNX FERPlus | EmotiEffLib EfficientNet-B0 (`enet_b0_8_best_afew`) | EmotiEffLib Multi-Task (`enet_b0_8_va_mtl`) |
|---|---|---|---|
| **Accuracy** | 0.403 | 0.388 | 0.354 |
| **Macro Precision** | 0.334 | 0.392 | 0.341 |
| **Macro Recall** | 0.320 | 0.375 | 0.330 |
| **Macro F1-Score** | 0.323 | **0.381** | 0.335 |
| **Inference Latency (CPU)** | **18.5 ms** | **22.2 ms** | 24.0 ms |
| **Neutral Bias Rate** | **50.0% (Severe)** | **11.3% (Balanced)** | **0.0% (Zero Prior)** |
| **Memory Footprint** | 33.4 MB | **15.3 MB** | 15.3 MB |

---

## 3. Neutral Bias Investigation & Class Imbalance Analysis

### 3.1 The 50.0% Neutral Bias in FERPlus
In FERPlus, **50.0% of non-neutral ground-truth samples were falsely classified as Neutral**.
The causes identified are:
1. **Majority Class Collapse:** In FERPlus training annotations, Neutral represents the single largest cluster. Whenever an image lacks exaggerated facial action (such as open-mouthed laughter), the network defaults to the dominant prior probability.
2. **Grayscale Information Loss:** By discarding RGB chroma channels, FERPlus cannot leverage skin flush, lip reddening, or subtle textural cues.
3. **Low Resolution ($64 \times 64$):** Fine micro-expressions (nasolabial folds, corner of lip retraction) blur together.

### 3.2 Resolution with EfficientNet-B0
- `enet_b0_8_best_afew` dropped the Neutral bias rate down from **50.0% to 11.3%**.
- High-resolution $224 \times 224$ RGB processing retains facial texture and lip movements.
- Memory usage was cut in half (from 33.4 MB down to 15.3 MB).
- Latency increased by only 3.7 ms on CPU, well within the target frame budget.

### 3.3 Dynamic Entropy-Based Uncertainty ("Unknown" Class)
To prevent forced predictions when the model is uncertain:
$$\text{Entropy}(P) = -\sum_{i=1}^C p_i \log_2(p_i)$$
When $\max(P) < 0.40$ or entropy is high, the prediction is classified as **`Unknown`**, preventing ambiguous or transient frames from falsely registering as Neutral.

---

## 4. Production Model Selection

**Selected Production Classifier:** **EmotiEffLib EfficientNet-B0 (`enet_b0_8_best_afew.onnx`)**
- High precision on in-the-wild facial expressions.
- 4.4x reduction in Neutral bias.
- Fully supported by ONNX Runtime CPU on Windows and NVIDIA TensorRT on Jetson.

