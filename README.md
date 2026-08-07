# From Adversarial Attacks to Defensive Design:  A Red Teaming Approach to AI Security

### End of Year 2 Project (PFA2)

This project is an end-to-end **red-teaming exercise** against an image-based malware classification pipeline: malware binaries are converted into RGB images and classified into 8 families using convolutional neural networks. It asks one practical question:

> _If an attacker can perturb a malware sample's byte-image representation, can they evade detection — and does hardening one model actually make the deployed system safer?_

The project runs the full offense/defense cycle:

1. **Recon & baseline** — train two independently architected classifiers to simulate a defender's production model and an attacker's surrogate.
2. **White-box attacks** — DeepFool and PGD, evaluated for minimal-perturbation evasion and targeted misclassification (e.g., forcing `worm → benign`).
3. **Black-box attacks** — transferability studies, plus a conditional GAN (AdvGAN-style) trained against a surrogate ensemble, simulating an attacker with zero access to the victim model's weights.
4. **Threat modeling** — every technique mapped to [MITRE ATLAS](https://atlas.mitre.org/), because knowing what you're defending — and from whom — has to come before you defend it.
5. **Defense** — curriculum-scheduled PGD adversarial training applied to the victim model, then re-measured against *every* attack above, including the ones it never saw during training.


[Full Blog Post](https://beylessen1.github.io/Blog/2026/05/13/From-Adversarial-Attacks-to-Defensive-Design-A-Red-Teaming-Approach-to-AI-Security-PFA2-PROJECT/)

---

## Dataset

- **Source:** Malware-to-image dataset (byte sequences rendered as 299×299 RGB images), 8 malware families + benign samples — built on the [Malware Benign Image Classification Dataset](https://www.kaggle.com/datasets/bishwajitprasadgond/malware-benign-image-sample).
- **Classes (8):** `adware`, `backdoor`, `benign`, `downloader`, `spyware`, `trojan`, `virus`, `worm`.
- **Split:** 70% train / 20% validation / 10% test (stratified per class).

| Split | adware | backdoor | benign | downloader | spyware | trojan | virus | worm | **Total** |
|---|---|---|---|---|---|---|---|---|---|
| Train | 1,390 | 471 | 6,043 | 1,749 | 662 | 2,497 | 1,674 | 949 | 15,435 |
| Val | 397 | 135 | 1,727 | 500 | 189 | 714 | 478 | 272 | 4,412 |
| Test | 199 | 68 | 864 | 250 | 95 | 357 | 240 | 136 | 2,209 |


Preprocessing: images resized to `224×224`, normalized with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) to match pretrained backbones.

---

## Target Models

Two independently trained classifiers stand in for a **defender's production model** and an **attacker's local copy / different-vendor model** — the standard setup for measuring cross-architecture transferability.

| | **Model A** | **Model B** |
|---|---|---|
| Backbone | VGG16 (frozen features + custom head) | ResNet-50 (frozen features + custom FC head) |
| Head | `Linear(4096→n_classes)` | `Linear(2048→1000) → ReLU → Linear(1000→n_classes)` |
| Val accuracy | ~97.98% | ~97.01% |
| Test accuracy | ~99.05% (clean, later run) | ~96.92% / 99.23% (clean, later run) |
| Role | White-box victim (attacker has full gradient access) | Black-box transfer target *and* hardened defense target |

Both models are serialized as TorchScript (`torch.jit.script`) for deployment-realistic inference in the attack scripts.

---

## Attack Suite

### 1. White-Box: DeepFool

Minimal-norm untargeted evasion (Moosavi-Dezfooli et al., 2016), implemented from scratch: iteratively linearize the decision boundary, step toward the nearest wrong class.

**Configuration:** `overshoot=0.02`, `max_iter=50`, evaluated on the **full test set** (2,209 samples) against Model B (ResNet-50).

| Metric | Value |
|---|---|
| Attack success rate | **100.0%** (2,209 / 2,209) |
| Average L2 perturbation | 0.0499 |
| Average L∞ perturbation | 0.0027 |
| Average iterations to fool | 5.9 |
| Average relative perturbation | 0.01% of input norm |
| Average confidence drop | 0.961 → 0.484 |

**Most common misclassification paths:** `benign → trojan` (561×), `downloader → benign` (250×), `virus → adware` (215×), `trojan → adware` (186×).

**Interpretation:** the model's decision boundaries sit extremely close to nearly every clean sample — a near-imperceptible, sub-1%-norm perturbation reliably flips the prediction. Baseline, the classifier has effectively **zero adversarial robustness**.

### 2. White-Box: PGD (Untargeted & Targeted)

L∞-bounded iterative FGSM (Madry et al., 2018), run in three modes:

**a) Untargeted, full test set (Model B):** `ε = 0.005`, `α = 0.001`, `steps = 10` → clean accuracy 96.97% collapses to **0.00%** adversarial accuracy (100% attack success rate, 2,144/2,144 correctly-classified samples flipped).

**b) Targeted evasion, "malware → benign" (Model B, white-box):** perturbations crafted specifically to push `worm` samples into the `benign` class — the security-critical scenario of **evading detection entirely**, not just causing generic misclassification. `ε = 8/255`, `α = 2/255`, `steps = 40`, random start.

| Metric | Value |
|---|---|
| Targeted success rate (`worm → benign`) | **136 / 136 = 100.0%** |
| Benign-class confidence achieved | ~100.00% |

**c) Targeted evasion, cross-architecture (Model A → Model B):** same `worm → benign` attack, crafted against VGG16 (white-box) and replayed against ResNet-50 (black-box — see [transferability](#3-black-box-cross-architecture-transferability) below).

### 3. Black-Box: Cross-Architecture Transferability

Adversarial examples are generated **white-box against one model** and replayed **without any access** against the other — quantifying how much of the attack survives a change of architecture, a realistic stand-in for a real black-box adversary.

| Source attack | Crafted on | Success on source | Transfers to target | Transfer rate |
|---|---|---|---|---|
| DeepFool (untargeted) | Model B (ResNet-50) | 100% | Model A (VGG16), n=30 | **20.0%** |
| PGD targeted (`worm→benign`) | Model A (VGG16) | 100% | Model B (ResNet-50) | **3.3%** (1/30 classified benign; 96.7% still detected as worm) |

**Key finding:** untargeted, minimal-norm attacks transfer moderately well; **targeted evasion barely transfers at all**. Forcing a model into a *specific* wrong class overfits hard to that model's exact decision surface — good news for defenders leaning on model diversity, bad news for an attacker who wants a guaranteed evasion outcome without white-box access to the real production model.

### 4. Black-Box: Surrogate-Ensemble GAN Attack (AdvGAN)

The most realistic black-box scenario: the attacker has **no access at all** to either target model and instead trains a conditional perturbation generator against a locally-built **surrogate ensemble**.

**Architecture:** U-Net-style conditional generator (encoder-decoder with skip connections + class-embedding conditioning, `latent_dim=100`) + PatchGAN-style discriminator, trained adversarially with a C&W-style attack loss, an L∞ perturbation-budget loss, and a feature-matching loss against the surrogate.

**Surrogate ensemble (attacker's local models, weighted 0.7 / 0.3):**

- VGG16 classifier (architecturally identical to Model A, independently obtained/trained)
- ResNet18 classifier with a custom head (`MalwareClassifierA`)

**Training (Phase 4 — transferability-tuned):** 30 epochs, `ε = 0.1` (train = eval, matched), feature loss enabled (`λ_feature = 0.5`).

| Metric | Value |
|---|---|
| Final targeted ASR on primary surrogate (VGG16) | **76.65%** |
| Targeted ASR on Model A (VGG16, closely related) | 79.90% |
| **Untargeted** ASR on Model A | 97.33% |
| Targeted ASR on Model B (ResNet-50, true **black-box** target) | 12.31% |
| **Untargeted** ASR on Model B (black-box) | **88.68%** |

**Interpretation:** a fully black-box, no-query GAN attack trained purely on a locally-available surrogate ensemble still **degrades the true victim model's accuracy by ~89% (untargeted)**, without ever touching its weights or gradients. Transferability alone is a practical, low-cost attack vector against production malware classifiers.

---

## Defense: Curriculum PGD Adversarial Training

The idea is almost embarrassingly simple: if the model gets fooled by something, train it on that something. To harden Model B (ResNet-50), this project uses adversarial training with an **epsilon curriculum** rather than full attack strength from epoch 1 — a technique the literature (Cai et al., ICLR 2018; Sitawarin et al., 2021) shows improves convergence stability and avoids the model collapsing early in training.

**Schedule:** `ε` ramps linearly from `2/255` → `8/255` over the first 4 epochs, then holds at `8/255` for the remainder; `α = 0.25 × ε` at every step. Each mini-batch is split 50/50 — clean and adversarially perturbed (7-step PGD) — with both losses combined. The model builds stable representations on easy examples first, then hardens as difficulty ramps. Small change in procedure, meaningful difference in outcome.

**Robustness comparison — Standard vs Curriculum-PGD-Trained ResNet-50:**

| Attack condition | Standard ResNet-50 | Curriculum-PGD ResNet-50 | Robustness Gain |
|---|---|---|---|
| Clean (no attack) | 99.28% | 98.55% | −0.73 pp |
| **PGD-20** *(seen during training)* | 0.00% | **95.30%** | **+95.30 pp** |
| **DeepFool** *(unseen attack family)* | 0.27–99.28%* | **98.55%** | up to **+98.28 pp** |
| **AdvGAN** *(unseen, generative black-box)* | 49.75% | **98.51%** | **+48.76 pp** |

*\*DeepFool baseline varied across evaluation runs depending on normalization handling in the harness (0.27% under the corrected, matched-normalization protocol — see [Repository Structure](#repository-structure) for the two evaluation scripts and why the later one is authoritative).*

**Key takeaway:** the defense **generalizes far beyond the specific attack it was trained on**. Adversarially trained only against PGD, the model gained substantial robustness against a geometrically different attack (DeepFool) and an entirely generative, surrogate-trained black-box attack (AdvGAN) it never encountered — at a cost of ~0.7 percentage points of clean accuracy. This tracks the theory: PGD approximates the worst-case perturbation inside the ε-ball, so anything weaker already falls inside the region the model has learned to handle.

---

## Results Summary

```
                          Clean     PGD-20      DeepFool     AdvGAN
                          (none)    (seen)      (unseen)     (unseen)
 Standard  ResNet-50      99.28%     0.00%        0.27%       49.75%
 Curriculum-PGD ResNet-50 98.55%    95.30%       98.55%       98.51%
```

- **Undefended models are trivially evadable**: a sub-1%-norm, imperceptible perturbation achieves 100% evasion (DeepFool), and standard PGD collapses accuracy to 0%.
- **Targeted evasion is architecture-specific**: forcing a *specific* benign misclassification transfers poorly across architectures (~3–12%), but **untargeted** evasion transfers strongly (~89–97%) — and "evade, don't care how" is the realistic attacker goal, which happens to be exactly the one that generalizes.
- **A single round of curriculum PGD adversarial training closes almost the entire gap**, across both the attack family it was trained on and two attack families it had never seen, at minimal cost to clean accuracy.


**Hardware notes:** DeepFool full-test-set evaluation (2,209 samples × up to 8 backward passes/iteration × up to 50 iterations) is CPU-feasible but slow (~40–75 minutes on CPU); PGD and AdvGAN evaluation are substantially cheaper. GAN training was run on GPU (30 epochs, ~22.5 min/epoch on a single Kaggle GPU).

---

## Key Findings

1. **No robustness is not a hypothetical risk.** The standard malware classifier is evadable 100% of the time with imperceptible (≤1% relative norm) perturbations — measured on the full held-out test set, not a worst-case theoretical bound.
2. **Black-box attackers don't need model access.** A GAN trained only against a locally-assembled surrogate ensemble degraded the true, never-queried victim model's accuracy by ~89% in the untargeted setting.
3. **Targeted evasion is the harder, more fragile attack; untargeted evasion is the realistic threat.** Security teams should prioritize defenses against *any* misclassification, not just specific target-class evasion, since the latter is what actually transfers across models.
4. **Adversarial training generalizes surprisingly well across attack families**, provided the training perturbation budget isn't trivially small — a single technique (curriculum PGD) restored near-clean accuracy against three structurally different attacks (gradient-based, geometric, generative).
5. **Curriculum scheduling of the perturbation budget matters for trainability**, not just final robustness — jumping straight to full-strength PGD produces harder examples than the model can learn from early on.

---

## Limitations & Future Work

- Robustness was only measured against attacks with L2/L∞ budgets comparable to those used in training/testing here; larger budgets or adaptive white-box attacks against the *hardened* model weren't exhaustively explored (adaptive-attack evaluation is the standard next step for any robustness claim, and the honest way to check whether these numbers reflect genuine hardening or gradient masking).
- Certified/verified robustness bounds (e.g., randomized smoothing) weren't evaluated — every robustness figure here is empirical, not certified.
- The AdvGAN surrogate ensemble used architectures related to the actual victim models (VGG/ResNet family); robustness against surrogates from an unrelated model family (e.g., transformer-based) is untested.
- Detection-based defenses (adversarial example detectors, input sanitization) were out of scope — this project is strictly about *model*-level hardening via adversarial training.
- Real-world malware byte-to-image conversion carries its own semantic constraints (a perturbed image may not correspond to a valid executable) that aren't modeled here — all attacks operate in unconstrained pixel space.
- Targeted black-box transfer never crossed 2% with the PGD baseline; more architectural diversity in the surrogate ensemble, additional input-transformation strategies during training, and cross-domain transferability (does any of this generalize across datasets and problem domains?) are the natural next frontiers.

---

## References

- Moosavi-Dezfooli, S-M., Fawzi, A., Frossard, P. (2016). *DeepFool: A Simple and Accurate Method to Fool Deep Neural Networks.* CVPR.
- Madry, A., Makelov, A., Schmidt, L., Tsipras, D., Vladu, A. (2018). *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR.
- Xiao, C., Li, B., Zhu, J-Y., He, W., Liu, M., Song, D. (2018). *Generating Adversarial Examples with Adversarial Networks (AdvGAN).* IJCAI.
- Cai, Q-Z., Liu, C., Song, D. (2018). *Curriculum Adversarial Training.* ICLR Workshop.
- Sitawarin, C., Chakraborty, S., Wagner, D. (2021). *SAT: Improving Adversarial Training via Curriculum-Based Loss Smoothing.* AISec.
- MITRE ATLAS — *Adversarial Threat Landscape for Artificial-Intelligence Systems.* https://atlas.mitre.org/
- OWASP — *Machine Learning Security Top 10.* https://owasp.org/www-project-machine-learning-security-top-10/

---

## License

Specify your license here (e.g., MIT, Apache 2.0). This project is intended for defensive security research and red-teaming education; the trained attack generators and adversarial-example pipelines should not be used against production systems without authorization.
