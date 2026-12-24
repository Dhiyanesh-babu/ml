# Deep Learning Foundations — Lecture-wise Revision & Interview Notes

Source: YouTube playlist *Foundations of Deep Learning* (Intro + Lec 01–65). Notes derived from auto-generated transcripts; code intentionally omitted.

## Table of Contents

1. Intro — Foundations of Deep Learning: Concepts and Applications
2. Lec 01 — Overview of Machine Learning and Deep Learning
3. Lec 02 — Single Layer Perceptron
4. Lec 03 — Hands-on on Single Layer Perceptron
5. Lec 04 — Multi-Layer Perceptron
6. Lec 05 — Activation and Loss Functions
7. Lec 06 — Gradient Descent Algorithm
8. Lec 07 — Backpropagation in Neural Network
9. Lec 08 — Variants of Gradient Descent and Momentum-Based Techniques
10. Lec 09 — Regularization Techniques in Neural Networks
11. Lec 10 — Hands-on on MLP for Classification Problem
12. Lec 11 — Fundamentals of Image Representation, Image Preprocessing and Data Augmentation
13. Lec 12 — Introduction to Convolutional Neural Networks, Inspiration behind CNN, Key Components of CNN
14. Lec 13 — Convolution for RGB, Pooling Layer and Flatten Layer
15. Lec 14 — Batch Normalization
16. Lec 15 — Hands-on Session on Building a Simple CNN Model (Alzheimer's MRI, 4 classes)
17. Lec 16 — Architecture and Implementation of AlexNet
18. Lec 17 — VGGNet (VGG16 and VGG19) and GoogLeNet
19. Lec 18 — Introduction to ResNet (ResNet-34 and ResNet-50)
20. Lec 19 — Introduction to Transfer Learning
21. Lec 20 — Hands-on: Standard CNN Architectures (VGG16/VGG19) and Transfer Learning
22. Lec 21 — Hands-on: Building a Deep CNN Ensemble Model (Stacking)
23. Lec 22 — Need for XAI, Permutation Channel Importance (PCI), Occlusion Method
24. Lec 23 — SHAP and LIME
25. Lec 24 — Guided Backpropagation
26. Lec 25 — Grad-CAM and Class Activation Maps (CAMs)
27. Lec 26 — Hands-on Implementation of XAI Methods (concepts only)
28. Lec 27 — Image Segmentation
29. Lec 28 — U-Net with Attention and Evaluation Metrics for Segmentation
30. Lec 29 — Object Detection
31. Lec 30 — YOLO v1 for Object Detection
32. Lec 31 — Hands-on Implementation of U-Net (concepts only)
33. Lec 32 — Creating the YAML File for a Custom Dataset (YOLO)
34. Lec 33 — Hands-on Implementation of YOLO (concepts only)
35. Lec 34 — Introduction to Recurrent Neural Networks
36. Lec 35 — Numerical Example for RNN
37. Lec 36 — Vanishing and Exploding Gradients in Neural Networks
38. Lec 37 — Backpropagation Through Time (BPTT)
39. Lec 38 — Hands-on: RNN Model and Its Variants (concepts only)
40. Lec 39 — Introduction to LSTM
41. Lec 40 — Gated Recurrent Unit (GRU)
42. Lec 41 — LSTM Encoder-Decoder Structure
43. Lec 42 — LSTM with Attention
44. Lec 43 — Hands-on: LSTM and Its Variants (concepts only)
45. Lec 44 — Introduction to NLP
46. Lec 45 — Text Preprocessing and Text Representations
47. Lec 46 — Discrete and Distributed Word Representation
48. Lec 47 — Word Embeddings in NLP (GloVe and FastText)
49. Lec 48 — Hands-on Implementation of RNN in NLP Application (Next-word prediction)
50. Lec 49 — Introduction to Autoencoders
51. Lec 50 — Types of Autoencoders
52. Lec 51 — VAE Architecture: Encoder Part
53. Lec 52 — VAE Architecture: Decoder Part
54. Lec 53 — Reparameterization Trick
55. Lec 54 — Hands-on Implementation of Autoencoders
56. Lec 55 — Foundations of Language Modeling and Transformers
57. Lec 56 — Transformer Architectures and Attention Mechanisms
58. Lec 57 — In-context Learning and Self-Supervised Learning in LLMs
59. Lec 58 — Large Language Models: Tokenization, Generation, and Sampling
60. Lec 59 — Pre-training and Instruction Tuning of Large Language Models
61. Lec 60 — Reinforcement Learning for Aligning Large Language Models
62. Lec 61 — Reasoning, Retrieval, and Efficiency in Post-trained LLMs
63. Lec 62 — Evaluation, Benchmarking, and Impact of Foundation Models
64. Lec 63 — LLMs Demo (TA Tutorial)
65. Lec 64 — Diffusion Models for Generative Modelling
66. Lec 65 — GANs and Diffusion Models Demo (TA Tutorial)

---

## Intro — Foundations of Deep Learning: Concepts and Applications

**Course overview (12 weeks, by IISc / RV University faculty)**

| Week | Topics |
|---|---|
| 1-2 | Perceptron, MLP, optimizers, regularization; hands-on SLP and MLP |
| 3-4 | CNNs; AlexNet, VGG, ResNet, GoogLeNet/Inception; transfer learning; ensembles |
| 5 | Explainable AI for vision: LIME, SHAP, occlusion, Grad-CAM, guided backprop |
| 6 | Segmentation and detection: U-Net, attention U-Net, YOLO, Faster R-CNN |
| 7-8 | Sequence models: RNN, LSTM, GRU, their problems, attention |
| 9 | NLP: text preprocessing, Word2Vec, GloVe, sequence models for NLP |
| 10 | Autoencoders and types; unsupervised learning applications |
| 11 | Transformers, self-attention, in-context learning, self-supervised learning |
| 12 | LLMs, RL for fine-tuning, generative models: VAE, GAN, diffusion (Stable Diffusion) |

**Key ideas**
- Why DL: deployed across healthcare (cancer detection from images), energy (equipment failure in smart grids), finance, agriculture, education; powers LLMs such as ChatGPT. Demand for skilled people is rising quickly.
- Course philosophy: balance of concepts and hands-on coding; build intuition, apply concepts to data, interpret model outputs (not just formulas).
- Outcome: a mini-portfolio of DL projects (CNN classifier, autoencoder, etc.).


**Interview Q&A**
1. *Why study deep learning now?* It drives vision, language and generative AI across industries, with strong demand for skills.
2. *What is the learning path?* MLP and optimization -> CNN -> detection/segmentation -> sequence models -> transformers -> LLMs and generative models.
3. *Which techniques give explainability for CNNs?* LIME, SHAP, occlusion, Grad-CAM, guided backpropagation.
4. *Which models handle detection/segmentation?* U-Net, attention U-Net, YOLO, Faster R-CNN.

**Quick revision points**
- Roadmap order to remember: MLP/optimizers -> CNN -> XAI -> detection/segmentation -> RNN/LSTM/attention -> NLP embeddings -> autoencoders -> transformers -> LLM/RL/generative models.
- Every week = theory + lab.

---

## Lec 01 — Overview of Machine Learning and Deep Learning

**1. History of AI / DL (timeline to memorize)**
- 1943: McCulloch and Pitts - first artificial neuron.
- 1950: Alan Turing - Turing test ("can machines think?").
- 1950s-60s: first golden age - Perceptron and ADALINE (adaptive linear neuron).
- 1969: XOR problem (Minsky-Papert) - showed simple (single-layer) networks cannot solve complex tasks -> first AI winter / "dark age".
- 1980s: backpropagation -> second golden age; Neocognitron and CNNs, handwritten digit recognition.
- 2000s: steady progress.
- 2012: AlexNet wins ImageNet -> deep learning revolution.
- 2017: Transformers; then GPT-3, ChatGPT, GPT-4 (human-like text).
- 2025: DeepSeek-R1 era - "third golden age".

**2. Hardware's role**: early CPUs had low speed and memory -> only basic algorithms. Faster processors, large memory, and GPUs/TPUs enabled big models and datasets. Three enablers of DL: data, compute (GPU/TPU), algorithms.

**3. What is ML?** Subset of AI where systems learn from data. Arthur Samuel-style definition: "field of study that gives computers the ability to learn without being explicitly programmed."

**4. Traditional programming vs ML** (example: ovarian cancer diagnosis)

| | Traditional programming | Machine learning |
|---|---|---|
| Input | Data + hand-written rules | Data + labels (answers) |
| Output | Answers | Rules/model learned |
| Example | IF tumor > 5 cm AND CA-125 > 35 AND irregular ultrasound THEN cancer | Train on many patients' imaging, CA-125, age, history, diagnosis; predict likelihood for new patient |
| Limitation | Symptoms vary widely; impossible to enumerate all rules | Needs good, representative data |

**5. Types of ML**
- **Supervised**: labeled dataset (input + correct output), "teacher supervises". Tasks: classification (discrete label; e.g. tumor yes/no) and regression (continuous value; e.g. weather forecast, market prediction). Analogy: teaching a child letters A, B, C with labels.
- **Unsupervised**: unlabeled data; algorithm discovers hidden patterns - mainly clustering (group similar items). Applications: recommender systems (Netflix groups viewers with similar history), customer segmentation, targeted marketing.
- **Reinforcement learning (RL)**: agent interacts with environment, picks actions via a policy, receives reward/penalty (feedback). Learns policy to maximize cumulative reward. Applications: game AI, robot navigation, real-time decision making. Example: robot avoiding fire (negative reward) and going to water (reward).

RL vocabulary: agent, environment, action, policy, reward.

**6. Deep learning**
- Subset of ML based on **artificial neural networks (ANNs)**, mathematical models inspired by brain neurons. Handles large, complex data: images, speech, text.
- Nesting: AI > ML > DL > Generative AI.

**7. ML vs DL (cat/dog classification example)**

| Aspect | Classical ML | Deep learning |
|---|---|---|
| Features | Hand-crafted by human (color histogram, edges, texture) | Learned automatically from raw pixels |
| Classifier | SVM, random forest on those features | CNN end-to-end |
| Representation | Flat, as engineered | Hierarchical: edges -> parts (eyes, ears, fur) -> object |
| Human dependence | High; quality depends on feature design | Low |
| Data need | Works with less data | Needs large data + compute |
| Interpretability | Generally higher | Lower ("black box") |

**8. DL applications**: self-driving cars, machine translation, text generation, speech recognition, face recognition, virtual assistants, fake-news detection, image captioning, medical imaging.

**Common pitfalls**
- Thinking DL always beats ML: on small tabular data classical ML often wins.
- Confusing regression vs classification: continuous vs discrete output.
- Confusing clustering (unsupervised, no labels) with classification.

**Interview Q&A**
1. *Difference between AI, ML, DL?* AI is the broad goal of intelligent machines; ML learns from data; DL is ML using multi-layer neural networks; GenAI is a DL subset that creates content.
2. *How does ML differ from traditional programming?* Traditional: rules + data -> answers. ML: data + answers -> rules (model).
3. *Supervised vs unsupervised vs RL?* Labeled data with targets; unlabeled data finding structure; agent learning from reward feedback in an environment.
4. *Why did deep learning take off around 2012?* Large labeled datasets (ImageNet), GPUs, better techniques (ReLU, dropout, backprop at scale); AlexNet proved it.
5. *Key difference between ML and DL in feature handling?* ML needs manual feature engineering; DL learns hierarchical features end-to-end.
6. *What was the XOR problem?* A single-layer perceptron cannot separate XOR since it is not linearly separable; caused the first AI winter; solved by hidden layers + backprop.
7. *Regression vs classification examples?* Regression: temperature/price prediction; classification: tumor/no tumor, spam/not spam.
8. *When would you prefer classical ML over DL?* Small data, tabular features, need interpretability, limited compute.

**Quick revision points**
- 1943 McCulloch-Pitts, 1950 Turing, 1958 perceptron, 1969 XOR, 1980s backprop, 2012 AlexNet, 2017 Transformer.
- Hardware (GPU/TPU) + data + algorithms = DL boom.
- DL = automatic hierarchical feature learning from raw data.
- Supervised (classification/regression), unsupervised (clustering), RL (reward feedback).

---

## Lec 02 — Single Layer Perceptron

**1. Biological inspiration**
- Brain has billions of interconnected neurons. **Dendrites** receive input; **soma (cell body/nucleus)** integrates (sums) inputs; if the combined signal exceeds a **threshold**, the neuron **fires**; the **axon** carries the electrochemical signal; the **synapse** (gap between axon terminal of one neuron and dendrite of next) converts electrical signal to chemical (neurotransmitters). Stronger signal -> more neurotransmitters -> larger influence. So the synapse decides how much message passes.

**Biological -> artificial mapping**

| Biological | Artificial |
|---|---|
| Dendrites | Inputs x1..xn (features from dataset) |
| Synaptic strength | Weights w |
| Cell body | Node: summation + activation |
| Firing threshold | Activation function |
| Axon | Connection to next neuron |

ANN = computational model working with numbers and arithmetic, inspired by (not identical to) biological neurons.

**2. Mathematical neuron**
- Weighted sum: z = w1x1 + w2x2 + ... + wnxn + b = w^T x + b (transpose needed so vector shapes multiply).
- Output: y_hat = f(z), f = activation.
- Example: hours studied 8, attendance 90, previous grade 75 with weights 0.4, 0.3, 0.2.

**Role of bias b**
- Without bias, if all inputs are zero the neuron outputs zero (no information); bias gives a nonzero baseline.
- Geometrically (y = mx + c): without bias the decision boundary must pass through the origin, causing misclassification; bias shifts the line/hyperplane up/down/left/right, giving flexibility.
- Bias is typically a small constant (a large value would distort the weighted sum). Treated as a weight on an input that is always 1.

**3. Perceptron**
- Invented 1958 by **Frank Rosenblatt**; oldest neural network; for **supervised, binary classification** only (0/1, yes/no).
- Architecture: input layer + output layer, **no hidden layer**; one output neuron for binary output.
- Original aim: logic gates (AND, OR, NOR).
- Activation: **step** (z < 0 -> 0; z >= 0 -> 1) or **threshold** (z >= theta -> 1 else 0).
- Components: inputs, weights, weighted sum + bias, activation, output.

**Worked example (spam)**: x = (4 suspicious words, 0.2 capital ratio, 2 links), w = (0.8, 0.5, 0.3), b = 0.5 -> z = 3.2+0.1+0.6+0.5 = 4.4; threshold 3 -> output 1 = spam.

**4. Perceptron learning algorithm (very important)**
1. Initialize weights and bias randomly; choose learning rate eta.
2. For each sample compute z = w^T x + b, predicted y_hat = f(z).
3. Error = target - predicted (t - y_hat).
4. Update:
   - w_new = w_old + eta * (t - y_hat) * x_i
   - b_new = b_old + eta * (t - y_hat)   (input for bias = 1)
5. Repeat for all samples across epochs until error = 0 (all correct).
- Updates only occur when there is a misclassification (error nonzero).

**Numerical example (lecturer)**: x = (1, 2), t = 1, w = (0.2, -0.5), b = 0.1, eta = 0.1, step: output 0 if z <= 0.
- Iter 1: z = 0.2 - 1.0 + 0.1 = -0.7 -> y_hat 0; error 1 -> w = (0.3, -0.3), b = 0.2.
- Iter 2: z = 0.3 - 0.6 + 0.2 = -0.1 -> y_hat 0; error 1 -> w = (0.4, -0.1), b = 0.3.
- Iter 3: z = 0.4 - 0.2 + 0.3 = 0.5 -> y_hat 1; error 0 -> converged.
- Final boundary: 0.4 x1 - 0.1 x2 + 0.3 = 0.
- Testing: (2,1) -> z = 1.0 -> class 1; (0,5) -> z = -0.2 -> class 0.

**Pitfalls**
- Tying "training stops" to error = 0 only works for linearly separable data; otherwise it never converges.
- Forgetting to update bias.
- Sign confusion: error = target - predicted.

**Interview Q&A**
1. *Who invented the perceptron and when?* Frank Rosenblatt, 1958.
2. *Write the perceptron update rule.* w <- w + eta (t - y_hat) x; b <- b + eta (t - y_hat).
3. *Why do we need bias?* Shifts decision boundary away from origin; prevents zero output when inputs are zero; adds flexibility.
4. *Map biological neuron to artificial neuron.* Dendrite = input, synapse = weight, soma = sum + activation, axon = output connection.
5. *What activation does a perceptron use?* Step/threshold function.
6. *Does the perceptron learning rule use backprop?* No; backprop is for multi-layer networks.
7. *When does perceptron training stop?* When all samples are classified correctly (error zero) or max epochs reached; guaranteed to converge only if data are linearly separable (perceptron convergence theorem).
8. *Role of learning rate?* Scales weight change; too large oscillates, too small slows convergence.

**Quick revision points**
- z = w^T x + b; y = step(z).
- Update only when wrong; error = t - y_hat.
- Output: single neuron, binary; no hidden layer.
- Bias = shifts boundary; weights = synapse strength.

---

## Lec 03 — Hands-on on Single Layer Perceptron

*(Concepts and workflow only; code is implemented separately.)*

**1. Types of perceptron**
- **Single layer perceptron (SLP)**: input + output only; step/threshold activation; for **linearly separable** binary classification; learning via perceptron rule (no backprop).
- **Multi-layer perceptron (MLP)**: input + one or more hidden layers + output; handles linear and **nonlinear** data; **nonlinear activations in hidden layers** (ReLU, Leaky ReLU), different activations at output depending on task; handles classification (including multiclass) and regression; trained with **backpropagation + gradient descent** variants.

| | SLP | MLP |
|---|---|---|
| Hidden layers | None | 1 or more |
| Data | Linearly separable | Non-linear OK |
| Tasks | Binary classification | Classification and regression |
| Training | Perceptron rule | Backprop + gradient descent |
| Activation | Step/threshold | Nonlinear hidden; task-specific output |

Linearly separable: classes separable by a straight line (2D) or hyperplane (higher D).

**2. OR gate worked example (one epoch)**
- Two inputs, one output neuron; threshold activation at 0.5 (z >= 0.5 -> 1 else 0); eta = 0.2; initial w = (0.1, 0.3); bias omitted for simplicity (in practice include).
- Procedure per sample: compute z -> predict -> error (target - computed) -> delta w = eta * error * x -> w_new = w_old + delta w.
- (0,0): z = 0, pred 0, target 0, no change.
- (0,1): z = 0.3 -> pred 0, target 1, error 1, delta w2 = 0.2 -> w = (0.1, 0.5).
- (1,0): z = 0.1 -> pred 0, target 1, delta w1 = 0.2 -> w = (0.3, 0.5).
- Further epochs refine; weights reach (0.5, 0.5) at which all four points classified correctly. Initial (0.1, 0.3) were wrong.
- Lesson: repeat epochs until the error column is all zero; final weights from one epoch carry to the next.

**3. Limitations of SLP (frequently asked)**
1. Only linearly separable data - cannot solve **XOR**.
2. Designed for binary classification only; multiclass and regression need modifications/extensions.
3. Sensitive to initial weights - bad initialization (too large/small) -> slow training, may get stuck at a wrong boundary.
(Also: hard step function is non-differentiable, so no gradient-based learning; no probabilistic output.)

**4. Google Colab essentials**
- Free cloud-hosted Jupyter notebook by Google; no installation; file extension `.ipynb` (Interactive Python Notebook) mixing code cells and rich text cells; run cell with Shift+Enter.
- Runtime menu -> change runtime type -> CPU (default), **GPU or TPU** for faster DL; shows RAM and disk allotted.
- Can save to Drive/GitHub, upload notebooks, load data from links.

**5. Implementation workflow (matches the earlier numerical example)**
- Initialize: input x = (1,2), target 1, weights (0.2, -0.5), bias 0.1, eta 0.1; use NumPy for dot product.
- Steps per epoch: net input = dot(x, w) + b; step activation (>0 -> 1 else 0); error = y - y_pred; update weights and bias; print z, prediction, error.
- Loop over epochs (3 here); results match hand calculation: z = -0.7, -0.1, 0.5; final weights (0.4, -0.1), bias 0.3.
- Test on new data: passes same forward calc; prediction 1.
- Design choices: threshold vs step, eta, number of epochs, initialization.

**Pitfalls**
- Not changing runtime type before running (GPU setting resets session).
- Using the same weights across epochs incorrectly (must carry updated weights forward).
- Believing SLP can solve any logic gate (XOR cannot).

**Interview Q&A**
1. *Why can't SLP solve XOR?* XOR classes cannot be separated by a single line; needs a hidden layer to create nonlinear boundary.
2. *SLP vs MLP?* See table above: hidden layers, nonlinearity, backprop.
3. *What is linear separability?* Existence of a hyperplane w^T x + b = 0 separating the classes.
4. *Why nonlinear activation in hidden layers?* Without it, stacked layers collapse into a single linear map.
5. *How is the learning rate chosen in perceptron?* Small values (0.01-0.5); too big overshoots.
6. *Can an SLP do regression/multiclass?* Not natively; use linear output / multiple output neurons (one-vs-rest) as extensions.
7. *What is an epoch?* One full pass over all training samples.
8. *Why use Colab for DL?* Free GPU/TPU, zero setup, shareable notebooks.

**Quick revision points**
- OR gate converges to weights (0.5, 0.5) with threshold 0.5 and eta 0.2.
- SLP limits: linearly separable only, binary only, init-sensitive.
- MLP = hidden layers + nonlinear activation + backprop.
- Colab: .ipynb, GPU/TPU via runtime type.

---

## Lec 04 — Multi-Layer Perceptron

**1. Definition**: A supervised **feed-forward neural network** with multiple layers: input layer, one or more hidden layers, output layer. Each layer has neurons (perceptrons); layers are **fully connected** (every neuron to all neurons of the next layer); each edge has a weight indicating importance.

**2. SLP vs MLP**
- SLP: inputs directly connected to outputs, no hidden layer.
- MLP: one or many hidden layers between input and output. Needed for complex, **non-linearly separable** data and large volumes of data: image recognition (handwritten digits), NLP (sentiment analysis), speech recognition (voice-to-text).
- Input features must be **numeric**; non-numeric features must be encoded.

**3. Feed-forward computation (2-2-1 example)**
- Weight naming: w_ij = weight from input neuron i to neuron j of next layer (w11: x1 -> hidden neuron 1; w21: x2 -> hidden neuron 1; w12: x1 -> hidden neuron 2; w22: x2 -> hidden neuron 2).
- Hidden neuron 1: z1 = w11 x1 + w21 x2 + b1; a1 = g(z1).
- Hidden neuron 2: z2 = w12 x1 + w22 x2 + b2 (lecturer used b1 in the slide); a2 = g(z2).
- Output neuron: z3 = w1k a1 + w2k a2 (+ bias optional); a3 = g(z3) = y_hat.
- Each neuron = (1) weighted sum, (2) activation.
- Vector form: z[l] = W[l] a[l-1] + b[l]; a[l] = g(z[l]).
- **Forward propagation**: information flows input -> hidden -> output.
- **Loss** L = function(y, y_hat) measures prediction error; goal = minimize.
- Sigmoid example: g(z) = 1/(1 + e^(-z)); inputs x = (1,2), b = 0.5 (numbers worked out for z1, a1, z2, a2, z3, a3).

**4. How the loss is reduced**
- L depends on a3 -> z3 -> (w1k, w2k, a1, a2) -> z1, z2 -> (w11, w21, w12, w22). Loss is a function of all weights.
- **Backpropagation**: compute gradient of loss w.r.t. every weight by chain rule going backward, then update weights (with gradient descent) to reduce loss. Detailed in later lectures.

**5. Shallow vs deep neural networks**

| | Shallow NN | Deep NN |
|---|---|---|
| Hidden layers | 1 | 3 or more (usually) |
| Problems | Simple, near-linear | Complex nonlinear patterns |
| Applications | Linear regression-like, simple binary classification | Image, speech, NLP, complex prediction |
| Feature learning | Limited; needs separate hand-crafted feature extractor | Learns complex hierarchical features itself |
| Cost | Cheap in time/memory/processor | Expensive |

- Classification (dog vs not dog): shallow -> separate feature extractor (feature engineering) then classifier; deep -> feature extraction + classification jointly (end-to-end).
- Rule: use shallow if it solves the task (less compute); use deep for complex work.

**Pitfalls**
- Confusing "multi-layer" with deep: one hidden layer is still shallow.
- Missing the nonlinear activation -> MLP collapses to linear model.
- Forgetting numeric encoding of inputs.
- Loss vs activation confusion (next lecture).

**Interview Q&A**
1. *What is an MLP?* A fully connected feed-forward network with input, hidden, output layers trained with backprop; universal approximator with nonlinear activations.
2. *Why is an MLP better than a single perceptron?* Hidden layers + nonlinear activation let it model non-linearly separable data (e.g., XOR).
3. *What is forward propagation?* Computing z = Wx+b and a = g(z) layer by layer to get output and loss.
4. *What is backpropagation at a high level?* Chain-rule gradients of the loss w.r.t. weights propagated backward, used to update weights.
5. *Shallow vs deep network?* One vs multiple hidden layers; deep learns hierarchical features.
6. *What does "feed-forward" mean?* No cycles; information flows one direction.
7. *How many parameters in a 2-2-1 net with biases?* 2*2 + 2 + 2*1 + 1 = 9.
8. *Why is loss a function of all weights?* Output is a composition of layer computations involving every weight.

**Quick revision points**
- MLP = input + hidden(s) + output, fully connected, feed-forward.
- z = Wx + b, a = g(z); loss compares y and y_hat.
- Backprop = gradient of loss wrt weights via chain rule.
- Deep (>=3 hidden) learns features automatically; shallow needs handcrafted features.

---

## Lec 05 — Activation and Loss Functions

**1. Activation function (AF)**
- Mathematical function applied to a neuron's weighted sum z = w^T x + b; decides what is passed to the next layer (a "gate"): a = g(z).
- Purpose: **introduce non-linearity**. Real data (image, text, speech) has nonlinear input-output relations. Without nonlinearity, any number of hidden layers collapses into one linear regression model.
- Applied in all hidden layers and the output layer.

**2. Types and properties**

| AF | Formula | Range | Use | Notes |
|---|---|---|---|---|
| Linear / identity | f(z) = z | (-inf, inf) | Output layer of regression | No transformation |
| Sigmoid | 1 / (1 + e^-z) | (0, 1) | Output of binary classifier (1 neuron); multi-label outputs | Probability-like; saturates, vanishing gradient, not zero-centered |
| Tanh | (e^z - e^-z)/(e^z + e^-z) | (-1, 1) | Hidden layers (older nets) | Zero-centered -> helps learning in later layers; still saturates |
| Softmax | e^(z_i) / sum_j e^(z_j) | (0,1), sums to 1 | Output of multiclass classifier | One neuron per class; outputs are probabilities |
| ReLU | max(0, z) | [0, inf) | Default for hidden layers | Cheap, sparse activation, derivative 0 or 1; **dying ReLU** problem |
| Leaky ReLU | z if z>0 else 0.01 z | (-inf, inf) | Fix dying ReLU | Small slope for negatives keeps gradient alive |

- **Dying ReLU**: neurons with large negative inputs output 0 with zero gradient, so weights never update; the neuron is permanently inactive. Leaky ReLU avoids it.
- ReLU sparsity: roughly half the neurons are off at a time -> efficient compute.
- Softmax example: five fruit classes -> outputs like banana 0.02, apple 0.90, black grapes 0.01, orange 0.02 ... highest probability = predicted class. (Lecturer slip: probabilities sum to **1**.)

**3. Loss function**
- Measures how far predicted output y_hat is from ground truth y; training minimizes it.

**Regression losses**
- MSE = (1/n) sum (y_i - y_hat_i)^2
- MAE = (1/n) sum |y_i - y_hat_i|
- Squaring or absolute value avoids positive and negative errors canceling.
- MSE is **sensitive to outliers** (squares large errors); MAE is robust. Example: errors (0.1, 0.5, 0.3): MSE 0.116, MAE 0.3; errors (1, 5, 3): MSE 11.67, MAE 3.
- MSE is smooth/differentiable everywhere; MAE has a non-smooth gradient at 0 (constant gradient magnitude).

**Classification losses**

| Task | Output neurons | Output AF | Loss |
|---|---|---|---|
| Binary (spam / not spam) | 1 | Sigmoid | Binary cross entropy (log loss) |
| Multiclass (one of C classes) | C | Softmax | Categorical cross entropy |
| Multi-label (several labels may co-occur) | L (one per label) | Sigmoid per output | BCE per label, summed |
| Regression | 1 (or more) | Linear | MSE / MAE |

- **BCE** per sample: L = -[ y log(y_hat) + (1-y) log(1 - y_hat) ]; averaged over samples. Threshold 0.5 -> class 1 if y_hat > 0.5. Confident wrong predictions are penalized heavily (loss -> infinity); correct confident -> ~0. Numerical example: y = (1,0,0,1), y_hat = (0.8, 0.2, 0.6, 0.9) -> loss 0.367 (natural log).
- **Categorical cross entropy (softmax loss)**: L = - sum_i y_i log(y_hat_i), with y one-hot (e.g. cat = [0,1,0,0]); only the true class's log-probability matters. Logits -> softmax -> probabilities (e.g. 0.775 for dog).
- **One-hot encoding**: each class becomes a vector with a single 1 and zeros.
- **Multi-label**: independent sigmoid for each label; labels like [cat, bird, flower] -> [1,1,0].
- **KL divergence** (Kullback-Leibler): used when outputs are probability distributions (e.g. generative models: VAE). D_KL(P||Q) = sum_i P_i log(P_i / Q_i) (integral for continuous). Properties: >= 0; = 0 iff P = Q; **asymmetric**: D_KL(P||Q) != D_KL(Q||P); so not a true distance.

**4. Designing the network architecture**
- Input neurons = number of features (e.g. Iris: 4).
- Hidden layers/neurons depend on task complexity (few for simple, more for complex high-dimensional).
- Output neurons: binary 1; multiclass = #classes; multi-label = #labels; regression = 1.
- Real examples: MNIST digits -> 10 neurons, softmax, categorical CE. Spam -> 1, sigmoid, BCE. Image tagging (cat/dog/bird co-exist) -> 3, sigmoid, BCE. Stock price -> 1, linear, MSE.
- Reference texts: Bishop and Bishop "Deep Learning: Foundations and Concepts"; Goodfellow-Bengio-Courville "Deep Learning".

**Pitfalls**
- Using softmax for multi-label (forces classes to compete) - use sigmoid.
- Using MSE with sigmoid/softmax for classification - slow learning; use cross entropy.
- Sigmoid/tanh in deep hidden stacks -> vanishing gradients.
- Forgetting one-hot targets for categorical CE (or use integer labels with the sparse variant).
- High learning rate with ReLU can kill many neurons.

**Interview Q&A**
1. *Why do we need activation functions?* To add nonlinearity; otherwise the network is just a linear model regardless of depth.
2. *Sigmoid vs softmax?* Sigmoid: independent probability per output (binary/multi-label); softmax: normalized distribution across mutually exclusive classes.
3. *Why is ReLU the default?* Cheap, sparse, non-saturating for positive inputs (mitigates vanishing gradient), gradient 0/1.
4. *What is dying ReLU and fixes?* Neurons stuck at zero output with zero gradient; use Leaky ReLU/PReLU/ELU, lower learning rate, good initialization.
5. *MSE vs MAE?* MSE penalizes large errors more, sensitive to outliers, smooth; MAE robust, less smooth. Huber combines.
6. *Why cross entropy for classification rather than MSE?* Gradients stay large when predictions are confidently wrong; matches maximum likelihood of Bernoulli/categorical outputs.
7. *Why tanh preferred over sigmoid in hidden layers?* Zero-centered outputs give better-conditioned gradients; but both saturate.
8. *What is KL divergence and is it symmetric?* Measures how distribution Q differs from P; not symmetric; zero only when equal.

**Quick revision points**
- Regression: linear + MSE/MAE. Binary: sigmoid + BCE. Multiclass: softmax + CCE. Multi-label: sigmoid + BCE per label.
- ReLU hidden default; Leaky ReLU for dying ReLU.
- MSE outlier-sensitive; MAE robust.
- KL(P||Q) >= 0, asymmetric.
- Output neurons: 1 / #classes / #labels.

---

## Lec 06 — Gradient Descent Algorithm

**1. Optimization**
- Optimization = minimizing or maximizing a mathematical function. In NN, optimizers adjust **weights and biases (parameters theta)** to minimize the loss so predictions get close to ground truth.
- **Gradient descent (GD)**: a **first-order, iterative minimization** method using gradients (derivatives) obtained through the chain rule (backprop).
- Analogy: a cyclist on a foggy hill who cannot see the landscape but feels the slope under his feet and always steps downhill.

**2. Calculus recap**
- Derivative: L(w) = 3w^2 -> dL/dw = 6w.
- Partial derivative: L(w,b) = 3w^2 + b^2 -> dL/dw = 6w, dL/db = 2b (others held constant).
- **Gradient**: vector of all partial derivatives; for a function of n variables it is n-dimensional. Points in the direction of steepest increase.
- Loss surface: axes = weights, bias; height = loss. Random moves have no direction; gradient gives a structured descent direction.

**3. Derivation of the update rule (Taylor series argument)**
- theta = [w, b]. Update: theta_new = theta + eta * u, where u is the direction (delta theta) and eta > 0 small step.
- First-order Taylor: L(theta + eta u) ~= L(theta) + eta * u^T grad L(theta).
- We want new loss < old loss -> eta * u^T grad L must be negative (and as negative as possible). eta must stay positive (negative would reverse direction).
- u^T grad L is most negative when angle between u and grad L is 180 degrees -> **move opposite to the gradient**.
- Update rule: **theta_(t+1) = theta_t - eta * grad L(theta_t)**; i.e. w_(t+1) = w_t - eta dL/dw; b_(t+1) = b_t - eta dL/db.
- Algorithm: initialize theta randomly; t = 0; while t < max_iterations (e.g. 500-1000): compute gradient, update, t++. Stop at convergence (gradient ~ 0 / loss stops decreasing).

**4. Learning rate (eta)**
- Hyperparameter controlling step size; must be positive. Typical defaults: 0.001, 0.01, 0.03, 0.1, 0.3.

| eta | Behaviour |
|---|---|
| Too small | Very slow convergence, many steps |
| Too large | Overshoots, oscillates or diverges; misses the minimum |
| Optimal | Fast convergence without overshoot |

**5. Convex vs non-convex loss**
- **Convex**: line segment between any two points lies above the curve (e.g. f(x) = x^2); single global minimum; GD converges to it (with suitable eta).
- **Non-convex** (neural networks): many local minima, maxima, saddle points.
- **Global minimum**: f(x*) <= f(x) for all x. **Local minimum**: f(x*) <= f(x) for x within some neighborhood |x - x*| < delta.
- At any minimum, gradient = 0, so GD can stall at a **local minimum** or a **saddle point** (gradient zero but neither min nor max; flat region curving up in one direction and down in another). When gradient = 0, theta_(t+1) = theta_t -> learning stops.
- Remedies (momentum, adaptive optimizers, stochasticity) come in the next lecture.

**Pitfalls**
- Confusing gradient direction: gradient points uphill; you subtract it.
- Choosing eta by guess without monitoring the loss curve.
- Believing GD guarantees global minimum for NNs (only for convex).
- Treating gradient = 0 as proof of optimum (could be saddle).
- Unscaled features create elongated loss surfaces and slow, zig-zag descent.

**Interview Q&A**
1. *Why do we move opposite to the gradient?* Gradient is direction of steepest ascent; the dot product with the update direction is most negative at 180 degrees, giving the largest loss decrease.
2. *Write the GD update rule.* theta <- theta - eta * grad L(theta).
3. *What is the learning rate and what are the effects of extremes?* Step size; too small -> slow, too large -> divergence/oscillation.
4. *Why "first-order"?* Uses only first derivatives (the gradient), not Hessian.
5. *Convex vs non-convex?* Convex has one global min; DL losses are non-convex with local minima and saddle points.
6. *What is a saddle point and why is it a problem?* Gradient zero but not a minimum; GD stalls.
7. *How is the gradient computed in a network?* By backpropagation (chain rule).
8. *Why use Taylor series in derivation?* Linear approximation of loss near theta shows which direction reduces loss.
9. *What are the stopping criteria?* Max iterations, small gradient norm, small loss change, validation performance.

**Quick revision points**
- Gradient = vector of partials; points uphill.
- theta_(t+1) = theta_t - eta grad L.
- eta > 0: small -> slow; large -> oscillate/diverge.
- Convex -> global min guaranteed; non-convex -> local minima, saddle points (gradient 0 -> no update).

---

## Lec 07 — Backpropagation in Neural Network

**1. Purpose**: Gradient descent needs dL/dw and dL/db for **every** parameter. Backpropagation (backprop) is the structured, efficient way to compute these gradients using the **chain rule**, starting from the loss at the output and moving **backward** layer by layer, reusing already computed terms.

**2. Toy network used (2-3-1, sigmoid everywhere)**
- Inputs x1, x2 -> hidden layer: z_j^(1) = w_1j^(1) x1 + w_2j^(1) x2 (+ bias); h_j = sigmoid(z_j^(1)), j = 1..3.
- Output: z^(2) = h1 w1^(2) + h2 w2^(2) + h3 w3^(2); y = sigmoid(z^(2)).
- Superscript = layer index. t = target, y = prediction.
- Loss (MSE with 1/2 for convenience): L = (1/2n) sum (t - y)^2. The 1/2 cancels the 2 produced by differentiation.

**3. Key derivative: sigmoid**
- sigma(x) = 1/(1 + e^-x); **sigma'(x) = sigma(x) (1 - sigma(x))**. So derivative is expressed via the neuron's own output: y(1 - y) or h(1 - h). Max 0.25 at x = 0 (cause of vanishing gradient).

**4. Output-layer weight (e.g. w1^(2))**
Chain: dL/dw1^(2) = (dL/dy) (dy/dz^(2)) (dz^(2)/dw1^(2)).
- dL/dy = (1/n) sum (y - t)   [the 1/2 cancels the 2; sign from d(t-y)/dy = -1]
- dy/dz^(2) = y(1 - y)
- dz^(2)/dw1^(2) = h1
- Result: **dL/dw1^(2) = (1/n) sum (y - t) * y(1 - y) * h1**. Same for w2^(2), w3^(2) with h2, h3.

**5. Hidden-layer weight (e.g. w11^(1))**
Chain: dL/dw11^(1) = (dL/dh1)(dh1/dz1^(1))(dz1^(1)/dw11^(1)).
- dz1^(1)/dw11^(1) = x1
- dh1/dz1^(1) = h1(1 - h1)
- dL/dh1 = (dL/dy)(dy/dz^(2))(dz^(2)/dh1) = (y - t) * y(1 - y) * w1^(2) (averaged over n)
- Result: **dL/dw11^(1) = (1/n) sum (y - t) y(1-y) w1^(2) h1(1-h1) x1**.
- Observation: the output-layer terms (y - t) y(1-y) are **reused**; hidden gradient = (error signal propagated back through the outgoing weight) x (local derivative) x (input). This reuse is why backprop is efficient (dynamic programming over the computation graph).

**6. Update**
- Stack all first-layer weights in a vector W1; gradient is the vector of partials.
- W(t+1) = W(t) - eta * grad_W L evaluated at W(t); same for biases b(t+1) = b(t) - eta * grad_b L.
- Bias gradients follow the same chain with dz/db = 1.

**7. Training loop (general)**
1. Forward pass: compute z, a at every layer, then loss.
2. Backward pass: compute dL/d(output), propagate to earlier layers with chain rule; compute weight/bias gradients.
3. Update parameters with GD (or variant).
4. Repeat for batches/epochs.

**Delta view (general formulas)**: output delta = dL/dz_L; hidden delta_l = (W_(l+1)^T delta_(l+1)) * g'(z_l); dL/dW_l = delta_l a_(l-1)^T; dL/db_l = delta_l.

**Pros/cons**
- Pros: exact gradients, cost ~ same as one forward pass, scales to millions of parameters, enabled modern DL.
- Cons: requires differentiable activations/loss; stores activations (memory); vanishing/exploding gradients in deep nets; sigmoid derivative <= 0.25 shrinks the signal each layer.

**Pitfalls**
- Forgetting to cache forward-pass values (z, a) needed in the backward pass.
- Sign errors with (y - t) vs (t - y).
- Treating "backprop" as the optimizer - it only computes gradients; GD/Adam updates weights.
- Using hard step activation (zero derivative) - no gradient flows.

**Interview Q&A**
1. *What is backpropagation?* Algorithm applying the chain rule to compute gradients of loss w.r.t. all weights by propagating error backward through the network.
2. *Backprop vs gradient descent?* Backprop computes gradients; GD uses them to update parameters.
3. *Why is the sigmoid derivative convenient?* sigma' = sigma(1 - sigma), reusing the forward output.
4. *Why does backprop suffer from vanishing gradients with sigmoid?* Product of many factors <= 0.25 (and small weights) shrinks exponentially in depth; ReLU, good init, residual connections, batch norm help.
5. *Why is backprop efficient?* Shared sub-expressions are computed once, moving from output to input; cost O(#parameters).
6. *Why 1/2 in MSE?* Cancels the exponent 2 when differentiating.
7. *What must be stored from forward pass?* Pre-activations z and activations a for each layer.
8. *Does backprop work with ReLU?* Yes; derivative is 0 or 1 (subgradient at 0).

**Quick revision points**
- Chain rule: dL/dw = dL/dy * dy/dz * dz/dw, going backward.
- sigma' = sigma(1 - sigma); output gradient = (y - t) y(1-y) h.
- Hidden gradient reuses downstream error and outgoing weight.
- Update: W <- W - eta grad; biases too.

---

## Lec 08 — Variants of Gradient Descent and Momentum-Based Techniques

**1. Variants by data used per update** (update: theta_new = theta_old - eta * grad L)

| Variant | Data per update | Convergence path | Speed | Notes |
|---|---|---|---|---|
| Batch GD | All N samples (one update per epoch) | Smooth, stable, true gradient | Slow on large data; memory heavy | Deterministic |
| Stochastic GD (SGD) | One randomly chosen sample | Noisy, zig-zag | Fast per update | Gradient is a point estimate of the true gradient -> noise; noise can help escape local minima |
| Mini-batch GD | Small subset (e.g. 32/64/128) | Moderate noise | Between the two; GPU-friendly | **Most used in practice** |

- "Stochastic" = randomness from random sampling of data points.
- Cost function = average of errors over data points; epoch = one pass over the data.
- **Contour plots**: 2D view of the 3D loss surface (weights, bias vs loss). Each contour = equal loss; closely spaced contours = steep slope; widely spaced = gentle slope.

**2. Problem: plateaus / gentle slopes**
- Update size = eta * g_t; where the gradient is small, steps are tiny, so GD crawls across plateaus.

**3. Momentum (SGD with momentum)** - ball rolling downhill builds inertia.
- update_t = gamma * update_(t-1) + eta * g_t
- w_(t+1) = w_t - update_t
- gamma in [0,1] (commonly 0.9) = how much history to keep. Accumulates past gradients -> speeds along consistent directions, dampens oscillations along noisy directions, helps pass plateaus and shallow local minima.
- Drawback: momentum can **overshoot** the minimum, then come back -> oscillations before convergence.

**4. Nesterov Accelerated Gradient (NAG)** - "look ahead before you jump".
- Look-ahead weight: w_look = w_t - gamma * update_(t-1) (partial update using momentum only).
- update_t = gamma * update_(t-1) + eta * grad L(w_look)
- w_(t+1) = w_t - update_t
- Gradient computed at the anticipated position, so if momentum is about to overshoot, the gradient there points back and corrects early -> fewer oscillations than classical momentum.

**5. Single learning rate problem**
- Steep slope (large g_t) + large eta -> drastic updates; gentle slope (small g_t) + small eta -> negligible updates. One fixed eta does not fit all regions or all parameters.
- **Learning-rate decay schedules**:
  - Time-based: eta_t = eta_0 / (1 + k t)
  - Exponential: eta_t = eta_0 * e^(-k t)
  (k is a hyperparameter e.g. 0.1, 0.01; t = step.)

**6. Sparse vs dense data**
- Sparse: most feature values are zero (e.g. one-hot movie-watched features) -> gradient for weights tied to those features is mostly zero/small -> rarely updated. Dense: values in most cells -> frequent large updates.
- Motivation for per-parameter adaptive learning rates: rare features need larger effective steps; frequent features smaller.

**7. Adaptive optimizers**

| Optimizer | Key equations | Idea | Limitation |
|---|---|---|---|
| **AdaGrad** | v_t = v_(t-1) + g_t^2; w_(t+1) = w_t - eta / sqrt(v_t + eps) * g_t | Accumulate sum of squared gradients; big past gradients -> smaller learning rate; sparse params keep larger rate. Good for sparse data | v_t only grows -> learning rate decays aggressively toward zero; training stalls before convergence |
| **RMSProp** | v_t = beta v_(t-1) + (1-beta) g_t^2; w_(t+1) = w_t - eta/sqrt(v_t + eps) g_t; beta ~ 0.9-0.95 | **Exponentially decaying average** of squared gradients; old gradients' weight decays (shown by expanding terms: g0^2 weight 0.05 -> 0.0475 -> 0.045 ...) | Still needs eta; no momentum |
| **Adam** (adaptive moment estimation) | m_t = beta1 m_(t-1) + (1-beta1) g_t; v_t = beta2 v_(t-1) + (1-beta2) g_t^2; m_hat = m_t/(1-beta1^t); v_hat = v_t/(1-beta2^t); w_(t+1) = w_t - eta m_hat / (sqrt(v_hat) + eps) | Momentum (first moment) + RMSProp (second moment) + bias correction. **Default choice** | Can generalize slightly worse than SGD+momentum in some vision tasks; weight decay handled better by AdamW |
| **AdaDelta** | v_t = beta v_(t-1) + (1-beta) g_t^2; delta_w_t = - sqrt(u_(t-1)+eps)/sqrt(v_t+eps) * g_t; u_t = beta u_(t-1) + (1-beta) delta_w_t^2; w_(t+1) = w_t + delta_w_t | **No initial learning rate**; ratio of running RMS of past updates (numerator, one step behind) to RMS of gradients (denominator) acts as the effective learning rate: small on steep slopes, larger on gentle slopes | Less common today |

- Typical Adam defaults: beta1 = 0.9, beta2 = 0.999, eps = 1e-8, eta = 0.001.
- Bias correction in Adam fixes the underestimation of m and v at early steps when initialized at zero.
- Same update logic applies to biases.

**Pros/cons summary**
- Momentum: faster, smoother, but overshoot. NAG: reduces overshoot.
- Adaptive methods: less learning-rate tuning, handle sparse features; but more memory (extra state per parameter).

**Common pitfalls**
- Equating "SGD" with batch size 1 only; in practice "SGD" usually means mini-batch SGD.
- Forgetting to shuffle data each epoch.
- Using AdaGrad for long training (rate vanishes).
- Using too large a learning rate with Adam; not decaying eta for final convergence.
- Batch size too large -> sharp minima / worse generalization; too small -> noisy, slow on GPU.

**Interview Q&A**
1. *Batch vs SGD vs mini-batch?* All data / one sample / small subset per update; trade-off between stability, noise and speed; mini-batch is standard.
2. *Why does SGD's noise sometimes help?* Escapes shallow local minima/saddles and acts as implicit regularization.
3. *How does momentum work and what is gamma?* Exponentially weighted history of gradients; gamma (0.9) controls retention; speeds convergence and damps oscillations.
4. *Difference between momentum and Nesterov?* Nesterov evaluates the gradient at the look-ahead point, correcting overshoot earlier.
5. *Why does AdaGrad fail in long training?* Cumulative sum of squared gradients grows monotonically, shrinking the effective learning rate to ~0.
6. *How does RMSProp fix it?* Uses exponentially decaying average so old gradients are forgotten.
7. *Explain Adam.* Combines momentum (first moment) and RMSProp (second moment) with bias correction; adaptive per-parameter learning rates.
8. *What is special about AdaDelta?* No global learning rate; effective step from ratio of accumulated updates to accumulated gradients.
9. *Which optimizer would you pick by default?* Adam/AdamW; SGD + momentum with schedule for best final accuracy in CNNs.

**Quick revision points**
- Batch (stable, slow) / SGD (noisy, fast) / mini-batch (practical).
- Momentum: v = gamma v + eta g; NAG: gradient at look-ahead.
- AdaGrad: sum g^2 (decays too much); RMSProp: EMA of g^2; Adam = momentum + RMSProp + bias correction; AdaDelta: no eta.
- LR decay: time-based 1/(1+kt), exponential e^(-kt).
- Sparse features benefit from adaptive learning rates.

---

## Lec 09 — Regularization Techniques in Neural Networks

**1. Underfitting, good fit, overfitting**
- **Underfitting**: model too simple; misses the pattern (high bias; poor on train and test).
- **Overfitting**: model learns pattern **plus noise**; excellent on training data, poor on unseen data (high variance; cannot generalize). More complex model -> higher overfitting tendency.
- **Regularization** = set of methods that reduce overfitting / improve generalization.
- Methods covered: L1, L2, data augmentation, early stopping, dropout.

**2. L1 regularization (Lasso)**
- LASSO = Least Absolute Shrinkage and Selection Operator.
- Loss_L1 = Loss + lambda * sum_i |w_i|; penalty = lambda x (L1 norm of weights). lambda = hyperparameter controlling regularization strength.
- Gradient of the penalty = lambda * sign(w): **constant** magnitude independent of w, so it pulls weights toward zero at a constant rate until they become **exactly zero** -> **feature selection**, sparse model, simpler -> less overfitting.
- Robust to outliers (penalty linear in |w|).

**3. L2 regularization (Ridge / weight decay)**
- Loss_L2 = Loss + lambda * sum_i w_i^2 (L2 norm squared).
- Gradient of penalty = 2 * lambda * w: proportional to the current weight, so as w shrinks the pull weakens -> weights become **small but never exactly zero**; no feature selection.
- Squared term amplifies the contribution of large errors/outliers -> less robust.
- Norm reminders: for x = (-3, 4, 5, -2): L1 norm = 3+4+5+2 = 14; L2 norm = sqrt(9+16+25+4) = sqrt(54).

| | L1 (Lasso) | L2 (Ridge) |
|---|---|---|
| Penalty | lambda sum abs(w) | lambda sum w^2 |
| Penalty gradient | constant (lambda sign w) | 2 lambda w |
| Weights | Can be exactly 0 (sparse) | Small, nonzero |
| Feature selection | Yes | No |
| Outliers | Robust | Sensitive |
| Best for | High-dimensional data, want sparsity | Correlated features (multicollinearity), keep all features |
| Solution | Not always unique | Unique, smooth |

- Choose L1 for high-dimensional data like healthcare with many irrelevant features; L2 for highly correlated features (finance) since dropping one correlated feature can hurt predictions.
- **Elastic Net** = L1 + L2 combined (interview extra).
- Larger lambda -> more regularization -> risk underfitting; lambda = 0 -> no regularization.

**4. Data augmentation**
- Create new training samples by applying random **label-invariant** transformations to existing data: horizontal/vertical flip, rotation (+/-45), cropping, scaling, blur, noise, brightness/contrast/saturation changes, grayscale. One image -> many.
- Why it regularizes: exposes network to diverse examples, improving generalization; also essential when data are scarce since deep nets need lots of data.
- Care: transformations must preserve the label (e.g. flipping 6 vs 9 or text can change meaning).

**5. Early stopping**
- Plot loss vs epochs: training loss keeps decreasing; **validation loss** decreases, then rises -> overfitting begins at the minimum of validation loss.
- Monitor validation loss periodically (every few epochs); stop if it fails to improve for a predefined number of epochs called **patience**; restore best weights.
- Benefits: prevents overfitting and saves computation. Needs a held-out validation set. Acts like implicit L2-type regularization.

**6. Dropout**
- During each training iteration, randomly set a fraction p of neurons to zero ("thinned network"); with n neurons there are 2^n possible thinned networks. Prevents co-adaptation / over-reliance on specific neurons; acts like training and averaging an **ensemble** of many sub-networks.
- Procedure: choose dropout probability p (keep prob = 1 - p); generate binary mask per layer; multiply mask with activations elementwise; **scale** surviving activations by 1/(1 - p) (inverted dropout); update only weights of active edges.
- Example: p = 0.2, keep 0.8, x = (2, -1.5, 0.5); mask (1,0,1) -> (2, 0, 0.5) -> scaled by 1/0.8 = 1.25 -> (2.5, 0, 0.625).
- **At test time**: no dropout and no scaling (all neurons on). Scaling during training keeps expected activation consistent between train and test.
- Cons: longer training time (noisier gradients, more epochs). Typical p: 0.2-0.5 for hidden layers (lower for input layer).

**Other related ideas (interview extras)**: batch normalization (mild regularizer), reducing model capacity, more data, weight decay in optimizers (AdamW), label smoothing, cross-validation for selecting lambda.

**Pitfalls**
- Applying dropout at inference.
- Tuning hyperparameters on the test set; no validation set for early stopping.
- Too strong lambda or dropout -> underfitting.
- Regularizing bias terms (usually not done).
- Augmenting validation/test data (only train).

**Interview Q&A**
1. *What is overfitting and how to detect it?* Train performance >> validation performance; validation loss rising while training loss falls.
2. *Why does L1 give sparsity but L2 doesn't?* L1 gradient constant -> pushes to zero; L2 gradient shrinks proportionally with weight -> asymptotically approaches zero.
3. *When choose L1 vs L2?* L1: high-dim, feature selection; L2: correlated features, smooth shrinkage.
4. *Explain dropout and why scaling by 1/(1-p).* Randomly zeroes neurons in training for ensemble effect; scaling preserves expected activation so test-time (all neurons on) matches.
5. *What is early stopping and patience?* Stop when validation loss stops improving for `patience` epochs.
6. *How does data augmentation regularize?* Increases effective data diversity, forces invariance.
7. *Role of lambda?* Trade-off between data fit and weight magnitude.
8. *Is dropout used in test?* No.
9. *How do L2 regularization and weight decay relate?* Equivalent for plain SGD; differ for adaptive optimizers (hence AdamW).

**Quick revision points**
- L1 = sum|w| (sparse, feature selection, outlier robust); L2 = sum w^2 (small weights, no zeros).
- Dropout: train only, scale 1/(1-p), ensemble effect.
- Early stopping: watch validation loss, patience.
- Augmentation: label-invariant transforms, more diverse data.

---

## Lec 10 — Hands-on on MLP for Classification Problem

*(Workflow, design choices and lessons only; no code.)*

**1. Problem and dataset**
- Task: **binary classification** of ovarian tumor as benign (0) vs malignant (1) from clinical/biochemical data.
- Data: ~349 samples, 49 features + 1 label column (type). Feature groups: tumor markers (e.g. CA-125), liver function/metabolic enzymes, kidney function and electrolytes, blood cell counts, white-cell parameters, clinical variables, demographic (age).
- Feature scales vary hugely (some values in hundreds, others ~0.01) -> must be normalized.

**2. Environment**
- Google Colab (cloud notebook). Data stored in Google Drive: mount Drive via the file panel, copy the file path, read it into a table (CSV reader; Excel reader for xlsx). Inspect with head (first 5 rows, or n rows), tail, and shape (rows, columns).
- Libraries: pandas (tables), NumPy, scikit-learn (preprocessing, split, metrics), Keras/TensorFlow (model).

**3. Workflow (pipeline to remember)**
1. **Load & inspect** data (head, shape).
2. **Separate features (X) and target (y)**: drop the label column from X (axis = 1 means column; axis = 0 would drop rows).
3. **Preprocess - Min-Max scaling**: x' = (x - x_min) / (x_max - x_min) -> each feature in [0, 1]; avoids features with large magnitudes dominating (false importance). fit_transform = learn min/max per column (fit) + apply (transform). Do not scale the target.
   - Alternative: standardization (z-score). Best practice: fit scaler on training data only, then transform test (avoid leakage) - lecturer scaled before splitting; note as a pitfall.
4. **Train/test split** (80/20 here; 70/30 or 75/25 also fine; test size is a hyperparameter; give more to training). **random_state** fixes the shuffle so the split and results are reproducible; without it every run gives a different split and different accuracy.
5. **Build a Sequential model** (layers stacked in order; Dense = fully connected layer with weights and biases handled automatically):
   - Input: 49 neurons (= number of features), specified via input dimension on the first hidden layer.
   - Hidden layer 1: 32 neurons, ReLU. Hidden layer 2: 32 neurons, ReLU (number of layers/neurons are hyperparameters).
   - Output: 1 neuron, **sigmoid** (probability for binary classification).
6. **Compile**: loss = **binary cross entropy**; optimizer = Adam (could be RMSProp, SGD+momentum, AdaDelta...); metric = accuracy. Compiling defines how error is computed, how weights are updated through backprop, and what is monitored.
7. **Fit**: epochs = 15, batch size = 32. Training samples ~ 279 (80% of 349); steps per epoch = ceil(279/32) = 9; one epoch = nine mini-batches covering all training data. Result: training accuracy ~79%, loss ~0.45.
8. **Predict**: model outputs probabilities; apply a **0.5 threshold** (>0.5 -> 1 else 0), cast to integer; compare with y_test side by side.
9. **Evaluate**: test accuracy ~80% (training 79.2%), confusion matrix, classification report (precision, recall, F1).

**4. Reading the confusion matrix**
| | Predicted positive | Predicted negative |
|---|---|---|
| Actual positive | TP (good) | FN (bad) |
| Actual negative | FP (bad) | TN (good) |
- Main diagonal (TP, TN) = correct; off-diagonal (FP, FN) = errors. In medical use both FP (needless worry/treatment) and FN (missed cancer) are costly; FN usually worse -> prioritize recall/sensitivity.
- Metrics: accuracy = (TP+TN)/total; precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = harmonic mean.

**5. Improving the model (hyperparameters)**
- More epochs, smaller/larger batch size, different optimizer or learning rate, more/fewer hidden layers and neurons, different test split size, plus regularization.
- Convert to other tasks: **multiclass** -> output neurons = #classes, softmax, categorical cross entropy; **regression** -> linear output, MSE loss/metric.

**6. Regularization in practice**
- Idea: deliberately make training slightly harder so test performance improves. Not helpful (even harmful) for tiny, clean, simple datasets - works best with larger data.
- **Dropout**: can apply at input (e.g. 20% of 49 features dropped) or after hidden layers (add a dropout layer after each Dense). Typical rate 0.2-0.5; start with 0.2.
- **Early stopping**: monitor validation loss; **patience = 5** (stop after 5 epochs without improvement); **restore best weights = True**; set validation split (e.g. 0.2 of the training data). Allowed 100 epochs but stopped at ~36.
- **L1/L2 weight regularization**: add lambda * |w| or lambda * w^2 penalty to the loss through a kernel regularizer on a layer; framework adds it to loss automatically; lambda is a hyperparameter.
- Batch normalization mentioned as a later topic.
- Note: perfect training fit (no misclassifications) suggests memorization -> overfitting; regularize.

**Lessons / pitfalls**
- Scale features before an MLP; unscaled inputs slow/destabilize training.
- Never include the label in X; do not scale y.
- Fix random_state for reproducibility; also set seeds for weight init.
- Use validation split separate from test set; do not tune on test.
- Accuracy alone is misleading with class imbalance - check confusion matrix, precision, recall.
- Match output activation + loss to the task (sigmoid + BCE for binary).
- Small dataset (349 rows) -> high variance; consider cross-validation.

**Interview Q&A**
1. *Why normalize features for an MLP?* Equalizes feature scales, speeds up and stabilizes gradient descent, prevents large-valued features dominating.
2. *Min-max formula and range?* (x - min)/(max - min); [0,1]. Sensitive to outliers; standardization is alternative.
3. *What does random_state do?* Fixes the shuffling seed for reproducible splits.
4. *How do you decide the number of input and output neurons?* Input = number of features; output = 1 for binary (sigmoid), #classes for multiclass (softmax), 1 linear for regression.
5. *How many steps per epoch?* ceil(N_train / batch_size): ceil(279/32) = 9.
6. *Why threshold at 0.5?* Sigmoid output is probability; 0.5 is default decision boundary; tune using ROC/PR for imbalanced or cost-sensitive cases.
7. *Why are FN dangerous in cancer detection?* Missed malignant cases delay treatment; optimize recall.
8. *How would you reduce overfitting here?* Dropout, L2, early stopping, fewer neurons, more data, augmentation/cross-validation.
9. *What are epoch, batch size, iteration?* Epoch = full pass; batch size = samples per update; iteration = one batch update.

**Quick revision points**
- Pipeline: load -> X/y -> min-max scale -> train/test split -> Sequential(Dense ReLU, ReLU, sigmoid) -> compile(BCE, Adam, accuracy) -> fit(epochs 15, batch 32) -> threshold -> confusion matrix.
- 49 inputs, 32-32 hidden, 1 sigmoid output; ~79% train / ~80% test accuracy.
- Early stopping: monitor val_loss, patience 5, restore best weights.
- Multiclass: softmax + categorical CE; regression: linear + MSE.

---

## Lec 11 — Fundamentals of Image Representation, Image Preprocessing and Data Augmentation

**1. Roadmap**: Week 3 = image fundamentals, CNN architecture/layers, CNN regularization, Keras CNN implementation. Week 4 = AlexNet, VGG, GoogLeNet/Inception, ResNet, transfer learning, ensembles. References: Goodfellow et al. "Deep Learning"; Stanford CS231n (deep learning for computer vision); "Deep Learning with Python" (Chollet).

**2. Image representation**
- Image = grid of **pixels**; dimension = height x width (rows x columns). Each pixel has a numeric intensity (pixel value). So an image is a **matrix (tensor) of pixel values**. Formats (JPEG, PNG, TIFF) are different from image types.
- Types and **channels**:

| Type | Channels | Pixel range | Shape example |
|---|---|---|---|
| RGB (color) | 3 (R, G, B matrices stacked; each pixel = triple) | 0-255 per channel | H x W x 3 |
| Grayscale | 1 (brightness only; 0 = black, 255 = white, in between shades) | 0-255 | H x W x 1 |
| Binary | 1 | 0/1 (or 0/255) | H x W x 1 |

- Grayscale has one channel since black and white are two ends of a single intensity axis (white = 255 - black intensity), not separate colors.
- Channel count matters when defining model input shape.

**3. Why not a fully connected MLP for images?**
1. **Huge number of parameters / input size**: input neurons = H x W x C. 28x28x3 = 2352 inputs; 200x200x3 = 120,000. Each connected to every hidden neuron -> enormous weights (7x7 grayscale into 49 hidden neurons already = 2401 connections). Slow training and **high overfitting risk**.
2. **Spatial relationship destroyed**: flattening a 2D matrix into a vector loses position/neighbourhood information. Example 3x3 grid: pixels 2 and 5 are vertical neighbours in the matrix but far apart in the vector; pixels 3 and 4 are adjacent in the vector but not neighbours in the image. Edges, corners, curves (local dependencies) vanish.
3. **Pixels treated as independent features** though neighbouring pixels are strongly correlated.
4. No translation invariance: a shifted object looks like entirely different input.
- Solution: **Convolutional Neural Networks (CNNs)**, which preserve 2D structure, use local connectivity and shared weights.

**4. Data augmentation (images)**
- Why: humans recognize an "X" or "0" in many variants (rotated, shifted, zoomed), but to a model each variant is a different pixel pattern. Augmentation **artificially increases size and diversity** of the training set by modifying copies of existing images (labels unchanged) -> better generalization, less overfitting.
- **Rescaling / normalization**: divide pixel values by 255 -> range [0,1] (use float division, e.g. 1./255, to avoid integer division in Python 2).
- Keras `ImageDataGenerator` parameters (concept only):

| Parameter | Meaning | Example / math |
|---|---|---|
| rescale | Normalize pixel values | 1/255 |
| shear_range | Slant image along an axis; value as radian-ish fraction converted to degrees | 0.2 -> about +/-11 degrees |
| zoom_range | Random zoom in/out: range [1 - z, 1 + z] | 0.3 -> 0.7 to 1.3; helps recognition at different scales |
| horizontal_flip / vertical_flip | Mirror images (True/False) | Careful with orientation-sensitive labels |
| width_shift_range | Shift left/right by fraction of width | 0.2 x 200 px = +/-40 px (negative = left, positive = right) |
| height_shift_range | Shift up/down by fraction of height | Same logic |
| rotation_range | Random rotation in [-r, +r] degrees | 90 -> -90 to +90 |
| fill_mode | How to fill empty areas after shift/rotate/zoom | nearest, constant, wrap, reflect |

- **fill_mode options**: *nearest* repeats the nearest edge pixel values; *constant* fills with a constant (0 -> black patch); *wrap* fills with pixels that moved out the other side; *reflect* fills with mirror reflection of the pixels near the border.
- Each image in each batch gets **random** parameter values drawn from the specified ranges, on-the-fly; so over many epochs the network sees many distinct variants (dataset effectively larger) without storing them.
- Worked example: 112 training images, batch size 16 -> 112/16 = 7 steps per epoch (use ceiling if fractional). Each batch is freshly augmented; 50 epochs -> 50 different random variations of each image.
- **Rule: apply augmentation only to the training set**. Validation/test generators only rescale (normalization) - never augmented.

**5. Storing data for a CNN (directory structure)**
- Top folder (e.g. COVID) -> `train` and `test` subfolders -> each contains **one subfolder per class** (e.g. covid, non-covid; multi-class e.g. benign, borderline, malignant).
- `flow_from_directory` reads the directory: subfolder names become **class labels** automatically (assigned in alphabetical order, e.g. 0/1); images inside are labelled accordingly. Arguments: path, **target_size** (all images resized to same H x W, e.g. 64x64, 32x32, 512x512), **batch_size** (8, 16, 32...), **class_mode** = `binary` for 2 classes, `categorical` for multiclass.
- Replaces read_csv used for tabular MLP data.

**Pros / cons of augmentation**
- Pros: more data diversity, regularization, cheap, builds invariance (rotation, scale, translation, flip).
- Cons: unrealistic transforms can hurt (flip digits, extreme rotation, color change when color matters); more training time; cannot fix label noise or covariate shift.

**Pitfalls**
- Augmenting test/validation data.
- Forgetting to normalize or normalizing test differently from train.
- Wrong channel count for the input shape (grayscale 1 vs RGB 3).
- Using flips/rotations that change class (e.g. 6/9, left/right-sided medical findings).
- Mixed image sizes without target_size.

**Interview Q&A**
1. *How is an image represented for a computer?* As a matrix/tensor of pixel intensities (H x W x C); 0-255 for 8-bit images.
2. *Number of channels for RGB, grayscale, binary?* 3, 1, 1.
3. *Why not use an MLP on images?* Too many parameters (H*W*C inputs), overfitting, loses spatial structure, treats pixels as independent, no translation invariance.
4. *How many input features for a 28x28 RGB image?* 28*28*3 = 2352.
5. *What is data augmentation and why use it?* Generate varied training samples through label-preserving transforms to improve generalization when data are limited.
6. *Explain fill_mode.* Strategy to fill pixels exposed by shifting/rotating: nearest, constant, wrap, reflect.
7. *Why divide by 255?* Maps pixel range to [0,1]; stabilizes and speeds optimization.
8. *Should we augment test data?* No; only training data (test is for unbiased evaluation; test-time augmentation is a separate technique).
9. *What does flow_from_directory do?* Streams images from class-named subfolders, labels them from folder names, resizes, batches and applies augmentation on the fly.

**Quick revision points**
- Image = matrix of pixels; RGB = 3 channels, gray/binary = 1.
- MLP on images: parameter explosion + lost spatial relations -> use CNN.
- Normalize with /255; augmentation (shear, zoom, flips, shifts, rotation, fill_mode) only on train.
- Folder-per-class layout; class_mode binary vs categorical; target_size uniform.
- Steps per epoch = ceil(N / batch_size).

---

## Lec 12 — Introduction to Convolutional Neural Networks, Inspiration behind CNN, Key Components of CNN

### Recap from previous lecture
- Images are 2D (grayscale/binary, 1 channel) or 3D (RGB, 3 channels) arrays of pixel values.
- Fully connected (FC) nets need a 1D vector; flattening an image destroys the **spatial relationship** (positions of pixels) and explodes the parameter count -> FC nets are unsuitable for raw images.
- Data augmentation (artificially increase training samples): rescaling (0-255 -> 0-1), rotation, horizontal/vertical flip, width/height shift, shear, zoom.

### Biological inspiration: human visual system (hierarchy)
| Brain area | Function | CNN analogue |
|---|---|---|
| V1 (primary visual cortex) | Edges, lines, contours (lowest-level features) | Early conv layers |
| V2 (secondary) | Combines edges/lines into shapes (circles, curves) | Intermediate conv layers |
| V4 | Colors, integrates shapes into objects | Deeper conv layers |
| IT (inferotemporal cortex) | High-level recognition (which face / which object) | Fully connected layers |

- Same way perceptron was inspired by the biological neuron, CNN is inspired by the visual hierarchy: **low-level -> high-level feature extraction**.
- Example: face = eye/mouth contours (V1) -> circle/curve/line shapes (V2) -> "a face" (V4) -> "my friend's face" (IT).

### What is a CNN
- A specialized deep learning model whose input is an image (grid-like data); mimics the visual system by focusing on **local regions** first.
- Applications: **image classification** (e.g., benign vs malignant tumor), **object detection** (locate podium/board/students in a scene), **image segmentation** (isolate the lesion/region of interest before further processing).
- Early layers' output: horizontal, vertical, diagonal lines, curves; deeper layers: parts, then whole objects.

### Key components of a CNN (order)
Input (RGB / grayscale / binary) -> **Convolution layer** -> **Activation (ReLU)** -> **Pooling layer** -> (repeat) -> **Flatten / Fully connected layers** -> Output. Optional: regularization layers (normalization, dropout).

### Convolution layer in detail
- First and fundamental block; job = **feature extraction**.
- A **kernel (filter)** is the "eye": a small learnable matrix (e.g., 3x3) that slides over the image.
- **Convolution operation** = element-wise multiplication of kernel with the image patch, then sum -> one number in the **feature map**.
- Kernel values are initialized randomly and **learned through backpropagation** (they are the weights).
- Worked example: 6x6 input, 3x3 kernel (rows [1,0,-1] pattern-type edge kernel): patch multiply+sum gave -5, slide right gave -4, etc.; full sliding gives a 4x4 feature map.
- **One kernel = one type of feature** (e.g., horizontal edges). Re-using the same kernel yields the same feature map; to extract different features, use **different kernels** (e.g., 32 kernels -> 32 feature maps). Combining feature maps lets the net recognize e.g. a handwritten "4".
- Number of kernels (e.g., 32) and kernel size (3x3, 5x5, 7x7) are **hyperparameters**.

### Output size formulas
- No padding, stride 1: output = (n - f + 1) x (n - f + 1) (n = input size, f = filter size). 6x6 input, 3x3 filter -> 4x4.
- General: output = floor( (n + 2p - f) / s ) + 1, with p = padding, s = stride.
- **Floor** is used when division is not an integer (3.5 -> 3).

### Padding
- Problem: output shrinks and **border information is lost** (a corner pixel is covered by only one window, central pixels by many). Critical in medical imaging where a tumor may sit at the border.
- Fix: **zero-padding** - add rows/columns of zeros around the input. With 1 layer of padding on 6x6 and 3x3 kernel: (6 + 2 - 3) + 1 = 6 -> shape preserved.
- **valid** = no padding (output shrinks); **same** = pad so output size = input size (for stride 1). 
- Can pad with more than 1 layer (e.g., ZeroPadding2D((2,2)) adds 2 rows and 2 columns on each side).
- Padding does not change the number of learnable parameters; it changes feature-map size.

### Stride
- Hyperparameter controlling how many pixels the filter jumps each step. Default = 1.
- 7x7 input, 3x3 kernel, p=0: s=1 -> 5x5; s=2 -> floor(4/2)+1 = 3x3.
- Larger stride = smaller output, less overlap, faster, but loses detail.
- Strides can be non-square (e.g., (2,3)) for rectangular images (e.g., 128x256) where you want to preserve an aspect ratio.
- Convolution layer arguments: input_shape (H, W, C), kernel size, number of filters, padding ('same'/'valid'), strides, activation.

### Pitfalls
- Forgetting that same kernel repeated gives same features -> need multiple filters.
- Forgetting floor in the formula; assuming stride tuple must be square.
- Confusing "valid" (no padding) with "same" (padding).

**Interview Q&A**
1. *Why not use a fully connected network for images?* Flattening loses spatial structure and creates a huge number of parameters (overfitting, high compute); CNNs use local connectivity and weight sharing.
2. *What is the biological inspiration for CNN?* The mammalian visual cortex hierarchy V1->V2->V4->IT: edges -> shapes -> objects -> identity.
3. *What does a convolution layer do?* Slides learnable kernels over the input, doing element-wise multiply + sum to produce feature maps that capture local patterns.
4. *Formula for output size?* floor((n + 2p - f)/s) + 1.
5. *Why padding?* To preserve spatial size and border information, and let you stack deep networks without shrinking to nothing.
6. *Valid vs same padding?* Valid = no padding (shrinks); same = zero pad so output size equals input (stride 1).
7. *How are kernel values obtained?* Randomly initialized, learned via backpropagation.
8. *Why use many filters per layer?* Each filter detects a different feature; the number of filters = number of output feature maps (depth).

**Quick revision points**
- CNN hierarchy: edges -> shapes -> objects -> recognition (mirrors V1, V2, V4, IT).
- Conv = element-wise multiply + sum; kernel = learnable weights; output = feature map.
- Size = floor((n+2p-f)/s)+1. valid = p0, same = size kept.
- Padding keeps border info; stride controls step; # filters and kernel size are hyperparameters.
- CNN tasks: classification, detection, segmentation.

## Lec 13 — Convolution for RGB, Pooling Layer and Flatten Layer

### Convolution on RGB images
- An RGB image is three matrices (R, G, B) -> input shape H x W x 3 (e.g., 6x6x3).
- The **kernel must have the same number of channels as the input**: a 3x3 kernel becomes 3x3x3 (three 3x3 slices, one per channel). Height/width of kernel is free; depth must match input depth.
- Operation: for each position, multiply each channel slice with its matching image channel (element-wise), sum within each channel (e.g., 13, 11, -3), then **add across the three channels** -> a **single value** (21). Slide with stride; result is **one 2D feature map** per 3D kernel.
- Different from grayscale only in that the kernel is 3-channel and the channel results are summed.
- To get more features, use more 3D kernels. With NF filters you get NF feature maps stacked -> **output volume**.
- Output volume (no padding, stride 1): (n - f + 1) x (n - f + 1) x NF. Example: 6x6x3 input, two 3x3x3 filters -> 4x4x2.
- Full formula: output = floor((I - F + 2P)/S) + 1 for height and width, depth = number of filters D (NF). Example: 32x32x3, 5x5 filters, six of them, no padding, stride 1 -> 28x28x6. With "same" padding -> 32x32x6 (with ceil used in the lecturer's remark for padded case).
- Padding and stride apply identically to every channel.

### Activation: ReLU
- ReLU(x) = max(0, x). Negative values in the feature map -> 0; positives unchanged.
- Introduces **non-linearity** (otherwise stacked convs collapse to one linear op); keeps shape unchanged; does not extract features or reduce size.
- Effect: suppresses unhelpful/irrelevant responses and keeps only positive evidence of a feature; different kernels (horizontal vs vertical edge) give different ReLU outputs.
- Cheap to compute, mitigates vanishing gradient (compared to sigmoid/tanh).

### Learnable parameters of a conv layer
- Weights = kernel values; bias = one per filter. (Same logic as MLP: weights + bias updated by backprop; here weights are kernels.)
- Params per filter = (kh x kw x C_in) + 1; total = (kh x kw x C_in + 1) x NF.
- Examples: 5x5 filter, 3 channels: 75 + 1 = 76 per filter; six filters = **456**. 3x3, 3 channels, 64 filters: (27+1) x 64 = **1792**. 5x5, 64 input channels, 128 filters: (1600+1) x 128 = 204,928.
- Independent of input spatial size, padding and stride (weight sharing). Stay aware: you should be able to compute the parameter count when proposing architectures.

### Pooling layer
- Input = ReLU output. Define a **window size** (e.g., 2x2); stride defaults to window size (non-overlapping) unless set explicitly.
- Take a summary of each window: **max pooling** (maximum), **average pooling** (mean), **min pooling** (minimum; rarely used). Max and average are the practical ones.
- Pooling is a **downsampling** technique: reduces height and width (spatial dimensions), **depth unchanged**, **no learnable parameters**.
- Output size = floor((I - F)/S) + 1 for height and width, depth D unchanged. Example: 5x5 input, window 3, stride 1 -> 3x3.
- If convolution used padding, matching "same" padding in pooling can be used; ceil may apply in padded case.
- Why it works: the strongest activations (e.g., the strokes of an "X") survive; you don't need the whole image to recognize the object. Benefits: fewer features for FC layers, lower compute, **some translation invariance**, helps reduce overfitting.
- Example: window values [1, 3, 2, 9]: max = 9, min = 1, average = 3.75.

### Stacking and Flatten
- Typical block: Conv -> ReLU -> Pool, repeated; each repeat shrinks spatial size and (via more filters) deepens channels. The second conv filter spans all channels of previous output and sums them (as in RGB).
- Example: after one block 48 features (4x4x3); after a second block only 12 features go to the FC layer -> far fewer weights.
- **Flatten layer**: converts the final 2D feature maps into a 1D vector (stack all maps one after another) to feed the fully connected network. No parameters.
- Final model: Flatten -> Dense hidden layers -> output Dense (softmax for multiclass). Compile with loss = categorical cross-entropy, optimizer = Adam; backprop updates FC weights, biases **and kernels**.

### Global pooling (alternative to Flatten)
- **Global average pooling (GAP)**: average over whole feature map -> one number per map. **Global max pooling (GMP)**: maximum per map.
- Output vector length = number of feature maps (e.g., 4 maps -> 4 values), drastically smaller than flatten -> fewer parameters, less overfitting; used in modern nets (GoogLeNet, ResNet).

### Pitfalls
- Kernel depth must equal input depth; output depth equals number of filters (not input channels).
- Pooling has no parameters; padding/stride do not affect parameter counts.
- Over-aggressive pooling loses spatial detail (bad for segmentation/localization).

**Interview Q&A**
1. *How does convolution work on an RGB image?* A 3D kernel (k x k x 3) is multiplied channel-wise with the patch, summed across all channels, producing one feature map per kernel.
2. *Output shape for 32x32x3, six 5x5 filters, stride 1, no padding?* 28x28x6. Parameters = (5*5*3+1)*6 = 456.
3. *Why ReLU after convolution?* Non-linearity, sparsity, efficient, avoids vanishing gradients; negative values set to 0.
4. *Max vs average pooling?* Max keeps strongest activation (sharp features, most common); average smooths and keeps overall presence.
5. *Does pooling have parameters? Does it change depth?* No parameters; depth unchanged, only H and W shrink.
6. *Purpose of Flatten?* Convert 3D feature maps to a 1D vector for dense layers.
7. *Why GAP instead of flatten?* Cuts parameters massively, reduces overfitting, makes network independent of input size.
8. *What are the learnable parameters in a CNN?* Kernel weights and per-filter biases (plus dense weights).

**Quick revision points**
- Kernel depth = input depth; one kernel -> one 2D map; NF kernels -> NF maps.
- Params = (kh*kw*Cin + 1)*NF.
- ReLU = max(0,x): non-linearity, same size.
- Pooling = downsample, no params, default stride = window.
- Flatten -> Dense -> softmax; compile with categorical cross-entropy + Adam.
- GAP/GMP replace Flatten to shrink the network.

## Lec 14 — Batch Normalization

### Recap
- ReLU adds non-linearity (negatives -> 0); pooling downsamples while keeping key features; Flatten is the bridge between conv blocks (feature extraction) and dense layers (classification).

### What is Batch Normalization (BN)
- An additional **layer** (described as a regularization-like technique that helps training stability and reduces overfitting) that normalizes the pre-activation values of each layer **per mini-batch**, then rescales/shifts with two learnable parameters.
- Can be placed **before or after the activation** (no strict rule; original paper: before; many practitioners place after ReLU). Works in MLPs and CNNs.
- Typical order in a layer: Dense/Conv -> BatchNorm -> ReLU (or Dense -> ReLU -> BatchNorm).

### Why it is needed (the problem)
- Data is fed in **mini-batches**; each mini-batch has different mean and standard deviation (some samples small, some large).
- Layer outputs therefore have a **different distribution each batch**. The network adapts weights/biases to batch 1's statistics, then batch 2 differs, so it must re-adapt, etc. -> unstable, slow training. (This is **internal covariate shift**.)
- Solution: normalize inputs to every layer to zero mean and unit variance (unit Gaussian), not just the network input.

### Algorithm (per layer, per neuron, per mini-batch)
For a mini-batch of m samples, pre-activation z_i for a given neuron:
1. Mean: mu = (1/m) * sum z_i
2. Variance: sigma^2 = (1/m) * sum (z_i - mu)^2 (std = sqrt of it)
3. Normalize: z_hat_i = (z_i - mu) / sqrt(sigma^2 + epsilon)  (epsilon ~ 1e-5 avoids division by zero)
4. Scale and shift: y_i = gamma * z_hat_i + beta
5. Pass y_i to the activation: a = ReLU(y_i)
- Worked example: z = 2,4,6,8,10 -> mu = 6, std ~ 2.828 -> normalized values -> then gamma/beta.
- Statistics are computed **per neuron (feature)** across the batch (for CNNs, per channel across batch and spatial positions).

### Why gamma and beta
- Forcing every layer's input to N(0,1) is **too restrictive** - it limits the model's freedom/representational power (e.g., sigmoid's non-linear region).
- gamma (scale) and beta (shift) are **learnable parameters**, initialized gamma = 1, beta = 0 (so first batch passes values as-is). Updated by backprop like weights: gamma_new = gamma_old - lr * dL/dgamma; beta likewise.
- They can even learn to undo normalization if that is optimal.

### Moving mean and moving variance (for inference)
- At test time we may have a single sample - no meaningful batch statistics, and we must not use test-batch statistics.
- During training, maintain **running (moving) averages** per neuron:
  - moving_mean_new = momentum * moving_mean_old + (1 - momentum) * batch_mean
  - moving_var_new = momentum * moving_var_old + (1 - momentum) * batch_var
  - Initialized to moving mean = 0, moving variance = 1; momentum is close to 1 (e.g., 0.99). (The lecture writes the update with (1-momentum) on the new batch statistic and the momentum on the previous moving value.)
- These are **not learnable** (not trained by backprop) - just computed and stored ("frozen" at the end of training).
- At inference: z_hat = (z - moving_mean)/sqrt(moving_var + epsilon), then gamma*z_hat + beta using learned values, then activation. Every test sample uses the same stored stats, even if you pass thousands of samples.

### Parameter summary per BN layer
| Parameter | Learnable? | Role |
|---|---|---|
| gamma | Yes | scale |
| beta | Yes | shift |
| moving mean | No | inference-time mean |
| moving variance | No | inference-time variance |
- So BN adds 4 values per neuron/channel: 2 trainable, 2 non-trainable (for a layer of N units: 2N trainable, 2N non-trainable).

### Training vs inference behaviour
| Aspect | Training | Inference |
|---|---|---|
| mean/var used | current mini-batch | stored moving averages |
| gamma, beta | updated | fixed |
| moving stats | updated each batch | used (frozen) |

### Benefits
- Stabilizes and speeds up training; allows **higher learning rates**; less sensitive to weight initialization; mitigates vanishing/exploding gradients; slight **regularization effect** (batch noise) -> often reduces need for dropout.

### Drawbacks / pitfalls
- Behaviour depends on batch size; **small batches** give noisy statistics (use LayerNorm/GroupNorm instead; LayerNorm for RNNs/Transformers).
- Train/inference discrepancy; forgetting to switch to inference mode gives wrong outputs.
- Extra computation/memory; fine-tuning with BN layers requires care (often keep BN stats frozen when batch size is tiny).
- Do not use test-batch statistics to normalize test data.

**Interview Q&A**
1. *What problem does BN solve?* Internal covariate shift: layer-input distributions change across mini-batches; BN stabilizes them, accelerating and stabilizing training.
2. *Walk through the BN steps.* Compute batch mean and variance; normalize with epsilon; scale and shift with gamma, beta; apply the activation.
3. *Why gamma and beta?* Pure normalization restricts the representation; the learnable scale/shift restores expressiveness.
4. *Which BN parameters are learnable?* gamma and beta; moving mean/variance are only running estimates.
5. *How does BN behave at inference?* Uses stored moving mean and variance from training, not the current batch's.
6. *Before or after activation?* Both are used; original paper before activation; no fixed rule.
7. *BN vs dropout as regularizers?* BN has mild regularizing noise plus optimization benefits; dropout randomly zeros units; often BN reduces the need for dropout.
8. *What happens with very small batch sizes?* Noisy statistics -> degraded performance; use LayerNorm/GroupNorm.

**Quick revision points**
- BN: z -> (z-mu)/sqrt(var+eps) -> gamma*z_hat+beta -> activation.
- Per neuron, per mini-batch statistics; gamma=1, beta=0 at start.
- 2 learnable (gamma, beta) + 2 non-learnable (moving mean, moving var).
- Inference uses moving averages from the last training state.
- Fixes covariate shift, allows higher LR, regularizes; fails with tiny batches.

## Lec 15 — Hands-on Session on Building a Simple CNN Model (Alzheimer's MRI, 4 classes)

*(Concept/workflow summary only; no code.)*

### Dataset and organization
- **Task**: multi-class classification of Alzheimer's brain-MRI images into 4 classes: normal, very mild, mild, moderate (demented). Grayscale images.
- Folder structure: `dataset/train/<class_name>/*.jpg` and `dataset/test/<class_name>/*.jpg`. **Subfolder names = class labels** (Keras assigns integer labels 0-3 alphabetically). Train = 4,647 images, test = 1,230.
- Workflow: download from authorized source (zip) -> unzip -> upload to Google Drive -> mount Drive in Colab -> copy train/test paths to variables.

### Data pipeline (ImageDataGenerator + flow_from_directory)
- **Train generator** (augmentation, artificially increases data): rescale 1/255 (pixels -> 0..1), shear range, zoom range, width/height shift, rotation range (e.g., +-90), horizontal flip, **fill_mode** (how to fill empty pixels created by shifts/rotation): *nearest* (most common), constant (black, zeros), wrap, reflect (mirror).
- **Test generator**: **only rescale 1/255; no augmentation** - the test set must reflect real data; augmenting it would corrupt evaluation. Apply the same preprocessing (scaling) that training used.
- flow_from_directory settings: directory path, **target_size 128x128** (resize all images to a fixed size; must match model input), **class_mode = categorical** (multi-class; binary for 2 classes), **color_mode = grayscale** (1 channel), **batch_size** (default 32).
- Generators yield batches on the fly (memory efficient), applying augmentation each epoch.

### Model architecture (Sequential CNN, 5 conv blocks)
- Block = Conv2D -> ReLU -> MaxPooling2D (window 2x2). Five such blocks with 3x3 kernels, filter counts such as 256 in first block, then fewer (e.g., 64...). 
- Input shape (128, 128, 1): 128x128 resized size, 1 channel (grayscale).
- Early conv layers capture simple features (lines, corners, edges); deeper layers capture complex features.
- Note: if padding='same' is not specified, default is 'valid' -> feature maps shrink at each conv; you can add padding='same' to keep size before pooling.
- Then **Flatten** (bridge: feature extraction -> classification) -> Dense(128, ReLU) -> (optional Dropout) -> Dense(64, ReLU) -> **Dense(4, softmax)** (neurons = number of classes; softmax for multi-class).
- Imports: Sequential from keras.models; Conv2D, MaxPooling2D, Flatten, Dense (and Dropout, BatchNormalization) from keras.layers - import individually or together.

### Compile and train
- **Compile**: optimizer = Adam; loss = **categorical cross-entropy** (integer-encoded labels with categorical mode; the lecturer's usage); metric = accuracy.
- **fit** with train generator, epochs = 50. **Steps per epoch = ceil(4647 / 32) = 146**.
- Result: train accuracy ~94% (loss 0.14), test accuracy ~95% -> no obvious overfitting for this baseline.
- `model.summary()` shows how the shape changes after each layer and total trainable parameters (compute with (k*k*Cin+1)*filters).

### Hyperparameters to tune
- Image size (must change consistently in train and test generators), number of filters, kernel size, padding, pooling window, number of conv blocks, dense layers' neurons, dropout rate, optimizer (Adam, RMSprop, AdaGrad, AdaDelta, SGD with momentum), learning rate, epochs, batch size.
- Tips: apply pooling after two convs; try different depths.

### Regularization experiments
| Variant | Observation |
|---|---|
| Baseline CNN | ~94-95% test accuracy |
| + BatchNorm (after ReLU in conv blocks and dense) | improved to ~97% test accuracy, lower loss |
| + L1 regularization (lambda = 0.001) on layers | applied via kernel_regularizer; may help |
| + L2 regularization | same, swap L1 -> L2 |
| BN + L2 + Dropout combined, lower learning rate | "best-practice" model |
- Regularization **not always improves** performance; depends on problem and data complexity - treat as hyperparameters.

### Regularization theory recap
- A model may "perform well" in training just by memorizing. Regularization adds a penalty to the loss:
  - L1: Loss + lambda * sum |w|  (promotes sparsity)
  - L2: Loss + lambda * sum w^2  (weight decay; small weights)
- Declared **per layer** (kernel_regularizer); Keras automatically adds the penalty for the layers where it is declared - far easier than manually collecting weight tensors.
- lambda is a hyperparameter (0.001 used).

### Dropout best practices for CNNs
- Where: after pooling in conv blocks (less common, use **small rate**, e.g., 0.1-0.25) and in fully connected layers (higher rate but **never above 0.5**).
- Combine dropout with other regularization (L2, BatchNorm, early stopping).
- Use **lower learning rate** and **larger batch size** when combining.
- Custom learning rate requires importing the Adam optimizer class rather than using the string 'adam'.

### Week-3 wrap-up
- Before Flatten = feature extraction; after = classification. BN has learnable gamma and beta. Next week: VGG16/19, ResNet, Inception, transfer learning.

**Interview Q&A**
1. *Why augment only the training set?* Test data should reflect real unseen data; augmentation is a regularizer for training. Only apply deterministic preprocessing (rescale) to test.
2. *What does flow_from_directory do?* Reads images from class-named subfolders, resizes, labels, applies augmentation, and yields batches.
3. *How did you pick the output layer?* Neurons = number of classes (4), softmax, categorical cross-entropy.
4. *How many steps per epoch?* ceil(N / batch_size) = ceil(4647/32) = 146.
5. *How do you reduce overfitting in a CNN?* Data augmentation, dropout, batch norm, L1/L2, early stopping, smaller model, more data, transfer learning.
6. *Where to put dropout in CNN?* Mainly in dense layers (up to 0.5); small rate after conv/pool blocks.
7. *What is fill_mode?* Strategy to fill pixels exposed by shifts/rotations (nearest, constant, reflect, wrap).
8. *Why resize all images to the same size?* The network (flatten/dense) requires fixed input dimensions.

**Quick revision points**
- Folder-per-class dataset; train augmented, test only rescaled.
- 128x128x1 input; 5 conv-ReLU-maxpool blocks -> Flatten -> Dense 128 -> Dense 64 -> Dense 4 softmax.
- Adam + categorical cross-entropy + accuracy; 50 epochs; 146 steps/epoch (batch 32).
- Baseline ~95%; BatchNorm gave ~97%; regularization is not guaranteed to help.
- Dropout: small in conv, <= 0.5 in dense; combine with L2/BN; lower LR, bigger batch.

## Lec 16 — Architecture and Implementation of AlexNet

### Background: computer vision before 2012
- 2000-2012: relied on **handcrafted features** (edge/corner detection, histograms; algorithms like SIFT, HOG) - designer decides which features matter, needs human intuition. Worked for simple tasks but failed on large, varied data (lighting, pose, background) and could not capture high-level concepts (cat vs dog). Two bottlenecks ("AI winter"): lack of **large datasets** and **compute power**.
- **ImageNet (2009)**, Fei-Fei Li (Stanford): ~1.2 million high-resolution images, 1000 categories, built on the WordNet hierarchy (synsets = groups of cognitive synonyms). Became the benchmark for object recognition.
- **ILSVRC** (ImageNet Large Scale Visual Recognition Challenge), annual 2010-2017. Pre-2012 best top-5 accuracy ~74% (error ~26%). Top-5 = true label within model's 5 best guesses.
- 2012: Alex Krizhevsky, Ilya Sutskever, Geoffrey Hinton (Toronto) trained a deep CNN on GPUs -> **AlexNet**, top-5 error **15.3%** vs runner-up 26.2% (>10 points better) - a quantum leap that started the deep-learning era in vision and inspired VGG, GoogLeNet, ResNet.

### Architecture (input 224x224x3 RGB, as in lecture; the paper quotes 227 effective)
Total: **5 conv layers, 3 max-pool layers, 3 fully connected layers (last = 1000-way softmax)**, ReLU everywhere.

| Layer | Config | Output |
|---|---|---|
| Input | RGB image | 224x224x3 |
| Conv1 + ReLU | 96 filters 11x11, stride 4, pad 0 | 55x55x96 |
| MaxPool1 | 3x3, stride 2 | 27x27x96 |
| Conv2 + ReLU | 256 filters 5x5, stride 1, pad 2 | 27x27x256 (mid-level: shapes, corners) |
| MaxPool2 | 3x3, stride 2 | 13x13x256 |
| Conv3 + ReLU | 384 filters 3x3, s1, p1 | 13x13x384 |
| Conv4 + ReLU | 384 filters 3x3, s1, p1 | 13x13x384 |
| Conv5 + ReLU | 256 filters 3x3, s1, p1 | 13x13x256 (final-level features) |
| MaxPool3 | 3x3, stride 2 | 6x6x256 |
| Flatten | 6*6*256 | 9216 |
| FC6 + ReLU | 4096 neurons (+dropout 0.5) | 4096 |
| FC7 + ReLU | 4096 neurons (+dropout 0.5) | 4096 |
| FC8 + Softmax | 1000 | 1000 classes |
- Output size formula: floor((N - F + 2P)/S) + 1 (e.g., (224 - 11)/4 + 1 ~ 54.25 -> the paper's 227 gives 55).
- Pooling here is **overlapping** (3x3 window, stride 2) - slightly reduced error.

### Low / mid / high-level features
- Low-level: color, texture, edges, corners, dark spots (directly from pixels).
- Mid-level: combos of low-level features forming parts/shapes (eyes, ears, nose) but not full objects.
- High-level: object-level (whole face, cat class).

### Parameter count (important for interviews)
Params per conv = (kh*kw*Cin + 1) * filters.
| Layer | Params |
|---|---|
| Conv1 | (11*11*3+1)*96 = 34,944 (~35K) |
| Conv2 | (5*5*96+1)*256 = 614,656 |
| Conv3 | (3*3*256+1)*384 = 885,120 |
| Conv4 | (3*3*384+1)*384 ~ 1.33M |
| Conv5 | (3*3*384+1)*256 ~ 0.88M |
| FC6 | 9216*4096 + 4096 ~ 37.7M |
| FC7 | 4096*4096 + 4096 ~ 16.8M |
| FC8 | 4096*1000 + 1000 ~ 4.1M |
- **Total ~62.4 million parameters; ~95% in the fully connected layers** (hence FC = most compute/memory; later nets replace FC with global average pooling).

### Training/implementation innovations
- Trained on 1.2M ImageNet images with **SGD with momentum (0.9)**, **batch size 128**, 90 epochs, ~5-6 days.
- **Two NVIDIA GTX 580 (3 GB) GPUs in parallel** - the model was split across GPUs (half the kernels per GPU) - impossible on CPU in reasonable time (months).
- **ReLU** instead of sigmoid/tanh: avoids vanishing gradients (gradient is 1 for x>0), much faster convergence.
- **Dropout 0.5** in FC layers to combat overfitting; **data augmentation** (random crops, flips, color jittering/PCA lighting changes); (paper also used local response normalization and weight decay).
- Vanishing gradient explained: backprop multiplies many small derivatives; sigmoid/tanh derivatives are small/saturate, so early layers' gradients shrink toward zero and weights stop updating.

### Pros / cons
- Pros: first big success of deep CNNs; GPU training; ReLU; dropout; scalable.
- Cons: huge FC layers (62M params), large 11x11 kernels with stride 4 lose detail, LRN later considered unnecessary (replaced by BatchNorm), fixed input size.

### Pitfalls
- Conv1 output depends on 227 vs 224 input; mention this subtlety if asked.
- Don't say "3 FC + softmax" ambiguity: 2 hidden FC (4096) + the 1000-way softmax output.

**Interview Q&A**
1. *Why was AlexNet a breakthrough?* Won ILSVRC 2012 with 15.3% top-5 error vs 26.2%, proving deep CNNs + GPUs + big data beat handcrafted features.
2. *What new ideas did it use?* ReLU, dropout, data augmentation, overlapping max-pooling, multi-GPU training, SGD momentum.
3. *Why ReLU over sigmoid/tanh?* Non-saturating, mitigates vanishing gradients, cheap, faster training.
4. *Where are most parameters?* Fully connected layers (~95% of ~62M).
5. *What is top-5 error?* Fraction of images whose true label is not among the model's five highest-probability predictions.
6. *Why handcrafted features fell short?* Manual design, brittle to variation, cannot learn high-level semantics; deep nets learn features hierarchically end-to-end.
7. *What is ImageNet?* ~1.2M labelled images in 1000 classes, WordNet-based, benchmark dataset.
8. *How did they handle limited GPU memory?* Split kernels/feature maps across two GPUs (model parallelism) with cross-communication at selected layers.

**Quick revision points**
- 5 conv + 3 maxpool + 3 FC (1000 softmax); ~62.4M params, 95% in FC.
- 11x11 stride 4 first conv -> 55x55x96; flatten 9216 -> 4096 -> 4096 -> 1000.
- ReLU, dropout 0.5, augmentation, SGD momentum 0.9, batch 128, 2 GPUs, 5-6 days.
- ILSVRC 2012: 15.3% vs 26.2% top-5 error.
- Paper: "ImageNet Classification with Deep Convolutional Neural Networks" (Krizhevsky, Sutskever, Hinton).

## Lec 17 — VGGNet (VGG16 and VGG19) and GoogLeNet

### VGGNet: motivation
- After AlexNet (ILSVRC 2012 win), researchers hypothesized that **more depth** (stacking conv layers) gives better hierarchical features, but compute and training stability were challenges.
- Paper: "Very Deep Convolutional Networks for Large-Scale Image Recognition" (Simonyan and Zisserman, Oxford Visual Geometry Group, 2014): systematically studies **effect of depth**.
- **Key idea: use only small 3x3 filters (stride 1, 'same' padding) stacked in depth** instead of large 11x11/5x5. Two stacked 3x3 convs have the same receptive field as one 5x5; three stacked = one 7x7, but with **fewer parameters** (3*(3*3*C*C) = 27C^2 vs 49C^2) and **more non-linearities** (more ReLUs -> more discriminative). Very simple, uniform design.
- Family: VGG11, VGG13, VGG16, VGG19 (number = weight layers: convs + FCs).

### VGG16 architecture (input 224x224x3)
| Block | Layers | Output |
|---|---|---|
| 1 | 2 x conv3x3, 64 filters + maxpool 2x2 | 112x112x64 |
| 2 | 2 x conv3x3, 128 + maxpool | 56x56x128 |
| 3 | 3 x conv3x3, 256 + maxpool | 28x28x256 |
| 4 | 3 x conv3x3, 512 + maxpool | 14x14x512 |
| 5 | 3 x conv3x3, 512 + maxpool | 7x7x512 |
| FC1 | 4096 + ReLU | |
| FC2 | 4096 + ReLU | |
| FC3 | 1000 + softmax | |
- 13 conv + 3 FC = 16 weight layers; **~138M parameters**. Pattern: after each block **filters double (64->128->256->512)** while spatial size halves (maxpool 2x2, stride 2); kernel stays 3x3 throughout.

### VGG19
- Same as VGG16 except blocks 3, 4, 5 each have **4 conv layers** (3 extra convs): 16 conv + 3 FC; **~144M parameters**.
- Accuracy gain over VGG16 only ~0.2% on ImageNet -> diminishing returns; not pushed deeper (also trained difficult without residual connections).

### Impact and limitations of VGG
- ILSVRC 2014: **runner-up** in classification, top-5 error **7.32%** (much better than AlexNet's 15.3%). Won localization task. Popular as feature extractor / backbone for transfer learning because of its simple structure.
- Limitations: **~138M parameters** (mostly in FC layers, ~100M+ in first FC), large memory/storage (~500+ MB), slow to train, needs powerful GPUs; no mechanism for very deep stability (vanishing gradients).

### GoogLeNet (Inception v1) - ILSVRC 2014 winner
- Google researchers (Szegedy et al.), paper "Going Deeper with Convolutions". **22 layers deep** yet far fewer parameters (~5-7M) than VGG -> efficient. Top-5 error **6.67%** (vs AlexNet 15.3%, VGG 7.3%).
- Motivation: AlexNet/VGG were limited in depth and not computationally efficient; objects/features appear at **different scales**, and choosing one kernel size per layer is restrictive.

### Inception module
- **Core idea: look at the same input with multiple receptive fields in parallel, then concatenate outputs along channel depth.**
- Four parallel branches: (1) 1x1 conv; (2) 1x1 conv -> 3x3 conv; (3) 1x1 conv -> 5x5 conv; (4) 3x3 max-pool -> 1x1 conv. Outputs are concatenated (filter concatenation) -> next layer.
- Roles: 1x1 = fine-grained, per-pixel cross-channel mixing and **dimensionality reduction**; 3x3 = medium features (edges/corners/textures); 5x5 = larger patterns/objects; pooling branch = contextual info.
- **1x1 convolution (bottleneck) trick**, worked example: input 14x14x480, 5x5 conv with 48 filters:
  - Direct: ops = 14*14*48*5*5*480 ~ **112.9 million** multiplications.
  - With 1x1 reduction to 16 channels first: 1x1 stage = 14*14*16*1*1*480 ~ 1.5M; 5x5 stage = 14*14*48*5*5*16 ~ 3.8M -> total **~5.3M** (about 20x cheaper) with the same output shape 14x14x48.
- Counter-intuitive: adding an extra layer reduces computation because of the channel bottleneck.

### GoogLeNet architecture
- Stem: conv 7x7/2 -> maxpool 3x3/2 -> conv (1x1 then 3x3) -> maxpool 3x3/2 -> **9 inception modules** (3a,3b, maxpool, 4a-4e, maxpool, 5a,5b) -> **global average pooling (7x7)** -> dropout (40%) -> FC -> softmax (1000).
- **Global average pooling instead of big FC layers** drastically cuts parameters and overfitting.
- **Auxiliary classifiers**: two small side classifiers attached after inception 4a and 4d (avg pool 5x5/3 -> 1x1 conv 128 -> FC 1024 -> dropout 0.7 -> FC 1000 softmax). Used **only during training** (their loss weighted ~0.3) to inject gradients into the middle layers, combating vanishing gradients and adding regularization; discarded at inference.
- Later versions: **Inception v2** (batch normalization, factorized larger convs into smaller ones), **Inception v3** (2015; further factorization e.g., 7x7 -> 1x7 + 7x1, label smoothing; the lecture also mentions dilated/atrous-type refinements), v4/Inception-ResNet.

### Comparison
| | AlexNet | VGG16 | GoogLeNet |
|---|---|---|---|
| Year | 2012 | 2014 | 2014 |
| Depth | 8 | 16 | 22 |
| Params | ~62M | ~138M | ~5-7M |
| Top-5 err | 15.3% | 7.3% | 6.67% |
| Idea | ReLU, GPU, dropout | small 3x3 stacks | Inception module, 1x1 bottleneck, GAP |

### Pitfalls
- VGG has uniform kernels; don't confuse with Inception's multi-scale kernels.
- 1x1 conv does not change spatial size; it changes channel count and mixes channels.
- Auxiliary classifiers are training-only.

**Interview Q&A**
1. *Why 3x3 filters in VGG?* Stacks emulate large receptive fields with fewer params and more non-linearity; simple, deep.
2. *Receptive field of two 3x3 convs?* 5x5; three -> 7x7.
3. *VGG16 vs VGG19?* VGG19 has 3 more conv layers (4 in blocks 3-5) giving ~0.2% gain, 144M vs 138M params.
4. *Main drawback of VGG?* Huge parameter count (FC layers), slow, memory heavy.
5. *What is an Inception module?* Parallel 1x1, 3x3, 5x5 convs and pooling concatenated, capturing multi-scale features.
6. *Why 1x1 convolutions?* Reduce channel dimension (cut compute/params) before expensive convs, add non-linearity, cross-channel mixing.
7. *What are auxiliary classifiers?* Side branches during training that provide extra gradient signal to mitigate vanishing gradients/regularize.
8. *Why GAP in GoogLeNet?* Removes huge FC layers -> far fewer parameters, less overfitting.

**Quick revision points**
- VGG16: 13 conv + 3 FC, 138M params, 3x3 only, filters 64-128-256-512-512, runner-up ILSVRC 2014 (7.32%).
- VGG19: 16 conv + 3 FC, 144M, +0.2% only.
- GoogLeNet: 22 layers, 9 inception modules, GAP, 2 auxiliary classifiers, winner 2014 (6.67%).
- 1x1 bottleneck: 112.9M -> 5.3M ops in the example.

## Lec 18 — Introduction to ResNet (ResNet-34 and ResNet-50)

### Motivation
- After AlexNet (2012), VGG/GoogLeNet (2014), the hypothesis: more layers -> more complex features -> better accuracy. But **very deep plain networks are hard to train** - the vanishing gradient problem (and, empirically, the **degradation problem**: deeper plain nets give *higher* training error than shallower ones, not just overfitting).
- Paper: "Deep Residual Learning for Image Recognition" - Kaiming He et al., Microsoft Research (CVPR 2016; ILSVRC 2015 winner).

### Vanishing gradient (recap)
- Gradient magnitude shrinks as it propagates backward toward the input layers; early layers stop learning.
- Sigmoid: sigma'(x) = sigma(x)(1 - sigma(x)), max 0.25, tiny when saturated near 0 or 1. Tanh: tanh'(x) = 1 - tanh^2(x) (< 1, tiny when saturated).
- Backprop uses chain rule: product of many small numbers -> exponentially small.
- Solutions: (1) non-saturating activations ReLU / Leaky ReLU (AlexNet); (2) auxiliary classifiers (GoogLeNet); (3) **residual/skip connections** (ResNet); also batch norm, good initialization (He/Xavier), gradient clipping (for exploding).

### Residual (skip) connection
- Input x goes through weight layers (conv -> ReLU -> conv) giving F(x); the input x is **added** to the output: y = ReLU(F(x) + x).
- Plain net learns H(x) directly; residual net learns the **residual** F(x) = H(x) - x, i.e., H(x) = F(x) + x. If identity is optimal, the net just pushes F(x) -> 0 (easier than learning identity through non-linear layers).
- Identity shortcut has no extra parameters and no extra compute (only an addition).

### Why it fixes vanishing gradient (math)
- y = F(x) + x -> dy/dx = dF/dx + I. So dL/dx = dL/dy * (I + dF/dx).
- Even if dF/dx is tiny (small weights/saturation), the identity term **I** keeps gradient flowing backward unchanged ("gradient highway"), so early layers still learn. Acts like an ensemble of shallow paths.

### Types of residual blocks
| | Basic block | Bottleneck block |
|---|---|---|
| Layers | 3x3 conv -> 3x3 conv (+ skip) | 1x1 conv -> 3x3 conv -> 1x1 conv (+ skip) |
| Role of 1x1 | none | first 1x1 reduces channels, last 1x1 restores (expands) channels |
| Cost | higher for deep nets | cheaper (fewer params/FLOPs) |
| Used in | ResNet-18/34 | ResNet-50/101/152 |

### Identity vs projection shortcut
- **Identity shortcut** (solid line): H(x) = F(x) + x; used when input and output dimensions are equal.
- **Projection shortcut** (dotted line): H(x) = F(x) + W_s x, where W_s is a **1x1 convolution (often with stride 2)** that matches channels/spatial size so element-wise addition is possible. Used at the first block of a stage where the number of filters changes (and spatial size is halved).

### ResNet-34 (basic blocks; inspired by VGG-19 style with skip connections)
- Input 224x224x3 -> conv 7x7, 64 filters, stride 2 -> maxpool 3x3, stride 2 -> 56x56x64.
- conv2_x: 3 basic blocks (64 filters); conv3_x: 4 blocks (128); conv4_x: 6 blocks (256); conv5_x: 3 blocks (512). Each basic block = 2 conv layers -> (3+4+6+3)*2 = 32 conv + first conv + final FC = **34 layers**.
- Then global average pooling (7x7) -> flatten -> FC 1000 -> softmax. First block of conv3_x/4_x/5_x uses a projection shortcut (channels double); others identity. ~21.8M params.

### ResNet-50 (bottleneck blocks)
- Same stem (7x7 conv, 64, stride 2 + maxpool).
| Stage | Block (1x1 - 3x3 - 1x1 filters) | Repeats |
|---|---|---|
| conv2_x | 64 - 64 - 256 | 3 |
| conv3_x | 128 - 128 - 512 | 4 |
| conv4_x | 256 - 256 - 1024 | 6 |
| conv5_x | 512 - 512 - 2048 | 3 |
- Layer count: 1 (first conv) + 3*(3+4+6+3)=48 + 1 (FC) = **50**. **~25.6M parameters**. First block of each stage uses a projection shortcut (input channels 64 -> 256, 256 -> 512, etc.), the rest identity.
- Variants: ResNet-18, 34, 50, 101, 152 (101/152 add more repeats in conv4_x etc.). ResNet-152 is deeper than VGG yet has fewer FLOPs/params.
- Result: ResNet won ILSVRC 2015 (top-5 error ~3.57% with ensemble), better than human-level estimate ~5%; successfully trained 152 layers, even 1000+ in experiments.

### Pros / cons
- Pros: trains very deep nets; gradient flow; no extra params for identity; strong general-purpose backbone and the standard for transfer learning (detection, segmentation).
- Cons: still heavy for edge devices; pre-activation / dimension matching details; skip connections need matching shapes; diminishing returns beyond very deep.

### Pitfalls
- Residual add happens **before** the final ReLU (original v1); addition is element-wise sum, not concatenation (that is DenseNet).
- Skip across mismatched shapes requires projection; forgetting causes shape errors.
- "50 layers" counts only conv + FC layers with weights (not pooling).

**Interview Q&A**
1. *What problem does ResNet solve?* Training/degradation of very deep networks via skip connections allowing gradients and identity mapping to flow.
2. *Explain a residual block.* y = F(x) + x; the layers learn the residual F(x) = H(x) - x.
3. *Why does it help vanishing gradients?* dy/dx = 1 + dF/dx so gradient always has an identity term.
4. *Basic vs bottleneck block?* Basic: two 3x3 convs; bottleneck: 1x1 reduce, 3x3, 1x1 expand - fewer parameters for deep nets.
5. *Identity vs projection shortcut?* Identity when shapes match; projection (1x1 conv, stride) when channels/size change.
6. *How is ResNet-50 counted as 50 layers?* 1 + 3*16 + 1.
7. *ResNet vs DenseNet skip?* ResNet adds; DenseNet concatenates.
8. *Why does ResNet use GAP before FC?* Reduces parameters, spatially invariant summary.

**Quick revision points**
- Residual: H(x) = F(x) + x; gradient term I + dF/dx.
- Basic block (ResNet 18/34), bottleneck (50/101/152). Projection = 1x1 conv.
- ResNet-34: [3,4,6,3] basic blocks; ResNet-50: [3,4,6,3] bottlenecks, 25.6M params.
- Stem 7x7/2 + maxpool; end with GAP + FC 1000 softmax.
- ILSVRC 2015 winner (He et al., Microsoft).

## Lec 19 — Introduction to Transfer Learning

### Definition and motivation
- **Transfer learning (TL)**: a model trained on one task (source, usually large dataset) is reused as the starting point/foundation for a second (target) task.
- Why: real-world tasks (medical images, satellite data, defense) lack large labeled datasets; training from scratch on small data **overfits**.
- Benefits: (1) better performance on small data; (2) **time and cost efficiency** (from-scratch training takes days/weeks); (3) **adaptability** across domains (natural images -> X-rays); (4) saves compute and storage; faster convergence.

### How it works
1. **Pre-train** on a large source task (e.g., ImageNet 1000-class classification). The network learns general features: edges, textures, shapes (vision) or grammar/embeddings (NLP).
2. **Reuse**: keep the early layers (general, low-level features) and replace the final task-specific layers (e.g., 1000-way softmax -> 3- or 5-class head for tumor grade).
3. **Train** on target data: only the new/unfrozen layers learn.
- Feature hierarchy: early layers = generic (transferable); later layers = more task-specific. Hence earlier layers are frozen, later ones adapted.

### Frozen vs trainable layers
| | Frozen layers | Trainable layers |
|---|---|---|
| Weights/biases | Not updated (no gradient update) | Updated by backprop on new data |
| Purpose | Preserve learned general features | Adapt/specialize to new domain, capture dataset-specific patterns |
| Typical location | Early/base conv layers | New classifier head (and possibly top conv layers) |

### Two main approaches
**1. Feature extraction**
- Freeze **all** pre-trained (convolutional base) layers; use them as a fixed feature extractor.
- Train only a new classifier (dense/softmax) on top.
- Use when: target dataset is **small**, or compute is limited; target similar to source.

**2. Fine-tuning**
- Unfreeze some (usually the top/deeper) layers of the pre-trained model and train them together with the new head, using a **small learning rate** (avoid destroying pretrained weights).
- Use when: target dataset is **relatively large** and similar to the source data. With a very small dataset fine-tuning overfits.
- Common recipe: first train the new head with the base frozen (feature extraction), then unfreeze top blocks and fine-tune at lower LR.

| Scenario | Data size | Similarity to source | Strategy |
|---|---|---|---|
| 1 | small | similar | Feature extraction (train head only) |
| 2 | large | similar | Fine-tune top (or many) layers |
| 3 | small | different | Freeze early, fine-tune carefully / use more augmentation |
| 4 | large | different | Fine-tune whole network (or train from scratch with pretrained init) |

### Advantages (summary)
- Reduced training time, less labeled data needed, better generalization/accuracy than scratch on small data, reduced compute and storage, practical in medicine/defense.

### Applications in computer vision
- Popular pretrained backbones: **VGG16/19, ResNet-50/101, Inception (GoogLeNet/Inception v3), MobileNet, EfficientNet, DenseNet, YOLO** (detection).
- Tasks: image classification, object detection and recognition, image segmentation, face recognition, medical imaging. Also widely used in NLP (pretrained language models/embeddings).

### Few-shot and zero-shot learning (special forms of TL)
- **Few-shot**: model learns a new task from only a few labeled examples per class (using pretrained knowledge).
- **Zero-shot**: model performs a new task with **no labeled examples** of that task (e.g., classify unseen classes through semantic descriptions/embeddings; LLMs and CLIP-like models).
- One-shot: a single example per class.

### Pitfalls
- **Domain mismatch** / negative transfer: source features may not help (e.g., ImageNet -> some medical modalities).
- Fine-tuning with large LR destroys pretrained features ("catastrophic forgetting").
- Input preprocessing must match the pretrained model (size, normalization).
- BatchNorm layers in frozen base: keep in inference mode when frozen.
- Replacing the head requires correct number of output units/activation.

**Interview Q&A**
1. *What is transfer learning and why use it?* Reusing a pretrained model's knowledge for a new task; saves data, time, compute, improves accuracy on small datasets.
2. *Feature extraction vs fine-tuning?* FE freezes the whole base and trains only the new head; fine-tuning unfreezes some layers and trains them with a small LR.
3. *When fine-tune vs feature extract?* Fine-tune when data is large and similar to source; FE when data is small/compute limited.
4. *Why freeze the early layers?* They learn generic features (edges/textures) that transfer well; training them on little data risks overfitting.
5. *Why use a small learning rate for fine-tuning?* To adjust gently without overwriting pretrained knowledge.
6. *Few-shot vs zero-shot?* Few examples vs no labeled examples for the new task.
7. *Name popular pretrained CNNs.* VGG, ResNet, Inception, MobileNet, EfficientNet, DenseNet.
8. *What's negative transfer?* Source knowledge harms target performance because domains are too different.

**Quick revision points**
- TL = reuse pretrained weights: freeze early (general) layers, replace/train the final (task-specific) layers.
- Frozen = no weight updates; trainable = updated.
- Feature extraction (small data) vs fine-tuning (larger similar data, small LR).
- Few-shot (few labels) and zero-shot (none).
- ImageNet-pretrained backbones: VGG, ResNet, Inception, MobileNet, EfficientNet, DenseNet.

## Lec 20 — Hands-on: Standard CNN Architectures (VGG16/VGG19) and Transfer Learning

*(Concept/workflow summary only; no code. Same Alzheimer's MRI dataset as Lec 15: 4 classes, 4,647 train / 1,230 test, 128x128 grayscale, same augmentation pipeline.)*

### Experiment 1: "original" VGG16 / VGG19 trained from scratch on the new dataset
- Re-implemented VGG16 exactly: 5 blocks of 3x3 convs (64,64 | 128,128 | 256x3 | 512x3 | 512x3), 'same' padding, ReLU, 2x2 max-pool (stride 2), then Flatten -> Dense 4096 -> Dense 4096 -> output.
- **Only two changes**: input shape = 128x128x1 and output layer = 4 neurons with softmax (instead of 1000). Adam, categorical cross-entropy, 50 epochs, batch 32 (default).
- Result: **poor test accuracy ~37%** for both VGG16 and VGG19 (VGG19 similar to VGG16).
- Why: a very heavy model (138M parameters) trained from scratch on a small, simple dataset (4 classes, ~4.6K images) cannot generalize; random initialization + huge capacity = poor optimization/overfitting. Simply porting an architecture does not guarantee performance.

### Experiment 2: improving the from-scratch model
Options tried/suggested, in increasing effectiveness:
1. Add **BatchNorm** after each activation in each block and **Dropout**.
2. Replace huge dense layers (4096) with **smaller dense layers** (e.g., 1024 and 512).
3. Replace **Flatten with Global Average Pooling (or Global Max Pooling)** to drastically shrink inputs to the dense layers.
4. If nothing helps -> **Transfer learning** (the most popular and effective approach).

### Experiment 3: Transfer learning with VGG16 (ImageNet weights)
Three crucial settings:
1. **Convert 1-channel input to 3 channels** (concatenate/repeat the grayscale channel 3 times -> 128x128x3). Required because VGG16 was trained on RGB ImageNet images, so its first conv kernels are 3x3x3. Repeating the same channel (instead of "adding fake color") preserves the original pattern/structure.
2. **weights = 'imagenet'**: reuse the learned kernels as feature extractors (edges, textures, shapes).
3. **include_top = False**: drop the original FC classifier (and the fixed 224x224 input / 1000-class output constraint). With include_top=True, you must keep ImageNet's input size and 4096-4096-1000 head; with False you may choose your own input size (>=32x32; here 128x128) and attach your own classifier after the convolutional base.
4. **Freeze the pretrained base** (set trainable = False for all VGG16 layers) so the ImageNet kernels are not disturbed by training; only the new head is trained. (Compile after changing trainable flags.)
- New head: Flatten -> Dropout -> Dense -> Dropout -> Dense -> Dense(4, softmax). Number of layers, neurons, dropout rate, learning rate and epochs are tunable.
- Result: accuracy jumped from ~37% (scratch) to ~**73-77%**.

### Experiment 4: transfer learning + extra layers
- On top of the frozen VGG16 base add **two extra trainable conv layers** (e.g., 128 filters 3x3, same padding, ReLU) + BatchNorm + Dropout (all regularizers), then Flatten (or GAP) + dense head. This lets the network learn dataset-specific features (MRI patterns not in ImageNet).
- Big further improvement in test accuracy, with training accuracy consistent (not an overfitting artifact). Same procedure with VGG19: scratch ~37% -> transfer ~73% -> with extra conv layers much higher.

### Design choices / hyperparameters
- Which pretrained backbone (VGG16/19/ResNet/Inception ...); how many layers to freeze; head size; dropout rate; learning rate (small if fine-tuning); epochs; BN placement; Flatten vs GAP; number of extra conv layers.
- Data pipeline reused: augmentation on train only; rescale on test.
- Key takeaway: model complexity must match data size; transfer learning is the reliable way to use big architectures on small datasets.

### Lessons / pitfalls
- ImageNet-pretrained models expect 3-channel input and (often) specific preprocessing; ensure input matches.
- Forgetting to freeze the base -> the pretrained kernels get destroyed by large initial gradients from a randomly initialized head.
- include_top=True is not usable when your input size/classes differ.
- Domain gap: MRI grayscale vs natural RGB; therefore extra trainable conv layers (or partial fine-tuning) help.
- Evaluate on the untouched test generator; compare scratch vs transfer.

**Interview Q&A**
1. *Why did VGG16 from scratch give only ~37% accuracy?* Too large a model for a small dataset, random init, no regularization -> unable to generalize/optimize.
2. *Why convert grayscale to 3 channels for pretrained nets?* Pretrained first-layer filters expect 3 channels; repeating the channel keeps original structure with no fake colors.
3. *What does include_top=False do?* Removes the classification head so you can use your own input size and classifier; keeps the convolutional base.
4. *Why freeze the base layers?* Preserve ImageNet features and avoid corrupting them with early noisy gradients; also fewer trainable params.
5. *What does weights='imagenet' mean?* Initialize with kernels trained on ImageNet.
6. *Ways to improve a heavy CNN on small data?* BN, dropout, smaller dense layers, GAP instead of Flatten, augmentation, transfer learning.
7. *Why add extra conv layers on top of the frozen base?* Adapt to the new domain; task-specific features not captured by ImageNet.
8. *When would you unfreeze layers?* After the head converges, unfreeze top conv blocks and fine-tune with a very low learning rate.

**Quick revision points**
- Scratch VGG16/19 on tiny data: ~37%. Transfer learning: ~73-77%. + extra conv: higher.
- Three TL rules: make 3 channels; include_top=False (+ weights='imagenet'); freeze base layers.
- Replace Flatten with GAP and shrink dense layers to cut parameters.
- Keep augmentation for train only.

## Lec 21 — Hands-on: Building a Deep CNN Ensemble Model (Stacking)

*(Concept/workflow summary only; no code. Same Alzheimer's MRI dataset: 4 classes, 128x128x1 inputs.)*

### Ensemble learning idea
- Instead of one model, train **several independent (diverse) models** and combine their predictions to get a more accurate and robust final prediction. Reduces variance, errors of individual models tend to cancel, and confidence in the final decision is stronger when models agree.
- Common ensemble types: **bagging** (e.g., random forest; parallel models on bootstrap samples, average/vote), **boosting** (sequential, models correct previous errors), **stacking** (a second-level model learns how to combine base-model outputs), simple voting/averaging.
- This lecture: **stacking** with deep CNNs.

### How the stacking ensemble works
1. **Level-0 (base) models**: build 3 *different* CNNs (CNN1, CNN2, CNN3) - different depth/filters/architecture; any design is valid (or use pretrained/transfer-learning models). Each ends with 4 neurons + softmax.
2. Pass every image through all three CNNs -> each gives 4 class probabilities. E.g., CNN1: [0.1, 0.2, 0.6, 0.1].
3. **Concatenate** the predictions: 3 models x 4 classes = **12 features per image** (meta-features). Each feature is named e.g. "CNN1-P(class1)".
4. With the true label attached, this creates a new **tabular dataset (metadata)** - 12 features + label - like a CSV.
5. **Level-1 (meta-learner)**: a simple model (here an MLP with two hidden layers, dropout, softmax output of 4 classes; could also be logistic regression, random forest, XGBoost) trains on the metadata to produce the final prediction.
- Hence the name **meta-learner**: it learns from the predictions of other models.

### What the meta-learner learns
- How much to trust each base model and in which situation/class; patterns across models' confidences.
- Example 1: all three CNNs give very low probability for class 1 (0.10, 0.15, 0.05) -> meta-learner learns **not to predict class 1** (reduces false positives).
- Example 2: all three give high probability for class 3 (0.60, 0.70, 0.65) -> strong agreement = strong evidence for class 3, final confidence higher than any individual.
- Can learn to weight a stronger model more, or rely on a model for a specific class.

### Implementation workflow (Keras functional style)
- Build, compile, train each CNN separately (50 epochs each, Adam, categorical cross-entropy), evaluate individually. Results: CNN1 ~97%, CNN2 ~86-87%, CNN3 ~86%.
- Stacking model: define a single **input (128x128x1)** -> feed to each CNN -> get the three prediction vectors -> **concatenate (merged, 12-dim)** -> meta-MLP -> softmax output. Wrap input/output into a Model (functional API).
- **Freeze the base CNNs** (set trainable = False) so only the meta-learner trains, since base CNNs were already trained; compile and fit using the training generator; evaluate on the test generator.
- Result: stacked model ~**98%** test accuracy, with low training/validation loss, consistent (not a fluke) - better than the individual models, even when two bases were weak.
- Intentionally simple/small base CNNs were used to show the power of stacking.

### Design choices and extensions
- Number and diversity of base models (more diverse = better); use only the best-performing models (e.g., CNN1 + CNN3); use pretrained models (VGG, ResNet) as base learners.
- Meta-learner type and size; hyperparameter tuning; dropout.
- Research directions: different combinations of CNNs, other meta-learners.

### Pros / cons
- Pros: higher accuracy and robustness, reduces overfitting/variance, exploits complementary strengths, reduces false positives.
- Cons: more training time and compute, more complex inference (all base models must run), harder to deploy/interpret, risk of **data leakage** if the meta-learner is trained on base-model predictions for the same data the base models memorized.

### Pitfalls
- **Leakage/overfitting**: base models' training-set predictions are over-optimistic; the textbook fix is to generate meta-features via **out-of-fold (k-fold) predictions** or a separate hold-out set. In the lecture the same training data was used (simple approach).
- Models too similar -> little gain; models must make different errors (diversity).
- Forgetting to freeze base models -> retraining them wastes time/unstabilizes.
- Class order of concatenated outputs must stay consistent.
- Stacking vs simple averaging: stacking learns weights; averaging uses fixed equal weights.

**Interview Q&A**
1. *What is an ensemble and why does it work?* Combining multiple models; independent errors cancel, lowering variance and improving accuracy/robustness.
2. *Explain stacking.* Base models produce predictions; these become features for a meta-learner that outputs the final prediction.
3. *Bagging vs boosting vs stacking?* Bagging: parallel, resampled data, average (reduces variance). Boosting: sequential, focus on errors (reduces bias). Stacking: learns the combiner with a meta-model over heterogeneous models.
4. *What is the input to the meta-learner?* Concatenated predicted probabilities (here 3 x 4 = 12 features).
5. *Why freeze the base CNNs?* They are already trained; only the meta-learner should learn to combine.
6. *How to avoid leakage in stacking?* Use out-of-fold predictions or a separate validation split for meta-features.
7. *Why can the ensemble beat its best member?* Combines complementary information, corrects individual errors, agreement boosts confidence.
8. *Trade-offs?* Better accuracy vs cost, latency, complexity.

**Quick revision points**
- Stacking: N CNNs -> N x classes probabilities -> concatenate -> meta-learner (MLP) -> final class.
- Base results ~97/86/86% -> stacked ~98%.
- Freeze base models; train only the meta-learner.
- Meta-learner learns trust/agreement patterns (e.g., all-low prob -> don't predict that class).
- Needs diversity; beware leakage.

## Lec 22 — Need for XAI, Permutation Channel Importance (PCI), Occlusion Method

### Why Explainable AI (XAI)?
- A CNN may give e.g. 98% accuracy on chest X-rays (pneumonia vs normal), but we do not know **why** it predicted so, **which region** it looked at, or whether it used genuine medical features or **artifacts** (labels, scanner marks, bias). Neural networks are **black boxes**: high accuracy but low transparency.
- Consequences of opacity: lack of **trust** (can a doctor rely on it?), **accountability** (who is responsible for a wrong prediction?), **fairness** (are groups treated equally / bias), **ethical and regulatory** compliance (e.g., GDPR "right to explanation").
- XAI provides **prediction + reasoning** (e.g., highlighted regions/features), shifting from "prediction only" to "prediction with explanation" - essential for **high-stakes domains**: medical diagnosis, autonomous driving, fraud detection, judicial decisions, finance. Also helps debugging, detecting bias/data leakage, and model improvement.

### What is an "explanation"?
Answers questions such as:
- Why did the model classify sample S1 as benign and S2 as malignant?
- Which features were most influential for the decision?
- How would the output change if certain inputs were modified (counterfactual / sensitivity)?
- Can we trust the decision for this specific case?
- Goal: make AI decisions **interpretable, transparent and trustworthy**.
- Interpretability vs explainability: interpretability = understanding the mechanism of the model itself; explainability = post-hoc justifications of outputs. Local explanation (single prediction) vs global (whole model).

### Categories of XAI techniques (as listed in the lecture)
| Category | Idea | Examples |
|---|---|---|
| Permutation / perturbation-based | Shuffle or alter inputs, observe change in prediction | **PCI, Occlusion, SHAP** |
| Post-hoc and model-agnostic | Explain a trained model, works for any ML/DL model | **LIME** (also SHAP) |
| Gradient-based | Use gradients from backprop to find important inputs | Saliency maps, Grad-CAM, Integrated Gradients |
| Interpretability by design | Model is inherently transparent | **CAM** (class activation maps), linear/tree models |
- **Post-hoc** = explanation generated after training. **Model-agnostic** = works on any model (treats it as a black box).

### Method 1: Permutation Channel Importance (PCI)
- Purpose: find **which input channel** (R, G or B for color images) matters most to the model.
- Procedure:
  1. Train the CNN; compute **baseline performance** (e.g., accuracy = 90%).
  2. Pick one channel (e.g., red); **randomly shuffle all its pixels** across the image/dataset while leaving the other channels untouched -> permuted image (breaks the channel's information).
  3. Re-evaluate the trained model on the permuted data (no retraining) -> accuracy A_perm.
  4. **Importance I_c = baseline accuracy - permuted accuracy.**
  5. Repeat for G and B.
- Example: baseline 90; shuffle R -> 70 (I_R = 20); shuffle G -> 85 (I_G = 5); shuffle B -> 89 (I_B = 1). Interpretation: model relies heavily on red, somewhat on green, barely on blue.
- Large drop = important channel; small/no drop = unimportant.
- Characteristics: model-agnostic, simple, global (dataset-level); cheap (no retraining); only channel-level granularity.
- Pitfalls: correlated channels (shuffling one may be compensated by others), results depend on random shuffles (repeat and average), out-of-distribution permuted samples.

### Method 2: Occlusion sensitivity
- Purpose: find **which spatial regions/pixels** drive a prediction (local explanation) - produces a **saliency heat map**.
- Procedure:
  1. Compute baseline prediction probability for the true/predicted class (e.g., P(dog) = 0.98).
  2. Choose **patch size** (e.g., 3x3; user's choice) and **stride**.
  3. Place the patch over a region and **occlude it** (set pixels to 0, or the mean pixel value); rest of the image unchanged.
  4. Predict again on the occluded image -> P_occ.
  5. **Delta P = P_baseline - P_occ** = importance of that patch. Add Delta P to all pixels under the patch in an accumulation map.
  6. Slide the patch with stride; repeat across the whole image; overlapping contributions are **added**.
  7. **Normalize** by the number of times each pixel was covered (corner pixels covered once, central pixels many times) to remove bias: normalized value = accumulated / count.
  8. Result = saliency heat map; higher value = region more important.
- Example: patch on background -> P = 0.97, Delta P = 0.01 (unimportant); patch on the dog's face -> big drop, Delta P = 0.56 (important).
- Replacement choices: zeros, mean pixel, blur, gray.
- Characteristics: model-agnostic, intuitive, visual, needs no gradients; but **computationally expensive** (one forward pass per patch position), depends on patch size/stride/occlusion value, ignores feature interactions, occluded images are out-of-distribution.

### PCI vs Occlusion
| | PCI | Occlusion |
|---|---|---|
| Perturbation | shuffle whole channel | mask patch with zeros/mean |
| Granularity | channel (R/G/B) | spatial region/pixel |
| Output | importance score per channel | saliency heat map |
| Metric | accuracy drop | probability drop (Delta P) |
| Scope | global-ish | local (per image) |
| Cost | few evaluations | many forward passes |
- Both: **model-agnostic, permutation/perturbation based**; large drop = important.

### Pitfalls and caveats
- Explanations are approximations, not ground truth; plausible highlight does not prove causality.
- Must normalize occlusion maps; choose patch size relative to object size.
- Always check that explanation aligns with domain expertise (e.g., highlights lung region, not text marker).

**Interview Q&A**
1. *Why is XAI needed?* Black-box models are not transparent; for high-stakes decisions we need trust, accountability, fairness, regulatory compliance and the ability to debug.
2. *Local vs global explanations?* Local explains one prediction (occlusion, LIME); global explains overall behaviour (PCI, feature importances).
3. *How does permutation importance work?* Shuffle one feature/channel, measure the performance drop vs baseline; bigger drop = more important.
4. *Explain occlusion sensitivity.* Slide a masking patch over the image, measure probability drop; accumulate and normalize into a heat map.
5. *Why normalize the occlusion map?* Pixels covered by more patch positions accumulate larger values; dividing by coverage count removes this bias.
6. *What does "post-hoc" and "model-agnostic" mean?* Explanation after training; works on any model without access to internals.
7. *Categories of XAI methods?* Perturbation/permutation (PCI, occlusion, SHAP), post-hoc agnostic (LIME), gradient-based (Grad-CAM, saliency), interpretable by design (CAM).
8. *Limitations of occlusion?* Costly, depends on patch size and fill value, ignores interactions, off-distribution inputs.

**Quick revision points**
- Black box -> trust, accountability, fairness, ethics issues; XAI gives prediction + reasoning, vital in medicine, driving, fraud, legal.
- Four technique families: permutation-based, post-hoc/model-agnostic, gradient-based, interpretable-by-design.
- PCI: I = baseline - permuted accuracy per channel (e.g., 90-70 = 20).
- Occlusion: Delta P = P_base - P_occluded, accumulate, divide by visit count, get heat map.
- Both model-agnostic; next lectures: SHAP, LIME.

---

## Lec 23 — SHAP and LIME

**Context:** Explainable AI (XAI) answers "which input features (pixels / super-pixels / columns) drove this prediction?" Previous lecture: PDP/ICE-style and occlusion. This lecture: SHAP (SHapley Additive exPlanations) and LIME (Local Interpretable Model-agnostic Explanations). Both are **model-agnostic**, **perturbation-based** (only need input -> output access, no gradients).

### Super-pixels (the "feature" for images)
- A single pixel means nothing to a CNN; CNNs respond to patterns (edges, shapes, texture).
- **Super-pixel / segment** = small contiguous region of visually similar pixels. Image is split into many (tens to hundreds) super-pixels; each super-pixel is treated as ONE feature.
- Tabular analogue: feature = column (age, BP, cholesterol). Text analogue: feature = word/token.
- **Perturbed instance** = image where some super-pixels are kept ("on") and others masked ("off"). Pass each perturbed image through the black-box CNN and record the class probability (e.g. P(tree frog)). Masking important regions -> probability drops (0.94 original -> 0.52 when key parts hidden; 0.91 when important parts kept).

### SHAP (Shapley values from cooperative game theory)
Idea: features are "players", prediction is the "payout"; distribute the payout fairly by averaging each feature's marginal contribution over all possible coalitions.

Formula for feature i:

phi_i = SUM over S subset of F\{i} of  [ |S|! (|F|-|S|-1)! / |F|! ] * [ f(S U {i}) - f(S) ]

- F = set of all features (super-pixels); |F| = n. S = any subset NOT containing i. f(S) = model output when only S is kept.
- Bracket 2 = **marginal contribution** of i given S. Bracket 1 = **weight** (how much that subset size matters).
- Number of subsets = 2^n (exponential -> exact SHAP is expensive; approximations like KernelSHAP/TreeSHAP/DeepSHAP are used).

**Worked example (3 super-pixels A, B, C; 8 subsets: {}, A, B, C, AB, AC, BC, ABC):**
- Weights (n=3): |S|=0 -> 0!2!/3! = 1/3; |S|=1 -> 1!1!/3! = 1/6; |S|=2 -> 2!0!/3! = 1/3. (|S|=3 excluded since it must not contain i.)
- Model outputs (toy): f({})=0.1, f(A)=0.7, f(B)=0.5, f(AB)=0.75, f(ABC)=0.9.
- For A with S={}: (0.7-0.1)=0.6 x 1/3 = 0.2. For S={B}: (0.75-0.5)=0.25 x 1/6 = 0.041. Sum over S in {}, {B}, {C}, {BC} -> phi_A = +0.46. Similarly phi_B = 0.28, phi_C = 0.06.
- **Efficiency / consistency check:** sum of Shapley values = f(all) - f(none) = 0.9 - 0.1 = 0.80 (0.46+0.28+0.06 = 0.80). The total effect is fairly distributed - this is the "additive" property.
- Visualization: positive values red/pink (supports class), negative blue (opposes), ~0 white/neutral; intensity = magnitude. A (frog face) strongest red.

### LIME
Same first steps (super-pixels, perturbations), but instead of game theory it **fits a simple interpretable surrogate model locally around ONE instance**.
1. Segment image into d super-pixels; each perturbed sample is a **binary vector** (1 = kept, 0 = masked), e.g. 101 for d=3. Original image = all ones (111).
2. Generate perturbed samples (2^d combos in the toy example; in practice random sample of them), run through black-box CNN -> f(S).
3. Compute **distance** of each sample from the original: difference vector vs 111, Hamming count of differing bits, Euclidean distance (e.g. sqrt(3)=1.732, sqrt(2)=1.414, 1, 0).
4. Convert distance to **proximity weight with an exponential kernel**: w = exp( - d^2 / sigma^2 ), kernel width sigma = 0.75 * sqrt(number of features) (value from original LIME paper; = 0.75*sqrt(3) in the example). Examples: d=1.732 -> w~0.169; d=1.414 -> ~0.306; d=0 -> 1. Samples near the original get high weight, far ones (e.g. nearly everything masked) get low weight.
5. Fit **weighted linear regression** y = b0 + b1*A + b2*B + b3*C, minimizing weighted MSE (weights multiply squared error). Gradient descent / closed form finds betas.
6. The **coefficients ARE the explanation**: e.g. A=0.41, B=0.24, C=0.04 -> A strongest positive influence, C negligible. Negative coefficient = region argues against the class.

(Recap of regression used: multilinear regression y = b0 + b1x1 + b2x2, MSE loss, update b := b - lr * dLoss/db.)

### SHAP vs LIME
| Aspect | SHAP | LIME |
|---|---|---|
| Foundation | Shapley values, game theory | Local surrogate (weighted linear regression) |
| Subsets used | All coalitions (exact) or sampled | Random perturbations around one instance |
| Weighting | Combinatorial factorial weights | Distance kernel exp(-d^2/sigma^2) |
| Guarantees | Efficiency, symmetry, dummy, additivity | None formal; depends on kernel/sampling |
| Cost | Exponential (2^n) unless approximated | Cheaper, but unstable |
| Scope (lecturer) | Called "global" (uses all features/subsets) | "Local" - depends on single instance |
| Data types | Image, tabular, text | Image, tabular, text (LimeImage/Tabular/Text explainers) |

Nuance for interviews: strictly, SHAP values are *local* per-prediction explanations that can be aggregated (mean |phi|) for global feature importance; the lecturer's "global" refers to the fact it considers all feature subsets, while LIME's computation is anchored to a single instance.

### Pros / cons / pitfalls
- Pros: model-agnostic, work on black boxes, no gradients; SHAP has theoretical fairness guarantees; LIME is simple/fast.
- Cons: SHAP exponential cost; LIME unstable (different runs/segmentations give different explanations), sensitive to kernel width and segmentation; masking creates out-of-distribution images (grey/black patches); correlated features distort attributions.
- Pitfall: treating a single pixel as feature; forgetting S excludes i; forgetting the |S|=n subset has no weight.

**Interview Q&A**
1. *What is a super-pixel and why use it?* Group of similar adjacent pixels; single pixels carry no meaning for CNNs and are too many to perturb.
2. *State the Shapley value formula.* Weighted average over subsets S not containing i of f(S U i) - f(S), weight |S|!(n-|S|-1)!/n!.
3. *What does the SHAP efficiency property say?* Sum of phi_i = f(x) - E[f] (prediction minus baseline); attributions fully account for output.
4. *How does LIME work?* Perturb instance, query black box, weight samples by proximity (exponential kernel), fit weighted linear model; coefficients = explanation.
5. *Why "local" in LIME?* Surrogate is only valid in the neighbourhood of one instance; kernel weights emphasise nearby samples.
6. *Why is exact SHAP expensive?* 2^n coalitions; use KernelSHAP, TreeSHAP, DeepSHAP, sampling.
7. *When use SHAP over LIME?* When you need consistent, theoretically grounded, additive attributions (e.g. regulated domains); LIME when speed/simplicity matters.
8. *Limitations of both?* Assume independence/masking validity, instability, can mislead with correlated features.

**Quick revision points**
- Feature (image) = super-pixel; on/off masks = perturbations.
- SHAP weight = |S|!(n-|S|-1)!/n!; marginal = f(S U i) - f(S); sum phi = f(all) - f(none).
- LIME: binary vector -> distance -> kernel weight exp(-d^2/sigma^2), sigma=0.75*sqrt(d) -> weighted linear regression -> coefficients.
- Both model-agnostic and perturbation-based; red = positive, blue = negative.

---

## Lec 24 — Guided Backpropagation

**Setting:** A CNN is already trained. At test time we pass an image, get a prediction (e.g. zebra) and ask: *which input pixels contributed most to the class score?* Backprop is used ONLY to compute gradients for explanation - **no weight update** happens. One backward pass per image.

### Key terms
- **Class score y^c**: the logit (pre-softmax value) of the predicted class c. Gradients are taken of the logit, not the softmax probability (softmax couples classes and saturates).
- **Saliency / gradient map**: dy^c/dx over input pixels; large magnitude = pixel matters.
- Guided backprop (Springenberg et al., 2015) = a **modified backward pass through ReLU** that yields much sharper, cleaner saliency maps than plain gradients.

### The three ReLU backward rules
Let the forward activation at a ReLU be a (pre-ReLU value z) and the incoming gradient be g.
| Method | Backward rule through ReLU |
|---|---|
| Standard backprop | g * 1[z > 0] (forward ReLU mask only) - pass gradient only where the neuron was active in the forward pass |
| Deconvnet | g * 1[g > 0] (backward mask only) - pass only positive gradients, ignore forward activity |
| **Guided backprop** | g * 1[z > 0] * 1[g > 0] - BOTH masks; only positive gradients through positive activations |

- **Forward ReLU mask** = derivative of ReLU: 1 if z > 0, else 0. Tells which neurons were active.
- **Backward ReLU mask** = 1 where incoming gradient > 0, else 0. Blocks negative gradients ("negative evidence").
- Both masks are applied simultaneously with elementwise multiplication to the raw gradient -> **guided gradient map**.
- Example: raw gradients (-2, 3, -1...) multiplied by forward mask (1,0,1..) then backward mask (0,1,0..) leaves only entries that survive both.

### Full working mechanism
1. Forward pass: input -> conv (K kernels -> K feature maps) -> ReLU -> flatten -> dense -> logit y^c.
2. Backward pass: gradients at dense and flatten layers are computed but **not used by the guided rule**; guided rules kick in once the gradient reaches the (last) convolution/ReLU layer.
3. For EACH of the K feature maps apply forward mask x backward mask x gradient -> K guided gradient maps.
4. Propagate back through the convolution with a **transposed convolution using the flipped (180-degree rotated) kernel**. Output size of transposed conv = input + kernel - 1 (e.g. 5x5 gradient with 3x3 kernel -> 7x7, restoring original 7x7 input; 2x2 with 2x2 -> 3x3).
5. Transposed conv mechanics: each gradient element multiplies the flipped kernel, result is placed at that element's position in a zero-initialised output, overlapping regions are **summed**.
6. Sum the K resulting maps elementwise -> final map at input size. High value = pixel contributed strongly; zero = no contribution.
7. **Multiple conv layers:** repeat at each ReLU/conv stage going backward: apply masks, transposed-convolve with flipped kernels, sum across channels, continue until the input is reached.
- Output visualization shows crisp object edges (zebra outline visible) whereas input/plain saliency looks noisy.

### Pros / cons
- Pros: sharp, edge-like visualizations; single backward pass (cheap); fine-grained pixel-level detail.
- Cons: **not class-discriminative** (a famous finding - highlights edges of whatever is salient, similar for different classes; sanity checks show it behaves like an edge detector partly independent of the weights); needs gradient access / ReLU nets; pixel-level maps less human-intuitive than Grad-CAM; cannot say much about negative evidence since negatives are discarded.
- Pitfalls: confusing "backpropagation" with training; forgetting both masks; using softmax output instead of logit; forgetting kernel flip.
- Often combined with Grad-CAM as **Guided Grad-CAM** (elementwise product) to get class-discriminative AND high-resolution maps.

**Interview Q&A**
1. *Are weights updated in guided backprop?* No; model is frozen, gradients only used for attribution.
2. *Why use the logit rather than softmax probability?* Softmax normalises across classes, so gradients are affected by other classes and saturate; logit isolates evidence for class c.
3. *Difference between standard backprop, deconvnet and guided backprop at a ReLU?* Forward mask only; backward (gradient-sign) mask only; both masks.
4. *Why does guided backprop give cleaner maps?* Discards negative gradients that cancel/ add noise; keeps only pixels that positively support the class.
5. *What is forward ReLU mask in math terms?* Derivative of ReLU, 1[z>0].
6. *Why flipped kernels / transposed conv in the backward pass?* Gradient of convolution w.r.t. input is a convolution of the output gradient with the 180-degree rotated kernel (full convolution), which restores spatial size.
7. *Main weakness?* Not class-specific and partly insensitive to model weights (sanity-check failure); pair with Grad-CAM.
8. *Output size of transposed convolution?* (input - 1)*stride + kernel (stride 1: input + kernel - 1).

**Quick revision points**
- Guided = forward ReLU mask AND backward (positive-gradient) mask on top of raw gradient.
- Start from class logit y^c; one backward pass; no weight updates.
- Transposed conv with flipped kernel, sum overlaps, sum over channels -> input-sized map.
- Sharp edges, not class-discriminative; combine with Grad-CAM.

---

## Lec 25 — Grad-CAM and Class Activation Maps (CAMs)

**Reminder:** XAI is applied to an already trained model at inference; "gradient"/"back-propagation" here means computing gradients for explanation, not updating weights.

### CNN vocabulary recalled
- Feature map = output of one kernel; each value = **activation**; one feature map = one **channel**. K kernels -> K channels A^1..A^K.
- Early layers: edges/lines; mid layers: textures; **last conv layer: high-level, semantically rich features while still retaining spatial layout** - this is why CAM-type methods use the last conv layer (not flatten/dense, which destroy the height x width structure).
- Logit y^c = pre-softmax score of predicted class c.

### Grad-CAM (Gradient-weighted Class Activation Mapping)
- **Model-specific** XAI: needs conv layers/feature maps, so works on CNN-based architectures only (not plain MLPs, not generic black boxes).
- Needs: last conv layer, its feature maps (post-ReLU), their activations, and gradients flowing into them.

**Algorithm**
1. Forward pass -> feature maps A^k of last conv layer (k = 1..K) and logit y^c.
2. Backward pass: ignore dense/flatten gradients; take gradient of y^c w.r.t. every activation in each A^k: dy^c / dA^k_ij.
3. **Importance weight per channel** = global average pooling of gradients:
   alpha_k^c = (1/Z) * SUM_i SUM_j  dy^c / dA^k_ij ,  Z = H*W.
   Large positive average gradient -> channel important (big weight); many negative/small gradients -> small/negative weight. Example: weights 0.132 (A1), small (A2, many negatives), large (A3, all positive) -> importance A3 > A1 > A2.
4. **Weighted combination + ReLU:**
   L_GradCAM^c = ReLU( SUM_k alpha_k^c * A^k )
   ReLU keeps only features with positive influence on class c.
5. Normalise, colour-map, **upsample** (bilinear) to image size (map is coarse, e.g. 7x7 or 14x14) and superimpose as heat map.
- Interpretation: brighter = more evidence for class; zero = no support.

### CAM (original Class Activation Mapping, Zhou et al.)
- Requires a **special architecture**: conv layers -> **Global Average Pooling (GAP)** -> **single fully connected layer** -> softmax. (No flatten, no multiple dense layers.)
- GAP: G_k = (1/Z) SUM_ij A^k_ij. Class logit: y^c = SUM_k w_k^c * G_k + b.
- **CAM_c = SUM_k w_k^c * A^k** (use the FC weights of the predicted class directly as channel weights), then ReLU, upsample, overlay.
- **Pure forward-pass technique**: no gradients, no backprop.
- Why GAP instead of flatten: flatten loses spatial information; GAP keeps one value per channel and links channel maps to class weights.

### Grad-CAM vs CAM
| | CAM | Grad-CAM |
|---|---|---|
| Channel weights | Learned FC weights w_k^c | Averaged gradients alpha_k^c |
| Architecture | Conv + GAP + 1 FC only | Any CNN (VGG, ResNet, with dense layers) |
| Needs gradients | No | Yes (one backward pass) |
| Retraining needed | Often (to fit architecture) | No |
| Generality | Restrictive | Generalises CAM (shown equal for GAP nets) |

Grad-CAM was invented precisely because CAM was too restrictive (VGG16 has two 4096-unit dense layers; ResNet etc. don't fit). Later variants: Grad-CAM++ (better multi-instance localisation, pixel-wise weighting), Score-CAM (gradient-free), Eigen-CAM.

### Pros / cons
- Pros: class-discriminative, intuitive blobs, no retraining, applicable to many CNN tasks (classification, captioning, VQA).
- Cons: low resolution (coarse), only CNN-based, can miss multiple instances/extent of object, gradient saturation/noise, depends on chosen layer.
- Pitfalls: using flatten/dense layers (no spatial map), skipping the ReLU (negative regions confuse), forgetting upsampling.

**Interview Q&A**
1. *Why last conv layer?* Best trade-off: high-level semantics with spatial information intact.
2. *How does Grad-CAM compute channel importance?* Global-average-pool the gradients of the class logit wrt each feature map.
3. *Why ReLU in Grad-CAM?* Keep only regions with positive influence on class; negatives belong to other classes.
4. *Why is Grad-CAM "model specific"?* Needs conv feature maps and gradients; works for CNN families only.
5. *How is CAM different?* Uses FC weights after GAP, needs special architecture, no gradients.
6. *Why does CAM not suit modern nets?* Needs conv -> GAP -> single FC; VGG/ResNet variants with extra dense layers break the assumption.
7. *Grad-CAM vs guided backprop?* Grad-CAM: coarse, class-discriminative; guided backprop: fine, edge-like; Guided Grad-CAM multiplies both.
8. *Is anything trained in Grad-CAM?* No; zero weight updates.

**Quick revision points**
- alpha_k = mean of gradient over spatial dims; map = ReLU(sum alpha_k A^k); upsample + overlay.
- CAM weights = final FC weights; needs GAP + one FC; forward only.
- Last conv layer chosen for semantics + spatial layout.
- Grad-CAM = generalisation of CAM; Grad-CAM++ improves it.

---

## Lec 26 — Hands-on Implementation of XAI Methods (concepts only)

Demo by a PhD student (IISc) walking one image through five+ XAI techniques using a **pre-trained ResNet-50 (ImageNet, 1000 classes)** in eval mode on GPU, with standard ImageNet preprocessing. Code is provided separately; below are only concepts and lessons.

### Motivation recap
- Deep nets (CNNs, transformers) are accurate but **black boxes** (layered nonlinear mapping).
- Needed in **safety-critical domains** (medicine, autonomous driving, finance): which part of the image caused "pneumonia"? Is the model looking at the tumour or an artefact / spurious correlation? Can a domain expert verify reasoning?
- XAI = family of methods giving **human-interpretable attributions** of features responsible for a prediction -> trust, transparency, debuggability, **bias detection** (e.g. doctor vs nurse classifier attending to gender from historical bias).
- Two questions: "**Where** is the model looking?" (CAM, Grad-CAM, Grad-CAM++) and "**What local changes** matter most?" (occlusion, SHAP, LIME).

### Workflow
1. Load pre-trained model, set eval (no dropout/BN updates, no weight updates), define preprocessing and class labels.
2. Pick test image (two dogs on grass); model predicts **golden retriever, prob ~0.54** among 1000 classes.
3. Choose target class index; run each attribution method for that target; normalise (aggregate channels) and plot as heat map (red = high, blue = low).

### Methods demonstrated
| Method | Idea | Needs gradients? | Architecture constraint | Observed result |
|---|---|---|---|---|
| **Occlusion sensitivity** | Slide a patch/window (size, stride) replacing region with baseline (grey/zero); measure drop in target-class probability | No | None (model-agnostic) | Coarse blocky map, focus on dog face; not precise |
| **Integrated Gradients** | Integrate gradients along straight path from baseline (black image) to input; discretised into n steps; baseline same shape as input | Yes | Differentiable model | Sharp, focused on dogs; satisfies completeness axiom (attributions sum to f(x)-f(baseline)) |
| **Guided Backprop** | Backward ReLU modified: only positive gradients through positive activations | Yes | ReLU nets | Very sharp, edge-like, concentrated on dog faces |
| **Grad-CAM** | Gradient-weighted last-conv feature maps, ReLU, upsample | Yes | CNN only; must specify target layer (e.g. layer4 of ResNet-50) | Smooth, holistic blob over the dog - human-aligned |
| **Grad-CAM++** | Improved weighting (higher-order gradients) for multiple instances / better localisation | Yes | CNN only | Similar but slightly more precise (shown quantitatively over large sets) |
| **LIME / SHAP** | Perturb super-pixels, query black box, fit surrogate / Shapley | No | None | Least precise visually, most expensive (many forward passes, more GPU memory/time) |

### Key lessons / design choices
- **Generality vs quality trade-off:** CAM family (CNN + gradients) gives best visual explanations; occlusion/IG/guided backprop need less architecture assumptions; LIME/SHAP need only input-output access (work even for non-differentiable pipelines, e.g. logic-based combos) but cost heavy compute.
- Hyper-parameters: occlusion window shape and stride; IG number of steps and baseline; Grad-CAM target layer and target class; LIME/SHAP number of perturbation samples / segmentation granularity and batch size.
- Sliding-window occlusion = cheap to understand but resolution limited by window size.
- Grad-CAM heatmaps are coarse (feature map resolution) so are upsampled; they match how humans see (whole dog, not pixels).
- Sanity: model looked at the dogs/faces -> good sign; a model attending to background would reveal spurious correlation.
- Library versions (e.g. numpy) can conflict across XAI libraries - practical gotcha.

**Interview Q&A**
1. *Why eval mode when explaining?* Disable dropout/batch-norm updates, avoid unnecessary gradient bookkeeping, deterministic outputs.
2. *Occlusion's pros and cons?* Simple, model-agnostic, intuitive; coarse, costly with small strides, baseline-dependent.
3. *What does Integrated Gradients do and why a baseline?* Accumulates gradients along path baseline->input to avoid gradient saturation; completeness axiom needs a reference input.
4. *Which method for non-differentiable models?* LIME/SHAP/occlusion (black-box).
5. *Which methods are CNN-specific?* CAM, Grad-CAM, Grad-CAM++.
6. *How to detect model bias with XAI?* Inspect attributions for protected/irrelevant features (gender, watermarks, hospital tags).
7. *Why is Grad-CAM often preferred for vision?* Class-specific, smooth, human-aligned, cheap.
8. *Prediction confidence 0.54 for 1000 classes - is it low?* No; with 1000 classes (and similar dog breeds) 0.54 is high, other mass is spread across related breeds.

**Quick revision points**
- Taxonomy: gradient-free black-box (occlusion, LIME, SHAP) vs gradient-based (IG, guided BP) vs CNN-specific (CAMs).
- Always specify target class; choose layer for Grad-CAM.
- XAI use cases: trust, debugging, bias, regulation, medical safety.

---

## Lec 27 — Image Segmentation

### Vision tasks hierarchy
| Task | Output |
|---|---|
| Classification | One label per image (zebra) |
| Classification + localization | Label + one bounding box (single object) |
| Object detection | Labels + bounding boxes for multiple objects |
| **Image segmentation** | Per-pixel class (dense prediction) |

### Image segmentation
- Partition an image into distinct pixel groups (segments) so the region of interest is isolated. Used to extract the object for downstream recognition/description. Heavily used in **biomedical imaging** (tumour in CT/MRI) where clinicians need only the lesion region.
- **Semantic segmentation:** every pixel gets a class; all objects of same class share one colour/label (both cats green).
- **Instance segmentation:** separates individual objects of the same class (cat 1 green, cat 2 red).
- (Panoptic = semantic + instance, extra context.)

### Segmentation mask
- Image of same size (H x W) as input, where each pixel stores a class value; must align exactly when overlaid.
- **Binary mask:** 1/True = ROI (car), 0/False = background.
- **Multi-class mask:** integer per class (0 background, 1 dog, 2 cat).

### U-Net (Ronneberger, Fischer, Brox, 2015)
- Designed for **biomedical image segmentation**; U-shaped fully convolutional network. Works with small datasets (heavy augmentation).
- Input image -> output segmentation map.

**Down/up-sampling:** Downsampling halves spatial dimensions repeatedly (H -> H/2 -> H/4 -> H/8 -> H/16) producing low-resolution maps that capture *what* is present (context) and reduce computation. Upsampling restores size so mask equals input size.

**Encoder (contracting path)** - repeated blocks: two 3x3 conv (no padding, ReLU) + 2x2 max-pool stride 2. Example in paper: 572x572 input -> 570 -> 568 (64 filters) -> pool 284 -> 282 -> 280 (128) -> pool 140 -> 138 -> 136 (256) -> pool 68 -> 66 -> 64 (512). **Spatial size halves, number of filters doubles** at each stage (64,128,256,512): more channels capture higher-level patterns. Encoder = feature extractor, shrinks image keeping important info.

**Bottleneck:** pool -> 32 -> two 3x3 convs with 1024 filters -> 30 -> 28. Bridge between encoder and decoder; most compressed, abstract representation.

**Decoder (expanding path)** - repeated blocks: 2x2 **up-convolution (transposed conv)** doubling spatial size and halving channels, **concatenate skip connection (copy and crop)** from encoder at the same level, then two 3x3 conv + ReLU. Sizes: 28 -> 56 -> 54 -> 52 (512) -> 104 -> 102 -> 100 (256) -> 200 -> 198 -> 196 (128) -> 392 -> 390 -> 388 (64). Final **1x1 convolution** maps 64 channels to number of classes (2 in paper) = segmentation map (388x388, smaller than input).

**Skip connections:** pass high-resolution encoder features to decoder to recover fine spatial details lost during pooling; concatenated (not added) along channel axis -> precise localisation.

**Crop:** unpadded ("valid") convolutions shed border pixels each layer, so encoder maps are larger than decoder maps; encoder features are centre-cropped to match before concatenation. (Modern implementations use "same" padding and skip cropping.)

### Role summary
| Block | Role |
|---|---|
| Encoder | Context, abstract features, downsample |
| Bottleneck | Most compressed representation |
| Decoder | Upsample, reconstruct pixel-level mask |
| Skip connections | Restore fine detail/localisation |

### Pros / cons
- Pros: precise localisation, works with few images, end-to-end, fast, symmetric/simple, widely adopted (diffusion models use U-Nets too).
- Cons: memory-heavy at full resolution, loses some global context, plain version treats all skip features equally (motivates attention gates), boundary artifacts with valid padding.

**Interview Q&A**
1. *Semantic vs instance segmentation?* Semantic labels pixels by class; instance also separates object identities.
2. *Why is it U-shaped?* Contracting encoder, bottleneck, expanding decoder with symmetric levels.
3. *Why skip connections?* Recover spatial detail lost by pooling; combine "what" with "where".
4. *Why do filters double while resolution halves?* Keep representational capacity as spatial info is compressed.
5. *Why crop?* Valid convolutions shrink maps; crop aligns encoder and decoder feature sizes.
6. *Up-convolution vs interpolation?* Transposed conv learns the upsampling; interpolation is fixed.
7. *Final layer?* 1x1 conv (+ softmax/sigmoid) to class channels.
8. *Why was U-Net good for medical data?* Few labeled images, needs pixel-accurate boundaries, data augmentation friendly.

**Quick revision points**
- Encoder (conv+pool, filters x2) -> bottleneck (1024) -> decoder (up-conv, concat skip, conv) -> 1x1 conv.
- Mask same size as image; binary vs multi-class.
- Skip = concat; copy and crop in original paper.

---

## Lec 28 — U-Net with Attention and Evaluation Metrics for Segmentation

### Attention U-Net (Oktay et al., 2018, "Learning where to look for the pancreas")
- U-Net + **attention gates (AGs)** on the skip connections. Model learns to **suppress irrelevant regions** and highlight salient structures of varying shape/size without extra localisation modules.
- Paper figure: for pancreas segmentation, plain U-Net leaves mismatches vs ground truth (wrongly shaped regions); Attention U-Net output matches ground truth more precisely.
- Rest of network is standard: encoder (two 3x3 conv+ReLU, then max-pool, repeated; spatial dims halve), bottleneck, decoder (upsampling, two convs), final conv with number of classes channels. Medical volumes are 3-D (H x W x D), so the paper uses 3-D convolutions.
- **Difference:** instead of concatenating the encoder feature map directly to the decoder, it first passes through an attention gate which weights each spatial location.

### Attention gate mechanism
Inputs:
- **x^l**: encoder feature map from skip connection - **high resolution**, rich fine detail (e.g. 128x128x128 at that level).
- **g (gating signal)**: from the coarser deeper decoder level - **low resolution but semantically strong context** (e.g. 64x64x64).

Steps:
1. Apply **1x1 convolution with learnable weights W_x** to x (stride 2 to match size) and **1x1 conv W_g** to g, bringing both to same spatial size and channel count.
2. **Element-wise addition** of the two.
3. **ReLU.**
4. **1x1 conv with 1 filter** -> single-channel map (psi).
5. **Sigmoid** -> **attention coefficients alpha in [0,1]** per spatial location (0 = ignore, 1 = fully pass).
6. **Resampler** (upsample/trilinear) alpha back to the original encoder-feature resolution.
7. **Element-wise multiplication**: x_hat = alpha * x; this attended map is concatenated with the upsampled decoder features.
Formula: alpha = sigmoid( psi^T * ReLU(W_x x + W_g g + b_g) + b_psi ) (additive attention).
- Why 1x1 convs: bring different resolutions/channels into a common space so addition is possible; also learnable linear projections.
- Why sigmoid not softmax: gives independent per-pixel weights allowing multiple structures to be attended; non-exclusive.
- Gating signal supplies "where to look" (context); encoder features supply "fine detail".

### Pros / cons of Attention U-Net
- Pros: better precision on small/variable organs, less need for explicit organ localisation/cropping, cheap overhead, interpretable attention maps, suppresses background noise.
- Cons: more parameters/compute than U-Net, harder to train, benefit smaller when targets are large and easy.

### Evaluation metrics for segmentation
Let P = predicted mask, G = ground truth mask. In pixel terms: TP = predicted object & truly object; FP = predicted object but actually background; FN = predicted background but actually object; TN = correct background. (Object detection analogue: box on person = TP; box elsewhere = FP; background called person ... etc.)

| Metric | Formula | Notes |
|---|---|---|
| **IoU / Jaccard** | |P ∩ G| / |P ∪ G| = TP / (TP + FP + FN) | Range 0-1, higher better. For semantic segmentation compute per class then average -> **mean IoU (mIoU)** |
| **Dice (F1)** | 2|P ∩ G| / (|P| + |G|) = 2TP / (2TP + FP + FN) | Used in medical imaging, good for small/thin structures; overlap counted twice in numerator |
| **Pixel accuracy** | (TP + TN) / (TP + TN + FP + FN) | Misleading under class imbalance (large background) |
| **Precision** | TP / (TP + FP) | Of predicted positive pixels how many were right. Example: 100 predicted, 80 correct -> 0.8 |
| **Recall** | TP / (TP + FN) | Of true object pixels, how many found. 80 found, 40 missed -> 80/120 = 0.67 |

Relationship: Dice = 2*IoU/(1+IoU); Dice >= IoU always; both are monotonic. Dice is also the F1 score on pixels.

### Pitfalls
- Reporting only pixel accuracy on imbalanced masks (predict all background -> high accuracy).
- Averaging IoU incorrectly (per class first, then mean).
- Dice/IoU undefined (0/0) with empty masks -> add smoothing epsilon.
- Use Dice or Jaccard-based losses for imbalance (plus BCE).

**Interview Q&A**
1. *What does an attention gate do?* Produces per-pixel coefficients in [0,1] that scale encoder skip features so irrelevant regions are suppressed.
2. *Why two inputs to the gate?* Encoder feature (fine detail) and gating signal from decoder (coarse context of where target is).
3. *Why sigmoid in the gate?* Bounded 0-1 weights, non-exclusive per pixel.
4. *IoU vs Dice?* Dice = 2TP/(2TP+FP+FN), IoU = TP/(TP+FP+FN); Dice always larger and less harsh; both in [0,1].
5. *Why not pixel accuracy?* Class imbalance (background dominates).
6. *How do you compute mIoU?* IoU per class then average.
7. *Precision vs recall in medical segmentation?* High recall avoids missing lesion; high precision avoids false alarms; trade-off depends on clinical cost.
8. *Convert Dice to IoU?* IoU = Dice/(2-Dice).

**Quick revision points**
- Attention U-Net = U-Net + AG on each skip (W_x x + W_g g -> ReLU -> 1x1 -> sigmoid -> resample -> multiply).
- IoU = TP/(TP+FP+FN); Dice = 2TP/(2TP+FP+FN); Recall = TP/(TP+FN); Precision = TP/(TP+FP).
- Dice favoured for small/thin structures.

---

## Lec 29 — Object Detection

### Task definitions
- **Classification**: one label per image. **Localization**: also predict one bounding box (x, y, w, h) - (x,y) = centre, w, h = size. **Object detection = classification + localization for multiple objects.**
- Localization = **regression** problem: network outputs 4 numbers, ground truth = true box, loss = L2 (Euclidean/squared error) between predicted and true coordinates.
- **Joint architecture:** shared CNN backbone -> feature map -> **classification head** (FC + softmax, softmax/cross-entropy loss) and **regression head** (FC, L2 loss). For K objects/classes the regression head outputs K x 4 numbers and classification head K scores.
- **Why not sliding window with a classification CNN?** Must classify at thousands of positions/scales -> computationally prohibitive.

### Selective Search (Uijlings et al., 2013)
- Class-agnostic **region proposal** algorithm.
1. Over-segment image into many small super-pixels (initial regions).
2. Greedily and repeatedly **merge similar neighbouring regions** using similarity of colour, texture, size, shape compatibility.
3. Draw bounding box around each merged region at every iteration -> **region proposals** (~2000 per image) at multiple scales.
- Goal: every true object overlaps well with at least one proposal. Many proposals are false positives (part of an object).

### R-CNN (Girshick et al., 2014: Regions with CNN features)
Pipeline:
1. Selective search -> ~2000 proposals.
2. **Warp** each crop to fixed size (227x227 for AlexNet).
3. Pass **each** warped region through a CNN (AlexNet pre-trained on ImageNet, fine-tuned on PASCAL VOC 2007, 20 classes) -> 4096-d feature vector.
4. **Class-specific linear SVMs** (one per class, one-vs-rest; highest positive score wins; all negative -> background).
5. **Bounding box regressor** predicts offsets (dx, dy, dw, dh) to refine a loose proposal (too shifted, too wide, cutting object).
6. **Non-Maximum Suppression (NMS)**: per class, keep highest-scoring box and remove others overlapping by IoU above a threshold -> one box per object.
- **Drawbacks:** very slow (~50 s per image at test), 2000 CNN forward passes per image, multi-stage pipeline (CNN fine-tune, then SVMs trained separately, then box regressors separately, "post-hoc"), large disk storage of features, selective search not learned.

### Fast R-CNN (Girshick, 2015)
- Run the CNN **once on the whole image** to get a shared feature map; **project** region proposals onto this map.
- **RoI pooling**: converts any h x w region on the feature map to fixed H x W (e.g. 7x7) via max pooling, so FC layers can be used (single-level spatial pyramid pooling).
- Then FC layers -> **softmax classifier** + **bounding box regressor**, trained jointly (multi-task loss: classification + smooth L1 box regression). SVMs removed.
- Test time ~2 s per image; mAP ~66.9 (PASCAL); bottleneck: still uses selective search.

### Faster R-CNN (Ren et al., 2015)
- Replaces selective search with a learned **Region Proposal Network (RPN)** that **shares the conv features** with the detector (proposals ~10 ms on GPU, nearly cost-free).
- **RPN:** small network slides over the final conv feature map; at each location predicts for each of k **anchor boxes**: **objectness score** (2k scores: object vs background) and **box regression offsets** (4k coordinates).
- **Anchors** = predefined reference boxes at multiple scales and aspect ratios per location. Typical: 3 scales (128, 256, 512 px) x 3 aspect ratios (1:1, 1:2, 2:1) = **9 anchors per location**. Handles objects of varied size (alternatives: image pyramids, filter pyramids). Anchors are "pyramids of reference boxes".
- Proposals -> RoI pooling -> Fast R-CNN detection head (class + refined box).
- **Four losses:** RPN objectness (fg/bg), RPN box regression, detector classification, detector box regression. Trained end-to-end (alternating or joint).
- Backbone: VGG16 / ResNet.

### Comparison
| | R-CNN | Fast R-CNN | Faster R-CNN |
|---|---|---|---|
| Proposals | Selective search | Selective search | RPN (learned) |
| CNN passes | ~2000 per image | 1 per image | 1 per image |
| Classifier | SVMs | Softmax | Softmax |
| Box regression | Separate | Joint | Joint (RPN + head) |
| Training | Multi-stage | Single-stage (given proposals) | End-to-end |
| Test time/img | ~50 s | ~2 s | ~0.2 s (the lecture states ~0.2 s) |
| mAP (VOC) | ~66 | ~66.9 | ~73.2 |

All three are **two-stage detectors** (propose then classify), accurate but slower than one-stage (YOLO, SSD).

**Pitfalls:** forgetting NMS; confusing anchors with proposals; RoI pooling quantisation misalignment (fixed later by RoI Align in Mask R-CNN).

**Interview Q&A**
1. *Why is object detection harder than classification?* Unknown number, locations, scales of objects.
2. *Why treat localization as regression?* Output continuous box coordinates; L2/smooth L1 loss to ground truth.
3. *What are region proposals?* Candidate boxes likely to contain an object, class-agnostic.
4. *Why R-CNN is slow?* ~2000 independent CNN passes plus multi-stage training.
5. *What does RoI pooling do?* Maps variable-size regions of a shared feature map to a fixed-size feature for FC layers.
6. *What is an RPN and an anchor?* RPN is a small conv net predicting objectness and box deltas for k reference anchor boxes at every feature-map location.
7. *What is NMS?* Remove duplicate boxes: keep highest-scoring, discard others with IoU above threshold.
8. *Main speed-up sources?* Shared convolution (Fast), learned proposals sharing features (Faster).

**Quick revision points**
- Detection = classification + box regression (4 numbers x, y, w, h).
- Selective search ~2000 proposals; R-CNN -> Fast (shared conv + RoI pool) -> Faster (RPN + anchors, 9 per location, 4 losses).
- Speed: 50 s -> 2 s -> 0.2 s; mAP 66 -> 66.9 -> 73.2.

---

## Lec 30 — YOLO v1 for Object Detection

### Core idea
**You Only Look Once** (Redmon et al., 2015/16): a **single, unified, end-to-end CNN** that predicts bounding boxes and class probabilities **directly from the full image in one forward pass**. Detection reframed as a **regression problem**. One-stage, real-time, sees whole image context (fewer background false positives than R-CNN).

### How it works
1. **Grid:** divide image into S x S grid (S=7 in v1). A cell is responsible for detecting an object whose **centre** falls inside it.
2. **Each cell predicts B bounding boxes** (B=2 in v1), each with (x, y, w, h) + confidence. x,y = centre relative to the cell; w,h relative to whole image.
3. **Confidence score** = P(object) * IoU(pred, truth) - how sure that a box contains an object and how well it fits.
4. **Class probabilities** per cell, **conditional**: P(class_i | object). Only **one set of C class probabilities per cell** regardless of B.
5. At test time: **class-specific confidence** = P(class_i | object) * P(object) * IoU = P(class_i) * IoU.
6. **Non-max suppression** removes duplicate boxes -> final one box per object.
- Output tensor: S x S x (B*5 + C) = 7 x 7 x 30 for PASCAL VOC (C=20).

### Architecture
- **24 convolutional layers + 2 fully connected layers** (inspired by GoogLeNet; 1x1 reduction layers then 3x3). Early convs extract features; FC layers predict probabilities and coordinates. Input 448x448.

### Loss function (sum-squared error, three parts)
1. **Localisation loss:** lambda_coord * SUM over cells i, boxes j of 1_ij^obj [ (x_i - x_hat_i)^2 + (y_i - y_hat_i)^2 ] + lambda_coord * SUM 1_ij^obj [ (sqrt(w_i) - sqrt(w_hat_i))^2 + (sqrt(h_i) - sqrt(h_hat_i))^2 ]
2. **Confidence loss:** SUM 1_ij^obj (C_i - C_hat_i)^2 + lambda_noobj * SUM 1_ij^noobj (C_i - C_hat_i)^2
3. **Classification loss:** SUM over cells with object 1_i^obj SUM over classes (p_i(c) - p_hat_i(c))^2

- 1^obj = 1 only for the box "responsible" (highest IoU) in a cell containing an object; 1^noobj for boxes without object.
- **lambda_coord = 5** (up-weight localisation); **lambda_noobj = 0.5** (down-weight many empty background boxes, which would otherwise overwhelm gradients and push confidences to zero).
- **Why square roots of w and h?** Plain squared error penalises same absolute error equally for big and small boxes. True 200 vs predicted 190 (5% error) and 20 vs 10 (50% error) both give 100; with square roots the 20-vs-10 error becomes (sqrt20 - sqrt10)^2 ~ 1.8 while the 200-vs-190 error becomes ~ 0.26, so the small-box error is penalised much more. So **relative error matters more than absolute error**.

### Strengths / limitations
- Pros: very fast (real-time ~45 fps), global context, generalises well, simple end-to-end training.
- Cons (v1): at most B boxes and one class per cell -> poor on **small objects in groups (flocks of birds)**; coarse 7x7 grid; localisation errors vs Faster R-CNN; struggles with unusual aspect ratios; loss treats errors in large and small boxes similarly (partly mitigated by sqrt).
- Later versions: v2 (anchors, batch norm, 2016/2017), v3 (multi-scale, 2018), v4/v5 (2020), YOLOX/R (2021), v6/v7 (2022), v8/NAS (2023), v9/v10/v11 (2024), v12 (2025) - steadily better accuracy/speed.

### YOLO vs Faster R-CNN
| | YOLO v1 | Faster R-CNN |
|---|---|---|
| Stage | One | Two (RPN + head) |
| Speed | Real-time | Slower |
| Accuracy | Lower localisation, esp. small objects | Higher |
| Background errors | Fewer (global context) | More |

**Interview Q&A**
1. *Why "you only look once"?* Single forward pass predicts all boxes and classes.
2. *Output shape of YOLOv1?* S x S x (5B + C) = 7x7x30.
3. *How is confidence defined?* P(object) x IoU(pred, truth).
4. *Why lambda_noobj=0.5 and lambda_coord=5?* Balance class imbalance of empty cells vs importance of precise coordinates.
5. *Why sqrt of width/height in loss?* Make loss sensitive to relative error across box sizes.
6. *Role of NMS?* Keep highest-confidence box per object, drop overlapping duplicates (IoU above threshold) at inference.
7. *Limitations of v1?* Few boxes per cell, small grouped objects, coarse grid.
8. *Why is YOLO treated as regression?* Boxes/class probabilities regressed directly from pixels by a single network.

**Quick revision points**
- 7x7 grid, B=2, C=20 -> 7x7x30; 24 conv + 2 FC.
- Loss = localisation (lambda 5, sqrt w/h) + confidence (lambda_noobj 0.5) + class.
- Confidence = P(obj) * IoU; class-specific score = P(class|obj) * confidence; then NMS.

---

## Lec 31 — Hands-on Implementation of U-Net (concepts only)

**Task:** Segment the **leaf** region of medicinal plant images (Med-plant dataset: five species, e.g. aloe vera, basil/tulsi; prepared via an academic collaboration) using U-Net in TensorFlow/Keras. Every image has a matching **binary mask** (1 = leaf/ROI, 0 = background). Dataset: **216 training / 52 test** image-mask pairs.

### Workflow
1. **Data organisation:** separate train/test directories; images and masks sorted in the same (alphabetical) order; check that **every image has exactly one mask** (error if none). Mismatched pairing is a classic bug.
2. **Pre-processing / generators:** images loaded as **grayscale, resized to 128x128 (x1 channel)**, **rescaled by 1/255 to [0,1]**; masks also normalised to binary. A custom generator yields **batches of (image, mask)** pairs (batch size 4), looping back to the start when it reaches the end. Augmentation via ImageDataGenerator-style utilities.
3. **Model (symmetric encoder-decoder):**
   - Encoder: repeated blocks of two 3x3 conv (ReLU, "same" padding) then 2x2 max-pool; filters grow **64 -> 128 -> 256 -> 512 -> 1024** (low-level to high-level features). Max-pooling used since the strongest activation (edges/object evidence) matters for segmentation.
   - Decoder: **transposed convolutions** (2x2, stride 2) to upsample, **concatenate with matching encoder feature maps (skip connections)**, two 3x3 convs; filters shrink **512 -> 256 -> 128 -> 64**.
   - Output: **1x1 conv with 1 filter + sigmoid** -> probability per pixel; threshold **0.5** -> foreground (>= 0.5) vs background.
4. **Compile:** Adam optimiser, learning rate 1e-4, loss = **binary cross-entropy**, metrics = **Dice coefficient** and **Jaccard index (IoU)**.
5. **Train:** ~200 steps per epoch, 50 validation steps, ~20 epochs. Dice rose from ~0.38 to ~0.97 and Jaccard from ~0.23 to ~0.95 (training curves improving together with validation).
6. **Evaluate / visualise:** predict on test images, threshold at 0.5, plot **[test image | true mask | predicted mask]** side by side. Differences remain mostly at corners/edges (e.g. triangular vs rectangular corner shapes), explaining Dice/IoU below 1.

### Metrics as implemented
- Dice = 2*|A ∩ B| / (|A| + |B|) on flattened masks; Jaccard = |A ∩ B| / (|A| + |B| - |A ∩ B|). Both include a **smooth constant ~1e-6** to avoid division by zero. Both in [0,1]; 1 = perfect overlap.
- Sigmoid: 1/(1+e^-x) squashes to (0,1); threshold 0.5 gives binary class. Used for binary segmentation (softmax for multi-class).

### Parameter counting (conv layer)
params = (k_h x k_w x C_in + 1) x C_out. First conv: (3x3x1 + 1) x 64 = 640. Second conv: (3x3x64 + 1) x 64 = 36,928. Pooling layers have no parameters.

### Design choices / lessons
- Grayscale (1 channel) for speed; RGB would use 3 channels.
- Padding "same" keeps sizes equal, avoiding cropping.
- 3x3 kernels see local neighbourhoods and preserve fine detail; ReLU passes only positive activations.
- Dice/Jaccard are preferred over accuracy for imbalanced masks; BCE is the training loss, Dice can also be used as a loss (1 - Dice).
- Always inspect predicted masks visually, not just metrics.

**Interview Q&A**
1. *Why sigmoid and binary cross-entropy for output?* Two classes (leaf vs background): per-pixel probability + log-loss.
2. *Why Dice/Jaccard instead of accuracy?* Foreground often small; accuracy dominated by background.
3. *Why smoothing term?* Avoid 0/0 on empty masks.
4. *Why concatenate skip connections?* Provide high-res detail to the decoder.
5. *How do you decide class from sigmoid?* Threshold at 0.5 (tunable).
6. *Why must mask size equal image size?* Pixel-wise loss and overlay.
7. *Conv param formula?* (kh*kw*Cin + 1)*Cout.
8. *Why train/test must be paired correctly?* Misaligned mask-image order silently ruins training.

**Quick revision points**
- 128x128x1 input, filters 64-1024, transposed conv decoder, 1x1 sigmoid output.
- Adam 1e-4, BCE, batch 4, ~20 epochs; Dice ~0.97, Jaccard ~0.95.
- Threshold 0.5; metrics = Dice and IoU.

---

## Lec 32 — Creating the YAML File for a Custom Dataset (YOLO)

**Purpose:** To train YOLO (Ultralytics) on a **custom object-detection dataset**, you must supply (a) images, (b) a **label file per image** with bounding boxes and class ids, and (c) a **dataset .yaml file** telling YOLO where data is and what classes exist. (The lecture says "YML"; it is YAML.)

### Dataset folder structure (example: tumour benign vs malignant)
- Root folder with `train` and `test` (or `train` and `val`) sub-folders; inside each, one sub-folder per class (benign, malignancy) holding images. As many images as possible (demo used 2 per class just for illustration).
- Typical Ultralytics layout alternatively separates `images/` and `labels/` folders with matching file names (the road-sign example had train/val with images and labels).

### Annotation with labelImg
1. Install labelImg (needs Python/Anaconda environment).
2. **Open Dir** to load the whole folder rather than single images.
3. **Create RectBox**: drag a tight box around each object of interest (don't include unnecessary background); give it a **class name** (benign / malignant). Multiple objects per image -> one box each.
4. **Select the YOLO label format** (not Pascal VOC XML) so the output is `.txt`.
5. **Save** each image (mandatory), then **Next Image**.
- **File name rule:** label file must have exactly the **same base name as its image** (image 48.jpg -> 48.txt). Never rename.
- Each .txt line: **class_id  x_center  y_center  width  height**, coordinates **normalised to [0,1]** relative to image size (lecture shows "four numbers + class index"). Class ids are numeric (0 = benign, 1 = malignant). labelImg also writes a `classes.txt` listing names in id order.
- Many other annotation tools exist (Roboflow, CVAT, LabelMe etc.).

### The data YAML - four essential fields
| Field | Meaning |
|---|---|
| `train` | Path to training data (images folder) |
| `val` (validation/test) | Path to validation/test data |
| `nc` | **Number of classes** (2 here; 21 in the road-sign dataset) |
| `names` | **List of class names**, same spelling and **same order as the ids used in annotation** (index 0 -> first name) |
- Paths: Google Colab -> upload dataset to Drive, mount, right-click folder -> **copy path** and paste; local -> absolute path on your machine.
- Create as plain text file in format `key: value`, names written as a list, then **Save As -> All files -> filename with .yaml extension**. Upload the yaml to Colab alongside the dataset.
- At training time you pass **only the yaml path** (not the folders) - YOLO reads train/val paths from it.

### Common mistakes (pitfalls)
- Wrong class order/spelling in `names` (labels mismatch silently).
- nc not equal to number of names.
- Renamed label files or images without matching labels.
- Saving in Pascal VOC XML instead of YOLO txt.
- Wrong or non-existent paths when moving between Colab and local.
- Unnormalised or out-of-range coordinates.

**Interview Q&A**
1. *What goes in a YOLO dataset yaml?* train path, val path, nc, names (list).
2. *What does a YOLO label line contain?* class id + normalised (x_center, y_center, width, height).
3. *Why normalised coordinates?* Independent of image resolution; resizing does not require relabeling.
4. *How are labels linked to images?* Same file name, different extension.
5. *How do class ids map to names?* By index order of the names list.
6. *Annotation tool?* labelImg (select YOLO format), also Roboflow/CVAT.
7. *Is yaml needed for COCO pre-trained inference?* No; only for training/fine-tuning on custom data.
8. *Train/val split why?* Monitor generalisation and avoid overfitting.

**Quick revision points**
- 4 yaml keys: train, val, nc, names.
- Label file name = image name; format: class x y w h (normalised).
- Same class order as annotation; same yaml reused in training.

---

## Lec 33 — Hands-on Implementation of YOLO (concepts only)

Last session of the object-detection/segmentation block. Three parts: (1) recall practical concepts, (2) object detection with a **pre-trained YOLOv8**, (3) training on a **custom dataset**. Run on Google Colab (mount Drive).

### Background facts
- YOLO: introduced 2015 (Redmon et al.), fully CNN-based; **YOLOv8** released Jan 2023 (Ultralytics), YOLO11 in 2024, YOLO12 in 2025 (latest mentioned). Originally detection only; now also **classification and segmentation (and pose)**.
- Library: **Ultralytics** (pip install, then import the YOLO class).

### Model naming (YOLOv8)
- **Size suffix:** n (nano), s (small), m (medium), l (large), x (extra large) - choose according to dataset size / compute: smaller = faster, lighter; larger = more accurate.
- **Task suffix:** `-cls` = classification, **no suffix = detection**, `-seg` = segmentation. E.g. yolov8m = medium detection; yolov8n-cls = nano classification.
- All these pre-trained checkpoints are trained on **COCO (80 object classes)** (person, bicycle, car, ... cat, dog ...). Weights are downloaded automatically on first call.

### Pre-trained inference workflow
1. Install library, import, load a pre-trained medium detection model; printing the model shows a big CNN (conv, batch-norm, etc.).
2. Load a test image (cat + dog, 415 x 612 x 3, read with OpenCV in BGR order).
3. Call predict -> returns a **list of Results objects** (one per image; length 1 here). A Results object contains: original image, **class-id -> name dictionary (COCO 80 classes: 0 person, 1 bicycle, ..., 15 cat, 16 dog)**, speed (pre-process, inference, post-process times in ms), and **boxes**.
4. **Boxes object** holds: class ids (15 cat, 16 dog), **confidence** (e.g. ~0.94 and ~0.91), and box coordinates in several formats: **xyxy** (top-left, bottom-right in pixels), xywh, and normalised versions (xyxyn, xywhn). Tensor of shape (num_detections x 6): 4 coordinates + confidence + class.
5. Convert tensors to plain lists/integers (pixel coordinates), then draw rectangles (colour/thickness chosen, e.g. green, 2 px) over the original image for each detection and display.
- Lesson: class-id -> name mapping is needed to interpret outputs; coordinates are decimals so cast to integers for drawing; BGR vs RGB display issue.

### Custom dataset training
- Real use cases (street scene: lights, pedestrians, cars, bikes, trees) need training on own data.
- Prepare images and YOLO-format labels, build the **data yaml** (Lec 32), **load a pre-trained YOLOv8 (fine-tuning / transfer learning)** and **train passing only the yaml path** with chosen **epochs** (also image size, batch size, optimiser/learning rate are typical hyper-parameters). Ultralytics reports numbers of train/val images found, loss curves and metrics (precision, recall, mAP) during training.
- After training, **prediction code is identical** to the pre-trained case: predict on a test image, read boxes/classes/confidences, draw.

### Design choices and lessons
- Start from pre-trained weights (COCO) - converges faster, needs less data.
- Pick model size by dataset/compute; nano for edge devices, x for accuracy.
- Evaluate with mAP (IoU thresholds), not just visual checks.
- Confidence threshold and NMS IoU threshold control false positives/duplicates.
- Same API for detection/classification/segmentation; only weights/task suffix change.

**Interview Q&A**
1. *What does the n/s/m/l/x suffix mean?* Model scale (nano to extra-large): depth/width trade-off between speed and accuracy.
2. *What does -cls / -seg mean?* Task variant: classification, segmentation; no suffix = detection.
3. *What dataset are the stock YOLO weights trained on?* COCO, 80 classes.
4. *Output format of boxes?* Class id, confidence, coordinates (xyxy pixels, xywh, normalised variants).
5. *How to train on custom data?* Annotate in YOLO format, write yaml (train, val, nc, names), fine-tune from pre-trained weights using yaml path and epochs.
6. *Why is YOLO suited for real-time?* One forward pass, no proposal stage.
7. *How to reduce duplicate boxes?* NMS (built in) and confidence thresholds.
8. *Which metrics evaluate detection?* Precision, recall, mAP@0.5 and mAP@0.5:0.95 built on IoU.

**Quick revision points**
- pip install ultralytics -> load yolov8 weights -> predict -> results[0].boxes.
- COCO class ids: 15 cat, 16 dog; 80 classes.
- Custom training = yaml + pre-trained weights + epochs; inference code unchanged.
- Sizes n/s/m/l/x; tasks det / -cls / -seg.

---

## Lec 34 — Introduction to Recurrent Neural Networks

### Why ANN/CNN fail on sequential data
- **Sequential data**: the output at a step depends on previous inputs and on their order. Examples: next-day temperature or sales, stock prices, next character or word (Google autocomplete), action recognition from video frames (one frame is ambiguous: punch vs handshake), speech-to-text, translation.
- **Feed-forward ANN / CNN limitations**
  1. Need **fixed-length input** (4 features for Iris; images resized to a fixed shape).
  2. Treat each sample **independently**. The prediction depends only on the current input, with no memory of the previous one.
  3. **Order of samples is irrelevant**. Shuffling rows changes nothing, so there is no temporal relationship.
- **Sequence learning problems** have three traits: order matters, the current input depends on previous inputs, and the length is variable ("deep", "learning", "is" have different lengths).

### Design requirements for a sequence model
1. Handle **dependencies** between inputs.
2. Handle **variable-length** inputs.
3. At every time step the **same function (same weights and biases)** must be executed. This is **parameter sharing across time**.
   - Different weights per step would mean a length-4 training sequence learns only 4 sets of weights, and a length-5 test sequence breaks the model. Shared weights allow any length (100, 1000).

### Building the RNN (derivation as taught)
- Data prep for time series: min-max normalize, then build (X, Y) pairs where Y is the next value (X = Mon, Y = Tue; X = Tue, Y = Wed, ...).
- One step: h_t = tanh(Wx·x_t + Wh·h_{t-1} + bx), and y_t = f(Wy·h_t + by).
  - h_0 = 0, so step 1 has no recurrent contribution.
  - f is the output activation: **linear for regression, sigmoid for binary classification, softmax for multiclass**.
- **Why not connect x_1 directly to h_3?** Every extra connection brings a new weight, which breaks the "same function at every step" rule. Past information must flow only through the **recurrent connection** h_{t-1} → h_t, which has a single shared weight Wh. h_3 sees x_2 via h_2, and x_1 via h_2 ← h_1.
- **Compact (rolled) form**: a single hidden unit with a self-loop (the recurrent connection). Unrolling it in time gives the chain of identical cells.
- **Three weight matrices**: input weight (Wx or U), recurrent weight (Wh or W), output weight (Wy or V), plus biases.

### Types of RNN (by input/output arrangement)
| Type | Pattern | Examples |
|---|---|---|
| One-to-one | 1 in, 1 out | Plain prediction (temp at t gives t+1), image to label. Basic building block |
| One-to-many (generative mode) | 1 in, sequence out | Image captioning, story generation from one word, music generation |
| Many-to-one | sequence in, 1 out | Sentiment analysis, action recognition (Surya Namaskar), sequence classification |
| Many-to-many | sequence in, sequence out | Machine translation, video frame captioning, POS tagging, NER |

- **One-to-many tweak**: the previous *output* y_{t-1} is fed back as the input at the next step (with its own weight). The goal is continuity of the generated output, not memory of the input.
- Many-to-many has two flavours: **aligned** (POS tagging, same length) and **unaligned** (translation, which needs an encoder-decoder; see Lec 41).

### Pros / cons of vanilla RNN
- Pros: variable-length input, shared parameters (so the model size does not grow with sequence length), models temporal dependency, simple.
- Cons: sequential processing (cannot parallelize across time), vanishing/exploding gradients, poor long-term memory (Lec 36-37).

### Common pitfalls
- Saying RNNs have a different weight for every step. They share weights across time.
- Forgetting h_0 = 0 initialization.
- Confusing the activation inside the RNN (tanh) with the output activation (task dependent).

**Interview Q&A**
1. *Why can't a feed-forward network handle sequences?* Fixed-size input, no memory, samples are treated independently, and order is ignored.
2. *What is parameter sharing in an RNN and why is it needed?* The same Wx, Wh, Wy are reused at every step. It handles variable length, generalizes across positions, and keeps the parameter count independent of sequence length.
3. *Write the RNN equations.* h_t = tanh(Wx x_t + Wh h_{t-1} + b); y_t = f(Wy h_t + c).
4. *Why tanh in the hidden layer?* It is zero-centered, bounded in (-1, 1), and keeps the recurrent state from blowing up.
5. *Explain the types of RNN with examples.* One-to-one, one-to-many (captioning), many-to-one (sentiment), many-to-many (translation, POS tagging).
6. *Why not link every earlier input directly to the current step?* It would add new weights and break shared-function consistency. The recurrent chain carries the history instead.
7. *How does an RNN get "memory"?* The hidden state h_{t-1} is fed back into the next step, so it summarizes everything seen so far.
8. *Output activation for regression vs classification?* Linear for regression, sigmoid/softmax for classification.

**Quick revision points**
- Sequence = order + dependency + variable length.
- Same weights at every time step: this is the key RNN idea.
- Memory flows only via h_{t-1} → h_t (recurrent connection).
- Three weight sets: input, recurrent, output. Hidden activation is tanh.
- Four configurations: 1:1, 1:N, N:1, N:N.

---

## Lec 35 — Numerical Example for RNN

### Problem set-up
- A shop owner has sales for two weeks (Mon-Fri) and wants to predict the next day's sale. Raw values range from 6 to 12.
- **Step 1, min-max normalization**: x' = (x - min) / (max - min). With min = 6 and max = 12: 9 → 0.5, 7 → 0.17, 6 → 0.0, 11 → 0.83 and so on.
- **Step 2, build supervised pairs** by shifting by one step: X = [0.5, 0.17, 0.0, 0.67, ...], Y = [0.17, 0.0, 0.67, 0.33, ...] (next value).
- **Model type**: each step is one-to-one, but the whole network is effectively **many-to-one** (the interest is in the final prediction). Here a prediction is made at every step and compared with the ground truth.
- **Min-max vs standardization**: min-max maps to [0, 1]; z-score gives mean 0, std 1.

### Given parameters (single-unit RNN)
- Input weight Wx = -1.0, recurrent weight Wh = 1.0, hidden bias bx = 0.5.
- Output weight Wy = 1.10, output bias by = -0.11.
- Hidden activation tanh, output activation **linear** (regression), loss **MSE**.

### Forward computation recipe (per step t)
1. a_t = x_t·Wx + h_{t-1}·Wh + bx (summation / pre-activation; h_0 = 0).
2. h_t = tanh(a_t) = (e^a - e^-a) / (e^a + e^-a).
3. z_t = h_t·Wy + by, and ŷ_t = f(z_t) = z_t (linear).

### Worked steps (the key ones)
| t | x_t | a_t | h_t | ŷ_t | y (truth) |
|---|---|---|---|---|---|
| 1 | 0.5 | -0.5 + 0 + 0.5 = 0 | tanh(0) = 0 | -0.11 | 0.17 |
| 2 | 0.17 | -0.17 + 0 + 0.5 = 0.33 | tanh(0.33) ≈ 0.32 | ≈ 0.24 | 0.0 |
| 3 | 0.0 | 0 + 0.32 + 0.5 ≈ 0.82 | ≈ 0.67 | ≈ 0.63 | 0.67 |
| 4 | 0.67 | -0.67 + 0.67 + 0.5 ≈ 0.50 | ≈ 0.47 | ≈ 0.42 | 0.33 |
| 5 | 0.33 | ≈ 0.64 | ≈ 0.56 | ≈ 0.51 | 0.17 |
- The transcript quotes h_2 as 0.1385. The correct tanh(0.33) is about 0.32, which is consistent with the ŷ_2 ≈ 0.24 the lecturer quoted.
- Steps 6-9 continue identically, reusing the same weights. Predicted values then included about 0.67, 0.29 and 0.65.

### Loss and training
- MSE = (1/N) Σ (y_t - ŷ_t)². With N = 9 the lecture got **≈ 0.058**.
- Then back-propagate (through time) using an optimizer such as Adam. This updates **Wx, Wh, Wy, bx, by**, and after many epochs the error becomes small and the optimized shared weights are obtained. Inference with the learned weights gives predictions close to reality.

### Intuition
- h_t is a running summary: h_2 depends on x_2 and also on x_1 via h_1. You can see the influence of the previous input in a_2 = x_2·Wx + h_1·Wh + bx.
- At t = 1 the recurrent term vanishes because h_0 = 0. From t = 2 onward, the past matters.

### Pitfalls
- Using different weights per time step (wrong; weights are shared).
- Forgetting to normalize, which makes tanh saturate when inputs are large.
- Mixing up the pre-activation (a) with the activation (h).
- Using the wrong activation at the output (linear for regression).
- Using the 1/2 factor in MSE inconsistently; the lecture used plain 1/N.

**Interview Q&A**
1. *Why normalize time-series data before an RNN?* It keeps inputs in a small range, avoids tanh saturation, and gives stable and faster convergence.
2. *How do you structure a series for supervised learning?* Shift the series: X_t is the current value, Y_t is the next value (or use a sliding window).
3. *What is h_0?* Usually a zero vector (the initial hidden state), so the first step has no recurrent contribution.
4. *Which loss and output activation for forecasting a number?* MSE with a linear output.
5. *Which parameters get learned?* Wx, Wh, Wy and the biases, shared across all time steps.
6. *Compute the first step if x = 0.5, Wx = -1, bx = 0.5.* a = 0 and h = tanh(0) = 0.
7. *Where does the influence of earlier inputs enter in the forward pass?* Through the term h_{t-1}·Wh in a_t.
8. *Why is this effectively many-to-one?* We care mainly about the next-value prediction from the whole history, even though an output is produced at every step.

**Quick revision points**
- Pipeline: normalize → shift into (X, Y) → forward pass → MSE → BPTT → update shared weights.
- a_t = x_t·Wx + h_{t-1}·Wh + b; h_t = tanh(a_t); ŷ_t = linear(h_t·Wy + b).
- h_0 = 0; the same Wx, Wh, Wy are used in every step.
- The worked example gave MSE ≈ 0.058 on 9 samples.

---

## Lec 36 — Vanishing and Exploding Gradients in Neural Networks

### Prerequisite: derivative of sigmoid
- σ(x) = 1/(1 + e^-x), and **σ'(x) = σ(x)(1 - σ(x))**.
- Derivation: d/dx (1+e^-x)^-1 = e^-x / (1+e^-x)² = [1/(1+e^-x)]·[e^-x/(1+e^-x)], and 1 - σ = e^-x/(1+e^-x).
- **Range: σ'(x) ∈ (0, 0.25]**, with a maximum of 0.25 at x = 0. This is the key fact behind vanishing gradients.
- Sigmoid squashes to (0, 1). At or above 0.5 it gives class 1, below 0.5 class 0 (binary classification).
- tanh' = 1 - tanh², with range (0, 1].

### Why training can fail
- Training quality depends on how well parameters (ANN weights/biases, CNN kernels, RNN Wx/Wh/Wy) are updated by back-prop and gradient descent: **w_new = w_old - η·∂L/∂w**.
- If updates are too tiny, too slow, or unstable, the model never learns a good mapping. The cause is **model design** (depth and hidden activation choice), not the data.

### Numerical demonstration (2 inputs → H1 → H2 → output, all sigmoid, BCE loss)
- Forward: z3 = x1w1 + x2w2 + b3, y3 = σ(z3); z4 = y3w3 + b4, y4 = σ(z4); z5 = y4w4 + b5, y5 = σ(z5) = 0.7577. Target y = 1.
- Loss: binary cross entropy. dL/dŷ = -(y/ŷ) + (1-y)/(1-ŷ).
- Chain rule:
  - dL/dw4 = dL/dy5 · [y5(1-y5)] · y4.
  - dL/dw3 = dL/dy5 · [y5(1-y5)] · w4 · [y4(1-y4)] · y3.
  - dL/dw1 = dL/dy5 · σ'(z5) · w4 · σ'(z4) · w3 · σ'(z3) · x1.
- Every factor σ' is ≤ 0.25, so the product shrinks **exponentially with depth**. In the example, with η = 0.01:
  - w4: 0.7 → ≈ 0.7 (almost no change).
  - w3: 0.2 → 0.2002.
  - w1, w2: changes only in the 4th-6th decimal place.
- **Vanishing gradient**: repeated multiplication of small numbers (< 1) makes early-layer gradients almost zero. Early layers learn very slowly (poor feature learning), convergence is very slow, and the problem worsens with depth.

### Mitigations for vanishing gradients
- **ReLU** = max(0, x), with derivative 1 for x > 0 and 0 for x ≤ 0. The same example with ReLU in the hidden layers moved w3 from 0.2 to ≈ 0.2009, a much larger update; over 50-100 epochs convergence is far faster. ReLU does **not eliminate** the problem but greatly reduces it. It was invented to replace sigmoid/tanh in hidden layers (sigmoid dominated until about the 1990s-2000s).
- **Dying ReLU**: if z ≤ 0 the gradient is 0, the weight never updates, and the neuron is "dead". Remedy: **Leaky ReLU** (small slope, e.g. 0.01x, for negatives).
- tanh has derivative up to 1, which is better than sigmoid but still saturates.

### Exploding gradients
- If initial weights are large, multiplying many large weights (and derivatives) gives huge gradients. The update w_new = w_old - η·(huge) overshoots (can go negative or huge), the loss oscillates or diverges (NaN), and training is unstable.

### Comparison
| | Vanishing | Exploding |
|---|---|---|
| Cause | Many factors < 1 (σ' ≤ 0.25, tanh', small weights) | Many factors > 1 (large weights) |
| Symptom | Early layers barely update, slow convergence | Loss oscillates/NaN, huge updates |
| Typical fix | ReLU/Leaky ReLU, residual connections, good init, LSTM/GRU | Gradient clipping, good init, lower LR |

### Common fixes (summary, taught fully in Lec 37)
- Weight initialization (He for ReLU, Xavier for sigmoid/tanh), activation choice, L2 regularization, batch norm, dropout, adaptive optimizers (RMSProp, Adam), tuned learning rate.

### Pitfalls
- Learning rate too small slows learning (not the same as vanishing gradients). Too large causes exploding-style divergence.
- Blaming the data. The problem is architecture and activation.

**Interview Q&A**
1. *What is the vanishing gradient problem?* Gradients become extremely small as they are back-propagated through many layers or time steps, so earlier layers barely learn.
2. *Why does sigmoid cause it?* σ' ≤ 0.25, and the product of many such factors decays exponentially.
3. *Prove σ' = σ(1-σ).* Differentiate (1+e^-x)^-1 to get e^-x/(1+e^-x)², then split into σ·(1-σ).
4. *How does ReLU help, and what is its drawback?* Its gradient is 1 for positive inputs, so there is no shrinkage. The drawback is dying neurons (fixed by Leaky ReLU or ELU).
5. *What is the exploding gradient problem and its remedy?* Huge gradients caused by large weights, giving unstable training. Use gradient clipping, proper initialization, and a smaller learning rate.
6. *Which initialization for ReLU vs tanh/sigmoid?* He for ReLU, Xavier/Glorot for tanh/sigmoid.
7. *Max value of the sigmoid derivative and where?* 0.25 at x = 0.
8. *Does ReLU completely solve vanishing gradients?* No, it reduces the effect substantially; residual connections, normalization and gated units also help.

**Quick revision points**
- σ' = σ(1-σ) ∈ (0, 0.25]; tanh' = 1 - tanh².
- Vanishing = a product of many factors < 1; exploding = a product of many factors > 1.
- ReLU: derivative 1 or 0; Leaky ReLU avoids dead neurons.
- It is a design problem (depth and activation), not a data problem.
- Update rule: w_new = w_old - η·∂L/∂w.

---

## Lec 37 — Backpropagation Through Time (BPTT)

### Notation
- Input weight U (Wx), recurrent weight W (Wh), output weight V (Wy).
- a_t = U·x_t + W·h_{t-1} + b (pre-activation), h_t = tanh(a_t), z_t = V·h_t + c, ŷ_t = f(z_t).
- Total loss L = Σ_t L_t. The lecture uses regression with a linear output and L_t = ½(y_t - ŷ_t)².
- **BPTT** is ordinary backprop on the **unrolled** network. Because weights are shared, gradients for each weight are **summed over all time steps**.

### Gradient for the output weight V (easy)
- Path: V → z_t → ŷ_t → L_t.
- ∂L_t/∂V = ∂L_t/∂ŷ_t · ∂ŷ_t/∂z_t · ∂z_t/∂V = (ŷ_t - y_t)·1·h_t (linear output, derivative 1).
- ∂L/∂V = Σ_t (ŷ_t - y_t)·h_t.
- Update: V_new = V_old - η·∂L/∂V. For a sigmoid output, replace the middle factor with ŷ(1-ŷ).

### Gradient for the recurrent weight W (tricky)
- Path: W → a_t → h_t → loss.
- ∂L/∂W = Σ_t [∂L/∂h_t] · [∂h_t/∂a_t] · [∂a_t/∂W] = Σ_t δ_t · (1 - h_t²) · h_{t-1}.
  - ∂a_t/∂W = h_{t-1}; the tanh derivative is 1 - h_t².
- **Key quantity δ_t = ∂L/∂h_t.** h_t influences the loss in two ways:
  1. **Going up**: through z_t → ŷ_t → L_t. This gives g_t = (ŷ_t - y_t)·V.
  2. **Going right**: through h_{t+1} (and all future losses). This gives δ_{t+1}·(1 - h_{t+1}²)·W.
  - **Recursion: δ_t = g_t + δ_{t+1}·(∂h_{t+1}/∂h_t)**, where ∂h_{t+1}/∂h_t = W·(1 - h_{t+1}²).
- At the last step T there is no future: **δ_T = g_T**.
- Worked for T = 3 (A_k denotes ∂h_k/∂h_{k-1}):
  - δ_3 = g_3.
  - δ_2 = g_2 + g_3·A_3.
  - δ_1 = g_1 + g_2·A_2 + g_3·A_3·A_2.
- General form: δ_t = Σ_{k=t}^{T} g_k · Π_{j=t+1}^{k} (∂h_j/∂h_{j-1}). In words, the gradient at h_t is the sum of contributions from the current loss and all future losses, each multiplied by a product of Jacobians. Each Jacobian is W·(1 - h²).

### Gradient for the input weight U
- Path: U → a_t → h_t → z_t → ŷ_t → L.
- ∂L/∂U = Σ_t δ_t · (1 - h_t²) · x_t.

### Why RNNs suffer vanishing and exploding gradients
- The long product Π ∂h_j/∂h_{j-1} contains:
  - (1 - h²) = tanh' ≤ 1 (usually well below 1). **Many small factors give vanishing gradients**, so long-range dependencies are not learned (the gradient from late losses to early inputs dies).
  - W (the recurrent weight), repeated many times. **If |W| > 1, gradients explode.** In general the behaviour is governed by the largest eigenvalue / spectral norm of W (below 1 vanishes, above 1 explodes).
- Longer sequences (50, 100 steps) mean more factors and a worse problem.
- Vanishing is tied to the **hidden activation** (so using ReLU in the hidden state helps, but tanh is standard in RNNs). Exploding is tied to **large weights**.

### Fixing exploding gradients
1. **Gradient clipping by norm** (the most important RNN fix). Steps:
   1. Compute the gradient norm, e.g. gradients (12, 16, 9): ‖g‖ = √(144 + 256 + 81) ≈ 21.93.
   2. Choose a threshold, e.g. 5.
   3. If ‖g‖ > threshold, scaling factor = threshold/‖g‖ = 5/21.93 ≈ 0.228.
   4. Multiply every gradient by that factor (g ← g·threshold/‖g‖) and then update the weights as usual.
   - The direction is preserved, only the magnitude is limited.
2. **Proper weight initialization**: He for ReLU, Xavier for tanh/sigmoid, **orthogonal** initialization for RNNs.
3. Suitable activation (ReLU/variants, but tanh is typical for vanilla RNN).
4. Regularization (L2, dropout, batch norm) and adaptive optimizers (RMSProp, Adam).
5. **Tuned learning rate**: too small gives slow convergence, too large overshoots and diverges.
- Vanishing fixes: gated architectures (**LSTM/GRU**, next lectures), ReLU, skip connections, good initialization.

### Pitfalls
- Forgetting that gradients are **summed across time** because of shared weights.
- Forgetting the two paths (up and right) for ∂L/∂h_t.
- Clip by norm vs clip by value: norm clipping preserves direction.
- Full BPTT cost and memory grow with sequence length; **truncated BPTT** limits the number of steps back-propagated (extra context).

**Interview Q&A**
1. *What is BPTT?* Backpropagation applied to the unrolled RNN. Shared-weight gradients are summed over all time steps and flow backwards through time via h_t.
2. *Why does ∂L/∂h_t have two terms?* h_t affects the current output loss (up) and the future hidden states and their losses (right).
3. *Why do RNNs have vanishing gradients?* The product of many Jacobians W·tanh' (each with norm < 1) shrinks exponentially.
4. *Why exploding?* If the recurrent weight or its spectral radius is above 1, the same product grows exponentially.
5. *Explain gradient clipping with numbers.* If ‖g‖ exceeds threshold τ, scale g by τ/‖g‖. Direction is kept and magnitude is limited.
6. *How do you handle vanishing gradients in sequence models?* LSTM/GRU gating with an additive cell state, ReLU or skip connections, good initialization, attention.
7. *What is truncated BPTT?* Back-propagating only K steps back, which reduces compute and memory but limits the learnable dependency length.
8. *Which weights get gradients in an RNN?* U (input), W (recurrent), V (output) and biases, all summed over time.

**Quick revision points**
- δ_t = g_t + δ_{t+1}·W(1 - h_{t+1}²); δ_T = g_T.
- ∂L/∂V = Σ(ŷ - y)h; ∂L/∂W = Σ δ(1 - h²)h_{t-1}; ∂L/∂U = Σ δ(1 - h²)x_t.
- Vanishing comes from tanh' and small W; exploding from large W.
- Gradient clipping: g ← g·τ/‖g‖ when ‖g‖ > τ.
- Also: orthogonal init, adaptive optimizers, a tuned learning rate.

---

## Lec 38 — Hands-on: RNN Model and Its Variants (concepts only)

### Task and data
- **Time-series forecasting** of Apple (AAPL) closing price for about 5 years (≈ 1,256 daily samples, 1 feature, downloaded via Yahoo Finance with split/dividend adjustment).
- Why RNN: traditional NNs assume independent samples and have no internal memory. RNNs have a hidden state that captures temporal dependencies.

### Workflow
1. **Load** the data and take only the closing price (the target).
2. **Scale with Min-Max** to [0, 1]: x' = (x - xmin)/(xmax - xmin). Reason: models are biased towards large numeric values, and scaling gives easier and faster convergence. Alternatives are z-score (if normally distributed) and decimal scaling.
3. **Sliding window to create sequences**: a window of 30 consecutive days is X and the next (31st) day is Y. So X[0] = samples 0-29 and Y[0] = sample 30, then X[1] = 1-30 and Y[1] = 31, and so on.
   - This converts a time series into a **supervised learning** format.
   - **RNN input shape is 3-D**: (samples, time steps/window, features) = (≈ 1226, 30, 1); Y is (samples, 1).
4. **Train/test split**: 80/20, **chronological, no shuffling** (shuffle = False). Random splitting would destroy temporal order and leak the future. Result: about 980 train / 246 test.
5. **Model**, compile and fit: optimizer Adam, loss MSE (a regression problem), 10 epochs, batch size 32, test set used as validation.
6. **Predict**, then **inverse-transform** predictions and actuals back to dollars, plot actual vs predicted and compare errors (MSE, RMSE, MAE, etc.).

### Architectural variants
| Variant | Idea | Key design choices | Params (50 units) |
|---|---|---|---|
| **Vanilla / Simple RNN** | One recurrent layer then Dense(1) | 50 units, return_sequences = False (only final output needed) | RNN: 1·50 + 50·50 + 50 = **2,600**; Dense: 50·1 + 1 = **51**; total 2,651 |
| **Deep / Stacked RNN** | RNN layers on top of each other, capturing multi-scale patterns (short and long term) | The first layer needs **return_sequences = True** to pass the full sequence to the next | 2,600 + 5,050 (50·50 + 50·50 + 50) + 51 = 7,701 |
| **Bidirectional RNN** | Process the sequence forward and backward and combine them, so the current value can use past and future context | Output is 2×units = 100; parameters double | 5,200 + dense (100·1 + 1 = 101) |
| **Stateful RNN** | The hidden state is carried across batches (not reset automatically); the user resets it manually | Fixed batch size in the input shape; **training length must be divisible by batch size** (trim 980 to 960); shuffle = False; fit one epoch at a time in a loop and reset states manually; useful when the sequence is longer than the batch/window or for long-term dependence | 2,600 + 51 |

- **RNN parameter formula**: (input_dim × units) + (units × units) + units (bias). Dense layer: inputs × outputs + outputs.

### Observations
- All variants reduced the loss rapidly in the first epoch or two, then stabilized.
- The **stateful RNN** showed the lowest and most stable loss in this demo (with some fluctuation around epoch 4-5), while stacked and bidirectional started with higher initial loss. Comparison is on a single run with the same hyperparameters, so treat it as indicative only.

### Lessons and pitfalls
- Always scale, always window, never shuffle time series, and **inverse-transform before reporting errors**.
- Fit the scaler on training data only in production (leakage risk; the demo scaled the whole series).
- return_sequences must be True for any layer that feeds another recurrent layer.
- Bidirectional models need the full sequence, so they are not for real-time next-step forecasting where future values are unavailable (here the future part is only within the input window).
- A larger batch than the window helps hidden-state flow between neurons was claimed in the lecture; in reality batch size is a training hyperparameter, not tied to the window.

**Interview Q&A**
1. *Why must the RNN input be 3-D?* (batch, time steps, features): the layer needs the time dimension to unroll over.
2. *Why not shuffle time-series data when splitting?* It breaks the temporal order and causes look-ahead leakage; use chronological splits.
3. *What does return_sequences do?* It returns the hidden state at every time step (needed for stacking). If False, only the last step's output is returned.
4. *How many parameters in SimpleRNN with 50 units and 1 input feature?* 1·50 + 50·50 + 50 = 2,600.
5. *When is a bidirectional RNN appropriate?* When the full sequence is available (NLP tagging, classification), not for causal forecasting of the unknown future.
6. *What is a stateful RNN and its constraint?* Hidden state persists across batches, giving manual control over resets. Batch size is fixed, data must not be shuffled, and the sample count must be divisible by batch size.
7. *Why min-max scale?* Stable gradients, faster convergence, no dominance of large values.
8. *Which loss and metric for stock-price regression?* MSE for training; RMSE, MAE and MAPE for reporting.

**Quick revision points**
- Window 30 gives the next day; shape (N, 30, 1); split 80/20 without shuffling.
- Adam + MSE, 10 epochs, batch 32.
- Simple 2,651 params; stacked 7,701; bidirectional doubles the recurrent part; stateful needs divisibility.
- Inverse-transform predictions to compare in real units.

---

## Lec 39 — Introduction to LSTM

### Motivation
- Long-term dependency example: "My grandparents live in **Germany**, and I visit them every summer, which is why I understand **German** quite well". The cue word and its target are far apart.
- Vanilla RNNs fail here because of **vanishing gradients**. LSTM (Hochreiter and Schmidhuber, **1997**, Neural Computation) fixes this with a **memory cell** and **gates**.

### RNN vs LSTM
| | RNN | LSTM |
|---|---|---|
| State | One hidden state h_t (short-term, "working memory") | Hidden state h_t (short-term) **and** cell state c_t (long-term memory) |
| Long-term dependency | Poor (vanishing gradient) | Good (additive cell update) |
| Complexity | Low | High (4 weight blocks) |

### The gates (learnable, flexible, sigmoid-valued 0-1: 0 = closed, 1 = open)
- Intuition from the sentence "Allowed students may attend and participate today": the word "allowed" only matters for outputs 4 and 6.
  - **Input gate** opens only for the information that should enter memory.
  - **Forget gate** keeps the information while it is needed and drops it afterwards.
  - **Output gate** opens only at the time steps that need the memory.

### Equations (concatenate [h_{t-1}, x_t])
- **Forget gate**: f_t = σ(W_f·[h_{t-1}, x_t] + b_f). Then f_t ⊙ c_{t-1} removes irrelevant memory.
- **Input gate**: i_t = σ(W_i·[h_{t-1}, x_t] + b_i).
- **Candidate cell**: c̃_t = tanh(W_c·[h_{t-1}, x_t] + b_c), the new information that could be added (values in -1 to 1).
- **Cell state update**: **c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t**.
- **Output gate**: o_t = σ(W_o·[h_{t-1}, x_t] + b_o).
- **Hidden state**: **h_t = o_t ⊙ tanh(c_t)**.
- (⊙ = element-wise product.) Outputs (c_t, h_t) go to the next time step. Each gate is itself a small neural network layer with its own weights and bias.

### How LSTM mitigates vanishing gradients
- c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t has an **additive** structure.
  - When f_t ≈ 1, the gradient flows back through the cell state almost unchanged (the "constant error carousel").
  - Even if f_t ≈ 0, the additive term i_t ⊙ c̃_t keeps c_t from vanishing entirely.
- RNN, by contrast, repeatedly multiplies by W and tanh', which causes the vanishing.
- (Note: LSTM mitigates vanishing gradients, but does not fully eliminate exploding gradients; clipping is still used.)

### Parameter count
- Four weight blocks (forget, input, candidate, output): params = 4 × [(input_dim × units) + (units × units) + units] (this appears in the hands-on, Lec 43).

### Bidirectional LSTM (Bi-LSTM)
- Two LSTMs: one reads left to right and the other right to left. At each step the forward and backward hidden states are **combined** (concatenated, summed, etc.). The model uses both past and future context.
- Example: "I can **book** a flight". Left-to-right reading alone is ambiguous about whether "book" is a noun or a verb; the right context ("a flight") settles it.
- Good for: POS tagging, NER, sentiment/classification, translation encoders. Not suitable for real-time/causal generation where the future is unavailable. Parameters and compute double.

### Stacked (Deep) LSTM
- Multiple LSTM layers; the hidden-state sequence of layer l is the input of layer l+1. **Each layer has independent weights** (no sharing across layers).
- Hierarchical features: lower layers learn syntax/grammar and word dependencies; upper layers learn semantic relations ("France" ↔ "French").
- Use when a single layer is insufficient for complex hierarchical patterns.

### Applications
- Language modelling, machine translation, speech recognition, time-series forecasting, text generation, handwriting recognition, anomaly detection.

### Pitfalls
- LSTM is not immune to very long dependencies (hundreds of steps); hence attention/transformers.
- Slow (sequential) and parameter heavy.
- Confusing c_t (long-term, internal) with h_t (exposed output, passed upward).

**Interview Q&A**
1. *What problem does LSTM solve?* The vanishing gradient problem and the resulting inability of RNNs to learn long-term dependencies.
2. *Name the gates and their roles.* Forget (what to erase from c), input (what new information to write), output (what to expose as h).
3. *Write the LSTM equations.* See the equations above: f, i, c̃, c_t = f·c_{t-1} + i·c̃, o, h = o·tanh(c).
4. *Why sigmoid for gates and tanh for the candidate?* Sigmoid gives a 0-1 soft switch; tanh gives a bounded, zero-centered candidate in (-1, 1).
5. *How does the cell state help gradients?* The additive update gives a near-identity gradient path when the forget gate is near 1.
6. *Difference between c_t and h_t?* c_t is long-term memory; h_t is the filtered short-term output.
7. *Why is a Bi-LSTM useful and when is it not?* It uses both contexts; it cannot be used when future inputs are unavailable (streaming prediction).
8. *Stacked LSTM: do layers share weights?* No, each layer has its own weights.

**Quick revision points**
- LSTM = RNN + cell state + 3 gates (f, i, o) + candidate.
- c_t = f⊙c_{t-1} + i⊙c̃; h_t = o⊙tanh(c_t).
- Additive update gives gradient stability; introduced in 1997.
- Bi-LSTM = forward + backward; stacked = layer outputs feed the next layer.
- Parameters = 4 × RNN parameters.

---

## Lec 40 — Gated Recurrent Unit (GRU)

### Motivation
- RNN: cannot capture long-term dependencies (vanishing gradients). LSTM fixes this but has three gates plus a cell state, so it is **computationally expensive**.
- **GRU** (Cho et al., **2014**, from the RNN encoder-decoder paper for statistical machine translation) keeps the gating idea but with **two gates** and **no separate cell state**, giving a simpler and cheaper model.
- Example: "My grandparents live in Germany, and I visit them ... I understand German quite well. **But** I am well versed in English as well." Germany/German must be remembered for a while and then forgotten when the context changes. Gates let the network decide when.

### Architecture
- Inputs: h_{t-1} and x_t. A single state h_t serves as both memory and output.
- **Reset gate** r_t = σ(W_r·[h_{t-1}, x_t]): decides how much of the past hidden state to ignore when forming the new candidate.
- **Update gate** z_t = σ(W_z·[h_{t-1}, x_t]): decides how much of the past to carry forward versus how much new information to write.
- **Candidate hidden state** h'_t = tanh(W_h·[r_t ⊙ h_{t-1}, x_t]): new information computed from the current input and a (reset-filtered) past.
- **Final hidden state** (convention used in the lecture):
  **h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ h'_t**.
  - The update gate acts as a convex interpolation between the old state and the candidate. If z_t = 0 the old state is copied (the memory is retained and the gradient flows). If z_t = 1 the state is replaced by the candidate.
  - Note: some references swap the roles of z_t and 1 - z_t; the idea is the same.
- **Gradient behaviour**: as in LSTM, the (1 - z_t)·h_{t-1} path is an additive shortcut, so gradients survive across many steps.

### LSTM vs GRU
| Aspect | LSTM | GRU |
|---|---|---|
| Gates | 3 (forget, input, output) | 2 (reset, update) |
| Cell state | Yes (c_t and h_t) | No (only h_t) |
| Parameters | 4 × (nm + m² + m) | 3 × (nm + m² + m); about 25 percent fewer (extra context) |
| Training time and compute | Higher | Lower, faster |
| Complexity | More complex | Simpler |
| Best for | Long sequences, time-series forecasting, text generation, tasks needing long memory and more capacity | Limited compute or data, smaller datasets, speed-critical tasks |
| Similarity | Both address vanishing gradients and use gating to capture long-term dependencies |  |
- In practice, performance is often comparable, so try both and pick empirically.

### Limitations
- Both still struggle with very long dependencies and process data sequentially (no parallelism). **Attention mechanism** is the next solution (Lec 42).

### Applications
- Speech recognition, machine translation, text generation, time-series forecasting, sentiment analysis, music modelling, and mobile or edge deployment where efficiency matters.

### Pitfalls
- Saying GRU has a "forget gate". Its update gate plays the forgetting and updating roles together.
- Confusing the reset gate (affects only the candidate) with the update gate (controls the blend with the old state).
- Claiming GRU is always better or always worse than LSTM.

**Interview Q&A**
1. *Why was GRU introduced?* To retain LSTM's long-term-memory ability while reducing parameters and compute (2 gates, no cell state).
2. *Explain the reset and update gates.* The reset gate controls how much past state is used to compute the candidate. The update gate controls the blend between the old state and the candidate.
3. *Write the GRU equations.* r = σ(W_r[h,x]); z = σ(W_z[h,x]); h' = tanh(W[r⊙h, x]); h_t = (1-z)⊙h_{t-1} + z⊙h'.
4. *GRU vs LSTM: when would you choose each?* GRU for speed and smaller data; LSTM for longer dependencies and more capacity. Test both empirically.
5. *Does GRU have a cell state?* No; the hidden state is the memory.
6. *How does a GRU avoid vanishing gradients?* The additive interpolation (1 - z)·h_{t-1} gives a direct gradient path across time.
7. *What if z_t = 1 or 0 always?* z = 1 means the old state is always overwritten (no memory, like a vanilla RNN); z = 0 means the state never changes (the input is ignored).
8. *Remaining weakness of both?* Fixed-size state bottleneck and sequential computation; attention/transformers address this.

**Quick revision points**
- GRU (Cho 2014): reset gate r, update gate z, candidate h', no cell state.
- h_t = (1-z)h_{t-1} + z h'.
- Fewer parameters (about 3 blocks vs 4), faster than LSTM, similar accuracy.
- Both still need attention for long contexts.

---

## Lec 41 — LSTM Encoder-Decoder Structure

### Motivation (seq2seq)
- A single LSTM maps a sequence to outputs within the same sequence framework:
  - **Many-to-one**: sentiment ("I love this movie" gives positive).
  - **Many-to-many aligned**: POS tagging (I = pronoun, love = verb, NLP = noun), where each input matches an output.
  - **Many-to-many unaligned** (the length differs): translation "She is reading a book" (5 words) to French (4 words).
- **Seq2seq modelling** uses an **encoder-decoder LSTM** for unaligned, variable-length input and output.

### Architecture
- **Encoder LSTM**: reads x_1...x_k (word embeddings) one step at a time with h_0 = c_0 = 0.
  - Its per-step outputs are **discarded**. Only the final states (h_k, c_k) are kept.
  - The final states form the **thought vector / context vector C**: a fixed-size compressed summary of the whole input. h_i and c_i at step i "remember what has been read so far".
- **Decoder LSTM**: its initial states (h_0, c_0) are set to the encoder's final states.
  - Input starts with a special **\<START\>** token and generation ends when it emits **\<END\>** (both added to the target sequence).
  - At each step, the LSTM output goes through a **softmax over the vocabulary**: ŷ_i is a probability distribution over all words, and the highest-probability word is selected.
  - The decoder's own final states are discarded; only the predictions are used.
- Example: English "Arna is a good student" encoded, then decoded word by word into Hindi.
- Comparison: the encoder keeps states and discards outputs; the decoder keeps outputs and discards final states.

### Training vs inference
| | Training | Inference |
|---|---|---|
| Input to the decoder at step t | **Ground-truth** previous token (teacher forcing) | The decoder's **own previous prediction** |
| Reason | Ground truth is available | No ground truth exists |
| Learning | Backpropagation with a loss such as categorical cross-entropy over the vocabulary | Autoregressive generation until \<END\> |

### Teacher forcing
- Image-captioning example, target "two boys playing cricket". If the model wrongly predicts "bird" at step 2 and feeds that into step 3, the error cascades ("flying", and so on) and the whole caption is ruined.
- With **teacher forcing**, step 3 receives the true word "boys" regardless of the wrong prediction, so training is stable, faster, and the loss at each step is computed independently of earlier mistakes.
- **Exposure bias**: at inference the model sees its own (possibly wrong) outputs, which it never saw during training. Mitigations (extra context): scheduled sampling, beam search at inference.

### Limitations of vanilla encoder-decoder
1. The whole input (X_1...X_n) is squeezed into **one fixed-size vector C**, so there is information loss, especially for long sentences (10-12+ tokens).
2. The decoder must decode everything from that single vector, which is hard.
3. The decoder cannot focus on the relevant input words. This **bottleneck** hurts accuracy and motivates the **attention mechanism** (Lec 42).

### Common pitfalls
- Using teacher forcing at test time (impossible; no ground truth).
- Forgetting the \<START\>/\<END\> tokens.
- Initializing the decoder with zeros instead of the encoder states (the context is lost).
- Passing both h and c from encoder to decoder (LSTM has two states; GRU has one).
- Not sorting or padding variable-length sequences (extra context: padding and masking).

**Interview Q&A**
1. *Why do we need an encoder-decoder instead of a plain LSTM?* Input and output lengths differ and are not aligned (translation, summarization).
2. *What is passed from the encoder to the decoder?* The final hidden and cell states (the thought vector).
3. *What is teacher forcing, and why use it?* Feeding the ground-truth previous token during training. It prevents error propagation and speeds up convergence.
4. *How does inference differ from training?* The decoder feeds back its own predictions and generates until \<END\> (greedy or beam search).
5. *What is the role of softmax in the decoder?* It produces a probability distribution over the vocabulary at each step.
6. *What is the main weakness of seq2seq?* The fixed-length context bottleneck, giving information loss for long sequences.
7. *What is exposure bias?* The mismatch between training (ground-truth inputs) and inference (own predictions).
8. *Why add \<START\> and \<END\> tokens?* To start decoding and to know when to stop.

**Quick revision points**
- Encoder → (h_k, c_k) thought vector → decoder initial states.
- Encoder outputs are discarded; decoder predictions are kept.
- Decoder: \<START\> to \<END\>, softmax over vocabulary.
- Teacher forcing during training; own predictions at inference.
- Bottleneck solved by attention.

---

## Lec 42 — LSTM with Attention

### Why attention
- Human analogy: to recognize a peacock in an image, we pay more attention to the part matching our idea of a peacock.
- Next-word example: "Instead of paying through credit card, he started using UPI payment as it is more ___." The relevant word is **UPI payment**, not "credit card". Basic LSTMs can't weigh which words matter.
- Vanilla seq2seq: the decoder uses only the final compressed encoder state. **Attention-based seq2seq**: the decoder looks at **all encoder hidden states at every step** and decides which are important.

### Attention in encoder-decoder LSTM (Bahdanau-style)
- Encoder: (bi)LSTM producing hidden states h_1...h_T.
- For each decoder step i, compute attention weights **α_ij** over encoder positions j.
- **Context vector**: c_i = Σ_{j=1..T} α_ij · h_j (a weighted linear combination, which changes at every decoder step).
- The decoder LSTM input at step i = context c_i + previous output word (e.g. "Je") + previous decoder state s_{i-1}. Output: next word ("suis", "une", ...), ending in \<END\>.
- Example: "I am a student" → "Je suis étudiant(e)" with a different c_1, c_2, c_3, c_4 for each output word.
- **Attention scores**:
  - e_ij = score(s_{i-1}, h_j) (similarity between the previous decoder state and the encoder state).
  - **α_ij = exp(e_ij) / Σ_k exp(e_ik)** (a softmax, so Σ_j α_ij = 1).
- Benefits: no fixed-vector bottleneck, better on long sentences, soft **alignment** between source and target words, interpretability (the attention map shows what the model looks at).

### Types of attention
1. **Encoder-decoder (cross) attention**: between the input and output sequences.
2. **Self-attention in the input sequence**: each word attends to all words of the same input sequence.
3. **Self-attention in the output sequence**: each output word attends to the other (previous) output words.

### Self-attention concept
- Question answered: **for a given token, which other tokens should I attend to, and how much?**
- "I poured milk from the bottle into the jug until it's **full**" → "it" = jug. "…until it's **empty**" → "it" = bottle. Context decides the reference.

### Query, Key, Value
- Each word embedding x is projected by learned matrices: **Q = X·W_Q, K = X·W_K, V = X·W_V**.
- **Query** = the question a word asks (for "sat": who sat?). **Key** = what the word offers/matches (cat answers it). **Value** = the actual information/semantic content that is passed on.

### Computing self-attention (scaled dot-product)
1. **Scores**: A = Q·Kᵀ (dot product measures similarity of every query with every key; entry (i, j) = q_i · k_j).
2. **Scale**: A / √d_k. Without it, large dot products push softmax into saturation (extremes), giving **tiny gradients**. (The lecture says "divide by the dimension of the key vector"; the standard form uses its square root.)
3. **Softmax** row-wise: attention weights in [0, 1] that sum to 1 per query.
4. **Weighted sum of values**: **Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V**.
- Words with a high q·k similarity get a larger weight, and their values contribute more to the output.

### Where Q, K, V come from
| Attention type | Q | K and V |
|---|---|---|
| Self-attn in input (encoder) | Previous encoder layer | Previous encoder layer |
| Self-attn in output (decoder) | Previous decoder layer | Previous decoder layer |
| Encoder-decoder (cross) attn | Previous **decoder** layer | **Encoder** output |

### Pros / cons
- Pros: handles long-range dependencies, removes the bottleneck, interpretable, basis of Transformers (self-attention, multi-head attention to follow).
- Cons: extra compute, O(T²) for self-attention over length T, the underlying LSTM is still sequential.

### Pitfalls
- Forgetting the scaling by √d_k.
- Mixing up the roles of Q, K and V.
- Thinking attention weights are fixed. They are recomputed for every query/decoder step.
- The lecture uses "cosine similarity" loosely; the real operation is a dot product (cosine only if vectors are normalized).

**Interview Q&A**
1. *What problem does attention solve?* The fixed-vector bottleneck in seq2seq; the decoder can look at all encoder states.
2. *What is the context vector in attention?* c_i = Σ α_ij h_j, a different weighted summary of the encoder states for every decoder step.
3. *How are attention weights computed?* A softmax over alignment scores e_ij between the decoder state and the encoder states.
4. *Explain Q, K, V.* Learned linear projections: the query asks, the key is matched against it, and the value is the content aggregated.
5. *Why divide by √d_k?* To keep the dot-product variance stable, avoid softmax saturation, and keep gradients healthy.
6. *Write the attention formula.* softmax(QKᵀ/√d_k)V.
7. *Self-attention vs cross-attention?* Self: Q, K, V from the same sequence. Cross: Q from the decoder, K and V from the encoder.
8. *Complexity of self-attention?* O(T² · d) time and O(T²) memory in sequence length.

**Quick revision points**
- Attention = learned soft alignment; weights sum to 1 (softmax).
- c_i = Σ α_ij h_j; α = softmax(score(s, h)).
- Q = XW_Q, K = XW_K, V = XW_V; Attention = softmax(QKᵀ/√d)V.
- Three kinds: encoder-decoder, input self, output self.
- It leads to Transformers.

---

## Lec 43 — Hands-on: LSTM and Its Variants (concepts only)

### Task and setup
- Same **Apple stock closing-price** regression as the RNN demo (Lec 38), to compare LSTM against RNN. About 5 years of data (≈ 1,256 days, 1 feature), downloaded from Yahoo Finance.
- Same pipeline: **Min-Max scaling → sliding window (30 steps → next day) → shape (N, 30, 1) → chronological 80/20 split (no shuffle) → Adam + MSE, 10 epochs, batch 32**. After training, inverse-scale predictions and plot actual vs predicted.
- A reusable "compile and train" utility was written so every variant uses identical hyperparameters and its loss history can be compared at the end.
- Recap: an LSTM has input, forget, output and candidate (cell) components, which make gradient flow easier than in an RNN.

### LSTM parameter formula
- params = **4 × [ (input_dim × units) + (units × units) + units ]**, because there are four gate/candidate weight blocks (the RNN count is multiplied by 4).
- Dense layer = inputs × outputs + outputs.
- LSTM with 50 units, 1 input: 4 × 2,600 = **10,400**. Dense: 51.

### Variants implemented
| Variant | Design | Key facts and parameters |
|---|---|---|
| **Stacked / Deep LSTM** | LSTM(50, return_sequences=True) → LSTM(50) → Dense(1) | 10,400 + 20,200 + 51 = **30,651**. The second layer's input dim is 50: 4 × (50·50 + 50·50 + 50) = 20,200 |
| **Bidirectional LSTM** | Bi(LSTM(50)) → Dense(1) | Output 100 (50 forward + 50 backward); parameters ×2: 20,800 + dense (100·1 + 1 = 101). Uses past and future context within the window |
| **Multi-layer LSTM with decreasing units** | LSTM(100) → LSTM(50) → LSTM(25) → Dense | A funnel: early layers capture low-level patterns, later layers a compressed, higher-level summary. Parameters: 40,800 + 30,200 + ... ; total ≈ **78,626** |
| **Stateful LSTM** | LSTM(50, stateful=True) with a fixed batch size in the input shape | Hidden state carried across batches, with manual control. Needs training length divisible by batch size (980 trimmed to 960), shuffle = False, trained one epoch at a time in a loop with manual state resets. Parameters: 10,400 + 51 = **10,451** |
| **Residual LSTM** | An LSTM branch plus a **skip connection (shortcut)** from the input, merged with an Add layer, then Dense; built with the functional API | Shortcut and Add layers have 0 trainable parameters. Total about 41,051. Skip connections ease gradient flow and optimization |

### Results (single run, indicative only)
- Every variant started with a relatively high loss and stabilized after about the first epoch.
- The **residual LSTM** had the highest starting loss (≈ 0.02). The **stateful LSTM** had the lowest overall loss with some fluctuation until epoch 4, then very stable. Consistent with the RNN demo, where stateful was also best.
- All LSTM variants worked well for forecasting; predictions track the actual curve with some residual error.

### Design lessons
- LSTM extends RNN with gates, which handle longer temporal dependencies and give more stable training.
- return_sequences = True is required whenever the next layer is recurrent.
- Bi-directional context is only valid when future values within the window are available at prediction time.
- More depth means more parameters, a higher risk of overfitting and slower training; tune the units, epochs and batch size.
- Chronological splits, scaling and inverse-transforming are mandatory for time-series work.

### Pitfalls
- Shuffling data (breaks the sequence order), scaler leakage (fit on train only), forgetting to inverse-transform before computing real-unit errors.
- Stateful RNN/LSTM: forgetting to reset states between epochs/sequences or using a non-divisible dataset size.
- Comparing variants from a single seed; repeat with several seeds for solid conclusions.

**Interview Q&A**
1. *How many parameters does an LSTM layer with n inputs and m units have?* 4 × (n·m + m² + m).
2. *Why 4?* Forget, input, output gates and the candidate cell each have their own weights and bias.
3. *When do you use return_sequences = True?* When stacking recurrent layers or doing many-to-many outputs.
4. *What is a stateful LSTM and when is it useful?* It carries state across batches, which is useful for very long continuous sequences. It requires fixed batch size, ordered batches and no shuffle.
5. *What does a residual/skip connection add?* Gradient shortcut paths and easier optimization of deeper models.
6. *Why decreasing units across stacked layers?* A progressive compression of features (low-level to high-level abstraction), and fewer parameters.
7. *Why not shuffle for time-series train/test split?* It breaks temporal dependencies and leaks future information.
8. *Why use LSTM over RNN for stock prediction?* Better long-term dependency capture and more stable gradients (though prices are noisy and hard to predict).

**Quick revision points**
- Same data and pipeline as the RNN demo (window 30, Adam, MSE, 10 epochs, batch 32).
- LSTM params = 4× the RNN formula: 50 units gives 10,400; stacked total 30,651; stateful 10,451.
- Bi-LSTM doubles; stateful needs divisibility and manual resets; residual uses skip + Add.
- Compare the variants by training loss plus real-unit error.

---

## Lec 44 — Introduction to NLP

### Definition
- **NLP** is the technology that lets computers interpret, manipulate and comprehend human language. Applications: translation, summarization, speech-to-text/text-to-speech, chatbots, search and autocomplete.
- **Conventional NLP**: rule-based and statistical approaches. **Deep-learning NLP**: neural architectures (RNN/LSTM/GRU, CNN, Transformers) that learn representations from data.

### Core NLP tasks
| Task | What it does | Example |
|---|---|---|
| **Sentiment analysis** | Classifies text as positive, negative or neutral | "I absolutely love this phone" is positive; "This restaurant is terrible" is negative; "The movie was okay" is neutral. "I never tasted a pizza like this" is **ambiguous** |
| **Text classification** | Assigns labels (spam/not spam, topic) | "Win a free iPhone, click here" is spam; "Ronaldo scores hat trick" is sports; market news is finance |
| **Machine translation** | Converts text between languages | English to German "I like mangoes" gives "Ich mag Mangos" (**monotonic** word order). "I don't like mangoes" gives "Ich mag keine Mangos" (**word-order mismatch**, reordering needed) |
| **Text summarization** | Condenses long text | A JWST exoplanet-atmosphere paragraph condensed to one line |
| **Question answering** | Answers a question given a context | "Who was the first woman to win a Nobel Prize?" |
| **Text entailment (NLI)** | Given two sentences, label as entailment, contradiction or neutral | "A man is riding a bicycle in the park" / "A person is cycling outdoors" gives entailment; "race car at front of crowd" / "...of a lonely road" gives contradiction; "kids playing cricket" / "kids enjoying ice cream" gives neutral |
| **Chatbots** | Interactive dialogue: understand the user's intent, then respond | Customer-support bot: order status, change address |
| **Named Entity Recognition (NER)** | Detect and label entities: PERSON, ORG, LOC, DATE, TIME, MONEY, PERCENT, EVENT, FACILITY | "Sourav Ganguly served as captain of the Indian cricket team and is from Kolkata": person, organization, location |
| **Language modelling** | Predict the next word given previous words; the basis of text generation | "I am going to the ___" (store/park/market); prompt "Once upon a time in a magical forest..." generates a story |

- **Question answering**: **single-hop** = answer found in one passage/document. **Multi-hop** = must combine information from several paragraphs/documents through reasoning, which is harder.
- **Language modelling**: P(w_t | w_1...w_{t-1}). Sentence completion and text generation come from repeating next-word prediction word by word (autoregressively). This links back to the LSTM/attention examples.
- Task shapes in terms of RNN types: sentiment and classification are many-to-one; NER and POS tagging are many-to-many aligned; translation and summarization are seq2seq (many-to-many unaligned); language modelling is next-token prediction.

### Challenges in NLP
1. **Discrete nature of text**: words are symbols with no built-in notion of similarity (sky and stars, red and pink are related but look unrelated as tokens). Hence the need for **distributed representations** (embeddings) in coming lectures.
2. **Evolving language**: new words appear (e.g. "quarantine"), so out-of-vocabulary (OOV) words arise and models need updating or subword tokenization.
3. **Ambiguity / vagueness**: polysemy and sarcasm; "never tasted a pizza like this" could be praise or criticism; "book" can be a noun or a verb.
4. **Long-range dependencies**: "The animal did not cross the road because it was tired / wide": "it" refers to different words; as the context grows, capturing the link is harder (motivating LSTM, attention and transformers).
- Others to mention (extra context): context dependence, multiple languages and morphology, idioms, data scarcity for low-resource languages, bias.

### What comes next
- Text preprocessing (tokenization, stop-words, stemming/lemmatization) and **text representation** (BoW, TF-IDF, embeddings), then modern models.

### Pitfalls
- Treating words as independent integers; ignoring ambiguity and context.
- Using accuracy only on imbalanced classification (spam, NER).
- Confusing text classification (a whole-text label) with NER (per-token labels).

**Interview Q&A**
1. *What is NLP and what are its key tasks?* Enabling machines to understand and generate human language; tasks include sentiment analysis, classification, translation, summarization, QA, NER, chatbots, entailment and language modelling.
2. *Difference between single-hop and multi-hop QA?* Single-hop needs one passage. Multi-hop needs reasoning across multiple passages.
3. *Define text entailment and its three labels.* Given a premise and a hypothesis: entailment, contradiction or neutral.
4. *What is NER, and give some entity types?* Detecting and typing real-world entities in text: person, organization, location, date, money, etc.
5. *What is language modelling?* Estimating the probability of the next word given the history; the foundation of generation (GPT-style models).
6. *Why are discrete word representations a problem?* There is no similarity information, so models can't generalize across related words; embeddings solve this.
7. *Name major challenges in NLP.* Discrete text, evolving vocabulary, ambiguity, long-range dependency (plus OOV, sarcasm, low-resource data).
8. *Why does word order matter in translation?* Languages reorder words (as in "I don't like mangoes" to German), so models must learn alignment and can't rely on position-by-position mapping.

**Quick revision points**
- NLP: classical (rule/statistical) vs deep (RNN/LSTM/Transformer).
- Tasks: sentiment, classification, MT, summarization, QA (single vs multi-hop), entailment (3 labels), chatbot, NER, language modelling.
- Challenges: discrete text, evolving language, ambiguity, long-range dependencies.
- Next: text preprocessing and representations (embeddings).

---

## Lec 45 — Text Preprocessing and Text Representations

### Why preprocess?
- Machines cannot read raw text; **unstructured text** is free-form, human-generated, variable in length/grammar/vocabulary and **noisy** (typos, emojis, abbreviations). Preprocessing cleans it and converts it into numeric form for a neural network.

### Preprocessing techniques
| Technique | What it does | Note |
|---|---|---|
| **Tokenization** | Split text stream into tokens | Sentence / word / subword / character level |
| **Stop-word removal** | Drop high-frequency function words (the, a, is, I, that) | Less compute and memory, little information lost ("I have never tasted a pizza like that before" -> "never tasted pizza") |
| **Stemming** | Chop prefixes/suffixes by rules | Output may not be a real word (changing, change, changed, changer -> "chang") |
| **Lemmatization** | Map to dictionary base form (lemma) using meaning/context | changing/changed -> "change"; slower but linguistically valid |
| **POS tagging** | Tag each word with grammatical category | "A quick brown fox jumps over a lazy dog" -> DT JJ JJ NN VBZ IN DT JJ NN |

- Subword example: "mangoes" -> "mang" + "goes". Character tokenization splits every character (incl. spaces).
- **Syntactic structure** = grammar/arrangement rules of words in a sentence. POS tags give grammatical context used in machine translation, information extraction, QA, text-to-speech.
- Caveat: stop-word removal is task dependent (can hurt sentiment, e.g. "not"; and modern transformers usually keep them).

### Text representation
- Convert text to numerical vectors. Two families: **discrete** (this lecture) and **distributed** (embeddings, later).
- Terminology: **Corpus** = all text data; **Vocabulary** = unique words in corpus (size V); **Document** = one text record; **Word/term** = item in vocabulary.

**One-hot encoding**: each word -> V-dimensional vector with a single 1. (red=[1,0,0], blue=[0,1,0], green=[0,0,1]).
- Why not integer labels (red=1, blue=2, green=3)? Model infers a false **ordinal** relationship (green > blue > red). One-hot removes it.
- Cons: huge, **sparse**, computationally expensive; every word independent (no similarity: "notebook" has no link to "note" + "book"); no context/semantics; OOV words unhandled.

**Bag of Words (BoW)**: document = unordered "bag" of words; vector of counts (or presence/absence) over vocabulary. S1 "I love NLP", S2 "I love deep learning", vocab = {I, love, NLP, deep, learning} -> S1 = [1,1,1,0,0], S2 = [1,1,0,1,1].
- Con: **word order and grammar lost** -> "cat eats fish" and "fish eats cat" get identical vectors. Also sparse, high-dimensional, frequent words dominate.

**TF-IDF** (statistical importance of a word in a document relative to corpus):
- TF(t,d) = (count of t in d) / (total terms in d)
- IDF(t,D) = log( N_docs / number of docs containing t )
- TF-IDF = TF x IDF
- Worked example (3 docs: "the cat sat on the mat", "the dog played in the park", "cats and dogs are great pets"): TF(cat) = 1/6, 0/6, 1/6; IDF(cat) = log(3/2); TF-IDF(cat, doc2) = 0 because TF = 0.
- Intuition: word frequent in a doc (high TF) but rare across corpus (high IDF) is distinctive; words in every doc get IDF ~ 0 (log 1 = 0), auto-down-weighting stop-word-like terms.
- (N-grams are previewed as another discrete method for the next lecture.)

### Pitfalls
- Stemming over-stems/under-stems; lemmatization needs POS context.
- BoW/TF-IDF: no semantics, no order, vocabulary grows large.
- Compute IDF on training corpus only to avoid leakage.

**Interview Q&A**
1. *Stemming vs lemmatization?* Stemming = crude rule-based suffix stripping, may give non-words, fast. Lemmatization = dictionary/context based, returns valid lemma, slower, more accurate.
2. *Why one-hot over integer encoding for categories?* Integers imply ordering/magnitude; one-hot treats categories as equidistant, independent.
3. *Limitations of BoW?* Loses order/grammar, sparse high-dim vectors, no semantics, OOV issue.
4. *Explain TF-IDF and why IDF uses log.* TF = local frequency; IDF penalizes common words; log dampens the scale so very rare terms do not explode in weight.
5. *When would TF-IDF be 0?* Term absent from doc, or present in every doc (log(N/N)=0).
6. *Why remove stop words, and when not to?* Reduces noise/compute; avoid for sentiment, translation, QA, or contextual models where function words carry meaning.
7. *What is POS tagging used for?* Gives syntactic context; helps lemmatization, NER, parsing, translation.
8. *Token types?* Sentence, word, subword (BPE/WordPiece, handles OOV), character.

**Quick revision points**
- Corpus > documents > vocabulary > tokens.
- One-hot: sparse, independent, no ordinality. BoW: counts, no order. TF-IDF: TF x log(N/df).
- Stem = chop, Lemma = dictionary form. POS tags: DT, JJ, NN, VB, IN.
- Discrete representations cannot capture meaning -> motivates distributed embeddings.

## Lec 46 — Discrete and Distributed Word Representation

### N-gram language models
- **Language model (LM)**: assigns a probability to a sequence of words; core task = predict probability of next word given the context. "the cat sat on the mat" has high probability; "sat mat on the cat" low. Language is **not a bag of words**: order carries meaning.
- N-gram: probability of w_t given the previous n-1 words. **Unigram** (n=1, single words), **bigram** (n=2), **trigram** (n=3). For "I love natural language processing": bigrams = "I love", "love natural", ...

### Markov assumption
- Exact: P(w_t | w_1 ... w_{t-1}) is intractable (context grows with sequence).
- **1st-order Markov (bigram)**: P(w_t | w_1..w_{t-1}) ~ P(w_t | w_{t-1}).
- **2nd-order (trigram)**: ~ P(w_t | w_{t-2}, w_{t-1}).
- **k-th order (k+1-gram)**: ~ P(w_t | w_{t-k}..w_{t-1}); e.g. 5-gram uses four previous words.
- Estimation from counts: P(w_t | w_{t-1}) = count(w_{t-1}, w_t) / count(w_{t-1}).
- **Limitation**: long-range dependency. "The animal did not cross the road because it was too tired/wide" - to resolve "it" (animal vs road) you need words farther back than a small k. Larger k helps but data sparsity and storage blow up. Need models that use the whole context.

### Distributed representations (word embeddings)
- A word = **dense, real-valued d-dimensional vector** in continuous space, with d << |V| (typically 100-300 vs vocab 10,000+). One vector per vocabulary word. Contrast with sparse one-hot.
- Core idea (J.R. Firth, 1957): **"You shall know a word by the company it keeps"** (distributional hypothesis). Similar words occur in similar contexts -> nearby vectors (rose and marigold close; cat far).
- **Semantic arithmetic**: v_king - v_man + v_woman ~ v_queen, equivalently v_king - v_man ~ v_queen - v_woman: royalty preserved, gender direction changes. Likewise big->biggest ~ small->smallest (captures **syntactic** relations: base vs superlative), same direction and similar length.

### Word2Vec
- Technique that learns embeddings via **shallow neural networks** (one hidden layer) with two variants: **CBOW** and **Skip-gram**. The learned **weights** are the word vectors.
- **Center word** and **context words**: in "students enjoy reading books in the library", with center "reading" and window 1 context = {enjoy, books}; window 2 adds {students, in}.

| | CBOW | Skip-gram |
|---|---|---|
| Task | Predict center word from context words | Predict context words from center word |
| Hidden h | Average of context embeddings: h = (1/2m) sum_{j != 0} v_{t+j} | h = v_{w_t} |
| Output | Softmax over vocabulary | Softmax over vocabulary, for each context position |
| Better for | Frequent words, faster | Rare words, smaller data |

- Softmax: P(w_t = i | context) = exp(h . v'_i) / sum_{w in V} exp(h . v'_w), where v' = output embeddings (each word has input and output vector).
- Cost issue: softmax over entire V is expensive (fixes: negative sampling, hierarchical softmax - standard context).

### Pitfalls
- One vector per word -> no polysemy handling (bank river/bank money) and no OOV vectors.
- Static: context independent.

**Interview Q&A**
1. *What does an n-gram LM do?* Estimates P(next word | previous n-1 words) from corpus counts using the Markov assumption.
2. *Limitations of n-grams?* Sparsity (unseen n-grams -> zero prob, need smoothing), memory, cannot capture long-range dependencies, no semantic similarity.
3. *Why dense embeddings over one-hot?* Low-dimensional, capture similarity, generalize across similar words, efficient for NN.
4. *CBOW vs Skip-gram?* CBOW: context -> center, averaged, fast; Skip-gram: center -> context, better for rare words.
5. *What is the distributional hypothesis?* Words with similar contexts have similar meanings.
6. *How is king - man + woman = queen possible?* Embeddings encode relations as consistent vector offsets (gender direction).
7. *Where are the embeddings stored in Word2Vec?* In the learned weight matrix of the shallow network (input-side matrix).
8. *Why is full softmax a problem?* O(|V|) per step; use negative sampling / hierarchical softmax.

**Quick revision points**
- Unigram/bigram/trigram; Markov order k = k previous words.
- d << |V|; dense; similar words close.
- Word2Vec = CBOW (context->center) + Skip-gram (center->context); shallow NN; weights = vectors.
- Embeddings capture semantic AND syntactic regularities; analogy via vector offset.

## Lec 47 — Word Embeddings in NLP (GloVe and FastText)

### GloVe (Global Vectors)
- **Key idea**: learn word vectors from **global word co-occurrence counts** of the whole corpus (unsupervised); **ratios of co-occurrence probabilities encode semantic relationships**. (Word2Vec uses local window prediction; GloVe uses global statistics.)

**Steps (lecture example)**: corpus = "I like ice cream", "I like chocolate ice cream"; vocab = {I, like, ice, cream, chocolate}; context window = 1 (one word left, one right).
1. **Co-occurrence matrix X**: rows = target words, columns = context words, X_ij = number of times j appears in the window of i. E.g. X(I, like) = 2, X(ice, cream) = 2, X(like, ice) = 1, X(like, chocolate) = 1.
2. **Row sums**: X_i = sum_k X_ik (I = 2, like = 4, ice = 4, cream = 2, chocolate = 2).
3. **Co-occurrence probability**: P(j | i) = X_ij / sum_k X_ik. E.g. P(like | I) = 2/2 = 1; P(ice | like) = 1/4 = 0.25; P(cream | ice) = 2/4 = 0.5; P(ice | cream) = 2/2 = 1. High probability = strong association.
4. **Objective**: find vectors w_i (target), w_j (context) and biases b_i, b_j such that
   w_i^T w_j + b_i + b_j ~ log(X_ij)
   Frequently co-occurring pairs get large dot product; rare pairs small. (Original paper also uses a weighting function f(X_ij) in a weighted least squares loss to cap very frequent pairs.)
- Visualizations: male/female pairs (man-woman, king-queen, uncle-aunt) lie along a consistent direction; comparative/superlative (dark, darker, darkest) form regular patterns -> captures semantic and syntactic structure.

### FastText (Facebook AI Research)
- **Key idea**: represent a word as the **sum/average of its character n-gram vectors plus the whole-word vector**, instead of one vector per word.
- Example: "playing" with n=3 and boundary markers: <pl, pla, lay, ayi, yin, ing, ng> (plus the word itself).
- **Advantages**:
  - Handles **out-of-vocabulary (OOV)** words: "unhappiness" never seen in training, but its n-grams (un-, hap-, -ness, ...) were, so a usable vector can be composed. Word2Vec/GloVe give no vector for OOV.
  - Robust to **typos/misspellings** ("plaing" shares most n-grams with "playing").
  - Good for **morphologically rich languages** and rare words (share subword info).
- Cost: bigger model/memory (many n-gram vectors), vectors for OOV only approximate.

### Comparison
| | Word2Vec | GloVe | FastText |
|---|---|---|---|
| Info used | Local window prediction | Global co-occurrence matrix | Local window + subword n-grams |
| Unit | Word | Word | Character n-grams + word |
| OOV | No | No | Yes |
| Training | Shallow NN, predictive | Matrix factorization-like, count-based | Skip-gram/CBOW with subwords |

### Pitfalls
- All three are **static** (one vector per word, regardless of context) - polysemy not solved; contextual models (ELMo, BERT) address this.
- GloVe needs a large V x V co-occurrence matrix in memory.

**Interview Q&A**
1. *How does GloVe differ from Word2Vec?* GloVe factorizes global co-occurrence statistics (count-based, weighted least squares); Word2Vec learns by predicting local contexts. Both give comparable quality.
2. *Why log of co-occurrence count in GloVe?* Dampens huge counts, turns ratios into differences so linear vector offsets encode relations.
3. *How does FastText handle OOV words?* Composes vector from character n-gram vectors of the unseen word.
4. *Why is FastText good for typos/morphology?* Misspelled/inflected forms share most n-grams with the correct form.
5. *What is a co-occurrence matrix and its drawback?* Counts of word pairs in a window; large, sparse, grows O(V^2).
6. *Limitations of static embeddings?* One vector per word - cannot disambiguate meaning from context.
7. *Typical embedding dimension & window?* 100-300 dims; windows 2-10.

**Quick revision points**
- GloVe: w_i.w_j + b_i + b_j ~ log X_ij; P(j|i) = X_ij / X_i.
- FastText: word vector = sum of n-gram vectors (+ word) -> OOV & typo robust.
- All static embeddings; transformers later give contextual ones.

## Lec 48 — Hands-on Implementation of RNN in NLP Application (Next-word prediction)

*(Concepts and workflow only; code omitted.)*

### Objective
Use a **simple RNN** to predict the **next word** of a sentence given the previous words, trained on the **Shakespeare text** corpus (poems/plays; many repeated rhyming phrases). A language-modeling task framed as **multi-class classification**.

### Workflow
1. **Libraries/components**: numpy (arrays), TensorFlow/Keras (Tokenizer, pad_sequences, Sequential, Embedding, SimpleRNN, Dense), matplotlib (plots), scikit-learn PCA (visualization).
2. **Load data & lowercase**: lowercasing gives a single representation for "King"/"king" (Python is case sensitive; otherwise separate indices are wasted). Corpus ~1 MB / ~2.2 million characters; only ~200k characters used to reduce compute.
3. **Tokenization**: Tokenizer fit on text builds a **word index** (words ranked by frequency: most frequent get smallest integers, e.g. "the" -> 1). Vocabulary here ~4,899; **total words = len(word_index) + 1 = 4,900** (the +1 reserves index 0 for padding). Tokens can include punctuation/special symbols depending on settings.
4. **Create n-gram sequences**: for every line, build incremental prefixes - first word -> predict second; first two -> predict third; first three -> predict fourth, and so on. This produced **29,966 training sequences**.
5. **Padding**: sequences differ in length, so **pre-pad with zeros** to the max length (13). Pre-padding is chosen so the real tokens sit at the end, closest to the prediction point.
6. **Split into X and y**: first 12 columns = input features, last column = target word. **One-hot (categorical) encode y** to 4,900 classes -> X shape (29,966 x 12), y shape (29,966 x 4,900).
7. **Model**: Sequential -> **Embedding** (vocab 4,900, embedding dim 100, input length 12; converts integer ids to dense vectors) -> **SimpleRNN** (128 units) -> **Dense** (4,900 units, **softmax**).
8. **Compile**: **categorical cross-entropy** (multi-class, not binary), optimizer **Adam**, metric accuracy.
9. **Train**: 50 epochs, batch size 128, validation split 10%. Training loss falls and accuracy rises; validation loss stays higher than training loss (small subset of corpus, limited generalization/overfitting).
10. **Embedding visualization with PCA**: reduce embedding dimension to 2 principal components and plot the top 100 words: pronouns "he/his" cluster, "people/citizens/population" cluster, rare words ("communius") appear as outliers - embeddings learned task-specifically capture similarity.
11. **Next-word prediction function**: take a seed text (e.g. "this is a noble of the"), tokenize, pre-pad to max length - 1, run model, take **argmax of the softmax output**, append predicted word, repeat for N words (5). Output generated words such as "was", "safely", "home". Also plot **top-10 next-word probability distribution** (e.g. "was" ~0.45, "town" ~0.12, "gods" ~0.05).

### Lessons / design choices
- Embedding layer learns word vectors jointly with the task (alternative: pretrained GloVe/Word2Vec).
- Output layer size = vocabulary size -> large softmax; heavy for big vocabularies.
- Greedy argmax decoding is repetitive; sampling/temperature/beam search give diversity.
- SimpleRNN has short memory (vanishing gradients) - LSTM/GRU/Transformer better.
- Larger data, regularization (dropout), early stopping needed to close train/val gap.

**Interview Q&A**
1. *Why vocabulary = word_index + 1?* Index 0 reserved for padding; actual words start at 1.
2. *Why pad, and why pre-pad for RNN?* Fixed-length input for batching; pre-padding keeps real tokens near the final time step so the hidden state at the end carries meaningful info.
3. *Why categorical cross-entropy + softmax?* Next-word prediction is multi-class over |V| classes; softmax gives a probability distribution.
4. *What does the Embedding layer do?* Lookup table mapping token id -> dense trainable vector; avoids huge one-hot inputs.
5. *Why lowercase text?* Reduces vocabulary, merges identical words.
6. *How do you generate text from this model?* Iteratively predict, append, slide window (autoregressive).
7. *Why is validation loss higher than training loss here?* Small data subset and simple model -> overfitting; need more data/regularization.
8. *Limitations of SimpleRNN for LM?* Vanishing gradient, poor long-range memory; use LSTM/GRU/attention.

**Quick revision points**
- Pipeline: lowercase -> tokenize -> n-gram prefix sequences -> pre-pad -> X (12 cols) / y (one-hot 4,900) -> Embedding(100) -> SimpleRNN(128) -> Dense softmax.
- Loss: categorical cross-entropy; optimizer Adam; 50 epochs, batch 128, val split 0.1.
- PCA of embeddings shows semantic clusters; prediction = argmax of softmax.

## Lec 49 — Introduction to Autoencoders

### Supervised vs unsupervised context
- ANN/CNN/RNN were used mainly for **supervised** learning (input -> label; minimize loss between prediction and ground truth).
- **Unsupervised**: no labels (e.g. age, height, weight table) - model discovers structure/patterns/correlations (children: height grows fast, weight low; later reverse).
- **Autoencoders (AE)** go further: **representation learning through reconstruction** - learn a meaningful compact code of data (not classification/prediction).

### Architecture: encoder - latent - decoder
- **Encoder**: maps input x (n dims) to **latent code** h (m dims) - low-dimensional, captures essential structure.
- **Decoder**: maps latent code back to reconstruction x_hat, with same dimension as input.
- Example: 100 features -> hidden 75 -> hidden 25 (latent) -> 75 -> 100. Encoder = decreasing neuron counts (**dimensionality reduction**); decoder = increasing counts (**expansion**).
- Fully connected: every neuron sees all inputs, so features are **compressed, not deleted**. Output of last encoder layer = latent representation. Hidden sizes are **hyperparameters**.
- Reconstruction is always an **approximation** since it comes from compressed info (decoder never recovers original features exactly).
- **Undercomplete** (m < n): bottleneck forces learning of useful structure - used in practice. **Overcomplete** (m > n): can simply copy input (trivial identity), little learning, rare.

### Math (linear view)
- Data X: 1000 x 6; latent size 3 (hyperparameter). H = X W_E (+ bias): (1000x6)(6x3) = 1000x3. X_hat = H W_D: (1000x3)(3x6) = 1000x6.
- W_E (6x3) and W_D (3x6) are both learnable -> doubles parameters.
- **Tied weights**: set W_D = W_E^T, learn a single W. Fewer parameters, faster, regularizing effect.
- With tied weights: X_hat = f(X W) W^T.

### Reconstruction loss
- Ideal: X_hat = X; practically minimize the gap.
- **MSE** (continuous/standardized data): L = (1/N) sum_i ||x_i - x_hat_i||^2 + lambda ||W||^2 (L2 regularization, lambda a hyperparameter, keeps weights small).
- **Binary cross-entropy** (inputs scaled to [0,1]): L = -(1/N) sum [ x log(x_hat) + (1 - x) log(1 - x_hat) ] + L2 term. Uses the input itself as the target (no labels y). Decoder output uses sigmoid (explained in Lec 50).
- After training: optimal W*, H* = X W*, X_hat = H* W*^T close to X.

### Pros / cons
- Pros: unsupervised, nonlinear dimensionality reduction, feature learning, denoising, anomaly detection.
- Cons: lossy; latent space not guaranteed meaningful; (limitations in Lec 51).

### Pitfalls
- Too large latent -> identity mapping; too small -> information loss.
- Linear AE with MSE ~ PCA (same subspace).

**Interview Q&A**
1. *What is an autoencoder?* Unsupervised NN trained to reconstruct its input through a bottleneck; learns compressed latent representation.
2. *Undercomplete vs overcomplete?* m<n forces compression and useful features; m>n risks trivial copying.
3. *Is the AE doing feature selection (dropping features)?* No - features are compressed via learned combinations; nothing deleted.
4. *What are tied weights and why use them?* W_D = W_E^T; halves parameters, regularizes.
5. *Which loss for AE?* MSE for real-valued data; BCE for data in [0,1]; plus optional L2.
6. *Why isn't reconstruction exact?* Decoder only sees the compressed latent.
7. *AE vs PCA?* PCA is linear; AE with nonlinear activations learns nonlinear manifolds; linear AE ~ PCA.
8. *Is AE supervised?* No; target = input itself (self-supervised/unsupervised).

**Quick revision points**
- Two objectives: latent representation + reconstruction.
- Encoder shrinks, decoder expands; output dim = input dim.
- Latent size = hyperparameter; W_D = W_E^T for tied weights.
- Loss = reconstruction (MSE/BCE) + lambda L2.

## Lec 50 — Types of Autoencoders

*(Concepts only; the lecturer explained them at code level - code omitted.)*

### 1. Shallow (simple) autoencoder
- **One hidden layer** = encoder; its output is the latent code; output layer = decoder with n units. Example: 784 -> 32 (ReLU) -> 784 (sigmoid). Undercomplete.
- Implemented as a functional model returning both latent and reconstruction so both can be inspected.

### Output activation and loss choice (key concept)
- Sigmoid at the output is **not** about classification; it is to **match the range of the input**.
| Input preprocessing | Output activation | Loss |
|---|---|---|
| Min-max scaled to [0,1] (or pixels /255) | Sigmoid | Binary cross-entropy |
| Raw or standardized (range unbounded / negative) | Linear | MSE |

### 2. Deep autoencoder
- Multiple hidden layers; last encoder hidden layer = latent. Encoder neurons decrease (784 -> 128 -> 64 -> 32), decoder increases (32 -> 64 -> 128 -> 784). Layer sizes are hyperparameters. More capacity -> learns more complex nonlinear mappings.

### 3. Convolutional autoencoder (CAE)
- Use when input is **images**. Flattening in a dense/deep AE destroys **spatial information** (edges, contours, shapes) -> blurry reconstructions. CAE keeps feature maps, preserving local spatial structure.
- **Encoder**: Conv + MaxPool blocks; **no flatten**. Example: 28x28x1 -> conv 64 filters 3x3 same padding (28x28x64) -> maxpool 2x2 (14x14) -> conv 128 (14x14x128) -> maxpool (7x7) -> conv 256 -> **latent = 7x7x256 feature maps**. (Last layer's feature maps are the latent.)
- **Decoder**: needs to increase spatial size - **upsampling** options:
  - **Nearest-neighbor upsampling**: repeat each value into an s x s block.
  - **Bed-of-nails**: place value, fill zeros. Both have **no learnable parameters**.
  - **Transposed convolution**: learnable; each input element multiplies the (flipped) kernel and overlapping outputs are summed; output size = input + kernel - 1 (stride 1). Problem: overlapping regions get more contributions -> **checkerboard artifacts** (systematic grid-like bright/dark pattern, not noise).
  - **Upsampling + convolution**: upsample first (spreads values uniformly), then a normal conv applies kernel evenly -> avoids checkerboard, and conv provides learnable weights. Preferred.
- Decoder example: 7x7 -> upsample 14x14 -> conv -> upsample 28x28 -> conv 64 -> final conv with 1 filter + sigmoid -> 28x28x1.

### Latent dimensionality
- Most crucial hyperparameter: too small -> information loss, poor reconstruction; too large -> diminishing returns, risk of copying input.

### 4. Denoising autoencoder (DAE)
- Input = **corrupted/noisy** version; target = **clean original**. The network learns to remove noise, forcing robust features instead of identity mapping. Applications: image denoising, robust feature learning.

### Comparison
| Type | Data | Layers | Key point |
|---|---|---|---|
| Shallow | tabular | 1 hidden | simplest |
| Deep | tabular | many dense | more capacity |
| Convolutional | images | conv/pool, upsample | preserves spatial info |
| Denoising | any | any | noisy in, clean out |

**Interview Q&A**
1. *Why sigmoid in the AE output layer?* To keep reconstructed values in [0,1] matching scaled inputs; pair with BCE. Use linear + MSE otherwise.
2. *Why CNN autoencoders for images?* Flattening loses spatial structure; convs retain local patterns, give sharper reconstructions.
3. *Transposed convolution drawbacks?* Checkerboard artifacts from uneven overlap.
4. *How to avoid checkerboard?* Upsample (nearest/bilinear) then convolve.
5. *Why does plain upsampling not suffice?* No learnable parameters.
6. *How does a denoising AE work?* Corrupt input (e.g. Gaussian noise, masking), reconstruct clean target.
7. *Effect of latent size?* Too small blurry/lossy; too large trivial copy.
8. *Shallow vs deep AE?* Number of hidden layers; deep captures hierarchical nonlinear features.

**Quick revision points**
- Output activation depends on preprocessing (sigmoid/BCE for [0,1]; linear/MSE otherwise).
- CAE: conv + maxpool encoder (no flatten); decoder = upsample + conv.
- Transposed conv -> checkerboard; Denoising AE: noisy -> clean.

## Lec 51 — VAE Architecture: Encoder Part

### Limitations of plain autoencoders (motivation)
All stem from the **latent space**:
1. No guarantee the latent code captures **meaningful/semantic** or task-relevant factors, even with low reconstruction error.
2. Latent features not necessarily useful for classification, clustering, prediction, anomaly detection (made for reconstruction).
3. Reconstruction is only an approximation.
4. Too small latent (m << n) -> information loss, poor reconstruction; too large (m > n) without regularization -> overfit/trivial memorization.
5. (Implied) the latent space is irregular - gaps/discontinuities, so sampling random latent points gives garbage; **not generative**.
- **VAE fix**: regularize the latent space by forcing it toward a known distribution via a **KL-divergence** term.

### Generative modeling set-up
- Data x_1..x_N come from an **unknown true distribution** p_data(x) - we don't know its family (Gaussian? Bernoulli?) or parameters; we only have samples. (Classes, e.g. Iris, just illustrate that groups have different distributions; VAE is unsupervised.)
- Goal of a generative model: (1) **learn the underlying distribution**, (2) **generate new samples** x_new that look like the training data.
- Two distributions: data distribution p(x) and latent distribution p(z) (z = vector of d latent variables).
- Two probabilistic mappings:
  - **Posterior** p(z | x): input -> latent = **encoder**.
  - **Likelihood** p(x | z): latent -> data = **decoder**.

### Bayes and intractability
- p(z | x) = p(x | z) p(z) / p(x), with p(x) = integral p(x | z) p(z) dz.
- **Assumption 1 (prior)**: p(z) = N(0, I) (standard normal) -> structured, continuous, well-behaved latent space.
- **p(x) is intractable** (integral over infinitely many z, no closed form), so the true posterior cannot be computed.
- **Variational approximation**: choose q(z | x) ~ p(z | x).
- **Assumption 2**: q(z | x) = N(mu(x), sigma^2(x) I) - a Gaussian whose **mean and variance are outputs of the encoder network** (so the encoder outputs a distribution, not a point).
- Why Gaussian? Matches the Gaussian prior reference; KL divergence between two Gaussians has a **closed form**, and **KL divergence** pushes q toward the prior.

### Encoder in VAE
- Input x -> hidden layers -> two heads: **mu(x)** and **log sigma^2(x)** (log-variance, for numerical stability, keeps variance positive).
- Contrast: AE encoder outputs a single deterministic vector; VAE encoder outputs distribution parameters.

### Pros / cons
- Pros: regularized, continuous latent space; allows generation by sampling z ~ N(0, I) and decoding.
- Cons: more complex; reconstructions typically blurrier than GANs; KL vs reconstruction trade-off.

**Interview Q&A**
1. *Key limitation of autoencoders that VAEs address?* Irregular, unconstrained latent space - not generative and not guaranteed meaningful.
2. *What does a VAE encoder output?* Mean and (log-)variance of a Gaussian q(z|x).
3. *Why is the true posterior intractable?* p(x) = integral p(x|z)p(z)dz has no closed form over continuous z.
4. *What is variational inference here?* Approximating p(z|x) by a tractable q(z|x), optimizing its parameters (the encoder).
5. *Why assume standard normal prior?* Simplicity, closed-form KL, smooth space for sampling.
6. *Why predict log-variance?* Unconstrained real output; variance = exp(.) always positive; stable.
7. *Posterior vs likelihood?* Posterior p(z|x) = encoder; likelihood p(x|z) = decoder.
8. *Is VAE supervised?* No - unsupervised generative model.

**Quick revision points**
- Generative goals: learn p(x), sample new x.
- Prior p(z) = N(0, I); approx posterior q(z|x) = N(mu, sigma^2); encoder predicts mu and log sigma^2.
- p(x) intractable -> use q; KL keeps q close to prior.

## Lec 52 — VAE Architecture: Decoder Part

### Flow recap
x -> encoder -> (mu, log-variance) -> **sample z ~ q(z|x)** -> decoder -> parameters of p(x | z) -> reconstruction.
- Sampling = randomly picking a point from the Gaussian; infinitely many z are possible for the same x, and each gives a different reconstruction.

### Decoder
- Neural net taking z, outputting **parameters of p(x | z)** (a distribution), depending on data type:
| Data | Distribution | Decoder outputs | Reconstruction loss |
|---|---|---|---|
| Continuous (tabular, normalized pixels) | Gaussian | mean (variance often fixed, e.g. 1) | **MSE** |
| Binary (0/1 pixels) | Bernoulli | probability of each pixel being on | **Binary cross-entropy** |
- Theoretically x_hat is *sampled* from p(x|z); **practically the mean is used** as the reconstruction.

### VAE loss (negative ELBO)
Loss = Reconstruction term + KL term
- Reconstruction: - E_q[ log p(x | z) ] -> MSE (Gaussian) or BCE (Bernoulli). Negative sign because we maximize log-likelihood but networks minimize loss.
- **KL divergence** KL( q(z|x) || p(z) ), forces encoder distribution toward N(0, I). Closed form for Gaussians:
  KL = -(1/2) * sum_i ( 1 + log sigma_i^2 - mu_i^2 - sigma_i^2 )
- Reconstruction = fidelity; KL = regularization (smooth, continuous, prior-matching latent space). Trade-off (basis of beta-VAE).

### Why p(x) is hard (answered here)
- Many z can produce the same x; p(x) = sum/integral over all those contributions; no closed form -> hence we use q(z|x) instead of exact posterior.

### Numerical walkthrough (Iris-like sample, forward pass)
- Input 4 features (5.1, 3.5, 1.4, 0.2); linear activations used only for simplicity.
- Encoder: dense layer to 3 hidden units (h = W x + b) -> two parallel dense layers (3 -> 2) giving mu (2 values) and **log-variance** (2 values).
- Convert: variance = exp(log var), sigma = sqrt(variance).
- Sample z1, z2 (random pick from N(mu, sigma^2)).
- Decoder: z (2) -> hidden (3) -> output (4) = reconstructed mean.
- Reconstruction MSE (e.g. ~9.85, large since weights untrained) + KL (e.g. ~0.35) = total loss. After training, reconstruction approaches input.
- Sampling z again gives a different reconstruction.

### Problem: backprop through sampling
- z is **randomly drawn**, so gradient cannot flow from loss back to mu and sigma (encoder). Solved by the **reparameterization trick** (next lecture): z = mu + sigma * epsilon.

### Pitfalls
- Posterior collapse (KL term dominates, decoder ignores z).
- Using MSE with sigmoid outputs or BCE with unscaled data mismatches.

**Interview Q&A**
1. *What does the VAE decoder output?* Parameters of p(x|z): mean (Gaussian) or probabilities (Bernoulli).
2. *Loss terms of VAE?* Reconstruction (MSE/BCE) + KL divergence to prior (negative ELBO).
3. *Why is there a negative sign on the log-likelihood?* Maximizing likelihood = minimizing negative log-likelihood.
4. *What does KL do?* Regularizes latent space toward N(0, I) for smooth sampling and generation.
5. *Write the closed-form KL.* -0.5 * sum(1 + log sigma^2 - mu^2 - sigma^2).
6. *Why use the mean as reconstruction in practice?* Most likely output, deterministic, lower variance.
7. *What breaks backprop in a VAE?* Stochastic sampling of z.
8. *What is posterior collapse?* q(z|x) ~ prior; decoder ignores latent code.

**Quick revision points**
- Pipeline: x -> (mu, log var) -> z -> decoder -> p(x|z) params.
- Continuous -> Gaussian/MSE; binary -> Bernoulli/BCE.
- Loss = recon + KL; KL closed form above.
- Random z breaks gradients -> reparameterization.

## Lec 53 — Reparameterization Trick

### Recap of the VAE loss
- Loss = reconstruction (MSE or BCE) + KL( N(mu, sigma^2) || N(0, I) ) in closed form.
- The latent z is **sampled** from the Gaussian whose parameters mu(x), sigma^2(x) come from the encoder.

### The problem
- **Decoder side**: after z is obtained, the decoder is an ordinary network (weights, biases; for CNN decoder: kernels, BN params). Gradients dL/dW = dL/dx_hat * dx_hat/dW work normally, and dL/dz = dL/dx_hat * dx_hat/dz also exists (z is just a vector input).
- **Encoder side**: to update the encoder we need dL/dmu and dL/dsigma via chain rule: dL/dz * dz/dmu and dL/dz * dz/dsigma.
- But z ~ N(mu, sigma^2) is a **random draw**, not a deterministic function of mu and sigma. Example: mu = 1, sigma^2 = 0.25 fixed, yet repeated sampling gives different z each time -> dz/dmu and dz/dsigma are **undefined**. **Backpropagation cannot pass through a random node.**

### The solution
- Rewrite sampling so the randomness is **external** to the parameters:
  z = mu + sigma * epsilon, with epsilon ~ N(0, I)
- Randomness is moved into epsilon, an independent input treated as a constant during backprop. z is now a **deterministic, differentiable** function of mu and sigma given epsilon.
- Gradients: dz/dmu = 1; dz/dsigma = epsilon. Therefore dL/dmu = dL/dz * 1 and dL/dsigma = dL/dz * epsilon. Gradients flow normally.
- Note: with sigma = exp(0.5 * log var) from the encoder's log-variance output.
- Important intuition: we do **not** remove randomness - the VAE needs it to generate new samples (without randomness z = mu and it collapses into a plain autoencoder). We just **move it away from the learnable parameters**.
- Distribution preserved: mu + sigma*epsilon ~ N(mu, sigma^2).

### Final VAE architecture
x -> encoder -> mu, log sigma^2 -> z = mu + sigma * epsilon (epsilon ~ N(0, I) as an extra input) -> decoder -> x_hat. Loss = recon + KL. (Revisit Lec 52's numerical example by computing z via this formula.)

### Generation at inference
- Sample z ~ N(0, I) directly, pass through the decoder -> new data. (KL regularization makes this work.)

### Pros / cons
- Pros: low-variance gradient estimator compared with score-function (REINFORCE) estimators; end-to-end trainable with SGD.
- Cons: works for continuous distributions where z can be written as a deterministic transform of noise; discrete latents need other tricks (Gumbel-softmax).

### Pitfalls
- Forgetting that epsilon must be freshly sampled each forward pass.
- Using sigma directly vs. log-variance - ensure exp for positivity.

**Interview Q&A**
1. *Why can't we backprop through sampling z?* Sampling is stochastic; dz/dmu undefined.
2. *State the reparameterization trick.* z = mu + sigma * epsilon, epsilon ~ N(0,I).
3. *Does it remove randomness?* No, it isolates it in epsilon so gradients flow to mu and sigma.
4. *Compute gradients.* dz/dmu = 1, dz/dsigma = epsilon.
5. *If epsilon were removed, what model results?* Standard (deterministic) autoencoder.
6. *Does the reparameterized z have the correct distribution?* Yes, N(mu, sigma^2).
7. *How to generate with a trained VAE?* Sample z ~ N(0, I) and decode.
8. *Alternatives for discrete latents?* Gumbel-softmax / straight-through / REINFORCE.

**Quick revision points**
- Problem: stochastic node blocks gradient. Fix: z = mu + sigma * epsilon.
- Randomness moved to epsilon (constant in backprop).
- dz/dmu = 1, dz/dsigma = epsilon.
- Encoder outputs mu and log-variance; sigma = exp(0.5 log var).

## Lec 54 — Hands-on Implementation of Autoencoders

*(Concepts and workflow only; code omitted.)*

### Setup
- Convolutional autoencoder (and a denoising variant) on **Fashion-MNIST** (60,000 train, 10,000 test, 28x28 grayscale). Packages: TensorFlow/Keras, **TensorFlow Datasets** (loads built-in datasets), NumPy, Matplotlib.

### Data pipeline
1. **Load** training split with labels (as_supervised) - but **labels are discarded** because AE is unsupervised; the mapping function returns only the image.
2. **Cast to float and divide by 255** -> pixels in [0,1] (this justifies sigmoid output + binary cross-entropy).
3. **Shuffle with buffer (1,024)**: fill a buffer with 1,024 images, randomly draw a batch of 128 from it, refill from the remaining dataset, repeat. Prevents ordering bias (e.g. all shoes then all coats) without loading all data.
4. **Batch size 128** (hyperparameter). Steps per epoch = ceil(60,000 / 128) = **469**.
5. Test set: same normalization and batching, **no shuffling**.

### Model design (CNN autoencoder, built as a function returning latent + reconstruction)
- Input 28x28x1.
- **Encoder**: Conv 64 (3x3, ReLU, same) -> 28x28x64; MaxPool 2x2 -> 14x14x64; Conv 128 -> 14x14x128; MaxPool -> 7x7x128; Conv 256 -> **7x7x256 = latent**.
- **Decoder**: UpSampling 2x2 -> 14x14x256; Conv 128; UpSampling -> 28x28x128; Conv 64 -> 28x28x64; **Conv with 1 filter + sigmoid** -> 28x28x1 (single channel to match input; sigmoid because pixels scaled to [0,1]).
- Two Keras models share layers: **autoencoder** (input -> reconstruction, trained) and **encoder** (input -> latent, used to inspect latent code).
- Upsampling + convolution is used rather than transposed convolution to avoid checkerboard artifacts.

### Training
- **Adam**, **binary cross-entropy**, trained with training batches and test set for validation; demo ran just **1 epoch** (use many in practice).

### Visualization
- Rows: original images, latent representation (feature maps **averaged across 256 channels** to get a viewable image - unreadable to humans, just compressed code), reconstructions. Helper functions place 10 images per row in a 3x10 grid using index offsets.

### Denoising autoencoder
- Same architecture and training; only the data differs. **Noise creation**: generate Gaussian noise (mean 0, std 1) with image shape, multiply by a **noise factor** (e.g. 0.5), add to image, then **clip to [0,1]** (values above 1 set to 1). Noisy image = input; **clean image = target**. Output: denoised images.

### Lessons
- Match output activation/loss to preprocessing.
- Buffer shuffling is memory-efficient.
- Latent dimension 7x7x256 (12,544 values) is actually larger than the 784 input - spatial convolutional bottleneck relies on structure, not strict dimension reduction (shallow-channel variants give a tighter bottleneck).
- Evaluate qualitatively (visual comparison) and with reconstruction loss.

**Interview Q&A**
1. *Why drop the labels?* AE is unsupervised; target is the input itself.
2. *Why divide pixels by 255 and use sigmoid?* Scale to [0,1]; sigmoid output matches range; BCE loss.
3. *Why shuffle with a buffer?* Remove ordering bias without loading entire dataset.
4. *How many steps per epoch?* ceil(N / batch size) = 469.
5. *Why 1 filter in the last conv?* Output channels must match input (grayscale = 1).
6. *Why two models (encoder and autoencoder)?* To train end-to-end while extracting latent features separately.
7. *How to train a denoising AE?* Add clipped Gaussian noise to inputs; use clean images as targets.
8. *Why no shuffling for test data?* Not needed; order irrelevant to evaluation.

**Quick revision points**
- Fashion-MNIST, normalize /255, batch 128, shuffle buffer 1,024, 469 steps/epoch.
- Latent 7x7x256; decoder = upsample + conv; sigmoid + BCE + Adam.
- Denoising: noise = noise_factor * N(0,1), clip to [0,1].

## Lec 55 — Foundations of Language Modeling and Transformers

*(Part 1 of a 3-part Foundation Models series; this transcript covers the introduction, motivation, and the attention mechanism up to the dot-product attention example.)*

### Foundation models
- Large models trained on **massive, diverse data**; "foundation" because they become the **bedrock / starting point** from which many downstream tasks and applications branch (not just size). Definition is informal (like "deep" learning).
- Revolution = **deep learning + transformers + scale**. Transformers are the atomic building units. Field evolves rapidly (new techniques each fortnight).
- Topics ahead: transformer architecture, attention, in-context learning, LoRA (low-rank adaptation), pre-training/fine-tuning objectives; later LLMs and diffusion image models.

### Motivation: sequence modeling
- Data is x(t): a vector/matrix/tensor indexed by an ordering variable (time, position). Example: **heart-rate signal** windowed (e.g. ~800 ms windows), each window -> feature vector, each labeled normal (0) / abnormal (1) by a cardiologist.
- Treating each window independently (plain DNN/CNN: x_t -> y_t) ignores **context**: signs of abnormality already appear in neighboring windows; events are influenced by before and after. Hence map **sequence -> sequence** and **model dependencies across the sequence**.

### RNN limitations (the pre-transformer standard, ~2018)
- RNN: **one-step (Markov-like) dependency** recursively chained -> can in principle capture long context but:
  - **Vanishing gradients / fading memory** (recency bias): gradient of output at step 40 w.r.t. input at step 5 is tiny.
  - Sequential computation (hard to parallelize) and computational cost.
- Transformer ("Attention Is All You Need", NeurIPS 2017; ~200,000+ citations) replaces recurrence with **attention over all time steps**, changing NLP and then audio, speech, images, video, biomedical data.

### Attention - building up
- Core idea: every input **attends** to (is influenced by) every other input including itself, in one processing step; stackable into deep layers (with residual connections, normalization, feed-forward layers, positional encoding).
- Example sentence "I am a student of machine learning": each word assumed already a fixed vector (e.g. Word2Vec-like embedding) -> sequence X of 7 row vectors.
- **Step 1 - similarity**: dot products x_i . x_j produce a 7x7 matrix A (symmetric, PSD). New vector for position i = weighted sum of all vectors, weights from row i of A: x_i_hat = sum_j a_ij x_j. (No learnable parameters yet.)
- **Step 2 - learnable transformations**: three learned projections give **Query, Key, Value**: Q = X W_Q, K = X W_K, V = X W_V.
- **Step 3 - scaled dot-product attention**:
  Attention(Q, K, V) = softmax( Q K^T / sqrt(d) ) V
  - Q K^T: pairwise query-key similarity (7x7).
  - Divide by sqrt(d) (scale/temperature) for **softmax stability** as dimension grows.
  - Row-wise softmax -> weights sum to 1.
  - Multiply by V -> each output = weighted mix of value vectors.
- Numeric intuition: for the query "student", softmax weights might be ~0.2 on "I", ~0.6 on "student" itself, ~0.09 "machine", ~0.03 "learning", with function words ("of", "am") low. Weights are **learned**, not hand-set.

### Comparisons: RNN vs Transformer
| | RNN | Transformer (attention) |
|---|---|---|
| Dependency | One-step recurrence | All-pairs, direct |
| Long-range | Fading/vanishing gradient | Direct path between any two positions |
| Parallelism | Sequential | Fully parallel over positions |
| Cost | O(n) steps | O(n^2) attention matrix |

### Pitfalls / caveats
- Self-attention is O(n^2) in sequence length; needs positional encoding as it has no inherent order.
- Transformers also have deficiencies; alternatives debated (e.g. world-model architectures) but none equally compelling yet.

**Interview Q&A**
1. *What makes a model a "foundation model"?* Large-scale, diverse pretraining and generalizable enough to serve as base for many downstream tasks.
2. *Why were RNNs insufficient?* One-step dependency, vanishing gradients, fading memory, sequential (non-parallel) computation.
3. *Write scaled dot-product attention.* softmax(QK^T / sqrt(d)) V.
4. *Why divide by sqrt(d)?* Prevents large dot products pushing softmax into saturation (tiny gradients).
5. *Roles of Q, K, V?* Query = what I look for; Key = what I offer for matching; Value = content aggregated.
6. *Why learnable W_Q, W_K, W_V?* Without them attention is fixed similarity of raw vectors; projections let model learn which relationships matter.
7. *Complexity of self-attention?* O(n^2 d) time, O(n^2) memory.
8. *Why is sequence context important (heart-rate example)?* Labels at time t depend on neighboring windows, so independent per-window classification is suboptimal.

**Quick revision points**
- Foundation model = reusable base for many tasks; transformers + scale.
- RNN: one-step, vanishing gradient, sequential. Transformer: attend to all positions in parallel.
- Attention(Q,K,V) = softmax(QK^T / sqrt(d)) V; weights row-normalized.
- Paper: "Attention Is All You Need", 2017.

---

## Lec 56 — Transformer Architectures and Attention Mechanisms

### Why multi-head attention
- A single attention map (softmax over keys) can only emphasise one pattern. Example "I kicked the ball", focusing on the word "kicked": there are several dependency types: **who** kicked (-> "I"), **what action** (self, "kicked"), **to whom/what** (-> "ball"). Each needs a *different* attention profile (peak at a different token, suppress others).
- Solution: **Multi-Head Attention (MHA)** = run h attention heads in parallel, each with its own W_Q, W_K, W_V; concatenate head outputs (then a linear projection W_O).
- If model dim = d, each head uses d/h dims, so total parameters/compute stay roughly the same as one big head.
- Heads are *not* told to be "who/what/whom" - the model discovers useful specialisations; empirically different heads give different softmax profiles and this adds value.

Formulas (plain text):
- Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V
- head_i = Attention(X W_Q^i, X W_K^i, X W_V^i);  MHA(X) = Concat(head_1..head_h) W_O

### One transformer block (encoder block)
Self-attention -> Add & LayerNorm -> Feed-forward network (FFN) -> Add & LayerNorm.
- **Self**-attention: queries, keys, values all come from the same sequence x(1..T).
- **Residual (skip) connections**: allow direct forward flow, but more importantly let **gradients flow** backward easily in 12/24/48-layer stacks (idea predates transformers; ResNets ~2015).
- **Layer normalisation**: normalises each token's feature vector across its own dimensions (mean/variance over features, not over batch) - keeps activations from exploding; works with variable-length sequences and batch size 1.
- **FFN** (position-wise MLP applied to every token): holds the bulk of parameters; removing it degrades performance heavily; Mixture-of-Experts (MoE) innovations replace/extend the FFN.

### Three architecture families
| Type | Attention | Training goal | Typical use / models |
|---|---|---|---|
| Encoder-only | bidirectional self-attn | masked prediction / representation | general-purpose embeddings: BERT, HuBERT, ViT |
| Encoder-decoder | encoder self-attn + decoder masked self-attn + cross-attn | seq-to-seq loss | translation, speech recognition (T5, mT5, Whisper), captioning |
| Decoder-only | causal (masked) self-attn | next-token prediction | free-form generation: GPT, Llama, Gemini, etc. |

### Encoder-decoder (cross) attention
- Encoder's final-layer outputs give K_enc and V_enc. Decoder supplies the **Query**. Attention = softmax(Q_dec K_enc^T / sqrt(d)) V_enc, so the output is grounded in the input.
- Dimension requirement: Q dimension must match K dimension; K and V come from the same encoder sequence (same length).
- Example: French "je suis étudiant" -> English "I am a student". Decoder starts from a start-of-sentence token, generates word 1, feeds it back, generates word 2, etc.
- **Input and output lengths are independent** (3 French words -> 4 English words; video frames -> caption words). That freedom is the key to seq2seq applications.

### Decoder-only models
- Same block as the encoder but trained with a different **loss**: maximize sum_t log P(x_t | x_1..x_{t-1}) (equivalently minimise negative log-likelihood); uses a causal mask so a token cannot see the future.
- Acts as a next-token predictor. Why powerful: many tasks can be cast as **slot filling**: give a structured prompt (instruction + question) and the model predicts the answer part. Training with structured next-step prediction = **instruction tuning**. QA, summarisation, fact finding, creative generation all become next-token prediction.
- Key insight from lecturer: encoder-only vs decoder-only differ mainly in *task/loss/mask*, not in the block.

### Positional information
- Pairwise attention is **permutation-invariant** - "went to play" and scrambled order get the same treatment unless order is injected.
- Original: add fixed **sinusoidal** (sin/cos) positional embeddings to the input embeddings: PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(...).
- Modern: **relative** position encodings, **rotary (RoPE)** embeddings, which depend on distance between tokens.

### Why transformers won
1. **Parallelism**: all T x T query-key similarities computed at once (RNNs are sequential).
2. **Long-range dependencies**: any pair of positions interacts in one step; vanishing-gradient issues far smaller than in RNNs.
3. **Scalability**: performance keeps improving with more parameters/data (scaling laws).
4. **Some interpretability**: attention maps (e.g., student <-> étudiant alignment) - but attention weights are *not* a full explanation (debated).
5. **Modality flexibility**: anything turned into a sequence of tokens (ViT patches, audio frames).
6. **Transfer learning / plasticity**: keep architecture, change loss/objective, adapts faster than other architectures; led to GPT, BERT.

### Pros / cons
- Pros: above list. Cons: O(T^2) memory/compute in sequence length; needs positional info; data and compute hungry; attention not guaranteed interpretable.

### Common pitfalls
- Confusing self-attention (Q,K,V from same sequence) with cross-attention (Q from decoder, K,V from encoder).
- Thinking more heads = more parameters (d/h per head keeps size constant).
- Forgetting causal mask in decoder (information leak).
- Saying layer norm is batch norm.

**Interview Q&A**
1. *Why multi-head attention rather than one head?* Different relations (who/what/whom, syntactic vs semantic) need different attention distributions; parallel heads in lower-dim subspaces capture them without raising cost.
2. *What does each head dimension equal?* d_model / h, so concatenation returns d_model.
3. *Why residual connections in transformers?* Easier gradient flow in deep stacks plus identity path for features; enables 12-100+ layers.
4. *LayerNorm vs BatchNorm?* LayerNorm normalises across features of a single token - independent of batch and sequence length; BN uses batch statistics, unsuitable for variable-length/small-batch text.
5. *Difference between encoder-only, decoder-only, encoder-decoder?* Bidirectional representation / causal generation / seq2seq with cross-attention; see table.
6. *How does cross-attention work?* Q from decoder states, K and V from encoder output; lets each output token look at the input.
7. *Why do transformers need positional encodings?* Self-attention is permutation-equivariant; add sinusoidal/learned/relative/RoPE encodings to inject order.
8. *Why are transformers better than RNNs?* Parallel training, direct long-range links, better scaling and transfer.
9. *Where are most parameters?* In the FFN layers (and embeddings); MoE modifies them.

**Quick revision points**
- MHA = h parallel heads, concat, project; d/h each.
- Block = attn -> add&norm -> FFN -> add&norm.
- Cross-attn: Q decoder, K/V encoder; lengths independent.
- Decoder-only = same block + causal mask + next-token loss; tasks as slot filling = instruction tuning.
- Position info needed: sinusoidal, relative, RoPE.
- Attention is O(T^2).

## Lec 57 — In-context Learning and Self-Supervised Learning in LLMs

### Adapting a frozen/pretrained model
Two questions: (a) can a model learn a new task with **frozen weights**? -> in-context learning (ICL); (b) can we adapt with **very few trainable parameters**? -> LoRA.

### In-context learning (ICL) / few-shot learning
- Landmark paper: "Language Models are Few-Shot Learners" (GPT-3).
- Give the model examples inside the prompt: x1,y1, x2,y2, ..., xn,yn, then x_{n+1}; the model outputs y_{n+1}. The mapping f is never specified, only shown via examples; **no weight update, no loss** - the function is encoded in hidden activations.
- Example: "Federer : tennis, Kohli : ?" -> cricket (relation = sport). "Federer : Switzerland, Kohli : ?" -> India (relation = country). One example defines the function.
- Types: **zero-shot** (task description only, "translate to French: apple"), **one-shot** (one example), **few-shot** (several examples).
- Theory (simple settings, ~2023 work): for linear regression with k degrees of freedom, a classical solver needs k examples; a transformer doing ICL needs ~**2k** examples (e.g., y=2x+3 has 2 params, transformer needs ~4 examples). Extended to polynomials, decision trees, small neural networks. Some papers argue ICL-like behaviour emerges implicitly during training itself.
- Takeaway: hidden representations of transformers act like an internal learner (implicit optimisation); no gradient updates.

### LoRA (Low-Rank Adaptation) - parameter-efficient fine-tuning
- Freeze pretrained weight W0 (D x d). Learn update delta W = B A, where B is D x r, A is r x d, rank r << min(D,d).
- W = W0 + B A (often scaled by alpha/r). Only A, B trained.
- Trainable params: r(D+d) versus D*d. Example: D=1024, d=128, small r -> ~93% savings, ~7% params updated.
- Typically applied to **query and value projection** matrices (empirical finding of paper).
- Rank constraint outperformed other PEFT choices (training subsets of layers, adapters) at the same budget.
- Intuition: adapting to a new task needs only a small "rotation"/shift in a few directions (low intrinsic dimension), not relearning everything.
- Benefits: small checkpoint per task, cheap memory, merge into W0 after training so no inference latency, swap adapters per task.

### Why self-supervised learning (SSL)
| Setting | Pros | Cons |
|---|---|---|
| Supervised | task-specific, categorical, goal-oriented | labels expensive, limited |
| Unsupervised | abundant data | goal-unaware, loose objective (likelihood, reconstruction) |
| Self-supervised | abundant data **and** categorical classifier-style learning | needs good pretext task design |

- SSL derives **auto-labels** (pseudo-labels z) from the data via a **pretext task**. Upstream: learn data -> z_hat with pretext task. Downstream: reuse representations, add layers for the real task (pretrain then fine-tune). ~7-8 years old as a field.

### Pretext task examples
- **Transformation prediction**: rotate image by 0/90/180/270, predict the rotation (class = angle).
- **Masked prediction / in-painting**: hide parts, predict them.
- **Instance discrimination**: each instance is its own class.
- **Contrastive learning**: image and its augmentation = positive pair; other images = negatives; pull positives together, push negatives apart (anchor/positive/negative, triplet-style losses).
- **Clustering**: cluster indices as pseudo-labels.
- Combinations (clustering + masking) are stronger.

### Masked Language Modeling and BERT
- Randomly mask tokens ("I am a [MASK] of machine learning"); model predicts them from bidirectional context. **BERT** (2019) = Bidirectional Encoder Representations from Transformers - general text encoder reused for sentiment, topic, etc.
- **Other modalities**: audio -> window frames -> vectors -> quantise to discrete tokens (HuBERT: mask some, predict quantised tokens). Images -> patches (ViT) -> tokens; mask patches, predict the tokens (classification, not pixels - easier). Patch size and mask ratio are engineered choices. Everything can become a token sequence -> multimodal modeling.

### Historical progression
1. **Encoder-only** (BERT, HuBERT, ViT): generic representations, reduce label need.
2. **Encoder-decoder** (T5, mT5, Whisper): supervised seq2seq at scale (translation from Wikipedia pairs; speech to text).
3. **Decoder-only** (GPT, Gemini, Llama, Mixtral, Claude, DeepSeek, Qwen, Sarvam): causal attention, autoregressive next-token loss; free-form generation.
- Recipe for LLMs: transformer + SSL + scale (more data, 12-48+ layers) + fine-tuning.

### Common pitfalls
- Saying ICL "trains" the model: weights never change.
- Believing LoRA changes W0: it adds a low-rank delta.
- Contrastive learning without enough negatives collapses.

**Interview Q&A**
1. *What is in-context learning?* Task learned from examples in the prompt at inference with frozen weights; internal activations implement the mapping.
2. *Zero vs one vs few-shot?* 0, 1, or several demonstrations in the prompt.
3. *What is LoRA and why does it work?* Freeze W0, learn low-rank BA; fine-tuning updates have low intrinsic rank; params drop from Dd to r(D+d).
4. *Where is LoRA applied and what is r?* Typically Q and V projections (often all linear layers now); r small (4-64) hyper-parameter, plus scaling alpha.
5. *What is self-supervised learning, and what is a pretext task?* Labels generated automatically from the data; pretext task = the proxy task (masking, rotation, contrastive).
6. *How does BERT pretrain?* Masked language modeling (plus next-sentence prediction originally) bidirectionally.
7. *Contrastive loss intuition?* Pull anchor-positive close, push anchor-negative apart.
8. *Why does SSL beat supervised-only?* Scales to unlabeled data and still gives a discriminative objective; representations transfer.
9. *Encoder vs decoder pretraining objectives?* MLM vs next-token prediction.

**Quick revision points**
- ICL = no weight update; transformers need ~2k examples for k-parameter linear function.
- LoRA: W = W0 + BA, rank r, Q/V matrices, ~90%+ param saving.
- SSL: pretext task -> pseudo label -> upstream/downstream.
- BERT = MLM encoder; HuBERT/ViT use masked token prediction on quantised audio/patches.
- Evolution: encoder -> enc-dec -> decoder-only LLMs.

## Lec 58 — Large Language Models: Tokenization, Generation, and Sampling

### Scope
LLM input side (tokenizer, embeddings) and output side (decoding/sampling). Context: LLMs are **decoder-only** transformers doing autoregressive next-token prediction. Pipeline: raw text -> **tokenizer** -> embedding matrix -> transformer stack -> softmax over vocabulary -> **sampling** -> next token -> appended to input -> repeat.

### Tokenization
- A **token** = smallest unit represented as one vector. Could be a character, subword, word, punctuation, emoji, symbol, or (for multimodal) a codebook entry.
- Datadriven, language-agnostic, variable length units, rare words representable, average English token approx 4-5 characters (100 chars ~ 20-25 tokens).
- Bias: tokenizer trained on English-dominated data gives short tokens (1-2 chars or less) for languages like Tamil/Hindi, so the model operates at a finer, less semantic scale, costs more tokens, and tends to be worse. New model versions often improve mainly via **better tokenizers** + data (better multilingual support).

### Byte Pair Encoding (BPE)
- From data-compression world: frequent sequences get shorter codes.
- Algorithm: (1) start with an initial vocab of base symbols (characters or raw bytes/Unicode bytes so any text can be represented); (2) count adjacent symbol pairs in corpus; (3) merge the most frequent pair into a new token; (4) repeat until vocabulary size limit reached (e.g., 50,000).
- Example corpus: low, lower, lowest, slow, slower ... as characters = 29 tokens; after merging "l"+"o" -> "lo" the count drops ~20%; further merges (e.g., "lo"+"w") reduce more; tokens become meaningful units (low, slow) -> more semantic modeling.
- Works on any discrete sequence: image patch codebook indices, audio codes; merging gives larger units of image/audio.
- Vocabulary size = size of the output softmax layer (and embedding matrix rows).

### Decoding (generation)
Decoding = iteratively generate a token, feed it back, generate the next.

**Greedy decoding**: y_t = argmax over vocab of P(y | x, y_<t). Deterministic -> regenerate gives identical answer; can be repetitive/dull.

**Sampling**: treat output probabilities as a categorical distribution. Mechanism: lay the probabilities out as segments of [0,1], draw u ~ Uniform(0,1), pick the segment u lands in. E.g., cat 0.6, dog 0.25, ... -> cat 60% of the time. Regenerate = new random number. Cheap: the expensive forward pass is done once; sampling reuses the probability vector (multinomial draw).

**Top-k sampling**: keep only k most probable tokens, renormalise, sample. Can do on logits before softmax (cheaper than normalising 50k entries).

**Top-p (nucleus) sampling**: keep the smallest set of top tokens whose cumulative probability >= p (e.g., 0.8 or 0.95), renormalise, sample. Set size adapts to the distribution's shape (peaked -> few tokens; flat -> many). Small p = conservative; large p = diverse, risk of wild tokens.

**Temperature**: p_i = exp(z_i / T) / sum_j exp(z_j / T) with logits z.
- T = 1: standard softmax. T < 1: sharper/peaky (more deterministic). T > 1: flatter (more random). T -> infinity: uniform. T -> 0: greedy.
- Example logits (5,4,1): at T=1 exp = 148, 54, 2.7 ... at T=2 values become closer -> more uniform.
- **Combination**: temperature then top-p/top-k - higher temperature admits more tokens into the nucleus.

| Method | Randomness | Use |
|---|---|---|
| Greedy | none | deterministic tasks, but repetitive |
| Low T | low | factual QA, math, code |
| High T | high | poems, brainstorming, creative text |
| Top-k | fixed candidate count | simple, fast |
| Top-p | adaptive candidate set | general chat |

### Pitfalls
- High temperature -> incoherent, contradictory answers (e.g., wrong capital city).
- Top-k too small blocks valid alternatives; fixed k ignores confidence.
- Assuming tokens = words (cost/limits are in tokens).
- Non-English text costs more tokens.
- Beam search (not detailed in lecture) maximises sequence probability but reduces diversity.

**Interview Q&A**
1. *What is BPE and why use it?* Iteratively merges the most frequent adjacent pairs into new tokens up to a vocab budget; handles rare words via subwords, no OOV, compact sequences.
2. *Why not character-level or word-level?* Characters make sequences long and less semantic; words give huge vocab and OOV problems; subwords balance.
3. *How does vocabulary size relate to the model?* Rows of embedding matrix and width of the output softmax layer.
4. *Greedy vs sampling?* Greedy picks argmax, deterministic; sampling draws from the distribution, gives diversity.
5. *Top-k vs top-p?* Fixed number of candidates vs smallest set with cumulative mass >= p (adaptive).
6. *Explain temperature.* Divides logits before softmax; low = peaky/deterministic, high = flat/creative.
7. *When pick low vs high temperature?* Low for facts/code/math; high for creative.
8. *Why are non-English languages worse in LLMs sometimes?* Tokenizer/data bias -> finer-grained tokens, less semantic modeling, more tokens per word.
9. *Can sampling be done cheaply?* Yes: sample from the final probability vector (or top-k logits) without rerunning the network.

**Quick revision points**
- Token ~ 4-5 English chars; BPE = merge frequent pairs.
- Output softmax size = vocab size.
- Greedy = argmax; sampling = uniform random number into cumulative bins.
- Top-k fixed; top-p adaptive; T divides logits.
- Tokenizer upgrades improve language/modality support.

## Lec 59 — Pre-training and Instruction Tuning of Large Language Models

### Multimodal alignment (extending text LLMs)
- Dominant view (until recently): keep the core text-based LLM; convert other modalities (audio, image, video, finance, biomedical, tables) into **token sequences** and **align** them with text, so knowledge built from abundant text is accessed through other senses (e.g., a spoken question about Bangalore weather uses text knowledge; the answer can be converted back to audio).
- **Pros**: text resources are far richer and easier to mine/generate. **Cons**: the **modality gap**: the same question in audio/image form can give a different answer because alignment is imperfect; images are spatial but converted to temporal token sequences (alignment loss).
- Pipeline: modality **encoders** (often pretrained encoder-only transformers) -> alignment (lightweight adapters/projections) -> LLM. Encoders: ViT (image), BEATs / spectrogram-based (audio), space-time ViT (video), Whisper-like (speech semantics), table encoders. Encoders can be frozen (only adapters trained) or adapted jointly with the LLM.
- First-gen models (GPT-style) were text-only with peripheral encoders/adapters; later generations are **pre-trained natively on multimodal data**.
- **Interleaved training**: image tokens and text tokens mixed in one sequence (even mid-sentence); speech tokens can replace part of a text sentence; special markers tell the model which modality a token belongs to. Enables captioning, visual QA ("what is the boy doing?" -> "flipping his skateboard"), and multimodal *generation* (image + "make the cat swim" -> output image tokens).
- **Costs**: tokenizing images/audio makes the token space huge -> more hallucination risk, needs far more data/compute; only big models handle diverse modalities well; image token sequences must obey structure (not every token sequence is a natural image).

### Pre-training
- Objective (decoder LLMs): **next-token prediction** (auto-completion). Any task (QA, summarisation, captioning, generation) can be framed as completion of a prompt. Raw pre-trained model is "wild", not directly useful, so it needs **post-training**.

### Post-training landscape
Three directions (from a post-training survey): **fine-tuning**, **reinforcement learning (alignment)**, **test-time scaling**. Goals: improve reasoning, factuality/accuracy, alignment with user intent. Public models (GPT, Gemini, Llama, Qwen, DeepSeek) = pre-trained core + combinations of these.

### Fine-tuning (SFT)
- Extension of pre-training with **structured data**: full prompt (e.g., "What is the weather in Bangalore?") then answer slot is the target. Pre-training data is raw/unstructured; SFT imposes question-answer structure.
- Domain use: medical QA chatbot with curated FAQ pairs.
- **Issue**: becomes very specialised, loses general ability (catastrophic forgetting / poor generalisation to new tasks, e.g., answering "what is the weather" in a medical style).

### Instruction tuning
- Fine-tune on **many tasks, each expressed as natural-language instructions** (summarise, answer, translate, sentiment, coreference, common-sense reasoning...).
- **FLAN** ("Finetuned Language Models are Zero-Shot Learners"): after instruction tuning on a mix of tasks, model performs well **zero-shot on unseen tasks** (e.g., natural language inference/entailment); outperformed GPT-3 zero-shot and sometimes few-shot on NLI, reading comprehension, closed-book QA despite smaller size.
- Same input text with different instruction (answer vs summarise) must yield different outputs - forces genuine instruction following. This is why model names carry "-instruct". Prompt engineering is possible because the model follows instructions.

| | Plain fine-tuning | Instruction tuning | Zero/few-shot (no tuning) |
|---|---|---|---|
| Tasks | one | many, instruction-formatted | any, via prompt |
| Specialisation | highest on that task | good, general | lowest |
| Generalisation | poor | good to unseen tasks | depends on scale |
| Copies of model | one per task | single model | single model |

### Pitfalls
- Over-narrow SFT data -> forgetting; poor instruction diversity -> weak generalisation.
- Treating modalities as free: multimodal alignment needs huge data.
- Confusing pre-training objective (completion) with SFT (structured slot filling).

**Interview Q&A**
1. *Pre-training vs fine-tuning vs instruction tuning?* Pre-training: raw next-token learning at scale; fine-tuning: supervised adaptation on one task/domain; instruction tuning: multi-task SFT with instructions for generalisation/following.
2. *What is FLAN's key finding?* Instruction tuning on diverse tasks yields zero-shot generalisation to unseen tasks, beating larger un-tuned models.
3. *What is the modality gap?* Same content in different modalities produces different model behaviour due to imperfect alignment to the text-centric knowledge.
4. *How are non-text modalities fed into an LLM?* Encoder -> tokens/embeddings -> adapter/projection aligned to text embedding space; interleaved pre-training for native multimodality.
5. *Why do fine-tuned models forget?* Weights shift to the narrow distribution (catastrophic forgetting); mitigations: mixing old data, LoRA, instruction mixes, KL regularisation.
6. *Why is post-training necessary?* Raw LMs just continue text; need to follow instructions, be factual, safe, helpful.
7. *Why is multimodal token space costly?* Larger vocab/sequence, need more data to learn semantics, more hallucinations.
8. *What does SFT data look like?* (instruction/prompt, response) pairs; loss on response tokens.

**Quick revision points**
- Multimodal = encoders + alignment + interleaved tokens; modality gap exists.
- Post-training = SFT/instruction tuning + RL + test-time scaling.
- SFT: structured slot filling; risk = loss of generality.
- FLAN: instruction tuning -> zero-shot on unseen tasks.

## Lec 60 — Reinforcement Learning for Aligning Large Language Models

### RL framing
- RL: agent in **state** s_t takes **action** a_t, receives **reward**; policy pi picks actions to maximise **cumulative (long-term) reward**.
- Mapping to LLMs: **state** = prompt / conversation history; **action** = generated token (a response = a sequence of actions); **policy pi_theta** = the LLM with parameters theta; **reward** r = score from a learned reward model on the **full response**.

### Why RL instead of just SFT
- SFT says "produce exactly this answer" (e.g., "26 degrees"); human answers vary ("pleasant, no jacket needed"). Many responses are equally acceptable; we want to learn **preferences** and patterns, not exact strings.
- Preferences capture helpfulness, harmlessness, truthfulness/factuality, safety, **style** (casual vs professional). Harmful/abusive content cannot be identified token by token - it's a property of the whole response, so a **sequence-level (long-term) reward** is needed.
- Supervised loss is per-token; RL reward is on whole sequence.

### RLHF with PPO (OpenAI)
Steps:
1. Start with a pre-trained, instruction-tuned/SFT model (also the **reference** model).
2. Generate multiple responses per prompt (sampling) and collect **human preference** pairs: for prompt x, response y_w (preferred) vs y_l. (E.g., "best way to get rid of a cold?": rest and fluids beats "go for a run"; "what is climate change?": answer citing human activity/fossil fuels preferred.)
3. **Train reward model** r_phi(x,y) (scalar score) with a pairwise sigmoid (Bradley-Terry) loss:
   L_RM = - E[ log sigmoid( r_phi(x,y_w) - r_phi(x,y_l) ) ]  (maximise score gap).
4. **Optimise the LLM policy** with PPO to maximise expected reward with a KL penalty:
   maximise E_{y ~ pi_theta}[ r_phi(x,y) ] - beta * KL( pi_theta || pi_ref ).
   - beta large = stay close to the SFT model; small = let RL change the model a lot. KL stops reward hacking/drifting into gibberish.
5. Iterate (e.g., 2 rounds: resample, re-collect preferences, retrain).
- Used in: GPT-3.5 instruct/InstructGPT, GPT-4 series, early Claude, PaLM, Llama 2.
- Refined prompts ("explain photosynthesis to a 7-year-old") give rich preference signal.
- Components: policy LLM, reference model, reward model (plus value/critic in PPO).

### Direct Preference Optimization (DPO, 2023 Stanford)
- Key idea: the LLM itself acts as the implicit reward model; **no separate reward model, no RL loop**. Supervised-style loss on preference pairs (x, y+, y-):
  L_DPO = - log sigmoid( beta [ log (pi_theta(y+|x)/pi_ref(y+|x)) - log (pi_theta(y-|x)/pi_ref(y-|x)) ] )
  -> raise probability of preferred, lower rejected, relative to a reference (the KL-style control).
- Pros: simpler, faster, more stable, cheaper. Cons: less explicit control over the trade-off (how much reward optimisation vs retaining capability), less refined than a dedicated reward model.
- Used in newer models: Qwen 2.5, Gemma-instruct, Phi-3/4 etc.; hybrids possible (reward model first, then DPO).

| | RLHF-PPO | DPO |
|---|---|---|
| Reward model | explicit, trained separately | implicit in policy |
| Training | RL (sampling, PPO), complex | supervised on pairs |
| Stability / cost | harder, costly | stable, cheap |
| Control | fine-grained | coarser |
| Data | prefs for RM + online samples | offline preference pairs |

### Other variants mentioned
- **RLAIF**: AI (a much larger model) provides the feedback instead of humans -> scales to many tasks.
- Odds-ratio based methods (ORPO), **GRPO** (group relative policy optimization; used in reasoning models), partly unsupervised variants.

### Pitfalls
- Reward hacking: policy exploits reward model flaws (verbose, flattering); mitigated by KL.
- Noisy/subjective human labels, annotator bias.
- Reward model errors propagate; distribution shift when policy drifts.
- Alignment tax: small capability regressions.

**Interview Q&A**
1. *Why RL for LLMs rather than SFT?* Optimise sequence-level, preference-based objectives (helpful, harmless, style) where no single correct string exists.
2. *Map RL terms to an LLM.* State = prompt+history, action = token, policy = LLM, reward = reward-model score on full response.
3. *How is the reward model trained?* Pairwise human preferences, loss -log sigmoid(r(y_w)-r(y_l)).
4. *Role of the KL term?* Keeps policy near reference SFT model; prevents reward hacking and loss of fluency; beta controls drift.
5. *What is PPO and why used?* Policy-gradient method with clipped/proximal updates for stable training; the RLHF workhorse.
6. *DPO vs PPO-RLHF?* DPO optimises preference pairs directly with a classification-style loss; no reward model/RL loop; simpler but less controllable.
7. *What is RLAIF?* Replace human labels with feedback from a stronger LLM.
8. *What is reward hacking?* Policy maximises proxy reward without true quality.
9. *Why sequence-level reward?* Preferences/safety apply to whole responses, not single tokens.

**Quick revision points**
- RLHF = SFT -> reward model (pairwise sigmoid) -> PPO with KL.
- DPO = no RM; log-ratio preference loss; simple/stable.
- Beta: large = stay close to reference.
- RLAIF and GRPO are newer alternatives.

## Lec 61 — Reasoning, Retrieval, and Efficiency in Post-trained LLMs

### Test-time scaling (TTS)
- Keep the model weights **fixed** and spend more **compute at inference** (more tokens, samples, search, tool calls) to improve answers. Visible in products as "fast / flash" vs "thinking / extended thinking / deep research": more TTS = better, nuanced answers but higher latency and cost.

### Thoughts, Chain-of-Thought (CoT)
- A **thought** = a partial plan/intermediate step toward the goal (a chess move, a derivation step, a partial proof, a code function).
- **CoT prompting** (Wei et al., Google, ~2022): instead of answering directly, elicit **step-by-step reasoning** (few-shot exemplars with reasoning, or zero-shot "Let's think step by step"). Classic example: tennis balls/cans arithmetic - stating intermediate counts fixes the final answer.
- Formalism: map x -> y via intermediate steps r_1..r_T; each step generated conditioned on x and previous steps; number of steps is flexible.
- Why it helps: (1) **interpretability**/debuggability - see where reasoning fails; (2) better accuracy: direct answering may be limited to a small class of realisable functions; intermediate steps expand the computation the transformer can express (each step is a simpler sub-function; extra "scratch space"/tokens act as compute).
- Cons: more inference tokens/latency/cost; wasteful on easy queries (some models auto-decide, others give manual control). Early errors propagate (sequential, no recovery).

### Tree-of-Thought (ToT)
- Branching reasoning: from step R1 branch to R21, R22 ... explore **parallel chains**; **generator** proposes steps, an **evaluator** (smaller model/agent) scores and **prunes** unpromising branches; search algorithms: DFS, BFS, beam search, Monte Carlo methods. Example: coding a Sudoku solver, puzzles, planning.
- Advantage: can **recover from wrong early assumptions** (backtracking); good for complex tasks. Disadvantage: much higher compute and latency. Sometimes the model asks the user to pick between two equally good answers.

| | Direct | CoT | ToT |
|---|---|---|---|
| Paths | 1 answer | 1 chain | many chains |
| Cost | lowest | medium | highest |
| Error recovery | none | none | yes |
| Best for | simple queries | multi-step reasoning | complex search/planning |

### Retrieval-Augmented Generation (RAG)
- Add **external knowledge**: a **retriever** selects relevant documents from a corpus (or web) and the **generator** conditions on prompt + retrieved docs.
- Why needed even though the LLM has seen the web in pre-training: (1) at huge scale, retrieval "refreshes memory" with specific facts (e.g., Indian life-insurance premium rules); (2) **freshness**: knowledge changes (a cyclone causing cold in Bangalore this week; knowledge cut-off dates); (3) private/domain data; (4) grounding/citations reduces hallucination.
- Simple formulation: encode query h_q and documents h_d; similarity (dot product/cosine) -> rank -> top-k (k is a hyperparameter; large k tolerates retriever errors if context allows, small k = faster). Output: P(y|x) = sum_z P(y | x, z) P(z | x) over retrieved docs z (support restricted to top-k). Usually two-stage (retriever then generator); joint training possible but very expensive.
- **Why it helps - in-context learning**: concatenated docs let the model adapt locally. Example: Google showed translation into a rare African language using only a ~200-300 page translation book in context - no training.
- **Information-theoretic argument**: conditioning never increases entropy: H(Y | X, Z) <= H(Y | X), equality only if Z independent of Y. So in the worst case (useless retrieval) the model could ignore the context; with good retrieval uncertainty falls and confidence rises. (Caveat: in practice models can be distracted by bad context.)

### Model compression (efficiency)
Motivations: memory, latency/throughput (e.g., healthcare needs quick answers), cost, on-device/offline use for privacy, security and connectivity.

| Method | Idea | Pros | Cons |
|---|---|---|---|
| **Quantization** (fp16 -> int8/int4; GPTQ) | reduce bit precision of weights | fast, no/little training, 4x+ smaller | unpredictable; can degrade quality, safety alignment, some modalities (vision) more |
| **Pruning** (weights, heads, branches) | remove low-magnitude parts | fewer FLOPs | low magnitude != low importance; unstructured sparsity hard to accelerate |
| **Low-rank factorisation** | approximate weight matrices W ~ UV | fewer FLOPs, pairs with LoRA | per-layer decomposition; rank choice needs calibration |
| **Knowledge distillation** | train small **student** to mimic large **teacher** on tasks that matter | best control and quality for target tasks | extra compute (teacher inference + student training), loses generality/skills |

- **Distillation loss**: total = alpha * L(student vs teacher outputs, often soft targets with temperature) + (1-alpha) * L(student vs ground-truth labels); alpha is a hyperparameter. Using the teacher beats training the small model from scratch on the same data. Can restrict to a domain (a health chatbot need not know geography). Watch catastrophic forgetting; mix old-skill data to preserve abilities.

### Pitfalls
- Using CoT/ToT for trivial queries (waste).
- RAG with poor retriever/chunking; irrelevant context can mislead.
- Quantizing without eval of safety/multimodal performance.
- Assuming small magnitude = unimportant in pruning.

**Interview Q&A**
1. *What is test-time scaling?* More inference compute (reasoning tokens, samples, search) with fixed weights to improve answers; trade latency/cost for quality.
2. *CoT vs ToT?* CoT = one sequential reasoning chain; ToT = branching exploration with evaluation/pruning and backtracking.
3. *Why does CoT work?* Decomposes problem into easier steps, gives extra compute/scratchpad, makes errors visible.
4. *Explain RAG.* Retrieve relevant docs via embeddings similarity (top-k) and append to prompt for grounded generation.
5. *Why RAG if the LLM was trained on the web?* Fresh/private/specific knowledge, memory refresh, reduced hallucination, no retraining.
6. *How to choose k in RAG?* Larger k improves recall but costs context/latency and adds noise; tune.
7. *Quantization vs distillation?* Quantization shrinks numeric precision of same model (cheap, uncontrolled); distillation trains a new smaller model from a teacher (costly, controllable).
8. *Distillation loss?* Weighted mix of teacher-matching (soft targets) and ground-truth loss.
9. *Why can pruning fail?* Magnitude is a weak importance proxy; sparsity may not speed up hardware.

**Quick revision points**
- TTS: fixed model, more inference compute (CoT, ToT, search, RAG).
- CoT: step-by-step; ToT: branching + evaluator + pruning.
- RAG: retriever + generator; top-k; fresh knowledge; conditioning reduces entropy.
- Compression: quantize, prune, low-rank, distill (distillation best control, extra cost).

## Lec 62 — Evaluation, Benchmarking, and Impact of Foundation Models

### Why benchmarking is hard
- Generative models produce *new* content that doesn't fit a fixed class, so classic metrics (accuracy, F1) don't directly apply. Everyone (small labs to trillion-dollar firms) needs a framework: "what is the measure of progress?" Before training starts, teams first agree on what they will evaluate on.

### Approaches
1. **Static benchmark datasets**: fix well-studied datasets and compute metrics. Examples: MMLU (massive multitask language understanding), BIG-bench, GSM8K (grade-school math), HumanEval (code), factual QA, speech QA. Metrics: F1, BLEU, perplexity, accuracy, FID for images.
   - Pros: cheap, reproducible, comparable across models/sizes/latencies.
   - Cons: **saturation** (models near ceiling; further gains meaningless); **test-set contamination** (benchmark text leaks into pre-training via blogs, papers, videos even if explicitly filtered); **overfitting to benchmarks** - "if you look at test data more than three times it is training data"; may not reflect real behaviour.
2. **Human evaluation**: raters compare response A vs B (binary preference) or score on Likert scales for helpfulness, correctness, style, safety, UX.
   - Pros: captures real human preferences, good for chat quality, summarisation, reasoning, explanations.
   - Cons: slow (weeks/months), expensive, subjective -> needs many raters to average out inter-rater variability.
   - **Chatbot/LM Arena**: crowdsourced anonymous pairwise battles, ratings updated continuously (Elo/Bradley-Terry-style score).
3. **LLM-as-a-judge**: a strong model scores/compares outputs - scalable and cheap, but circular (models evaluating models to improve models), judge biases (verbosity, position, self-preference). Design choice: how much to trust LLM judge vs humans.
4. **Agentic / multi-step task evaluation**: e.g., debugging code (find error type - runtime/logic/syntax - fix, rerun, repeat, new bugs appear), web navigation, multi-step reasoning. Outcome is directly checkable ("does the code run?"), plus metrics: time, cost, complexity. Closer to real use. Cons: complex to set up per domain, environment/workflow engineering.
5. **Safety and alignment benchmarking**: toxicity, hate, harassment, privacy, **jailbreaking** (prompts that bypass safety filters; cat-and-mouse as models are updated), red-teaming (human teams and automated attack generators), curated stress-test sets. Safety teams are as large as post-training/eval teams; releases delayed months for safety; one unsafe/abusive output destroys trust far more than a wrong image. Reveals failure modes accuracy metrics miss.

| Method | Strength | Weakness |
|---|---|---|
| Static benchmarks | cheap, reproducible | saturated, contaminated |
| Human eval | true preference | slow, costly, subjective |
| Arena | large-scale, live | self-selected users, style bias |
| LLM-as-judge | scalable | circular, biased |
| Agentic tasks | realistic | hard to set up |
| Safety/red-team | critical for deployment | adversarial, evolving |

### Impact and reflection
- Foundation models now match/beat best non-foundation models even on traditional ML tasks (classification, etc.).
- Shift in how we consume multimedia: instead of static documents/audio/video/images/CT/MRI, users **interact** by prompting - summarise, query, extract, find similar, transcribe, interpret.
- Scaling behaviour still not fully understood; much ground remains.
- Course wrap-up: deep nets, CNNs, RNNs, autoencoders, loss functions, then transformers, LLMs, diffusion.

### Pitfalls
- Reporting only accuracy on public benchmarks; ignoring contamination.
- Using the same LLM family as generator and judge.
- Ignoring safety evals or inter-rater agreement.
- Mistaking benchmark saturation for solved problem.

**Interview Q&A**
1. *Why is evaluating LLMs hard?* Open-ended outputs, no single ground truth, subjective quality, benchmarks saturate/leak.
2. *What is test-set contamination and how to mitigate?* Benchmark data in training corpus; mitigate via decontamination (n-gram overlap), private/held-out/dynamic benchmarks, new evals.
3. *What is benchmark saturation?* Top models near-ceiling, so the benchmark no longer discriminates.
4. *Pros/cons of LLM-as-judge?* Cheap/scalable vs biased/circular; calibrate with human labels, randomise position.
5. *How does LM Arena work?* Anonymous pairwise human votes aggregated into Elo/BT ranking.
6. *What is jailbreaking and red-teaming?* Bypass safety guardrails vs adversarial testing to find such failures.
7. *What metrics for generation?* Perplexity, BLEU/ROUGE, FID for images, task success, human preference win-rate.
8. *Why agentic benchmarks?* They measure end-to-end task completion, closer to real use.
9. *Inter-rater agreement?* Measure (e.g., Cohen's kappa) to ensure human judgments reliable.

**Quick revision points**
- 5 evaluation families: static, human, LLM-judge, agentic, safety.
- Saturation + contamination undermine static benchmarks.
- Human eval = slow/subjective; Arena = crowdsourced pairwise.
- Safety evals gate model releases; jailbreaks evolve.
- Foundation models changed multimedia into interactive/promptable content.

## Lec 63 — LLMs Demo (TA Tutorial)

*Hands-on session (notebook, Google Colab-friendly). Notes capture concepts, workflow, design choices and lessons only; no code.*

### Workflow and what was demonstrated
1. **Using a pretrained LLM (Mistral-7B)**: load tokenizer (+ padding token) and model, move to GPU, put model in **eval mode** (no gradients, lower memory), write a helper that takes a prompt and max-new-tokens and returns a response. Asked 10 questions across domains (arithmetic, science, geography, history, CS/programming, simple reasoning). Evaluated with **ROUGE** (lexical overlap, tolerant to small wording changes): 9/10 correct; only an arithmetic question failed. Lesson: a 7B model shows broad cross-domain "foundational" ability, but arithmetic is a weak spot.
2. **Masked language modeling (MLM)**: use a pretrained masked LM to fill "The capital of France is [MASK]" - top-5 probabilities (Paris dominant). For vague sentences ("Deep learning models are very [MASK]") many plausible words with close probabilities (popular, effective, complex...); imperfect predictions (e.g., "[MASK] institute in India" gives medical/management above technical) show it's a probabilistic semantic model. MLM over internet-scale corpora = how semantics/knowledge is acquired (BERT-style; also used in pre-training encoders).
3. **Next-token prediction (causal LM)**: GPT-2 given "The theory of transformers in deep learning ..." outputs a probability distribution over next tokens; autoregressive generation up to a max-token limit; small model produces fluent but factually unreliable text (hallucination). Decoder-only models = masking only at the end (causal).
4. **Tokenization**: tokens are words/subwords; subwords repeat across words so vocabulary stays bounded, whereas word-level vocab explodes and has unseen words. Compared GPT-2 vs BART tokenizers on "internationalization", "non-communicable diseases", institute names, a Hindi word, "Bengaluru": different models split differently (e.g., BART vs GPT-2 differences; Hindi split into characters/few merges; "Bengaluru" into pieces like B, eng, al, uru or Bengal + uru) but all aim at reusable subwords.
5. **Decoding strategies (GPT-2)**: greedy (do_sample=false; deterministic, repetitive loops like "the new language is called language"), temperature sampling (T=1 more diverse and semantic; T in 0.3 to 1.5; very high -> incoherent noise), **top-k** (k = 5, 20, 50; drop near-zero tail), **top-p** (cumulative probability e.g. 0.9, typical; variable candidate set size - behaves like k=5 when top-5 sums to 0.9, k=10 when flatter). Temperature only matters when sampling is on.
6. **Supervised fine-tuning with LoRA** (instruction tuning): LoRA updates a low-rank approximation of weight matrices -> only ~1% of parameters trained, so even small GPUs fine-tune 7-8B models. Steps: build (instruction, response) dataset, format examples, tokenize, set LoRA config (rank + few hyperparameters), build dataloader and optimizer, train a few epochs while logging loss, compare output before vs after. With ~5 examples nothing is truly learned (demo only) - needs large datasets.
7. **Preference modeling / alignment (RLHF idea, DPO data format)**: preference dataset of (prompt, **chosen**, **rejected**), e.g., definition of LLM (correct vs wrong), "what to do when you don't know" (admit uncertainty is chosen over confident guess), supervised fine-tuning explained correctly vs incorrectly. Train a **reward model** on chosen vs rejected; after training, score(chosen) > score(rejected) (e.g., -4.02 vs -4.05 in the toy). Reason for polite, safe chatbot behaviour: human values enter via reward-based post-training.
8. **In-context learning (Qwen-2.5-3B, greedy)**: define a new arbitrary task - label even numbers "foo" and odd "bar" (counter-intuitive labels). Zero-shot on 18 -> wrong ("bar"; model can't know the rule). Few-shot with a handful of labeled examples in the prompt (2->foo, 7->bar, 12->foo, ...) -> correct "foo" with **no weight update**. Lesson: ICL needs no fine-tuning or extra GPU training; the model infers the mapping from examples (works when new task relates to pretrained abilities).

### Design choices and hyperparameters to remember
- Model size vs hardware: 7B inference in fp16 on GPU; Colab-friendly small models (GPT-2, Qwen 3B).
- Decoding: max_new_tokens, do_sample, temperature, top_k, top_p (typical top_p about 0.9).
- LoRA: rank r, alpha, target modules; ~1% trainable params.
- Evaluation: ROUGE for lexical matching; scoring reward margins.

### Lessons / pitfalls
- ROUGE is lexical; synonym answers may be marked wrong, and correctness of numbers is not captured.
- Small models hallucinate fluently.
- Greedy decoding loops.
- Fine-tuning on tiny data does not generalise.
- ICL zero-shot fails for arbitrary conventions; few-shot fixes it.

**Interview Q&A**
1. *Difference between MLM and causal LM?* MLM predicts masked tokens bidirectionally (encoder); causal LM predicts next token left-to-right (decoder).
2. *Why use model.eval() and no_grad at inference?* Disables dropout/gradient tracking, saves memory.
3. *What does temperature do?* Scales logits; higher = more random; only used with sampling.
4. *Why top-p over top-k?* Adapts candidate count to distribution shape; fixed k may include junk or cut valid options.
5. *Why can a 7B model be fine-tuned on a small GPU?* LoRA trains ~1% of parameters; optimizer states shrink.
6. *How is a reward model trained from preferences?* Pairwise loss pushing score(chosen) above score(rejected).
7. *Show in-context learning without weight updates.* Few-shot labels in prompt let the model infer new mappings; zero-shot fails.
8. *Why subword tokenization?* Bounded vocab, no OOV, shared morphology across words.
9. *What does ROUGE measure?* N-gram/LCS overlap with reference text.

**Quick revision points**
- Pipeline in demo: pretrained LLM -> MLM -> next-token -> tokenization -> decoding -> LoRA SFT -> reward model -> ICL.
- Greedy loops; T and top-p add diversity; top-p ~0.9 typical.
- LoRA ~1% params. ICL = 0 weight updates.
- Preference data = (prompt, chosen, rejected).

## Lec 64 — Diffusion Models for Generative Modelling

### Big picture
- **Idea**: If you have a *controlled* way to turn structured data (an image) into noise (forward process), you can learn the **reverse** (noise -> structure) and generate new images by starting from pure noise. Contrast with GANs, which map noise to images in one shot via an adversarial game. Key early paper: Denoising Diffusion Probabilistic Models (DDPM, UC Berkeley, Ho et al.).
- Name "diffusion": like a drop of impurity spreading through a liquid, high concentration gradually spreads out; signal structure gradually dissolves into noise.

### Forward (noising) process - fixed, no learning
- Markov chain over T steps (hundreds to thousands): q(x_t | x_{t-1}) = N( sqrt(1 - beta_t) x_{t-1}, beta_t I ), beta_t in (0,1) a **variance (noise) schedule**.
- Define alpha_t = 1 - beta_t, alpha_bar_t = product_{s<=t} alpha_s. **Closed form** for any step directly from x_0:
  x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) epsilon, epsilon ~ N(0, I).
- As t grows, alpha_bar_t -> 0: signal contribution decays exponentially, noise dominates; x_T ~ N(0, I) (pure noise).
- Closed form lets training sample any t without simulating the chain.

### Reverse (denoising) process - learned
- Joint p_theta(x_0:T) = p(x_T) * product_t p_theta(x_{t-1} | x_t), with p(x_T) = N(0,I).
- Because forward steps are small Gaussians, the reverse conditional is also Gaussian: p_theta(x_{t-1}|x_t) = N( mu_theta(x_t,t), Sigma_theta(x_t,t) ).
- **Practical parameterization: predict the noise epsilon_theta(x_t, t)** rather than the mean or clean pixels (better behaved); mu_theta = (1/sqrt(alpha_t)) ( x_t - (beta_t / sqrt(1 - alpha_bar_t)) epsilon_theta(x_t,t) ); variance usually fixed. Sampling: start x_T ~ N(0,I); for t = T..1 compute mean, add Gaussian noise (sigma_t z), get x_{t-1}; end with x_0.
- Derivation via variational bound (ELBO) simplifies to a **simple MSE loss**:
  L = E_{x_0, t, epsilon} || epsilon - epsilon_theta( sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) epsilon, t ) ||^2
  with x_0 from data, t ~ Uniform{1..T}, epsilon ~ N(0,I).
- Network: **U-Net** originally; **diffusion transformers (DiT)** / transformer encoder-decoders also used. Takes noisy x_t (plus time embedding) and predicts noise. Stable to train (regression loss), unlike GANs.
- Connection: epsilon_theta implicitly learns the score (gradient of log density) -> score-based/Langevin viewpoint.

### Training summary
Pick clean image -> pick random t -> add known noise -> network predicts noise -> MSE vs true noise -> backprop. Repeat over dataset.

### Conditional generation / Text conditioning
- Unconditional diffusion generates "dataset-like" images only; want fine control (prompts like "a robot painting a canvas").
- Naive approach: encode text to embedding and feed to denoising network (e.g., via **cross-attention**). Limitation: poor instruction following on complex prompts (may produce canvas or robot but not their relation), and works in high-dimensional pixel space.

### Latent diffusion / Stable Diffusion
- Use a **VAE**: encoder maps image -> latent z (VAE predicts mean and variance of a Gaussian latent; loss = reconstruction + KL), decoder maps latent -> image.
- Do the **whole diffusion (forward and denoising) in latent space**, conditioned on **text embeddings from an LLM/text encoder** (e.g., CLIP) injected via cross-attention in the denoising U-Net/transformer; after denoising, VAE decoder maps z_0 back to pixels. All earlier diffusion math unchanged.
- Example: "cute golden retriever puppy wearing a red bandana, sitting in sunlit park at sunset" - intermediate denoising steps are gradually more aligned; final decode gives the image.
- Name "stable" comes from Stability AI.
- Why latent is better: pixel space very high-dim (256x256 = 65k pixels) vs a few hundred/thousand latent dims -> faster training/inference, cheaper conditioning, less memory, easier alignment of text with fewer degrees of freedom. De facto for image generation (~2022 onward).

| | Pixel-space diffusion | Latent diffusion |
|---|---|---|
| Space | pixels | VAE latent |
| Cost | high | much lower |
| Conditioning | harder | efficient (cross-attention) |
| Extra parts | none | VAE enc/dec + text encoder |

### Diffusion vs GAN (vs VAE)
| | GAN | Diffusion | VAE |
|---|---|---|---|
| Training | adversarial minimax, unstable, mode collapse | simple MSE, stable | ELBO, stable |
| Sampling | one forward pass (fast) | iterative T steps (slow) | one pass |
| Sample quality | high, less diverse | very high + diverse (best FID) | blurrier |
| Likelihood | implicit | approximate/variational | approximate |

### Applications
Text-to-image, video, 3D, audio/speech, medical imaging, data augmentation/synthetic data, robotics, game assets, graphic design, fashion/virtual try-on, interior design, VFX/media, e-commerce (ads, product 3D/video). Quality measured by **FID** (Frechet Inception Distance).

### Pros / Cons
- Pros: stable training, high fidelity and diversity, flexible conditioning, scales.
- Cons: slow iterative sampling (many network evaluations; mitigated by DDIM, distillation, fewer steps), compute heavy, fine details (hands, text) can fail.

### Pitfalls
- Predict noise vs predict image confusion; forget time-step conditioning.
- Confusing forward (fixed) with reverse (learned).
- Thinking stable diffusion works on pixels.

**Interview Q&A**
1. *Explain diffusion models.* Fixed forward process gradually adds Gaussian noise; network learns to reverse it step by step; generation starts from noise.
2. *Closed-form forward step?* x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) epsilon.
3. *What does the network predict and what is the loss?* The added noise; MSE between true and predicted noise.
4. *Why predict noise instead of the clean image?* Easier, stable target, equivalent to mean prediction, links to score matching.
5. *Why latent diffusion?* Compute/memory efficiency, easier conditioning; VAE compresses perceptually.
6. *How is text injected?* Text encoder embeddings via cross-attention in the denoiser (and classifier-free guidance).
7. *Diffusion vs GAN?* Stable training, better coverage vs fast one-shot sampling.
8. *Why is sampling slow and how to speed up?* Hundreds of sequential steps; use DDIM, fewer steps, distillation, latent space.
9. *Why name 'diffusion'?* Physical diffusion analogy; Markov chain of gradual noise.
10. *What is the noise schedule?* beta_t sequence (linear/cosine) controlling how fast signal is destroyed.

**Quick revision points**
- Forward: fixed Gaussian Markov chain; closed form via alpha_bar.
- Reverse: learned Gaussian; predict noise; loss = MSE.
- U-Net/DiT backbone; time-step conditioning.
- Latent diffusion = VAE + diffusion in latent + text conditioning (stable diffusion).
- Diffusion: stable, slow sampling; GAN: fast, unstable.

## Lec 65 — GANs and Diffusion Models Demo (TA Tutorial)

*Hands-on session; notes summarize concepts, workflow, hyperparameters and lessons only (no code).*

### GAN recap
- Goal: learn a **generator** whose samples are indistinguishable from real data x ~ p_data. Latent z ~ p_z (Gaussian or uniform); generator G_theta(z) -> fake x~; implicit distribution p_g. Sampling = draw z, compute G(z).
- **Discriminator** D_phi(x) in [0,1] = probability x is real.
- **Minimax objective** (Goodfellow et al.): min_G max_D  E_{x~p_data}[ log D(x) ] + E_{z~p_z}[ log(1 - D(G(z))) ].
- Training alternates: update D with G fixed, then G with D fixed. At equilibrium p_g = p_data and D(x) = 0.5 everywhere.
- Difficulties: minimax saddle-point optimisation, **mode collapse**, training instability, **vanishing generator gradients** (when D is too strong; hence non-saturating generator loss).

### GAN demo (MNIST)
- Data: MNIST (60,000 training images, 28x28 flattened to 784), normalised, loaded in batches.
- **Generator**: MLP from latent dimension up to 784 using linear layers + LeakyReLU, output scaled image. **Discriminator**: MLP from 784 down to 1 with sigmoid output (0 = fake, 1 = real).
- Loss: **binary cross-entropy** for both; **Adam** optimizers with learning rate hyperparameters.
- Per iteration: discriminator step - loss on real batch (label 1) + loss on generated batch (label 0), summed and backpropagated; then generator step - generate fakes, pass through D, compute loss with **real labels (1)** (generator wants D to say real), backprop only generator. Alternating optimisation.
- Observations: epoch 0 images are noise; by ~5 epochs recognisable digits (eights, nines) - crude with simple MLPs; larger/convolutional networks give better results.
- **2D toy demo**: real data = mixture of Gaussians arranged on a circle; generator starts as a blob of Gaussian noise and progressively moves to cover the mixture components - good for visualising distribution matching (and possible mode dropping).

### Diffusion recap (same math as Lec 64)
- Forward q(x_t|x_{t-1}) = N(sqrt(1-beta_t) x_{t-1}, beta_t I); alpha_t = 1 - beta_t, alpha_bar_t = prod alpha; x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) eps.
- Reverse: learn p_theta(x_{t-1}|x_t) Gaussian; fix variance, **network eps_theta(x_t, t) predicts noise**.
- Training: sample x_0, t ~ Uniform(1..T), eps ~ N(0,I); build x_t; minimise MSE(eps, eps_theta). Very **stable** vs GAN.
- Links to **score matching**: eps_theta learns gradient of log density; reverse diffusion = following Langevin-style score from noise to data.
- Comparison: GAN = one-shot noise-to-image via adversarial game; diffusion = many-step iterative denoising. Both start from Gaussian noise at sampling time.

### Diffusion demo (DDPM on MNIST)
- Hyperparameters: number of timesteps T, beta schedule (beta_1 to beta_T; small, controls smoothness), epochs, learning rate.
- Step 1: implement the forward sampling function (q-sample), visualise columns of digits progressing to pure Gaussian noise.
- Step 2: small **CNN** taking x_t and timestep t, predicting noise; MSE loss; train a few epochs.
- Step 3: reverse sampling loop from pure noise through T steps. Result from the tiny CNN: rough, digit-like but not very realistic - a **U-Net** and longer training give much better images and remain easy to train.

### Stable Diffusion demo (Hugging Face diffusers, concepts)
- Architecture: image -> **encoder** -> latent z; diffusion in latent space (z -> z_T noise), **U-Net** predicts noise in reverse; **decoder** gives image. Conditioning network (text embeddings, semantic maps, or other images) concatenated/cross-attended -> text-to-image.
- **Guidance scale** (classifier-free guidance scale): controls how strongly output follows the prompt. Tried values ~0, 3, 7.5, 12: low scale ignores specifics (no cinematic lighting); high scale follows prompt strongly (very prompt-faithful; too high can over-saturate / reduce diversity). Typical default ~7.5.
- **Negative prompts**: specify what to avoid ("blurry, low quality, distorted, watermark, text, ugly, deformed"); more comprehensive negative prompts clearly raised image quality; also can exclude content (fruits but no apples/oranges).
- Prompts used: "classroom of students learning about diffusion models, digital art, 4K"; "futuristic city built out of data and code, cinematic lighting"; portrait ultra detailed.
- **Limitations shown**: "photo of a human palm facing the camera" gave wrong finger counts/sizes, merged fingers, wrong pose - fine anatomical structure and exact counts remain hard; good overall quality hides failure to model the true distribution of specifics. Open research direction.

### Comparison table (from demos)
| | GAN | Diffusion (DDPM) |
|---|---|---|
| Networks | G + D, alternating | one denoiser (CNN/U-Net) |
| Loss | BCE adversarial | MSE on noise |
| Stability | fragile, mode collapse | very stable |
| Sampling | single pass | T iterative steps |
| Conditioning | possible (cGAN) | strong (text via cross-attn, guidance) |

### Lessons
- Alternating G/D steps, labels (real=1, fake=0; generator trained with real labels).
- Monitor generated samples each epoch since loss curves are uninformative for GANs.
- Simple MLP/CNN networks teach principles, not SOTA quality; scale + U-Net + big data gives SOTA.
- Prompt engineering matters: guidance scale and negative prompts are cheap quality controls.

**Interview Q&A**
1. *Write the GAN objective and explain it.* min_G max_D E[log D(x)] + E[log(1-D(G(z)))]; D classifies, G fools.
2. *What is the optimal discriminator and equilibrium?* D*(x)=p_data/(p_data+p_g); at equilibrium p_g=p_data and D=0.5; value = -log 4 (JS divergence minimised).
3. *Why are GANs hard to train?* Minimax saddle points, mode collapse, vanishing gradients, sensitivity to hyperparameters.
4. *How do you train the generator step in code-less terms?* Freeze D, feed fakes, label them as real, minimise BCE (non-saturating loss).
5. *What does the diffusion network predict and why is training stable?* Noise epsilon; plain MSE regression, no adversary.
6. *Compare GAN and diffusion sampling cost.* GAN 1 forward pass; diffusion T passes (slow) unless accelerated.
7. *What is classifier-free guidance scale?* Interpolates/extrapolates between unconditional and conditional predictions to strengthen prompt adherence; higher = more faithful, less diverse.
8. *What are negative prompts?* Conditioning that steers generation away from unwanted attributes.
9. *Typical failure modes of diffusion image models?* Hands/fingers, text rendering, counting, spatial relations.
10. *Why use a U-Net with timestep embedding?* Multi-scale features, skip connections for dense noise prediction; timestep tells noise level.

**Quick revision points**
- GAN: min-max, BCE, alternating updates, D=0.5 at equilibrium, mode collapse.
- DDPM: forward closed form, predict noise, MSE, T steps sampling.
- Stable Diffusion: VAE latent + U-Net + text conditioning; guidance scale ~7.5; negative prompts.
- Known weaknesses: fine anatomy (hands), instability of GANs, slow diffusion sampling.

---

