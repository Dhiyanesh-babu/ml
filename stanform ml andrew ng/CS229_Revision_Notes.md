# Stanford CS229: Machine Learning (Andrew Ng, Autumn 2018) — Revision Notes

Source: YouTube playlist PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU (21 videos, in playlist order; Lec 09 is the Learning Theory discussion section). Items marked **(+)** are extra revision info added beyond the lecture.

## Contents
- Lec 01: Course Introduction & Overview of Machine Learning
- Lec 02: Linear Regression, Gradient Descent & the Normal Equations
- Lec 03: Locally Weighted Regression, Probabilistic View of Linear Regression, Logistic Regression & Newton's Method
- Lec 04: Perceptron, Exponential Family, Generalized Linear Models & Softmax Regression
- Lec 05: Generative Learning, Gaussian Discriminant Analysis & Naive Bayes
- Lec 06: Laplace Smoothing, Naive Bayes Event Models, ML Project Advice & Optimal Margin Classifier
- Lec 07: SVMs, Representer Theorem & Kernels
- Lec 08: Bias-Variance, Regularization, Train/Dev/Test Splits, Cross-Validation & Feature Selection
- Lec 09: Learning Theory (Section): Bias-Variance, ERM, Uniform Convergence, VC Dimension
- Lec 10: Decision Trees & Ensemble Methods (Bagging, Random Forests, Boosting)
- Lec 11: Introduction to Neural Networks
- Lec 12: Backpropagation & Improving Neural Networks
- Lec 13: Debugging ML Models & Error Analysis
- Lec 14: Clustering (k-means), Mixture of Gaussians & the EM Algorithm
- Lec 15: EM Convergence & Factor Analysis
- Lec 16: PCA (Principal Component Analysis) & Intro to ICA
- Lec 17: ICA (Density Derivation & MLE) and Intro to Reinforcement Learning / MDPs
- Lec 18: Value Functions, Bellman Equations, Value & Policy Iteration
- Lec 19: Continuous-State MDPs, Model/Simulator Learning & Fitted Value Iteration
- Lec 20: MDP Generalizations, Finite-Horizon MDPs & LQR (Linear Dynamical Systems)
- Lec 21: RL Debugging & Diagnostics, Policy Search (REINFORCE), Course Wrap-up

---

## Lec 01: Course Introduction & Overview of Machine Learning
### Key ideas
- **Logistics (brief)**: CS229 is the most mathematical of Ng's ML courses (CS229A = applied/flipped, CS230 = deep learning). Assignments in Python/NumPy (4 problem sets), take-home midterm, open-ended group project (1-3 people; 4 judged more strictly). Discuss homework with friends but write solutions yourself.
- **Prerequisites**: basic CS (Big-O, stacks, queues, trees), probability (random variable, expectation, variance), linear algebra (matrix/vector products, eigenvectors helpful).
- **Definitions of ML**
  - Arthur Samuel (1959): field of study that gives computers the ability to learn **without being explicitly programmed**. His checkers program learned by self-play and ended up beating its author.
  - Tom Mitchell: a program **learns from experience $E$ with respect to task $T$ and performance measure $P$ if its performance on $T$, measured by $P$, improves with $E$**. Checkers: $E$ = games played against itself, $T$ = playing checkers, $P$ = probability of winning the next game.
- **Five topic areas of the course**: (1) supervised learning, (2) learning theory / ML strategy, (3) deep learning, (4) unsupervised learning, (5) reinforcement learning.

#### 1. Supervised learning
- Training data has inputs $x$ **and** labels $y$; goal is to learn a mapping $x \to y$ so that new $x$ gets a good prediction. Most of the recent economic value of ML comes from supervised learning.
- **Regression**: $y$ is continuous (e.g. house price vs size). Fit a line, quadratic, etc.; choosing among models (manual or automatic) is a major theme.
- **Classification**: $y$ is discrete. Binary: $y\in\{0,1\}$ (tumor malignant vs benign). Multiclass: $y \in \{1,\dots,K\}$ (e.g. 5 cancer types). Still classification whenever output is discrete.
- Inputs are usually **multi-dimensional**: $x\in\mathbb{R}^n$ (tumor size, age, clump thickness, cell-size uniformity, cell shape, adhesion...). Real problems have too many features to plot.
- Plotting convention for classification: collapse $y$ and draw $\circ$ for negatives and $\times$ for positives; a learned linear boundary separates them (logistic regression, next week).
- **Support Vector Machines + kernels** let you use an *infinite-dimensional* feature vector while still computing efficiently (covered later).
- Example: ALVINN (CMU, Pomerleau) self-driving car. Input $x$ = camera image (10 fps, downscaled grayscale); label $y$ = human's steering direction. A neural net trained by backpropagation/gradient descent initially outputs a diffuse "smear" over steering directions, then sharpens to mimic the human. Supervised regression/classification on steering.

#### 2. Learning theory / ML strategy
- Two teams using the *same* algorithm can differ hugely in effectiveness. Skilled practitioners are **strategic**: decide whether to collect more data, try another algorithm, use bigger compute, change architecture, etc.
- Goal: turn "black magic / tribal knowledge" into a **systematic engineering process** (analogy: run a profiler before optimizing code instead of guessing). A learning algorithm almost never works the first time; debugging method determines speed.
- Ng's free draft book "Machine Learning Yearning" covers these engineering principles.

#### 3. Deep learning
- Subset of ML (neural networks) advancing very rapidly; the course covers basics of how to train a neural network.

#### 4. Unsupervised learning
- Only inputs $x$, **no labels** $y$; find interesting structure in the data.
- **Clustering** (e.g. k-means): Google News grouping articles on the same story, genetic microarray data, organizing compute clusters, social-network communities, **market segmentation**, galaxy grouping in astronomy.
- Unsupervised learning is broader than clustering. **Cocktail party problem**: several microphones record overlapping voices, separate individual speakers with **ICA (Independent Components Analysis)**; no labels needed.
- **Word embeddings / analogies** learned from raw internet text: man : woman :: king : queen; Tokyo : Japan :: Washington DC : USA.

#### 5. Reinforcement learning (RL)
- Used when the optimal behavior is unknown and cannot be labeled, e.g. flying a helicopter, legged robots climbing obstacles.
- The agent acts; a **reward signal** says "good" or "bad" (dog-training analogy). The algorithm learns a control policy that gets more reward over time (more good, fewer bad outcomes, e.g. crashes penalized).
- Famous for games (Atari, AlphaGo) but also making progress in robotics and logistics optimization.

### Worked example
- **Supervised learning on housing**: data points $(x^{(i)}, y^{(i)})$ = (size in sq ft, price). Fit a line $h(x)=\theta_0+\theta_1x$, then predict the price of a 1250 sq ft house by reading off the line. This is regression because price is (effectively) continuous.
- **Same pipeline as classification**: replace price by $y\in\{0,1\}$ (malignant?) with features (tumor size, age); output the predicted class or its probability.

### ML connection
- This lecture is the map of the course: Lec 2-4 (linear/logistic regression, GLMs) start supervised learning; later lectures cover generative models, SVMs/kernels, learning theory (bias-variance, regularization), deep learning, unsupervised learning (k-means, EM, ICA, PCA) and RL.
- Decision rule of thumb: **labels available** -> supervised; **no labels, want structure** -> unsupervised; **sequential decisions with reward feedback** -> RL.
- (+) Supervised vs unsupervised differ only in whether the training set is $\{(x^{(i)},y^{(i)})\}$ or $\{x^{(i)}\}$; RL data is generated by the agent's own actions, with reward instead of labels.

### Quick recall
**Q:** State Samuel's and Mitchell's definitions of ML. **A:** Samuel: ability to learn without being explicitly programmed. Mitchell: program learns from experience $E$ on task $T$ with measure $P$ if performance on $T$ (by $P$) improves with $E$.
**Q:** Regression vs classification? **A:** Regression predicts a continuous $y$; classification predicts a discrete $y$ (2 or $K$ classes).
**Q:** What defines supervised vs unsupervised learning? **A:** Supervised data has labels $(x,y)$ and learns $x\to y$; unsupervised has only $x$ and finds structure (clusters, sources, embeddings).
**Q:** Name two unsupervised examples. **A:** Clustering (k-means, market segmentation, news grouping) and ICA for the cocktail party problem; also learning word analogies from raw text.
**Q:** Why is RL used for helicopter control? **A:** The optimal control is unknown and cannot be labeled; a reward signal (good/crash) lets the algorithm learn a policy.
**Q:** Why does ML strategy matter? **A:** The choice of what to do next (more data, different model, more compute) determines project success more than the algorithm itself; aim for systematic debugging, not trial and error.
**Q:** How did ALVINN get labeled data? **A:** It recorded camera images together with the human driver's steering direction while driving, then trained a neural net to predict steering from the image.

---

## Lec 02: Linear Regression, Gradient Descent & the Normal Equations
### Key ideas
- **Supervised learning pipeline**: training set $\to$ learning algorithm $\to$ hypothesis $h$; $h$ maps a new input (house size) to a predicted output (price). Key design decisions for any algorithm: how to represent $h$, what cost to minimize, how to optimize.
- **Notation (used all course)**
  - $m$ = number of training examples; $n$ = number of features; $x$ = input features/attributes; $y$ = target/output.
  - $(x^{(i)}, y^{(i)})$ = $i$-th training example (superscript is an index, **not** an exponent). $x^{(i)}_j$ = feature $j$ of example $i$.
  - Convention $x_0=1$ (intercept term), so $x,\theta\in\mathbb{R}^{n+1}$.
  - $:=$ is assignment; $=$ is a statement of equality.
- **Hypothesis (linear regression)**
$$h_\theta(x)=\sum_{j=0}^{n}\theta_jx_j=\theta^Tx$$
  (technically affine because of $\theta_0$). $\theta$ = parameters.
- **Cost function (ordinary least squares)**
$$J(\theta)=\frac12\sum_{i=1}^{m}\big(h_\theta(x^{(i)})-y^{(i)}\big)^2$$
  The $\tfrac12$ is only to cancel the 2 from differentiation. Why squared error rather than absolute/4th power? Justified next lecture by maximum likelihood with Gaussian noise (GLM view).
- **Gradient descent (GD)**: start from some $\theta$ (e.g. $\vec 0$), repeatedly step in the direction of steepest descent. Intuition: stand on a hill, look around, take a small step downhill, repeat.
$$\theta_j := \theta_j-\alpha\frac{\partial}{\partial\theta_j}J(\theta)\quad\text{(simultaneously for all } j=0..n)$$
  - $\alpha$ = learning rate. Gradient points uphill, so subtract it (check: $J=\theta^2$ at $\theta=1$ has derivative $2>0$; you must decrease $\theta$).
  - For a single example: $\frac{\partial J}{\partial\theta_j}=(h_\theta(x)-y)\,x_j$.
  - **Batch GD (LMS rule)**: repeat until convergence
$$\theta_j := \theta_j-\alpha\sum_{i=1}^{m}\big(h_\theta(x^{(i)})-y^{(i)}\big)x^{(i)}_j$$
  - Different initializations can land in different local minima for general $J$; but for linear regression $J$ is a **convex quadratic bowl** (contours are ellipses; steepest-descent direction is orthogonal to contours), so there is a single global minimum and GD converges to it.
- **Choosing $\alpha$**
  - Too large: overshoots, $J$ may diverge (if $J(\theta)$ increases, $\alpha$ is too big). Too small: very slow.
  - Practical: scale features to roughly $[-1,1]$, start with $\alpha\approx0.01$, try values on a multiplicative (doubling/tripling) scale, pick the one that decreases $J$ fastest. Largely empirical.
- **Batch vs stochastic GD**
  - *Batch*: each update scans all $m$ examples; slow for huge $m$ (millions+).
  - *Stochastic (SGD)*: loop over examples; for each $i$ update all $j$ using just that example:
$$\theta_j := \theta_j-\alpha\big(h_\theta(x^{(i)})-y^{(i)}\big)x^{(i)}_j$$
    Noisy, zig-zag path that heads toward the minimum on average; it **never exactly converges**, it oscillates around it. Still gives good parameters and far faster progress on big data.
  - Fix oscillation: **slowly decrease $\alpha$** over time. Stop by monitoring $J(\theta)$ and halting when it plateaus.
  - **Mini-batch GD** (e.g. 100 examples per step) is the practical middle ground (covered in CS230).
  - Ng's rule: small dataset (hundreds-thousands) $\to$ batch GD (one less thing to tune); large dataset $\to$ SGD / mini-batch.
- **Normal equations**: closed-form global optimum, only for (plain) linear regression.
  - **Design matrix** $X\in\mathbb{R}^{m\times(n+1)}$ with rows $(x^{(i)})^T$; $y\in\mathbb{R}^m$. Then $X\theta-y$ is the vector of residuals and
$$J(\theta)=\tfrac12(X\theta-y)^T(X\theta-y).$$
  - Set the gradient to zero:
$$\nabla_\theta J=X^TX\theta-X^Ty=0\;\Rightarrow\;X^TX\theta=X^Ty\;\Rightarrow\;\boxed{\theta=(X^TX)^{-1}X^Ty}$$
  - **Matrix calculus facts used**: for $f:\mathbb{R}^{p\times q}\to\mathbb{R}$, $\nabla_Af(A)$ is the matrix of $\partial f/\partial A_{ij}$. Trace $\mathrm{tr}A=\sum_iA_{ii}$ (square $A$); $\mathrm{tr}A=\mathrm{tr}A^T$; $\mathrm{tr}AB=\mathrm{tr}BA$; $\mathrm{tr}ABC=\mathrm{tr}CAB$ (cyclic); $\nabla_A\mathrm{tr}(AB)=B^T$; $\nabla_A\mathrm{tr}(AA^TC)=CA+C^TA$.
  - If $X^TX$ is **non-invertible**, features are linearly dependent (e.g. a duplicated feature). Use the pseudo-inverse, but better: find and remove the redundant features.
  - (+) Cost: forming and inverting $X^TX$ is roughly $O(mn^2+n^3)$, so for very large $n$ iterative methods (GD) win. Normal equations need no $\alpha$ and no iteration.

### Worked example
- **Housing data (Portland, $m=49$)**: features $x_1$=size (sq ft), $x_2$=#bedrooms, $y$ = price ($1000s); first row $x^{(1)}=(1,2104,\cdot)$ with price 400. $h(x)=\theta_0+\theta_1x_1+\theta_2x_2$, so $n=2$ and $\theta\in\mathbb{R}^3$.
- **Initialization $\theta=\vec 0$**: hypothesis is the flat line $h(x)=0$. Each GD step rotates/shifts the line to fit the data better until $J$ stops decreasing.
- **Gradient derivation (one example)**:
$\frac{\partial}{\partial\theta_j}\tfrac12(h_\theta(x)-y)^2=(h_\theta(x)-y)\cdot\frac{\partial}{\partial\theta_j}\Big(\sum_k\theta_kx_k-y\Big)=(h_\theta(x)-y)\,x_j$ since only the $k=j$ term depends on $\theta_j$. Summing over examples gives the batch rule.
- **(+) Normal-equation derivation steps**: $J=\tfrac12(\theta^TX^TX\theta-\theta^TX^Ty-y^TX\theta+y^Ty)$; using $\nabla_\theta\theta^TA\theta=2A\theta$ (symmetric $A=X^TX$) and $\nabla_\theta b^T\theta=b$ gives $\nabla J=X^TX\theta-X^Ty$.

### ML connection
- Linear regression + GD is the template for most later algorithms: pick $h_\theta$, define a loss, optimize with (stochastic) gradient steps. Logistic regression (Lec 3) and GLMs (Lec 4) reuse the *same-looking* update rule; neural networks use SGD/mini-batch via backprop.
- Squared loss is later shown to equal MLE under Gaussian noise (Lec 3).
- Features can be non-linear transformations ($x^2$, $\sqrt x$, $\log x$) while the model remains linear in $\theta$ (Lec 3), and regularization/feature selection come later.
- Convexity here means no local-optimum worries; this is not true for neural networks.

### Quick recall
**Q:** Write the linear regression hypothesis and cost. **A:** $h_\theta(x)=\theta^Tx$ (with $x_0=1$); $J(\theta)=\tfrac12\sum_i(h_\theta(x^{(i)})-y^{(i)})^2$.
**Q:** Write the batch GD update. **A:** $\theta_j:=\theta_j-\alpha\sum_i(h_\theta(x^{(i)})-y^{(i)})x_j^{(i)}$, updated simultaneously for all $j$.
**Q:** Why does GD on linear regression reach the global minimum? **A:** $J$ is a convex quadratic (bowl), so its only local minimum is the global one.
**Q:** How do you tell $\alpha$ is too large, and how do you pick it? **A:** $J$ increases or diverges. Try values on a multiplicative scale (e.g. 0.01, 0.02, 0.04...) with scaled features and keep the one that lowers $J$ fastest.
**Q:** Batch GD vs SGD tradeoff? **A:** Batch uses all $m$ examples per step: smooth, converges, but slow for big $m$. SGD updates per example: fast, noisy, oscillates near the minimum (shrink $\alpha$ to reduce oscillation).
**Q:** State the normal equation and when $X^TX$ fails to be invertible. **A:** $\theta=(X^TX)^{-1}X^Ty$; fails when features are linearly dependent/redundant (use pseudo-inverse or remove duplicates).
**Q:** Why the $\tfrac12$ in $J$? **A:** Cancels the factor 2 from differentiating the square; it does not change the minimizer.
**Q:** Which facts about trace make the normal equation derivation short? **A:** $\mathrm{tr}AB=\mathrm{tr}BA$, cyclic property, $\nabla_A\mathrm{tr}AB=B^T$, and $\nabla_A\mathrm{tr}AA^TC=CA+C^TA$.

---

## Lec 03: Locally Weighted Regression, Probabilistic View of Linear Regression, Logistic Regression & Newton's Method
### Key ideas
#### Feature choice and locally weighted regression (LWR)
- A straight-line fit may be poor; options: add features ($x^2$, $\sqrt x$, $\log x$) and still use linear regression (linear in $\theta$, non-linear in $x$). A quadratic eventually curves back down, which can be unrealistic. Automatic feature selection comes later.
- **Parametric** algorithm: fixed number of parameters $\theta$, fit once, then training data can be discarded (linear regression). **Non-parametric**: the amount of stored information grows with the training set size (LWR must keep all data).
- **LWR**: to predict at a query point $x$, fit $\theta$ by minimizing a weighted cost, then output $\theta^Tx$:
$$\sum_i w^{(i)}\big(y^{(i)}-\theta^Tx^{(i)}\big)^2,\qquad w^{(i)}=\exp\!\Big(-\frac{(x^{(i)}-x)^2}{2\tau^2}\Big)$$
  - Nearby points get $w\approx1$, far points $w\approx0$, so only a local neighborhood determines the local line. $\theta$ is re-fit **for every query**.
  - The bell shape is *not* a Gaussian density (does not integrate to 1); it is just a convenient kernel. Triangular/compact kernels also used.
  - **Bandwidth $\tau$** is a hyperparameter: too large $\to$ over-smooth (underfit, approaches plain linear regression); too small $\to$ jagged (overfit). You tune it in PS1.
  - Use when: low-dimensional data (n about 2-3), plenty of data, and you do not want to hand-engineer features. Poor at extrapolation (like most models). Cost per query is like solving a normal-equation-type system; large $m$ needs KD-trees etc.

#### Probabilistic interpretation of linear regression (why least squares)
- Assume $y^{(i)}=\theta^Tx^{(i)}+\epsilon^{(i)}$ with $\epsilon^{(i)}\sim\mathcal N(0,\sigma^2)$, **IID** (independent and identically distributed; not exactly true in reality, but a useful approximation). Gaussian noise is justified by the central limit theorem (sum of many small noise sources).
- Equivalent: $p(y^{(i)}\mid x^{(i)};\theta)=\frac1{\sqrt{2\pi}\sigma}\exp\!\big(-\frac{(y^{(i)}-\theta^Tx^{(i)})^2}{2\sigma^2}\big)$, i.e. $y\mid x;\theta\sim\mathcal N(\theta^Tx,\sigma^2)$.
- Notation: the semicolon in $p(y\mid x;\theta)$ means "parameterized by $\theta$" ($\theta$ is a fixed unknown constant, not a random variable; frequentist view).
- **Likelihood** (a function of $\theta$ with the data fixed) vs **probability** (function of data with $\theta$ fixed). Same number, different viewpoint:
$$L(\theta)=\prod_{i=1}^mp(y^{(i)}\mid x^{(i)};\theta)$$
- **Log-likelihood**:
$$\ell(\theta)=m\log\frac1{\sqrt{2\pi}\sigma}-\frac1{\sigma^2}\cdot\frac12\sum_i\big(y^{(i)}-\theta^Tx^{(i)}\big)^2$$
  Maximizing $\ell$ over $\theta$ $\Leftrightarrow$ minimizing $J(\theta)$. **Least squares = MLE under Gaussian IID noise**, independent of $\sigma^2$.
- **Recipe** (reused for everything): (1) assume a form for $p(y\mid x;\theta)$; (2) write the likelihood; (3) take the log; (4) maximize with an optimizer.

#### Logistic regression (binary classification, $y\in\{0,1\}$)
- Why not linear regression for classification: a threshold at 0.5 is very sensitive to far-away points (one extra example shifts the fit and decision boundary a lot), and outputs outside $[0,1]$ make no sense.
- **Hypothesis**: squash $\theta^Tx$ through the **sigmoid/logistic** function
$$h_\theta(x)=g(\theta^Tx)=\frac1{1+e^{-\theta^Tx}},\qquad g(z)=\frac1{1+e^{-z}}\in(0,1),\; g(0)=0.5$$
- **Probabilistic model**: $P(y=1\mid x;\theta)=h_\theta(x)$, $P(y=0\mid x;\theta)=1-h_\theta(x)$. Compact form (Bernoulli trick):
$$p(y\mid x;\theta)=h_\theta(x)^{y}\,(1-h_\theta(x))^{1-y}$$
- **Likelihood / log-likelihood**:
$$L(\theta)=\prod_i h_\theta(x^{(i)})^{y^{(i)}}(1-h_\theta(x^{(i)}))^{1-y^{(i)}}$$
$$\ell(\theta)=\sum_{i=1}^m\Big[y^{(i)}\log h_\theta(x^{(i)})+(1-y^{(i)})\log\big(1-h_\theta(x^{(i)})\big)\Big]$$
- **Batch gradient ascent** (maximize $\ell$, hence $+$ sign):
$$\theta_j:=\theta_j+\alpha\sum_{i=1}^m\big(y^{(i)}-h_\theta(x^{(i)})\big)x^{(i)}_j$$
  - Looks identical to the linear-regression rule but $h_\theta$ is now the sigmoid (a GLM property, Lec 4). Linear: minimize $J$ with $-$; logistic: maximize $\ell$ with $+$.
  - $\ell(\theta)$ is **concave**: no local optima, single global max. (Equivalently the negative log-likelihood / cross-entropy loss is convex.)
  - **No closed-form** (normal-equation-like) solution; must iterate (gradient ascent or Newton).
- Prediction: for a new $x$, output $h_\theta(x)$ = estimated probability of $y=1$; threshold (typically 0.5, i.e. $\theta^Tx\ge0$) for a class.

#### Newton's method
- Finds a root of $f(\theta)=0$ via repeated tangent-line approximation:
$$\theta^{(t+1)}:=\theta^{(t)}-\frac{f(\theta^{(t)})}{f'(\theta^{(t)})}$$
  Derivation: tangent slope $f'(\theta_0)=f(\theta_0)/\Delta$, so step $\Delta=f(\theta_0)/f'(\theta_0)$.
- To maximize $\ell$, find a zero of its derivative: $f=\ell'$:
$$\theta^{(t+1)}:=\theta^{(t)}-\frac{\ell'(\theta^{(t)})}{\ell''(\theta^{(t)})}$$
- **Vector form**:
$$\theta:=\theta-H^{-1}\nabla_\theta\ell(\theta),\qquad H_{jk}=\frac{\partial^2\ell}{\partial\theta_j\partial\theta_k}\in\mathbb{R}^{(n+1)\times(n+1)}$$
  (Hessian). (+) The sign is minus $H^{-1}\nabla\ell$ for any stationary-point search; for concave $\ell$, $H$ is negative semi-definite so the step goes uphill.
- **Quadratic convergence**: near the optimum, the number of correct digits roughly doubles per iteration (error $0.01\to10^{-4}\to10^{-8}$). Typically 10-ish iterations vs hundreds-thousands for gradient ascent.
- **Cost**: each iteration forms and inverts/solves an $(n+1)\times(n+1)$ system, about $O(n^3)$. Use Newton when the number of parameters is small (tens to a few thousand); use gradient methods when very high-dimensional.
- Applied to logistic regression it is also called **Fisher scoring / IRLS**.

### Worked example
- **Why the log-likelihood becomes least squares**: $\ell(\theta)=\text{const}-\frac{1}{2\sigma^2}\sum_i(y^{(i)}-\theta^Tx^{(i)})^2$; the first term has no $\theta$, $\sigma^2$ only rescales, so $\arg\max\ell=\arg\min J$.
- **Newton step numerics (1-D)**: solve $f(\theta)=\theta^2-4=0$ from $\theta_0=4$: $\theta_1=4-12/8=2.5$, $\theta_2=2.5-2.25/5=2.05$, $\theta_3\approx2.0006$ (error roughly squares each time).
- **(+) Logistic gradient**: with $g'(z)=g(1-g)$, $\frac{\partial\ell}{\partial\theta_j}=\sum_i(y^{(i)}-h_\theta(x^{(i)}))x_j^{(i)}$; the $h(1-h)$ factors cancel against the log derivatives.

### ML connection
- LWR is a first non-parametric / memory-based method (cf. kernel methods, k-NN, later SVM kernels). Bandwidth $\tau$ is a bias-variance knob (Lec 9+).
- The MLE recipe generalizes: Gaussian errors $\to$ linear regression; Bernoulli $\to$ logistic regression; other exponential-family distributions $\to$ GLMs (Lec 4), where all give the same update form.
- Logistic regression is the workhorse linear classifier; generalizes to softmax (Lec 4) and is the single-neuron case of neural networks.
- Newton vs GD: second-order vs first-order optimization trade-off recurs in deep learning (where $n$ is too large for Newton).
- Perceptron (Lec 4) swaps the sigmoid for a hard threshold.

### Quick recall
**Q:** Parametric vs non-parametric? **A:** Parametric: fixed number of parameters, data can be discarded after fitting (linear regression). Non-parametric: stored information grows with data (LWR).
**Q:** What is the LWR weight and what does $\tau$ do? **A:** $w^{(i)}=\exp(-(x^{(i)}-x)^2/(2\tau^2))$; $\tau$ sets the neighborhood size (large = over-smooth, small = jagged).
**Q:** Show least squares is MLE. **A:** With Gaussian IID noise $\ell(\theta)=\text{const}-\frac1{2\sigma^2}\sum_i(y^{(i)}-\theta^Tx^{(i)})^2$, so maximizing $\ell$ minimizes $J(\theta)$.
**Q:** Likelihood vs probability? **A:** Same expression; "likelihood" treats $\theta$ as the variable with data fixed, "probability" treats data as variable with $\theta$ fixed.
**Q:** Write the logistic regression hypothesis, log-likelihood and update rule. **A:** $h=1/(1+e^{-\theta^Tx})$; $\ell=\sum[y\log h+(1-y)\log(1-h)]$; $\theta_j:=\theta_j+\alpha\sum(y-h)x_j$.
**Q:** Why not use linear regression for classification? **A:** Outputs fall outside $[0,1]$ and the 0.5-threshold boundary shifts wildly with outliers/extra points.
**Q:** Is there a local-maximum problem or a closed form for logistic regression? **A:** No local maxima ($\ell$ concave); no closed form, so iterate (gradient ascent or Newton).
**Q:** State Newton's update (scalar and vector) and its pros/cons. **A:** $\theta:=\theta-\ell'/\ell''$; vector: $\theta:=\theta-H^{-1}\nabla\ell$. Pro: quadratic convergence, few iterations. Con: $O(n^3)$ Hessian solve per step, impractical for very large $n$.

---

## Lec 04: Perceptron, Exponential Family, Generalized Linear Models & Softmax Regression
### Key ideas
#### Perceptron
- Replace the sigmoid with a **hard threshold**: $g(z)=1$ if $z\ge0$, else $0$; $h_\theta(x)=g(\theta^Tx)$.
- Update rule has the *same form* as linear/logistic regression (only $h$ differs), applied online, one example at a time:
$$\theta_j:=\theta_j+\alpha\big(y^{(i)}-h_\theta(x^{(i)})\big)x^{(i)}_j$$
  - Correctly classified: $y-h=0$, no change. Misclassified positive ($y=1,h=0$): $\theta:=\theta+\alpha x$. Misclassified negative ($y=0,h=1$): $\theta:=\theta-\alpha x$.
  - Geometry: $\theta$ is normal to the decision boundary $\theta^Tx=0$. Adding $x$ to $\theta$ rotates it toward $x$ (larger dot product), pushing $x$ to the positive side.
- Not used in practice: no probabilistic interpretation, and does not converge if data is not linearly separable (cannot learn XOR-like patterns; Minsky critique). Studied for history and analysis. Practical stopping: decay $\alpha$ until updates stop. Logistic regression is the "soft" perceptron.

#### Exponential family
- A distribution is in the **exponential family** if its pdf/pmf can be written as
$$p(y;\eta)=b(y)\exp\big(\eta^TT(y)-a(\eta)\big)$$
  - $y$ = data; $\eta$ = **natural parameter**; $T(y)$ = **sufficient statistic** (in this course $T(y)=y$); $b(y)$ = **base measure** (function of $y$ only); $a(\eta)$ = **log-partition function** (function of $\eta$ only), $e^{-a(\eta)}$ is the normalizer so the density integrates to 1.
- To show membership: write the pdf, massage algebraically (trick: $\exp(\log(\cdot))$), pattern-match to identify $b,T,\eta,a$, and express $a$ in terms of $\eta$.
- **Bernoulli($\phi$)**: $p(y;\phi)=\phi^y(1-\phi)^{1-y}=\exp\!\big(y\log\frac{\phi}{1-\phi}+\log(1-\phi)\big)$
  - $b(y)=1$, $T(y)=y$, $\eta=\log\frac\phi{1-\phi}\iff\phi=\frac1{1+e^{-\eta}}$ (**sigmoid appears naturally**), $a(\eta)=-\log(1-\phi)=\log(1+e^\eta)$.
- **Gaussian($\mu$, variance fixed at 1)**: $p(y;\mu)=\frac1{\sqrt{2\pi}}e^{-y^2/2}\exp\!\big(\mu y-\tfrac{\mu^2}2\big)$
  - $b(y)=\frac1{\sqrt{2\pi}}e^{-y^2/2}$, $T(y)=y$, $\eta=\mu$, $a(\eta)=\eta^2/2$. (Unknown variance: $\eta$ becomes a 2-vector.)
- Other members: **Poisson** (counts), **Gamma / exponential distribution** (positive reals, e.g. time-to-event; note "exponential distribution" $\ne$ "exponential family"), **Beta, Dirichlet** (distributions over distributions, Bayesian ML), multinomial (softmax).
- **Properties** (proved in PS1):
  - MLE w.r.t. natural parameter $\eta$ is **concave** (negative log-likelihood is **convex**).
  - $\mathbb{E}[y;\eta]=\dfrac{\partial a(\eta)}{\partial\eta}$ and $\mathrm{Var}[y;\eta]=\dfrac{\partial^2a(\eta)}{\partial\eta^2}$ (multivariate: gradient and Hessian). Moments by differentiation instead of integration.
  - (+) Check: Bernoulli $a'(\eta)=\frac{e^\eta}{1+e^\eta}=\phi$, $a''=\phi(1-\phi)$; Gaussian $a'=\eta=\mu$, $a''=1$.

#### Generalized Linear Models (GLMs)
- **Three assumptions / design choices**
  1. $y\mid x;\theta\sim$ some exponential-family distribution with natural parameter $\eta$ (chosen by the type of $y$).
  2. $\eta=\theta^Tx$ (linear in the inputs; $\theta\in\mathbb{R}^n$, $\eta\in\mathbb{R}$ unless multiclass).
  3. Prediction at test time: $h_\theta(x)=\mathbb{E}[y\mid x;\theta]$.
- **Choosing the distribution by data type**: real-valued $\to$ Gaussian (linear regression); binary $\to$ Bernoulli (logistic regression); counts (non-negative integers) $\to$ Poisson (e.g. website visitors); positive reals / time-to-event $\to$ Gamma or exponential; distributions over distributions $\to$ Beta/Dirichlet; multiclass $\to$ categorical/multinomial (softmax).
- **Derived hypotheses**: Gaussian: $h=\eta=\theta^Tx$ (linear regression). Bernoulli: $h=\phi=\frac1{1+e^{-\theta^Tx}}$ (logistic regression, the sigmoid is *derived*, not pulled from a hat).
- **Learning**: only $\theta$ is learned (by MLE: gradient ascent on $\sum_i\log p(y^{(i)}\mid x^{(i)};\theta)$). $\eta,\mu,\phi,\sigma^2$ are outputs of functions of $\theta^Tx$, not trained directly. For **any** GLM the stochastic gradient update is the same:
$$\theta_j:=\theta_j+\alpha\big(y^{(i)}-h_\theta(x^{(i)})\big)x^{(i)}_j$$
  Just plug in the appropriate $h_\theta$. Newton's method is common for GLMs when features number $\lesssim$ few thousand.
- **Terminology**: canonical response function $g(\eta)=\mathbb{E}[y;\eta]=a'(\eta)$ maps natural parameter $\to$ mean; **canonical link function** $g^{-1}$ maps mean $\to$ natural parameter.
- **Three parameterizations**: model parameters $\theta$ (learned) $\xrightarrow{\ \eta=\theta^Tx\ }$ natural parameter $\eta$ $\xrightarrow{\ g\ }$ canonical parameters ($\phi$ Bernoulli, $\mu,\sigma^2$ Gaussian, $\lambda$ Poisson).
- Picture of the generative story: for each $x$, the line/sigmoid gives the distribution's parameter, $y$ is *sampled* from that distribution. MLE works backward to find the $\theta$ that makes the observed $y$'s most likely.
- GLMs are not "for regression" or "for classification"; the choice of distribution decides.

#### Softmax regression (multiclass, $K$ classes)
- Labels as **one-hot** vectors $y\in\{0,1\}^K$. One parameter vector per class: $\theta_1,\dots,\theta_K\in\mathbb{R}^n$ (or matrix $\Theta$).
- **Logits** $\theta_k^Tx\in\mathbb{R}$. Exponentiate (makes positive) and normalize to get a probability distribution:
$$\hat p(y=k\mid x)=\frac{\exp(\theta_k^Tx)}{\sum_{j=1}^K\exp(\theta_j^Tx)}$$
  Hypothesis outputs a **vector** of class probabilities.
- **Loss: cross-entropy** between true distribution $p$ (one-hot) and $\hat p$:
$$H(p,\hat p)=-\sum_{k}p(k)\log\hat p(k)\;\Rightarrow\;\text{for true class }c:\;-\log\frac{e^{\theta_c^Tx}}{\sum_je^{\theta_j^Tx}}$$
  Minimize with gradient descent over all $\theta_k$. Same result as the GLM (multinomial) derivation in the notes; $K=2$ reduces to logistic regression.

### Worked example
- **Bernoulli $\to$ sigmoid**: $\eta=\log\frac\phi{1-\phi}$. Solve: $e^\eta=\frac\phi{1-\phi}\Rightarrow\phi=\frac{e^\eta}{1+e^\eta}=\frac1{1+e^{-\eta}}$. With $\eta=\theta^Tx$ this is $h_\theta(x)$ of logistic regression. $a(\eta)=-\log(1-\phi)=-\log\frac1{1+e^\eta}=\log(1+e^\eta)$.
- **Softmax numeric**: logits $(2,1,0)$ $\to$ exp $(7.39,2.72,1)$, sum $11.11$ $\to$ probs $(0.665,0.245,0.090)$. If the true class is the first, loss $=-\log0.665\approx0.41$.
- **Perceptron mistake**: $\theta=(0,1)$, $x=(1,-1)$ misclassified as $0$ but $y=1$ ($\theta^Tx=-1$). With $\alpha=1$: $\theta:=(1,0)$, so $\theta^Tx=1\ge0$, now correct.

### ML connection
- Unifies Lec 2-3: linear regression (Gaussian), logistic regression (Bernoulli), Poisson regression, softmax (multinomial) are all GLMs with the same update rule and no local optima (concave log-likelihood in $\theta$).
- Softmax + cross-entropy is the standard output layer/loss of deep neural classifiers; sigmoid is the one-class case.
- Next: generative learning algorithms (GDA, Naive Bayes) model $p(x\mid y)$ instead of $p(y\mid x)$ - this lecture's GLMs are **discriminative**.
- Perceptron $\to$ foundation of neural networks; its XOR limitation motivated multi-layer nets.
- Exponential-family math (log-partition, moments) reappears in probabilistic graphical models and variational inference.

### Quick recall
**Q:** What is the perceptron update and when does it change $\theta$? **A:** $\theta:=\theta+\alpha(y-h_\theta(x))x$ with hard-threshold $h$; only on misclassified examples (adds or subtracts $\alpha x$).
**Q:** Write the exponential-family form and name each part. **A:** $p(y;\eta)=b(y)\exp(\eta^TT(y)-a(\eta))$: natural parameter $\eta$, sufficient statistic $T(y)$, base measure $b(y)$, log-partition $a(\eta)$.
**Q:** For Bernoulli, what are $\eta$ and $a(\eta)$? **A:** $\eta=\log\frac\phi{1-\phi}$ (so $\phi=1/(1+e^{-\eta})$), $a(\eta)=\log(1+e^\eta)$.
**Q:** How do you get the mean and variance from $a(\eta)$? **A:** $\mathbb{E}[y]=a'(\eta)$, $\mathrm{Var}[y]=a''(\eta)$.
**Q:** State the three GLM assumptions. **A:** $y\mid x;\theta$ is exponential-family; $\eta=\theta^Tx$; $h_\theta(x)=\mathbb{E}[y\mid x;\theta]$.
**Q:** What is learned in a GLM, and what is the update rule? **A:** Only $\theta$ (by MLE); $\theta_j:=\theta_j+\alpha(y^{(i)}-h_\theta(x^{(i)}))x_j^{(i)}$ for every GLM, with $h_\theta$ depending on the chosen distribution.
**Q:** Which distribution for (a) house price, (b) spam yes/no, (c) visitors per hour, (d) time until failure? **A:** (a) Gaussian, (b) Bernoulli, (c) Poisson, (d) Gamma/exponential.
**Q:** Define softmax and its loss. **A:** $\hat p_k=e^{\theta_k^Tx}/\sum_je^{\theta_j^Tx}$; loss is cross-entropy $-\sum_kp_k\log\hat p_k=-\log\hat p_{\text{true}}$ for one-hot labels.

---

## Lec 05: Generative Learning, Gaussian Discriminant Analysis & Naive Bayes
### Key ideas
- **Discriminative** algorithms (linear/logistic regression, GLMs, perceptron) learn $p(y|x)$ or a direct map $x\to y$; they search for a decision boundary.
- **Generative** algorithms learn $p(x|y)$ (what do features look like per class) and the **class prior** $p(y)$; they model each class "in isolation", then compare a new $x$ against each class model.
- Prediction via Bayes' rule:
$$p(y=1|x)=\frac{p(x|y=1)\,p(y=1)}{p(x)},\qquad p(x)=\sum_y p(x|y)p(y)$$
- For a hard label the denominator is constant in $y$, so
$$\hat y=\arg\max_y p(y|x)=\arg\max_y p(x|y)\,p(y)$$
  Skip $p(x)$ if you only need the label; normalize only if you need a real probability.
- **Cost function difference**: discriminative maximizes the *conditional* likelihood $\prod_i p(y^{(i)}|x^{(i)};\theta)$; generative maximizes the *joint* likelihood $\mathcal L=\prod_i p(x^{(i)},y^{(i)})=\prod_i p(x^{(i)}|y^{(i)})p(y^{(i)})$.
- Convention for generative models: $x\in\mathbb R^n$ (drop $x_0=1$).

**Multivariate Gaussian** $z\sim\mathcal N(\mu,\Sigma)$, $z\in\mathbb R^n$, $\mu\in\mathbb R^n$, $\Sigma\in\mathbb R^{n\times n}$:
$$p(z)=\frac{1}{(2\pi)^{n/2}|\Sigma|^{1/2}}\exp\!\Big(-\tfrac12 (z-\mu)^T\Sigma^{-1}(z-\mu)\Big)$$
- $E[z]=\mu$, $\mathrm{Cov}(z)=E[(z-\mu)(z-\mu)^T]=\Sigma$ (symmetric, PSD).
- Shrinking $\Sigma$ (e.g. $0.6I$) -> narrower, taller bump (density integrates to 1); enlarging ($2I$) -> wider, flatter.
- Off-diagonals $>0$: positive correlation, contours are ellipses tilted along $z_1=z_2$; $<0$: tilted the other way; $\Sigma=I$: circular contours (uncorrelated).
- $\mu$ only shifts the centre. Eigenvectors of $\Sigma$ = principal axes of the ellipse (returns in PCA).

**Gaussian Discriminant Analysis (GDA)** (continuous features):
$$y\sim\text{Bernoulli}(\phi),\quad x|y=0\sim\mathcal N(\mu_0,\Sigma),\quad x|y=1\sim\mathcal N(\mu_1,\Sigma)$$
- Parameters: $\phi\in[0,1]$, $\mu_0,\mu_1\in\mathbb R^n$, **one shared** $\Sigma\in\mathbb R^{n\times n}$.
- MLE (closed form, no iteration; derivation is a homework problem):
$$\phi=\frac1m\sum_i 1\{y^{(i)}=1\},\quad \mu_k=\frac{\sum_i 1\{y^{(i)}=k\}x^{(i)}}{\sum_i 1\{y^{(i)}=k\}},\quad \Sigma=\frac1m\sum_i (x^{(i)}-\mu_{y^{(i)}})(x^{(i)}-\mu_{y^{(i)}})^T$$
  i.e. fraction of positives, per-class mean, pooled covariance of residuals about each example's own class mean.
- Intuition: $\mu_0$ = average of the negative examples' feature vectors, etc.; indicator $1\{\text{True}\}=1$, $1\{\text{False}\}=0$.
- **Shared $\Sigma$ => linear decision boundary.** Separate $\Sigma_0,\Sigma_1$ works fine too but ~doubles covariance parameters and gives a **quadratic** boundary (logistic function with quadratic terms).
- Notation: $\min_z (z-5)^2=0$ but $\arg\min_z (z-5)^2=5$; argmax returns the maximizer, not the max value.

**GDA vs logistic regression**
- Fixing GDA parameters and plotting $p(y=1|x)$ against $x$ gives **exactly a sigmoid** (1-D picture: far left ~0, midpoint 0.5 when prior is 0.5 and equal variances, far right ~1). So GDA's posterior has logistic form, but the parameters chosen differ, hence different decision boundaries.
- Implication is **one-directional**: GDA assumptions $\Rightarrow$ $p(y|x)$ logistic; logistic $p(y|x)$ does **not** imply Gaussian $p(x|y)$.
- More generally: if $x|y=0$ and $x|y=1$ are the same **exponential-family** distribution (e.g. Poisson with $\lambda_0,\lambda_1$) differing only in natural parameter, $p(y=1|x)$ is logistic.
- Hence: **GDA = stronger assumptions, logistic regression = weaker assumptions / more robust.**
  - Data truly ~Gaussian: GDA is more data-efficient and better on small datasets.
  - Data non-Gaussian (e.g. Poisson): GDA can do badly; logistic regression is fine in all these cases.
- General principle: algorithm has two knowledge sources, assumptions you encode and what it learns from data. Little data -> assumptions/skill matter more; lots of data -> prefer weaker assumptions (logistic regression).
- Practical: GDA is non-iterative (just means/covariances), very fast to fit; Andrew uses it mainly for **computational efficiency** (fitting many models), not accuracy. Check Gaussianity by plotting; with tiny data, use domain knowledge.
- Multi-class: GDA extends naturally (one Gaussian per class); the discriminative analogue is softmax regression.

**Naive Bayes (NB)** (discrete features; first NLP example, e.g. spam, eBay item categorization, sentiment):
- Feature vector: dictionary of $n$ words (in practice, top ~10,000 words in the training set). $x\in\{0,1\}^n$, $x_j=1\{\text{word } j \text{ appears in email}\}$.
- Modeling $p(x|y)$ directly needs $2^n-1$ parameters: infeasible.
- **Naive Bayes assumption** (conditional independence given $y$): by the chain rule $p(x_1..x_n|y)=\prod_j p(x_j|x_1..x_{j-1},y)$ is always true; NB assumes
$$p(x_1,\dots,x_n|y)=\prod_{j=1}^n p(x_j|y)$$
  Mathematically false (words correlate) but often "not horrible". Intuition: once you know it is spam, seeing "buy" says nothing extra about seeing "discount".
- Parameters: $\phi_y=p(y=1)$, $\phi_{j|y=1}=p(x_j=1|y=1)$, $\phi_{j|y=0}=p(x_j=1|y=0)$.
- MLE = counting:
$$\phi_y=\frac1m\sum_i 1\{y^{(i)}=1\},\qquad \phi_{j|y=1}=\frac{\sum_i 1\{x_j^{(i)}=1,\,y^{(i)}=1\}}{\sum_i 1\{y^{(i)}=1\}}$$
  (fraction of spam emails containing word $j$.)
- Predict: $p(y=1|x)=\dfrac{\prod_j p(x_j|y=1)\,p(y=1)}{\prod_j p(x_j|y=1)p(y=1)+\prod_j p(x_j|y=0)p(y=0)}$.
- Pros: no iteration, extremely cheap, easy online updates with new labelled data. Cons: usually less accurate than (regularized) logistic regression; **zero counts break it** (fixed by Laplace smoothing, Lec 06).

### Worked example
1-D GDA, $\sigma^2$ shared, $\phi=0.5$, $\mu_0=-1,\mu_1=1$. At $x=0$: $p(x|y=0)=p(x|y=1)$ so $p(y=1|x)=\tfrac12$, the decision boundary. For $x\to+\infty$, $p(x|y=1)/p(x|y=0)=\exp(2x/\sigma^2)\to\infty$, so $p(y=1|x)\to 1$. In fact
$$p(y=1|x)=\frac{1}{1+\exp(-(2x/\sigma^2))}$$
a sigmoid in $\theta^Tx+\theta_0$ form with $\theta=2/\sigma^2$. (+) General: $\theta=\Sigma^{-1}(\mu_1-\mu_0)$, $\theta_0=\tfrac12(\mu_0^T\Sigma^{-1}\mu_0-\mu_1^T\Sigma^{-1}\mu_1)+\log\frac{\phi}{1-\phi}$.

### ML connection
- Completes the discriminative vs generative split: logistic/GLM (Lec 3-4) vs GDA/NB (this lecture). Bayes' rule is the bridge.
- Shared-covariance GDA and logistic regression both give linear boundaries; both models' posterior is a sigmoid.
- NB's counting is the simplest text classifier; Lec 06 adds Laplace smoothing and the multinomial event model.
- The "strong assumptions help with small data, weak assumptions win with big data" theme returns in bias-variance (Lec 08) and learning theory.
- (+) Covariance eigenvectors/ellipses reappear in PCA, factor analysis and GMMs (generalizes GDA to unlabeled data, EM).

### Quick recall
**Q:** What does a generative algorithm learn, and how does it classify? **A:** $p(x|y)$ and $p(y)$; classifies with Bayes' rule, $\arg\max_y p(x|y)p(y)$.
**Q:** Which likelihood does GDA maximize vs. logistic regression? **A:** GDA: joint $\prod p(x^{(i)},y^{(i)})$; logistic regression: conditional $\prod p(y^{(i)}|x^{(i)})$.
**Q:** GDA parameters and their MLEs? **A:** $\phi$=fraction of $y=1$; $\mu_0,\mu_1$=class-wise feature means; $\Sigma$=pooled covariance around each example's class mean.
**Q:** Why share $\Sigma$ across classes? **A:** Yields a linear boundary and fewer parameters; separate $\Sigma_k$ gives a quadratic boundary and about double the covariance parameters.
**Q:** Which has stronger assumptions, GDA or logistic regression, and what follows? **A:** GDA. Better with small data if Gaussian is right; worse if wrong. Logistic is more robust and preferred with big data (Gaussian, Poisson, any same-family exponential model gives logistic posterior).
**Q:** What is the Naive Bayes assumption and why is it needed? **A:** Features are conditionally independent given $y$: $p(x|y)=\prod_j p(x_j|y)$; otherwise $2^n-1$ parameters are needed.
**Q:** MLE for $\phi_{j|y=1}$ in NB? **A:** Fraction of spam training emails that contain word $j$.
**Q:** Why is NB/GDA still used despite lower accuracy? **A:** No iterative optimization (just counts/means), fast, simple, updatable online; good quick baselines.
---

## Lec 06: Laplace Smoothing, Naive Bayes Event Models, ML Project Advice & Optimal Margin Classifier
### Key ideas
**1. Naive Bayes recap**
- $p(x|y)=\prod_j p(x_j|y)$; parameters $\phi_y,\ \phi_{j|y=0},\ \phi_{j|y=1}$, MLE by counting (Lec 05).

**2. The zero-count problem and Laplace smoothing**
- If a word (e.g. "NIPS", index 6017) never appeared in training spam, MLE gives $\phi_{6017|y=1}=0$ (and also 0 for $y=0$). At test time the product contains a 0 for both classes, so $p(y=1|x)=\tfrac{0}{0+0}$: undefined. Statistically it is a bad idea to claim probability 0 just because you have not seen something yet.
- **Laplace smoothing**: pretend you saw one extra example of every outcome. For a $k$-valued variable:
$$\phi_i=\frac{\#\{z=i\}+1}{m+k}$$
  Binary case: add 1 to numerator, 2 to denominator (Stanford football example: 0 wins in 4 games -> MLE $0/4=0$, smoothed $1/6$).
- Applied to Naive Bayes (Bernoulli features):
$$\phi_{j|y=1}=\frac{\sum_i 1\{x_j^{(i)}=1,y^{(i)}=1\}+1}{\sum_i 1\{y^{(i)}=1\}+2}$$
  Estimates are never exactly 0 or 1.
- Justification: Laplace's rule of succession = Bayesian-optimal estimate under a uniform prior on the probability (sun-rises-tomorrow argument). Just apply it mechanically.
- (+) Generalization: add $\alpha$ pseudo-counts (add-$\alpha$ smoothing); $\alpha$ is a hyperparameter you can tune on a dev set.
- Smoothing is usually not applied to the class prior $\phi_y$ when there are plenty of examples of each class.

**3. Non-binary features**
- Discretize continuous features into buckets, then treat as multinomial: $p(x_j|y)$ is a pmf over the buckets. Rule of thumb: ~10 buckets (e.g. house size $<400$, $400$-$800$, $800$-$1200$, $>1200$ sq ft).

**4. Two Naive Bayes event models for text**
- **Multivariate Bernoulli event model** (Lec 05): $x\in\{0,1\}^{|V|}$ (word present or absent); throws away repeated counts and length.
- **Multinomial event model** (better for text): email of length $n_i$ is the sequence $x=(x_1,\dots,x_{n_i})$ where each $x_j\in\{1,\dots,|V|\}$ is the **index of the word in position $j$**.
$$p(x,y)=\Big(\prod_{j=1}^{n}p(x_j|y)\Big)p(y)$$
  Looks identical to the Bernoulli formula but the product runs over word *positions* (varies per email) and each factor is multinomial over $|V|$ words.
- Assumption: $p(x_j=k|y)$ does **not depend on position $j$** (bag of words). Parameters $\phi_y$, $\phi_{k|y=0}=p(x_j=k|y=0)$, $\phi_{k|y=1}$.
- MLE = fraction of all words in class-$y$ emails that equal word $k$:
$$\phi_{k|y=0}=\frac{\sum_{i}1\{y^{(i)}=0\}\sum_{j=1}^{n_i}1\{x_j^{(i)}=k\}}{\sum_i 1\{y^{(i)}=0\}\,n_i}$$
- With Laplace smoothing: numerator $+1$, denominator $+|V|$ (number of possible values, e.g. 10,000; not the index $k$).
- Out-of-vocabulary words: either ignore, or map all rare words to a special **UNK** token.
- Retains word counts, handles variable length; typically outperforms the Bernoulli model for text.

**5. When to use NB / GDA**
- Not the most accurate: logistic regression, SVM, neural nets usually beat them. Advantages: non-iterative (counting/means), very cheap, very quick to implement, easy to update. Good for a **quick-and-dirty first system**.
- Weakness: words are treated as unrelated symbols ("mother"/"father", "London"/"Tokyo" share nothing). **Word embeddings** (CS230/CS224N) fix this and reduce data needs.

**6. Advice for applying ML (projects)**
- If the goal is a working application (not a new algorithm): implement something simple fast, train, then use **error analysis** on what it misclassifies to decide what to improve. Analogy: don't write 10,000 lines of code before first compiling.
- Spam example: many possible improvements (deliberate misspellings "m0rtgage", spoofed headers, fetching URLs in the email), each could be months of work; only invest where the misclassified examples show it matters.
- Start with logistic regression or Naive Bayes on a dataset rather than weeks of design or a neural net.
- Deep learning gets the headlines, but SVMs, NB, factor analysis, etc. are widely used in practice.

**7. SVM intro: motivation**
- Goal: non-linear boundaries. Logistic regression on hand-crafted features $\phi(x)=(x_1,x_2,x_1^2,x_2^2,x_1x_2,\dots)$ works but choosing features by hand is painful. SVM (with kernels, Lec 07) maps to very high/infinite-dimensional features and fits a linear classifier there.
- SVMs are **turn-key**: mature packages, few hyperparameters (no learning rate to tune). Today usually weaker than neural nets, but robust.
- Road map: optimal margin classifier (separable case) -> kernels -> inseparable/soft margin.

**8. Margins (new notation)**
- Labels $y\in\{-1,+1\}$. Classifier $h_{w,b}(x)=g(w^Tx+b)$ with $g(z)=+1$ if $z\ge0$ else $-1$. Parameters $w\in\mathbb R^n$ and $b$ (this is $\theta_0$ split off; no $x_0=1$). Hyperplane: $w^Tx+b=0$; $w$ is normal to it.
- Logistic regression intuition: want $w^Tx^{(i)}+b\gg0$ if $y=1$ and $\ll0$ if $y=-1$, i.e. a confident correct prediction.
- **Functional margin** of example: $\hat\gamma^{(i)}=y^{(i)}(w^Tx^{(i)}+b)$.
  - $>0$ means correct; large means confident. Over the training set: $\hat\gamma=\min_i\hat\gamma^{(i)}$ (worst case).
  - **Can be cheated**: scaling $(w,b)\to(10w,10b)$ multiplies $\hat\gamma$ by 10 without changing the boundary. So normalize, e.g. $\|w\|=1$; $(w,b)$ can be rescaled by any constant freely.
- **Geometric margin** = Euclidean distance from example to the decision boundary:
$$\gamma^{(i)}=\frac{y^{(i)}(w^Tx^{(i)}+b)}{\|w\|}=\frac{\hat\gamma^{(i)}}{\|w\|},\qquad \gamma=\min_i\gamma^{(i)}$$
  Invariant to rescaling of $(w,b)$.
- **Optimal margin classifier** = choose $(w,b)$ maximizing the geometric margin $\gamma$ (the "baby SVM", assuming linearly separable data). Of two separating lines, the one farther from all points is better (more robust).
- Formulation: $\max_{\gamma,w,b}\gamma$ s.t. $y^{(i)}(w^Tx^{(i)}+b)/\|w\|\ge\gamma\ \forall i$ is non-convex; rewriting (Lec 07) gives the convex problem $\min_{w,b}\tfrac12\|w\|^2$ s.t. $y^{(i)}(w^Tx^{(i)}+b)\ge1$.

### Worked example
Laplace smoothing for football: 0 wins, 4 losses. MLE $P(\text{win})=0/4=0$. Smoothed: $(0+1)/(4+2)=1/6\approx0.17$.
(+) Geometric margin: $w=(2,1)$, $b=-2$, point $x=(3,1)$, $y=+1$: functional margin $=2\cdot3+1-2=5$; $\|w\|=\sqrt5$; geometric margin $=5/\sqrt5=\sqrt5\approx2.24$. Scaling to $w=(20,10),b=-20$ gives functional margin 50 but the same geometric margin.

### ML connection
- Smoothing is the Bayesian/MAP idea (Lec 08): a prior pseudo-count regularizes the MLE.
- Multinomial NB is the standard text-classification NB; word embeddings, logistic regression with regularization (Lec 08) often beat it.
- Margins lead directly to the SVM (Lec 07), where kernels give implicit infinite-dimensional features.
- Project advice anticipates error analysis and bias/variance diagnosis (Lec 08+).

### Quick recall
**Q:** Why does Naive Bayes fail on an unseen word, and what is the fix? **A:** MLE gives probability 0 in both classes, making the posterior $0/0$; use Laplace smoothing (add 1 to numerator, $k$ to denominator).
**Q:** Laplace-smoothed estimate for a $k$-valued variable? **A:** $(\text{count}_i+1)/(m+k)$.
**Q:** Difference between Bernoulli and multinomial event models? **A:** Bernoulli: binary vector over the vocabulary (presence). Multinomial: sequence of word indices, one factor per word position, keeping counts; product over $n_i$ positions of $p(x_j|y)$, position-independent.
**Q:** Denominator of smoothed multinomial NB estimate? **A:** Total words in class-$y$ emails $+|V|$.
**Q:** How handle out-of-vocabulary words? **A:** Drop them, or map to an UNK token.
**Q:** Recommended workflow for an applied ML project? **A:** Build a quick simple baseline, run error analysis on its mistakes, then prioritize improvements accordingly.
**Q:** Define functional vs geometric margin and why the geometric is used. **A:** $\hat\gamma^{(i)}=y^{(i)}(w^Tx^{(i)}+b)$; $\gamma^{(i)}=\hat\gamma^{(i)}/\|w\|$. Functional margin scales arbitrarily with $(w,b)$; geometric margin is the true distance to the boundary.
**Q:** What does the optimal margin classifier optimize? **A:** The worst-case (minimum) geometric margin over the training set, for separable data.
---

## Lec 07: SVMs, Representer Theorem & Kernels
### Key ideas
**Optimal margin classifier (primal)**
- Start: $\max_{\gamma,w,b}\ \gamma$ s.t. $\dfrac{y^{(i)}(w^Tx^{(i)}+b)}{\|w\|}\ge\gamma\ \ \forall i$. Pushing $\gamma$ up forces every example to have margin $\ge\gamma$, so it maximizes the worst-case margin.
- Since $(w,b)$ can be scaled arbitrarily, impose $\|w\|=1/\gamma$ (functional margin of worst point $=1$). Then maximizing $\gamma=1/\|w\|$ becomes the convex quadratic program:
$$\min_{w,b}\ \tfrac12\|w\|^2\quad\text{s.t.}\quad y^{(i)}(w^Tx^{(i)}+b)\ge1\ \ \forall i$$
- Points with functional margin exactly 1 are the **support vectors** (equidistant from the boundary); only they determine the boundary.

**Representer theorem (key assumption)**
- Optimal $w$ can be written as a linear combination of training examples:
$$w=\sum_{i=1}^m\alpha_i\,y^{(i)}x^{(i)}$$
  (the $y^{(i)}=\pm1$ factor is convention). Formal proof (primal-dual) is in the notes. Intuitions:
  1. Gradient descent from $\theta=0$ (logistic regression, SVM) adds multiples of training examples at each step, so by induction the parameters stay in their span.
  2. $w$ is perpendicular to the decision boundary and pins its direction ($b$ shifts it). If all data lie in a subspace (e.g. $x_3=0$), $w_3=0$, so $w$ lies in the span of the data.
- Enables working in 100-billion or **infinite**-dimensional feature spaces: store $m$ numbers $\alpha_i$ instead of $w$.

**Dual form**
- Substituting $w$: $\|w\|^2=\sum_{i,j}\alpha_i\alpha_jy^{(i)}y^{(j)}\langle x^{(i)},x^{(j)}\rangle$. After the convex-duality derivation the **dual problem** is
$$\max_\alpha\ W(\alpha)=\sum_i\alpha_i-\tfrac12\sum_{i,j}y^{(i)}y^{(j)}\alpha_i\alpha_j\langle x^{(i)},x^{(j)}\rangle\quad\text{s.t. }\alpha_i\ge0,\ \sum_i\alpha_iy^{(i)}=0$$
  ($b$ disappears into the constraint; recovered afterwards.)
- Prediction uses only inner products:
$$h(x)=g\Big(\sum_i\alpha_iy^{(i)}\langle x^{(i)},x\rangle+b\Big)$$
- (+) By complementary slackness, $\alpha_i>0$ only for support vectors, so most $\alpha_i=0$ and prediction involves only support vectors.
- $\langle x,z\rangle=x^Tz$.

**Kernel trick (4 steps)**
1. Write the whole algorithm (training and prediction) in terms of inner products $\langle x,z\rangle$.
2. Pick a feature map $\phi:x\mapsto\phi(x)$ (maybe huge or infinite-dimensional).
3. Find an efficient way to compute the **kernel** $K(x,z)=\phi(x)^T\phi(z)$ without constructing $\phi$.
4. Replace $\langle x,z\rangle$ with $K(x,z)$ everywhere.
- **SVM = optimal margin classifier + kernel trick.** Cost is $O(n)$ per kernel evaluation, not $O(\dim\phi)$. The classifier is linear in $\phi$-space, non-linear in $x$-space (e.g. circles/ellipses; the 2D->3D lifting video).

**Kernel examples**
- **Quadratic**: $K(x,z)=(x^Tz)^2=\sum_{i,j}(x_ix_j)(z_iz_j)$ corresponds to $\phi(x)=(x_ix_j)_{i,j}\in\mathbb R^{n^2}$. Computing $\phi$ is $O(n^2)$; the kernel is $O(n)$.
- $K(x,z)=(x^Tz+c)^2$: adds degree-1 terms (weighted $\sqrt{2c}\,x_i$) and constant $c$; $c$ trades off degree-2 vs degree-1 term weights.
- **Polynomial**: $K(x,z)=(x^Tz+c)^d$: all monomials up to degree $d$ ($\binom{n+d}{d}$ features) at $O(n)$ cost.
- **Gaussian (RBF)**: $K(x,z)=\exp\!\big(-\|x-z\|^2/2\sigma^2\big)$; $\approx1$ for close points, $\to0$ for distant. Corresponds to an **infinite-dimensional** $\phi$ (all monomials, down-weighted at high degree). Most popular nonlinear kernel.
- **Linear**: $K=x^Tz$, $\phi(x)=x$ (no kernel benefit; very commonly used, e.g. high-dim text).
- Intuition: kernel = similarity measure (large for similar, small for dissimilar), but see validity below.
- Specialized kernels: string/protein sequences (all length-4 substrings count feature, 20$^4$=160k dims, $K$ computed by dynamic programming, KMP-like), histogram kernel (sum of elementwise mins). Handwritten digits (MNIST): polynomial/Gaussian SVM did very well historically (CNNs now better).

**Valid kernels (Mercer)**
- $K$ must equal $\phi(x)^T\phi(z)$ for some $\phi$, else the derivation breaks. Necessary: $K(x,x)\ge0$.
- **Kernel (Gram) matrix** $K_{ij}=K(x^{(i)},x^{(j)})$ for any $d$ points. For valid $K$ and any vector $z$:
$$z^TKz=\sum_{i,j}z_iK_{ij}z_j=\sum_k\Big(\sum_iz_i\phi_k(x^{(i)})\Big)^2\ge0$$
  so $K$ is symmetric PSD.
- **Mercer's theorem**: $K$ is a valid kernel iff for any finite set of points the kernel matrix is positive semi-definite.

**Kernel trick is general**
- Any algorithm expressible via inner products can be kernelized: linear/logistic regression, GLMs, perceptron, kernel PCA (later). In practice used mostly with SVMs.

**Soft margin (L1-norm) SVM, for non-separable or noisy data**
- Mapping to high dimensions makes data more separable, but you may not want zero training error; noise or a single outlier can swing the hard-margin boundary dramatically (worst-case margin is sensitive).
$$\min_{w,b,\xi}\ \tfrac12\|w\|^2+C\sum_i\xi_i\quad\text{s.t.}\quad y^{(i)}(w^Tx^{(i)}+b)\ge1-\xi_i,\ \ \xi_i\ge0$$
- Slack $\xi_i$ lets an example have functional margin $<1$ at a cost $C\xi_i$. Dual is identical except constraint becomes **$0\le\alpha_i\le C$** (and $\sum\alpha_iy^{(i)}=0$).
- $C$ is a hyperparameter (choose with dev set / cross-validation, Lec 08): large $C$ = insist on fitting all points (low bias, high variance); small $C$ = tolerate errors (more regularization).
- Modern solvers (e.g. SMO-type packages) solve these robustly; SVM remains "turn-key".

### Worked example
Quadratic kernel with $n=2$: $(x^Tz)^2=(x_1z_1+x_2z_2)^2=x_1^2z_1^2+2x_1x_2z_1z_2+x_2^2z_2^2$, which equals $\phi(x)^T\phi(z)$ with $\phi(x)=(x_1^2,\sqrt2x_1x_2,x_2^2)$. Direct $\phi$: more multiplications; kernel: one dot product then a square.
(+) With boundary $w=(2,1),b=-2$ the line $2x_1+x_2=2$ passes through $(1,0)$ and $(0,2)$; scaling $(w,b)$ by 10 gives the same line.

### ML connection
- Builds on Lec 06 margins; SVM is non-probabilistic (outputs $\pm1$), unlike logistic regression/GDA.
- $\|w\|^2$ minimization acts like regularization (large margin = low complexity, VC dimension): why SVMs do not overfit badly even in infinite dimensions (Lec 08).
- Kernels give non-linear models without hand-crafting features; many linear algorithms (PCA, ridge/logistic regression) can be kernelized.
- Representer theorem shows up wherever parameters are in the span of data (also in regularized kernel regression).
- Next: bias/variance, regularization, choosing $C$, $\sigma$ with validation sets (Lec 08).

### Quick recall
**Q:** What is the convex optimization problem for the hard-margin SVM and how does it follow from maximizing the geometric margin? **A:** Scale $(w,b)$ so the worst functional margin is 1; then $\gamma=1/\|w\|$, so maximize it by $\min\tfrac12\|w\|^2$ s.t. $y^{(i)}(w^Tx^{(i)}+b)\ge1$.
**Q:** What does the representer theorem state? **A:** The optimal $w=\sum_i\alpha_iy^{(i)}x^{(i)}$, a linear combination of training examples.
**Q:** Why express everything via inner products? **A:** Training (dual) and prediction depend on $x$ only through $\langle x^{(i)},x^{(j)}\rangle$, so they can be replaced by an efficiently computable kernel $K(x,z)=\phi(x)^T\phi(z)$.
**Q:** Show $(x^Tz)^2$ is a kernel and its cost. **A:** $(x^Tz)^2=\sum_{i,j}(x_ix_j)(z_iz_j)=\phi(x)^T\phi(z)$ with $\phi$ all pair products ($n^2$ dims); cost $O(n)$ vs $O(n^2)$.
**Q:** What feature space does the Gaussian kernel correspond to? **A:** Infinite-dimensional (all monomials, down-weighted at high degree).
**Q:** State Mercer's condition. **A:** $K$ is a valid kernel iff every kernel matrix $K_{ij}=K(x^{(i)},x^{(j)})$ is symmetric positive semi-definite.
**Q:** How does the soft-margin SVM differ from hard-margin, and what does $C$ do? **A:** Adds slack $\xi_i\ge0$ with penalty $C\sum\xi_i$; dual gets $0\le\alpha_i\le C$. Small $C$ tolerates violations/outliers; large $C$ approaches hard margin.
**Q:** Why can the hard-margin classifier be unstable? **A:** It optimizes worst-case margin, so one outlier can drastically shift the boundary.
---

## Lec 08: Bias-Variance, Regularization, Train/Dev/Test Splits, Cross-Validation & Feature Selection
### Key ideas
**Bias and variance**
- Housing example: linear fit (too simple), quadratic (just right), 5th-order polynomial through all 6 points (too complex).
- **High bias = underfitting**: model has strong preconceptions (e.g. "relationship is linear") that are wrong; misses the trend; high error on both train and test. (ML meaning of bias, unrelated to social bias.)
- **High variance = overfitting**: fits noise; a different random training sample would give a very different function; very low train error but high test error.
- Same for classification: too few features -> underfit boundary; too many features/kernels -> a contorted boundary with perfect training accuracy that overfits.
- Rough equivalence: high bias ~ underfit, high variance ~ overfit. (+) An algorithm can have both (e.g. very complex but still fitting poorly; later lectures).
- Workflow: train something quick, diagnose bias vs variance, then pick fixes (a menu of tools for reducing each comes later). Understanding this is among the most efficient ways to improve a system.
- **Complexity curve**: as complexity (degree, number of features) increases, training error keeps decreasing (without regularization); test/generalization error is U-shaped. Same curve with $\lambda$ as the axis (reversed): $\lambda$ huge -> underfit, $\lambda=0$ -> overfit, intermediate best.

**Regularization** (one of the most-used techniques to fight variance)
- Linear regression with L2 penalty:
$$J(\theta)=\tfrac12\sum_i\big(y^{(i)}-\theta^Tx^{(i)}\big)^2+\frac{\lambda}{2}\|\theta\|^2$$
- Logistic regression / GLMs: maximize $\ \ell(\theta)-\frac\lambda2\|\theta\|^2$ (minus sign because maximizing).
- Large $\lambda$: all $\theta\to0$, predicting ~0/constant (underfit; $\lambda=10^{100}$ gives $h\equiv0$). $\lambda=0$: unregularized (may overfit). $\lambda$ interpolates between the trivial function and an overly complex one.
- Typically bias term $\theta_0$ is left unregularized (+).
- **Why SVMs do not overfit despite infinite-dimensional features**: $\min\|w\|^2$ is itself regularization (large-margin classifiers form a low-complexity class, low VC dimension; formal argument via VC dimension, covered in the Friday section).
- **Text example**: 100 examples, 10,000 word features. Unregularized logistic regression overfits badly; **regularized logistic regression is a strong text classifier** and usually beats Naive Bayes in accuracy. Rule of thumb without regularization: $m\gtrsim$ number of parameters (Andrew prefers ~10x); with regularization you can fit many more parameters than examples.
- Per-parameter $\lambda_j$ is not used: 10,000 extra hyperparameters are as hard to choose as the parameters themselves. Use a single $\lambda$.
- **Feature scaling**: since a single $\lambda$ is shared, put features on similar scales (subtract mean, divide by standard deviation, or scale to $[-1,1]$). Also speeds up gradient descent. Binary features can be left alone.

**Bayesian view of regularization (MAP)**
- Frequentist: $\theta$ is a fixed unknown; MLE $\arg\max_\theta p(S|\theta)$.
- Bayesian: $\theta$ is random with prior $p(\theta)$; use the posterior:
$$p(\theta|S)=\frac{p(S|\theta)p(\theta)}{p(S)}\ \Rightarrow\ \theta_{\text{MAP}}=\arg\max_\theta\ p(S|\theta)\,p(\theta)$$
- With Gaussian prior $\theta\sim\mathcal N(0,\tau^2I)$: $\log p(\theta)=-\frac{1}{2\tau^2}\|\theta\|^2+\text{const}$, so MAP = MLE + L2 penalty with $\lambda\propto1/\tau^2$ (smaller prior variance = stronger regularization). (Homework: Laplace prior gives L1.)
- Frequentists can also use regularization; they just view it as part of the invented algorithm rather than a prior.

**Train / dev / test splits and model selection**
- Model selection decisions: polynomial degree, $\lambda$, bandwidth $\tau$ (locally weighted regression), SVM $C$, etc.
- **Simple hold-out cross-validation**: split into $S_{train}$ and $S_{dev}$ (dev = "cross-validation set"). Train each candidate model on $S_{train}$, evaluate on $S_{dev}$, pick lowest dev error. **Never** select using training error: higher-capacity models always look better there (you would always choose the 5th-degree polynomial).
- **Test set**: only for the final unbiased estimate. Dev error is optimistically **biased** because you selected the minimum (winner's curse): e.g. true errors all ~5.0 but best dev error reads 4.9 by chance.
- Do not make any decision (e.g. reverting to an older model) from test set results. Evaluating on test repeatedly just to report/track progress is fine. Benchmark datasets used by many researchers suffer unintentional overfitting (e.g. CIFAR). For product-only work with little data one may skip the test set (do not do this for papers or public claims).
- **Split sizes**: classic rules of thumb 70/30 (train/test) or 60/20/20 (train/dev/test) for small data (100 to a few thousand). With huge data (millions) dev/test can be ~1-5% or less: make dev/test **large enough to detect the performance differences you care about** (distinguishing 90% vs 90.01% needs 10k+ examples; 1-2% differences need ~1,000), no larger. Rest goes to training.
- Default: random shuffle if train/dev/test come from the same distribution. Mismatched distributions (e.g. phone speech vs smart-speaker speech) need more careful splits (Machine Learning Yearning, CS230).

**k-fold cross-validation** (small datasets)
- Split $S$ into $k$ pieces; for each of $k$ rounds, train on $k-1$ pieces and test on the held-out piece; **average the $k$ errors** to score a model. Repeat for each candidate (degree 1..5). Pick the best, then optionally **refit on 100% of the data** (usually done) rather than keeping $k$ classifiers.
- Typical $k=10$ (rarely 20). Uses data more efficiently (hold out $1/k$ instead of 30%) but costs $k$x compute.
- **Leave-one-out CV (LOOCV)**: $k=m$; use only when $m$ is tiny (< ~50 to 100). Switch to k-fold for larger $m$.
- The $k$ estimates are correlated (overlapping training sets), so their spread is not a trustworthy variance estimate. Rarely used for deep learning (too expensive).

**Feature selection** (special case of model selection when many irrelevant features, e.g. text, sensor data; not for pixels)
- **Forward search**: start with $\mathcal F=\emptyset$. Repeat: for each feature $j\notin\mathcal F$, train with $\mathcal F\cup\{j\}$ and evaluate on dev; add the single best feature to $\mathcal F$. Stop when adding features hurts or after a target size; keep the subset with best dev performance.
- **Backward search**: start with all features and remove one at a time. Both are greedy and compute-expensive.
- (+) Filter methods (rank by mutual information/correlation) are cheaper alternatives; L1 regularization performs selection implicitly.

### Worked example
(+) Polynomial degree selection with 5-fold CV on $m=100$: for $d=1..5$, split into 5 folds of 20. For each fold $f$, fit degree-$d$ regression on the other 80, compute squared error on fold $f$; average the 5 errors to get $\text{CV}(d)$. Suppose $\text{CV}=(10,\,5.1,\,5.0,\,7,\,10)$ -> pick $d=2$ or 3 (choose the simpler one when nearly tied), refit on all 100 points, evaluate once on the held-out test set.

### ML connection
- Bias/variance is the organizing principle for all later algorithms (decision trees, ensembles, neural nets); regularization, more data, fewer features reduce variance; richer features/models reduce bias.
- Regularization connects to SVM's $\|w\|^2$, MAP/Bayesian estimation, and Laplace smoothing (also a prior effect, Lec 06).
- Hyperparameters ($\lambda$, $C$, kernel width $\sigma$, $\tau$, degree) are chosen on dev/CV, never on train or test data.
- Theory (error decomposition, uniform convergence, VC dimension) is in the Friday section; next lectures cover decision trees and neural networks, performance metrics (F1).

### Quick recall
**Q:** What do high bias and high variance mean and look like? **A:** High bias: underfit, strong wrong assumptions, high train and test error. High variance: overfit, sensitive to the particular sample, low train error but high test error.
**Q:** Write L2-regularized linear regression and what $\lambda$ does. **A:** $J=\tfrac12\sum(y-\theta^Tx)^2+\tfrac\lambda2\|\theta\|^2$; $\lambda\to\infty$ underfits ($\theta\to0$), $\lambda=0$ may overfit.
**Q:** How does a Gaussian prior give L2 regularization? **A:** MAP: $\arg\max p(S|\theta)p(\theta)$ with $\theta\sim\mathcal N(0,\tau^2I)$ adds $-\|\theta\|^2/2\tau^2$ to the log-likelihood.
**Q:** Why not pick the model with the lowest training error? **A:** More complex models always fit training data better, so it always selects the most complex (overfit) one; use a held-out dev set.
**Q:** Why is the dev error not an unbiased estimate of final performance? **A:** You picked the model with the lowest dev error (selection effect); report on a never-used test set.
**Q:** Describe k-fold CV and its pros/cons vs hold-out. **A:** Train on $k-1$ folds, test on the remaining one, rotate, average the $k$ errors, then optionally refit on all data. Better data usage; $k$x compute. LOOCV is $k=m$, only for very small data.
**Q:** How large should dev/test sets be with big data? **A:** Just large enough to detect the performance differences you care about (can be only ~1-5% of data).
**Q:** Why can regularized logistic regression handle 10,000 features with 100 examples? **A:** The penalty constrains parameter magnitudes, reducing effective complexity and variance.
**Q:** Outline forward search feature selection. **A:** Start with no features; greedily add the single feature giving the best dev-set improvement each round; stop when no gain.
---

## Lec 09: Learning Theory (Section): Bias-Variance, ERM, Uniform Convergence, VC Dimension
### Key ideas
- **Core assumptions**: (1) training and test examples $(x,y)$ are drawn from one fixed data-generating distribution $\mathcal D$; (2) samples are drawn **independently** (i.i.d.). Without these little theory is possible.
- **Learning as a random process**: training set $S=\{(x^{(i)},y^{(i)})\}_{i=1}^m$ is a *random variable*; the learning algorithm is a *deterministic function* of $S$; so the output $\hat h$ (or $\hat\theta$) is also a random variable. Its distribution is the **sampling distribution**. In statistics the algorithm is called an **estimator**.
- $\theta^*$ (or $h^*$) = the "true"/best parameter: an unknown **constant** (no distribution). Hat = estimated (random); star = ideal (fixed).
- **Bias and variance (parameter view)**: repeat the experiment (draw a fresh size-$m$ sample, train) many times; each trained $\hat\theta$ is one dot of the sampling distribution.
  - **Bias** = is the sampling distribution centred on $\theta^*$? $\text{Bias}=\mathbb E[\hat\theta]-\theta^*$ (first moment).
  - **Variance** = how spread out the sampling distribution is, $\text{Var}(\hat\theta)$ (second moment). Intuitively: sensitivity to noise in the particular sample.
  - Bias and variance are independent properties of the *(algorithm, m)* pair; all four combinations (low/high bias x low/high variance) exist.
  - Data view: underfit = high bias, overfit = high variance.
- **As $m\to\infty$**: $\text{Var}(\hat\theta)\to 0$. The *rate* of decay is **statistical efficiency** (e.g. $1/m$ vs $1/m^2$).
- **Consistent** estimator: $\hat\theta\to\theta^*$ as $m\to\infty$. **Unbiased**: $\mathbb E[\hat\theta]=\theta^*$ for every $m$. High bias = the algorithm stays away from $\theta^*$ no matter how much data.
- **Fighting variance**: (a) more data; (b) **regularization** (L1/L2) - shrinks the effective hypothesis class (penalizes large $\theta$), so $\hat h$ has less room to wiggle; almost surely adds *some* bias, but usually a net win for predictive accuracy.
- **Fighting bias**: bigger hypothesis class $\mathcal H$ / different algorithm (typically raises variance: the tradeoff). Shrinking toward $h^*$ is impossible since $h^*$ is unknown.
- **Hypothesis-space picture** - three objects:
  - $g$: best possible hypothesis overall (may lie outside $\mathcal H$)
  - $h^*$: best hypothesis **in** class $\mathcal H$ (lowest generalization error)
  - $\hat h$: what we learn from finite data (random, lives in $\mathcal H$)
- **Risk definitions** (classification, 0-1 loss):
  - Generalization error / risk: $\varepsilon(h)=\mathbb E_{(x,y)\sim\mathcal D}\big[\mathbb 1\{h(x)\ne y\}\big]$
  - Empirical risk / training error: $\hat\varepsilon_S(h)=\frac1m\sum_{i=1}^m \mathbb 1\{h(x^{(i)})\ne y^{(i)}\}$
  - $\mathbb E_S[\hat\varepsilon_S(h)]=\varepsilon(h)$ for a *fixed* $h$ chosen before seeing $S$.
- **Error decomposition**:
  - **Bayes (irreducible) error** $\varepsilon(g)$: noise, e.g. same $x$ with different $y$.
  - **Approximation error** $\varepsilon(h^*)-\varepsilon(g)$: price of restricting to class $\mathcal H$ (property of the class).
  - **Estimation error** $\varepsilon(\hat h)-\varepsilon(h^*)$: price of finite data / imperfect algorithm.
  $$\varepsilon(\hat h)=\underbrace{[\varepsilon(\hat h)-\varepsilon(h^*)]}_{\text{estimation}}+\underbrace{[\varepsilon(h^*)-\varepsilon(g)]}_{\text{approximation}}+\underbrace{\varepsilon(g)}_{\text{irreducible}}$$
  - Estimation error = estimation variance + estimation bias; "variance" $\approx$ estimation variance (mostly from small data); "bias" $\approx$ estimation bias + approximation error. Related but *not identical* to bias-variance.
  - Bigger $\mathcal H$: approximation error down, estimation error/variance up.
- **ERM (Empirical Risk Minimization)**: $\hat h_{ERM}=\arg\min_{h\in\mathcal H}\hat\varepsilon_S(h)$. A specific class of learning algorithms (bias-variance holds for any algorithm; uniform-convergence theory needs ERM). Logistic loss etc. are treated as tractable surrogates for 0-1 loss.
- **Two questions**: (1) how does $\hat\varepsilon(h)$ relate to $\varepsilon(h)$? (2) how does $\varepsilon(\hat h)$ compare to $\varepsilon(h^*)$?
- **Tool 1 - Union bound**: for events $A_1..A_k$ (not necessarily independent) $P(A_1\cup\dots\cup A_k)\le\sum_i P(A_i)$.
- **Tool 2 - Hoeffding inequality**: $Z_1..Z_m\overset{iid}{\sim}\text{Bernoulli}(\phi)$, $\hat\phi=\frac1m\sum Z_i$, margin $\gamma>0$:
  $$P(|\hat\phi-\phi|>\gamma)\le 2\exp(-2\gamma^2 m)$$
  Needs bounded variables ($[0,1]$). Bound shrinks exponentially in $m$.
- **Single fixed $h$**: each $\mathbb 1\{h(x^{(i)})\ne y^{(i)}\}$ is Bernoulli with mean $\varepsilon(h)$, so $P(|\varepsilon(h)-\hat\varepsilon(h)|>\gamma)\le 2e^{-2\gamma^2m}$.
- **Problem**: $\hat h$ is chosen *using* $S$, so $\hat h$ and $S$ are dependent; the single-$h$ bound doesn't apply. Need **uniform convergence**: $\hat\varepsilon(h)$ close to $\varepsilon(h)$ simultaneously for **all** $h\in\mathcal H$.
- **Finite class, $|\mathcal H|=k$**: union bound over the $k$ events gives
  $$P(\exists h\in\mathcal H:\ |\varepsilon(h)-\hat\varepsilon(h)|>\gamma)\le 2k\,e^{-2\gamma^2 m}$$
  so with probability $\ge 1-2k e^{-2\gamma^2 m}$: $|\varepsilon(h)-\hat\varepsilon(h)|\le\gamma\ \ \forall h\in\mathcal H$.
- Set $\delta=2k e^{-2\gamma^2m}$: three coupled quantities (margin $\gamma$, failure prob. $\delta$, sample size $m$); fix two, solve for the third.
  - **Sample complexity**: to guarantee margin $\gamma$ with prob. $\ge1-\delta$:
  $$m\ \ge\ \frac{1}{2\gamma^2}\log\frac{2k}{\delta}$$
  - **Error bound (fix $m,\delta$)**: $\gamma=\sqrt{\frac{1}{2m}\log\frac{2k}{\delta}}$.
  - Note only **logarithmic** dependence on $k$.
- **ERM vs best-in-class** (with uniform convergence holding, prob. $\ge1-\delta$):
  $$\varepsilon(\hat h)\le\hat\varepsilon(\hat h)+\gamma\le\hat\varepsilon(h^*)+\gamma\le\varepsilon(h^*)+2\gamma$$
  - step 1: uniform convergence applied to $\hat h$; step 2: $\hat h$ minimises *empirical* risk so $\hat\varepsilon(\hat h)\le\hat\varepsilon(h^*)$; step 3: uniform convergence applied to $h^*$.
  $$\boxed{\varepsilon(\hat h)\le\varepsilon(h^*)+2\sqrt{\tfrac{1}{2m}\log\tfrac{2k}{\delta}}}$$
- **Infinite classes -> VC dimension**: VC$(\mathcal H)$ plays the role of "size" (expressiveness / capacity). The bound has the same shape with $\log k$ replaced by the VC dimension $d$:
  $$\varepsilon(\hat h)\le\varepsilon(h^*)+O\!\left(\sqrt{\tfrac{d}{m}\log\tfrac{m}{d}+\tfrac1m\log\tfrac1\delta}\right)$$
  Takeaway: required sample size is **on the order of the VC dimension** $m=O(d)$ for good generalization.
- (+) **VC dimension definition**: the size of the largest set of points that $\mathcal H$ can **shatter** (realise all $2^{n}$ labelings). Linear classifiers in $\mathbb R^n$ (with bias) have VC dim $n+1$; so for linear models sample complexity is roughly linear in the number of parameters.
- (+) **Why $\log k$ is nice**: parametrize with $p$ real parameters stored in 64-bit floats $\Rightarrow k=2^{64p}$, $\log k=O(p)$; again $m=O(p)$.
- (+) Union bound is loose (overlapping events), so bounds are conservative; they justify *scaling* (log in $k$, linear in $d$), not exact numbers.
- (+) Gotcha: non-convex optimizers (e.g. neural nets via SGD) may not return $\hat h_{ERM}$; treat the optimization gap as extra estimation error.

### Worked example
Finite class with $k=10{,}000$ hypotheses; want all training errors within $\gamma=0.05$ of true error with prob. $\ge 99\%$ ($\delta=0.01$):
$$m\ge\frac{1}{2(0.05)^2}\ln\frac{2\cdot10^4}{0.01}=200\cdot\ln(2\times10^6)\approx200\cdot14.5\approx2{,}900.$$
Then ERM's generalization error is within $2\gamma=0.10$ of the best in class. Quadrupling $k$ adds only $200\ln4\approx277$ samples; halving $\gamma$ quadruples $m$.

### ML connection
- Formalizes *why* the bias-variance curve behaves as it does: bigger/more flexible $\mathcal H$ (higher VC dim) -> lower approximation error, higher estimation error unless $m$ grows.
- Justifies regularization (shrinks effective class), hold-out validation, and "more data helps variance, not bias" diagnostics (high train error -> bias; large train/test gap -> variance).
- Links: regularization/Bayesian view (earlier), generalization of SVMs via margins (later bounds use margin instead of dimension), cross-validation. Also later lectures on practical bias/variance diagnosis and neural nets (huge VC dimension yet generalize: bounds are not tight there).

### Quick recall
**Q:** What makes $\hat\theta$ a random variable while $\theta^*$ is not? **A:** $\hat\theta=$ deterministic function of the random sample $S$; $\theta^*$ is a fixed unknown constant.
**Q:** Define bias and variance in terms of the sampling distribution. **A:** Bias = $\mathbb E[\hat\theta]-\theta^*$ (is it centred on the truth?); variance = spread of $\hat\theta$ over repeated samples of fixed size $m$.
**Q:** Split $\varepsilon(\hat h)$ into three parts. **A:** Estimation $[\varepsilon(\hat h)-\varepsilon(h^*)]$ + approximation $[\varepsilon(h^*)-\varepsilon(g)]$ + irreducible/Bayes $\varepsilon(g)$.
**Q:** State Hoeffding for Bernoulli means. **A:** $P(|\hat\phi-\phi|>\gamma)\le 2e^{-2\gamma^2m}$.
**Q:** Why is the single-hypothesis Hoeffding bound insufficient for ERM, and what fixes it? **A:** $\hat h$ depends on the training data; need all $h$ simultaneously: union bound over the class gives $2k e^{-2\gamma^2 m}$ (uniform convergence).
**Q:** Sample complexity for a finite class? **A:** $m\ge\frac1{2\gamma^2}\log\frac{2k}{\delta}$ for prob. $\ge1-\delta$ that all errors are within $\gamma$.
**Q:** Prove $\varepsilon(\hat h)\le\varepsilon(h^*)+2\gamma$. **A:** $\varepsilon(\hat h)\le\hat\varepsilon(\hat h)+\gamma\le\hat\varepsilon(h^*)+\gamma\le\varepsilon(h^*)+2\gamma$ (UC, ERM optimality, UC).
**Q:** What replaces $\log k$ for infinite classes and what is the takeaway? **A:** VC dimension $d$; sample size needed is $O(d)$.

---

## Lec 10: Decision Trees & Ensemble Methods (Bagging, Random Forests, Boosting)
### Key ideas
- **Decision tree** = non-linear model that partitions input space into axis-aligned regions via a sequence of yes/no questions ("20 questions"). Motivating example: skiing (month x latitude) has disjoint positive blobs that no linear boundary separates.
- **Training = greedy, top-down, recursive partitioning.** Finding optimal regions is intractable, so at each node pick the single best split, then recurse on each child.
- **Split**: for parent region $R_p$, choose feature $j$ and threshold $t$:
  $$S_p(j,t)=(R_1,R_2),\quad R_1=\{x\in R_p: x_j<t\},\ R_2=\{x\in R_p: x_j\ge t\}$$
- **Region loss** $L(R)$ with $\hat p_c$ = fraction of examples in $R$ with class $c$ (predict majority class):
  - Misclassification: $L_{mis}=1-\max_c\hat p_c$
  - **Cross-entropy / entropy**: $L_{cross}=-\sum_c\hat p_c\log_2\hat p_c$ (bits needed to communicate the class)
  - **Gini**: $L_{gini}=\sum_c\hat p_c(1-\hat p_c)$
- **Choose split to maximise loss reduction** (lecture corrected a sign slip):
  $$\max_{j,t}\ \Big[L(R_p)-\big(L(R_1)+L(R_2)\big)\Big]$$
  (+) with children weighted by size: $L(R_p)-\frac{|R_1|}{|R_p|}L(R_1)-\frac{|R_2|}{|R_p|}L(R_2)$ (information gain when $L$ = entropy).
- **Why not misclassification loss**: insensitive. Parent 900+/100- has 100 errors; split A -> (700+,100-)+(200+,0-) and split B -> (400+,100-)+(500+,0-) both still total 100 errors, though B is clearly better (isolates a pure region).
  - Geometric view: entropy and Gini are **strictly concave** in $\hat p$, so the children's weighted average lies strictly *below* the parent's value unless both children have the same $\hat p$ -> any informative split gains. Misclassification is piecewise-linear, so splits that keep both children on the same side of the majority threshold show zero gain.
- **Regression trees**: leaf predicts the **mean** $\hat y_m=\frac1{|R_m|}\sum_{i\in R_m}y_i$; loss is squared error $L_{sq}(R_m)=\frac1{|R_m|}\sum_{i\in R_m}(y_i-\hat y_m)^2$; same greedy splitting.
- **Categorical features**: ask questions on subsets of categories ("is location in {north}?"). With $q$ categories there are $2^q$ subsets, so costly for large $q$. (+) Binary classification shortcut: sort categories by fraction positive and scan linearly (optimal).
- **Overfitting**: grown to completion, a tree isolates each point -> **high variance, low bias**. Regularizers: minimum leaf size, max depth, max number of nodes.
  - **Minimum decrease in loss is a bad stopping rule**: with feature interactions, a first split may give little gain but enable a great second split (XOR-like). Instead **grow the full tree then prune backwards**, evaluating misclassification on a **validation set** for each candidate leaf removal.
- **Runtime**: $n$ examples, $f$ features, depth $d$ ($d\lesssim\log n$ for balanced trees).
  - Test time: $O(d)$ per example.
  - Train time: each point lies in $O(d)$ nodes, $O(f)$ work per point per node (sort / scan) $\Rightarrow O(nfd)$ - roughly the size of the data matrix times depth.
- **Pros**: easy to explain, interpretable, handle categorical variables, fast. **Cons**: high variance, **cannot model additive/linear structure** (e.g. boundary $x_1=x_2$ needs a staircase of many splits), hence low predictive accuracy alone.
- **Ensembling: why it helps.** Average of $N$ i.i.d. variables with variance $\sigma^2$ has variance $\sigma^2/N$. For identically distributed variables with pairwise correlation $\rho$:
  $$\text{Var}\Big(\frac1N\sum_i X_i\Big)=\rho\,\sigma^2+\frac{1-\rho}{N}\sigma^2$$
  Goal: many models (large $N$ kills 2nd term) that are as **decorrelated** as possible (small $\rho$). Ways: different algorithms; different training sets (expensive); **bagging**; **boosting**.
- **Bagging = Bootstrap AGGregation**
  - **Bootstrap**: treat training set $S$ as the population; draw $N$ examples **with replacement** from $S$ to get bootstrap sets $Z_1..Z_M$.
  - Train model $G_m$ on each $Z_m$, aggregate: $G(x)=\frac1M\sum_{m=1}^M G_m(x)$ (vote/average).
  - Reduces $\rho$ (via different resamples); increasing $M$ drives the second term down and **does not cause more overfitting**; keep adding until validation error plateaus.
  - Limit: bootstrap sets overlap heavily (each contains $\approx 63\%\approx$ two-thirds of the distinct points of $S$), so $\rho$ cannot reach 0.
  - Slightly **increases bias** (each model sees less distinct data), but variance drop dominates, especially for high-variance/low-bias base learners like deep trees.
  - (+) **Out-of-bag (OOB) error**: each point is left out of $\approx 37\%$ of bootstrap sets; evaluating it using only trees not trained on it gives a free validation estimate.
- **Random Forest** = bagged decision trees + **feature subsampling at each split** (consider only a random subset of features, typically $\sqrt f$ for classification, $f/3$ for regression). Further decorrelates trees (otherwise a dominant feature is chosen at the root by every tree).
- **Boosting**: reduces **bias**; models are added **sequentially**, each focusing on the previous mistakes.
  - Weak learners: **decision stumps** (depth-1 trees: high bias, low variance - good for boosting).
  - Loop: train stump on weighted data -> increase weights of misclassified examples -> train next stump on reweighted data -> ...
  - **AdaBoost**: classifier weight $\alpha_m=\tfrac12\log\frac{1-\text{err}_m}{\text{err}_m}$ (log-odds of correctness; (+) $\text{err}_m$ = weighted error); final $G(x)=\text{sign}\big(\sum_m\alpha_m G_m(x)\big)$; (+) example weights updated $w_i\leftarrow w_i\exp(\alpha_m\mathbb 1\{G_m(x_i)\ne y_i\})$, normalised.
  - Variants: **gradient boosting machines, XGBoost** (fit each new tree to the residual/gradient of the loss).
- **Bagging vs boosting**: bagging = parallel, average, reduces variance (use deep/high-variance trees). Boosting = sequential, additive, reduces bias (use shallow trees), can overfit if run too long.

### Worked example
Split comparison with entropy ($\log_2$). Parent $900{+},100{-}$: $\hat p=0.9$, $L=-0.9\log_2 0.9-0.1\log_2 0.1\approx0.469$.
- Split A: $(700,100)$ with 800 pts: $\hat p=0.875\to L\approx0.544$; $(200,0)$: $L=0$. Weighted children $=0.8\cdot0.544=0.435$. Gain $\approx0.034$.
- Split B: $(400,100)$ with 500 pts: $\hat p=0.8\to L\approx0.722$; $(500,0)$: $L=0$. Weighted children $=0.5\cdot0.722=0.361$. Gain $\approx0.108$.
Entropy correctly prefers B; misclassification gives 100 errors for parent and both splits (gain 0).

### ML connection
- First **non-linear** model after linear ones (GLMs, SVMs); alternative to kernels/neural nets for tabular data. Needs little preprocessing (no feature scaling).
- Direct application of **bias-variance** (Lec 09): single trees high variance, so bagging/random forests; stumps high bias, so boosting.
- Gradient-boosted trees (XGBoost, LightGBM) and random forests dominate tabular/Kaggle settings; neural nets (next lectures) dominate images/text/audio.
- Entropy used here reappears in cross-entropy loss for classification/softmax (Lec 11-12) and in information-theoretic views of ML.

### Quick recall
**Q:** Why is greedy splitting used? **A:** Finding the optimal partition is intractable; choose the best single split at each node top-down and recurse.
**Q:** Why is misclassification loss a poor splitting criterion? **A:** Not strictly concave, so it is insensitive: splits producing purer children can show zero gain; entropy/Gini are strictly concave and always reward informative splits.
**Q:** Write entropy and Gini for a region. **A:** $-\sum_c\hat p_c\log_2\hat p_c$ and $\sum_c\hat p_c(1-\hat p_c)$.
**Q:** Why avoid a "minimum loss decrease" stopping rule? **A:** Interactions: a weak split can enable a strong later split; grow fully then prune with a validation set.
**Q:** Variance of an average of $N$ correlated models? **A:** $\rho\sigma^2+\frac{1-\rho}{N}\sigma^2$ - need many models and low correlation.
**Q:** How does a random forest differ from plain bagging? **A:** At each split only a random feature subset is considered, decorrelating the trees (smaller $\rho$).
**Q:** Bagging vs boosting in bias/variance terms? **A:** Bagging lowers variance (parallel, deep trees); boosting lowers bias (sequential, reweighting mistakes, stumps).
**Q:** Weak points of decision trees? **A:** High variance/overfit, poor at additive/linear structure, lower accuracy than ensembles.

---

## Lec 11: Introduction to Neural Networks
### Key ideas
- **Deep learning** works now because of: (1) compute (GPUs, parallelism), (2) large digital datasets, (3) better algorithms/tricks. Models are very flexible and keep improving with more data; strong in vision, NLP, speech.
- **Logistic regression as a one-neuron network.** Image $64\times64\times3$ is flattened to $x\in\mathbb R^{12288}$.
  $$\hat y=a=\sigma(z),\quad z=wx+b,\quad w\in\mathbb R^{1\times12288},\ b\in\mathbb R$$
  (notation: $b=\theta_0$, $w=\theta_{1..n}$). Parameters: $12288+1$ (= edges + 1 bias per neuron). Parameter count depends on input size.
- **Two vocabulary equations**:
  - **Neuron = linear part + activation**: $z=wx+b,\ a=g(z)$.
  - **Model = architecture + parameters** (shipping a model = architecture file + parameter file).
- **Training recipe**: initialize $w,b$ -> define loss -> minimize by gradient descent (loop: compute gradients, update $\theta\leftarrow\theta-\alpha\nabla\theta$) -> predict.
- **Binary (logistic / cross-entropy) loss** from maximum likelihood:
  $$L(\hat y,y)=-\big[y\log\hat y+(1-y)\log(1-\hat y)\big]$$
  Uses $\sigma'(z)=\sigma(z)(1-\sigma(z))$.
- **Multi-label (several independent sigmoid neurons)**: $K$ neurons in one layer, each with its own $w_k,b_k$; labels are multi-hot vectors e.g. $(1,1,0)$; parameters $K(n+1)$ ($=3n+3$ for 3 classes). Neurons do not interact, so this is $K$ independent logistic regressions; robust to several objects in one image. Loss = sum of the $K$ binary losses; weakness: rare class gets little training signal.
- **Softmax multi-class (exactly one class)**: replace sigmoids with
  $$\hat y_k=\frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}},\qquad \sum_k\hat y_k=1$$
  - Outputs form a probability distribution; neurons now coupled through the denominator. Labels must be **one-hot** (e.g. $(0,1,0)$); multi-hot labels cannot be matched (sums to 2 vs 1).
  - Assumes at least one class is present (else add a "none" class). Predict $\arg\max$.
  - Same parameter count $K(n+1)$.
  - **Softmax cross-entropy loss**: $L=-\sum_{k=1}^K y_k\log\hat y_k$. (Naively summing binary losses would make gradients much messier because each output depends on all $z_j$.) (+) Its gradient w.r.t. logits is simply $\hat y-y$.
- **Regression variant** (e.g. predict cat's age): either softmax over age bins, or a single output neuron with **linear** or **ReLU** activation (non-negative output) and **L2 loss** $\|\hat y-y\|_2^2$ (L1 also possible). Choose output activation/loss by task: output layer size = number of classes (1 for binary/regression).
- **ReLU**: $\text{ReLU}(z)=\max(0,z)$ - almost linear, zero for negatives.
- **Multi-layer network (fully connected)**: layers of neurons; neurons within a layer do not connect. **Input layer**, **hidden layer(s)** (see only previous layer's abstraction), **output layer**. Square brackets $[l]$ index the layer, subscript the neuron, round brackets $(i)$ the example.
- Example $n\to3\to2\to1$ parameters: layer 1: $3n+3$; layer 2: $3\cdot2+2=8$; layer 3: $2\cdot1+1=3$. Most parameters sit in the first layer.
- **Hierarchical features** (intuition, not guaranteed): early neurons detect edges, next layers parts (ears, mouth), later layers whole objects. In house-price example hidden units might encode "school quality", "walkability", "family size" - but in practice we **fully connect** and let the network learn them (**end-to-end learning**; "black box": individual units are hard to interpret).
- **Forward propagation** (single example), with $a^{[0]}=x$:
  $$z^{[l]}=W^{[l]}a^{[l-1]}+b^{[l]},\qquad a^{[l]}=g^{[l]}(z^{[l]})$$
  - **Shapes** (layer sizes $n\to3\to2\to1$): $W^{[1]}:3\times n,\ W^{[2]}:2\times3,\ W^{[3]}:1\times2$; $b^{[1]}:3\times1,\ b^{[2]}:2\times1,\ b^{[3]}:1\times1$; $z^{[l]},a^{[l]}$ have shape (neurons in layer $l$) $\times1$. Rule: $W^{[l]}$ is $n_l\times n_{l-1}$. Always write down shapes when coding/deriving.
- **Vectorization over a batch of $m$ examples**: stack examples as columns, $X\in\mathbb R^{n\times m}$:
  $$Z^{[1]}=W^{[1]}X+b^{[1]},\ \ Z^{[1]}\in\mathbb R^{3\times m}$$
  Parameter shapes do **not** change. Adding $b\ (3\times1)$ to a $3\times m$ matrix works by **broadcasting** (b replicated $m$ times; automatic in NumPy). Enables GPU parallelism.
- **Cost vs loss**: loss $L^{(i)}$ for one example; cost $J=\frac1m\sum_{i=1}^mL^{(i)}$ for a batch. Derivatives are linear, so $\nabla J$ = average of $\nabla L$.
- **Batch GD** uses the whole batch (accurate gradient, slow per step); **SGD** updates per example (noisy, fast). (Mini-batch compromise in next lecture.)
- **Backprop idea** (derived next lecture): update $W^{[l]}\leftarrow W^{[l]}-\alpha\,\partial J/\partial W^{[l]}$, $b^{[l]}\leftarrow b^{[l]}-\alpha\,\partial J/\partial b^{[l]}$ for every layer. Start from the layer nearest the loss ($W^{[3]}$) because its link to the loss is shortest, then reuse already-computed terms via the **chain rule** going backwards:
  $$\frac{\partial J}{\partial W^{[3]}}=\frac{\partial J}{\partial a^{[3]}}\frac{\partial a^{[3]}}{\partial z^{[3]}}\frac{\partial z^{[3]}}{\partial W^{[3]}},\quad \frac{\partial J}{\partial W^{[2]}}=\frac{\partial J}{\partial z^{[3]}}\frac{\partial z^{[3]}}{\partial a^{[2]}}\frac{\partial a^{[2]}}{\partial z^{[2]}}\frac{\partial z^{[2]}}{\partial W^{[2]}}$$
  Route the chain through activations/linear outputs ($a^{[2]}$), not through other layers' weights, or you "get stuck".
- **Choosing architecture**: no formula; try several, compare on a **validation set**; harder problems (more variety, e.g. cat vs. day/night classification) need more data and deeper nets.

### Worked example
Parameter count and shapes for flattened $64\times64\times3$ image with 3 outputs (softmax or independent): $x\in\mathbb R^{12288}$, $W\in\mathbb R^{3\times12288}$, $b\in\mathbb R^3$ -> $3\cdot12288+3=36{,}867$ parameters. Softmax example: logits $z=(2,1,0)$ -> $e^z=(7.39,2.72,1)$, sum $=11.11$, $\hat y=(0.665,0.245,0.090)$; with true class 1, loss $=-\log0.665\approx0.41$.

### ML connection
- Logistic regression (Lec 2-3) = 1 neuron; softmax regression (GLM lecture) = a layer with softmax; linear regression = linear activation + L2 loss. A neural network stacks these, learning its own features (vs. hand-designed features/kernels in SVMs, Lec 7-8).
- Hidden layers + nonlinear activations are what give non-linearity (see Lec 12: without them depth collapses to linear regression).
- Same bias-variance/generalization concerns apply (Lec 09): more parameters = more flexibility; need data, validation, regularization.
- Contrast with PCA: PCA is unsupervised feature extraction; a neural net is supervised end-to-end.
- Next: backpropagation derivation and training tricks (Lec 12).

### Quick recall
**Q:** What are the two core equations to remember? **A:** Neuron = linear + activation; model = architecture + parameters.
**Q:** Parameter count of logistic regression on a $64\times64\times3$ image? **A:** $12288$ weights $+1$ bias $=12289$.
**Q:** Sigmoid-per-class vs softmax: when to use which? **A:** Independent sigmoids (multi-hot labels) when several classes can co-occur; softmax (one-hot) when exactly one class applies.
**Q:** What is the softmax cross-entropy loss? **A:** $-\sum_k y_k\log\hat y_k$ with $\hat y=\text{softmax}(z)$.
**Q:** Shapes in an $n\to3\to2\to1$ network? **A:** $W^{[1]}$: $3\times n$, $W^{[2]}$: $2\times3$, $W^{[3]}$: $1\times2$; biases $3\times1,2\times1,1\times1$.
**Q:** What is broadcasting and why needed? **A:** Replicating $b$ across the $m$ columns so $WX+b$ is defined for a batch without adding parameters.
**Q:** Loss vs cost? **A:** Loss is per example; cost is the average over the batch.
**Q:** Why does backprop start at the last layer? **A:** The last layer's weights are closest to the loss; their gradient is easy, and the chain rule lets earlier layers reuse those results.

---

## Lec 12: Backpropagation & Improving Neural Networks
### Key ideas
- **Setting**: network $n\to3\to2\to1$ with sigmoid activations, binary cross-entropy loss, batch cost $J=\frac1m\sum_iL^{(i)}$,
  $$L=-\big[y\log a^{[3]}+(1-y)\log(1-a^{[3]})\big],\quad a^{[3]}=\hat y.$$
  Gradient step: $W^{[l]}\leftarrow W^{[l]}-\alpha\frac{\partial J}{\partial W^{[l]}}$, same for $b^{[l]}$. Derivative is linear, so differentiate $L$ and average.
- **Direct derivative for last layer** ($z^{[3]}=W^{[3]}a^{[2]}+b^{[3]}$, $a^{[3]}=\sigma(z^{[3]})$). Using $\log'x=1/x$, $\sigma'=\sigma(1-\sigma)$, $\partial z^{[3]}/\partial W^{[3]}=a^{[2]T}$:
  $$\frac{\partial L}{\partial W^{[3]}}=-\Big[y\frac{1}{a^{[3]}}a^{[3]}(1-a^{[3]})-(1-y)\frac{1}{1-a^{[3]}}a^{[3]}(1-a^{[3]})\Big]a^{[2]T}=-(y-a^{[3]})\,a^{[2]T}=(a^{[3]}-y)\,a^{[2]T}$$
  - Terms cancel to give a clean result: **error $(a^{[3]}-y)$ times incoming activation**. Equivalent: $\frac{\partial L}{\partial z^{[3]}}=a^{[3]}-y$ (same form as logistic/linear regression).
  - Shape check: $W^{[3]}$ is $1\times2$, $a^{[2]}$ is $2\times1$, so the gradient must be $a^{[2]T}$ ($1\times2$). **Gradient has the same shape as the parameter.**
- **Chain rule for earlier layers** - reuse computed terms (path via activations, not via other weights):
  $$\frac{\partial L}{\partial W^{[2]}}=\underbrace{\frac{\partial L}{\partial a^{[3]}}\frac{\partial a^{[3]}}{\partial z^{[3]}}}_{=a^{[3]}-y}\cdot\frac{\partial z^{[3]}}{\partial a^{[2]}}\cdot\frac{\partial a^{[2]}}{\partial z^{[2]}}\cdot\frac{\partial z^{[2]}}{\partial W^{[2]}}$$
  - Correct, shape-consistent result (with $\odot$ = element-wise product):
  $$\boxed{\frac{\partial L}{\partial W^{[2]}}=\Big(W^{[3]T}(a^{[3]}-y)\ \odot\ a^{[2]}\odot(1-a^{[2]})\Big)\,a^{[1]T}}$$
  shapes: $W^{[3]T}(a^{[3]}-y)$ is $2\times1$; $a^{[2]}(1-a^{[2]})$ is $2\times1$; $a^{[1]T}$ is $1\times3$; result $2\times3=$ shape of $W^{[2]}$.
  - Naive chain-rule ordering gives shape mismatches; fix by **transposing and ordering terms** so dimensions match. Derivative of an element-wise activation always yields an **element-wise product** ($g'(z)$ for any activation).
- (+) **General backprop recurrences** (with $\delta^{[l]}=\partial L/\partial z^{[l]}$):
  $$\delta^{[L]}=a^{[L]}-y,\quad \delta^{[l]}=\big(W^{[l+1]T}\delta^{[l+1]}\big)\odot g'^{[l]}(z^{[l]}),\quad \frac{\partial L}{\partial W^{[l]}}=\delta^{[l]}a^{[l-1]T},\quad \frac{\partial L}{\partial b^{[l]}}=\delta^{[l]}$$
  For a batch, sum/average over examples: $\frac{\partial J}{\partial W^{[l]}}=\frac1m\Delta^{[l]}A^{[l-1]T}$.
- **Caching**: backprop needs $a^{[l]}$, $z^{[l]}$, $W^{[l]}$ from the forward pass; store them to avoid recomputation (trade memory for compute). Frameworks (autodiff) do this automatically, but understand it.
- **Activation functions** (hyperparameter; usually same activation within a layer):
  - **Sigmoid** $\sigma(z)=\frac1{1+e^{-z}}$, $\sigma'=\sigma(1-\sigma)$; range $(0,1)$; used at output for binary classification. Saturates for large $|z|$ (gradient $\approx0$): **vanishing gradients**.
  - **tanh** $\frac{e^z-e^{-z}}{e^z+e^{-z}}$, $\tanh'=1-\tanh^2$; range $(-1,1)$ (e.g. signed rewards); also saturates.
  - **ReLU** $\max(0,z)$, derivative $\mathbb 1\{z>0\}$; no saturation for $z>0$ (gradient 1 passes through); cheap; default for hidden layers and non-negative regression outputs (e.g. house price). (+) Can "die" if $z<0$ always.
- **Why non-linear activations**: with identity activations, $\hat y=W^{[3]}W^{[2]}W^{[1]}x+b'$ with $b'=W^{[3]}W^{[2]}b^{[1]}+W^{[3]}b^{[2]}+b^{[3]}$ = a single linear model regardless of depth. All representational power comes from non-linearity.
- **Input normalization**: $\mu=\frac1m\sum x^{(i)}$, $x\leftarrow x-\mu$; $\sigma^2=\frac1m\sum(x^{(i)}-\mu)^2$ (element-wise), $x\leftarrow x/\sigma$.
  - Why: avoids huge $z$ (saturation) and turns elongated loss contours into round ones so the gradient points toward the minimum -> fewer iterations.
  - **Use training-set $\mu,\sigma$ on dev/test data** (never recompute on test), so the network sees the same input distribution.
- **Vanishing/exploding gradients**: with $L$ layers and identity activations, $\hat y=W^{[L]}\cdots W^{[1]}x$. If each $W\approx1.5I$ -> $1.5^L$ explodes; if $0.5I$ -> $0.5^L$ vanishes. Same applies to backpropagated gradients. Remedy (partial): careful initialization (plus good activations, normalization).
- **Initialization intuition**: $z=\sum_{i=1}^{n}w_ix_i$ has $n$ terms, so larger fan-in $n$ needs smaller $w_i$ (about $1/n$ variance).
  - `W = np.random.randn(shape) * np.sqrt(1/n_prev)` - for sigmoid
  - `np.sqrt(2/n_prev)` - for ReLU (He initialization)
  - `np.sqrt(1/n_prev)` - **Xavier** for tanh
  - **Glorot**: $\sqrt{\frac{2}{n^{[l-1]}+n^{[l]}}}$ - balances forward fan-in and backward fan-out; very common.
  - **Random** (not constant/zero) to **break symmetry**, otherwise all neurons in a layer learn the same thing. Biases may start at 0.
- **Mini-batch gradient descent**: split $X,Y$ into batches $X^{\{t\}},Y^{\{t\}}$ (e.g. 1000 examples).
  - Loop: pick batch $t$ -> forward prop -> cost $J^{\{t\}}=\frac1{1000}\sum L$ -> backprop -> update all $W^{[l]},b^{[l]}$.
  - Trade-off: batch GD = vectorized, accurate but one update per full pass is slow (e.g. 1M images); SGD = fast updates but noisy and not vectorized; mini-batch = middle ground. Smaller batch -> noisier cost curve; cost trends down but jittery.
- **Momentum**: loss surface elongated in one direction -> plain GD zig-zags. Keep a velocity (exponentially weighted average of past gradients):
  $$v\leftarrow\beta v+(1-\beta)\,\nabla_wJ,\qquad w\leftarrow w-\alpha v$$
  Oscillating components cancel, consistent directions accumulate. (Common $\beta=0.9$.) Costs one extra variable per parameter.
  - **RMSProp and Adam** (Adam = momentum + RMSProp) are the most used optimizers (covered in CS230).
- All of the above (activation, init, batch size, $\alpha$, $\beta$, architecture) are **hyperparameters**: tune on a validation set. Regularization (L2, early stopping, etc.) also applies to nets.

### Worked example
Sanity check of $\partial L/\partial W^{[3]}$: $y=1$, $a^{[2]}=(0.5,0.8)^T$, $a^{[3]}=0.7$. Then $a^{[3]}-y=-0.3$ and
$$\frac{\partial L}{\partial W^{[3]}}=-0.3\,(0.5,\ 0.8)=(-0.15,\ -0.24)$$
so the update $W^{[3]}\leftarrow W^{[3]}-\alpha\cdot(\text{that})$ *increases* both weights, pushing $\hat y$ toward 1. Shape $1\times2$ matches $W^{[3]}$.

### ML connection
- Backprop = chain rule + caching; it is the general algorithm for computing gradients of any differentiable computation graph (autodiff in PyTorch/TF). Final-layer gradient $a-y$ is the same as in logistic regression, linear regression, and softmax (all GLMs with canonical loss).
- Optimization issues here (saturation, conditioning, init) are why deep nets needed ReLU, normalization, Xavier/He, Adam to train in practice; later deep learning courses extend this (batch norm, dropout, CNNs, RNNs).
- Normalization links to feature scaling for GD in linear/logistic regression; mini-batch SGD is the standard large-scale optimizer for all of these.
- Bias-variance (Lec 09): bigger networks = low bias/high variance -> regularization, more data; compare with ensembles of trees (Lec 10).

### Quick recall
**Q:** What is $\partial L/\partial W^{[3]}$ for sigmoid output + cross-entropy? **A:** $(a^{[3]}-y)\,a^{[2]T}$.
**Q:** Give $\partial L/\partial W^{[2]}$. **A:** $\big(W^{[3]T}(a^{[3]}-y)\odot a^{[2]}\odot(1-a^{[2]})\big)a^{[1]T}$.
**Q:** Why cache forward-pass values? **A:** Backprop needs $a^{[l]}$, $z^{[l]}$, $W^{[l]}$; storing avoids recomputing the forward pass (costs memory).
**Q:** Why do we need non-linear activations? **A:** Composition of linear layers is linear; depth adds nothing without non-linearity.
**Q:** Why can sigmoid/tanh cause vanishing gradients and how does ReLU help? **A:** For large $|z|$ their slope is $\approx0$, shrinking gradients layer by layer; ReLU has slope 1 for $z>0$.
**Q:** Why normalize inputs and which statistics for test data? **A:** Prevents saturation/ill-conditioned loss, speeds convergence; use the training mean and std for test data.
**Q:** Which initialization for ReLU, tanh, and why random? **A:** $\sqrt{2/n^{[l-1]}}$ (He) for ReLU, $\sqrt{1/n^{[l-1]}}$ (Xavier) for tanh, Glorot uses $\sqrt{2/(n^{[l-1]}+n^{[l]}})$; randomness breaks neuron symmetry.
**Q:** What does momentum do and what's the update? **A:** Averages past gradients to damp oscillation and speed along consistent directions: $v\leftarrow\beta v+(1-\beta)\nabla J$, $w\leftarrow w-\alpha v$.

---

## Lec 13: Debugging ML Models & Error Analysis
### Key ideas
- **Core message:** a new learning algorithm almost never works the first time, so ML development is largely a *debugging workflow*. The goal is to replace gut-feeling choices ("get more data", "tune lambda", "try a neural net") with **diagnostics** that tell you *which* fix is worth days or weeks of effort.
- Three tools: (1) diagnostics (bias vs variance; optimization algorithm vs optimization objective), (2) **error analysis** (what is broken, relative to perfect), (3) **ablative analysis** (what matters, relative to a much worse baseline).
- Recommended workflow for a *new* problem: build a **quick-and-dirty** baseline (e.g. logistic regression), run diagnostics, then decide the next step. Exception: in domains where you already know how much data/model capacity is needed (speech, face recognition), start with a more complex system.
- Running example: spam classifier, 100 hand-chosen word features, regularized logistic regression, 20% dev error (unacceptable). Candidate fixes and what each addresses:

| Fix | Addresses |
|---|---|
| More training examples | high variance |
| Smaller feature set | high variance |
| Larger feature set / email-header features | high bias |
| More gradient-descent iterations, Newton's method | optimization algorithm |
| Different $\lambda$ | bias/variance trade-off (also changes objective) |
| Switch to SVM / neural net | optimization objective (and bias) |

#### Diagnostic 1: bias vs variance (the single most useful tool)
- Use a **dev / hold-out CV set**, not the test set, for diagnosis.
- **High variance (overfitting):** training error $\ll$ dev error (large gap). Learning curve (error vs. number of training examples $m$): gap shrinks as $m$ grows, so there is room left; dev error still decreasing with $m$ (weaker signal, hard to extrapolate).
- **High bias (underfitting):** training error itself is already above the desired performance; small gap between train and dev error. Plateaus: **more data alone will never reach the target**.
- Training error *increases* with $m$ (with 1-5 examples almost any model fits perfectly); dev error *decreases* with $m$.
- Under IID train/dev/test, dev error decays roughly as $1/\sqrt{m}$ toward the **Bayes error** (irreducible error from noisy/ambiguous data, e.g. blurry X-rays), which need not be 0.
- Desired level of performance is often human-level performance, or a business requirement.
- Reading the fixes: high variance $\Rightarrow$ more data, fewer features, more regularization. High bias $\Rightarrow$ more/better features, larger model, less regularization.
- (+) Rule of thumb: compare four numbers: desired error, train error, dev error. (desired vs train) gap = bias problem; (train vs dev) gap = variance problem.

#### Diagnostic 2: optimization algorithm vs optimization objective
- Setup: regularized logistic regression (BLR) maximizes $J(\theta)=\sum_i \log p(y^{(i)}|x^{(i)};\theta)-\lambda\|\theta\|^2$, but what you *care about* is a metric $a(\theta)$ such as weighted accuracy (non-spam errors penalized more). An SVM (linear kernel, parameters $\theta_{SVM}$) beats BLR on $a(\theta)$: $a(\theta_{SVM})>a(\theta_{BLR})$.
- Why not maximize $a(\theta)$ directly? It is non-differentiable (indicator function); optimizing it exactly is NP-hard.
- **Test:** evaluate $J$ on both parameter vectors.
  - Case 1: $J(\theta_{SVM}) > J(\theta_{BLR})$. BLR failed to maximize its own objective $\Rightarrow$ **optimization algorithm problem** (run longer, better optimizer, Newton's method, fix convergence).
  - Case 2: $J(\theta_{SVM}) \le J(\theta_{BLR})$. BLR did maximize $J$ well, yet SVM scores better on $a$ $\Rightarrow$ **objective is wrong** (change loss/model, $\lambda$, SVM with $C$, etc.).
- Newton's method = fix algorithm; changing the model/loss/SVM = fix objective; tuning $\lambda$ is *usually* used for bias/variance but technically changes the objective.
- There is no single obvious fix for a wrong objective; you brainstorm, but at least you know which category to search.

#### Same logic on a bigger system: autonomous helicopter (RL)
- Pipeline: (1) build a simulator, (2) choose a cost function $J(\theta)$ (e.g. squared error from desired position), (3) run RL to minimize $J$, giving controller $\theta_{RL}$. Controller flies worse than a human pilot. Which of the 3 to improve?
- Assume all true: simulator accurate AND RL minimizes $J$ well AND $J$ is a good cost $\Rightarrow$ would fly well in reality. It doesn't, so at least one is false. Isolate it (like binary search in software debugging):
  1. **Simulator test:** does $\theta_{RL}$ fly well in simulation but poorly in reality? $\Rightarrow$ fix the simulator (sim-to-real gap).
  2. **RL algorithm vs cost test:** compare $J(\theta_{human})$ vs $J(\theta_{RL})$.
     - $J(\theta_{human}) < J(\theta_{RL})$: RL algorithm fails to minimize $J$ $\Rightarrow$ improve the RL algorithm.
     - $J(\theta_{human}) \ge J(\theta_{RL})$ but human flies better: the cost function does not capture good flying $\Rightarrow$ fix the cost function.
- Bottleneck shifts after each fix; rerun diagnostics to re-prioritize. Each of these could be a PhD thesis, so diagnostics stop you sinking years into the wrong component.
- Practical notes: noise is deliberately injected in simulators for robustness (too much noise can make sim performance worse than reality). Good cost functions are hard to write (e.g. defining a "good bank turn"), which is a real research problem.

#### Error analysis (explain the gap between current and perfect)
- For **pipelines** (e.g. face-recognition door lock: background removal $\to$ face detection $\to$ eye/nose/mouth segmentation $\to$ logistic regression), attribute final error to components.
- Procedure: on the dev set, replace one component at a time with **ground truth / perfect output** (e.g. Photoshop background, hand-labelled face boxes) and measure the end-to-end accuracy gain.
- Example: baseline 85%; perfect background removal 85.1% (+0.1, ignore); perfect face detection 91% (+5.9, high priority); perfect eye segmentation +4%; final classifier perfect = 100%.
- Can be done **cumulatively** (keep earlier components perfect) or **one-at-a-time**; if unsure, do both and compare.
- It is a prioritization aid, not a formula: combine with judgement about how hard each component is to improve.
- If perfecting a component *lowers* accuracy (rare), investigate rather than ignore; weird phenomena are bugs.
- Cautionary tale: someone wrote a PhD on better background removal, which barely moved overall accuracy. Optimizing for papers differs from optimizing for a working product.
- With small datasets (100s of examples), well-designed multi-component pipelines often beat a single monolithic model.
- (+) Same idea for a single model: manually inspect misclassified dev examples, tag them by category (e.g. misspelled-word spam, phishing, etc.), and count which category dominates.

#### Ablative analysis (explain the gap between current and much worse)
- Opposite direction: **remove** components one at a time from the full system to see how much each contributes.
- Spam example: logistic regression with all clever features 99%; baseline simple LR 94%. Remove spelling correction, sender-host features, email-header features, JavaScript/text parser, URL fetching... Biggest drop (e.g. 4%) from removing the text parser $\Rightarrow$ it matters most.
- Uses: understand what actually matters (good for papers/reports), double down on high-value features, drop costly features that contribute little.
- Order is arbitrary: do cumulative removal or remove-one-and-restore.

### Worked example
Spam filter, diagnosing 20% dev error:
1. Plot learning curves. Train error 2%, dev error 20%, gap large, dev curve still falling $\Rightarrow$ **variance**. Fixes: more data, fewer features, larger $\lambda$.
2. If instead train error 18%, dev 20% $\Rightarrow$ **bias**. Fixes: add features (e.g. header features), richer model (kernel SVM, NN), smaller $\lambda$.
3. If error on non-spam is too high even though SVM does better: compute $J(\theta_{SVM})$ vs $J(\theta_{BLR})$ to decide between "optimize longer/better" and "change the loss/weighted objective".

### ML connection
- Applies to every supervised algorithm in the course (linear/logistic regression, SVM, neural nets, trees). Builds on bias-variance trade-off and regularization (earlier lectures on learning theory and model selection) and train/dev/test splits.
- The helicopter example is revisited in the reinforcement-learning lectures ($J$ becomes reward, $\theta_{RL}$ the policy).
- Contrast with next topic: unsupervised learning (Lec 14 onward) has no labels, so these diagnostics shift (e.g. choose $k$ by downstream use).
- Modern echo: "error analysis" = inspecting dev-set mistakes; "ablation study" = standard in papers.

### Quick recall
**Q:** How do you tell high bias from high variance using learning curves? **A:** High variance: big gap between train and dev error, dev error still decreasing with more data. High bias: train error itself is above target and the gap is small; more data alone will not reach the target.

**Q:** Name fixes for high variance vs high bias. **A:** Variance: more data, fewer features, more regularization. Bias: more/better features, bigger/more expressive model, less regularization.

**Q:** What is Bayes error and why does it matter? **A:** The irreducible error from noisy/ambiguous data; dev error decays (about $1/\sqrt m$) toward it, not necessarily to 0, so set the desired performance accordingly.

**Q:** You have $J$ (what you optimize) and $a$ (what you care about); model A beats your model B on $a$. How do you decide between an optimizer problem and an objective problem? **A:** Compute $J$ at both solutions. If $J(\theta_A)>J(\theta_B)$, B's optimizer failed to maximize $J$ (algorithm problem). If $J(\theta_A)\le J(\theta_B)$, B maximized $J$ fine but $J$ is the wrong objective.

**Q:** Why not just maximize accuracy directly? **A:** It is non-differentiable and NP-hard to optimize; we use a smooth surrogate like log-likelihood.

**Q:** Difference between error analysis and ablative analysis? **A:** Error analysis plugs in *perfect* components to see where the remaining error to 100% comes from; ablative analysis *removes* components from the full system to see how much each contributes over a weak baseline.

**Q:** In the helicopter debugging, what does "human cost lower than RL cost" imply? **A:** The RL algorithm is not minimizing the cost well, so improve the RL algorithm. If the human has higher cost but flies better, the cost function is wrong.

**Q:** Why should you start with a quick-and-dirty implementation on a new problem? **A:** You cannot know in advance whether you will hit bias, variance, or optimization problems; a fast baseline plus diagnostics tells you where to invest.

---

## Lec 14: Clustering (k-means), Mixture of Gaussians & the EM Algorithm
### Key ideas
- **Unsupervised learning:** data is only $\{x^{(1)},\dots,x^{(m)}\}$, no labels; the task is to find structure (clusters, densities, subspaces).

#### k-means clustering
- Goal: partition data into $k$ clusters with centroids $\mu_1,\dots,\mu_k$. Uses: market segmentation, image color compression, grouping news articles.
- Algorithm:
  1. Initialize centroids $\mu_1,\dots,\mu_k$. Most common in practice: pick $k$ random training examples as the initial centroids.
  2. Repeat until convergence:
     - **Assign:** $c^{(i)} := \arg\min_j \|x^{(i)}-\mu_j\|^2$ (L2 norm; squared or not gives the same argmin).
     - **Update:** $\mu_j := \dfrac{\sum_{i=1}^m \mathbb 1\{c^{(i)}=j\}\,x^{(i)}}{\sum_{i=1}^m \mathbb 1\{c^{(i)}=j\}}$ (mean of points assigned to $j$).
- Distortion cost: $J(c,\mu)=\sum_{i=1}^m \|x^{(i)}-\mu_{c^{(i)}}\|^2$. Each step (assign, update) can only decrease $J$ (coordinate descent), and $J\ge 0$, so $J$ converges. On huge data you often stop early when $J$ decreases slowly.
- **Local minima:** $J$ is non-convex; run k-means many times (10/100/1000) from different random inits and keep the run with lowest $J$.
- **Choosing $k$:** usually by hand, driven by the downstream purpose (e.g. marketing can run 4 campaigns, not 100; how much to compress an image). The number of clusters is inherently ambiguous. AIC/BIC criteria exist but are rarely used.
- (+) k-means implicitly assumes roughly spherical, similarly-sized clusters; it is a hard-assignment special case of a mixture of Gaussians with equal spherical covariances.

#### Density estimation & anomaly detection
- Model $p(x)$ from unlabeled data; flag a new $x$ as **anomalous** if $p(x)<\epsilon$.
- Example: aircraft engines with vibration and heat features. A point can be anomalous only in the *combination* of features (each feature individually in range), so you need a joint density with correlations.
- No standard textbook distribution fits an L-shaped / multi-modal blob, so use a **mixture of Gaussians**.
- Other uses: cell-tower faults, network intrusion / hacked computers.

#### Mixture of Gaussians (MoG) model
- Latent (hidden/unobserved) variable $z^{(i)}\in\{1,\dots,k\}$.
  - $z^{(i)}\sim \text{Multinomial}(\phi)$, so $p(z^{(i)}=j)=\phi_j$, $\sum_j\phi_j=1$.
  - $x^{(i)}\mid z^{(i)}=j \sim \mathcal N(\mu_j,\Sigma_j)$.
- Marginal: $p(x)=\sum_{j}p(x|z=j)\,p(z=j)=\sum_j \phi_j\,\mathcal N(x;\mu_j,\Sigma_j)$. Can represent multi-modal, skewed, thin+fat mixtures; more components give richer densities.
- Differences from GDA: $z$ is $k$-valued not binary, each component gets its own $\Sigma_j$ (convention; can be tied), and crucially **$z$ is not observed**.
- If $z$ were known, MLE (identical to GDA formulas): $\phi_j=\frac1m\sum_i\mathbb 1\{z^{(i)}=j\}$, $\mu_j=\frac{\sum_i \mathbb 1\{z^{(i)}=j\}x^{(i)}}{\sum_i\mathbb 1\{z^{(i)}=j\}}$, and $\Sigma_j$ the weighted scatter.

#### EM for MoG (intuitive version): soft k-means
- **E-step:** compute soft assignments (posterior via Bayes' rule)
$$w_j^{(i)} = p(z^{(i)}=j\mid x^{(i)};\phi,\mu,\Sigma)=\frac{\phi_j\,\mathcal N(x^{(i)};\mu_j,\Sigma_j)}{\sum_{l=1}^k \phi_l\,\mathcal N(x^{(i)};\mu_l,\Sigma_l)}$$
- **M-step:** MLE formulas with indicator replaced by $w_j^{(i)}$ (since $E[\mathbb 1\{z=j\}]=w_j^{(i)}$):
$$\phi_j=\frac1m\sum_i w_j^{(i)},\quad \mu_j=\frac{\sum_i w_j^{(i)}x^{(i)}}{\sum_i w_j^{(i)}},\quad \Sigma_j=\frac{\sum_i w_j^{(i)}(x^{(i)}-\mu_j)(x^{(i)}-\mu_j)^T}{\sum_i w_j^{(i)}}$$
- Each point has total weight 1 spread over components (e.g. 0.8 to Gaussian 1, 0.2 to Gaussian 2). k-means = **hard** assignment; EM = **soft** assignment.
- Converges to a **local optimum** of the likelihood, so initialize from several random starts.

#### Jensen's inequality (needed for the rigorous derivation)
- $f$ convex ($f''\ge0$): $f(E[X])\le E[f(X)]$. If $f$ strictly convex, equality iff $X$ is constant (w.p. 1).
- $f$ concave (e.g. $\log$): inequality flips, $f(E[X])\ge E[f(X)]$, i.e. $\log E[\cdot]\ge E[\log\cdot]$.
- Memory aid: draw a chord between two points of a convex function; the chord's midpoint (= $E f(X)$) lies above the function value at the mean ($f(EX)$).

#### General EM derivation
- Model $p(x,z;\theta)$, observe only $x$. Log-likelihood:
$$\ell(\theta)=\sum_i\log p(x^{(i)};\theta)=\sum_i\log\sum_{z^{(i)}}p(x^{(i)},z^{(i)};\theta)$$
  (no closed-form maximizer because of the log of a sum).
- For any distribution $Q_i$ over $z^{(i)}$ ($\sum_z Q_i(z)=1$), multiply and divide by $Q_i$, view the sum as an expectation under $Q_i$, then apply concave Jensen:
$$\ell(\theta)=\sum_i\log\sum_{z}Q_i(z)\frac{p(x^{(i)},z;\theta)}{Q_i(z)}\;\ge\;\sum_i\sum_{z}Q_i(z)\log\frac{p(x^{(i)},z;\theta)}{Q_i(z)}$$
- The right side is a **lower bound** on $\ell(\theta)$ for any $Q$ and $\theta$.
- **Tightness:** equality needs the ratio $p(x^{(i)},z;\theta)/Q_i(z)$ to be constant in $z$. So $Q_i(z)\propto p(x^{(i)},z;\theta)$; normalizing gives
$$Q_i(z^{(i)})=p(z^{(i)}\mid x^{(i)};\theta)\quad\text{(posterior)}$$
- **EM algorithm:** repeat until convergence
  - **E-step:** $Q_i(z^{(i)}) := p(z^{(i)}\mid x^{(i)};\theta)$ (builds the lower bound touching $\ell$ at current $\theta$).
  - **M-step:** $\theta := \arg\max_\theta \sum_i\sum_{z^{(i)}}Q_i(z^{(i)})\log\frac{p(x^{(i)},z^{(i)};\theta)}{Q_i(z^{(i)})}$.
- Picture: the E-step draws a lower-bound curve tangent to $\ell(\theta)$ at the current $\theta$; the M-step jumps to the bound's maximum; repeat. $\ell$ never decreases; converges to a **local** optimum only.
- Why EM instead of maximizing $\ell$ directly: for MoG, factor analysis and similar, the M-step has a closed-form solution (weighted MLE), while the original objective does not.
- With $z$ continuous, sums over $z$ become integrals; every step is unchanged.

### Worked example
1-D mixture of two Gaussians, $\phi_1=\phi_2=0.5$, $\mu_1=0,\mu_2=4$, $\sigma^2=1$ for both. For $x=1$: $\mathcal N(1;0,1)\propto e^{-0.5}=0.607$, $\mathcal N(1;4,1)\propto e^{-4.5}=0.011$. So $w_1=0.607/(0.607+0.011)\approx0.98$, $w_2\approx0.02$. In the M-step this point contributes 98% of its weight to $\mu_1$'s average and 2% to $\mu_2$'s. A point at $x=2$ (midpoint) gets $w_1=w_2=0.5$, whereas k-means would assign it fully to one cluster.

### ML connection
- k-means $\to$ MoG/EM: hard to soft assignments; both need restarts due to local optima.
- EM is the general tool for any latent-variable model $p(x,z;\theta)$: factor analysis (next lecture, continuous $z$), HMMs, topic models.
- MoG vs GDA: GDA is supervised (labels known, closed-form MLE); MoG is the unsupervised analogue.
- (+) EM can be viewed as coordinate ascent on $J(\theta,Q)$ (lower bound); next lecture formalizes this and shows how to monitor convergence.
- (+) Pitfall: a Gaussian whose covariance collapses onto a single point drives the likelihood to infinity; add a small diagonal term to $\Sigma_j$ or use a prior.
- Anomaly detection with a fitted $p(x)$ is the practical payoff; midterm material ends with EM.

### Quick recall
**Q:** State the two steps of k-means. **A:** Assign each point to its nearest centroid; recompute each centroid as the mean of its assigned points. Repeat until assignments stop changing.

**Q:** Why does k-means converge, and to what? **A:** Distortion $J=\sum\|x^{(i)}-\mu_{c^{(i)}}\|^2$ is non-increasing at each step and bounded below by 0, so it converges, but only to a local minimum; run multiple random initializations and pick the lowest $J$.

**Q:** How do you pick $k$? **A:** Usually by the downstream need (number of campaigns, compression level); AIC/BIC exist but are rarely used.

**Q:** Write the E-step for a mixture of Gaussians. **A:** $w_j^{(i)}=\dfrac{\phi_j\mathcal N(x^{(i)};\mu_j,\Sigma_j)}{\sum_l \phi_l\mathcal N(x^{(i)};\mu_l,\Sigma_l)}$, the posterior $p(z^{(i)}=j|x^{(i)})$.

**Q:** How do M-step formulas relate to GDA's MLE? **A:** Same formulas with the indicator $\mathbb 1\{z=j\}$ replaced by its expectation $w_j^{(i)}$, e.g. $\mu_j=\sum_i w_j^{(i)}x^{(i)}/\sum_i w_j^{(i)}$.

**Q:** Which direction does Jensen's inequality go for $\log$? **A:** $\log$ is concave, so $\log E[X]\ge E[\log X]$; this gives the lower bound on the log-likelihood.

**Q:** What choice of $Q_i$ makes the bound tight and why? **A:** $Q_i(z)=p(z|x^{(i)};\theta)$, because it makes $p(x,z;\theta)/Q_i(z)=p(x^{(i)};\theta)$ constant in $z$, which is the equality condition of Jensen.

**Q:** Does EM find the global maximum? **A:** No; it monotonically increases the log-likelihood and converges to a local optimum.

---

## Lec 15: EM Convergence & Factor Analysis
### Key ideas

#### Recap: EM as coordinate ascent
- Lower bound: $J(\theta,Q)=\sum_i\sum_{z^{(i)}}Q_i(z^{(i)})\log\dfrac{p(x^{(i)},z^{(i)};\theta)}{Q_i(z^{(i)})}$, and $\ell(\theta)\ge J(\theta,Q)$ for all $\theta,Q$.
- **E-step:** maximize $J$ over $Q$ (gives $Q_i=p(z^{(i)}|x^{(i)};\theta)$, so $J=\ell$). **M-step:** maximize $J$ over $\theta$. Alternating maximization over one block of variables at a time = **coordinate ascent**.
- **Monitoring convergence:** $\ell(\theta)$ (or $J$) increases monotonically each iteration; plot it and stop when it plateaus.
- Deriving the M-step for MoG: take $\sum_i\sum_j w_j^{(i)}\log\frac{\phi_j\,\mathcal N(x^{(i)};\mu_j,\Sigma_j)}{w_j^{(i)}}$, differentiate w.r.t. $\mu_j,\Sigma_j$ (and w.r.t. $\phi_j$ with a Lagrange multiplier for $\sum_j\phi_j=1$), set to 0. E.g. $\mu_j=\sum_iw_j^{(i)}x^{(i)}/\sum_iw_j^{(i)}$.
- For continuous $z$, replace $\sum_z$ by $\int dz$; every EM derivation step still holds.

#### Why factor analysis: $m \lesssim n$ regime
- MoG works when $m\gg n$. Motivating cases: $n=100$ sensors but $m=30$ days; psychological surveys with 100 attributes and 30 people; small-data problems in healthcare/manufacturing.
- Single Gaussian MLE: $\mu=\frac1m\sum x^{(i)}$, $\Sigma=\frac1m\sum(x^{(i)}-\mu)(x^{(i)}-\mu)^T$. If $m\le n$, $\Sigma$ is **singular** (rank $\le m-1$): $|\Sigma|=0$, $\Sigma^{-1}$ undefined, density is $0/0$ in the formula; geometrically all mass lies on an affine subspace through the data (infinitely thin contours), giving zero density just off it.
- Fixes tried:
  - **Diagonal $\Sigma$** (axis-aligned contours; $n$ parameters, MLE $\Sigma_{jj}$ = per-feature variance). Invertible but assumes all features **uncorrelated**; poor for correlated sensors.
  - **Isotropic $\Sigma=\sigma^2I$** (circular contours; 1 parameter, $\sigma^2$ = average of the per-feature variances). Even worse, but it is a building block for FA.
  - Wishart/inverse-Wishart prior (add a small multiple of identity to the MLE): numerically fixes singularity but is not a good model for many datasets.
- **Goal of factor analysis:** high-dimensional Gaussian that is fittable with few examples, yet captures *some* correlations.

#### Factor analysis model
- Latent $z\in\mathbb R^d$ with $d<n$ (e.g. $d=3,n=100,m=30$), generative model:
$$z\sim\mathcal N(0,I),\qquad x=\mu+\Lambda z+\epsilon,\quad \epsilon\sim\mathcal N(0,\Psi)$$
  equivalently $x|z\sim\mathcal N(\mu+\Lambda z,\Psi)$.
- Parameters: $\mu\in\mathbb R^n$, $\Lambda\in\mathbb R^{n\times d}$ (factor loading matrix), $\Psi\in\mathbb R^{n\times n}$ **diagonal** (independent per-feature noise).
- Intuition: a few ($d$) hidden driving factors determine all $n$ observations linearly; each coordinate then gets its own independent noise. Data lie near a $d$-dimensional **affine subspace** (a "pancake") plus a little axis-aligned fuzz.
- Sampling picture: draw $z$ in $\mathbb R^d$, map to $\mu+\Lambda z$ in $\mathbb R^n$ (a $d$-dim subspace), then add noise from $\mathcal N(0,\Psi)$ at each point.
- Marginal covariance: $x\sim\mathcal N(\mu,\ \Lambda\Lambda^T+\Psi)$. Full-rank (thanks to $\Psi$) and invertible, with only $nd+n$ covariance parameters instead of $\sim n^2/2$.
- Original use: psychological testing; here: anomaly detection with $p(x)$ for sensor networks.
- Works poorly if the data genuinely does not lie near a low-dim subspace, but with $m\ll n$ you cannot fit richer models anyway.
- No closed-form MLE for $\Lambda,\Psi,\mu$, so use **EM**.

#### Gaussian identities needed
- Partition $x=\begin{bmatrix}x_1\\x_2\end{bmatrix}$ ($x_1\in\mathbb R^r$, $x_2\in\mathbb R^s$), $\mu=\begin{bmatrix}\mu_1\\\mu_2\end{bmatrix}$, $\Sigma=\begin{bmatrix}\Sigma_{11}&\Sigma_{12}\\\Sigma_{21}&\Sigma_{22}\end{bmatrix}$.
- **Marginal:** $x_1\sim\mathcal N(\mu_1,\Sigma_{11})$.
- **Conditional:** $x_1|x_2\sim\mathcal N(\mu_{1|2},\Sigma_{1|2})$ with
$$\mu_{1|2}=\mu_1+\Sigma_{12}\Sigma_{22}^{-1}(x_2-\mu_2),\qquad \Sigma_{1|2}=\Sigma_{11}-\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}$$
  (+) (formula was looked up in lecture; memorize the shape: shift by regression on the observed part, shrink the covariance).

#### EM for factor analysis (sketch of derivation)
1. **Joint of $(z,x)$** is Gaussian:
$$\begin{bmatrix}z\\x\end{bmatrix}\sim\mathcal N\!\left(\begin{bmatrix}0\\\mu\end{bmatrix},\begin{bmatrix}I&\Lambda^T\\\Lambda&\Lambda\Lambda^T+\Psi\end{bmatrix}\right)$$
   - $E[z]=0$, $E[x]=\mu+\Lambda E[z]+E[\epsilon]=\mu$.
   - Lower-right block: $E[(\Lambda z+\epsilon)(\Lambda z+\epsilon)^T]=\Lambda E[zz^T]\Lambda^T+E[\epsilon\epsilon^T]=\Lambda\Lambda^T+\Psi$ (cross terms vanish since $z,\epsilon$ independent, zero mean).
   - Off-diagonal block: $\text{Cov}(z,x)=E[z(\Lambda z)^T]=\Lambda^T$.
2. **E-step:** $Q_i(z^{(i)})=p(z^{(i)}|x^{(i)};\theta)$ is Gaussian (by the conditional formula):
$$\mu_{z^{(i)}|x^{(i)}}=\Lambda^T(\Lambda\Lambda^T+\Psi)^{-1}(x^{(i)}-\mu),\qquad \Sigma_{z|x}=I-\Lambda^T(\Lambda\Lambda^T+\Psi)^{-1}\Lambda$$
   Store these mean vectors and the (shared) covariance as the representation of $Q_i$ (continuous $z$ cannot be stored as a table of $w_{ij}$).
3. **M-step:** maximize $\sum_i\int Q_i(z)\log\frac{p(x^{(i)},z;\mu,\Lambda,\Psi)}{Q_i(z)}dz$ over $\mu,\Lambda,\Psi$. Full algebra is in the lecture notes; two tricks:
   - **Trick 1:** do not expand $\int Q_i(z)\,z\,dz$ with the Gaussian density; recognize it as the **expectation** $E_{z\sim Q_i}[z]=\mu_{z^{(i)}|x^{(i)}}$, already computed in the E-step. Similarly $E[zz^T]=\Sigma_{z|x}+\mu\mu^T$.
   - **Trick 2:** when a $\log$ sits in front of a Gaussian density, plug the density in; log cancels exp, leaving a quadratic in the parameters. Its expectation under a Gaussian is again quadratic, so differentiate and set to 0 (easy).
- (+) Resulting updates: $\mu=\frac1m\sum_i x^{(i)}$; $\Lambda=\big(\sum_i (x^{(i)}-\mu)\mu_{z|x}^{(i)T}\big)\big(\sum_i E[z^{(i)}z^{(i)T}]\big)^{-1}$; $\Psi_{jj}$ = average diagonal residual (take only the diagonal).

### Worked example
$d=1,n=2$, $\Lambda=\begin{bmatrix}2\\1\end{bmatrix}$, $\mu=0$, $\Psi=\text{diag}(1,2)$ (second coordinate noisier). Draw 7 values $z^{(i)}\sim\mathcal N(0,1)$; they map to points $\Lambda z$ exactly on the line $x_2=x_1/2$; then add independent noise with std $(1,\sqrt2)$ to each coordinate, giving scatter around that line. Marginal covariance $\Lambda\Lambda^T+\Psi=\begin{bmatrix}4+1&2\\2&1+2\end{bmatrix}=\begin{bmatrix}5&2\\2&3\end{bmatrix}$: correlated features (off-diagonal 2) from a single factor, with only 2 loading + 2 noise parameters.

### ML connection
- FA, like MoG, is a latent-variable density model fit by EM; the difference is continuous Gaussian $z$ (subspace structure) vs discrete $z$ (cluster structure).
- FA is probabilistic: models $p(x)$, enabling anomaly detection. **PCA (next lecture) is non-probabilistic**; probabilistic PCA corresponds to FA with $\Psi=\sigma^2I$ (isotropic noise, which is why Option 2 above matters).
- Data regime guidance: $m\gg n$ use full-covariance Gaussian or MoG; $m\lesssim n$ use FA (or regularized/diagonal covariances).
- Same $\Lambda z$ idea appears later in PCA, ICA ($x=As$), autoencoders.
- Broader theme: small-data problems are under-served relative to big-data ones; simple structured models matter there.

### Quick recall
**Q:** Why is EM called coordinate ascent? **A:** It maximizes the lower bound $J(\theta,Q)$ alternately over $Q$ (E-step) and over $\theta$ (M-step); $\ell(\theta)$ is monotonically non-decreasing, so plot it to monitor convergence.

**Q:** Why does a full-covariance Gaussian fail when $m\le n$? **A:** The MLE $\Sigma$ has rank $\le m-1<n$, so it is singular (zero determinant, no inverse), the density is undefined/degenerate, concentrated on a lower-dim affine subspace.

**Q:** What are the limitations of diagonal and isotropic covariances? **A:** They fix invertibility but assume features are uncorrelated (isotropic also equal-variance), so they cannot capture correlations between sensors.

**Q:** Write the factor analysis model and its marginal. **A:** $z\sim\mathcal N(0,I_d)$, $x=\mu+\Lambda z+\epsilon$, $\epsilon\sim\mathcal N(0,\Psi)$ with $\Psi$ diagonal; $x\sim\mathcal N(\mu,\Lambda\Lambda^T+\Psi)$.

**Q:** What does the E-step compute for FA? **A:** The Gaussian posterior $z|x\sim\mathcal N(\Lambda^T(\Lambda\Lambda^T+\Psi)^{-1}(x-\mu),\ I-\Lambda^T(\Lambda\Lambda^T+\Psi)^{-1}\Lambda)$, via the Gaussian conditional formula.

**Q:** Give the conditional-Gaussian formula. **A:** $\mu_{1|2}=\mu_1+\Sigma_{12}\Sigma_{22}^{-1}(x_2-\mu_2)$, $\Sigma_{1|2}=\Sigma_{11}-\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}$.

**Q:** Two algebra tricks for the FA M-step? **A:** (1) Interpret $\int Q_i(z)z\,dz$ as an expectation $=\mu_{z|x}$ rather than integrating. (2) Plug the Gaussian density in when it sits inside a $\log$, because log cancels the exponential and leaves a quadratic.

**Q:** Why is the diagonal $\Psi$ essential? **A:** It says all correlation between features is explained by the low-dim factors $z$; noise is independent per feature. This keeps parameter count low and $\Lambda\Lambda^T+\Psi$ invertible.

---

## Lec 16: PCA (Principal Component Analysis) & Intro to ICA
### Key ideas

#### Setup: PCA
- **Non-probabilistic** unsupervised method (no $p(x)$). Assumes data lies approximately on a low-dimensional **linear subspace** of $\mathbb R^n$; finds that subspace and reduces dimension $n\to k$, $k\ll n$.
- Motivating examples: height in cm and in inches (really 1-D); two vibration sensors measuring the same machine shaking; pilot skill and enjoyment sharing one "aptitude" factor. Real use: $n\sim10^4\to k\sim10^2$-$10^3$ (2D to 1D is only for whiteboards).

#### Preprocessing (do before PCA)
- Zero the mean: $\mu=\frac1m\sum x^{(i)}$, $x^{(i)}\leftarrow x^{(i)}-\mu$.
- Rescale each feature to unit variance: $x_j^{(i)}\leftarrow x_j^{(i)}/\sigma_j$, with $\sigma_j^2=\frac1m\sum_i (x_j^{(i)})^2$.
- Why: without centering, the "principal direction" points toward the data's offset from origin; without scaling, features with large units (km vs cm) dominate. (+) Skip scaling only if all features already share units/scale.

#### Derivation (maximum variance view)
- Find unit vector $u$ ($\|u\|=1$) so projections $u^Tx^{(i)}$ have maximum spread:
$$\max_{\|u\|=1}\ \frac1m\sum_{i=1}^m (x^{(i)T}u)^2=\max_{\|u\|=1}\ u^T\Big(\frac1m\sum_i x^{(i)}x^{(i)T}\Big)u=\max_{\|u\|=1}u^T\Sigma u$$
  where $\Sigma=\frac1m\sum_ix^{(i)}x^{(i)T}$ is the data covariance matrix (data already centered).
- Lagrangian: $\mathcal L=u^T\Sigma u-\lambda(u^Tu-1)$; $\nabla_u\mathcal L=2\Sigma u-2\lambda u=0\Rightarrow \Sigma u=\lambda u$. So $u$ is an **eigenvector**, and the objective equals $u^T\Sigma u=\lambda$, so pick the **principal (top) eigenvector**.
- **Equivalent view (homework):** minimize the sum of squared orthogonal projection distances from points to the line. By Pythagoras, $\|x\|^2=\|\text{proj}\|^2+\|\text{residual}\|^2$ with $\|x\|^2$ fixed, so maximizing projected variance = minimizing reconstruction error.
- **General $k$:** $u_1,\dots,u_k$ = top-$k$ eigenvectors of $\Sigma$ (largest eigenvalues $\lambda_1\ge\dots\ge\lambda_k$). $\Sigma$ is symmetric positive semi-definite, so eigenvectors are **orthogonal** (an orthonormal basis of the $k$-dim subspace). Library eigensolvers (e.g. NumPy `eigh`) return them sorted by eigenvalue.

#### Compress and reconstruct
- New representation: $y^{(i)}=\begin{bmatrix}u_1^Tx^{(i)}\\\vdots\\u_k^Tx^{(i)}\end{bmatrix}\in\mathbb R^k$, i.e. $y=U^Tx$ with $U=[u_1\cdots u_k]$.
- Reconstruction: $x^{(i)}\approx\sum_{j=1}^k y_j^{(i)}u_j=Uy^{(i)}$; reconstructions lie exactly on the $k$-dim subspace inside $\mathbb R^n$.
- **Train/test:** compute $\mu$, scales, and $U$ on the **training set only**; apply the *same* transformation to test data. Never refit PCA on the test set.
- Also: (+) the same fixed $U$ is needed at deployment.

#### Choosing $k$
- Fraction of variance retained: $\dfrac{\sum_{j=1}^k\lambda_j}{\sum_{j=1}^n\lambda_j}$. Typically choose smallest $k$ retaining 90-99% (95% common); often gives ~10x compression with little signal loss.

#### When to use PCA (and when not to)
- **Good uses:**
  - Visualization (project to 2D/3D). Example: 50-electrode monkey-brain recordings reduced to 3D to see the neural state trajectory during planning and reaching.
  - Compression for efficiency (memory, bandwidth, training speed of an expensive learner such as an SVM) when the data is truly low-rank-ish.
- **Questionable uses:**
  - Reducing overfitting: works about as often as it fails; prefer **regularization**.
  - Nearest-neighbor matching in reduced space (early face matching, "eigenfaces"): unreliable.
  - Interpreting individual eigenvectors (e.g. "eigenface 5 = glasses"): individual eigenvectors are numerically **unstable** (small perturbations to data can rotate the basis, especially with nearly equal eigenvalues). What *is* stable is the **subspace spanned by the top-$k$** eigenvectors.
- **Rule of thumb:** before adding PCA to a pipeline, first try the raw features; add PCA only if you need visualization or to cut compute/memory.
- PCA rarely overfits; it would only be a concern when $k$ is close to $m$ (then the subspace is poorly determined).
- Always use orthogonal bases for $u_j$.

#### Taxonomy of the unsupervised algorithms so far

| | Data lies in low-dim subspace | Data lies in clusters |
|---|---|---|
| **Probabilistic (models $p(x)$; fit by EM)** | Factor analysis | Mixture of Gaussians |
| **Non-probabilistic** | PCA | k-means |

- Probabilistic ones suit density estimation/anomaly detection; non-probabilistic ones suit compression, visualization, segmentation (k-means for market segments, gene clusters).
- EM applies whenever there is a model $p(x,z)$ with latent $z$ (discrete as in MoG, or continuous Gaussian as in FA).
- Probabilistic PCA (PPCA) exists and is a special case of FA with isotropic noise.
- Use FA when you want a density (e.g. anomaly detection) with $m\lesssim n$; use PCA when you just need a projection.

#### ICA (Independent Components Analysis): problem setup only
- PCA finds orthogonal axes of maximum variance; **ICA finds statistically independent sources** that were mixed together.
- **Cocktail party problem:** $n$ speakers, $n$ microphones. Each microphone records a linear mixture.
- Sources $s^{(i)}\in\mathbb R^n$ ($s_j^{(i)}$ = speaker $j$'s signal at time $i$); observed $x^{(i)}=As^{(i)}$ where $A$ is the unknown **mixing matrix**, i.e. $x_j^{(i)}=\sum_kA_{jk}s_k^{(i)}$.
- Goal: find the **unmixing matrix** $W=A^{-1}$ so that $s^{(i)}=Wx^{(i)}$, with $s_j^{(i)}=w_j^Tx^{(i)}$ ($w_j^T$ = $j$th row of $W$). Recordings must be time-synchronized across microphones.
- **Ambiguities** (inherent, usually harmless):
  - **Permutation:** order of recovered sources unknown.
  - **Sign (and scale):** a source can be recovered as $-s_j$ (negated audio sounds the same). (+) Scale is also ambiguous since $A$ and $s$ can trade a factor.
- Why separation is possible: independent non-Gaussian sources (e.g. uniform on $[-1,1]$, a square in $(s_1,s_2)$ space) become a **parallelogram** after mixing; $W$ maps it back to a square with independent axes. (+) For Gaussian sources the rotation ambiguity cannot be resolved, so ICA requires **non-Gaussian** sources (developed next lecture).
- Initially assume #sources = #microphones.

### Worked example
Two features after centering with covariance $\Sigma=\begin{bmatrix}1&0.9\\0.9&1\end{bmatrix}$. Eigen-decomposition: $\lambda_1=1.9$ with $u_1=\tfrac1{\sqrt2}(1,1)^T$, $\lambda_2=0.1$ with $u_2=\tfrac1{\sqrt2}(1,-1)^T$. Retained variance for $k=1$: $1.9/2.0=95\%$. A point $x=(2,1.8)$ maps to $y=u_1^Tx=(2+1.8)/\sqrt2\approx2.69$, reconstruction $yu_1=(1.9,1.9)$ (close to the original; residual lies along $u_2$).

### ML connection
- Connects to factor analysis (previous lecture): PCA is the non-probabilistic cousin; both model data near a low-dim subspace. PCA is also the SVD of the data matrix (right singular vectors are the eigenvectors of $\Sigma$).
- Standardization/centering links to gradient-descent conditioning in supervised learning.
- Use as a preprocessing step before supervised learners only when justified (compute/memory); regularization is preferred for overfitting.
- Later in the course ICA is derived via maximum likelihood with non-Gaussian source densities, and then reinforcement learning begins.
- (+) Related later methods: autoencoders (nonlinear PCA), t-SNE/UMAP for visualization.

### Quick recall
**Q:** What does PCA optimize, and what is the solution? **A:** Maximize projected variance $u^T\Sigma u$ subject to $\|u\|=1$; the solution is the top eigenvector of $\Sigma$ (top-$k$ eigenvectors for $k$ dimensions).

**Q:** Why equivalent to minimizing projection distance? **A:** $\|x\|^2$ is fixed and equals (projection length)$^2$ + (residual distance)$^2$ by Pythagoras; maximizing the first minimizes the second.

**Q:** Why center and standardize first? **A:** Without centering the first direction points toward the mean offset instead of the direction of variation; without scaling, large-unit features dominate the variance.

**Q:** How do you compress and decompress a point? **A:** Compress $y=U^Tx\in\mathbb R^k$; decompress $\hat x=Uy=\sum_jy_ju_j$, which lies on the $k$-dim subspace.

**Q:** How do you choose $k$? **A:** Smallest $k$ with $\sum_{j\le k}\lambda_j/\sum_j\lambda_j\ge$ 90-99% (variance retained).

**Q:** Should eigenvectors be recomputed on the test set? **A:** No. Fit centering, scaling and $U$ on training data only, and reuse them for test/deployment data.

**Q:** When is PCA a bad idea? **A:** As a default overfitting remedy (use regularization), for reading meaning into single eigenvectors (unstable; only the top-$k$ subspace is stable), or when raw features already work and compute is fine.

**Q:** State the ICA model and its ambiguities. **A:** $x=As$, find $W=A^{-1}$ so $s=Wx$; recovery is only up to permutation of sources and sign (and scale); needs non-Gaussian independent sources.

---

## Lec 17: ICA (Density Derivation & MLE) and Intro to Reinforcement Learning / MDPs
### Key ideas
**Part A: Independent Component Analysis (ICA), finishing up**
- Setup (cocktail party): $n$ independent sources $s^{(i)}\in\mathbb{R}^n$ ($s_j^{(i)}$ = sound of speaker $j$ at time $i$). Observed mixtures $x^{(i)} = A s^{(i)}$. Goal: find unmixing $W \approx A^{-1}$ so $s^{(i)} = W x^{(i)}$. Rows of $W$: $w_j^T$, so $s_j = w_j^T x$. Examples are time steps (index $i$ or $t$).
- **Why ICA is possible only for non-Gaussian sources**: if $s_1,s_2$ are independent standard Gaussians, the joint density is rotationally symmetric, so any rotation of the axes gives equally valid sources (rotational ambiguity) and $W$ cannot be identified. The Gaussian is the only rotationally symmetric distribution with independent coordinates. Non-Gaussian sources (e.g. uniform on $[-1,1]$) have distinguishable axes.
- **Inherent ambiguities** (unavoidable, harmless for audio): (1) permutation (which output is "speaker 1"), (2) sign flip $s_j\to -s_j$ (and in general scaling of each source).
- **CDF vs PDF**: $F(s)=P(S\le s)$, goes 0 to 1, $p_s(s)=F'(s)$. In ICA we *specify a CDF* for each source, differentiate to get density.
- **Density of a linear transform** ($x=As$, $s=Wx$): the naive $p_x(x)=p_s(Wx)$ is WRONG for continuous variables (fine only for discrete pmfs). Correct:
$$p_x(x) = p_s(Wx)\,|W|$$
 where $|W|$ is the determinant (absolute value). Intuition: determinant measures local stretching of volume; must rescale to keep total probability 1.
 - 1-D check: $s\sim U[0,1]$, $x=2s$. $x\sim U[0,2]$ with height $1/2$; formula gives $|W|=1/2$. OK.
- **Choice of source density**: need a smooth CDF going 0 to 1 that is not Gaussian: use the **sigmoid** $g(s)=1/(1+e^{-s})$ as CDF, so $p_s(s)=g'(s)=g(s)(1-g(s))$. This has **heavier tails** than a Gaussian (more extreme outliers), a good fit for voices and many natural signals. The two-sided exponential (**Laplace**) density also works well. Sigmoid is a default that stuck historically (Bell and Sejnowski).
- **Independence assumption (key)**: sources speak independently, so
$$p(s)=\prod_{j=1}^n p_s(s_j)\;\Rightarrow\; p(x)=\Big(\prod_{j=1}^n p_s(w_j^T x)\Big)\,|W|$$
- **Log-likelihood** (only $x$ observed):
$$\ell(W)=\sum_{i=1}^m\Big(\sum_{j=1}^n \log g'(w_j^Tx^{(i)}) + \log|W|\Big)$$
- **Stochastic gradient ascent** (uses $\nabla_W|W| = |W|(W^{-1})^T$; full derivation in notes):
$$W := W + \alpha\left(\begin{bmatrix}1-2g(w_1^Tx^{(i)})\\ \vdots\\ 1-2g(w_n^Tx^{(i)})\end{bmatrix}x^{(i)T} + (W^T)^{-1}\right)$$
- **Algorithm**: init $W$ randomly; run SGA over examples (time steps) until convergence; recover $s^{(i)}=Wx^{(i)}$; play each recovered source column back.
- **Number of mics vs speakers**: mics $=$ speakers: standard. mics $>$ speakers: works (extra sources come out silent, or model $A$ as $n_{mics}\times n_{src}$ with noise). mics $<$ speakers: open research ($W$ not square, $A^{-1}$ nonexistent); e.g. 1 mic, 2 voices of very different pitch sometimes separable, unreliable.
- **Applications**: EEG artifact removal (each electrode records a sum of brain "voices"; ICA isolates heartbeat and eye-blink components, remove them, reconstruct clean EEG for downstream decoding). Natural image patches: ICA components are edge detectors (links to sparse coding, V1 theories, Google cat network). Nonlinear ICA is not solved; hierarchical sparse coding is an under-explored route.
- (+) Practical: ICA needs mean-centering and usually whitening (PCA) as preprocessing; the above is the "natural-gradient-free" form of Infomax ICA.

**Part B: Reinforcement Learning (RL) motivation**
- Supervised learning needs the "right answer" $y$ per input; for helicopter control, chess, driving there is no single right action. RL instead takes a **reward function** (good dog / bad dog); the algorithm discovers behaviour that maximizes reward. Designer's job: specify reward, not behaviour.
- Typical reward for games: $+1$ win, $-1$ loss, $0$ tie.
- **Credit assignment problem**: reward arrives late (lose at move 50 because of a blunder at move 20; car crashes after braking caused by an earlier mistake); algorithm must work out which earlier actions deserve credit or blame.
- **MDP = 5-tuple $(S, A, \{P_{sa}\}, \gamma, R)$**
 - $S$: states (chess positions; helicopter position, orientation, velocity)
 - $A$: actions (stick positions; legal moves)
 - $P_{sa}(s')$: transition probabilities, distribution over next state after taking $a$ in $s$; $\sum_{s'}P_{sa}(s')=1$
 - $\gamma\in[0,1)$: discount factor
 - $R: S\to\mathbb{R}$ (or $S\times A$): reward
- **Dynamics**: $s_0 \xrightarrow{a_0} s_1\xrightarrow{a_1}s_2\cdots$ with $s_{t+1}\sim P_{s_ta_t}$ (Markov property: next state depends only on current state and action).
- **Total payoff** (discounted return): $R(s_0)+\gamma R(s_1)+\gamma^2R(s_2)+\cdots$
- **Why discount**: (1) time value of money / prefer rewards sooner and penalties later; (2) pragmatic: keeps return bounded (geometric series, $\le R_{max}/(1-\gamma)$) so algorithms and convergence proofs work; with $\gamma=1$ returns can diverge. Typical $\gamma$ like 0.99.
- **Goal**: choose actions to maximize $\mathbb{E}[\text{total payoff}]$. Output is a **policy** $\pi:S\to A$ (controller). **Executing** $\pi$ means: in state $s$ always take $a=\pi(s)$.
- **Running example (Russell and Norvig gridworld)**: 11 states (3x4 grid, one wall cell), actions N/S/E/W. Noisy motion: intended direction w.p. 0.8, each perpendicular direction w.p. 0.1; bumping a wall means staying put. Rewards: $+1$ at (4,3), $-1$ at (4,2), $-0.02$ elsewhere (living penalty pushes the agent to hurry and not loiter). Example: from (3,1) action N: 0.8 to (3,2), 0.1 to (4,1), 0.1 to (2,1), else 0.
 - Optimal policy makes subtle trade-offs: near the $-1$ cell it takes a longer but safer route (go West instead of risking a 0.1 slip into $-1$).
- Transition probabilities often unknown; commonly **learned from data** (e.g. 0.7/0.115/0.115 rather than 0.8/0.1/0.1). Chess: opponent's reply is stochastic part of the transition.

### Worked example
Density change of variables, 1-D: $s\sim U[0,1]$, $p_s(s)=\mathbf 1\{0\le s\le1\}$, $x=2s$ so $W=1/2$.
$$p_x(x)=p_s(Wx)\,|W| = \tfrac12\,\mathbf 1\{0\le x/2\le 1\}=\tfrac12\mathbf 1\{0\le x\le 2\}$$
It integrates to 1. Without the $|W|$ factor it would integrate to 2.

Discounted return: with $\gamma=0.9$, rewards $(-0.02,-0.02,+1)$ at $t=0,1,2$: $-0.02-0.018+0.81=0.772$.

### ML connection
- Completes the unsupervised block: k-means, EM/mixture of Gaussians, factor analysis, PCA, ICA (all take unlabeled $x$ only; find clusters, subspaces, independent sources). PCA finds uncorrelated (orthogonal) directions by variance; ICA finds statistically independent directions and needs non-Gaussianity.
- ICA is MLE for a generative model $x=As$, same recipe as GDA/EM: write $p(x;W)$, maximize log-likelihood by gradient ascent.
- RL is the 4th major topic. Unlike supervised learning there is no label, only delayed scalar reward. The MDP is the formalism; next lectures: value function, Bellman equations, value/policy iteration, learning $P_{sa}$ from data.
- Related: sparse coding, representation learning, signal processing (EEG, fMRI).

### Quick recall
**Q:** Why can ICA not separate Gaussian sources? **A:** Independent standard Gaussians give a rotationally symmetric joint density, so any rotation of the recovered axes fits equally well; $W$ is unidentifiable.
**Q:** What ambiguities remain even for non-Gaussian sources? **A:** Permutation of sources and sign (more generally scale) of each source.
**Q:** If $x=As$ and $s\sim p_s$, what is $p_x$? **A:** $p_x(x)=p_s(Wx)|W|$ with $W=A^{-1}$; the determinant corrects for volume stretching.
**Q:** What density do we assume for each source and why? **A:** $p_s=g'$ where $g$ is the sigmoid CDF (or Laplace). It is non-Gaussian with heavy tails, matching voices and natural signals.
**Q:** What is the ICA log-likelihood? **A:** $\ell(W)=\sum_i\big(\sum_j\log g'(w_j^Tx^{(i)})+\log|W|\big)$, maximized by stochastic gradient ascent; then $s=Wx$.
**Q:** What are the 5 components of an MDP? **A:** $(S,A,\{P_{sa}\},\gamma,R)$: states, actions, transition probabilities, discount factor, reward.
**Q:** What is the discounted total payoff and why is $\gamma<1$ used? **A:** $\sum_t\gamma^tR(s_t)$; prefers earlier rewards, keeps the sum bounded and algorithms convergent.
**Q:** What is the credit assignment problem? **A:** Deciding which of the many earlier actions caused a delayed reward or penalty.

---

## Lec 18: Value Functions, Bellman Equations, Value & Policy Iteration
### Key ideas
- **MDP recap**: $(S,A,\{P_{sa}\},\gamma,R)$. Goal: find policy $\pi:S\to A$ maximizing $\mathbb{E}[R(s_0)+\gamma R(s_1)+\gamma^2R(s_2)+\dots]$. Number of deterministic policies is $|A|^{|S|}$ (exponential), so brute force is hopeless.
- **Absorbing (terminal) state**: e.g. the $\pm1$ cells; once reached, no more reward. Code as $P_{sa}(s')=0$ for all $s'$ (or an extra state that loops to itself with zero reward).
- **Three objects to define**: $V^\pi$, $V^*$, $\pi^*$.
- **Value function of a policy**:
$$V^\pi(s)=\mathbb{E}\big[R(s_0)+\gamma R(s_1)+\gamma^2R(s_2)+\cdots \,\big|\, \pi, s_0=s\big]$$
 (expected discounted return when starting in $s$ and following $\pi$). "Value function" is overloaded: $V^\pi$ is for a specific (possibly bad) policy; $V^*$ is the optimal one.
- **Bellman equation for $V^\pi$**: factor one $\gamma$ out of the tail so the tail is $V^\pi(s_1)$:
$$V^\pi(s)=R(s)+\gamma\sum_{s'}P_{s\pi(s)}(s')\,V^\pi(s')$$
 immediate reward + $\gamma\times$ expected future value; $s'\sim P_{s,\pi(s)}$.
- **Solving for $V^\pi$ exactly**: it is a **linear system** of $|S|$ equations in $|S|$ unknowns: $V^\pi=R+\gamma P^\pi V^\pi \Rightarrow V^\pi=(I-\gamma P^\pi)^{-1}R$ (+). Cost roughly cubic in $|S|$; trivial for 11 states, painful for $10^6$.
- **Optimal value function**: $V^*(s)=\max_\pi V^\pi(s)$.
- **Bellman equation for $V^*$**:
$$V^*(s)=R(s)+\gamma\max_{a\in A}\sum_{s'}P_{sa}(s')\,V^*(s')$$
- **Optimal policy from $V^*$**:
$$\pi^*(s)=\arg\max_{a}\sum_{s'}P_{sa}(s')\,V^*(s')$$
 ($R(s)$ and $\gamma>0$ do not affect the argmax). One-step lookahead, cheap once $V^*$ known.
- Key fact: $V^*(s)=V^{\pi^*}(s)\ge V^\pi(s)$ for all $s$ and all $\pi$; the *same* $\pi^*$ is optimal in every state.
- **Strategy**: (1) compute $V^*$, (2) extract $\pi^*$ by argmax.

**Value iteration (VI)**
1. Initialize $V(s)=0$ for all $s$.
2. Repeat until convergence: for every $s$, $V(s):=R(s)+\gamma\max_a\sum_{s'}P_{sa}(s')V(s')$.
- **Synchronous update**: compute RHS for all states from the old $V$, then overwrite all at once (= applying the **Bellman backup operator**, $V:=\mathcal{B}(V)$; vectorizes well, standard default). **Asynchronous (in-place/Gauss-Seidel)**: update states one by one using freshly updated values. Both converge to $V^*$. (Lecture mislabeled the two at one point; synchronous = all at once.)
- **Convergence**: $\mathcal{B}$ is a $\gamma$-contraction in sup norm: $\|\mathcal{B}V-\mathcal{B}V'\|_\infty\le\gamma\|V-V'\|_\infty$ (+), so error shrinks geometrically by factor $\gamma$ per sweep: $\gamma=0.99$ needs hundreds of iterations, $\gamma=0.9$ dozens. $V$ approaches $V^*$ asymptotically, never exactly.

**Policy iteration (PI)**
1. Initialize $\pi$ randomly.
2. Repeat until $\pi$ stops changing:
 - (a) **Policy evaluation**: solve the linear system for $V:=V^\pi$.
 - (b) **Policy improvement**: $\pi(s):=\arg\max_a\sum_{s'}P_{sa}(s')V(s')$ (greedy w.r.t. $V$).
- Converges in a **finite** number of iterations to exactly $\pi^*$ (finite number of policies, monotone improvement (+)).

**VI vs PI**
- Small state space (up to a few hundred states): PI is fast (few iterations, exact linear solve) and may be faster.
- Large state space (thousands to millions): solving a linear system is expensive, so VI is preferred (and is what is seen most in practice).
- VI gives $V\to V^*$ asymptotically, policy extracted at the end; PI produces a new policy every iteration and terminates exactly.

**Putting it together when $P_{sa}$ is unknown (model-based RL loop)**
1. Execute some policy (initially random) in the MDP to gather experience.
2. Estimate transitions by MLE:
$$\hat P_{sa}(s')=\frac{\#\{\text{took } a \text{ in } s,\ \text{landed in } s'\}}{\#\{\text{took } a \text{ in } s\}}$$
 If the denominator is $0$ (never tried), use uniform $1/|S|$. Laplace smoothing is allowed but rarely needed, because (unlike Naive Bayes) MDP solvers are not badly hurt by zero probabilities.
3. Solve for $V$ (VI or PI) with the current $\hat P$; get greedy policy $\pi$.
4. Act with $\pi$ to collect more data; repeat 2-4. Update as often as feasible (real robots: batch per day).
- If reward is unknown/random, estimate $\mathbb{E}[R(s)]$ by averaging observed rewards the same way.

**Exploration vs exploitation**
- The loop above is **greedy**: it may lock onto the first reward found (e.g. $+1$ nearby) and never discover a better one (hidden $+10$). The state-action pairs never tried have bad/no estimates.
- **$\epsilon$-greedy**: with probability $1-\epsilon$ take $\pi(s)$ (greedy), with probability $\epsilon$ take a uniformly random action. (Name is slightly backwards: $\epsilon$ is the chance of being *random*.) With exploration, the algorithm converges to $\pi^*$ for any finite MDP, though possibly slowly.
- Heuristics: decay $\epsilon$ over time; **Boltzmann (softmax) exploration**: $P(a|s)\propto \exp\big(Q(s,a)/\tau\big)$, biased toward higher-value actions; **intrinsic motivation** rewards visiting novel states.
- Real-world analogue: ad platforms show some ads users are less likely to click to learn preferences (bandit-style exploration).

### Worked example
Gridworld (Russell and Norvig), $V^*$ values near cell (3,1) given in lecture. Compare actions at that cell using $\sum_{s'}P_{sa}(s')V^*(s')$:
- West: $0.8(0.75)+0.1(0.69)+0.1(0.71)=0.600+0.069+0.071=0.740$
- North: $0.8(0.69)+0.1(0.75)+0.1(0.49)=0.552+0.075+0.049=0.676$

West wins ($0.740>0.676$), so $\pi^*(3,1)=$ West: the longer, safer route that avoids a 10% chance of slipping into the $-1$ cell. (Also check S and E; the argmax is over all four.)

Bellman equation at (3,1) for a policy that goes North: $V^\pi(3,1)=R(3,1)+\gamma[0.8V^\pi(3,2)+0.1V^\pi(2,1)+0.1V^\pi(4,1)]$, one of 11 linear equations.

### ML connection
- Value iteration is dynamic programming; the Bellman backup is the core of everything later in RL (Q-learning, DQN, TD learning).
- The "estimate model, then plan" loop is **model-based RL**; contrast with **model-free** methods (Q-learning) that learn values/policies directly without $\hat P$.
- MLE count estimate of $\hat P$ mirrors Naive Bayes/GDA parameter estimation; Laplace smoothing discussion links back to Naive Bayes.
- Next lectures: continuous state spaces (discretization, fitted value iteration), where tabular VI/PI no longer works.
- The VI vs normal-equation analogy: VI is like gradient descent (geometric convergence, never exact), PI like normal equations (exact in finite steps, expensive per step).

### Quick recall
**Q:** Define $V^\pi(s)$. **A:** Expected discounted sum of rewards starting in $s$ and following $\pi$ thereafter.
**Q:** Write Bellman's equation for $V^\pi$ and say why it is a linear system. **A:** $V^\pi(s)=R(s)+\gamma\sum_{s'}P_{s\pi(s)}(s')V^\pi(s')$; for fixed $\pi$ it is linear in the unknown vector $V^\pi$ ($|S|$ equations, $|S|$ unknowns), solved by $(I-\gamma P^\pi)^{-1}R$.
**Q:** Write the Bellman optimality equation and how to extract $\pi^*$. **A:** $V^*(s)=R(s)+\gamma\max_a\sum_{s'}P_{sa}(s')V^*(s')$; $\pi^*(s)=\arg\max_a\sum_{s'}P_{sa}(s')V^*(s')$.
**Q:** Steps of value iteration and its convergence rate? **A:** Init $V=0$; repeatedly apply the Bellman backup to all states; converges geometrically at rate $\gamma$ to $V^*$ (never exactly).
**Q:** Steps of policy iteration? **A:** Init random $\pi$; loop: solve linear system for $V^\pi$, then set $\pi$ greedy w.r.t. $V^\pi$; stops exactly when $\pi$ no longer changes.
**Q:** When use VI versus PI? **A:** PI for small state spaces (cheap exact solve, few iterations); VI for large ones (avoids huge linear solves).
**Q:** How do you estimate transition probabilities from experience? **A:** Count ratio $\hat P_{sa}(s')=\#(s,a\to s')/\#(s,a)$, uniform $1/|S|$ when $\#(s,a)=0$.
**Q:** What is $\epsilon$-greedy and why needed? **A:** Act greedily w.p. $1-\epsilon$, randomly w.p. $\epsilon$; prevents the model-based loop from getting stuck exploiting an early, suboptimal reward.

---

## Lec 19: Continuous-State MDPs, Model/Simulator Learning & Fitted Value Iteration
### Key ideas
- **Recap**: $V^*(s)=R(s)+\gamma\max_a\mathbb{E}_{s'\sim P_{sa}}[V^*(s')]$ and $\pi^*(s)=\arg\max_a\mathbb{E}_{s'\sim P_{sa}}[V^*(s')]$. In continuous MDPs the sum over $s'$ becomes an **expectation** over $s'\sim P_{sa}$. Value iteration: init $V=0$, repeat Bellman update.
- **Continuous state spaces** $S=\mathbb{R}^n$ (angles treated as reals for simplicity). Typical state designs:
 - Car (kinematic/dynamic): $(x,y,\theta,\dot x,\dot y,\dot\theta)$, 6-D. Add velocities when speed is not tiny. Modeling choices (steering angle, tire wear, engine temperature) depend on the application.
 - Helicopter: $(x,y,z,\phi,\theta,\psi,\dot x,\dot y,\dot z,\dot\phi,\dot\theta,\dot\psi)$ (position, roll/pitch/yaw, and rates), 12-D.
 - Inverted pendulum (cart-pole): $(x,\theta,\dot x,\dot\theta)$, 4-D; action = push left/right (1-D).
 - Usually action space is much lower dimensional than state space (car: 2 actions dims, helicopter: 4, pendulum: 1), so discretizing actions is easy.

**Option 1: Discretization**
- Grid the state space into cells, treat each cell as one discrete state, run VI/PI.
- Disadvantages: (1) piecewise-constant (staircase) approximation of $V$ is crude, like fitting house prices with bucketed constants; (2) **curse of dimensionality** (Bellman): $k$ bins per dimension gives $k^n$ states. Also applies to huge discrete problems (factory with 100 machines each in $k$ states: $k^{100}$).
- Rules of thumb: 1-3D: just discretize. 4-6D: often works (inverted pendulum fine); use non-uniform grids (finer on the sensitive dimensions). 7-8D: rarely. 9+D: use function approximation instead.

**Option 2: Fitted value iteration (FVI)** approximates $V^*$ directly by a parametric function
$$V(s)=\theta^T\phi(s)$$
 with $\phi(s)$ hand-designed (nonlinear) features of the state (e.g. $x,\dot x,x^2,\ \theta\dot x,\dots$ for the pendulum; pick features that convey "how well is the robot doing"). Analogy: regression ($y\approx\theta^T\phi(x)$) is to supervised learning as $V(s)\approx\theta^T\phi(s)$ is to VI. FVI needs a **model/simulator** so it can sample $s'$ for any $(s,a)$.

**Models / simulators**: a function $(s,a)\mapsto s'\sim P_{sa}$.
- (a) **Physics simulator**: derive Newtonian equations or use an open-source physics engine with masses, lengths etc.; Euler step $s_{t+1}=s_t+\Delta t\,\dot s_t$ (e.g. $\Delta t=0.1$s, 10 Hz).
- (b) **Learn from data** (often better): run the real system (e.g. human pilot flies the helicopter, record $(s_t,a_t)$ at 10 Hz for $m$ trajectories), then supervised learning for $s_{t+1}=f(s_t,a_t)$.
 - Linear model: $s_{t+1}=As_t+Ba_t$, $A\in\mathbb{R}^{n\times n}$, $B\in\mathbb{R}^{n\times d}$. Fit by
$$\min_{A,B}\sum_{i=1}^m\sum_{t=0}^{T-1}\big\|s_{t+1}^{(i)}-(As_t^{(i)}+Ba_t^{(i)})\big\|^2$$
 which equals $n$ separate linear regressions (one per state coordinate). Decent for a helicopter at slow, level flight, poor for aggressive manoeuvres. Nonlinear: use $\phi(s_t),\phi'(a_t)$ features or a neural net.
 - **Deterministic** model: $s_{t+1}=As_t+Ba_t$. **Stochastic** model: $s_{t+1}=As_t+Ba_t+\epsilon_t$, $\epsilon_t\sim\mathcal{N}(0,\Sigma)$ (noise like wind gusts). (+) $\Sigma$ can be estimated from the residuals.
- **Always inject noise into the simulator** when training: a deterministic simulator yields brittle policies that look great in simulation but fail on the real robot (the sim is never exact). Exact noise distribution matters much less than having some noise.
- **Model-based RL** (learn a model, train/plan in simulation, deploy on real robot) vs **model-free RL** (learn directly from interaction with the real system). Model-based is safer and cheaper for physical robots (crash a million simulated helicopters). Model-free is fine for video games/board games where the game is a perfect simulator.

**Fitted value iteration algorithm**
1. Sample $m$ states $s^{(1)},\dots,s^{(m)}$ randomly from the state space. Init $\theta=0$.
2. Repeat until convergence:
 - for $i=1..m$:
 - for each action $a\in A$: sample $s_1',\dots,s_k'\sim P_{s^{(i)}a}$ (from the simulator) and compute
$$q(a)=\frac1k\sum_{j=1}^k\Big[R(s^{(i)})+\gamma\,V(s_j')\Big],\quad V(s')=\theta^T\phi(s')$$
 - set target $y^{(i)}=\max_a q(a)$ (estimate of the Bellman RHS)
 - **Fit**: $\theta:=\arg\min_\theta\frac12\sum_{i=1}^m\big(\theta^T\phi(s^{(i)})-y^{(i)}\big)^2$ (linear regression).
- The $V(s')$ in the targets uses $\theta$ from the *previous* iteration.
- Plain VI sets $V(s^{(i)})=y^{(i)}$ directly; FVI cannot set individual values for a parametric $V$, so it regresses $\theta^T\phi(s)$ onto $y$ (generalizes across states).
- If the simulator is **deterministic**, set $k=1$ (all samples identical).
- The regression step can be anything: linear regression, locally weighted regression, or a neural network (replacing hand features; this is the route to **deep RL**, e.g. fitted Q-iteration/DQN).
- $m$ (number of sampled states) is not tied to the number of real-world trajectories; with a simulator, data is free so pick $m$ as large as compute allows (e.g. 500+ for 50 features, more is fine), and use many features without fear of overfitting. Building the model and running FVI are independent stages (different teams can do each).
- (+) Caveat: unlike tabular VI, FVI with function approximation has no general convergence guarantee (the combination of regression and the max operator can diverge); works well in practice with good features.

**Extracting the policy at run time** (FVI only gives $V\approx V^*$):
$$\pi(s)=\arg\max_a\ \mathbb{E}_{s'\sim P_{sa}}[V(s')]$$
- Needs an expectation at each control step (e.g. 10 Hz). Avoid random number generators in a safety-critical control loop: at deployment set noise $\epsilon_t=0$ and $k=1$, so $\pi(s)=\arg\max_a V(f(s,a))$ with $f$ the noise-free simulator: one simulator call per candidate action, pick the best. Cheap enough for real time. Training with noise, acting without it is heuristic but works well.
- Continuous actions: optimize over $a$ with real-time optimizers (model predictive control).
- After acting, observe the true next state from sensors (GPS, accelerometer, compass); do not rely on the simulator's prediction.

### Worked example
Linear dynamics fit for a 1-D toy: state $s=(x,\dot x)$, action $a$ = acceleration, data $(s_t,a_t,s_{t+1})$. Stack $X=[s_t^T\ a_t]$ as rows, targets $Y=s_{t+1}^T$. Least squares $[A\ B]^T=(X^TX)^{-1}X^TY$. (If physics holds, you would recover $A=\begin{bmatrix}1&\Delta t\\0&1\end{bmatrix}$, $B=\begin{bmatrix}0\\\Delta t\end{bmatrix}$.)

One FVI target (+): $m=1$ state, 2 actions, $k=1$ deterministic: $q(L)=R(s)+\gamma\theta^T\phi(f(s,L))$, $q(R)=R(s)+\gamma\theta^T\phi(f(s,R))$, $y=\max(q(L),q(R))$. Collect $(\phi(s^{(i)}),y^{(i)})$ over all $i$, solve the normal equations for new $\theta$.

### ML connection
- FVI = VI + supervised regression: each iteration builds a labeled dataset $(\phi(s^{(i)}),y^{(i)})$. Same idea as bootstrapping in Q-learning/DQN with a regressor (neural network).
- Model learning is supervised learning (linear regression, or NN) from earlier lectures; overfitting concerns differ because simulated data is unlimited.
- Curse of dimensionality motivates function approximation here (as kernels/NNs did in supervised learning).
- Links forward: next lecture specializes to linear dynamics + quadratic cost (LQR), where the optimal policy is available in closed form; then debugging RL (simulator vs reward vs algorithm), policy search.
- Link back: Lec 18 (Bellman, VI) and Lec 17 (MDP definition, discounting).

### Quick recall
**Q:** Why does discretization fail in high dimension? **A:** $k$ bins per dimension gives $k^n$ states (curse of dimensionality), plus crude piecewise-constant value approximation. Fine for up to about 4-6 D with careful grids.
**Q:** What is the state of an inverted pendulum on a cart? **A:** $(x,\theta,\dot x,\dot\theta)$, 4-D; action is 1-D (push left/right).
**Q:** Two ways to obtain a simulator/model? **A:** Physics equations/engine, or learn $s_{t+1}=f(s_t,a_t)$ by supervised learning from logged trajectories (e.g. $s_{t+1}=As_t+Ba_t$ via least squares).
**Q:** Why add noise $\epsilon_t$ to the simulator? **A:** To make the learned policy robust to model error so it transfers to the real robot; deterministic simulators give brittle policies.
**Q:** Write the FVI loop. **A:** Sample $m$ states; for each state and action average $k$ samples of $R+\gamma\theta^T\phi(s')$ to get $q(a)$; $y^{(i)}=\max_aq(a)$; regress $\theta^T\phi(s^{(i)})\approx y^{(i)}$; repeat.
**Q:** When can $k=1$? **A:** With a deterministic simulator (every sample identical).
**Q:** How is the policy computed from $V$ at run time? **A:** $\pi(s)=\arg\max_a\mathbb{E}_{s'\sim P_{sa}}V(s')$; in deployment use the noise-free simulator and one sample: $\arg\max_aV(f(s,a))$.
**Q:** Model-based vs model-free RL? **A:** Model-based learns a simulator and trains in it (safe, sample-efficient on robots); model-free learns directly from real interaction (fine when the environment is a cheap game).

---

## Lec 20: MDP Generalizations, Finite-Horizon MDPs & LQR (Linear Dynamical Systems)
### Key ideas
**Generalization 1: state-action rewards**
- Reward $R(s,a)$ instead of $R(s)$: different actions can have different costs (moving burns energy, yanking the helicopter stick aggressively is penalized, road segments cost different fuel/time, maintaining a machine costs money). Payoff: $R(s_0,a_0)+\gamma R(s_1,a_1)+\dots$
- Bellman equation (max now covers the immediate reward too):
$$V^*(s)=\max_a\Big[R(s,a)+\gamma\sum_{s'}P_{sa}(s')V^*(s')\Big]$$
$$\pi^*(s)=\arg\max_a\Big[R(s,a)+\gamma\sum_{s'}P_{sa}(s')V^*(s')\Big]$$
- Value iteration works unchanged (apply RHS as update). (+) $R(s)$ is the special case with no dependence on $a$, where the $\max$ can slide past $R(s)$.

**Generalization 2: finite-horizon MDP**
- Replace $\gamma$ by a horizon $T$: payoff $R(s_0,a_0)+R(s_1,a_1)+\dots+R(s_T,a_T)$, then the world ends (discounting optional). Example: helicopter with 30 min of fuel. Total payoff bounded by $T R_{max}$ (infinite horizon needs $\gamma<1$ so $V\le R_{max}/(1-\gamma)$).
- The optimal action depends on the **clock**: with a $+1$ reward nearby and a $+10$ far away, rush to $+1$ when little time is left, go for $+10$ when there is time. So the optimal policy is **non-stationary**: $\pi^*_t(s)$. (Infinite-horizon discounted MDPs have a **stationary** optimal policy.)
- Also allow **non-stationary dynamics/rewards**: $P_{s a}^{(t)}$, $R_t(s,a)$ (rush hour/weather forecasts, an airplane losing a third of its weight as fuel burns, labor cost at 3 AM vs noon). Only a tiny change to the algorithm below.
- Optimal value $V_t^*(s)$ = best expected payoff from state $s$ with the clock at $t$.
- **Dynamic programming (backward in time)**:
$$V_T^*(s)=\max_a R(s,a)$$
$$V_t^*(s)=\max_a\Big[R(s,a)+\sum_{s'}P_{sa}(s')V_{t+1}^*(s')\Big],\quad t=T-1,\dots,0$$
$$\pi_t^*(s)=\arg\max_a\Big[R(s,a)+\sum_{s'}P_{sa}(s')V_{t+1}^*(s')\Big]$$
 One backward pass, no iteration to convergence. Continuous state: sum becomes $\mathbb{E}_{s'\sim P_{sa}}[V_{t+1}^*(s')]$.

**Linear Quadratic Regulation (LQR)**
- Special continuous MDP where **$V^*$ and $\pi^*$ are computed exactly** (no function approximator). Finite horizon $T$.
- **Assumptions**:
 1. States $s\in\mathbb{R}^n$, actions $a\in\mathbb{R}^d$.
 2. **Linear dynamics with Gaussian noise**: $s_{t+1}=As_t+Ba_t+w_t$, $w_t\sim\mathcal{N}(0,\Sigma_w)$; $A\in\mathbb{R}^{n\times n}$, $B\in\mathbb{R}^{n\times d}$. (Notation clash: $A$ is also the action set; control theory vs CS.)
 3. **Quadratic reward (cost)**: $R(s,a)=-(s^TUs+a^TVa)$ with $U\in\mathbb{R}^{n\times n}$, $V\in\mathbb{R}^{d\times d}$ positive semi-definite (so both terms are $\ge0$ and reward $\le 0$). E.g. $U=I,V=I$: $R=-(\|s\|^2+\|a\|^2)$ keeps state near 0 (hover) and penalizes jerky actions; $V=0$ ignores action cost.
 - Time-varying $A_t,B_t,U_t,V_t$ also allowed.
- **Getting $A,B$**:
 - (1) **Learn from data**: fly $m$ trajectories, minimize $\sum\|s_{t+1}-(As_t+Ba_t)\|^2$ (linear regression); good for helicopter at low speed.
 - (2) **Linearize a nonlinear model** $s_{t+1}=f(s_t,a_t)$ around a typical operating point $(\bar s,\bar a)$ (e.g. 0 for hover or upright pendulum), via first-order Taylor:
$$s_{t+1}\approx f(\bar s,\bar a)+\nabla_sf(\bar s,\bar a)^T(s_t-\bar s)+\nabla_af(\bar s,\bar a)^T(a_t-\bar a)$$
 This is affine; rewrite as $As_t+Ba_t$ by appending a constant 1 to the state (intercept trick). Accurate only near the linearization point (a tangent line in 1-D).
- **Derivation by backward DP** (value function stays quadratic):
 - Base: $V_T^*(s)=\max_a[-s^TUs-a^TVa]=-s^TUs$, attained at $a=0$ (since $V\succeq0$). So $\Phi_T=-U$, $\Psi_T=0$ in $V_t^*(s)=s^T\Phi_ts+\Psi_t$.
 - Induction: assume $V_{t+1}^*(s)=s^T\Phi_{t+1}s+\Psi_{t+1}$ ($\Phi$ negative semi-definite, $\Psi$ a scalar). Then
$$V_t^*(s)=\max_a\Big[-s^TUs-a^TVa+\mathbb{E}_{s'\sim\mathcal{N}(As+Ba,\Sigma_w)}\big[s'^T\Phi_{t+1}s'+\Psi_{t+1}\big]\Big]$$
 The expectation of a quadratic under a Gaussian is quadratic in $a$ (+ $\mathrm{tr}(\Sigma_w\Phi_{t+1})$). Set the gradient w.r.t. $a$ to 0.
- **Results** (using the $R=-(s^TUs+a^TVa)$ convention, verified by scalar check) (+):
$$a_t=L_ts_t,\quad L_t=\big(V-B^T\Phi_{t+1}B\big)^{-1}B^T\Phi_{t+1}A$$
$$\Phi_t=A^T\Big(\Phi_{t+1}-\Phi_{t+1}B\big(B^T\Phi_{t+1}B-V\big)^{-1}B^T\Phi_{t+1}\Big)A-U$$
$$\Psi_t=\Psi_{t+1}+\mathrm{tr}(\Sigma_w\Phi_{t+1})$$
 (The sign convention of $L_t$ differs across write-ups; equivalently $L_t=-(B^T\Phi_{t+1}B-V)^{-1}B^T\Phi_{t+1}A$.) The $\Phi$ recursion is the **discrete Riccati equation**.
- **LQR algorithm**: (1) fit/linearize $A,B$, choose $U,V$; (2) $\Phi_T=-U,\Psi_T=0$; (3) for $t=T-1,\dots,0$ compute $\Phi_t,\Psi_t,L_t$; (4) execute $a_t=L_ts_t$ (observing true $s_t$ from sensors each step).
- **Key properties**:
 - Optimal policy is **exactly linear in the state** (not an approximation); $V^*$ exactly quadratic. Only approximation is modelling the system as linear-quadratic.
 - Policy $L_t$ depends on $\Phi$, not on $\Psi$, and $\Sigma_w$ enters only $\Psi$, so **$\pi^*$ does not depend on the noise covariance $\Sigma_w$** (certainty equivalence). $V^*$ does depend on it (more noise, lower value). Do not generalize this to non-LQR problems.
 - Practical: don't sweat estimating $\Sigma_w$; for other MDPs still inject some noise into simulators, exact noise level matters less than its presence.
 - Very cheap: just matrix algebra, $O(T)$ backward steps.
- Practical claim: for low-speed helicopter flight, the algorithms from the last two lectures (FVI, LQR) do work on a real autonomous helicopter; aggressive manoeuvres need more.

### Worked example
Scalar LQR check (+): $n=d=1$, $A=B=1$, $U=u$, $V=1$, take $\Phi_{t+1}=-1$.
- $L_t=(1-(-1))^{-1}(1)(-1)(1)=-\tfrac12$, so $a=-s/2$ (damps the state).
- Plug in: $-us^2-a^2-(s+a)^2=-us^2-\tfrac14s^2-\tfrac14s^2$, so $\Phi_t=-(u+\tfrac12)$. Formula: $\Phi_t=-1-(-1)(-2)^{-1}(-1)-u=-\tfrac12-u$. Matches.

Finite-horizon DP toy (1-D grid, deterministic, $+1$ at left end, $+10$ at right end): with 2 steps left, states within reach of $+10$ have $V=10$, states near $+1$ have $V=1$, others 0; the best action changes as the clock runs down.

### ML connection
- Completes the toolbox for continuous states: discretization (small dims), fitted VI (general, approximate), LQR (exact, needs linear-quadratic structure). LQR is a standard controller and also the inner loop of nonlinear methods (iLQR/DDP, model predictive control: relinearize around the current trajectory, re-solve).
- Linearization = first-order Taylor series, same idea as Newton's method / local quadratic approximations.
- Learning $A,B$ is plain linear regression (Lec 19); with a stochastic model, noise $\Sigma_w$ matters only for $V^*$.
- Finite-horizon DP is the backward induction behind many sequence problems (Viterbi, HMM backward pass).
- Next: RL debugging, i.e. deciding whether the problem is the simulator, the reward, or the RL algorithm.

### Quick recall
**Q:** How does the Bellman equation change with $R(s,a)$? **A:** $V^*(s)=\max_a[R(s,a)+\gamma\sum_{s'}P_{sa}(s')V^*(s')]$; the max now includes the immediate reward, and $\pi^*$ is the same argmax.
**Q:** Why is the optimal policy of a finite-horizon MDP non-stationary? **A:** The best action depends on remaining time (e.g. grab a small near reward when little time remains), so $\pi^*_t(s)$.
**Q:** Finite-horizon DP recursion? **A:** $V_T^*(s)=\max_aR(s,a)$, then $V_t^*(s)=\max_a[R(s,a)+\sum_{s'}P_{sa}(s')V_{t+1}^*(s')]$ backward to $t=0$.
**Q:** State the LQR assumptions. **A:** $s_{t+1}=As_t+Ba_t+w_t$ with Gaussian noise, and reward $-(s^TUs+a^TVa)$ with $U,V\succeq0$, finite horizon.
**Q:** What form do $V^*_t$ and $\pi^*_t$ take in LQR? **A:** $V_t^*(s)=s^T\Phi_ts+\Psi_t$ (quadratic) and $\pi_t^*(s)=L_ts$ (linear in $s$), both exact.
**Q:** Why doesn't $\pi^*$ depend on $\Sigma_w$ in LQR? **A:** $\Sigma_w$ only enters the constant $\Psi_t$, and $L_t$ depends only on $\Phi_{t+1},A,B,V$; constants do not change the argmax.
**Q:** How do you apply LQR to a nonlinear system? **A:** Linearize $f$ around a typical operating point with a first-order Taylor expansion (add a constant state for the intercept), and use a quadratic cost.
**Q:** What are the two ways to obtain $A,B$? **A:** Fit by linear regression to logged trajectories, or linearize a physics model.

---

## Lec 21: RL Debugging & Diagnostics, Policy Search (REINFORCE), Course Wrap-up
### Key ideas
**Debugging an RL system (helicopter case study)**
- Pipeline: (1) build a simulator/model of the system, (2) choose a reward function $R$, (3) run an RL algorithm to maximize the finite-horizon payoff $\sum_{t=0}^TR(s_t,a_t)$, get policy $\pi$. If $\pi$ flies much worse than a human pilot, which of three things is wrong: the **simulator**, the **reward function**, or the **RL algorithm**?
- Logic: if (1) the simulator is accurate, (2) the RL algorithm actually maximizes the reward, and (3) maximizing that reward means good flight, then the controller must fly well. Diagnose which assumption fails:
 - **Diagnostic 1 (simulator)**: Does $\pi$ fly well in simulation but poorly in reality? Then the **simulator is inaccurate**: gather more data, use a better model (nonlinear instead of $s_{t+1}=As_t+Ba_t$), add noise.
 - Otherwise (flies poorly in sim too), compare payoffs of the learned policy and a **human/expert policy** under your reward function:
 - **Diagnostic 2**: If $\mathrm{Payoff}(\pi_{human})>\mathrm{Payoff}(\pi_{RL})$: the RL algorithm fails to maximize $R$ (human achieves higher reward, so the optimizer is suboptimal). Fix the **RL algorithm** (better discretization, new features, richer function approximator such as a deep net, more iterations, better optimizer).
 - **Diagnostic 3**: If $\mathrm{Payoff}(\pi_{RL})\ge\mathrm{Payoff}(\pi_{human})$ yet it flies worse: the algorithm maximizes the reward well, but **the reward function is wrong** (high reward does not mean good flying). Redesign $R$ (hard for aggressive manoeuvres; a quadratic reward suffices for hover).
- Order: usually check the simulator first, then the other two. (Lecture slide mislabeled order of items 2 and 3; the content above is the correct mapping.)
- **Bottleneck moves around**: after fixing the simulator the reward becomes the bottleneck, then the algorithm. Re-run the diagnostics periodically. Teams that prioritize with diagnostics beat teams that go by gut feeling. Diagnostics are evidence needing judgement (ambiguous results are common), not rigid rules.
- (+) Same spirit as supervised-learning diagnostics (bias/variance, optimization vs objective problem).

**Direct policy search (policy gradient)**
- Value-based approach (VI/PI/FVI): learn $V^*$, then $\pi^*=\arg\max_a\mathbb{E}[V^*(s')]$ (indirect). **Direct policy search**: parameterize the policy $\pi_\theta$ and optimize $\theta$ to maximize expected payoff, skipping the value function.
- Need a **stochastic policy** $\pi_\theta(s,a)=P(\text{take action }a\text{ in state }s)$, differentiable in $\theta$ (deterministic left/right choice would be discontinuous).
 - Binary actions (inverted pendulum), state $s=(1,x,\dot x,\phi,\dot\phi)$:
$$\pi_\theta(s,\text{right})=\frac{1}{1+e^{-\theta^Ts}},\quad \pi_\theta(s,\text{left})=1-\pi_\theta(s,\text{right})$$
 E.g. $\theta=(0,0,0,1,0)$: probability of pushing right is $\sigma(\phi)$ (more tilt right, push right harder); $\theta=(0,-0.5,0,1,0)$ also discourages drifting off the track via the $x$ term.
 - Continuous actions: $a=\theta^Ts+\epsilon$, $\epsilon\sim\mathcal{N}(0,\sigma^2)$ (can turn noise off at deployment).
 - Any differentiable policy class works (softmax, neural net).
- **Objective** (finite horizon, fixed start state $s_0$ or fixed start distribution, unlike value-based methods that solve all start states):
$$J(\theta)=\mathbb{E}_{\pi_\theta}\big[R(s_0,a_0)+\cdots+R(s_T,a_T)\big]=\sum_{\tau}P_\theta(\tau)\,\text{payoff}(\tau)$$
 with trajectory probability (take $T=1$ for simplicity)
$$P_\theta(s_0,a_0,s_1,a_1)=\mu(s_0)\,\pi_\theta(s_0,a_0)\,P_{s_0a_0}(s_1)\,\pi_\theta(s_1,a_1)$$
- **Policy gradient derivation** (log-derivative trick): product rule over the $\theta$-dependent factors, multiply and divide by each $\pi_\theta$ to get $\nabla\pi=\pi\nabla\log\pi$:
$$\nabla_\theta J(\theta)=\mathbb{E}\Big[\Big(\sum_{t=0}^T\nabla_\theta\log\pi_\theta(s_t,a_t)\Big)\cdot\text{payoff}\Big]$$
 Dynamics terms $\mu$ and $P_{sa}$ do not depend on $\theta$ and drop out, so **no model of the dynamics is needed**.
- **REINFORCE algorithm** (stochastic gradient ascent):
 1. Run the current stochastic policy for a trajectory $s_0,a_0,\dots,s_T,a_T$.
 2. Payoff $=\sum_tR(s_t,a_t)$.
 3. Update
$$\theta:=\theta+\alpha\Big[\sum_{t=0}^T\frac{\nabla_\theta\pi_\theta(s_t,a_t)}{\pi_\theta(s_t,a_t)}\Big]\cdot\text{payoff}$$
- Each update is a noisy sample of the gradient, but its **expectation equals $\nabla_\theta J$**, so on average it ascends the expected payoff (like SGD for regression). Intuition: increase log-probability of the actions taken in proportion to the total payoff they led to.
- Cons: **very high-variance** gradient estimates, so many iterations (millions) and small learning rates. (+) Standard fixes: subtract a baseline $b$ from the payoff (unbiased, reduces variance), use reward-to-go, actor-critic with a learned $V$; only on-policy data used.
- Policy is a function of the *observation*, so it handles **POMDPs** (partially observable: only some state variables, noisy, e.g. measure $x,\phi$ but not $\dot x,\dot\phi$) naturally: $\pi_\theta(y,a)$ with $y$ = observation (or features such as a Kalman-filter state estimate). Value-based methods struggle since $V^*$ and $\pi^*$ need the true state; POMDP value-based algorithms are complex and rarely used in production.

**Policy search vs value function methods**
- Prefer **direct policy search** when: partial observability; the task is **low-level control** (hovering a helicopter, balancing a pendulum, steering on a straight road: reactive "seat-of-the-pants" decisions where a simple policy class like a linear/logistic function is good enough).
- Prefer **value-function approaches** for tasks needing **multi-step reasoning/planning** (chess, Go, checkers, complex manoeuvres or overtaking) where $\pi^*$ is complex but $V^*$ is more learnable.
- Hybrids work best: AlphaGo blended policy and value networks. Aerobatic helicopter video used direct policy search; very complicated manoeuvres need value-approximation methods.
- Other routes: imitation/supervised learning from expert $(s,a)$ pairs works for slow flight, not for best performance.

**Applications of RL**: game playing (checkers, chess, Go), robotics (legged robots, helicopters, large machines; expected to grow), factory/data-centre optimization, chatbots and AI guidance counsellors, healthcare (multi-step treatment planning: test, then decide next test/drug, return in 2 weeks), finance (optimal execution of large stock orders split into small lots, dark pools). Robot dog on rough terrain: learned value function over terrain height map says where to place feet (avoid cliff edges).

**Course wrap-up (map of the course)**: supervised learning (linear/logistic regression, GLMs, GDA, Naive Bayes, SVMs and kernels, neural networks, decision trees/ensembles), learning theory and advice for applying ML (bias/variance, diagnostics), unsupervised learning (k-means, EM/mixtures of Gaussians, factor analysis, PCA, ICA), reinforcement learning (MDPs, VI/PI, fitted VI, LQR, policy search). Adversarial examples (tiny pixel perturbations fooling classifiers) are used against real spam/fraud systems.

### Worked example
Diagnostic decision table (+), with $\text{Pay}(\pi)=\sum_tR(s_t,a_t)$ measured on real rollouts:

| Observation | Diagnosis | Action |
|---|---|---|
| $\pi$ good in sim, bad on real robot | simulator inaccurate | improve model, add data/noise |
| bad in sim, $\text{Pay}(\pi_{human})>\text{Pay}(\pi)$ | RL algorithm not optimizing | features, function class, discretization, more iterations |
| bad in sim, $\text{Pay}(\pi)\ge\text{Pay}(\pi_{human})$ | reward misspecified | redesign $R$ |

Policy gradient sanity check (+), one-step bandit ($T=0$), two actions, $\pi_\theta(a{=}1)=\sigma(\theta)$, payoff $r(a)$: $\nabla_\theta\log\pi(a{=}1)=1-\sigma(\theta)$, $\nabla_\theta\log\pi(a{=}0)=-\sigma(\theta)$. Sampling $a{=}1$ with $r=1$ pushes $\theta$ up by $\alpha(1-\sigma(\theta))$, so the chance of $a{=}1$ increases; a negative payoff would push it down.

### ML connection
- Policy gradient is gradient ascent on an expected reward using the **score function** $\nabla\log\pi$; the same trick appears in MLE (log-likelihood gradients), variational inference (score-function estimators), and modern RL (PPO, TRPO, actor-critic).
- The logistic policy is logistic regression whose "label" is the sampled action weighted by payoff.
- Debugging mirrors supervised learning advice: isolate the component (model, objective, optimizer) with targeted diagnostics rather than trying random fixes.
- Contrast: value iteration/FVI (Lec 18-19) are model-based and use Bellman backups; REINFORCE is model-free and needs only sampled trajectories. LQR (Lec 20) is the exact special case where the optimal policy is linear.
- Relation to deep RL: replace the policy class with a neural network; combine with value networks (actor-critic).

### Quick recall
**Q:** Three suspects when a learned RL controller underperforms? **A:** Inaccurate simulator, wrong reward function, or an RL algorithm that does not maximize the reward well.
**Q:** How to test the simulator? **A:** If the policy flies well in simulation but poorly in reality, the simulator is the problem.
**Q:** How to distinguish reward vs algorithm problems? **A:** Compare payoffs under your $R$: if human payoff $>$ RL payoff, fix the algorithm; if RL payoff $\ge$ human payoff but behaviour is worse, fix the reward.
**Q:** Why stochastic policies for direct policy search? **A:** They make $\pi_\theta(s,a)$ a smooth, differentiable function of $\theta$, so gradients exist.
**Q:** State the REINFORCE update. **A:** $\theta:=\theta+\alpha\big[\sum_t\nabla_\theta\log\pi_\theta(s_t,a_t)\big]\cdot\text{payoff}$, which is an unbiased stochastic estimate of $\nabla_\theta\mathbb{E}[\text{payoff}]$.
**Q:** Why does the gradient not require knowing $P_{sa}$? **A:** The transition probabilities do not depend on $\theta$, so they vanish when taking $\nabla\log P_\theta(\tau)$.
**Q:** Main drawback of REINFORCE? **A:** Very high variance, so slow training over many iterations (mitigated by baselines, reward-to-go, actor-critic).
**Q:** When use policy search over value-based methods? **A:** Partially observable problems and low-level control tasks with a simple good policy; use value-based (or hybrid) for multi-step planning tasks like chess and Go.

---

