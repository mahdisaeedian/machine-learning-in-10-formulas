# Machine Learning in 10 Formulas

**Author:** [Mahdi Saeedian](https://github.com/mahdisaeedian)

[![tests](https://github.com/mahdisaeedian/machine-learning-in-10-formulas/actions/workflows/tests.yml/badge.svg)](https://github.com/mahdisaeedian/machine-learning-in-10-formulas/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white)
![Code style: Ruff](https://img.shields.io/badge/code%20style-Ruff-D7FF64?logo=ruff&logoColor=black)
[![License: MIT](https://img.shields.io/badge/license-MIT-2E7D32)](LICENSE)

From linear regression (1805) to the attention mechanism behind today's language models (2017): ten formulas, each implemented from scratch in NumPy, explained in plain language, and shown in one figure.

<p align="center">
  <img src="assets/gradient_descent.gif" width="49%" alt="Three learning rates racing down the same loss surface">
  <img src="assets/perceptron.gif" width="49%" alt="The perceptron moving its boundary after every mistake">
</p>

scikit-learn supplies toy datasets and nothing else. The normal equations, backpropagation, the SVM optimizer and the attention gradients are all written out by hand, and every one of them is tested against an independent answer.

## Contents

| # | Concept | Type | What the figure shows |
|---|---|---|---|
| 1 | [Linear Regression](#1-linear-regression) | Regression | The fitted line, and the loss it minimizes |
| 2 | [Logistic Regression](#2-logistic-regression) | Classification | From a linear score to a probability |
| 3 | [Principal Component Analysis](#3-principal-component-analysis-pca) | Dimension reduction | New axes along the largest variance |
| 4 | [Neural Networks](#4-neural-networks) | Classification | One neuron against a multi-layer network |
| 5 | [K-Nearest Neighbors](#5-k-nearest-neighbors-knn) | Classification | A single vote, then the effect of k |
| 6 | [Naive Bayes](#6-naive-bayes) | Classification | Per-feature likelihoods and decision regions |
| 7 | [Gradient Descent](#7-gradient-descent) | Optimization | Learning rates that crawl, converge, diverge |
| 8 | [Support Vector Machine](#8-support-vector-machine-rbf-kernel) | Classification | Margins, support vectors, and gamma |
| 9 | [Perceptron](#9-perceptron) | Classification | Convergence, and failure on XOR |
| 10 | [Attention](#10-attention) | Sequence modeling | What a head learns, and why scores are scaled |

Then: [Which one to use](#which-one-to-use), [Design decisions](#design-decisions), [How correctness is checked](#how-correctness-is-checked), [Known limits](#known-limits), [Textbooks](#textbooks).

## Quick Start

```bash
# 1. Get the code
git clone https://github.com/mahdisaeedian/machine-learning-in-10-formulas.git
cd machine-learning-in-10-formulas

# 2. Create an environment and install the dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Generate all ten figures in assets/
python -m ten_formulas
```

The full run takes well under a minute on a laptop. Other options:

```bash
python -m ten_formulas --list                 # show the available demos
python -m ten_formulas --only svm attention   # run a subset
python -m ten_formulas --animate              # also rebuild the two GIFs
python -m ten_formulas --dpi 150              # smaller image files
python -m ten_formulas --output-dir out       # write the images elsewhere
```

### Interactive demo

```bash
streamlit run streamlit_app.py
```

Move the sliders for k, gamma and the learning rate, and watch the boundary, the accuracy on new data, and the descent path respond. No machine learning background needed.

### Use the models in your own code

```python
from ten_formulas.models import RBFSupportVectorMachine

model = RBFSupportVectorMachine(C=1.0, gamma=0.5).fit(X, y)  # y in {-1, +1}
scores = model.decision_function(X_new)
```

### Repository layout

```text
machine-learning-in-10-formulas/
├── ten_formulas/
│   ├── models/            # the mathematics: one NumPy-only module per formula
│   ├── demos/             # one figure per formula, with matching file names
│   ├── animations.py      # the two GIFs
│   ├── gradient_check.py  # numerical gradients
│   ├── plotting.py        # shared colors and drawing helpers
│   ├── config.py          # random seed and output settings
│   └── cli.py             # python -m ten_formulas
├── streamlit_app.py       # interactive demo
├── tests/                 # models, figures and the app
├── assets/                # generated images
└── .github/workflows/     # tests and style check on every push
```

---

## 1. Linear Regression

### Mathematical Formula

The model, the loss, and the closed-form solution (the normal equations):

$$
\hat{y} = X \theta
$$

$$
J(\theta) = \frac{1}{n} \sum_{i=1}^{n} \left( y_i - \hat{y}_i \right)^2
$$

$$
\hat{\theta} = \left( X^\top X \right)^{-1} X^\top y
$$

### Intuitive Explanation

Each prediction is a weighted sum of the features. $`X`$ holds one row per observation plus a column of ones for the intercept, $`y`$ holds the targets, and $`\theta`$ holds the intercept and slopes. The formula returns the one $`\theta`$ that makes the squared gaps between the line and the points as small as possible.

$`X^\top y`$ measures how strongly each feature moves with the target. $`(X^\top X)^{-1}`$ corrects for the scale of the features and for their overlap with each other. If two features carry the same information, $`X^\top X`$ cannot be inverted and the solution is no longer unique.

### Real-World Use Cases

- **Real estate:** estimate a property's price from its area, location and age.
- **Marketing:** relate sales to price and advertising spend.
- **Energy:** forecast electricity demand from temperature and calendar effects.

### Visualization

![Linear Regression](assets/01_linear_regression.png)

*Left: the fitted line and its residuals. Right: moving the slope away from the solution, in either direction, raises the error.*

### Academic References

- Legendre, A. M. (1805). *Nouvelles méthodes pour la détermination des orbites des comètes*. Paris: Firmin Didot. First published account of least squares.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*, Chapter 3.

---

## 2. Logistic Regression

### Mathematical Formula

$$
P(y = 1 \mid x) = \sigma(w^\top x + b) = \frac{1}{1 + e^{-(w^\top x + b)}}
$$

Training minimizes the binary cross-entropy, where $`p_i`$ is the predicted probability for observation $`i`$:

$$
J(w, b) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log p_i + (1 - y_i) \log (1 - p_i) \right]
$$

### Intuitive Explanation

The linear score $`z = w^\top x + b`$ can be any real number. The sigmoid $`\sigma`$ squeezes it into the range from 0 to 1, so it can be read as a probability. A score of 0 gives exactly 0.5, which is why the decision boundary is a straight line.

The weights act on the log-odds: raising feature $`j`$ by one unit multiplies the odds of class 1 by $`e^{w_j}`$. Cross-entropy punishes confident mistakes heavily. There is no closed-form solution, so the code uses gradient descent.

### Real-World Use Cases

- **Credit risk:** estimate the probability that a borrower defaults.
- **Customer analytics:** rank subscribers by their probability of leaving.
- **Medicine:** estimate the risk of a condition from patient measurements.

### Visualization

![Logistic Regression](assets/02_logistic_regression.png)

*Left: each point sits at its linear score and its true label. Right: the same model in feature space, with the 10%, 50% and 90% probability contours.*

### Academic References

- Cox, D. R. (1958). [The regression analysis of binary sequences](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x). *Journal of the Royal Statistical Society: Series B*, 20(2), 215-242.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, Section 4.3.

---

## 3. Principal Component Analysis (PCA)

### Mathematical Formula

Covariance matrix, its eigenvectors, and the projection on the first $`k`$ of them:

$$
\Sigma = \frac{1}{n - 1} (X - \mu)^\top (X - \mu)
$$

$$
\Sigma w_j = \lambda_j w_j, \quad \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d
$$

$$
Z = (X - \mu) W_k
$$

### Intuitive Explanation

PCA rotates the axes so that the first one points where the data varies the most, the second where it varies the most among the remaining directions, and so on. $`\Sigma`$ records how the features vary together. Each eigenvector $`w_j`$ is a new axis, and its eigenvalue $`\lambda_j`$ is the variance along that axis.

$`W_k`$ keeps the first $`k`$ axes as columns, and $`Z`$ holds the new coordinates. The share $`\lambda_j / \sum_m \lambda_m`$ says how much of the variance each axis keeps, which guides the choice of $`k`$. PCA depends on scale, so features in different units are usually standardized first.

### Real-World Use Cases

- **Finance:** summarize moves across a yield curve with a few factors.
- **Genomics:** plot thousands of gene measurements per sample in two dimensions.
- **Manufacturing:** compress correlated sensor readings before anomaly detection.

### Visualization

![Principal Component Analysis](assets/03_pca.png)

*Left: the two principal directions, and each point projected on the first one. Right: the same points in the new coordinates.*

### Academic References

- Pearson, K. (1901). [On lines and planes of closest fit to systems of points in space](https://doi.org/10.1080/14786440109462720). *Philosophical Magazine*, 2(11), 559-572.
- Hotelling, H. (1933). [Analysis of a complex of statistical variables into principal components](https://doi.org/10.1037/h0071325). *Journal of Educational Psychology*, 24(6), 417-441.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, Section 12.1.

---

## 4. Neural Networks

### Mathematical Formula

A single neuron:

$$
a = \sigma(w^\top x + b)
$$

A multi-layer network applies the same step repeatedly, starting from $`a^{(0)} = x`$:

$$
z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \quad a^{(l)} = \phi \left( z^{(l)} \right)
$$

Backpropagation carries the error backward to obtain every gradient:

$$
\delta^{(l)} = \left( W^{(l+1)} \right)^\top \delta^{(l+1)} \odot \phi' \left( z^{(l)} \right), \quad \frac{\partial J}{\partial W^{(l)}} = \delta^{(l)} \left( a^{(l-1)} \right)^\top
$$

### Intuitive Explanation

One neuron takes a weighted sum of its inputs and passes it through an activation function. With a sigmoid it is exactly logistic regression, so it can only draw a straight boundary.

A hidden layer computes several such sums at once and hands the results to the next layer as new features. The non-linear activation $`\phi`$ (tanh in this code) is essential: without it, any stack of layers collapses into one linear map. The error signal $`\delta^{(l)}`$ measures how much the loss would change if the inputs to layer $`l`$ changed, and the chain rule passes it back one layer at a time.

### Real-World Use Cases

- **Computer vision:** recognize objects, documents and defects in images.
- **Language:** translate, transcribe and generate text.
- **Payments:** detect fraud from complex patterns across many signals.

### Visualization

![Neural Networks](assets/04_neural_network.png)

*Left: a single neuron stops at a straight line. Center: two hidden layers of 16 units bend around the moons. Right: the training loss of both.*

### Academic References

- McCulloch, W. S., & Pitts, W. (1943). [A logical calculus of the ideas immanent in nervous activity](https://doi.org/10.1007/BF02478259). *The Bulletin of Mathematical Biophysics*, 5(4), 115-133.
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0). *Nature*, 323, 533-536.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 6.

---

## 5. K-Nearest Neighbors (KNN)

### Mathematical Formula

$$
d(x, x_i) = \lVert x - x_i \rVert_2 = \sqrt{\sum_{j=1}^{d} (x_j - x_{ij})^2}
$$

$$
\hat{y}(x) = \underset{c}{\mathrm{argmax}} \sum_{i \in N_k(x)} \mathbf{1} [ y_i = c ]
$$

### Intuitive Explanation

To classify a new point, find the $`k`$ training points closest to it, $`N_k(x)`$, and take a majority vote. There is no training step: the data is the model, and all the work happens at prediction time.

$`k`$ sets the trade-off between variance and bias. With $`k = 1`$ every noisy point rules its own neighborhood, so training accuracy is perfect and the boundary is jagged. A larger $`k`$ averages the noise away, and a very large $`k`$ blurs real structure. Distance drives everything, so features should share a common scale.

### Real-World Use Cases

- **Search and recommendation:** retrieve the items most similar to a given one.
- **Data preparation:** fill in missing values from the most similar records.
- **Anomaly detection:** flag points that lie far from all of their neighbors.

### Visualization

![K-Nearest Neighbors](assets/05_knn.png)

*Left: one query and its 7 neighbors. Center and right: the boundary for k = 1 and k = 15. The larger k loses training accuracy and gains test accuracy.*

### Academic References

- Fix, E., & Hodges, J. L. (1951). *Discriminatory Analysis. Nonparametric Discrimination: Consistency Properties*. Technical Report 4, USAF School of Aviation Medicine.
- Cover, T., & Hart, P. (1967). [Nearest neighbor pattern classification](https://doi.org/10.1109/TIT.1967.1053964). *IEEE Transactions on Information Theory*, 13(1), 21-27.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*, Section 13.3.

---

## 6. Naive Bayes

### Mathematical Formula

Bayes' rule, with the "naive" assumption that features are independent within each class:

$$
P(c \mid x) = \frac{P(c) \prod_{j=1}^{d} P(x_j \mid c)}{P(x)}
$$

The Gaussian version models each feature in each class with its own normal distribution:

$$
P(x_j \mid c) = \frac{1}{\sqrt{2 \pi \sigma_{cj}^2}} \exp \left( -\frac{(x_j - \mu_{cj})^2}{2 \sigma_{cj}^2} \right)
$$

### Intuitive Explanation

Start with how common each class is, the prior $`P(c)`$. Then let each feature multiply in its own evidence, the likelihood $`P(x_j \mid c)`$: how typical is this value for that class? The class with the largest product wins. $`P(x)`$ is the same for every class, so it does not affect the ranking.

Independence is rarely true, and the predicted probabilities are often too extreme as a result. The ranking of the classes can still be right, which is why the method works better than its assumption suggests. Training only needs a mean and a variance per feature and class. The code adds logarithms instead of multiplying probabilities, to avoid numerical underflow.

### Real-World Use Cases

- **Email:** filter spam from word frequencies.
- **Customer support:** route tickets to the right team by topic.
- **Text analytics:** give a fast baseline for sentiment or document classification.

### Visualization

![Naive Bayes](assets/06_naive_bayes.png)

*Left: decision regions, with ellipses aligned to the axes because of the independence assumption. Right: the one-dimensional likelihoods that are multiplied together.*

### Academic References

- Maron, M. E. (1961). [Automatic indexing: An experimental inquiry](https://doi.org/10.1145/321075.321084). *Journal of the ACM*, 8(3), 404-417.
- Domingos, P., & Pazzani, M. (1997). [On the optimality of the simple Bayesian classifier under zero-one loss](https://doi.org/10.1023/A:1007413511361). *Machine Learning*, 29, 103-130.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*, Section 6.6.3.

---

## 7. Gradient Descent

### Mathematical Formula

$$
\theta_{t+1} = \theta_t - \eta \nabla J(\theta_t)
$$

On a quadratic loss, the iteration converges from any starting point only if

$$
0 \lt \eta \lt \frac{2}{\lambda_{\max}(H)}
$$

where $`H`$ is the Hessian of $`J`$ and $`\lambda_{\max}`$ its largest eigenvalue.

### Intuitive Explanation

The gradient $`\nabla J`$ points in the direction of steepest increase, so stepping the opposite way lowers the loss. $`\theta_t`$ is the current position, and the learning rate $`\eta`$ scales the step.

Too small a rate wastes iterations. Too large a rate jumps across the valley and lands higher than it started, again and again. The limit above makes "too large" precise: the steepest direction, $`\lambda_{\max}`$, sets the speed limit for every direction. When curvature differs a lot between directions, the flat ones progress slowly, which is what feature scaling, momentum and adaptive methods address.

### Real-World Use Cases

- **Deep learning:** train and fine-tune neural networks, usually on mini-batches.
- **Online advertising:** fit click models on data too large for a closed-form solution.
- **Engineering:** calibrate simulation or control parameters against measurements.

### Visualization

![Gradient Descent](assets/07_gradient_descent.png)

*Animated at the top of this page. Left: three paths from the same start; a path is drawn until it leaves the frame. Right: distance from the minimum loss. The orange rate is only 10% above the stability limit, and it diverges.*

### Academic References

- Cauchy, A. (1847). Méthode générale pour la résolution des systèmes d'équations simultanées. *Comptes Rendus de l'Académie des Sciences*, 25, 536-538.
- Robbins, H., & Monro, S. (1951). [A stochastic approximation method](https://doi.org/10.1214/aoms/1177729586). *The Annals of Mathematical Statistics*, 22(3), 400-407. The basis of stochastic gradient descent.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Section 4.3 and Chapter 8.

---

## 8. Support Vector Machine (RBF Kernel)

### Mathematical Formula

The kernel and the decision function:

$$
K(x, x') = \exp \left( -\gamma \lVert x - x' \rVert^2 \right)
$$

$$
f(x) = \sum_{i=1}^{n} \alpha_i y_i K(x_i, x) + b, \quad \hat{y} = \mathrm{sign}(f(x))
$$

The multipliers $`\alpha_i`$ solve the soft-margin dual problem:

$$
\max_{\alpha} \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i=1}^{n} \sum_{j=1}^{n} \alpha_i \alpha_j y_i y_j K(x_i, x_j)
$$

$$
\text{subject to} \quad 0 \le \alpha_i \le C, \quad \sum_{i=1}^{n} \alpha_i y_i = 0
$$

### Intuitive Explanation

An SVM looks for the boundary with the widest empty margin between two classes. Most points end up with $`\alpha_i = 0`$ and play no part. The ones that remain, the support vectors, lie on the margin, inside it, or on the wrong side, and they alone define the boundary.

The RBF kernel measures similarity: 1 for identical points, falling toward 0 with distance. Using it in place of a dot product is equivalent to separating the data linearly in a space of infinite dimension, without ever computing coordinates there. $`\gamma`$ sets how far the influence of each point reaches, and $`C`$ sets the price of a margin violation. High values of either can overfit.

### Real-World Use Cases

- **Bioinformatics:** classify proteins or tumor samples with few observations and many features.
- **Handwriting recognition:** separate digits and characters.
- **Industrial inspection:** tell defective parts from good ones using measured features.

### Visualization

![Support Vector Machine with RBF kernel](assets/08_svm_rbf.png)

*Left: how similarity decays with distance. Center: a smooth boundary with its margins and support vectors. Right: with a very large gamma, most points become support vectors and the boundary follows the noise.*

### Academic References

- Boser, B. E., Guyon, I. M., & Vapnik, V. N. (1992). [A training algorithm for optimal margin classifiers](https://doi.org/10.1145/130385.130401). *Proceedings of COLT '92*, 144-152. Introduced kernels to maximum-margin classifiers.
- Cortes, C., & Vapnik, V. (1995). [Support-vector networks](https://doi.org/10.1023/A:1022627411411). *Machine Learning*, 20, 273-297. Introduced the soft margin.
- Platt, J. C. (1998). *Sequential Minimal Optimization: A Fast Algorithm for Training Support Vector Machines*. Technical Report MSR-TR-98-14, Microsoft Research. The optimizer family used here.

---

## 9. Perceptron

### Mathematical Formula

Prediction, with labels in $`\lbrace -1, +1 \rbrace`$:

$$
\hat{y} = \mathrm{sign}(w^\top x + b)
$$

Update, applied only when $`y_i (w^\top x_i + b) \le 0`$, that is, on a mistake:

$$
w \leftarrow w + \eta y_i x_i, \quad b \leftarrow b + \eta y_i
$$

### Intuitive Explanation

The perceptron reads one example at a time. If the prediction is right, nothing changes. If it is wrong, the weights move toward the example (when $`y_i = +1`$) or away from it (when $`y_i = -1`$), which rotates and shifts the line.

If some straight line separates the classes, this rule is guaranteed to find one after a finite number of mistakes. It finds *a* separating line, not the best one, and it may pass very close to a point. If no such line exists, as in the XOR pattern, the updates never stop. Hidden layers ([Section 4](#4-neural-networks)) and kernels ([Section 8](#8-support-vector-machine-rbf-kernel)) are two ways past that limit.

### Real-World Use Cases

- **Streaming classification:** update a linear text or click classifier one example at a time.
- **Language processing:** tag parts of speech with the structured variant of the algorithm.
- **Embedded systems:** run simple linear decisions where memory and power are scarce.

### Visualization

![Perceptron](assets/09_perceptron.png)

*Animated at the top of this page. Left: the boundary after each epoch until it separates the classes. Right: mistakes fall to zero on separable data, and never do on XOR.*

### Academic References

- Rosenblatt, F. (1958). [The perceptron: A probabilistic model for information storage and organization in the brain](https://doi.org/10.1037/h0042519). *Psychological Review*, 65(6), 386-408.
- Novikoff, A. B. J. (1962). On convergence proofs on perceptrons. *Proceedings of the Symposium on the Mathematical Theory of Automata*, 12, 615-622.
- Minsky, M., & Papert, S. (1969). *Perceptrons: An Introduction to Computational Geometry*. MIT Press.

---

## 10. Attention

### Mathematical Formula

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax} \left( \frac{Q K^\top}{\sqrt{d_k}} \right) V
$$

The softmax turns each row of scores into positive weights that sum to one:

$$
\mathrm{softmax}(s)_j = \frac{e^{s_j}}{\sum_m e^{s_m}}
$$

In self-attention, all three inputs are learned projections of the same sequence $`X`$:

$$
Q = X W_Q, \quad K = X W_K, \quad V = X W_V
$$

### Intuitive Explanation

Think of a search engine. Every position in a sequence sends out a query $`Q`$, a description of what it is looking for. Every position also offers a key $`K`$, a description of what it contains, and a value $`V`$, the content itself. The dot product $`Q K^\top`$ scores how well each query matches each key, softmax turns the scores into weights, and the output is the weighted average of the values.

It resembles the kernel in [Section 8](#8-support-vector-machine-rbf-kernel): both combine examples according to a similarity score. The difference is that attention learns what "similar" means.

Dividing by $`\sqrt{d_k}`$, the square root of the key dimension, keeps the scores at a steady scale. Dot products of longer vectors spread out more, and without the correction softmax puts almost all its weight on a single key. Its gradient then nearly vanishes, and learning stalls.

Language models stack many such heads. Models that generate text also apply a causal mask, so that a word can only look at the words before it. The `causal_mask` function in this repository does the same.

### Real-World Use Cases

- **Language models:** generate, summarize and translate text.
- **Document understanding:** answer questions by linking them to the relevant passages.
- **Biology:** predict protein structure from relations between distant amino acids.

### Visualization

![Attention](assets/10_attention.png)

*One attention head is trained on random letters to output each word in reverse. Left: before training, it looks everywhere at once. Center: after training, each output position looks at exactly the right input letter, for a word it never saw. Right: the effect of the scaling factor.*

### Academic References

- Bahdanau, D., Cho, K., & Bengio, Y. (2015). [Neural machine translation by jointly learning to align and translate](https://arxiv.org/abs/1409.0473). *International Conference on Learning Representations*.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). *Advances in Neural Information Processing Systems*, 30.

---

## Which one to use

Start with the simplest row that fits. Move to a more complex one only if it wins on held-out data by more than the results vary between folds.

| Concept | Use it when | Avoid it when | How to test it |
|---|---|---|---|
| Linear regression | The target is a number, effects are roughly straight lines, and each coefficient must be explained | Effects are strongly curved, a few outliers dominate, or features nearly repeat each other | Error on held-out data against always predicting the mean, plus a residual plot |
| Logistic regression | The outcome is yes or no, and you need a probability and a readable baseline | The boundary is clearly curved and no feature captures it | Log loss and a calibration curve. Set the cutoff from the cost of each error, not at 0.5 by habit |
| PCA | Many correlated numeric features need compressing or plotting | The original features must stay readable, or the structure is curved | Fit on training data only, after scaling. Compare the final model with and without it |
| Neural networks | There is a lot of data and the pattern is complex, as in images, audio or text | The data is a small table, or every decision must be explained | Several random seeds, a validation curve, and a simple baseline beside it |
| K-nearest neighbors | The data is small, has few features, and distance means something | There are many features or many rows, because every prediction searches the data | Cross-validate k, with scaling done inside each fold |
| Naive Bayes | You need a fast baseline with little data. Text usually needs the multinomial version, not the Gaussian one built here | You need trustworthy probabilities and the features depend on each other | F1 score plus a calibration curve, since its probabilities are often too confident |
| Gradient descent | No closed-form solution exists, or there are too many parameters for one | A direct solution is cheap, as in small linear regression | Plot the loss for several learning rates and check the gradients numerically |
| SVM (RBF kernel) | The data is small or medium and the boundary is curved | There are many tens of thousands of rows, or you need probabilities directly | Cross-validate C and gamma together, with scaling inside each fold |
| Perceptron | You are learning how a linear classifier updates, or the classes separate cleanly | The classes overlap, because it never settles | Count mistakes per pass, and compare with logistic regression |
| Attention | The data is a sequence and distant items affect each other | The data is a small table, or sequences are very long, because cost grows with the square of the length | A baseline that ignores order, and sequences longer than those seen in training |

Two mistakes spoil most of these tests: letting the test data influence scaling or feature selection, and splitting rows at random when they belong to the same person, title or time period.

## Design decisions

| Decision | Why | What it costs |
|---|---|---|
| `models/` never imports plotting code | Each formula can be read, imported and tested on its own | Two files per concept instead of one |
| `np.linalg.solve` instead of an explicit inverse | Same answer as the textbook formula, with less rounding error | The code differs slightly from the formula on paper |
| Sigmoid, cross-entropy and Naive Bayes computed in log space | No overflow or underflow at extreme values | The code is a little less literal |
| Full SMO solver for the SVM | Solves the real dual problem, so results match scikit-learn | The longest algorithm to read |
| Attention trained on word reversal | The correct heatmap is known in advance, so the picture is a check and not only an illustration | A toy task, far from real language |
| Every demo pairs success with a failure or a trade-off | Knowing when a method breaks matters as much as the formula | Denser figures |
| Seed reset with `np.random.seed(42)` inside each demo | Any demo gives the same result alone or in a full run | Uses NumPy's older global random interface |

## How correctness is checked

A plausible plot is weak evidence that the code is right, so each implementation is tested against an independent answer. GitHub runs these tests and a style check on every push, on Python 3.11 to 3.14.

| Concept | Checked against | Tolerance |
|---|---|---|
| Linear regression | scikit-learn `LinearRegression` | 1e-10 |
| Logistic regression | scikit-learn `LogisticRegression` with negligible penalty | 1e-4 |
| PCA | scikit-learn `PCA`, up to the sign of each component | 1e-7, relative |
| Neural network | Central-difference numerical gradient of every parameter | 1e-7 |
| KNN | scikit-learn `KNeighborsClassifier` | exact |
| Naive Bayes | scikit-learn `GaussianNB` probabilities | 1e-10 |
| Gradient descent | Converges just below the theoretical limit, diverges just above | n/a |
| SVM | scikit-learn `SVC` decision values, for three settings | 1e-5 |
| Perceptron | Separates separable data, never converges on XOR | n/a |
| Attention | A direct loop over queries, and numerical gradients for every input and parameter | 1e-8 |

The figures, the GIFs, the command line and the interactive demo are tested too. To run everything yourself:

```bash
pip install pytest ruff
pytest
ruff check .
```

## Known limits

- The code is written to be read. For real workloads, use scikit-learn or a deep learning framework.
- Datasets are small and synthetic, so the accuracies in the figures say nothing about real problems.
- KNN and the SVM compute full distance matrices, so memory use climbs quickly with the number of samples.
- The KNN, SVM and attention demos measure accuracy on new data. The others report training accuracy, because they illustrate the fit.
- The attention example is a single head with no feed-forward layer, normalization or stacking. It explains the operation, not a full transformer.
- The SVM, the perceptron, logistic regression and the neural network handle two classes only.

## Textbooks

- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). [*Deep Learning*](https://www.deeplearningbook.org). MIT Press.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
- Vapnik, V. N. (1995). *The Nature of Statistical Learning Theory*. Springer.

## Author

**[Mahdi Saeedian](https://github.com/mahdisaeedian)**

Released under the [MIT License](LICENSE).
