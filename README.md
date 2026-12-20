# Statistical and Mathematical Methods - Module 2 Homeworks

The four homeworks of the second module of the Statistical and Mathematical Methods course at the University of Bologna, covering gradient descent, stochastic gradient descent, supervised and unsupervised learning. Every optimizer and model is written from scratch in NumPy; scikit-learn is only used to split the data.

## Repository content

- `Homeworks.ipynb`: all four homeworks, one section per homework and one subsection per exercise.
- `requirements.txt`: the Python dependencies.

The datasets are not included: see [Datasets](#datasets) for where to get them.

## Homeworks

### Homework 1 - Gradient Descent

- **Exercise 1, GD on a 1D function:** fixed-step GD on $l(\theta) = (\theta - 3)^2 + 1$. With $\eta = 0.05$ it stops after 33 iterations at $\theta \approx 2.92$, with $\eta = 0.2$ after 10 iterations at $\theta \approx 2.99$; with $\eta = 1$ the update becomes $\theta \leftarrow 6 - \theta$, so the iterates bounce between 0 and 6 until the 500-iteration cap.
- **Exercise 2, backtracking line search:** GD with Armijo backtracking on the non-convex $l(\theta) = \theta^4 - 3\theta^2 + 2$, which has two minima at $\theta = \pm\sqrt{1.5}$, started from $\theta_0$ = -2, 0.5 and 2.
- **Exercise 3, GD in 2D:** fixed-step GD on $\frac{1}{2}\theta^T A \theta$ with the ill-conditioned $A = \mathrm{diag}(1, 25)$. Stability requires $\eta < 2/\lambda_{max} = 0.08$, which is why $\eta$ = 0.02 and 0.05 stay stable while $\eta = 0.1$ diverges along $\theta_2$; the well-conditioned $A = \mathrm{diag}(10, 10)$ is added for comparison.
- **Exercise 4, exact line search vs backtracking:** on $A = \mathrm{diag}(5, 2)$ from (3, 3), both step-size rules stop after 6 iterations.
- **Exercise 5, GD on the Rosenbrock function:** GD from four starting points with $\eta$ = 0.01, 0.001 and 0.0001 and with backtracking, for at most 2,000 iterations.

### Homework 2 - Stochastic Gradient Descent

- **Exercise 1, SGD vs GD on a 1D regression problem:** both fit $y = 2x + 1 + \varepsilon$ on 201 noisy points, SGD with batch sizes 1, 10, 50 and 200 ($\eta = 0.2$, 100 epochs).
- **Exercise 2, variance of the stochastic gradient:** variance of the mini-batch gradient at the fixed $\theta = (1, 1)$, estimated over 101 batches for each batch size 1, 10, 50 and 200.
- **Exercise 3, SGD in 2D:** GD with Gaussian noise added to the gradient of $(\theta_0^2 - 1)^2 + 10(\theta_1 - \theta_0^2)^2$, run for 200 iterations from (0, 3) over a grid of noise variances $\sigma^2$ = 0, 0.3, 0.99 and step sizes $\eta$ = 0.025, 0.01, 0.001.
- **Exercise 4, an ML project with SGD:** linear regression of `charges` on the standardized `age`, `bmi` and `children` of `insurance.csv`, with GD and with SGD at batch sizes 1, 10 and 50 ($\eta = 0.01$, 200 epochs). The larger the batch, the closer SGD lands to the GD weights: batch 50 ends at `age` = 3,349 and `bmi` = 2,082 against GD's 3,324 and 2,013, while batch 1 ends at 1,580 and 6,476.

### Homework 3 - Supervised Learning

- **Exercise 1, logistic regression on a toy 2D dataset:** two Gaussian clusters of 200 points centered at (-2, -2) and (2, 2), fitted with full-batch GD and plotted with their decision boundary.
- **Exercise 2, SGD on logistic regression:** loss and accuracy per epoch for batch sizes 1, 10 and 400, on the same clusters and on overlapping ones centered at (-0.75, -0.75) and (0.75, 0.75).
- **Exercise 3, evaluation metrics:** thresholds 0.3, 0.5 and 0.7 on both datasets. On the separated clusters every threshold scores 1.00 precision and recall, so the threshold only matters once the classes overlap: there, lowering it from 0.5 to 0.3 raises recall from 0.93 to 0.98 but drops precision from 0.84 to 0.79, while raising it to 0.7 lifts precision to 0.89 and cuts recall to 0.85.
- **Exercise 4, logistic regression on a real dataset:** `diabetes.csv` with standardized features, trained with SGD and with Adam ($\eta = 10^{-3}$, batch 32, 200 epochs). Both end on the same metrics at two digits, accuracy 0.78, precision 0.74, recall 0.58 and F1 0.65, and differ by a single false positive (55 vs 56): this suggests both reach about the same minimum of the convex loss. The exercise uses no held-out split, so these are training metrics.

### Homework 4 - Unsupervised Learning

- **Exercise 1, SVD of a matrix and reconstruction:** a random 10 × 6 matrix rebuilt from its SVD with a Frobenius error of 3.2e-15, i.e. machine precision.
- **Exercise 2, best rank-k approximation:** approximation error as k grows, reaching zero at k = 6, the rank of the matrix.
- **Exercise 3, image compression with SVD:** the 512 × 512 `camera` image approximated with k = 5, 20, 50, 100 and 200. The storage saved, $1 - k(m + n + 1)/(mn)$, drops from 98% at k = 5 to 22% at k = 200, while k = 50 still saves 80%.
- **Exercise 5, PCA on MNIST:** digit pairs 3/4 and 5/8 from `train.csv` projected on their first two and three principal components, computed on the training half of a 50/50 split.
- **Exercise 6, classification after PCA:** on two principal components, logistic regression trained with SGD and a nearest-centroid classifier both reach 0.97 test accuracy on 3 vs 4. Running the centroid classifier on other pairs shows that 5 vs 8 is the hardest one, with accuracy down to 0.74, since these two digits overlap the most in the projected space.

| Digits | Accuracy | F1 |
|---|---|---|
| 3 vs 4 | 0.97 | 0.97 |
| 1 vs 7 | 0.96 | 0.96 |
| 2 vs 3 | 0.90 | 0.90 |
| 5 vs 8 | 0.74 | 0.74 |

## Datasets

| File | Source | Used in | Size |
|---|---|---|---|
| `insurance.csv` | [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance), by Miri Choi on Kaggle | Homework 2, Exercise 4 | 1,338 rows, 7 columns |
| `diabetes.csv` | [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database), originally from the National Institute of Diabetes and Digestive and Kidney Diseases | Homework 3, Exercise 4 | 768 rows, 9 columns |
| `train.csv` | [Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer/data), the Kaggle CSV version of MNIST | Homework 4, Exercises 5 and 6 | 42,000 rows, 785 columns |
| `camera` | bundled with scikit-image as `skimage.data.camera()`, CC0 by Lav Varshney | Homework 4, Exercise 3 | 512 × 512 pixels |

No dataset is redistributed here, so each one keeps the license stated on its source page. To run the notebook, download the three CSV files from the pages above and put them next to `Homeworks.ipynb`, keeping their original names. All downloads need a Kaggle account, and `train.csv` also needs the rules of the [Digit Recognizer competition](https://www.kaggle.com/competitions/digit-recognizer) to be accepted first. The same files can be fetched with the [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
kaggle datasets download -d mirichoi0218/insurance --unzip
kaggle datasets download -d uciml/pima-indians-diabetes-database --unzip
kaggle competitions download -c digit-recognizer
unzip digit-recognizer.zip train.csv
```

## Setup

The notebook was run with Python 3.13 and these package versions:

| Package | Version |
|---|---|
| `numpy` | 2.4.6 |
| `pandas` | 3.0.3 |
| `matplotlib` | 3.11.0 |
| `scikit-learn` | 1.9.0 |
| `scikit-image` | 0.26.0 |
| `ipykernel` | 6.31.0 |
| `jupyterlab` | 4.5.9 |

```bash
git clone <repo-url>
cd <repo-folder>
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab Homeworks.ipynb
```

Running all cells from the top takes ~3 minutes. To run a single exercise, its cells must run in order: most exercises open with `%reset -f` and run on their own, while Homework 3 Exercise 3 reuses the models trained in Exercise 2 and Homework 4 Exercises 1 to 3 share variables, so they must run in sequence.

