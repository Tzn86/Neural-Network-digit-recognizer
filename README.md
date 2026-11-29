# Handwritten Digit Recognizer: a neural network built from scratch

**Method:** Multilayer Perceptron (MLP), also called a feedforward neural network, trained with **backpropagation** and **mini-batch gradient descent**.

**Goal:** Show the computer a small picture of a handwritten digit (0–9) and have it say which digit it is.

**Result:** **96.4% accuracy** on 360 test images the network never saw while training.

```
python3 digit_recognizer_mlp.py
```

Needs: `numpy`, `scikit-learn` (only to load the data), `matplotlib` (only for plots).

```
pip install -r requirements.txt
```

### Results

![Learning curves](1_learning_curves.png)
![Confusion matrix](2_confusion_matrix.png)
![Sample predictions](3_sample_predictions.png)

A study guide is included as [`ML_Study_Guide.pdf`](ML_Study_Guide.pdf).

---

## 1. What are we doing?

We teach a computer to recognise handwritten digits **without writing any rules** like "a 0 is a round loop". Instead we:

1. Show it 1,437 example images, each with the correct answer.
2. Let it guess.
3. Measure how wrong the guess was.
4. Nudge its internal numbers (weights) so the next guess is a little better.
5. Repeat thousands of times.

That is all machine learning is: **learning from examples by correcting mistakes.**

### The data
- The scikit-learn *digits* dataset: 1,797 images, each **8×8 pixels** = **64 numbers** (0 = white, 16 = black).
- 10 classes (digits 0–9).

### The network

```
   INPUT LAYER          HIDDEN LAYER            OUTPUT LAYER
   64 pixel values  →   32 neurons (ReLU)   →   10 neurons (softmax)
                                                 = probability of each digit 0..9
```

- Each arrow is a **weight** (a number the network learns).
- In total the network has **2,410 learnable numbers** (64×32 + 32 + 32×10 + 10).

---

## 2. Why did we choose an MLP?

| Reason | Explanation |
|---|---|
| **It is the foundation** | Every other network (CNNs for images, RNNs/Transformers for text, ChatGPT-style models) is built from the same ideas: layers, weights, activations, loss, backpropagation, gradient descent. Learn the MLP and the rest is variations. |
| **Small enough to write by hand** | Only ~40 lines of real maths. You can see every step instead of hiding it inside a library. |
| **Good fit for this data** | 8×8 images are tiny, so a simple fully connected network already gets ~96–97%. |
| **Fast** | Trains in a few seconds on a laptop. No GPU needed. |

**Why not other methods?**
- *Logistic regression* (no hidden layer) is a straight-line classifier. It cannot learn complex shapes as well. The hidden layer + ReLU is what makes a neural network powerful.
- *CNN (Convolutional Neural Network)* is better for **large** images (e.g. 28×28 or photos), but it adds complexity. Learn the MLP first, CNN next.

---

## 3. Where can this method be used? (real-world uses)

MLPs work best on **tabular / fixed-size numeric data**:

| Field | Example |
|---|---|
| Banking | Credit-card fraud detection, loan default prediction |
| Healthcare | Predicting diabetes or heart-disease risk from patient measurements |
| Business | Customer churn prediction, sales forecasting |
| Post / banks | Reading handwritten postcodes and cheque amounts (the original use case for digit recognisers) |
| Engineering | Predicting machine failure from sensor readings |
| Recommendation | The final layers of YouTube/Netflix recommender systems are MLPs |
| Inside bigger models | Every Transformer (the "T" in GPT) contains MLP blocks |

---

## 4. Step-by-step explanation of the code

Open `digit_recognizer_mlp.py` alongside this; the steps match the comments.

### STEP 1: Load the data
`X` has shape `(1797, 64)`: 1,797 images, each flattened from 8×8 into one row of 64 numbers. `y` holds the correct digit for each image.

### STEP 2: Prepare the data
- **Scale** pixels from 0–16 to 0–1 (`X / 16`). Small, similar-sized inputs make training stable.
- **Split** into 80% training (1,437 images) and 20% test (360 images). The test set is like a final exam: the network never studies it.
- **One-hot encode** labels: `5 → [0,0,0,0,0,1,0,0,0,0]`, because the network outputs 10 numbers and we compare 10 with 10.

### STEP 3: Building blocks
- **ReLU** `max(0, z)`: the *activation function*. Without it, stacking layers would still just be one straight-line model. ReLU adds the "bend" that lets the network learn complex patterns.
- **Softmax**: turns 10 raw scores into 10 probabilities that sum to 1, e.g. "90% it's a 3, 5% it's an 8, …".
- **Cross-entropy loss**: one number measuring how wrong the network is. If it gives the correct digit probability 0.99, the loss is tiny. If it gives 0.01, the loss is big.

### STEP 4: Initialise weights
Weights start as **small random numbers**. If they all started at 0, every neuron would learn the same thing. We use *He initialisation* (`× sqrt(2 / inputs)`), which suits ReLU.

### STEP 5: Forward pass (predict)
```
Z1 = X · W1 + b1     # each hidden neuron computes a weighted sum of the 64 pixels
A1 = ReLU(Z1)        # keep the positive signals
Z2 = A1 · W2 + b2    # each output neuron computes a weighted sum of the 32 hidden values
A2 = softmax(Z2)     # probabilities for digits 0..9
```
A neuron is just: **multiply inputs by weights, add them up, add a bias, apply an activation.**

### STEP 6: Backward pass (backpropagation)
This is the "learning" part. Using the **chain rule** from calculus, we work backwards from the error to find, for every weight, *"which direction should I move this weight to reduce the loss?"* (the **gradient**).
- Output layer: `dZ2 = prediction − truth` (softmax + cross-entropy gives this neat formula).
- Hidden layer: send that error back through `W2`, then through ReLU's slope.

### STEP 7: Training loop (gradient descent)
For each **epoch** (one full pass over the training data):
1. Shuffle the images.
2. Take a **mini-batch** of 32 images.
3. Forward pass → backward pass.
4. Update every weight: `W = W − learning_rate × gradient` (take a small step "downhill" on the loss).

Hyperparameters (settings *you* choose, not learned):
| Setting | Value | Meaning |
|---|---|---|
| `learning_rate` | 0.1 | Step size. Too big = unstable, too small = slow. |
| `epochs` | 100 | Passes through the training set. |
| `batch_size` | 32 | Images per weight update. |
| `n_hidden` | 32 | Neurons in the hidden layer. |

### STEP 8: Evaluate
On the 360 unseen test images: **96.39% correct (347/360).** Digits 2, 4 and 5 were perfect. Digit 8 was hardest (88.6%), since it is often confused with 1 or 9.

### STEP 9: Visualise
- `1_learning_curves.png`: loss falls and accuracy rises quickly in the first ~10 epochs, then levels off. Training accuracy reaches ~100% while test accuracy stays ~96–97%. That gap is a little **overfitting** (the network memorises training images slightly).
- `2_confusion_matrix.png`: rows are true digits, columns are predictions. The diagonal shows correct answers; anything off the diagonal is a mistake.
- `3_sample_predictions.png`: real test images with predictions. Red titles are mistakes.

### STEP 10: Predict one image
`predict_one()` shows how you would use the trained model in a real app: give it 64 pixels, get back a digit and a confidence.

---

## 5. Key vocabulary (cheat sheet)

| Term | Simple meaning |
|---|---|
| Neuron | Weighted sum of inputs + bias, then an activation |
| Weight / bias | The numbers the network learns |
| Layer | A group of neurons working in parallel |
| Activation function | Adds non-linearity (ReLU, sigmoid, tanh, softmax) |
| Forward pass | Input → prediction |
| Loss function | Measures how wrong the prediction is |
| Backpropagation | Chain rule to compute the gradient for every weight |
| Gradient descent | Move weights a small step against the gradient |
| Epoch | One full pass over the training data |
| Mini-batch | A small group of examples used for one update |
| Learning rate | Size of each update step |
| Overfitting | Great on training data, worse on new data |
| Hyperparameter | A setting you choose (layers, neurons, learning rate…) |

---

## 6. Exercises to try (learn by changing things)

1. Change `n_hidden` to 8, 64, 128. How does test accuracy change?
2. Set `learning_rate` to 1.0 and then 0.001. What happens to the loss curve?
3. Replace ReLU with **sigmoid** `1/(1+exp(-z))` (its derivative is `s*(1-s)`). Is it slower?
4. Add a **second hidden layer** (you will need `W3`, `b3` and one more backprop step).
5. Reduce overfitting with **L2 regularisation**: add `lambda * W` to each `dW`.
6. Compare with scikit-learn's ready-made version:
   ```python
   from sklearn.neural_network import MLPClassifier
   clf = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300).fit(X_train, y_train)
   print(clf.score(X_test, y_test))
   ```
7. Rebuild the same network in **Keras/TensorFlow** or **PyTorch** (about 10 lines).
8. Next step: try a **CNN** on the larger MNIST dataset (28×28 images).

---

## 7. Study material

### Start here (visual intuition)
- **3Blue1Brown: "Neural Networks" YouTube series.** The best visual explanation of neurons, gradient descent and backpropagation. Watch chapters 1–4.
- **TensorFlow Playground** (playground.tensorflow.org). Train a tiny network in your browser and watch it learn.

### Free books / notes
- **Michael Nielsen: *Neural Networks and Deep Learning*** (neuralnetworksanddeeplearning.com). Free online, and it builds a digit recogniser just like this one. Chapters 1–2 match this project exactly.
- **Stanford CS231n course notes** (cs231n.github.io). Clear notes on backprop, activation functions and training tips.
- **Goodfellow, Bengio & Courville: *Deep Learning*** (deeplearningbook.org). The standard textbook. Chapter 6 covers feedforward networks. More mathematical.

### Courses
- **Andrew Ng: Deep Learning Specialization (Coursera / DeepLearning.AI).** Course 1 covers exactly this: building a neural network from scratch with NumPy.
- **Andrej Karpathy: "Neural Networks: Zero to Hero" (YouTube).** The first video builds backpropagation from scratch (micrograd). Excellent once you know the basics.
- **fast.ai: Practical Deep Learning for Coders.** A free, practical, top-down course.

### Practical book
- **Aurélien Géron: *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*.** Chapter 10 covers MLPs in Keras.

### Maths you need (only a little)
- **Linear algebra:** matrix multiplication (3Blue1Brown, "Essence of Linear Algebra").
- **Calculus:** derivatives and the chain rule (3Blue1Brown, "Essence of Calculus").
- **Probability:** what a probability distribution is (Khan Academy).

### Suggested 2-week plan
| Days | Do |
|---|---|
| 1–2 | Watch 3Blue1Brown NN chapters 1–4. Play with TensorFlow Playground. |
| 3–4 | Read Nielsen chapter 1. Run this project and read every comment. |
| 5–6 | Read Nielsen chapter 2 (backprop). Re-derive STEP 6 on paper. |
| 7–9 | Do exercises 1–5 above. |
| 10–11 | Exercises 6–7: rebuild it with scikit-learn and Keras/PyTorch. |
| 12–14 | Learn CNNs (CS231n notes) and try MNIST. |
