"""
Handwritten Digit Recognizer with a Neural Network built FROM SCRATCH
=====================================================================

Method: Multilayer Perceptron (MLP), also called a feedforward neural network,
trained with backpropagation and mini-batch gradient descent.

We only use NumPy for the maths. scikit-learn is used ONLY to load the dataset
and split it, and matplotlib ONLY to draw pictures. Every neural-network part
(forward pass, loss, gradients, weight updates) is written by hand so you can
see exactly what happens inside.

Network shape:
    input (64 pixels)  ->  hidden layer (32 neurons, ReLU)  ->  output (10 classes, softmax)

Run:
    python3 digit_recognizer_mlp.py
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

np.random.seed(42)  # same random numbers every run -> reproducible results


# ---------------------------------------------------------------------------
# STEP 1: Load the data
# ---------------------------------------------------------------------------
# 1,797 grayscale images of handwritten digits (0-9), each 8x8 pixels.
# Each pixel is a number from 0 (white) to 16 (black).
digits = load_digits()
X = digits.data          # shape (1797, 64): each image flattened into 64 numbers
y = digits.target        # shape (1797,): the correct digit for each image

print("STEP 1: Data loaded")
print(f"  Images: {X.shape[0]}, pixels per image: {X.shape[1]}, classes: {len(np.unique(y))}")


# ---------------------------------------------------------------------------
# STEP 2: Prepare the data
# ---------------------------------------------------------------------------
# 2a. Scale pixels from 0..16 down to 0..1. Neural networks train much more
#     smoothly when inputs are small and on a similar scale.
X = X / 16.0

# 2b. Split into training data (the network learns from it) and test data
#     (kept hidden, used only at the end to check how well it generalises).
#     stratify=y keeps the same mix of digits in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2c. One-hot encode the labels: digit 3 -> [0,0,0,1,0,0,0,0,0,0].
#     The network has 10 outputs, so the "correct answer" must also have 10 numbers.
def one_hot(labels, num_classes=10):
    out = np.zeros((labels.size, num_classes))
    out[np.arange(labels.size), labels] = 1
    return out

Y_train = one_hot(y_train)
Y_test = one_hot(y_test)

print("STEP 2: Data prepared")
print(f"  Training images: {len(X_train)}, test images: {len(X_test)}")
print(f"  Example label {y_train[0]} as one-hot: {Y_train[0].astype(int)}")


# ---------------------------------------------------------------------------
# STEP 3: Define the building blocks (activation functions and loss)
# ---------------------------------------------------------------------------
def relu(z):
    """ReLU: keeps positive numbers, turns negatives into 0.
    This non-linearity is what lets the network learn curved, complex patterns."""
    return np.maximum(0, z)


def relu_derivative(z):
    """Slope of ReLU: 1 where z > 0, otherwise 0. Needed for backpropagation."""
    return (z > 0).astype(float)


def softmax(z):
    """Turns 10 raw scores into 10 probabilities that add up to 1.
    We subtract the row max first so np.exp never overflows (same result, more stable)."""
    z = z - z.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def cross_entropy_loss(Y_true, Y_prob):
    """How wrong are we? Small when the network gives high probability to the
    correct digit, large when it is confident and wrong."""
    eps = 1e-12  # avoid log(0)
    return -np.mean(np.sum(Y_true * np.log(Y_prob + eps), axis=1))


def accuracy(Y_true, Y_prob):
    """Fraction of images where the most-probable digit is the correct one."""
    return np.mean(np.argmax(Y_prob, axis=1) == np.argmax(Y_true, axis=1))


# ---------------------------------------------------------------------------
# STEP 4: Initialise the network's weights and biases
# ---------------------------------------------------------------------------
# Weights are the "knobs" the network tunes while learning.
# We start them as small random numbers ("He initialisation", good for ReLU).
# Biases start at 0.
n_input, n_hidden, n_output = 64, 32, 10

W1 = np.random.randn(n_input, n_hidden) * np.sqrt(2.0 / n_input)   # (64, 32)
b1 = np.zeros((1, n_hidden))                                         # (1, 32)
W2 = np.random.randn(n_hidden, n_output) * np.sqrt(2.0 / n_hidden)  # (32, 10)
b2 = np.zeros((1, n_output))                                         # (1, 10)

n_params = W1.size + b1.size + W2.size + b2.size
print("STEP 4: Network created")
print(f"  Shape: {n_input} -> {n_hidden} (ReLU) -> {n_output} (softmax)")
print(f"  Learnable parameters: {n_params}")


# ---------------------------------------------------------------------------
# STEP 5: Forward pass (make a prediction)
# ---------------------------------------------------------------------------
def forward(X):
    Z1 = X @ W1 + b1      # weighted sum for each hidden neuron
    A1 = relu(Z1)         # hidden layer "activations"
    Z2 = A1 @ W2 + b2     # weighted sum for each output neuron (raw scores)
    A2 = softmax(Z2)      # probabilities for digits 0..9
    cache = (X, Z1, A1, A2)  # remember these; backprop needs them
    return A2, cache


# ---------------------------------------------------------------------------
# STEP 6: Backward pass (backpropagation: work out how to fix each weight)
# ---------------------------------------------------------------------------
# Using the chain rule of calculus, we compute the gradient of the loss with
# respect to every weight: "if I nudge this weight up, does the loss go up or down,
# and by how much?"
def backward(Y_true, cache):
    X, Z1, A1, A2 = cache
    m = X.shape[0]  # number of images in this batch

    # Output layer. Softmax + cross-entropy has a beautifully simple gradient:
    dZ2 = (A2 - Y_true) / m              # (prediction - truth)
    dW2 = A1.T @ dZ2
    db2 = dZ2.sum(axis=0, keepdims=True)

    # Hidden layer: pass the error backwards through W2, then through ReLU.
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * relu_derivative(Z1)
    dW1 = X.T @ dZ1
    db1 = dZ1.sum(axis=0, keepdims=True)

    return dW1, db1, dW2, db2


# ---------------------------------------------------------------------------
# STEP 7: Training loop (repeat: predict -> measure error -> adjust weights)
# ---------------------------------------------------------------------------
learning_rate = 0.1   # how big a step we take when adjusting weights
epochs = 100          # how many times we go through the whole training set
batch_size = 32       # how many images we look at before each update

history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}

print("STEP 7: Training...")
for epoch in range(1, epochs + 1):
    # Shuffle so the network doesn't see images in the same order every epoch.
    order = np.random.permutation(len(X_train))
    X_shuffled, Y_shuffled = X_train[order], Y_train[order]

    for start in range(0, len(X_train), batch_size):
        X_batch = X_shuffled[start:start + batch_size]
        Y_batch = Y_shuffled[start:start + batch_size]

        probs, cache = forward(X_batch)            # 1. predict
        dW1, db1, dW2, db2 = backward(Y_batch, cache)  # 2. compute gradients

        # 3. Gradient descent: move each weight a small step "downhill".
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    # Track progress on the full train and test sets after each epoch.
    train_probs, _ = forward(X_train)
    test_probs, _ = forward(X_test)
    history["train_loss"].append(cross_entropy_loss(Y_train, train_probs))
    history["test_loss"].append(cross_entropy_loss(Y_test, test_probs))
    history["train_acc"].append(accuracy(Y_train, train_probs))
    history["test_acc"].append(accuracy(Y_test, test_probs))

    if epoch == 1 or epoch % 10 == 0:
        print(f"  Epoch {epoch:3d} | loss {history['train_loss'][-1]:.4f} | "
              f"train acc {history['train_acc'][-1]:.3f} | test acc {history['test_acc'][-1]:.3f}")


# ---------------------------------------------------------------------------
# STEP 8: Evaluate on the unseen test set
# ---------------------------------------------------------------------------
test_probs, _ = forward(X_test)
y_pred = np.argmax(test_probs, axis=1)
final_acc = np.mean(y_pred == y_test)

# Confusion matrix: row = true digit, column = predicted digit.
confusion = np.zeros((10, 10), dtype=int)
for true, pred in zip(y_test, y_pred):
    confusion[true, pred] += 1

print("STEP 8: Final evaluation on test images the network never trained on")
print(f"  Test accuracy: {final_acc * 100:.2f}%  ({np.sum(y_pred == y_test)}/{len(y_test)} correct)")
print("  Per-digit accuracy:")
for d in range(10):
    print(f"    digit {d}: {confusion[d, d] / confusion[d].sum() * 100:5.1f}%")


# ---------------------------------------------------------------------------
# STEP 9: Visualise the results (saved as PNG files)
# ---------------------------------------------------------------------------
# 9a. Learning curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(history["train_loss"], label="train")
ax1.plot(history["test_loss"], label="test")
ax1.set_title("Loss (lower is better)")
ax1.set_xlabel("epoch")
ax1.legend()
ax2.plot(history["train_acc"], label="train")
ax2.plot(history["test_acc"], label="test")
ax2.set_title("Accuracy (higher is better)")
ax2.set_xlabel("epoch")
ax2.legend()
fig.tight_layout()
fig.savefig("1_learning_curves.png", dpi=120)
plt.close(fig)

# 9b. Confusion matrix
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(confusion, cmap="Blues")
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xlabel("Predicted digit")
ax.set_ylabel("True digit")
ax.set_title("Confusion matrix (test set)")
for i in range(10):
    for j in range(10):
        ax.text(j, i, confusion[i, j], ha="center", va="center",
                color="white" if confusion[i, j] > confusion.max() / 2 else "black")
fig.colorbar(im)
fig.tight_layout()
fig.savefig("2_confusion_matrix.png", dpi=120)
plt.close(fig)

# 9c. Some test images with predictions (red title = mistake)
fig, axes = plt.subplots(3, 8, figsize=(12, 5))
wrong = np.where(y_pred != y_test)[0]
right = np.where(y_pred == y_test)[0]
show = np.concatenate([wrong[:8], right[:24 - min(8, len(wrong))]])
for ax, idx in zip(axes.ravel(), show):
    ax.imshow(X_test[idx].reshape(8, 8), cmap="gray_r")
    ok = y_pred[idx] == y_test[idx]
    ax.set_title(f"pred {y_pred[idx]} / true {y_test[idx]}",
                 fontsize=8, color="green" if ok else "red")
    ax.axis("off")
fig.suptitle("Sample predictions (red = mistake)")
fig.tight_layout()
fig.savefig("3_sample_predictions.png", dpi=120)
plt.close(fig)

print("STEP 9: Saved 1_learning_curves.png, 2_confusion_matrix.png, 3_sample_predictions.png")


# ---------------------------------------------------------------------------
# STEP 10: Use the trained network on a single new image
# ---------------------------------------------------------------------------
def predict_one(image_64_pixels):
    probs, _ = forward(image_64_pixels.reshape(1, -1))
    return int(np.argmax(probs)), float(np.max(probs))

digit, confidence = predict_one(X_test[0])
print("STEP 10: Predict a single image")
print(f"  Network says: {digit} (confidence {confidence * 100:.1f}%), real answer: {y_test[0]}")
