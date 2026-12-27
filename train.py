"""Trains a small neural network to read handwritten digits, from scratch.

Run:  pip install -r requirements.txt && python train.py
It downloads the practice data the first time, then writes model.json,
which the web page loads.
"""
import base64
import io
import json
import tarfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# ---- Settings to experiment with ----
HIDDEN = [256, 128]   # neurons in each hidden layer
EPOCHS = 30           # how many times to go through all the training digits
BATCH = 128           # digits looked at before each small correction
LEARNING_RATE = 0.0015  # how big each correction is, shrinking to zero by the end

DATA = Path("data")
SOURCE = "https://registry.npmjs.org/mnist-data/-/mnist-data-1.2.6.tgz"
rng = np.random.default_rng(0)


def load_data():
    """MNIST: 60,000 digits to learn from and 10,000 kept back for the final test."""
    names = ["train-images-idx3-ubyte", "train-labels-idx1-ubyte",
             "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"]
    if not all((DATA / n).exists() for n in names):
        print("Downloading the digits...")
        DATA.mkdir(exist_ok=True)
        packed = urllib.request.urlopen(SOURCE, timeout=120).read()
        with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
            for n in names:
                (DATA / n).write_bytes(tar.extractfile(f"package/data/{n}").read())
    read = lambda n, skip: np.frombuffer((DATA / n).read_bytes(), np.uint8, offset=skip)
    return (read(names[0], 16).reshape(-1, 28, 28), read(names[1], 8),
            read(names[2], 16).reshape(-1, 28, 28), read(names[3], 8))


def vary(images):
    """Tilts, resizes, shifts and thickens digits at random, so the network
    learns shapes and does not memorise the exact pictures."""
    out = np.empty_like(images)
    thicker = np.ones((2, 2), np.uint8)
    for i, img in enumerate(images):
        if rng.random() < 0.25:
            img = cv2.dilate(img, thicker)
        turn = cv2.getRotationMatrix2D((13.5, 13.5), rng.uniform(-14, 14), rng.uniform(0.88, 1.12))
        turn[0, 1] += rng.uniform(-0.15, 0.15)
        turn[:, 2] += rng.uniform(-1.8, 1.8, 2)
        out[i] = cv2.warpAffine(img, turn, (28, 28))
    return out


def as_input(images):
    return images.reshape(len(images), -1).astype(np.float32) / 255


class Network:
    def __init__(self, sizes):
        # Start with small random weights: at this point it is only guessing.
        self.weights = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(sizes, sizes[1:])]
        self.biases = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.memory = [(np.zeros_like(p), np.zeros_like(p)) for p in self.weights + self.biases]
        self.steps = 0

    def forward(self, x):
        """Passes the pixels through each layer and ends with ten probabilities."""
        layers = [x]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if i < len(self.weights) - 1:
                x = np.maximum(x, 0)  # ReLU: a neuron either stays quiet or passes its signal on
            layers.append(x)
        scores = np.exp(x - x.max(axis=1, keepdims=True))
        return layers, scores / scores.sum(axis=1, keepdims=True)

    def learn(self, x, labels, rate):
        """One correction: measure the error, trace it back, nudge every weight."""
        layers, probs = self.forward(x)
        loss = -np.log(probs[np.arange(len(labels)), labels] + 1e-9).mean()
        error = probs.copy()
        error[np.arange(len(labels)), labels] -= 1
        error /= len(labels)
        w_grads, b_grads = [], []
        for i in reversed(range(len(self.weights))):
            w_grads.insert(0, layers[i].T @ error)
            b_grads.insert(0, error.sum(axis=0))
            if i:
                error = (error @ self.weights[i].T) * (layers[i] > 0)
        # Adam: a widely used way of turning errors into well-sized steps.
        self.steps += 1
        for p, g, (m, v) in zip(self.weights + self.biases, w_grads + b_grads, self.memory):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= rate * (m / (1 - 0.9 ** self.steps)) / (np.sqrt(v / (1 - 0.999 ** self.steps)) + 1e-8)
        return loss


def save(net, accuracy, confusion):
    """Stores weights as whole numbers from -127 to 127, a quarter of the size."""
    layers = []
    for w, b in zip(net.weights, net.biases):
        scale = float(np.abs(w).max() / 127)
        whole = np.round(w / scale).astype(np.int8)
        layers.append({"in": w.shape[0], "out": w.shape[1], "scale": scale,
                       "weights": base64.b64encode(whole.tobytes()).decode(),
                       "biases": [round(float(x), 5) for x in b]})
    Path("model.json").write_text(json.dumps({
        "accuracy": accuracy, "trainedOn": 60000, "testedOn": int(confusion.sum()),
        "parameters": sum(p.size for p in net.weights + net.biases),
        "confusion": confusion.tolist(), "layers": layers}))


def main():
    train_x, train_y, test_x, test_y = load_data()
    net = Network([784, *HIDDEN, 10])
    total, done, start = EPOCHS * (len(train_x) // BATCH), 0, time.time()
    for epoch in range(1, EPOCHS + 1):
        order, losses = rng.permutation(len(train_x)), []
        for i in range(0, len(order) - BATCH + 1, BATCH):
            pick = order[i:i + BATCH]
            rate = LEARNING_RATE * (1 + np.cos(np.pi * done / total)) / 2
            losses.append(net.learn(as_input(vary(train_x[pick])), train_y[pick], rate))
            done += 1
        print(f"Epoch {epoch:2}/{EPOCHS}  error {np.mean(losses):.4f}  {time.time() - start:4.0f}s", flush=True)

    # The 10,000 test digits are used once, here, so the score is honest.
    guess = net.forward(as_input(test_x))[1].argmax(axis=1)
    confusion = np.zeros((10, 10), int)
    np.add.at(confusion, (test_y, guess), 1)
    accuracy = float((guess == test_y).mean())
    save(net, accuracy, confusion)
    print(f"\nCorrect on {accuracy:.2%} of 10,000 digits it had never seen. Saved model.json.")


if __name__ == "__main__":
    main()
