"""A small neural network (multi-layer perceptron) written with NumPy only.

42 inputs -> 128 ReLU -> 128 ReLU -> 49 softmax outputs, trained with AdamW.
"""
import numpy as np

# Taken unchanged from an earlier version of this recogniser on the same dataset; not tuned again here.
DEFAULTS = dict(hidden=128, epochs=400, batch=64, lr=2e-3, weight_decay=1e-2, noise=0.15, smoothing=0.05)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, n_in=42, n_out=49, seed=0, **options):
        self.o = {**DEFAULTS, **options}
        self.rng = np.random.default_rng(seed)
        sizes = [n_in, self.o["hidden"], self.o["hidden"], n_out]
        self.W = [self.rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x):
        """Return the value of every layer; the last one is the score before softmax."""
        values = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)
            values.append(x)
        return values

    def gradients(self, x, target):
        """Back-propagation of the cross-entropy loss. `target` holds one probability row per sample."""
        values = self.forward(x)
        probs = softmax(values[-1])
        loss = -(target * np.log(probs + 1e-12)).sum(axis=1).mean()
        delta = (probs - target) / len(x)
        grad_W, grad_b = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            grad_W[i] = values[i].T @ delta
            grad_b[i] = delta.sum(axis=0)
            if i:
                delta = (delta @ self.W[i].T) * (values[i] > 0)
        return loss, grad_W, grad_b

    def fit(self, x, y):
        o = self.o
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)
        self.std[self.std < 1e-6] = 1.0          # the wrist is always 0, so its spread is 0
        x = (x - self.mean) / self.std
        n_out = len(self.b[-1])
        target = np.full((len(y), n_out), o["smoothing"] / n_out)
        target[np.arange(len(y)), y] += 1 - o["smoothing"]

        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        steps_per_epoch = int(np.ceil(len(x) / o["batch"]))
        total, t = o["epochs"] * steps_per_epoch, 0
        self.history = []
        for _ in range(o["epochs"]):
            order, losses = self.rng.permutation(len(x)), []
            for start in range(0, len(x), o["batch"]):
                idx = order[start:start + o["batch"]]
                noisy = x[idx] + self.rng.normal(0, o["noise"], (len(idx), x.shape[1]))
                loss, grad_W, grad_b = self.gradients(noisy, target[idx])
                losses.append(loss)
                lr = o["lr"] * 0.5 * (1 + np.cos(np.pi * t / total))
                t += 1
                for k, (p, g) in enumerate(zip(params, grad_W + grad_b)):
                    p -= lr * o["weight_decay"] * p
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g * g
                    p -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
            self.history.append(float(np.mean(losses)))
        return self

    def predict_proba(self, x):
        return softmax(self.forward((np.atleast_2d(x) - self.mean) / self.std)[-1])

    def to_dict(self):
        """Plain lists, so that the browser can run the same network."""
        def r(a):
            return np.round(a, 6).tolist()
        return dict(mean=r(self.mean), std=r(self.std),
                    layers=[dict(w=r(W.T), b=r(b)) for W, b in zip(self.W, self.b)])
