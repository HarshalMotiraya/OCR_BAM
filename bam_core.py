import numpy as np


def bipolar_activation(net_input, prev_state=None):
    """
    Three-valued bipolar activation function:
      +1 if net_input > 0
      -1 if net_input < 0
       0 (or prev_state if hold_zero=True) if net_input == 0
    """
    out = np.zeros_like(net_input, dtype=int)
    out[net_input > 0] = 1
    out[net_input < 0] = -1
    if prev_state is not None:
        zero_mask = (net_input == 0)
        out[zero_mask] = prev_state[zero_mask]
    return out


def compute_energy(x, W, y):
    """Lyapunov energy function: E = -X * W * Y^T"""
    return int(-np.dot(x @ W, y))


def train_bam(X_list, Y_list):
    """
    Hebbian outer-product learning rule:
      W = sum(X_p^T * Y_p)
    """
    n_features = X_list[0].shape[0]
    m_targets = Y_list[0].shape[0]
    W = np.zeros((n_features, m_targets), dtype=int)

    for x, y in zip(X_list, Y_list):
        W += np.outer(x, y)
    return W


def recall_bam(x_input, W, max_iters=10, hold_zero=False):
    """
    Bidirectional recall loop (X <-> Y) until equilibrium.
    Returns (x_reconstructed, y_recalled, history_log).
    """
    x = x_input.copy()
    y = np.zeros(W.shape[1], dtype=int)
    history = []

    for step in range(1, max_iters + 1):
        # Forward Pass (X -> Y)
        y_in = x @ W
        y_new = bipolar_activation(y_in, prev_state=y if hold_zero else None)

        # Backward Pass (Y -> X)
        x_in = y_new @ W.T
        x_new = bipolar_activation(x_in, prev_state=x if hold_zero else None)

        energy = compute_energy(x_new, W, y_new)
        history.append({
            "step": step,
            "y_in": y_in.tolist(),
            "y": y_new.tolist(),
            "x_in": x_in.tolist(),
            "x": x_new.tolist(),
            "energy": energy,
        })

        # Convergence check
        if np.array_equal(x_new, x) and np.array_equal(y_new, y):
            break

        x, y = x_new, y_new

    return x, y, history


def hamming_distance(vec1, vec2):
    """Computes the number of differing bit positions between two vectors."""
    return int(np.sum(vec1 != vec2))


if __name__ == "__main__":
    from dataset import ALPHABET_5X3, TARGETS_2

    # Quick verification with 'P' and 'R'
    X_train = [ALPHABET_5X3["P"], ALPHABET_5X3["R"]]
    W = train_bam(X_train, TARGETS_2)
    x_rec, y_rec, hist = recall_bam(ALPHABET_5X3["P"], W)

    print("Weight matrix shape:", W.shape)
    print("Recalled Y for 'P':", y_rec.tolist())
    print("Final Lyapunov Energy:", hist[-1]["energy"])