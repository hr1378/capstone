"""
QAOA MNIST 0-5 Classifier
"""
import argparse
import time
import numpy as npr
import pennylane as qml
from pennylane import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score

# ============================================================
# Argument Parser
# ============================================================
def parse_args():
    import sys

    parser = argparse.ArgumentParser(
        prog="qaoa_mnist.py",
        description="QAOA MNIST 0-5 classifier with multiple quantum encodings.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--encoding", "-e",
        choices=["angle", "amplitude", "basis", "hamiltonian", "hybrid", "qudit"],
        default="angle")
    parser.add_argument("--weight-mode", "-w",
        choices=["continuous", "binary"], default="continuous", dest="weight_mode")
    parser.add_argument("--binary-type", "-b",
        choices=["sign", "threshold", "multi_bit", "trainable"],
        default="sign", dest="binary_type")
    parser.add_argument("--p", type=int, default=3,
        help="QAOA layers — use >=3 for enough parameters to differentiate 6 classes.")
    parser.add_argument("--qubits", type=int, default=4)
    parser.add_argument("--samples", "-n", type=int, default=6)
    parser.add_argument("--steps", "-s", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--gpu", action="store_true", default=False)
    parser.add_argument("--compare", action="store_true", default=False)
    parser.add_argument("--quiet", "-q", action="store_true", default=False)

    if 'ipykernel' in sys.modules:
        return parser.parse_args([
            "--encoding",    "angle",
            "--weight-mode", "continuous",
            "--p",           "3",
            "--qubits",      "4",
            "--samples",     "6",
            "--steps",       "40",
            "--lr",          "0.1",
            "--compare",
        ])

    return parser.parse_args()

# ============================================================
# Binary Weight Functions — correct STE using pennylane np
# throughout so autograd never loses the graph
# ============================================================
def _ste(continuous, quantised):
    """Forward = quantised value; backward = gradient of continuous."""
    return continuous + (quantised - continuous)

def binary_sign(weights):
    q = np.where(weights >= 0, 1.0, -1.0)          # stay in pennylane np
    return _ste(weights, q)

def binary_threshold(weights):
    q = np.where(weights >= 0, 1.0, 0.0)
    return _ste(weights, q)

def binary_multibit(weights, levels=4):
    max_abs = np.max(np.abs(weights))
    w_norm  = weights / (max_abs + 1e-8)            # keep in autograd graph
    step    = 2.0 / (levels - 1)
    q       = np.round((w_norm + 1) / step) * step - 1
    return _ste(weights, q)

def binary_trainable(weights):
    q = np.where(weights >= 0, 1.0, -1.0)
    return _ste(weights, q)

def apply_binary(weights, binary_type):
    return {
        "sign":      binary_sign,
        "threshold": binary_threshold,
        "multi_bit": binary_multibit,
        "trainable": binary_trainable,
    }[binary_type](weights)

# ============================================================
# Encoding Functions
# ============================================================
def amplitude_encoding(x, n_qubits):
    state_size = 2 ** n_qubits
    padded = npr.zeros(state_size)
    padded[:len(x)] = x
    norm = npr.linalg.norm(padded)
    if norm == 0:
        padded[0] = 1.0
    qml.AmplitudeEmbedding(padded, wires=range(n_qubits), normalize=True)

def angle_encoding(x, n_qubits):
    for i in range(n_qubits):
        qml.RX(x[i], wires=i)
        qml.RY(x[i], wires=i)
        qml.RZ(x[i], wires=i)

def basis_encoding(x, n_qubits):
    binary = (x > float(np.pi) / 2).astype(int)
    for i in range(n_qubits):
        if binary[i] == 1:
            qml.PauliX(wires=i)

def hamiltonian_encoding(x, n_qubits):
    for i in range(n_qubits):
        qml.RZ(x[i], wires=i)
    for i in range(n_qubits - 1):
        qml.CNOT(wires=[i, i + 1])

def hybrid_encoding(x, n_qubits):
    for i in range(n_qubits):
        qml.RY(x[i], wires=i)
    for i in range(n_qubits - 1):
        qml.CZ(wires=[i, i + 1])
    for i in range(n_qubits):
        qml.RZ(x[i] ** 2, wires=i)

def qudit_encoding(x, n_qubits):
    for i in range(n_qubits):
        qml.RX(x[i],     wires=i)
        qml.RY(x[i] / 2, wires=i)
        qml.RZ(x[i] / 3, wires=i)

ENCODING_FNS = {
    "amplitude":   amplitude_encoding,
    "angle":       angle_encoding,
    "basis":       basis_encoding,
    "hamiltonian": hamiltonian_encoding,
    "hybrid":      hybrid_encoding,
    "qudit":       qudit_encoding,
}

WEIGHT_COMBOS = [
    ("continuous", None),
    ("binary", "sign"),
    ("binary", "threshold"),
    ("binary", "multi_bit"),
    ("binary", "trainable"),
]

# ============================================================
# Data Loading
# ============================================================
def load_data(n_samples, n_qubits):
    print("Loading MNIST... (may take ~30s on first run)")
    X_raw, y_raw = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
    y_raw = y_raw.astype(int)
    selected_indices = [npr.where(y_raw == digit)[0][0] for digit in range(6)]
    X_raw = X_raw[selected_indices]
    y_raw = y_raw[selected_indices]
    X_proc = PCA(n_components=n_qubits).fit_transform(X_raw)
    X_proc = MinMaxScaler(feature_range=(0, float(np.pi))).fit_transform(X_proc)
    print(f"  Shape: {X_proc.shape}  |  Classes: {dict(zip(*npr.unique(y_raw, return_counts=True)))}")
    return npr.array(X_proc), npr.array(y_raw)

# ============================================================
# QAOA Circuit Builder
# Fix: remove float() cast on x — causes ArrayBox crash during
# autograd backward pass when binary STE is active
# ============================================================
def build_qaoa_circuit(dev, n_qubits, p, encoding, weight_mode, binary_type):
    mixer_h = qml.Hamiltonian(
        [1.0] * n_qubits,
        [qml.PauliX(i) for i in range(n_qubits)]
    )

    def cost_hamiltonian(x):
        # Do NOT cast with float() — breaks autograd tracing
        return qml.Hamiltonian(
            [xi + 0.0 for xi in x],
            [qml.PauliZ(i) for i in range(n_qubits)]
        )

    @qml.qnode(dev)
    def qaoa_circuit(x, gammas, betas):
        g = gammas
        b = betas
        if weight_mode == "binary":
            g = apply_binary(g, binary_type)
            b = apply_binary(b, binary_type)
        H_cost = cost_hamiltonian(x)
        ENCODING_FNS[encoding](x, n_qubits)
        for k in range(p):
            qml.qaoa.cost_layer(g[k], H_cost)
            qml.qaoa.mixer_layer(b[k], mixer_h)
        return qml.expval(H_cost)

    return qaoa_circuit

# ============================================================
# Loss & Training
# ============================================================
def loss_fn(params, X, y_binary, circuit, p):
    gammas, betas = params[:p], params[p:]
    energies = np.array([circuit(x, gammas, betas) for x in X])
    return np.mean((energies - y_binary) ** 2)

def train_model(X, y_binary, circuit, p, steps, lr, quiet):
    params = np.random.uniform(0, float(np.pi), 2 * p, requires_grad=True)
    opt    = qml.AdamOptimizer(lr)
    for step in range(steps):
        params = opt.step(lambda v: loss_fn(v, X, y_binary, circuit, p), params)
        if not quiet and (step + 1) % 10 == 0:
            l = loss_fn(params, X, y_binary, circuit, p)
            print(f"    step {step+1:3d}/{steps}  loss: {float(l):.4f}")
    return params[:p], params[p:]

# ============================================================
# Prediction
# Fix: use numpy (not pennylane np) for inference — no gradient
# needed, and avoids any STE/ArrayBox interaction at predict time
# ============================================================
def predict(X, models, circuit):
    energies = []
    for digit in range(6):
        gammas, betas = models[digit]
        # Convert to plain numpy for inference — clean, no autograd overhead
        g = npr.array(gammas)
        b = npr.array(betas)
        e = npr.array([float(circuit(x, g, b)) for x in X])
        energies.append(e)
    energies = npr.stack(energies, axis=1)   # (N, 6)
    return npr.argmax(energies, axis=1)

# ============================================================
# Run one experiment
# ============================================================
def run(encoding, weight_mode, binary_type, p, n_qubits,
        n_samples, steps, lr, gpu, quiet, X=None, y=None):
    device_name = "lightning.gpu" if gpu else "default.qubit"
    dev = qml.device(device_name, wires=n_qubits)
    wm_label = weight_mode + (f"/{binary_type}" if weight_mode == "binary" else "")

    if not quiet:
        print(f"\n{'='*52}")
        print(f"  Encoding    : {encoding}")
        print(f"  Weight mode : {wm_label}")
        print(f"  QAOA depth  : p={p}   Qubits: {n_qubits}")
        print(f"  Samples     : {n_samples}   Steps: {steps}   LR: {lr}")
        print(f"  Device      : {device_name}")
        print(f"{'='*52}")

    if X is None or y is None:
        X, y = load_data(n_samples, n_qubits)

    circuit = build_qaoa_circuit(dev, n_qubits, p, encoding, weight_mode, binary_type)
    models = {}
    t0 = time.time()

    for digit in range(6):
        if not quiet:
            print(f"\nTraining digit {digit} vs rest...")
        y_binary = (y == digit).astype(float)
        models[digit] = train_model(X, y_binary, circuit, p, steps, lr, quiet)

    elapsed = time.time() - t0
    y_pred = predict(X, models, circuit)
    acc = accuracy_score(y, y_pred)
    print(f"\n  [{encoding:>12} | {wm_label:<22}]  Accuracy: {acc:.4f} ({acc*100:.1f}%)  Time: {elapsed:.1f}s")
    return acc

# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()

    if args.compare:
        X, y = load_data(args.samples, args.qubits)
        all_encodings = ["angle", "amplitude", "basis", "hamiltonian", "hybrid", "qudit"]
        results = {}

        for enc in all_encodings:
            for weight_mode, binary_type in WEIGHT_COMBOS:
                combo_key = (enc, weight_mode + (f"/{binary_type}" if weight_mode == "binary" else ""))
                print(f"\n>>> Encoding: {enc}  |  Weights: {combo_key[1]}")
                try:
                    acc = run(
                        encoding=enc,
                        weight_mode=weight_mode,
                        binary_type=binary_type,
                        p=args.p,
                        n_qubits=args.qubits,
                        n_samples=args.samples,
                        steps=args.steps,
                        lr=args.lr,
                        gpu=args.gpu,
                        quiet=True,
                        X=X, y=y,
                    )
                    results[combo_key] = acc
                except Exception as e:
                    print(f"  ERROR: {e}")
                    results[combo_key] = None

        col_w = 24
        wm_labels = [wm + (f"/{bt}" if wm == "binary" else "") for wm, bt in WEIGHT_COMBOS]
        total_w = 16 + col_w * len(WEIGHT_COMBOS) + 4
        print("\n" + "=" * total_w)
        header = f"  {'Encoding':<14}"
        for lbl in wm_labels:
            header += f"  {lbl:^{col_w}}"
        print(header)
        print("-" * total_w)
        for enc in all_encodings:
            row = f"  {enc:<14}"
            for wm, bt in WEIGHT_COMBOS:
                lbl = wm + (f"/{bt}" if wm == "binary" else "")
                acc = results.get((enc, lbl))
                cell = f"{acc:.4f} ({acc*100:.1f}%)" if acc is not None else "ERROR"
                row += f"  {cell:^{col_w}}"
            print(row)
        print("=" * total_w)

    else:
        run(
            encoding=args.encoding,
            weight_mode=args.weight_mode,
            binary_type=args.binary_type,
            p=args.p,
            n_qubits=args.qubits,
            n_samples=args.samples,
            steps=args.steps,
            lr=args.lr,
            gpu=args.gpu,
            quiet=args.quiet,
        )

if __name__ == "__main__":
    main()