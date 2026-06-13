"""
QAOA MNIST 0-5 Classifier
"""
import argparse
import sys
import time

npr = None
qml = None
np = None
fetch_openml = None
PCA = None
MinMaxScaler = None
accuracy_score = None

ENCODING_OPTIONS = {
    1: ("angle", "Angle encoding"),
    2: ("amplitude", "Amplitude encoding"),
    3: ("basis", "Basis encoding"),
    4: ("hamiltonian", "Hamiltonian encoding"),
    5: ("hybrid", "Hybrid encoding"),
    6: ("qudit", "Qudit-inspired encoding"),
}

WEIGHT_OPTIONS = {
    1: ("continuous", None, "Continuous weights"),
    2: ("binary", "sign", "Binary sign"),
    3: ("binary", "threshold", "Binary threshold"),
    4: ("binary", "multi_bit", "Binary multi-bit"),
    5: ("binary", "trainable", "Binary trainable"),
}

# ============================================================
# Argument Parser
# ============================================================
class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass

def build_usage_epilog():
    encoding_lines = [
        f"  {key}: {name:<12} {description}"
        for key, (name, description) in ENCODING_OPTIONS.items()
    ]
    weight_lines = [
        f"  {key}: {label}"
        for key, (_, __, label) in WEIGHT_OPTIONS.items()
    ]
    return (
        "Encoding keys:\n"
        + "\n".join(encoding_lines)
        + "\n\nWeight keys:\n"
        + "\n".join(weight_lines)
        + "\n\nExamples:\n"
        + "  python qaoav6.py --encoding 1 --weight 1\n"
        + "  python qaoav6.py -e 4 -w 3 --steps 20 --samples 6"
    )

def load_runtime_dependencies():
    global npr, qml, np, fetch_openml, PCA, MinMaxScaler, accuracy_score

    if qml is not None:
        return

    try:
        import numpy as numpy_runtime
        import pennylane as pennylane_runtime
        from pennylane import numpy as pennylane_numpy_runtime
        from sklearn.datasets import fetch_openml as fetch_openml_runtime
        from sklearn.decomposition import PCA as pca_runtime
        from sklearn.preprocessing import MinMaxScaler as minmax_scaler_runtime
        from sklearn.metrics import accuracy_score as accuracy_score_runtime
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing dependency: {exc.name}. Install the required packages before running qaoav6.py."
        ) from exc

    npr = numpy_runtime
    qml = pennylane_runtime
    np = pennylane_numpy_runtime
    fetch_openml = fetch_openml_runtime
    PCA = pca_runtime
    MinMaxScaler = minmax_scaler_runtime
    accuracy_score = accuracy_score_runtime

def parse_args():
    parser = argparse.ArgumentParser(
        prog="qaoav6.py",
        description="QAOA MNIST 0-5 classifier with selectable encoding and weight styles.",
        formatter_class=HelpFormatter,
        epilog=build_usage_epilog(),
    )
    parser.add_argument("--encoding", "-e", type=int,
        choices=sorted(ENCODING_OPTIONS), default=1,
        help="Encoding key. See the mapping below.")
    parser.add_argument("--weight", "-w", type=int,
        choices=sorted(WEIGHT_OPTIONS), default=1,
        help="Weight key. See the mapping below.")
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
        return parser.parse_args([])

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
def prepare_qubit_features(x, n_qubits):
    """Return exactly one feature angle per qubit, padding with zeros if needed."""
    values = [x[i] if i < len(x) else 0.0 for i in range(n_qubits)]
    return np.array(values)

def pairwise_feature(left, right):
    """Keep pairwise interaction angles in a stable range near [0, pi]."""
    return (left * right) / float(np.pi)

def amplitude_encoding(x, n_qubits):
    qml.AmplitudeEmbedding(
        features=np.array(x),
        wires=range(n_qubits),
        pad_with=0.0,
        normalize=True,
    )

def angle_encoding(x, n_qubits):
    features = prepare_qubit_features(x, n_qubits)
    qml.AngleEmbedding(features=features, wires=range(n_qubits), rotation="Y")
    qml.AngleEmbedding(features=features / 2.0, wires=range(n_qubits), rotation="Z")

def basis_encoding(x, n_qubits):
    features = prepare_qubit_features(x, n_qubits)
    binary = np.where(features > float(np.pi) / 2.0, 1, 0)
    qml.BasisEmbedding(binary, wires=range(n_qubits))

def hamiltonian_encoding(x, n_qubits):
    features = prepare_qubit_features(x, n_qubits)
    for i in range(n_qubits):
        qml.Hadamard(wires=i)
        qml.RZ(features[i], wires=i)
    for i in range(n_qubits - 1):
        qml.MultiRZ(pairwise_feature(features[i], features[i + 1]), wires=[i, i + 1])

def hybrid_encoding(x, n_qubits):
    features = prepare_qubit_features(x, n_qubits)
    qml.AngleEmbedding(features=features, wires=range(n_qubits), rotation="Y")
    for i in range(n_qubits - 1):
        qml.CZ(wires=[i, i + 1])
        qml.RZ((features[i] + features[i + 1]) / 2.0, wires=i + 1)
    for i in range(n_qubits):
        qml.RX(features[i] / 2.0, wires=i)

def qudit_encoding(x, n_qubits):
    features = prepare_qubit_features(x, n_qubits)
    for i in range(n_qubits):
        qml.RX(features[i], wires=i)
        qml.RY(features[i] / 2.0, wires=i)
        qml.RZ(features[i] / 3.0, wires=i)
    for i in range(n_qubits - 1):
        qml.CZ(wires=[i, i + 1])

ENCODING_FNS = {
    "amplitude":   amplitude_encoding,
    "angle":       angle_encoding,
    "basis":       basis_encoding,
    "hamiltonian": hamiltonian_encoding,
    "hybrid":      hybrid_encoding,
    "qudit":       qudit_encoding,
}

WEIGHT_COMBOS = [
    (weight_mode, binary_type)
    for _, (weight_mode, binary_type, _) in WEIGHT_OPTIONS.items()
]

def resolve_encoding(encoding_key):
    return ENCODING_OPTIONS[encoding_key][0]

def resolve_weight(weight_key):
    weight_mode, binary_type, _ = WEIGHT_OPTIONS[weight_key]
    return weight_mode, binary_type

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
# Use explicit RX/RZ layers instead of generic Hamiltonian objects to
# reduce per-call construction overhead inside the training loop.
# ============================================================
def apply_cost_layer(features, gamma, n_qubits):
    for i in range(n_qubits):
        qml.RZ(2.0 * gamma * features[i], wires=i)

def apply_mixer_layer(beta, n_qubits):
    for i in range(n_qubits):
        qml.RX(2.0 * beta, wires=i)

def build_qaoa_circuit(dev, n_qubits, p, encoding, weight_mode, binary_type):

    @qml.qnode(dev)
    def qaoa_circuit(x, gammas, betas):
        g = gammas
        b = betas
        features = prepare_qubit_features(x, n_qubits)
        if weight_mode == "binary":
            g = apply_binary(g, binary_type)
            b = apply_binary(b, binary_type)
        ENCODING_FNS[encoding](features, n_qubits)
        for k in range(p):
            apply_cost_layer(features, g[k], n_qubits)
            apply_mixer_layer(b[k], n_qubits)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return qaoa_circuit

# ============================================================
# Loss & Training
# ============================================================
def evaluate_energy(circuit, x, gammas, betas, n_qubits):
    z_expectations = np.array(circuit(x, gammas, betas))
    features = prepare_qubit_features(x, n_qubits)
    return np.dot(features, z_expectations)

def loss_fn(params, X, y_binary, circuit, p):
    gammas, betas = params[:p], params[p:]
    n_qubits = len(X[0])
    energies = np.array([evaluate_energy(circuit, x, gammas, betas, n_qubits) for x in X])
    return np.mean((energies - y_binary) ** 2)

def train_model(X, y_binary, circuit, p, steps, lr, quiet):
    params = np.random.uniform(0, float(np.pi), 2 * p, requires_grad=True)
    opt    = qml.AdamOptimizer(lr)
    for step in range(steps):
        params, current_loss = opt.step_and_cost(
            lambda v: loss_fn(v, X, y_binary, circuit, p),
            params,
        )
        if not quiet and (step + 1) % 10 == 0:
            print(f"    step {step+1:3d}/{steps}  loss: {float(current_loss):.4f}")
    return params[:p], params[p:]

# ============================================================
# Prediction
# Fix: use numpy (not pennylane np) for inference — no gradient
# needed, and avoids any STE/ArrayBox interaction at predict time
# ============================================================
def predict(X, models, circuit):
    n_qubits = len(X[0])
    energies = []
    for digit in range(6):
        gammas, betas = models[digit]
        # Convert to plain numpy for inference — clean, no autograd overhead
        g = npr.array(gammas)
        b = npr.array(betas)
        e = npr.array([float(evaluate_energy(circuit, x, g, b, n_qubits)) for x in X])
        energies.append(e)
    energies = npr.stack(energies, axis=1)   # (N, 6)
    return npr.argmax(energies, axis=1)

# ============================================================
# Run one experiment
# ============================================================
def make_device(gpu, n_qubits):
    if gpu:
        return qml.device("lightning.gpu", wires=n_qubits), "lightning.gpu"

    for device_name in ("lightning.qubit", "default.qubit"):
        try:
            return qml.device(device_name, wires=n_qubits), device_name
        except Exception:
            continue

    raise RuntimeError("Could not initialize a PennyLane simulator device.")

def run(encoding, weight_mode, binary_type, p, n_qubits,
        n_samples, steps, lr, gpu, quiet, X=None, y=None):
    dev, device_name = make_device(gpu, n_qubits)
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
    load_runtime_dependencies()
    selected_encoding = resolve_encoding(args.encoding)
    selected_weight_mode, selected_binary_type = resolve_weight(args.weight)

    if args.compare:
        X, y = load_data(args.samples, args.qubits)
        all_encodings = [name for name, _ in ENCODING_OPTIONS.values()]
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
            encoding=selected_encoding,
            weight_mode=selected_weight_mode,
            binary_type=selected_binary_type,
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
