import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC


# ==========================================================
# PART A — DATASET
# ==========================================================

def generate_dataset(n=100, seed=42):
    np.random.seed(seed)
    half = n // 2

    c1 = np.random.randn(half, 2) + np.array([-3, -3])
    c2 = np.random.randn(half, 2) + np.array([3, 3])

    X = np.vstack((c1, c2))
    y = np.hstack((-np.ones(half), np.ones(half)))

    return X, y


# ==========================================================
# PART B — TRAIN MAXIMUM MARGIN CLASSIFIER
# ==========================================================

def train_linear_svm(X, y):
    model = SVC(kernel='linear', C=1e6)
    model.fit(X, y)
    return model


# ==========================================================
# PART C — EXTRACT PARAMETERS
# ==========================================================

def extract_parameters(model):
    w = model.coef_[0]
    b = model.intercept_[0]
    print("||w||:", np.linalg.norm(w))
    return w, b


# ==========================================================
# PART D — CONSTRAINT VERIFICATION
# ==========================================================

def compute_margins(X, y, w, b):
    return y * (X @ w + b)


def verify_constraints(margins):
    m = np.min(margins)
    print("Minimum margin:", m)    
    print("All margins >= 1:", np.all(margins >= 1))


# ==========================================================
# PART E — GEOMETRIC MARGIN WIDTH
# ==========================================================

def compute_margin_width(w):
    return 2 / np.linalg.norm(w)


# ==========================================================
# PART F — SUPPORT VECTORS
# ==========================================================

def analyze_support_vectors(model, X, y, w, b):
    idx = model.support_
    print("Support vector indices:", idx)
    print("Number of support vectors:", len(idx))

    sv = X[idx]
    sv_y = y[idx]

    margins = sv_y * (sv @ w + b)
    print("Support vector margins:", margins)


# ==========================================================
# PART G — REMOVE ONE SUPPORT VECTOR
# ==========================================================

def remove_one_support_vector(model, X, y):
    idx = model.support_[0]
    mask = np.ones(len(X), dtype=bool)
    mask[idx] = False
    return X[mask], y[mask]


# ==========================================================
# PART H — SCALING EXPERIMENT
# ==========================================================

def scale_dataset(X, factor):
    return X * factor

if __name__ == "__main__":
    X, y = generate_dataset(n=100, seed=42)
    print(f"Dataset: {X.shape} ({np.sum(y == -1)} neg, {np.sum(y == 1)} pos)")
    
    plt.figure(figsize=(10, 8))
    plt.scatter(X[y == -1, 0], X[y == -1, 1], label='Class -1', color='blue', s=100)
    plt.scatter(X[y == 1, 0], X[y == 1, 1], label='Class +1', color='red', s=100)
    plt.legend()
    plt.title("Training Data")
    plt.grid(True, alpha=0.3)
    plt.savefig('dataset.png', dpi=100, bbox_inches='tight')
    plt.close()
    
    model = train_linear_svm(X, y)
    w, b = extract_parameters(model)
    
    margins = compute_margins(X, y, w, b)
    verify_constraints(margins)
    
    margin_width = compute_margin_width(w)
    print(f"Margin width: {margin_width:.4f}\n")
    
    analyze_support_vectors(model, X, y, w, b)
    
    plt.figure(figsize=(10, 8))
    plt.scatter(X[y == -1, 0], X[y == -1, 1], label='Class -1', color='blue', s=100, alpha=0.6)
    plt.scatter(X[y == 1, 0], X[y == 1, 1], label='Class +1', color='red', s=100, alpha=0.6)
    
    sv_idx = model.support_
    plt.scatter(X[sv_idx, 0], X[sv_idx, 1], label='Support Vectors', 
                facecolors='none', edgecolors='green', s=300, linewidths=2)
    
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    
    Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contour(xx, yy, Z, levels=[-1, 0, 1], linewidths=[1, 2, 1], 
                colors=['gray', 'black', 'gray'], linestyles=['dashed', 'solid', 'dashed'])
    
    plt.legend()
    plt.title("Decision Boundary")
    plt.grid(True, alpha=0.3)
    plt.savefig('svm_boundary.png', dpi=100, bbox_inches='tight')
    plt.close()
    
    X_removed, y_removed = remove_one_support_vector(model, X, y)
    model_removed = train_linear_svm(X_removed, y_removed)
    w_removed, _ = extract_parameters(model_removed)
    margin_removed = compute_margin_width(w_removed)
    print(f"After removing SV: margin = {margin_removed:.4f} ({((margin_removed - margin_width) / margin_width * 100):.2f}%)\n")
    
    X_scaled = scale_dataset(X, factor=10)
    model_scaled = train_linear_svm(X_scaled, y)
    w_scaled, _ = extract_parameters(model_scaled)
    margin_scaled = compute_margin_width(w_scaled)
    
    pred_original = model.predict(X)
    pred_scaled = model_scaled.predict(X_scaled)
    consistency = np.sum(pred_original == pred_scaled) / len(y) * 100
    
    print(f"Scaled by 10x: margin = {margin_scaled:.4f}")
    print(f"Margin ratio: {margin_scaled / margin_width:.4f}x")
    print(f"Predictions match: {consistency:.1f}%")