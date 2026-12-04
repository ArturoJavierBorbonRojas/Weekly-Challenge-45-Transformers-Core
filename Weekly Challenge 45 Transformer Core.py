import numpy as np

# Weekly Challenge 45: Transformer Core - Scaled Dot-Product Self-Attention from Scratch
# Author: Ing. Arturo Javier Borbon Rojas

print("⚡ Initializing Scaled Dot-Product Self-Attention Engine...")
print("-" * 65)

class SelfAttention:
    def __init__(self, d_model, d_k):
        """
        d_model: Dimensionality of each semester's feature vector
        d_k: Dimensionality of Query/Key/Value projection space
        """
        np.random.seed(42)
        self.d_model = d_model
        self.d_k = d_k
        
        # Learnable linear projection matrices (W_Q, W_K, W_V)
        self.W_Q = np.random.randn(d_model, d_k) * 0.5
        self.W_K = np.random.randn(d_model, d_k) * 0.5
        self.W_V = np.random.randn(d_model, d_k) * 0.5

    def softmax(self, x):
        """Numerically stable row-wise Softmax."""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def forward(self, X):
        """
        X: Input sequence matrix of shape (seq_len, d_model)
        Returns: Contextualized output representations and the Attention Weight Matrix
        """
        # 1. Project input sequence into Queries (Q), Keys (K), and Values (V)
        Q = np.dot(X, self.W_Q)
        K = np.dot(X, self.W_K)
        V = np.dot(X, self.W_V)
        
        # 2. Compute raw similarity scores via Scaled Dot-Product: (Q * K^T) / sqrt(d_k)
        scores = np.dot(Q, K.T) / np.sqrt(self.d_k)
        
        # 3. Convert scores into probability distributions (Attention Weights)
        attention_weights = self.softmax(scores)
        
        # 4. Aggregate Values weighted by attention probabilities
        context_output = np.dot(attention_weights, V)
        
        return context_output, attention_weights

# --- Longitudinal Educational Sequence (4 Semesters) ---
# Features per semester: [Normalized Grades, Attendance Rate, Stress Level, Homework Rate]
student_trajectory = np.array([
    [0.92, 0.96, 0.20, 0.95], # Semester 1: Strong start
    [0.88, 0.90, 0.30, 0.85], # Semester 2: Stable
    [0.65, 0.60, 0.78, 0.50], # Semester 3: Burnout onset
    [0.45, 0.35, 0.92, 0.30]  # Semester 4: Critical dropout risk
])

semester_labels = ["Sem 1", "Sem 2", "Sem 3", "Sem 4"]

# Initialize Self-Attention (4 input features -> 4-dimensional attention space)
attention_layer = SelfAttention(d_model=4, d_k=4)
contextual_embeddings, attn_weights = attention_layer.forward(student_trajectory)

print("🔍 ATTENTION WEIGHT MATRIX (How much each semester attends to others):")
header = "        " + "  ".join([f"{s:>7}" for s in semester_labels])
print(header)
print("-" * len(header))

for i, row in enumerate(attn_weights):
    row_str = "  ".join([f"{val * 100:6.2f}%" for val in row])
    print(f"{semester_labels[i]:<6} | {row_str}")

print("-" * 65)
print("📐 Verification (Each row sums to 1.0):", np.allclose(np.sum(attn_weights, axis=1), 1.0))
print("\n🧠 CONTEXTUALIZED REPRESENTATION (Output Matrix Z):")
print(np.round(contextual_embeddings, 3))