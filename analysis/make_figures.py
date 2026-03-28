import os
import torch
import matplotlib.pyplot as plt
import numpy as np

def generate_spectrum_scatter(eigs, title, filename):
    plt.figure(figsize=(6, 6))
    plt.scatter(eigs.real, eigs.imag, alpha=0.7, color='b')

    # Draw unit circle
    circle = plt.Circle((0, 0), 1, color='r', fill=False, linestyle='--')
    plt.gca().add_patch(circle)

    plt.xlim(-1.5, 1.5)
    plt.ylim(-1.5, 1.5)
    plt.axhline(0, color='k', linewidth=0.5)
    plt.axvline(0, color='k', linewidth=0.5)
    plt.grid(True, linestyle=':')
    plt.title(title)
    plt.xlabel('Real')
    plt.ylabel('Imaginary')
    plt.savefig(filename)
    plt.close()

def generate_rollout_error_curve(steps, errors_dict, filename):
    plt.figure(figsize=(8, 5))
    for label, errors in errors_dict.items():
        plt.plot(steps, errors, marker='o', label=label)

    plt.xlabel('Rollout Steps')
    plt.ylabel('MSE Error')
    plt.title('Multi-step Rollout Error Comparison')
    plt.legend()
    plt.grid(True, linestyle=':')
    plt.savefig(filename)
    plt.close()

if __name__ == "__main__":
    os.makedirs("analysis/figures", exist_ok=True)

    # Dummy eigs
    eigs_dummy = np.random.randn(64) + 1j * np.random.randn(64)
    eigs_dummy = eigs_dummy / (np.abs(eigs_dummy) * 1.1)  # scale inside unit circle
    generate_spectrum_scatter(eigs_dummy, "Koopman Spectrum (K_s)", "analysis/figures/spectrum_Ks.png")

    # Dummy rollout errors
    steps = [1, 5, 10, 20]
    errors = {
        "Baseline": [0.01, 0.05, 0.15, 0.40],
        "Koopman (Node)": [0.009, 0.04, 0.09, 0.20],
        "Koopman (Edge)": [0.008, 0.035, 0.08, 0.16]
    }
    generate_rollout_error_curve(steps, errors, "analysis/figures/rollout_errors.png")
    print("Figures generated in analysis/figures/")
