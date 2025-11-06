from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, state_fidelity, DensityMatrix, partial_trace
from qiskit.visualization import plot_bloch_multivector
import matplotlib.pyplot as plt
import numpy as np


def create_4qbit_circuit():
    """
    Creates the 4-qubit interferometric state-transfer circuit.
    q0, q1, q2 = message qubits |abc>
    q3 = ancilla (path) qubit
    """
    qc = QuantumCircuit(4, name="Quantum Network")
    qc.h(3)  # Split the path at Node A
    # --- Both paths are Identity ---
    qc.h(3)  # Recombine at Node B
    return qc


def create_message_circuit():
    """Creates an arbitrary 3-qubit message state |abc>."""
    msg = QuantumCircuit(3, name="Message |abc>")
    msg.h(0)
    msg.x(1)
    msg.ry(np.pi / 3, 2)
    return msg


def main():
    # --- Step 1: Get the circuits ---
    message_circuit = create_message_circuit()
    transport_circuit = create_4qbit_circuit()

    print("--- Verifying Hackathon Circuit ---")

    # --- Step 2: Compute Initial Statevector ---
    psi_message_in = Statevector.from_instruction(message_circuit)
    psi_ancilla_in = Statevector.from_label('0')

    # The full 4-qubit initial state is |abc> ⊗ |0>
    psi_in = psi_message_in.tensor(psi_ancilla_in)  # This is a 4-qubit Statevector

    # --- Step 3: Compute Final Statevector ---
    # Evolve the full 4-qubit state
    psi_out = psi_in.evolve(transport_circuit)  # This is also a 4-qubit Statevector

    # --- Step 4: Compare and Analyze ---
    fidelity = state_fidelity(psi_in, psi_out)

    print("\n--- Analysis ---")
    print(f"Fidelity between initial and final 4-qubit state: {fidelity:.4f}")

    if np.isclose(fidelity, 1.0):
        print("✅ SUCCESS: The final state is identical to the initial state.")
        print("This proves the circuit correctly transports the message |abc>")
        print("and resets the ancilla, satisfying A=B.")
    else:
        print("❌ FAILURE: The message state was altered.")

    # --- Step 5: Visualize the Message ---

    # Convert Statevectors to DensityMatrices to prepare for partial trace
    rho_in = DensityMatrix(psi_in)
    rho_out = DensityMatrix(psi_out)

    # Get the 3-qubit state of the message BEFORE
    msg_in_traced = partial_trace(rho_in, [0, 1, 2])

    # Get the 3-qubit state of the message AFTER
    msg_out_traced = partial_trace(rho_out, [0, 1, 2])

    # --- FIX: Plot separately ---
    # plot_bloch_multivector returns its own Figure object

    print("\nGenerating visualization...")

    # Plot 1: Initial State
    fig_in = plot_bloch_multivector(msg_in_traced, title="Initial Message State |abc>")
    fig_in.savefig("verification_plot_INITIAL.png")
    print("✓ Initial state plot saved as 'verification_plot_INITIAL.png'.")

    # Plot 2: Final State
    fig_out = plot_bloch_multivector(msg_out_traced, title="Final Message State |abc>")
    fig_out.savefig("verification_plot_FINAL.png")
    print("✓ Final state plot saved as 'verification_plot_FINAL.png'.")

    # Show both plots
    plt.show()


if __name__ == "__main__":
    main()

