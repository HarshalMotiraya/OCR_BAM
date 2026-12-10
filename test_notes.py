import numpy as np
from dataset import ALPHABET_5X3, TARGETS_2, TARGETS_4
from bam_core import train_bam, recall_bam, hamming_distance


def test_p_and_r_exam():
    """
    Verifies Exam Question 3 (P vs R):
      - Weight matrix W shape (15, 2)
      - Forward & backward recall for clean 'P' (y_in = [-4, 26], Y = [-1, 1], E = -30)
      - Confusion cases: flipping bit 11 (index 10) -> [0, 1] ambiguous;
        flipping bits 11 & 15 (indices 10 & 14) -> [1, 1] misclassified as 'R'
    """
    X_P = ALPHABET_5X3["P"]
    X_R = ALPHABET_5X3["R"]
    W = train_bam([X_P, X_R], TARGETS_2)

    assert W.shape == (15, 2), f"Expected (15, 2), got {W.shape}"
    assert hamming_distance(X_P, X_R) == 2, "Hamming distance between P and R should be 2"

    # 1. Clean 'P' recall
    x_rec, y_rec, hist = recall_bam(X_P, W)
    assert hist[0]["y_in"] == [-4, 26], f"Expected y_in [-4, 26], got {hist[0]['y_in']}"
    assert np.array_equal(y_rec, np.array([-1, 1])), f"Expected [-1, 1], got {y_rec}"
    assert np.array_equal(x_rec, X_P), "Backward pass failed to reconstruct X_P"
    assert hist[-1]["energy"] == -30, f"Expected E = -30, got {hist[-1]['energy']}"

    # 2. Confusion Case 1: Flip bit 11 (0-based index 10) -> Ambiguous [0, 1]
    X_P_ambiguous = X_P.copy()
    X_P_ambiguous[10] = 1
    _, y_amb, hist_amb = recall_bam(X_P_ambiguous, W, max_iters=1)
    assert hist_amb[0]["y_in"] == [0, 26], f"Expected y_in [0, 26], got {hist_amb[0]['y_in']}"
    assert np.array_equal(y_amb, np.array([0, 1])), f"Expected ambiguous [0, 1], got {y_amb}"

    # 3. Confusion Case 2: Flip bits 11 & 15 (0-based indices 10 & 14) -> Misclassified as 'R' [1, 1]
    X_P_wrong = X_P.copy()
    X_P_wrong[10] = 1
    X_P_wrong[14] = 1
    x_wrong_rec, y_wrong, hist_wrong = recall_bam(X_P_wrong, W)
    assert hist_wrong[0]["y_in"] == [4, 26], f"Expected y_in [4, 26], got {hist_wrong[0]['y_in']}"
    assert np.array_equal(y_wrong, np.array([1, 1])), f"Expected [1, 1] ('R'), got {y_wrong}"
    assert np.array_equal(x_wrong_rec, X_R), "Expected convergence to X_R"

    print("[PASS] Exam Q.3 ('P' vs 'R') clean recall, energy (-30), and confusion cases verified!")


def test_a_and_c_notes():
    """
    Verifies Notebook Example ('A' vs 'C'):
      - Orthogonal targets <t_A, t_C> == 0
      - Hamming distance between A and C == 7
      - Forward pass for 'C' gives y_in = [14, 16] -> Y = [1, 1]
      - Backward pass reconstructs clean X_C
    """
    X_A = ALPHABET_5X3["A"]
    X_C = ALPHABET_5X3["C"]
    t_A, t_C = TARGETS_2

    assert int(np.dot(t_A, t_C)) == 0, "Targets t_A and t_C must be orthogonal"
    assert hamming_distance(X_A, X_C) == 7, "Hamming distance between A and C should be 7"

    W = train_bam([X_A, X_C], [t_A, t_C])

    x_rec, y_rec, hist = recall_bam(X_C, W)
    assert hist[0]["y_in"] == [14, 16], f"Expected y_in [14, 16], got {hist[0]['y_in']}"
    assert np.array_equal(y_rec, t_C), f"Expected {t_C}, got {y_rec}"
    assert np.array_equal(x_rec, X_C), "Backward pass failed to reconstruct X_C"

    # Also verify 'A' recalls cleanly even with 2 noisy bits flipped
    X_A_noisy = X_A.copy()
    X_A_noisy[0] *= -1
    X_A_noisy[1] *= -1
    x_a_rec, y_a_rec, _ = recall_bam(X_A_noisy, W)
    assert np.array_equal(y_a_rec, t_A), "Failed to denoise noisy 'A'"
    assert np.array_equal(x_a_rec, X_A), "Failed to reconstruct clean 'A'"

    print("[PASS] Notebook ('A' vs 'C') orthogonality, recall, and noise recovery verified!")


def test_x_and_o_notes():
    """Verifies Page 4 Notebook Practice ('X' vs 'O') clean recall and reconstruction."""
    X_X = ALPHABET_5X3["X"]
    X_O = ALPHABET_5X3["O"]
    W = train_bam([X_X, X_O], TARGETS_2)

    for ch, expected_y in zip(["X", "O"], TARGETS_2):
        x_rec, y_rec, _ = recall_bam(ALPHABET_5X3[ch], W)
        assert np.array_equal(y_rec, expected_y), f"Recall failed for {ch}"
        assert np.array_equal(x_rec, ALPHABET_5X3[ch]), f"Reconstruction failed for {ch}"

    print("[PASS] Notebook Page 4 ('X' vs 'O') clean recall and reconstruction verified!")


def test_four_letter_capacity():
    """
    Verifies storing 4 distinct letters ('C', 'I', 'L', 'X') with 4-bit orthogonal Walsh targets
    (chosen for large pairwise Hamming distances to avoid cross-talk).
    """
    letters = ["C", "I", "L", "X"]
    X_train = [ALPHABET_5X3[ch] for ch in letters]
    W = train_bam(X_train, TARGETS_4)

    for ch, expected_y in zip(letters, TARGETS_4):
        x_rec, y_rec, _ = recall_bam(ALPHABET_5X3[ch], W)
        assert np.array_equal(y_rec, expected_y), f"4-letter recall failed for {ch}"
        assert np.array_equal(x_rec, ALPHABET_5X3[ch]), f"4-letter reconstruction failed for {ch}"

    print("[PASS] 4-letter Walsh/Hadamard capacity test ('C', 'I', 'L', 'X') verified!")


if __name__ == "__main__":
    test_p_and_r_exam()
    test_a_and_c_notes()
    test_x_and_o_notes()
    test_four_letter_capacity()
    print("\nAll verification tests passed successfully!")