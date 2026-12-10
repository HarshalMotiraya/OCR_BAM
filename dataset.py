import numpy as np

# 5x3 Bipolar Character Dataset (+1 = Shaded Pixel, -1 = Blank Pixel)
# Matches the exact templates from your notes & exam (A, C, O, P, R, X)
ALPHABET_5X3 = {
    "A": np.array([-1,  1, -1,  1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1], dtype=int),
    "B": np.array([ 1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1,  1,  1,  1, -1], dtype=int),
    "C": np.array([-1,  1,  1,  1, -1, -1,  1, -1, -1,  1, -1, -1, -1,  1,  1], dtype=int),
    "D": np.array([ 1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1,  1,  1,  1, -1], dtype=int),
    "E": np.array([ 1,  1,  1,  1, -1, -1,  1,  1, -1,  1, -1, -1,  1,  1,  1], dtype=int),
    "F": np.array([ 1,  1,  1,  1, -1, -1,  1,  1, -1,  1, -1, -1,  1, -1, -1], dtype=int),
    "G": np.array([-1,  1,  1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1,  1,  1], dtype=int),
    "H": np.array([ 1, -1,  1,  1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1], dtype=int),
    "I": np.array([ 1,  1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1,  1,  1], dtype=int),
    "J": np.array([ 1,  1,  1, -1, -1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1], dtype=int),
    "K": np.array([ 1, -1,  1,  1, -1,  1,  1,  1, -1,  1, -1,  1,  1, -1,  1], dtype=int),
    "L": np.array([ 1, -1, -1,  1, -1, -1,  1, -1, -1,  1, -1, -1,  1,  1,  1], dtype=int),
    "M": np.array([ 1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1, -1,  1], dtype=int),
    "N": np.array([ 1, -1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1,  1, -1,  1], dtype=int),
    "O": np.array([-1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1, -1], dtype=int),
    "P": np.array([ 1,  1,  1,  1, -1,  1,  1,  1,  1,  1, -1, -1,  1, -1, -1], dtype=int),
    "Q": np.array([-1,  1, -1,  1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1], dtype=int),
    "R": np.array([ 1,  1,  1,  1, -1,  1,  1,  1,  1,  1,  1, -1,  1, -1,  1], dtype=int),
    "S": np.array([-1,  1,  1,  1, -1, -1, -1,  1, -1, -1, -1,  1,  1,  1, -1], dtype=int),
    "T": np.array([ 1,  1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1, -1,  1, -1], dtype=int),
    "U": np.array([ 1, -1,  1,  1, -1,  1,  1, -1,  1,  1, -1,  1,  1,  1,  1], dtype=int),
    "V": np.array([ 1, -1,  1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1, -1], dtype=int),
    "W": np.array([ 1, -1,  1,  1, -1,  1,  1, -1,  1,  1,  1,  1,  1, -1,  1], dtype=int),
    "X": np.array([ 1, -1,  1,  1, -1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  1], dtype=int),
    "Y": np.array([ 1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1], dtype=int),
    "Z": np.array([ 1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1,  1,  1,  1], dtype=int),
}

# Orthogonal 2-bit target codes for 2-letter BAM experiments (<Y1, Y2> = 0)
TARGETS_2 = [
    np.array([-1, 1], dtype=int),
    np.array([ 1, 1], dtype=int),
]

# Orthogonal 4-bit Walsh/Hadamard target codes for 4-letter BAM experiments
TARGETS_4 = [
    np.array([ 1,  1,  1,  1], dtype=int),
    np.array([ 1, -1,  1, -1], dtype=int),
    np.array([ 1,  1, -1, -1], dtype=int),
    np.array([ 1, -1, -1,  1], dtype=int),
]


def vector_to_grid_str(vec, on_char="#", off_char="."):
    """Formats a 1x15 bipolar vector into a readable 5x3 text grid."""
    grid = vec.reshape(5, 3)
    return "\n".join(
        "".join(on_char if val == 1 else off_char for val in row)
        for row in grid
    )


if __name__ == "__main__":
    # Quick sanity check
    print("Total characters loaded:", len(ALPHABET_5X3))
    print("\nSample 'P':")
    print(vector_to_grid_str(ALPHABET_5X3["P"]))