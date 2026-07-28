from utils.toolsForTreesAndMSAs import amino_acid_seq_to_int, int_to_amino_acid_seq

STANDARD_RESIDUES = "-ACDEFGHIKLMNPQRSTVWY"


def test_amino_acid_roundtrip():
    encoded = amino_acid_seq_to_int(STANDARD_RESIDUES)
    decoded = int_to_amino_acid_seq(encoded)
    assert decoded == STANDARD_RESIDUES


def test_amino_acid_seq_to_int_values():
    assert amino_acid_seq_to_int("A") == [1]
    assert amino_acid_seq_to_int("-") == [0]
