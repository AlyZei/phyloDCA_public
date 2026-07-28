import numpy as np

from utils.toolsForTreesAndMSAs import read_fasta2

FASTA_CONTENT = """\
>seqA
ACDEF
>seqB
ACDEG
"""


def test_read_fasta2(tmp_path):
    fasta_file = tmp_path / "toy.fasta"
    fasta_file.write_text(FASTA_CONTENT)

    msa, name_to_index, names = read_fasta2(str(fasta_file))

    assert names == ["seqA", "seqB"]
    assert name_to_index == {"seqA": 0, "seqB": 1}
    assert msa.shape == (2, 5)
    assert isinstance(msa, np.ndarray)
    # Sequences differ only at the last residue (F vs G).
    assert np.array_equal(msa[0][:4], msa[1][:4])
    assert msa[0][4] != msa[1][4]


def test_read_fasta2_skips_mismatched_length(tmp_path, capsys):
    fasta_file = tmp_path / "toy_mismatched.fasta"
    fasta_file.write_text(">seqA\nACDEF\n>seqB\nACDE\n")

    msa, name_to_index, names = read_fasta2(str(fasta_file))

    assert names == ["seqA"]
    assert msa.shape == (1, 5)
