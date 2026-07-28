"""
Command-line interface for the phyloDCA ancestral sequence reconstruction pipeline.

Thin wrapper around `utils.user_helper_functions`, exposed as the `phylodca`
console script (see `[project.scripts]` in pyproject.toml).
"""

import argparse

import numpy as np


def _cmd_asr(args):
    from utils.user_helper_functions import run_asr_pipeline

    _, seq_name = run_asr_pipeline(
        msa_file=args.msa,
        tree_file=args.tree,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
    )
    print(f"Posteriors for '{seq_name}' saved under {args.output_dir}")


def _load_fields_couplings(params_path):
    if params_path is None:
        return None, None
    from utils.PottsEnergies import read_potts_parameters_proteins

    return read_potts_parameters_proteins(params_path)


def _cmd_sample(args):
    from utils.user_helper_functions import sample_and_rank_sequences, save_candidates_to_fasta

    posteriors = np.load(args.posteriors)
    fields, couplings = _load_fields_couplings(args.params)

    candidates, msa_reshuffled, msa_original = sample_and_rank_sequences(
        posteriors,
        num_samples=args.num_samples,
        num_top=args.num_top,
        fields=fields,
        couplings=couplings,
        temperature=args.temperature,
    )
    save_candidates_to_fasta(candidates, posteriors, msa_original, msa_reshuffled, args.output_fasta)


def _cmd_run(args):
    from utils.user_helper_functions import (
        run_asr_pipeline,
        sample_and_rank_sequences,
        save_candidates_to_fasta,
    )

    posteriors, seq_name = run_asr_pipeline(
        msa_file=args.msa,
        tree_file=args.tree,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
    )
    fields, couplings = _load_fields_couplings(args.params)

    candidates, msa_reshuffled, msa_original = sample_and_rank_sequences(
        posteriors,
        num_samples=args.num_samples,
        num_top=args.num_top,
        fields=fields,
        couplings=couplings,
        temperature=args.temperature,
    )

    output_fasta = args.output_fasta or f"{args.output_dir.rstrip('/')}/{seq_name}_candidates.fasta"
    save_candidates_to_fasta(candidates, posteriors, msa_original, msa_reshuffled, output_fasta)


def _add_sampling_args(subparser):
    subparser.add_argument("--params", default=None, help="DCA/Potts parameters file; enables MCMC reshuffling.")
    subparser.add_argument("--num-samples", type=int, default=1000, help="Sequences sampled from the posterior (default: 1000).")
    subparser.add_argument("--num-top", type=int, default=10, help="Top candidates kept per source (default: 10).")
    subparser.add_argument("--temperature", type=float, default=0.2, help="MCMC reshuffling temperature (default: 0.2).")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="phylodca",
        description="Coevolution-aware ancestral sequence reconstruction (phylogenetic ASR + DCA).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    asr = subparsers.add_parser("asr", help="Run phylogenetic ASR and save root posteriors.")
    asr.add_argument("--msa", required=True, help="Path to the cleaned MSA (FASTA).")
    asr.add_argument("--tree", required=True, help="Path to the phylogenetic tree (Newick).")
    asr.add_argument("--output-dir", required=True, help="Directory to save posteriors (*_posteriors.npy).")
    asr.add_argument("--device", default=None, choices=["cpu", "cuda"], help="Compute device (default: cuda if available).")
    asr.add_argument("--batch-size", type=int, default=64, help="Sites processed per batch (default: 64).")
    asr.set_defaults(func=_cmd_asr)

    sample = subparsers.add_parser("sample", help="Sample and rank candidate ancestors from saved posteriors.")
    sample.add_argument("--posteriors", required=True, help="Path to a *_posteriors.npy file from `phylodca asr`.")
    sample.add_argument("--output-fasta", required=True, help="Output FASTA path for the ranked candidates.")
    _add_sampling_args(sample)
    sample.set_defaults(func=_cmd_sample)

    run = subparsers.add_parser("run", help="Run the full ASR + sampling pipeline end-to-end.")
    run.add_argument("--msa", required=True, help="Path to the cleaned MSA (FASTA).")
    run.add_argument("--tree", required=True, help="Path to the phylogenetic tree (Newick).")
    run.add_argument("--output-dir", required=True, help="Directory to save posteriors and (by default) the candidates FASTA.")
    run.add_argument("--output-fasta", default=None, help="Defaults to '<output-dir>/<msa-name>_candidates.fasta'.")
    run.add_argument("--device", default=None, choices=["cpu", "cuda"], help="Compute device (default: cuda if available).")
    run.add_argument("--batch-size", type=int, default=64, help="Sites processed per batch (default: 64).")
    _add_sampling_args(run)
    run.set_defaults(func=_cmd_run)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
