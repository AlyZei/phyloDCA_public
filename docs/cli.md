# CLI

Installing the package registers a `phylodca` console script (`utils.cli:main`) that wraps the single-call helper functions in `utils.user_helper_functions`.

```bash
phylodca --help
```

## `phylodca asr`

Run phylogenetic ASR and save root posteriors.

```bash
phylodca asr \
  --msa data_betaLac/extant_msa/betaLac_collapsed.fasta \
  --tree data_betaLac/tree_phylogeny/betaLac_collapsed.nwk \
  --output-dir output_betaLac_asr/ \
  --device cuda \
  --batch-size 64
```

| Flag | Default | Description |
| --- | --- | --- |
| `--msa` | required | Cleaned MSA (FASTA). |
| `--tree` | required | Phylogenetic tree (Newick). |
| `--output-dir` | required | Where `<name>_posteriors.npy` is saved. |
| `--device` | `cuda` if available, else `cpu` | Compute device. |
| `--batch-size` | `64` | Sites processed per batch; lowered automatically on CUDA OOM. |

## `phylodca sample`

Sample and rank candidate ancestors from posteriors already computed by `phylodca asr`.

```bash
phylodca sample \
  --posteriors output_betaLac_asr/betaLac_collapsed_posteriors.npy \
  --output-fasta output_betaLac_candidates/betaLac_collapsed_top_candidates.fasta \
  --params data_betaLac/Parameters_conv_Matteo_pc_BetaLact.dat \
  --num-samples 1000 \
  --num-top 10 \
  --temperature 0.2
```

`--params` is optional: without it, sequences are sampled from the ASR posterior only. With it, MCMC reshuffling under the DCA model is also run, and both the ASR and reshuffled top candidates are ranked and saved.

## `phylodca run`

Runs `asr` followed by `sample` in one call — equivalent to the example notebook's workflow.

```bash
phylodca run \
  --msa data_betaLac/extant_msa/betaLac_collapsed.fasta \
  --tree data_betaLac/tree_phylogeny/betaLac_collapsed.nwk \
  --output-dir output_betaLac_asr/ \
  --params data_betaLac/Parameters_conv_Matteo_pc_BetaLact.dat
```

By default the candidates FASTA is written to `<output-dir>/<msa-name>_candidates.fasta`; pass `--output-fasta` to override.
