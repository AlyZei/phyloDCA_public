# phyloDCA

Coevolution-aware ancestral sequence reconstruction: phylogenetic ancestral state reconstruction (ASR) combined with Direct Coupling Analysis (DCA).

Companion code for *"Towards coevolution-aware ancestral sequence reconstruction"*.

## Why

Most ASR methods assume sites evolve independently, ignoring the epistatic constraints that shape protein structure and function. phyloDCA combines standard phylogenetic ASR with a DCA model learned from extant sequences, so ancestral candidates stay phylogenetically consistent while respecting residue-residue coevolutionary constraints.

## Where to go next

- [Installation](installation.md) — install the package and its data/tooling prerequisites.
- [CLI](cli.md) — run the pipeline from the command line.
- [API Reference](reference.md) — full function-level reference for the `utils` package.

For the bundled, runnable example (β-lactamase dataset) and the full workflow notebook, see the [repository README](https://github.com/AlyZei/phyloDCA_public#readme).
