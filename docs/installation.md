# Installation

!!! warning "Python version"
    Requires Python **3.10, 3.11, or 3.12**. Python 3.13 is not supported yet: `ete3` (unmaintained since 2019, used for tree handling) imports the standard-library `cgi` module, which was removed in 3.13.

## From PyPI

```bash
pip install phylodca
```

## From GitHub (latest `main`)

```bash
pip install git+https://github.com/AlyZei/phyloDCA_public.git
```

## From a local clone (editable, for development)

```bash
git clone https://github.com/AlyZei/phyloDCA_public.git
cd phyloDCA_public
pip install -e .
```

The package is distributed as `phylodca`, but the code you import is still `utils` (e.g. `from utils.user_helper_functions import run_asr_pipeline`) — this matches every existing notebook and script in the repository, so no import needs to change after installing from pip.

## Optional extras

```bash
pip install "phylodca[docs]"        # build this documentation site locally
pip install "phylodca[dev]"         # build/upload tooling (build, twine, pytest)
pip install "phylodca[legacy-jax]"  # only if you need utils.allThingsFelsenstein directly
```

`legacy-jax` is not installed by default: `utils.allThingsFelsenstein` is exploratory code superseded by the optimized PyTorch ASR implementation in `utils.asr_torch_perfect`, and the rest of the package imports cleanly without `jax`.

## External, non-pip prerequisites

Some workflow steps shell out to external bioinformatics tools that pip cannot install:

- **FastTree** — required by `utils.alignmentAndTreeSetUp.cleanAlignmentAndTree` to build phylogenies.
- **CD-HIT** — required by `utils.alignment_cleaning_cdhit` for redundancy filtering.

Install these separately (e.g. via conda: `conda install -c bioconda fasttree cd-hit`) if you need those steps; the ASR and sampling steps (`phylodca asr`, `phylodca sample`, `phylodca run`) do not need them.
