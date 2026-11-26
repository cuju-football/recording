# Contributing to Cuju recording

This guide adds the notes of this repository to the [contributing guide of the organization](https://github.com/cuju-football/.github/blob/main/CONTRIBUTING.md), which holds the rules for commits, documentation and Python that every Cuju repository shares. Report bugs in the [issue tracker](https://github.com/cuju-football/recording/issues).

The package `cuju.recording` lives inside the namespace `cuju`, which cuju-engine owns, so the repository has no `cuju/__init__.py` and the wheel adds only the folder `cuju/recording`. The engine and PyTorch load only when a recorder, a replay or a converter runs, so `read` and `write` keep needing numpy alone.

Install cuju-engine 0.4 and run the suite with `python -m pytest`. The suite adds `src/cuju` to the path of the package `cuju`, so a checkout runs without an installation. Tests use batches of at most four environments and short scenarios such as `academy_empty_goal_close`. Cases for the GPU skip when no CUDA device is present.

A change to the members or the header of the file changes `docs/format.md` and the CHANGELOG, and a change that older readers cannot read raises `version` in `src/cuju/recording/_files.py`.
