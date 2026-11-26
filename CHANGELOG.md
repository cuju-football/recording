# Changelog

## [0.1.0] Unreleased

Cuju recording keeps one match of cuju-engine 0.4 as one file that replays bit for bit.

### Added

- Write and read a recording as a `.cjr` file that is an `.npz` archive of the engine state, the actions, the rewards, the raw observation after every step and arrays of your own. `numpy.load` reads it without cuju.
- Follow a batch with `cr.record`, attach arrays with `add`, and take steps that call no observer with `capture`.
- Replay a recording in the engine with `replay`, which checks the stored steps bit for bit, and fill the step fields with `with_steps`.
- Convert GRF dumps by an exact replay with `from_grf_dump`, which reads a dump without running its code, and Kaggle episodes with `from_kaggle`.
- Show, check and convert recordings with `cuju recording`.
