# Reading

## Read and write

```python
import cuju.recording as cr

match = cr.read('match.cjr')  # a path, an open binary file or bytes
match.actions, match.rewards, match.done, match.end
match.step['ball']  # numpy arrays, one row for each step and the start
match.array['value']
match.state, match.provenance, match.header

data = match.write()  # bytes
match.write('copy.cjr')  # a path, whose folders are made
match.write(open_file)  # an open binary file
```

`read` and `write` need only numpy. A file that fails to read raises `RecordingError`, which is a `ValueError` and names the cause. A missing path raises `FileNotFoundError`.

Without cuju the file is an `.npz`.

```python
import json
import numpy as np

data = np.load('match.cjr')
header = json.loads(data['header.json'])
ball = data['step/ball']
```

## Build a recording

Code that plays matches its own way builds a `Recording` from arrays.

```python
match = cr.Recording(
    scenario='5_vs_5',
    left_agents=4,
    actions=actions,  # [T, agents], -1 where unknown
    rewards=rewards,  # [T, agents], zeros without it
    end=1,  # done is derived, or pass done
    state=state,  # bytes of the engine state, optional
    step={'ball': ball},  # [T + 1, ...], optional
    array={'value': value},  # [T + 1, ...], optional
    provenance={'run': 'a'},
)
```

The constructor checks every shape and raises `RecordingError` for one that does not fit. `right_agents`, `action_set`, `difficulty`, `players`, `teams`, `reward_terms` and `engine` complete the header.

## Replay

`match.replay(representation='simple115v2', device='cpu')` plays the state and the actions in a one-environment engine batch and returns the observations as numpy arrays, `[T + 1, agents, ...]` for the vector and image representations and a dictionary of such arrays for `raw`. Where the recording holds step fields it compares every row with the replay bit for bit and raises `RecordingError` at the first difference, naming the step and the field. It also raises when the replay ends the episode at another step than the recording does.

A replay needs the state and the action of every step. A scenario that is a file rather than a shipped name replays with `scenario='path.py'`, because the header keeps the name alone. Both backends give the same bits, so a recording made on a GPU replays on a CPU.

`match.with_steps(device='cpu')` returns a copy whose `step` comes from the replay. It turns a recording made with `steps=False` into one that holds the raw observation.

## Convert

`cr.from_grf_dump(path, device='cpu')` converts a dump that GRF or cuju wrote. The reader runs no code of the file. It names the few classes that a dump holds and refuses any other, nesting deeper than 32 levels, and a file that makes more values than its size allows. The converter then plays the dump's actions again from its configuration in the engine, compares the observation of every step with the dump, and returns the recording only when every step is equal. A dump that differs, that does not start at its kick off, that has players other than agents or that uses another number of physics steps than 10 raises `RecordingError` with the reason.

`cr.from_kaggle(path)` converts an episode of the GRF competition from Kaggle. The episode holds no engine state, so the recording holds the steps, the actions and the end but no state, and the rewards are zero.

## Command line

`cuju recording` follows the family contract. With `--json` each command prints one object whose first key is `schema`. Exit status 0 is success, 1 a negative result such as a file that does not read or a replay that differs, 2 a usage error and 3 an environment that cannot run the command.

| Command | Meaning |
| --- | --- |
| `cuju recording show FILE [--json]` | The header, the number of steps, the score at the end and the names of the step fields and arrays. |
| `cuju recording check FILE [--replay] [--device D] [--json]` | Validates every member. With `--replay` it also plays the file in the installed engine and exits 1 when it does not reproduce. |
| `cuju recording convert PATH... -o DIR [--device D] [--overwrite] [--json]` | Converts GRF dumps and Kaggle episodes to files of the folder DIR. A path that fails is reported and the others go on. |
