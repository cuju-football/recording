# Recording

`cr.record` follows a batch and hands each finished episode of the environments you list to a function. Writing is up to that function, so a recording can go to a file, a queue or memory.

```python
import cuju.recording as cr

with cr.record(batch, environments=[0, 1], on_episode=keep) as recorder:
    batch.reset()
    for _ in range(steps):
        recorder.add('value', values)
        observation, reward, done, information = batch.step(actions)
```

| Argument | Meaning |
| --- | --- |
| `batch` | A `cuju.BatchEnvironment`. |
| `environments` | The indices to follow, or one index. Required. |
| `on_episode` | Called with a `Recording` for each finished episode. |
| `steps` | `True` by default, which stores the raw observation after every step and needs a batch made with `raw=True` or the representation `raw`. With `False` a recording holds the state, actions, rewards and done flags alone. |
| `provenance` | A dictionary kept in the header of every recording. |
| `teams` | The names of the left and right team, kept in the header. |

A recorder reads the state of an environment when each episode starts and the raw observation at every step. A GPU step waits for the device while it is recorded, so list the environments you need and no more.

## Episodes

An episode ends when the batch ends it. With `auto_reset=True` the recorder starts the next episode in the same call. The header holds `environment` and `episode` in `provenance`, where `episode` counts the episodes that the recorder handed over, so it names each file.

The `end` of a recording is 1 when the scenario ended the episode and 2 at the time limit. A recording of an episode that was cut off has the end 0. That happens when `close` runs, when the batch closes, or when a reset restarts the environment.

A recorder attached after `reset` starts at the state of that moment, and the state it keeps replays from there.

## Your own arrays

`recorder.add(name, values)` attaches an array for the observation that the policy sees now, before the next `batch.step`. A tensor with the first axis of `environment_count` is sliced to the recorded environments, and a tensor that has one row for each recorded environment is taken as it is. The values are copied at once, and a GPU tensor is copied without waiting for the device, so the policy can overwrite its buffers.

Each recording holds the array as `array/<name>` with `T + 1` rows. Rows where `add` was not called, and the row after the last step, are NaN for floating point and 0 for other types. A name keeps its shape and type, and a different one raises `RecordingError`.

## Steps that call no observer

A step that runs inside a CUDA graph or `torch.compile` does not call the observers of the batch. Pass its outputs to `recorder.capture` instead.

```python
recorder.capture({'reset': mask})
recorder.capture({'actions': actions, 'reward': reward, 'done': done})
```

The first line follows a reset, where `mask` is the mask that `reset` took or `None` for every environment. The second follows a step with the tensors that the step took and returned.

## Closing

`recorder.close()` hands the running episodes over as unfinished, removes the recorder from the batch and may be called more than once. The `with` block calls it. A batch that closes first does the same.
