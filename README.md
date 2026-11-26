# cuju-recording

Cuju recording keeps one match of [cuju](https://github.com/cuju-football/engine), the batched reimplementation of Google Research Football, as one file. The file holds the engine state at the start, the action of every agent at every step and the rewards, so the engine plays the match again bit for bit. It can also hold GRF's raw observation after every step and arrays of your own, such as the values of a policy, and `numpy.load` reads it without cuju installed.

Install it with `pip install cuju-recording`, which brings in cuju-engine 0.4 and numpy.

```python
import cuju
import cuju.recording as cr

batch = cuju.BatchEnvironment('5_vs_5', environment_count=64, left_agents=4, raw=True)


def keep(match):
    match.write(f'matches/{match.provenance["episode"]}.cjr')


with cr.record(batch, environments=[0, 1], on_episode=keep) as recorder:
    batch.reset()
    for _ in range(3000):
        batch.step(policy(batch))

match = cr.read('matches/0.cjr')
match.step['ball']
match.replay()
```

The [format](docs/format.md) lists the members of the file. [Recording](docs/recording.md) covers following a batch, and [Reading](docs/reading.md) covers reading, replaying, converting GRF dumps and Kaggle episodes, and the command `cuju recording`.

Cuju recording is distributed under the [Apache License 2.0](LICENSE).
