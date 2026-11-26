# Format

A recording is one match episode of one environment, in one file with the extension `.cjr`. The file is a zip archive in numpy's `.npz` layout, deflate compressed, so `numpy.load('match.cjr')` reads it.

## Members

In the shapes, `T` is the number of steps and `A` the number of agents, the left agents first.

| Member | Type | Contents |
| --- | --- | --- |
| `header.json` | JSON | The header. |
| `state.npy` | `uint8 [bytes]` | The engine state before the first step, in GRF's state format. Absent when the source holds none. |
| `actions.npy` | `int16 [T, A]` | The action of each agent at each step, and -1 where it is unknown. |
| `rewards.npy` | `float32 [T, A]` | The reward of each step. |
| `done.npy` | `bool [T]` | True at the step that ends the episode. |
| `end.npy` | `uint8 []` | 0 for an episode still running, 1 for one the scenario ended and 2 for the time limit. |
| `step/<field>.npy` | as GRF's raw observation | The match before the first step and after each step, `T + 1` rows. Optional. |
| `array/<name>.npy` | any numeric type, `[T + 1, ...]` | An array of the caller's, row `t` for the observation before step `t`. Optional. |

A recording writes the same bytes each time.

## Header

| Key | Contents |
| --- | --- |
| `format`, `version` | `cuju-recording` and the major version, 1. |
| `scenario` | The scenario name, such as `5_vs_5`. |
| `left_agents`, `right_agents` | The agents of each team. |
| `action_set` | `default`, `v2` or `full`. |
| `reward_terms` | `scoring` or `scoring,checkpoints`. |
| `difficulty` | The left and right difficulty that played, or null. |
| `steps` | `T`. |
| `players` | The players of each team, as `left` and `right`, or null. |
| `engine` | The version of cuju-engine that wrote the file, or null. |
| `provenance` | An object that the caller fills. A recorder adds `environment` and `episode`. |
| `teams` | The names of the two teams. Present only when given. |

## Step fields

The fields are GRF's raw observation keys, in the left team's view of the pitch.

- `ball`, `ball_direction`, `ball_rotation`, `ball_owned_team` and `ball_owned_player`.
- `left_team`, `left_team_direction`, `left_team_tired_factor`, `left_team_yellow_card`, `left_team_active` and `left_team_roles`, and the same six for `right_team`.
- `score`, `steps_left` and `game_mode`.
- `active`, `designated` and `sticky_actions` for each agent, as that agent saw them.

Values keep the types of the engine, `float32` for positions and `int32` for counts. A batch of right agents alone sees the pitch from the right end, so its fields turn back to the left team's view.

## Rows

Row 0 of a step field or an array belongs to the state before the first step, and row `t` to the state after step `t`. The action in row `t` of `actions` is played at row `t`, so the policy sees row `t` and the engine answers with row `t + 1`. The row after the last step of an array holds no value that a policy saw, so it is NaN for floating point and 0 for other types.

## Exactness

The state and the actions replay the match bit for bit in the engine. The step fields and the rewards can be derived from them and are kept for readers without the engine.

## Versions

The header holds the major version. A reader that finds a newer major version than its own refuses the file and names both versions.
