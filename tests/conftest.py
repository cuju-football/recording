# Copyright 2026 The cuju Authors
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures of the suite."""

from __future__ import annotations

import pathlib

import pytest
import torch

import cuju
import cuju.dumps
from cuju import _kaggle
from cuju._batch import unwrap

# The engine owns the package `cuju`, so a checkout joins its path to import `cuju.recording`
# from the sources, as an installation puts both into one folder.
_SOURCES = str(pathlib.Path(__file__).resolve().parents[1] / 'src' / 'cuju')
if _SOURCES not in cuju.__path__:
    cuju.__path__.insert(0, _SOURCES)

import cuju.recording as cr  # noqa: E402

SHORT = 'academy_empty_goal_close'
TEAMS = 'academy_3_vs_1_with_keeper'
SCENARIO_FILE = """from . import *


def build_scenario(builder):
    builder.config().game_duration = 10
    builder.config().end_episode_on_score = False
    builder.config().end_episode_on_out_of_play = False
    builder.config().end_episode_on_possession_change = False
    builder.SetBallPosition(0.0, 0.0)
    builder.SetTeam(Team.e_Left)
    builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
    builder.AddPlayer(0.0, 0.0, e_PlayerRole_CF)
    builder.SetTeam(Team.e_Right)
    builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
    builder.AddPlayer(-0.2, 0.0, e_PlayerRole_CB)
"""


@pytest.fixture(autouse=True, scope='session')
def isolated_machine(tmp_path_factory):
    """Gives the session a machine config that is missing and a cache folder of its own."""
    folder = tmp_path_factory.mktemp('machine')
    patch = pytest.MonkeyPatch()
    patch.setenv('CUJU_CONFIG', str(folder / 'engine.toml'))
    patch.setenv('XDG_CACHE_HOME', str(folder / 'cache'))
    patch.setenv('LOCALAPPDATA', str(folder / 'cache'))
    yield
    patch.undo()


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('no CUDA device')
    return request.param


@pytest.fixture(scope='session')
def scenario_file(tmp_path_factory):
    """A scenario of 10 steps that only its time limit ends."""
    path = tmp_path_factory.mktemp('scenario') / 'ten_steps.py'
    path.write_text(SCENARIO_FILE)
    return str(path)


def make_batch(device='cpu', scenario=SHORT, environments=3, **options):
    options.setdefault('raw', True)
    return cuju.BatchEnvironment(
        scenario, environment_count=environments, device=device, seed=3, **options
    )


def actions_for(generator, batch):
    return torch.randint(0, 19, (batch.environment_count, batch.agents), generator=generator).int()


def record_episodes(batch, environments, count, **options):
    """Plays `count` steps with seeded random actions, returns the recordings and the recorder."""
    found = []
    generator = torch.Generator().manual_seed(11)
    with cr.record(batch, environments, found.append, **options) as recorder:
        batch.reset()
        for _ in range(count):
            batch.step(actions_for(generator, batch))
    return found, recorder


def same_steps(first, second):
    assert first.keys() == second.keys()
    for name in first:
        assert first[name].dtype == second[name].dtype, name
        assert first[name].tobytes() == second[name].tobytes(), name


def play(tmp_path, scenario=SHORT, left=1, right=0, kaggle=False):
    """Plays one episode, and returns its recording, its dump and optionally a Kaggle episode."""
    batch = make_batch(scenario=scenario, environments=1, left_agents=left, right_agents=right)
    writer = cuju.dumps.DumpWriter(batch, str(tmp_path))
    found = []
    generator = torch.Generator().manual_seed(3)
    steps = []
    with cr.record(batch, [0], found.append):
        batch.reset()
        steps.append(_entries(batch, None))
        while not any('episode_done' in path for path in writer.paths):
            actions = actions_for(generator, batch)
            batch.step(actions)
            writer.record(actions)
            steps.append(_entries(batch, actions[0].tolist()))
    # The step that ends the episode shows the next episode, so the last entry is the final state.
    batch.close()
    path = next(path for path in writer.paths if 'episode_done' in path)
    episode = {
        'configuration': {'scenario_name': scenario},
        'info': {'TeamNames': ['red', 'blue']},
        'steps': steps[:-1],
    }
    return found[0], path, episode


def _entries(batch, actions):
    inner = unwrap(batch)
    left, right = int(inner.left_agents[0]), int(inner.right_agents[0])
    entries = []
    for agents in (range(left), range(left, left + right)):
        own = None if actions is None else [actions[agent] for agent in agents]
        entries.append(
            {
                'action': own,
                'status': 'ACTIVE',
                'observation': {
                    'players_raw': [_kaggle.players_raw(inner, 0, agent)[0] for agent in agents]
                },
            }
        )
    return entries
