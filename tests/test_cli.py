# Copyright 2026 The cuju Authors
# SPDX-License-Identifier: Apache-2.0
"""Checks the command line against the family contract."""

from __future__ import annotations

import io
import json
import re
import shlex
import zipfile

import numpy as np
import pytest

import cuju.recording as cr
from conftest import SHORT, TEAMS, play
from cuju.recording import __main__ as cli

PROSE = re.compile(r'[;()\[\]{}`"!?]|: ')


def run(capsys, *words):
    status = cli.main(list(words))
    out, err = capsys.readouterr()
    return status, out, err


@pytest.fixture(scope='module')
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp('cli')
    made, dump, _ = play(folder, SHORT)
    path = folder / 'match.cjr'
    made.write(path)
    _, _, episode = play(folder, TEAMS, 1, 1)
    episode_path = folder / 'episode.json'
    episode_path.write_text(json.dumps(episode))
    return {
        'folder': folder,
        'recording': path,
        'match': made,
        'dump': dump,
        'kaggle': episode_path,
    }


def test_show_prints_what_a_recording_holds(files, capsys):
    status, out, err = run(capsys, 'show', str(files['recording']))
    assert status == 0 and err == ''
    match = files['match']
    assert SHORT in out and f'steps      {match.steps}, terminated' in out
    assert '1 left, 0 right' in out and 'state      kept' in out and 'left_team' in out
    status, out, _ = run(capsys, 'show', str(files['recording']), '--json')
    answer = json.loads(out)
    assert status == 0 and next(iter(answer)) == 'schema' and answer['schema'] == 'recording.show/1'
    assert out.startswith('{\n  "schema"')
    assert answer['header']['scenario'] == SHORT and answer['header']['steps'] == match.steps
    assert answer['end'] == 'terminated' and answer['score'] == match.step['score'][-1].tolist()
    assert answer['state'] is True and answer['step']['ball'] == {
        'dtype': 'float32',
        'shape': [match.steps + 1, 3],
    }


def test_check_validates_and_replays(files, capsys):
    path = str(files['recording'])
    status, out, _ = run(capsys, 'check', path)
    assert status == 0 and 'valid steps' in out
    status, out, _ = run(capsys, 'check', path, '--replay')
    assert status == 0 and "equals the recording's" in out
    status, out, _ = run(capsys, 'check', path, '--replay', '--device', 'cpu', '--json')
    answer = json.loads(out)
    assert status == 0 and answer['schema'] == 'recording.check/1'
    assert answer['replayed'] is True and answer['difference'] is None


def test_check_exits_1_for_a_recording_that_does_not_reproduce(files, capsys):
    tampered = cr.read(files['recording'])
    tampered.actions[2:] = 5
    path = files['folder'] / 'tampered.cjr'
    tampered.write(path)
    status, out, _ = run(capsys, 'check', str(path))
    assert status == 0
    status, out, _ = run(capsys, 'check', str(path), '--replay')
    assert status == 1 and 'differs from the recording at step' in out
    status, out, _ = run(capsys, 'check', str(path), '--replay', '--json')
    answer = json.loads(out)
    assert status == 1 and 'differs from the recording' in answer['difference']


def test_a_file_that_is_no_recording_exits_1_with_one_error_line(files, capsys, tmp_path):
    bad = tmp_path / 'bad.cjr'
    bad.write_bytes(b'not a recording')
    for command in ('show', 'check'):
        status, out, err = run(capsys, command, str(bad))
        assert status == 1 and out == ''
        lines = [line for line in err.splitlines() if ': error: ' in line]
        assert len(lines) == 1 and lines[0].startswith(f'cuju recording {command}: error: ')
        status, out, _ = run(capsys, command, str(bad), '--json')
        answer = json.loads(out)
        assert status == 1 and answer['schema'] == 'error/1' and answer['exit'] == 1
        assert answer['error_id'] == 'recording.unreadable'
    status, _, err = run(capsys, 'show', str(tmp_path / 'missing.cjr'))
    assert status == 1 and 'no such file' in err


def test_check_refuses_members_that_the_format_does_not_name(files, capsys, tmp_path):
    path = tmp_path / 'extra.cjr'
    path.write_bytes(files['recording'].read_bytes())
    member = io.BytesIO()
    np.lib.format.write_array(member, np.zeros(2))
    with zipfile.ZipFile(path, 'a') as archive:
        archive.writestr('extra.npy', member.getvalue())
    assert cr.read(path).steps == files['match'].steps
    status, _, err = run(capsys, 'check', str(path))
    assert status == 1 and 'found extra' in err


def test_convert_writes_recordings_for_dumps_and_episodes(files, capsys, tmp_path):
    out_folder = tmp_path / 'recordings'
    status, out, err = run(
        capsys, 'convert', files['dump'], str(files['kaggle']), '-o', str(out_folder)
    )
    assert status == 0 and err == ''
    names = sorted(path.name for path in out_folder.iterdir())
    assert names == ['episode.cjr', files['dump'].rsplit('/', 1)[-1].replace('.dump', '.cjr')]
    dump_file = next(path for path in out_folder.iterdir() if path.name != 'episode.cjr')
    converted = cr.read(dump_file)
    assert converted.end == 1 and converted.state is not None
    converted.replay()
    assert cr.read(out_folder / 'episode.cjr').state is None
    status, out, err = run(capsys, 'convert', files['dump'], '-o', str(out_folder))
    assert status == 1 and 'pass --overwrite' in err
    status, out, _ = run(
        capsys, 'convert', files['dump'], '-o', str(out_folder), '--overwrite', '--json'
    )
    answer = json.loads(out)
    assert status == 0 and answer['schema'] == 'recording.convert/1' and answer['failed'] == []
    assert answer['converted'][0]['kind'] == 'grf-dump'
    assert answer['converted'][0]['steps'] == converted.steps


def test_convert_goes_on_after_a_file_that_fails(files, capsys, tmp_path):
    bad = tmp_path / 'bad.dump'
    bad.write_bytes(b'not a dump')
    missing = tmp_path / 'missing.dump'
    status, out, _ = run(
        capsys,
        'convert',
        str(bad),
        str(missing),
        str(files['kaggle']),
        '-o',
        str(tmp_path / 'out'),
        '--json',
    )
    answer = json.loads(out)
    assert status == 1
    assert [item['source'] for item in answer['failed']] == [str(bad), str(missing)]
    assert [item['kind'] for item in answer['converted']] == ['kaggle']
    assert (tmp_path / 'out' / 'episode.cjr').exists()


def test_a_bad_device_and_bad_arguments_are_usage_errors(files, capsys):
    status, out, err = run(capsys, 'check', str(files['recording']), '--replay', '--device', 'x')
    assert status == 2 and 'cuju recording check: error: ' in err
    for words in (
        [],
        ['no-such-command'],
        ['show'],
        ['show', 'a', 'b'],
        ['show', 'a', '--no-such-option'],
        ['convert', 'a'],
        ['check', 'a', '--device'],
    ):
        status, out, err = run(capsys, *words)
        assert status == 2 and out == '' and 'Traceback' not in err, words
        assert sum(': error: ' in line for line in err.splitlines()) == 1, words
    status, out, err = run(capsys, 'show', '--json', '--no-such-option')
    assert status == 2 and json.loads(out)['schema'] == 'error/1' and ': error: ' in err


def test_the_version_names_the_distribution(capsys):
    status, out, _ = run(capsys, '--version')
    assert status == 0 and out == f'cuju-recording {cr.__version__}\n'


def test_the_tree_follows_the_family_contract(monkeypatch):
    monkeypatch.setenv('COLUMNS', '80')
    root = cli.parser()
    commands = root._subparsers._group_actions[0].choices
    assert list(commands) == ['show', 'check', 'convert']
    helps = {
        choice.dest: choice.help for choice in root._subparsers._group_actions[0]._choices_actions
    }
    for name, parser in commands.items():
        assert (
            helps[name][:1].islower() and not helps[name].endswith('.') and len(helps[name]) <= 60
        )
        assert not PROSE.search(helps[name])
        assert parser.description.endswith('.') and not PROSE.search(parser.description)
        flags = {flag for action in parser._actions for flag in action.option_strings}
        assert {'-q', '--quiet', '-v', '--verbose', '--json'} <= flags
        for action in parser._actions:
            if action.help and not action.option_strings == ['-h', '--help']:
                assert not PROSE.search(action.help) and not action.help.endswith('.')
        examples = re.findall(r'^\s+(cuju .+)$', parser.epilog, re.MULTILINE)
        assert examples
        for example in examples:
            words = shlex.split(example)
            assert words[:3] == ['cuju', 'recording', name]
            root.parse_args(words[2:])
        assert max(map(len, parser.format_help().splitlines())) <= 80
