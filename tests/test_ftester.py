"""Tests for pint_pal.ftester.

Most tests build the F-test results dictionary by hand, so they check the table and the decisions directly and need
no fitting. The tests at the end run the real F-tests on small simulated pulsars.
"""
import contextlib
import copy
import io
import sys
import types

import astropy.units as u
import numpy as np
import pytest
from pint.models import get_model
from pint.utils import FTest

import pint_pal.ftester as ft


# ---------------------------------------------------------------------------------------------------------------------
# Hand-made F-test results
# ---------------------------------------------------------------------------------------------------------------------

# The initial model in the hand-made results: chi2 = 1000 with 900 degrees of freedom
INITIAL = {'ft': None, 'chi2_test': 1000.0, 'dof_test': 900}

# A config with no F-test history
NO_HISTORY = types.SimpleNamespace(config={})

# A binary model using FB0-FB2, for the FB tests (only its parameters are used)
FB_MODEL = get_model(io.StringIO("""
PSR      FBTEST
RAJ      1:00:00
DECJ     1:00:00
F0       100
PEPOCH   55000
DM       10
BINARY   ELL1
A1       1
TASC     55000
EPS1     0
EPS2     0
FB0      1e-5
FB1      1e-20
FB2      1e-30
"""))


def entry(chi2, dof, ftest=None):
    """
    One test's entry in the F-test results dictionary. Unless given, the F-test value is computed against the initial
    model, as run_Ftests() does: a test with fewer degrees of freedom adds parameters, one with more removes them.
    """
    if ftest is None:
        if dof < INITIAL['dof_test']:
            ftest = FTest(INITIAL['chi2_test'], INITIAL['dof_test'], chi2, dof)
        else:
            ftest = FTest(chi2, dof, INITIAL['chi2_test'], INITIAL['dof_test'])
    return {'ft': ftest, 'chi2_test': chi2, 'dof_test': dof}


def results(add=None, remove=None, fb=None, f2=None):
    """Hand-made results laid out as run_Ftests() returns them; add and remove are the 'Add' and 'Remove' sections."""
    Ftest_dict = {'initial': INITIAL, 'Add': add or {}, 'Remove': remove or {}}
    if fb is not None:
        Ftest_dict['FB'] = fb
    if f2 is not None:
        Ftest_dict['F'] = {'F2': f2}
    return Ftest_dict


def recommend(tc=NO_HISTORY, **sections):
    """Run summarize_Ftest() on hand-made results; return the (added, removed) parameters it recommends."""
    with contextlib.redirect_stdout(io.StringIO()):
        add_statement, remove_statement = ft.summarize_Ftest(results(**sections), types.SimpleNamespace(model=FB_MODEL),
                                                             tc)
    added = add_statement.split(": ")[1].split() if ": " in add_statement else []
    removed = remove_statement.split(": ")[1].split() if ": " in remove_statement else []
    return added, removed


def table_lines(Ftest_dict, model=FB_MODEL):
    """The printed table (without the YAML block and recommendations) as a list of lines."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ft.print_Ftest_table(Ftest_dict, types.SimpleNamespace(model=model))
    return out.getvalue().splitlines()


def labels(lines):
    """The test labels of the table rows, in order."""
    return [line[:42].strip() for line in lines if line.startswith(" ") and line[:42].strip()]


# ---------------------------------------------------------------------------------------------------------------------
# Table rows
# ---------------------------------------------------------------------------------------------------------------------

def test_report_ptest_zero_is_significant():
    # A probability so small that it rounds to exactly 0 is the most significant result, not a failure
    assert ft.report_ptest("PBDOT", entry(900.0, 899, ftest=0.0)).endswith("0 ***")
    assert ft.report_ptest("PBDOT", entry(900.0, 899, ftest=np.nan)).endswith("xxx")


def test_report_ptest_failed_fit():
    assert ft.report_ptest("FB3, FB4", None).split()[-3:] == ['nan', 'nan', 'nan']


def test_report_ptest_thresholds():
    # Each row is marked against the threshold that applies to it
    between = entry(1000.0, 900, ftest=0.05)  # between alpha_add (0.0027) and alpha_remove (0.1336)
    assert not ft.report_ptest("PBDOT", between, adding=True).endswith("***")  # not worth adding
    assert ft.report_ptest("PBDOT", between, adding=False).endswith("***")  # worth keeping
    # The thresholds themselves count, as in the recommendations
    assert ft.report_ptest("PBDOT", entry(1000.0, 900, ftest=ft.ALPHA_ADD), adding=True).endswith("***")
    assert ft.report_ptest("PBDOT", entry(1000.0, 900, ftest=ft.ALPHA_REMOVE), adding=False).endswith("***")


# ---------------------------------------------------------------------------------------------------------------------
# Table layout: every addition, then every removal
# ---------------------------------------------------------------------------------------------------------------------

def test_table_additions_then_removals():
    # The model has FB0-FB2; tests are filed as run_Ftests() files them
    Ftest_dict = results(add={'Binary': {'PBDOT': entry(999.0, 899)}, 'FD': {'FD3': entry(990.0, 899)}},
                         remove={'PX': entry(1012.0, 901), 'FD': {'FD2': entry(1000.5, 901)}},
                         f2=entry(999.5, 899),
                         fb={'FB3': entry(999.0, 899), 'FB4': entry(998.0, 898), 'FB1+': entry(1200.0, 902),
                             'FB2+': entry(1100.0, 901)})
    lines = table_lines(Ftest_dict)
    assert lines[0] == "F-test results"
    adding = lines.index("Adding parameters (*** = worth adding):")
    removing = lines.index("Removing parameters (*** = worth keeping):")
    assert labels(lines[adding:removing]) == ['PBDOT', 'FD3', 'F2', 'FB3', 'FB3, FB4']
    assert labels(lines[removing:]) == ['PX', 'FD2', 'FB2', 'FB2, FB1']
    assert lines[adding + 2].endswith("***")  # FD3, against alpha_add
    assert lines[removing + 1].endswith("***")  # PX, against alpha_remove: worth keeping


def test_table_without_removals():
    lines = table_lines(results(add={'Binary': {'PBDOT': entry(999.0, 899)}}))
    assert "Adding parameters (*** = worth adding):" in lines
    assert "Removing parameters (*** = worth keeping):" not in lines


def test_table_f2_already_in_model():
    # If the model has F2, the F2 test removes it, so it is listed with the removals
    model_with_f2 = get_model(io.StringIO("PSR F2TEST\nRAJ 1:00:00\nDECJ 1:00:00\nF0 100\nF1 -1e-15\nF2 1e-28\n"
                                          "PEPOCH 55000\nDM 10\n"))
    lines = table_lines(results(f2=entry(1001.0, 901)), model=model_with_f2)
    assert "Adding parameters (*** = worth adding):" not in lines
    removing = lines.index("Removing parameters (*** = worth keeping):")
    assert labels(lines[removing:]) == ['F2']


def row(lines, label):
    """The table row for one test, split into its label and its columns."""
    for line in lines:
        if line[:42].strip() == label:
            return line[42:].split()
    raise AssertionError(f"no row {label!r}")


FD_NOTE = ["Note: each FD, FB and DM row is compared with the row above it (the first with the initial model).",
           "All other rows are compared with the initial model."]


def test_table_fd_compared_with_row_above():
    # FD2 is significant; FD3, FD4 and FD5 add almost nothing on top of it, though each is significant against the
    # initial model because it includes FD2
    add_fd = {'FD2': entry(938.6, 899), 'FD2, FD3': entry(937.6, 898), 'FD2, FD3, FD4': entry(937.5, 897),
              'FD2, FD3, FD4, FD5': entry(937.4, 896)}
    lines = table_lines(results(add={'Binary': {'PBDOT': entry(985.0, 899)}, 'FD': add_fd},
                                remove={'FD': {'FD1': entry(1100.0, 901)}}))
    assert row(lines, 'FD2')[-1] == '***'
    for label, (more, fewer) in {'FD2, FD3': ('FD2, FD3', 'FD2'), 'FD2, FD3, FD4': ('FD2, FD3, FD4', 'FD2, FD3'),
                                 'FD2, FD3, FD4, FD5': ('FD2, FD3, FD4, FD5', 'FD2, FD3, FD4')}.items():
        columns = row(lines, label)
        assert columns[-1] != '***'
        expected = FTest(add_fd[fewer]['chi2_test'], add_fd[fewer]['dof_test'],
                         add_fd[more]['chi2_test'], add_fd[more]['dof_test'])
        assert float(columns[2]) == pytest.approx(expected, rel=1e-2)
    # Other rows are still compared with the initial model
    assert float(row(lines, 'PBDOT')[2]) == pytest.approx(entry(985.0, 899)['ft'], rel=1e-2)
    assert row(lines, 'PBDOT')[-1] == '***'
    # The first removal is compared with the initial model
    assert row(lines, 'FD1')[-1] == '***'
    assert lines[-2:] == FD_NOTE


def test_table_fb_and_removals_compared_with_row_above():
    # The model has FB0-FB2. Adding FB3 helps, FB4 doesn't on top of it. Removing FB2 is fine, but FB1 is worth
    # keeping, compared with the model without FB2.
    lines = table_lines(results(fb={'FB3': entry(990.0, 899), 'FB4': entry(989.9, 898),
                                    'FB2+': entry(1000.1, 901), 'FB1+': entry(1050.0, 902)}))
    assert row(lines, 'FB3')[-1] == '***'
    assert row(lines, 'FB3, FB4')[-1] != '***'
    assert row(lines, 'FB2')[-1] != '***'
    assert float(row(lines, 'FB2, FB1')[2]) == pytest.approx(FTest(1050.0, 902, 1000.1, 901), rel=1e-2)
    assert row(lines, 'FB2, FB1')[-1] == '***'
    assert lines[-2:] == FD_NOTE


def test_table_fd_after_failed_fit():
    # A failed fit has nothing to compare with, and leaves nothing for the next row to compare with
    lines = table_lines(results(add={'FD': {'FD2': None, 'FD2, FD3': entry(990.0, 898)}}))
    assert row(lines, 'FD2')[2] == 'nan'
    assert row(lines, 'FD2, FD3')[-1] == 'xxx'


def test_table_note_only_with_fd_or_fb():
    assert FD_NOTE[0] not in table_lines(results(add={'Binary': {'PBDOT': entry(985.0, 899)}}))


# ---------------------------------------------------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------------------------------------------------

def test_zero_is_recommended():
    assert recommend(add={'Binary': {'PBDOT': entry(500.0, 899, ftest=0.0)}}) == (['PBDOT'], [])


def test_policies():
    # Parallax is never removed; F2, DM1 and DM2 are never added or removed, however the F-tests come out
    assert recommend(remove={'PX': entry(1000.1, 901)}) == ([], [])
    assert recommend(f2=entry(500.0, 899)) == ([], [])
    assert recommend(add={'DM': {'DM1': entry(500.0, 899), 'DM1, DM2': entry(400.0, 898)}}) == ([], [])
    assert recommend(remove={'DM': {'DM2': entry(1000.0, 901), 'DM2, DM1': entry(1000.0, 902)}}) == ([], [])


def flags(model=FB_MODEL, **sections):
    """The parameters summarize_Ftest() flags as significant, with the F-statistic it prints for each."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ft.summarize_Ftest(results(**sections), types.SimpleNamespace(model=model), NO_HISTORY)
    flagged = {}
    for line in out.getvalue().splitlines():
        if line.endswith("The F-tests flag it for review, but don't recommend adding or removing it."):
            flagged[line.split()[0]] = float(line.split("(F = ")[1].split(")")[0])
    return flagged


def test_flag_f2():
    assert flags(f2=entry(980.0, 899)) == {'F2': pytest.approx(entry(980.0, 899)['ft'], rel=1e-2)}
    assert flags(f2=entry(999.0, 899)) == {}
    assert flags(f2=None) == {}


def test_flag_f2_in_model():
    # If the model has F2, the F2 test removes it, and it is flagged if worth keeping: F below alpha_remove
    model = get_model(io.StringIO("PSR F2TEST\nRAJ 1:00:00\nDECJ 1:00:00\nF0 100\nF1 -1e-15\nF2 1e-28 1\n"
                                  "PEPOCH 55000\nDM 10\n"))
    assert entry(1004.3, 901)['ft'] < ft.ALPHA_REMOVE and entry(1004.3, 901)['ft'] > ft.ALPHA_ADD
    assert list(flags(model=model, f2=entry(1004.3, 901))) == ['F2']
    assert flags(model=model, f2=entry(1002.0, 901)) == {}


def test_flag_dm_added_one_term_at_a_time():
    # DM2 is tested on top of DM1: each row is compared with the row above
    both = {'DM1': entry(990.0, 899), 'DM1, DM2': entry(980.0, 898)}
    assert list(flags(add={'DM': both})) == ['DM1', 'DM2']
    assert flags(add={'DM': both})['DM2'] == pytest.approx(FTest(990.0, 899, 980.0, 898), rel=1e-2)
    # DM2 adds nothing on top of DM1
    assert list(flags(add={'DM': {'DM1': entry(990.0, 899), 'DM1, DM2': entry(989.9, 898)}})) == ['DM1']
    # DM1 isn't significant, so DM2 isn't considered
    assert flags(add={'DM': {'DM1': entry(999.9, 899), 'DM1, DM2': entry(980.0, 898)}}) == {}
    # A failed fit stops the series
    assert flags(add={'DM': {'DM1': None, 'DM1, DM2': entry(980.0, 898)}}) == {}


def test_flag_dm_removed_one_term_at_a_time():
    # Removing goes from DM2 down: the first term worth keeping is flagged
    assert list(flags(remove={'DM': {'DM2': entry(1000.1, 901), 'DM2, DM1': entry(1050.0, 902)}})) == ['DM1']
    assert list(flags(remove={'DM': {'DM2': entry(1020.0, 901), 'DM2, DM1': entry(1050.0, 902)}})) == ['DM2']
    assert flags(remove={'DM': {'DM2': entry(1000.1, 901), 'DM2, DM1': entry(1000.2, 902)}}) == {}


def test_table_dm_rows():
    lines = table_lines(results(add={'DM': {'DM1': entry(990.0, 899), 'DM1, DM2': entry(989.9, 898)}}))
    assert labels(lines) == ['initial', 'DM1', 'DM1, DM2']
    assert row(lines, 'DM1')[-1] == '***'
    assert float(row(lines, 'DM1, DM2')[2]) == pytest.approx(FTest(990.0, 899, 989.9, 898), rel=1e-2)
    assert lines[-2:] == FD_NOTE


def test_binary_pair_removed():
    # A test that removes two parameters together recommends removing both
    assert recommend(remove={'Binary': {'M2, SINI': entry(1000.1, 902)}}) == ([], ['M2', 'SINI'])


def test_checkFLogs_keeps_every_recommendation():
    added, removed, notes = ft.checkFLogs(['A1DOT', 'EPS1DOT, EPS2DOT'], ['OMDOT'], NO_HISTORY)
    assert added == ['A1DOT', 'EPS1DOT', 'EPS2DOT']
    assert removed == ['OMDOT']
    assert notes == []
    assert ft.checkFLogs([], [], NO_HISTORY) == ([], [], [])


def test_checkFLogs_drops_reversals():
    # A parameter the config history says to remove isn't recommended for adding again, and the other way round
    tc = types.SimpleNamespace(config={'FTest': {'Add': ['OMDOT'], 'Remove': ['A1DOT']}})
    added, removed, notes = ft.checkFLogs(['A1DOT', 'EPS1DOT, EPS2DOT'], ['OMDOT', 'EDOT'], tc)
    assert added == ['EPS1DOT', 'EPS2DOT']
    assert removed == ['EDOT']
    assert notes == [
        "F-tests recommend adding A1DOT, but the FTest history in the .yaml says to remove it, so it is left out.",
        "F-tests recommend removing OMDOT, but the FTest history in the .yaml says to add it, so it is kept.",
    ]


def test_checkFLogs_blocks_nested_terms():
    # FD3 and FD4 can only be added on top of FD2, so if the history blocks FD2 they're left out too; likewise FD2
    # can only be removed after FD3
    tc = types.SimpleNamespace(config={'FTest': {'Add': ['FB3'], 'Remove': ['FD2']}})
    added, removed, notes = ft.checkFLogs(['A1DOT', 'FD2', 'FD3', 'FD4'], ['FB4', 'FB3', 'FB2', 'PBDOT'], tc)
    assert added == ['A1DOT']
    assert removed == ['FB4', 'PBDOT']
    assert notes == [
        "F-tests recommend adding FD2, but the FTest history in the .yaml says to remove it, so it is left out. "
        "FD3, FD4 are left out too, since they can only be added on top of FD2.",
        "F-tests recommend removing FB3, but the FTest history in the .yaml says to add it, so it is kept. "
        "FB2 is kept too, since it can only be removed after FB3.",
    ]


def test_checkFLogs_nested_terms_one_note_per_block():
    # Terms are compared as numbers (FD10 is above FD4), and a term already left out isn't noted twice
    tc = types.SimpleNamespace(config={'FTest': {'Add': [], 'Remove': ['FD4', 'FD10']}})
    added, _, notes = ft.checkFLogs(['FD2', 'FD3', 'FD4', 'FD10'], [], tc)
    assert added == ['FD2', 'FD3']
    assert notes == ["F-tests recommend adding FD4, but the FTest history in the .yaml says to remove it, so it is "
                     "left out. FD10 is left out too, since it can only be added on top of FD4."]


@pytest.mark.parametrize("history, expected", [
    ({'Add': ['OMDOT'], 'Remove': ['FD2', 'FD3']}, (['OMDOT'], ['FD2', 'FD3'])),
    ({'Add': 'OMDOT', 'Remove': 'FD2'}, (['OMDOT'], ['FD2'])),            # no brackets
    ({'Add': [], 'Remove': 'FD2, FD3'}, ([], ['FD2', 'FD3'])),            # comma-separated, no brackets
    ({'Add': ['M2, SINI'], 'Remove': []}, (['M2', 'SINI'], [])),          # a pair copied from the recommendations
    ({'Remove': ['FD2']}, ([], ['FD2'])),                                 # no Add
    ({'Add': None, 'Remove': None}, ([], [])),                            # "Add:" with nothing after it
    (None, ([], [])),                                                     # "FTest:" with nothing under it
])
def test_history_formats(history, expected):
    assert ft.read_Ftest_history(types.SimpleNamespace(config={'FTest': history})) == expected
    # and the summary runs with any of them
    with contextlib.redirect_stdout(io.StringIO()):
        ft.summarize_Ftest(results(), types.SimpleNamespace(model=FB_MODEL),
                           types.SimpleNamespace(config={'FTest': history}))


def test_history_note_printed(capsys):
    # FD2 is worth adding, but the history says to remove it: it's left out, and the printed summary says why
    tc = types.SimpleNamespace(config={'FTest': {'Add': [], 'Remove': ['FD2']}})
    add_statement, _ = ft.summarize_Ftest(results(add={'FD': {'FD2': entry(900.0, 899)}}),
                                          types.SimpleNamespace(model=FB_MODEL), tc)
    assert add_statement == "F-tests do not recommend adding any parameters."
    printed = capsys.readouterr().out.splitlines()
    note = ("F-tests recommend adding FD2, but the FTest history in the .yaml says to remove it, so it is left out.")
    assert note in printed
    assert printed.index(note) > printed.index("  Remove: [FD2]")


def test_yaml_block_keeps_history(capsys):
    # Previous recommendations stay in the block to copy into the config, alongside the new ones
    tc = types.SimpleNamespace(config={'FTest': {'Add': ['OMDOT'], 'Remove': ['EDOT']}})
    ft.summarize_Ftest(results(add={'Binary': {'PBDOT': entry(500.0, 899)}}), types.SimpleNamespace(model=FB_MODEL),
                       tc)
    printed = capsys.readouterr().out
    assert "  Add: [OMDOT,PBDOT]" in printed
    assert "  Remove: [EDOT]" in printed


# ---------------------------------------------------------------------------------------------------------------------
# FD and FB series: added or removed one term at a time
# ---------------------------------------------------------------------------------------------------------------------

def test_fd_add_one_term_at_a_time():
    # FD3 is significant; FD4 is significant against the initial model only because of FD3
    add_fd = {'FD3': entry(988.0, 899), 'FD3, FD4': entry(983.0, 898), 'FD3, FD4, FD5': entry(982.8, 897)}
    assert recommend(add={'FD': add_fd}) == (['FD3'], [])


def test_fd_remove_one_term_at_a_time():
    # FD2 isn't needed; FD1 is needed once FD2 is removed, though removing both passes against the initial model
    remove_fd = {'FD2': entry(1000.3, 901), 'FD2, FD1': entry(1003.0, 902)}
    assert recommend(remove={'FD': remove_fd}) == ([], ['FD2'])


def test_fd_remove_all_unneeded_terms():
    remove_fd = {'FD2': entry(1000.3, 901), 'FD2, FD1': entry(1000.5, 902)}
    assert recommend(remove={'FD': remove_fd}) == ([], ['FD1', 'FD2'])


def test_fd_adding_takes_precedence():
    # If any term in a series is added, nothing in that series is removed
    remove_fd = {'FD2': entry(1000.3, 901), 'FD2, FD1': entry(1000.5, 902)}
    assert recommend(add={'FD': {'FD3': entry(988.0, 899)}}, remove={'FD': remove_fd}) == (['FD3'], [])


@pytest.mark.parametrize("add_fd, expected", [
    ({'FD3': entry(980.0, 899), 'FD3, FD4': None, 'FD3, FD4, FD5': entry(960.0, 897)}, ['FD3']),
    ({'FD3': None, 'FD3, FD4': entry(960.0, 898)}, []),
])
def test_fd_stops_at_failed_fit(add_fd, expected):
    assert recommend(add={'FD': add_fd}) == (expected, [])


def test_fd_no_change():
    assert recommend(add={'FD': {'FD3': entry(999.9, 899)}}, remove={'FD': {'FD2': entry(1010.0, 901)}}) == ([], [])


def test_fb_add_one_term_at_a_time():
    # The model has FB0-FB2: 'FB3' adds FB3, 'FB4' adds FB3 and FB4, ...; 'FB2+' removes FB2, 'FB1+' FB1 and FB2
    fb = {'FB3': entry(980.0, 899), 'FB4': entry(960.0, 898), 'FB5': entry(959.9, 897),
          'FB2+': entry(1000.1, 901), 'FB1+': entry(1000.2, 902)}
    assert recommend(fb=fb) == (['FB3', 'FB4'], [])


def test_fb_remove_one_term_at_a_time():
    fb = {'FB3': entry(999.9, 899), 'FB2+': entry(1000.3, 901), 'FB1+': entry(1003.0, 902)}
    assert recommend(fb=fb) == ([], ['FB2'])


def test_fd_and_fb_decided_separately():
    fb = {'FB3': entry(999.9, 899), 'FB2+': entry(1000.3, 901), 'FB1+': entry(1003.0, 902)}
    assert recommend(add={'FD': {'FD3': entry(988.0, 899)}}, fb=fb) == (['FD3'], ['FB2'])


# ---------------------------------------------------------------------------------------------------------------------
# A lower chi2 after removing parameters: a fit didn't converge, so they are kept
# ---------------------------------------------------------------------------------------------------------------------

class FakeTestFitter:
    """Stands in for TestFitter: removing PBDOT lowers chi2, removing OMDOT leaves it unchanged."""
    parnames = ['PBDOT', 'OMDOT']
    removepars = ['PBDOT', 'OMDOT']

    def __init__(self, **kwargs):
        pass

    def run(self, **kwargs):
        return {'meta': {}, 'baseline': {'chi2': 1000.0, 'dof': 900, 'initvalues': [None, None]},
                'PBDOT': {'chi2': 999.0, 'dof': 901, 'initvalues': [0, None]},
                'OMDOT': {'chi2': 1000.0, 'dof': 901, 'initvalues': [None, 0]}}


def test_run_Ftests_lower_chi2_when_removing(monkeypatch, capsys):
    monkeypatch.setattr(ft, 'TestFitter', FakeTestFitter)
    model = copy.deepcopy(FB_MODEL)
    model.PBDOT.frozen = model.OMDOT.frozen = False  # the parameters tested are fitted
    Ftest_dict = ft.run_Ftests(types.SimpleNamespace(model=model, toas=None), NO_HISTORY)
    assert Ftest_dict['Remove']['Binary']['PBDOT']['ft'] == 0.0
    printed = capsys.readouterr().out.splitlines()
    assert row(printed, 'PBDOT')[-2:] == ['0', '***']
    assert "F-tests recommend removing the following parameters: OMDOT" in printed


class FakeTestFitterFrozen(FakeTestFitter):
    """As FakeTestFitter, but testing FB1 and FB2, which FB_MODEL has but doesn't fit."""
    removepars = ['FB1', 'FB2']


def test_run_Ftests_frozen_parameters(monkeypatch):
    monkeypatch.setattr(ft, 'TestFitter', FakeTestFitterFrozen)
    with pytest.raises(ValueError, match="these parameters are frozen: FB1, FB2. Unfreeze them"):
        ft.run_Ftests(types.SimpleNamespace(model=FB_MODEL, toas=None), NO_HISTORY)


def test_fd_removal_lower_chi2():
    # Removing FD3 lowers chi2, so FD3 is kept, and FD2 with it
    fd = {'FD3': entry(990.0, 901), 'FD3, FD2': entry(995.0, 902)}
    assert recommend(remove={'FD': fd}) == ([], [])
    assert row(table_lines(results(remove={'FD': fd})), 'FD3')[-2:] == ['0', '***']


# ---------------------------------------------------------------------------------------------------------------------
# Logging: diagnostics are logged, not printed
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def log_messages():
    """Collect the messages logged while a test runs, as (level, message) pairs."""
    from loguru import logger
    messages = []
    handler = logger.add(lambda m: messages.append((m.record['level'].name, m.record['message'])), level="INFO")
    yield messages
    logger.remove(handler)


def test_diagnostics_are_logged(capsys, log_messages):
    # A removal test whose fit failed, and no F-test history in the config
    ft.summarize_Ftest(results(remove={'PX': None}), types.SimpleNamespace(model=FB_MODEL), NO_HISTORY)
    printed = capsys.readouterr().out
    assert "No FTest in config" not in printed
    assert "failed" not in printed
    assert ('INFO', "No FTest in config.  Continuing...") in log_messages
    assert ('WARNING', "The fit removing PX failed, so removing it can't be justified.") in log_messages


# ---------------------------------------------------------------------------------------------------------------------
# The real F-tests on small simulated pulsars
# ---------------------------------------------------------------------------------------------------------------------

def simulate(par, truth, seed):
    """A fitted pulsar observed at two frequencies, whose data were simulated with the extra parameter(s) in truth."""
    import pint.fitter
    import pint.simulation

    np.random.seed(seed)
    toas = pint.simulation.make_fake_toas_uniform(
        55000, 57500, 300, get_model(io.StringIO(par + truth)),
        freq=np.array([800, 1400]) * u.MHz, obs="GBT", error=1 * u.us, add_noise=True, multi_freqs_in_epoch=True)
    fitter = pint.fitter.Fitter.auto(toas, get_model(io.StringIO(par)))
    fitter.fit_toas(maxiter=10)
    return fitter


def assert_same_results(a, b):
    """
    Two sets of F-test results agree: the same tests and degrees of freedom, and the same chi2 and F-test values to
    within rounding (fits run in different processes can differ in the last few digits).
    """
    def entries(Ftest_dict, path=()):
        for key, value in Ftest_dict.items():
            if value is None or 'chi2_test' in value:
                yield path + (key,), value
            else:
                yield from entries(value, path + (key,))

    a, b = dict(entries(a)), dict(entries(b))
    assert a.keys() == b.keys()
    for key in a:
        if a[key] is None or b[key] is None:
            assert a[key] is None and b[key] is None, key
            continue
        assert a[key]['dof_test'] == b[key]['dof_test'], key
        assert a[key]['chi2_test'] == pytest.approx(b[key]['chi2_test'], rel=1e-6), key
        if a[key]['ft'] is not None:
            assert a[key]['ft'] == pytest.approx(b[key]['ft'], rel=1e-3, abs=1e-12), key


def recommendations(printed):
    """The recommendation lines and the YAML block from run_Ftests()'s printed output."""
    return [line for line in printed.splitlines() if "recommend" in line or line.startswith("  ")
            and line.strip().startswith(("Add:", "Remove:"))]


SIM_PAR = """
PSR      FTESTSIM
RAJ      12:00:00.0   1
DECJ     30:00:00.0   1
F0       200.0        1
F1       -1e-15       1
PEPOCH   56000
POSEPOCH 56000
DM       20.0         1
BINARY   ELL1
PB       10.0         1
A1       5.0          1
TASC     56000.0      1
EPS1     1e-5         1
EPS2     1e-5         1
EPHEM    DE421
UNITS    TDB
"""


@pytest.fixture(scope="module")
def sim_fitter():
    # The data need PBDOT, which the timing model doesn't have
    return simulate(SIM_PAR, "PBDOT 1e-11\n", seed=1)


def model_state(fitter):
    """Every parameter's value and fit flag, to check a fitter is left as it was."""
    model = fitter.model
    return {name: (getattr(model, name).value, getattr(model, name).frozen) for name in model.params}


def test_run_Ftests_serial_and_parallel(sim_fitter, capsys):
    state_before = model_state(sim_fitter)
    serial = ft.run_Ftests(sim_fitter, NO_HISTORY, NITS=10, ncpu=1)
    serial_output = capsys.readouterr().out
    parallel = ft.run_Ftests(sim_fitter, NO_HISTORY, NITS=10, ncpu=2)
    parallel_output = capsys.readouterr().out

    assert "F-tests recommend adding the following parameters: PBDOT" in serial_output
    assert serial['Add']['Binary']['PBDOT']['ft'] <= ft.ALPHA_ADD
    # FD terms are tested in nested sets
    assert list(serial['Add']['FD']) == ['FD1', 'FD1, FD2', 'FD1, FD2, FD3', 'FD1, FD2, FD3, FD4',
                                         'FD1, FD2, FD3, FD4, FD5']
    # Running on one or more CPUs gives the same results and recommendations
    assert_same_results(serial, parallel)
    assert recommendations(serial_output) == recommendations(parallel_output)
    # The fitter passed in is left as it was
    assert model_state(sim_fitter) == state_before


def test_run_Ftests_bad_ncpu(sim_fitter):
    with pytest.raises(ValueError, match="ncpu must be at least 1"):
        ft.run_Ftests(sim_fitter, NO_HISTORY, ncpu=0)


@pytest.mark.parametrize("method", ["fork", "forkserver", "spawn"])
def test_run_Ftests_start_methods(sim_fitter, method):
    # How the worker processes are started: 'fork' (Linux up to Python 3.13), 'forkserver' (Linux from Python 3.14),
    # 'spawn' (macOS). All must give the same results as running on one CPU.
    import multiprocessing
    if method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"start method {method!r} isn't available here")
    if method == "fork" and sys.platform == "darwin":
        pytest.skip("'fork' isn't safe on macOS, so Python doesn't use it there")
    with contextlib.redirect_stdout(io.StringIO()):
        serial = ft.run_Ftests(sim_fitter, NO_HISTORY, NITS=10, ncpu=1)
        previous = multiprocessing.get_start_method(allow_none=True)
        multiprocessing.set_start_method(method, force=True)
        try:
            parallel = ft.run_Ftests(sim_fitter, NO_HISTORY, NITS=10, ncpu=2)
        finally:
            multiprocessing.set_start_method(previous, force=True)
    assert_same_results(serial, parallel)


def test_run_Ftests_frozen_parameter_real_model(monkeypatch):
    # A real model with PX in it but not fitted. PBDOT is fitted and F2 is frozen at 0 (so not in the model), which
    # are both fine. The F-tests stop before running any test fit.
    fitter = simulate(SIM_PAR + "PX 1.0 0\nPBDOT 1e-12 1\nF2 0 0\n", "", seed=4)
    assert fitter.model.PX.frozen and not fitter.model.PBDOT.frozen
    monkeypatch.setattr(ft.TestFitter, 'run', lambda *args, **kwargs: pytest.fail("the test fits ran"))
    with pytest.raises(ValueError, match=r"these parameters are frozen: PX\. Unfreeze them"):
        ft.run_Ftests(fitter, NO_HISTORY, NITS=10)


def test_run_Ftests_dm(capsys):
    # The data have a DM trend; the model has no DM1 or DMEPOCH, which TestFitter needs to fit DM1. DM1 is flagged,
    # not recommended, DM2 is tested on top of it, and the model passed in is left as it was.
    fitter = simulate(SIM_PAR, "DM1 1e-4\nDMEPOCH 56000\n", seed=6)
    assert fitter.model.DMEPOCH.value is None
    state_before = model_state(fitter)
    Ftest_dict = ft.run_Ftests(fitter, NO_HISTORY, NITS=10, FDnparams=1, ncpu=1)
    assert list(Ftest_dict['Add']['DM']) == ['DM1', 'DM1, DM2']
    assert Ftest_dict['Add']['DM']['DM1']['ft'] < 1e-10
    printed = capsys.readouterr().out
    assert "DM1 is significant" in printed
    assert all('DM1' not in line for line in printed.splitlines() if line.startswith("F-tests recommend"))
    assert model_state(fitter) == state_before


BT_PAR = """
PSR      BTSIM
RAJ      12:00:00.0   1
DECJ     30:00:00.0   1
F0       200.0        1
F1       -1e-15       1
PEPOCH   56000
POSEPOCH 56000
DM       20.0         1
BINARY   BT
PB       10.0         1
A1       5.0          1
T0       56000.0      1
ECC      0.1          1
OM       90.0         1
EPHEM    DE421
UNITS    TDB
"""


def test_run_Ftests_bt(capsys):
    # BT binaries get binary-parameter tests; these data need OMDOT, which the timing model doesn't have
    fitter = simulate(BT_PAR, "OMDOT 0.05\n", seed=2)
    Ftest_dict = ft.run_Ftests(fitter, NO_HISTORY, NITS=10, ncpu=2)
    assert list(Ftest_dict['Add']['Binary']) == ['PBDOT', 'A1DOT', 'OMDOT', 'EDOT']
    assert "F-tests recommend adding the following parameters: OMDOT" in capsys.readouterr().out
