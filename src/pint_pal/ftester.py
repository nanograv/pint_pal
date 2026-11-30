""" This is a set of utilities which performs F-test calculations for parameter inclusion/exclusion

The test fits are set up and run by `pint_pal.parallel_fit.TestFitter`, on one or more CPUs. Each test adds or removes
parameters from the timing model, and is compared with a baseline fit of the unchanged model. The results are returned
in a nested dictionary in which each test has the keys: ft, chi2_test, dof_test.
"""



from loguru import logger as log
import pint.fitter
from pint.utils import FTest
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from pint_pal.timingconfiguration import TimingConfiguration
from pint_pal.parallel_fit import TestFitter
import numpy as np

ALPHA_ADD = 0.0027 # 3-sigma
ALPHA_REMOVE = 0.1336 # 1.5-sigma

def param_check(
    name: str,
    fitter: pint.fitter.Fitter,
    check_enabled: bool = True
) -> bool:
    """
    Checks if a timing model parameter is in the timing model.
    
    Parameters
    ----------
    name: str
        Name of the timing model parameter to be checked.
    fitter : pint.fitter.Fitter
        The PINT Fitter object.
    check_enabled: bool
        If True, check if the model parameter is fit for as well [default: True].
    
    Returns
    -------
    bool
        Returns either True or False depending on if the parameters is in the model and/or enabled.
    """
    
    if not name in fitter.model.params:
        return False
    # If frozen is False, then it's fit for, if frozen is True, parameter not fit for
    if check_enabled and getattr(fitter.model, "{:}".format(name)).frozen:
        return False
    return True

def get_fblist(fitter: pint.fitter.Fitter) -> dict:
    """
    Returns the list of FB parameters for the ELL1 model.

    Parameters
    ----------
    fitter : pint.fitter.Fitter
        The PINT Fitter object.

    Returns
    -------
    dict
        Dictionary of FB parameters currently in the timing model.
    """
    fblist = {}
    for p in fitter.model.params:
        if p.startswith("FB") and getattr(fitter.model, p).value != None:
            if len(p)==2:
                fblist[0] = p
            else:
                fblist[int(p[2:])] = p
    fbbad = False
    k = sorted(fblist.keys())
    for i, ifb in zip(range(len(fblist)),sorted(fblist.keys())):
        if i!=ifb:
            fbbad = True
    if fbbad:
        log.warning("FB parameters not a series of integers: "+
                    " ".join([fblist[i] for i in k]) )
    return fblist

def report_ptest(
    label: str,
    ftest_dict: dict | None = None,
    adding: bool = True,
    alpha_add: float = ALPHA_ADD,
    alpha_remove: float = ALPHA_REMOVE
) -> str:
    """
    Nicely prints the results of F-tests in a human-readable format.
    
    Parameters
    ----------
    label: str
        Name of the parameter(s) that were added/removed for the F-test.
    ftest_dict: dict
        Dictionary of output values from the F-test. If `None`, will print a line of NaNs for each reported value.
    adding: bool
        True if the F-test adds the parameter(s), False if it removes them [default: True].
    alpha_add: float
        An added parameter is marked significant ('***'), i.e. worth adding, if the F-statistic is lower than or
        equal to alpha_add.
    alpha_remove: float
        A removed parameter is marked significant ('***'), i.e. worth keeping, if the F-statistic is lower than or
        equal to alpha_remove.
    """
    # If F-test fails, print line of NaNs
    if ftest_dict == None:
        line = "%42s %9.2f %5f %.3f" % (label, np.nan, np.nan, np.nan)
    # Else print the computed values
    else:
        # Get values from input dictionary
        chi2 = ftest_dict['chi2_test'] # chi-squared value of the fit of the F-tested model
        ndof = ftest_dict['dof_test'] # number of degrees of freedom in the F-tested model
        Fstatistic = ftest_dict['ft'] # F-statistic from the F-test comparison
        line = "%42s %9.2f %5d" % (label, chi2, ndof)
        if Fstatistic is None:
            line += " --"
        elif not np.isnan(Fstatistic):
            line += " %.3g" % Fstatistic
            if Fstatistic <= (alpha_add if adding else alpha_remove):
                line += " ***"
        else:
            line += " xxx"
    print(line)
    return line
   
def read_Ftest_history(tc: "TimingConfiguration") -> tuple[list, list]:
    """
    Reads the parameters that earlier F-tests recommended adding and removing, from the FTest section of the config.

    Add and Remove can each be a list (e.g. [FD2, FD3]), a single name, or a comma-separated string, or be left out.

    Parameters
    ----------
    tc : pint_pal.timingconfiguration.TimingConfiguration
        The pint_pal TimingConfiguration object.

    Returns
    -------
    (list, list)
        Parameters recommended to be added, and to be removed, one name each
    """
    history = tc.config.get('FTest') or {}

    def names(entries):
        if entries is None:
            return []
        if isinstance(entries, str):
            entries = [entries]
        return [name.strip() for entry in entries for name in str(entry).split(',') if name.strip()]

    return names(history.get('Add')), names(history.get('Remove'))

def checkFLogs(
    add_params: list,
    remove_params: list,
    tc: "TimingConfiguration"
) -> tuple[list, list, list]:
    """
    Checks config file for previous F-test recommendations to avoid looping.

    A parameter the history says to remove isn't recommended for adding again, and one it says to add isn't
    recommended for removing. FD and FB terms are nested, so the terms that build on a blocked term are blocked too:
    the higher terms when adding, the lower ones when removing.

    Parameters
    ----------
    add_params : list
        List of parameters recommended to be added.
    remove_params : list
        List of parameters recommended to be removed.
    tc : pint_pal.timingconfiguration.TimingConfiguration
        The pint_pal TimingConfiguration object.

    Returns
    -------
    (list, list, list)
        Sets of added, removed parameter recommendations, and a note for each recommendation the history overrode
    """
    # Split every recommendation into single parameters (e.g. "M2, SINI" into M2 and SINI)
    add_params = {item.strip() for params in add_params for item in params.split(',')}
    remove_params = {item.strip() for params in remove_params for item in params.split(',')}

    if 'FTest' not in tc.config:
        log.info("No FTest in config.  Continuing...")
    old_add, old_remove = read_Ftest_history(tc)

    def term_number(name):
        """The number of an FD or FB term (3 for FD3), or None for any other parameter."""
        return int(name[2:]) if name[:2] in ('FD', 'FB') and name[2:].isdigit() else None

    def built_on(item, params, adding):
        """
        The FD or FB terms in params that build on item, so can't be recommended without it: the higher terms when
        adding (FD3 needs FD2), the lower ones when removing (FD3 is removed before FD2).
        """
        n = term_number(item)
        if n is None:
            return []
        return sorted((p for p in params if p[:2] == item[:2] and term_number(p) is not None
                       and (term_number(p) > n if adding else term_number(p) < n)), key=term_number)

    def also(dependent, action, item):
        if not dependent:
            return ""
        if len(dependent) == 1:
            return f" {dependent[0]} is {action[0]} too, since it can only be {action[1]} {item}."
        return f" {', '.join(dependent)} are {action[0]} too, since they can only be {action[1]} {item}."

    # Compare old results with new to see if a loop would occur. Lowest FD/FB terms first when adding and highest
    # first when removing, so each note covers the terms that build on it.
    notes = []
    for item in sorted(add_params.intersection(old_remove), key=lambda p: (p[:2], term_number(p) or 0, p)):
        if item not in add_params:
            continue  # already left out with a lower term
        dependent = built_on(item, add_params, True)
        add_params.difference_update([item, *dependent])
        notes.append(f"F-tests recommend adding {item}, but the FTest history in the .yaml says to remove it, "
                     f"so it is left out." + also(dependent, ("left out", "added on top of"), item))
    for item in sorted(remove_params.intersection(old_add), key=lambda p: (p[:2], -(term_number(p) or 0), p)):
        if item not in remove_params:
            continue  # already kept with a higher term
        dependent = built_on(item, remove_params, False)
        remove_params.difference_update([item, *dependent])
        notes.append(f"F-tests recommend removing {item}, but the FTest history in the .yaml says to add it, "
                     f"so it is kept." + also(dependent, ("kept", "removed after"), item))

    return sorted(add_params), sorted(remove_params), notes

def step_through_nested(
    steps: list,
    initial: dict,
    adding: bool,
    alpha_add: float = ALPHA_ADD,
    alpha_remove: float = ALPHA_REMOVE
) -> list:
    """
    Decides how many terms of a nested series of F-tests (FD or FB) to add or remove, one term at a time.

    Each test in the series is compared with the previous one (the first with the initial model), so each term is
    judged on what it adds once the terms before it are in (or out). The series stops at the first term that isn't
    significant enough to add, or is significant enough to keep, or whose fit failed.

    Parameters
    ----------
    steps : list
        The tests in the series as (parameters, ftest_dict) pairs, from the fewest to the most terms, e.g.
        [(['FD3'], ...), (['FD3', 'FD4'], ...)]. ftest_dict is the test's entry in the F-test dictionary (None if
        the fit failed).
    initial : dict
        The entry for the initial model in the F-test dictionary.
    adding : bool
        True if the tests add terms, False if they remove them.
    alpha_add : float
        A term is added if the F-statistic is lower than or equal to alpha_add.
    alpha_remove : float
        A term is removed if the F-statistic is higher than alpha_remove.

    Returns
    -------
    list
        The terms to add or remove (empty if none).
    """
    chosen = []
    previous = initial
    for params, ftest_dict in steps:
        # Stop at a failed fit
        if ftest_dict is None:
            break
        # Compare the simpler model with the more complex one; a NaN F-statistic fails both checks
        if adding:
            ft = FTest(previous['chi2_test'], previous['dof_test'], ftest_dict['chi2_test'], ftest_dict['dof_test'])
            if not ft <= alpha_add:
                break
        else:
            # A lower chi2 after removing means a fit didn't converge: F = 0 keeps the terms (PINT's FTest gives 1)
            ft = 0.0 if ftest_dict['chi2_test'] < previous['chi2_test'] else \
                FTest(ftest_dict['chi2_test'], ftest_dict['dof_test'], previous['chi2_test'], previous['dof_test'])
            if not ft > alpha_remove:
                break
        chosen = params
        previous = ftest_dict
    return chosen

def summarize_Ftest(
    Ftest_dict: dict,
    fitter: pint.fitter.Fitter,
    tc: "TimingConfiguration",
    alpha_add: float = ALPHA_ADD,
    alpha_remove: float = ALPHA_REMOVE
) -> tuple[str, str]:
    """
    Function to determine and print what parameters are recommended to be added from F-test dictionary.

    Parameters
    ----------
    Ftest_dict : dict
        Dictionary of F-test results output by the `run_Ftests()` function.
    fitter : pint.fitter.Fitter
        The PINT Fitter object.
    tc : pint_pal.timingconfiguration.TimingConfiguration
        The pint_pal TimingConfiguration object.
    alpha_add : float
        A parameter is added if the F-statistic is lower than or equal to alpha_add.
    alpha_remove : float
        A parameter is removed if the F-statistic is higher than alpha_remove.

    Returns
    -------
    (str, str)
        Add, Remove text statements
    """
    
    add_params = []
    remove_params = []
    for fk in Ftest_dict.keys():
        # FD and FB terms are decided below, one term at a time
        if fk == 'FB':
            continue
        # Check which parameters should be removed
        elif "Remove" in fk:
            for ffk in Ftest_dict[fk].keys():
                if ffk == 'Binary':
                    for fffk in Ftest_dict[fk][ffk].keys():
                        if Ftest_dict[fk][ffk][fffk] is not None:
                            if Ftest_dict[fk][ffk][fffk]['ft'] > alpha_remove:
                                remove_params.append(fffk)
                elif ffk in ('FD', 'DM'):
                    continue
                else:
                    if Ftest_dict[fk][ffk] is not None: # This is added because some parameters fail ftest due to max convergence limit and hence are defaulted to None
                        if Ftest_dict[fk][ffk]['ft'] is not None:
                            if Ftest_dict[fk][ffk]['ft'] > alpha_remove:
                                # Policy is never to remove parallax
                                if ffk != 'PX':
                                    remove_params.append(ffk)
                    elif Ftest_dict[fk][ffk] is None:
                        log.warning(f"The fit removing {ffk} failed, so removing it can't be justified.") 
        # Check which parameters should be added
        elif "Add" in fk:
            for ffk in Ftest_dict[fk].keys():
                if ffk == 'Binary':
                    for fffk in Ftest_dict[fk][ffk].keys():
                        if Ftest_dict[fk][ffk][fffk] is not None:
                            if Ftest_dict[fk][ffk][fffk]['ft'] <= alpha_add:
                                add_params.append(fffk)
                elif ffk in ('FD', 'DM'):
                    continue
                else:
                    if Ftest_dict[fk][ffk] is not None:
                        if Ftest_dict[fk][ffk]['ft'] is not None:
                            if Ftest_dict[fk][ffk]['ft'] <= alpha_add:
                                add_params.append(ffk)
        # F2, DM1 and DM2 are never added or removed, only flagged when significant (below)
        elif fk == 'F':
            pass
    
    # Determine which FD and FB parameters to add/remove. Each series is stepped through one term at a time, from
    # the tests with the fewest terms to the most; if any term is added, nothing in that series is removed.
    # FD tests are labelled with the terms they add or remove, e.g. 'FD3, FD4' or 'FD2, FD1'
    fd_add = [(label.split(', '), ftest_dict) for label, ftest_dict in Ftest_dict['Add'].get('FD', {}).items()]
    fd_remove = [(label.split(', '), ftest_dict) for label, ftest_dict in Ftest_dict['Remove'].get('FD', {}).items()]
    series = [(fd_add, fd_remove)]
    if 'FB' in Ftest_dict:
        fblist = get_fblist(fitter)
        fbp = [fblist[ifb] for ifb in sorted(fblist.keys())]  # sorted list of fb parameters
        fb_add = []
        fb_remove = []
        for key, ftest_dict in Ftest_dict['FB'].items():
            if key.endswith('+'):
                # 'FB<i>+' removes FB<i> and above
                fb_remove.append((fbp[int(key[2:-1]):], ftest_dict))
            else:
                # 'FB<i>' adds the terms after the current ones, up to FB<i>
                fb_add.append((["FB%d" % j for j in range(len(fbp), int(key[2:]) + 1)], ftest_dict))
        fb_add.sort(key=lambda step: len(step[0]))
        fb_remove.sort(key=lambda step: len(step[0]))
        series.append((fb_add, fb_remove))
    for add_steps, remove_steps in series:
        to_add = step_through_nested(add_steps, Ftest_dict['initial'], True, alpha_add, alpha_remove)
        if to_add:
            add_params += to_add
        else:
            remove_params += step_through_nested(remove_steps, Ftest_dict['initial'], False, alpha_add, alpha_remove)
    
    # Check the config for previous FTest results
    add_params, remove_params, history_notes = checkFLogs(add_params, remove_params, tc)

    # Now return which parameters to add/remove
    if remove_params:
        remove_statement = "F-tests recommend removing the following parameters: " + " ".join(remove_params)
    else:
        remove_statement = "F-tests do not recommend removing any parameters."
    if add_params:
        add_statement = "F-tests recommend adding the following parameters: " + " ".join(add_params)
    else:
        add_statement = "F-tests do not recommend adding any parameters."
   
    # The block to copy into the config keeps the history, alongside the new recommendations
    old_add, old_remove = read_Ftest_history(tc)
    add_params = add_params + old_add
    remove_params = remove_params + old_remove

    configAdd="[" + ",".join(sorted(set(add_params))) + "]"
    configRemove="[" + ",".join(sorted(set(remove_params))) + "]" 
    
    print('\n')
    print('Copy and paste below into .yaml file:')
    print('FTest:\n' \
        '  Add:',configAdd,'\n'\
        '  Remove:',configRemove)
    print('\n')
    # Say where the history overrode the new results, next to the recommendations
    for note in history_notes:
        print(note)
    # Flag F2, DM1 and DM2 when significant, by the same rules as the table's '***'
    flagged = []
    if Ftest_dict.get('F', {}).get('F2') is not None:
        f2_in_model = 'F2' in fitter.model.params and bool(fitter.model.F2.value)
        if Ftest_dict['F']['F2']['ft'] <= (alpha_remove if f2_in_model else alpha_add):
            flagged.append(('F2', Ftest_dict['F']['F2']['ft']))
    # DM2 is tested on top of DM1, so they are stepped through like FD: when adding, up to the first term that isn't
    # significant; when removing (from DM2 down), up to the first term that is worth keeping
    for adding, section in ((True, Ftest_dict['Add']), (False, Ftest_dict['Remove'])):
        terms_before = []
        for label, ftest_dict in compare_with_row_above(list(section.get('DM', {}).items()), Ftest_dict['initial'],
                                                        adding):
            if ftest_dict is None or np.isnan(ftest_dict['ft']):
                break
            significant = ftest_dict['ft'] <= (alpha_add if adding else alpha_remove)
            if significant:
                flagged += [(term, ftest_dict['ft']) for term in label.split(', ') if term not in terms_before]
            if significant != adding:
                break
            terms_before = label.split(', ')
    for name, Fstatistic in flagged:
        print(f"{name} is significant (F = {Fstatistic:.3g}). The F-tests flag it for review, but don't recommend "
              "adding or removing it.")

    return add_statement, remove_statement
    
def run_Ftests(
    fitter: pint.fitter.Fitter,
    tc: "TimingConfiguration",
    alpha_add: float = ALPHA_ADD,
    alpha_remove: float = ALPHA_REMOVE,
    FDnparams: int = 5,
    NITS: int = 1,
    FBnparams: int = 5,
    ncpu: int = 1
) -> dict:
    """
    This is the main convenience function to run the F-tests for F2, DM1, DM2, PX, binary parameters, FD and FB
    parameters. F2, DM1 and DM2 are only flagged when significant, never recommended for adding or removing.
    The test fits are set up and run by `pint_pal.parallel_fit.TestFitter`. The tests, chi2, degrees of freedom
    and F-statistic values are all printed in a nice human readable format.

    Parameters
    ----------
    fitter : pint.fitter.Fitter
        The PINT Fitter object.
    tc : pint_pal.timingconfiguration.TimingConfiguration
        The pint_pal TimingConfiguration object.
    alpha_add : float
        A parameter is added if the F-statistic is lower than or equal to alpha_add.
    alpha_remove : float
        A parameter is removed if the F-statistic is higher than alpha_remove.
    FDnparams : int
        Maximum number of FD parameters to test.
    NITS : int
        Maximum number of fit iterations for each test fit [default: 1].
    FBnparams : int
        Maximum number of FB parameters to test [default: 5].
    ncpu : int
        Number of CPUs to run the test fits on, at least 1. With 1, the fits are run one after the other [default: 1].

    Returns
    -------
    dict
        A nested dictionary of all of the different F-tests done and subsequent reported values for each
        F-test. These include keys for added ['Add'] or removed ['Remove'] parameters, the initial values ['initial']
        and within each of those, further nested dictionaries of parameters [e.g. 'PX'], and the reported values.

    Raises
    ------
    ValueError
        If any parameter to be tested is in the model but frozen. Every one must be fitted before running the F-tests.
    """
    # Fit every test model, and the baseline (the current model, refit with the same settings)
    tf = TestFitter(model=fitter.model, toas=fitter.toas, maxFD=FDnparams, maxFB=FBnparams)
    # The test fits would free any frozen parameter, so they wouldn't start from the user's fit
    frozen = [p for p in tf.removepars if p in fitter.model.params and getattr(fitter.model, p).frozen]
    if frozen:
        raise ValueError(f"F-tests can't run because these parameters are frozen: {', '.join(frozen)}. "
                         "Unfreeze them (fit flag 1 in the .par file) and refit before running the F-tests.")
    results = tf.run(ncpu=ncpu, maxiter=NITS)
    baseline = results['baseline']

    # Define return dictionary
    retdict = {'initial': {'ft': None, 'chi2_test': baseline['chi2'], 'dof_test': baseline['dof']},
               'Add': {}, 'Remove': {}}
    for name, test in results.items():
        if name in ('meta', 'baseline'):
            continue
        # The parameters added or removed in this test are the ones set differently from the baseline
        params = [p for p, value, base_value in zip(tf.parnames, test['initvalues'], baseline['initvalues'])
                  if value != base_value]
        remove = params[0] in tf.removepars
        # Compare the simpler model with the more complex one; a failed fit (chi2 is NaN) gives None
        if np.isnan(test['chi2']):
            ftest_dict = None
        else:
            if remove:
                # A lower chi2 after removing means a fit didn't converge: F = 0 keeps them (PINT's FTest gives 1)
                ft = 0.0 if test['chi2'] < baseline['chi2'] else \
                    FTest(test['chi2'], test['dof'], baseline['chi2'], baseline['dof'])
            else:
                ft = FTest(baseline['chi2'], baseline['dof'], test['chi2'], test['dof'])
            ftest_dict = {'ft': ft, 'chi2_test': test['chi2'], 'dof_test': test['dof']}
        # File the test under the same keys and labels as before
        section = retdict['Remove'] if remove else retdict['Add']
        if params[0].startswith('FB'):
            # 'FB<i>+' removes FB<i> and above; 'FB<i>' adds terms up to FB<i>
            numbers = sorted(int(p[2:]) for p in params)
            key = f"FB{numbers[0]}+" if remove else f"FB{numbers[-1]}"
            retdict.setdefault('FB', {})[key] = ftest_dict
        elif params[0][:2] in ('FD', 'DM'):
            # Added terms are listed upwards (FD3, FD4), removed terms downwards (FD2, FD1); likewise DM1 and DM2
            params = sorted(params, key=lambda p: int(p[2:]), reverse=remove)
            section.setdefault(params[0][:2], {})[", ".join(params)] = ftest_dict
        elif params == ['F2']:
            retdict.setdefault('F', {})['F2'] = ftest_dict
        elif params == ['PX']:
            section['PX'] = ftest_dict
        else:
            section.setdefault('Binary', {})[", ".join(params)] = ftest_dict
    # List the FD and DM tests from fewest to most terms
    for section in (retdict['Add'], retdict['Remove']):
        for key in ('FD', 'DM'):
            if key in section:
                section[key] = dict(sorted(section[key].items(), key=lambda item: item[0].count(',')))

    # Print the table, then a summary of the F-tests results and suggestions
    print_Ftest_table(retdict, fitter, alpha_add=alpha_add, alpha_remove=alpha_remove)
    add_statement, remove_statement = summarize_Ftest(retdict, fitter, tc, alpha_add=alpha_add, alpha_remove=alpha_remove)
    print(add_statement)
    print(remove_statement)

    return retdict


def compare_with_row_above(
    rows: list,
    initial: dict,
    adding: bool
) -> list:
    """
    Gives each test in an FD, FB or DM series the F-statistic comparing it with the test before it (the first test with
    the initial model), which is the comparison that decides how many terms to add or remove.

    Parameters
    ----------
    rows : list
        (label, ftest_dict) pairs for the series, from the fewest terms to the most; ftest_dict is `None` if the fit
        failed.
    initial : dict
        Results for the initial model, from `run_Ftests()`.
    adding : bool
        True if the series adds terms, False if it removes them.

    Returns
    -------
    list
        The same (label, ftest_dict) pairs, with the 'ft' of each ftest_dict replaced
    """
    compared = []
    previous = initial
    for label, ftest_dict in rows:
        if ftest_dict is None:
            compared.append((label, None))
        elif previous is None:
            # The test before failed, so there is nothing to compare with
            compared.append((label, {**ftest_dict, 'ft': np.nan}))
        elif adding:
            compared.append((label, {**ftest_dict, 'ft': FTest(previous['chi2_test'], previous['dof_test'],
                                                               ftest_dict['chi2_test'], ftest_dict['dof_test'])}))
        else:
            # A lower chi2 after removing means a fit didn't converge: F = 0 keeps the terms (PINT's FTest gives 1)
            ft = 0.0 if ftest_dict['chi2_test'] < previous['chi2_test'] else \
                FTest(ftest_dict['chi2_test'], ftest_dict['dof_test'], previous['chi2_test'], previous['dof_test'])
            compared.append((label, {**ftest_dict, 'ft': ft}))
        previous = ftest_dict
    return compared

def print_Ftest_table(
    Ftest_dict: dict,
    fitter: pint.fitter.Fitter,
    alpha_add: float = ALPHA_ADD,
    alpha_remove: float = ALPHA_REMOVE
) -> None:
    """
    Prints the F-test results from `run_Ftests()` as a table: the initial model, then every test that adds parameters,
    then every test that removes them (each section only if it has tests).

    Each FD, FB and DM test is compared with the one before it in its series (the first with the initial model), as
    when deciding how many terms to add or remove; every other test is compared with the initial model.

    Parameters
    ----------
    Ftest_dict : dict
        Dictionary of F-test results output by the `run_Ftests()` function.
    fitter : pint.fitter.Fitter
        The PINT Fitter object.
    alpha_add : float
        Added parameters are marked significant ('***') if the F-statistic is lower than or equal to alpha_add.
    alpha_remove : float
        Removed parameters are marked significant ('***') if the F-statistic is lower than or equal to alpha_remove.
    """
    # Collect every test as (label, ftest_dict): first the additions, then the removals
    adding_rows = []
    removing_rows = []
    for action, rows in (('Add', adding_rows), ('Remove', removing_rows)):
        for key, value in Ftest_dict[action].items():
            if key in ('FD', 'DM'):
                rows.extend(compare_with_row_above(list(value.items()), Ftest_dict['initial'], action == 'Add'))
            elif key == 'Binary':
                rows.extend(value.items())
            else:
                rows.append((key, value))
    # The F2 test adds F2, unless the model already has it
    if 'F' in Ftest_dict:
        f2_in_model = 'F2' in fitter.model.params and bool(fitter.model.F2.value)
        (removing_rows if f2_in_model else adding_rows).append(('F2', Ftest_dict['F']['F2']))
    if 'FB' in Ftest_dict:
        fblist = get_fblist(fitter)
        fbp = [fblist[ifb] for ifb in sorted(fblist.keys())]  # sorted list of fb parameters
        fb_add = []
        fb_remove = []
        for key, ftest_dict in Ftest_dict['FB'].items():
            if key.endswith('+'):
                # 'FB<i>+' removes FB<i> and above; listed from the highest term down, like FD
                fb_remove.append((", ".join(reversed(fbp[int(key[2:-1]):])), ftest_dict))
            else:
                # 'FB<i>' adds the terms after the current ones, up to FB<i>
                fb_add.append((", ".join("FB%d" % j for j in range(len(fbp), int(key[2:]) + 1)), ftest_dict))
        # From the fewest terms to the most, like FD
        adding_rows += compare_with_row_above(sorted(fb_add, key=lambda row: row[0].count(',')),
                                              Ftest_dict['initial'], True)
        removing_rows += compare_with_row_above(sorted(fb_remove, key=lambda row: row[0].count(',')),
                                                Ftest_dict['initial'], False)

    print("F-test results")
    print("%42s %9s %5s %s" % ("", "Chi2", "NDOF", "Ftest"))
    report_ptest("initial", Ftest_dict['initial'])
    for heading, rows, adding in (("Adding parameters (*** = worth adding):", adding_rows, True),
                                  ("Removing parameters (*** = worth keeping):", removing_rows, False)):
        if rows:
            print(heading)
        for label, ftest_dict in rows:
            report_ptest(label, ftest_dict, adding, alpha_add, alpha_remove)
    if any(Ftest_dict[action].get(key) for action in ('Add', 'Remove') for key in ('FD', 'DM')) or Ftest_dict.get('FB'):
        print("Note: each FD, FB and DM row is compared with the row above it (the first with the initial model).\n"
              "All other rows are compared with the initial model.")
