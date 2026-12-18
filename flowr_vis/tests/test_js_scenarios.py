"""Run the app.js behaviour scenarios in node, and check that they can fail.

Everything else that tests app.js in this directory reads its SOURCE: it checks
that a name is present, that a key is named by the function that restores it,
that a default is declared the same way in every entrypoint. That is the right
tool for a contract, and it is blind to behaviour. The forgotten-job recovery is
almost entirely behaviour -- which request waits for which, what state is left
behind when a rebuild is only partly possible, what the user is told -- so four
separate review rounds found defects in it that no source-level test could have
caught, and one review round found that deleting whole rules from app.js left
this suite green.

So the scenarios live in tests/js/ and run in node against a stubbed DOM (see
tests/js/harness.js for why a vm context and not jsdom). `node` is not a declared
dependency of this repo, so every test here skips without it rather than failing;
CI that wants these to run has to provide node.

What these scenarios can NOT see, and what still needs a browser: layout, CSS,
real events, the Mol* viewer, and anything about a file <input> that depends on
the browser's own behaviour (whether re-picking the same file fires `change` is
the live example -- app.js clears input.value so the answer stops mattering).

Two limits of the harness itself, both known and neither fixed:

* a scenario file reports its own result, so a section of one wrapped in
  `if (false)` would be invisible -- the runner checks the exit code and the
  "ALL PASS" line, which catches an early return, a mid-file throw and a file
  that never finishes, but not a block that was never meant to run. The
  mutation table below is the real defence: a rule nothing exercises shows up
  there as a surviving mutant.
* without `node` the whole JS layer becomes two silent skips. There is no
  check that makes that loud, because failing a suite for a missing optional
  tool would be worse; a CI run that cares has to assert node is present.

A note that belongs with the source-level tests too: the ast walker in
test_job_expiry.py sees CALLS, not reachability. A _get_user_job() call left
behind in a branch that can no longer run still satisfies it.
"""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
JS_DIR = HERE / "js"
APP_JS = HERE.parent / "frontend" / "app.js"
SCENARIOS = [
    "scenarios_recovery.js",
    "scenarios_fidelity.js",
    "scenarios_coverage.js",
    "scenarios_refaffinity.js",
]
NODE = shutil.which("node")
TIMEOUT = 120


def _run(scenario: str, app_js: Path | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if app_js is not None:
        env["FLOWR_APP_JS"] = str(app_js)
    return subprocess.run(
        [NODE, str(JS_DIR / scenario)],
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        cwd=JS_DIR,
        env=env,
    )


@unittest.skipIf(NODE is None, "node is not installed; these scenarios need it")
class ScenarioTests(unittest.TestCase):
    """Each file is one test, so a failure names the scenario that broke."""

    def test_scenarios_pass(self):
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                proc = _run(scenario)
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"{scenario} failed.\n--- stdout ---\n{proc.stdout}\n"
                    f"--- stderr ---\n{proc.stderr}",
                )
                self.assertIn("ALL PASS", proc.stdout, proc.stdout)

    def test_every_scenario_file_is_run(self):
        """A scenario file nobody runs is a file that rots."""
        on_disk = sorted(p.name for p in JS_DIR.glob("scenarios_*.js"))
        self.assertEqual(
            on_disk,
            sorted(SCENARIOS),
            "tests/js/ holds a scenarios_*.js that SCENARIOS does not list, so it "
            "is never run.",
        )


# (description, pattern, replacement) -- each deletes ONE rule from app.js.
# Every row is a defect a review round actually found in this file, so a row that
# survives means the fix for it is no longer protected by anything.
MUTATIONS = [
    (
        "the gate that refuses a run on a half-rebuilt session",
        r"    if \(_recoveryBlocks\(url, options\.body\)\) \{\n        console\.warn\(",
        "    if (false) {\n        console.warn(",
    ),
    (
        "the outbound gate on authFetch, so a run after a lossy recovery is refused",
        r"    const gated = await _gateRunStartingRequest\(url, options\);",
        "    const gated = { url, options };",
    ),
    (
        "the gate on the retry, so the recovery a 404 triggers is also checked",
        r"    const retry = await _gateRunStartingRequest\(\n"
        r"        _urlWithJobId\(url, jobIdAtIssue, newJobId\),\n"
        r"        \{ \.\.\.options, body: _bodyWithJobId\(options\.body, jobIdAtIssue, newJobId\) \},\n"
        r"    \);",
        "    const retry = {\n"
        "        url: _urlWithJobId(url, jobIdAtIssue, newJobId),\n"
        "        options: { ...options, body: _bodyWithJobId(options.body, jobIdAtIssue, newJobId) },\n"
        "    };",
    ),
    (
        "scoping the losses to the job they belong to",
        r"    if \(_jobRecoveredTo && state\?\.jobId !== _jobRecoveredTo\) return false;",
        "",
    ),
    (
        "telling the user a recovery was refused, and which refusal it was",
        r"    showStickyToast\(message, 'error'\);",
        "",
    ),
    (
        "distinguishing a rate-limited recovery from a dead server",
        r"    const message = status === 429",
        "    const message = false",
    ),
    (
        "the repair itself",
        r"losses = await _repairRecoveredJob\(goneJobId, newJobId, data\);",
        "losses = await Promise.resolve([]);",
    ),
    (
        "the recovery, entirely",
        r"const newJobId = await _jobIdReplacing\(jobIdAtIssue\);",
        "const newJobId = null;",
    ),
    (
        "the al_valid check that detects a dead finetuned checkpoint",
        r"data\?\.al_valid === false",
        "false",
    ),
    (
        "the gate's wait for a repair in flight",
        r"    if \(_repairInFlight\) await _repairInFlight;",
        "",
    ),
    (
        "the gate's re-addressing of a body built before the recovery",
        r"            body: _bodyWithJobId\(options\.body, _jobRecoveredFrom, _jobRecoveredTo\),",
        "            body: options.body,",
    ),
    (
        "a prior-centre loss not blocking a finetune",
        r"        runs: \['generate'\],\n        // Only a run that will READ the file\.",
        "        runs: ['generate', 'activeLearning'],\n        // Only a run that will READ the file.",
    ),
    (
        "a lost unsaved finetune being reported and not refused",
        r"    finetune: \{ runs: \[\] \},",
        "    finetune: { runs: ['generate', 'activeLearning'] },",
    ),
    (
        "a conformer loss not blocking a generation",
        r"        runs: \['selectConformer'\],\n        // Reachable, via the click's OWN 404\.",
        "        runs: ['selectConformer', 'generate', 'activeLearning'],\n"
        "        // Reachable, via the click's OWN 404.",
    ),
    (
        "reporting a conformer loss only for the job that just expired",
        r"if \(state\._conformerJobId === goneJobId\) \{",
        "if (state._conformerJobId && state._conformerJobId !== newJobId) {",
    ),
    (
        "clearing a loss once the user has put it back",
        r"    _jobRecoveredLosses\.delete\(kind\);",
        "",
    ),
    (
        "the per-entry marker that stops one ADMET model unblocking all of them",
        r"entry\.dataset\.modelLost = '1';",
        "",
    ),
    (
        "one toast for however many losses",
        r"const sentences = \[\.\.\.new Set\(losses\.map\(l => l\.message\)\)\];",
        "const sentences = losses.map(l => l.message);\n    losses.forEach(l => showToast(l.message, 'error'));",
    ),
    (
        "the sticky toast's exemption from the five-toast cap",
        r"const oldest = Array\.from\(existingToasts\)\.find\(el => !el\.dataset\.sticky\)\n            \|\| existingToasts\[0\];",
        "const oldest = existingToasts[0];",
    ),
    (
        "the loss report's stickiness",
        r"    toast\.dataset\.sticky = '1';",
        "",
    ),
    (
        "the gate's URL re-addressing",
        r"        url = _urlWithJobId\(url, _jobRecoveredFrom, _jobRecoveredTo\);",
        "",
    ),
    (
        "the report for a restore that answers without a job id",
        r"        _reportFailedRecovery\(status, 'it answered without a job id'\);",
        "",
    ),
    (
        "restoreSession() clearing the previous recovery's memo and losses",
        r"    _jobRecoveredLosses = new Map\(\);\n    await _registerRestoredCheckpoint\(\);",
        "    await _registerRestoredCheckpoint();",
    ),
    (
        "the prior centre only blocking a run that would read the file",
        r"            const mode = req && 'gen_mode' in req \? req\.gen_mode : state\?\.genMode;",
        "            const mode = 'fragment_growing';",
    ),
    (
        "the prior-centre rule reading the request instead of the live state",
        r"            if \(req && 'gen_mode' in req\) return !req\.prior_center_coords;",
        "            if (req && 'gen_mode' in req) return !state?._priorPlacedCenter;",
    ),
    (
        "the ADMET block lifting when the filter is off or its row is gone",
        r"            if \(filters\.length === 0\) return false;",
        "            if (filters.length === 0) return true;",
    ),
    (
        "the ADMET rule matching on the filter name and not on a rewritten URL",
        r"            return filters\.some\(f => lost\.has\(f\?\.name\)\);",
        "            return filters.some(f => !f?.model_url && lost.has(f?.name));",
    ),
    (
        "unresolved ADMET losses carried over when a session expires twice",
        r"    const carriedLosses = goneJobId === _jobRecoveredTo\n"
        r"        \? new Map\(\[\.\.\._jobRecoveredLosses\]\.map\(\(\[k, msgs\]\) => \[k, new Set\(msgs\)\]\)\)\n"
        r"        : new Map\(\);",
        "    const carriedLosses = new Map();",
    ),
    (
        "carrying over only the losses of the session the user is looking at",
        r"    const carriedLosses = goneJobId === _jobRecoveredTo\n"
        r"        \? new Map\(\[\.\.\._jobRecoveredLosses\]\.map\(\(\[k, msgs\]\) => \[k, new Set\(msgs\)\]\)\)\n"
        r"        : new Map\(\);",
        "    const carriedLosses = new Map([..._jobRecoveredLosses]);",
    ),
    (
        "one sticky message, however often a refused recovery is retried",
        r"    if \(already\) return already;",
        "",
    ),
    (
        "the numbered list that keeps two loss sentences readable",
        r"        list: many\n"
        r"            \? sentences\.map\(\(s, i\) => `\(\$\{i \+ 1\}\) \$\{s\}`\)\.join\(' '\)\n"
        r"            : \(sentences\[0\] \|\| ''\),",
        "        list: sentences.join(' '),",
    ),
    (
        "the refusal's number agreement at the lead-in and the closing clause",
        r"        parts: many \? 'parts of it' : 'part of it',\n"
        r"        those: many \? 'those' : 'that',",
        "        parts: 'part of it',\n        those: 'that',",
    ),
    (
        "quoting the property name the user typed, not a placeholder",
        r"                message: name\n"
        r'                    \? `the ADMET model for "\$\{name\}" was lost and has to '
        r'be uploaded again\.`',
        '                message: true\n'
        '                    ? `the ADMET model for "${name || \'a property\'}" was '
        'lost and has to be uploaded again.`',
    ),
    (
        "every sentence a kind was lost for, not just the last one",
        r"        _jobRecoveredLosses\.get\(kind\)\.add\(message\);",
        "        _jobRecoveredLosses.set(kind, new Set([message]));",
    ),
    (
        "re-reporting what is still outstanding and not only the fresh losses",
        r"    _reportRecoveryLosses\(_outstandingLossReport\(\)\);",
        "    _reportRecoveryLosses(losses);",
    ),
    (
        "the refusal naming every outstanding loss instead of citing a toast",
        r"            \+ `\$\{parts\} could not be rebuilt \u2014 \$\{list\}`\n"
        r"            \+ ` Put \$\{those\} back, then try again\.`",
        "            + 'part of it could not be rebuilt. Put back what the message '\n"
        "            + 'above says was lost, then try again.'",
    ),
    (
        "a fragment-COM centre not forgetting the prior-centre loss",
        r"    state\._priorPlacedCenter = \{ x: sx / n, y: sy / n, z: sz / n \};",
        "    state._priorPlacedCenter = { x: sx / n, y: sy / n, z: sz / n };\n"
        "    _recoveryLossFixed('priorCenter');",
    ),
    (
        "Reset not meaning \"accept the default prior centre\"",
        r"function resetPriorPosition\(\) \{\n    state\._priorPlacedCenter = null;",
        "function resetPriorPosition() {\n    state._priorPlacedCenter = null;\n"
        "    _recoveryLossFixed('priorCenter');",
    ),
    (
        "the sticky dedupe keying on the message and not merely on stickiness",
        r"        \.find\(el => el\.dataset\?\.sticky && el\.textContent === text\);",
        "        .find(el => el.dataset?.sticky);",
    ),
    (
        "the preference for the ranked list a session was saved with",
        r"if \(Array\.isArray\(current\) && current\.length > 0\) return current;",
        "",
    ),
    (
        "restoreSession() actually calling that rule",
        r"state\.generatedResults = _sessionCurrentResults\(session\.generation\);",
        "state.generatedResults = session.generation?.allGeneratedResults?.at(-1)?.results || [];",
    ),
    (
        "the Reset button after restoring a ranked session",
        r"        document\.getElementById\('rank-reset-btn'\)\n            \?\.classList\.toggle\('hidden', !_sessionIsRanked\(session\.generation\)\);",
        "",
    ),
    (
        "the AL poller's pinned job id",
        r"al-status/\$\{pollJobId\}",
        "al-status/${state.jobId}",
    ),
    (
        "the generation poller asking who replaced its job",
        r"const recovered = await _jobIdReplacing\(jobId\);",
        "const recovered = await _rematerializeJob(jobId);",
    ),
    (
        "the prior-centre re-upload's timeout",
        r"                skipJobRecovery: true,\n                // Bounded, like the restore POST itself\.(?:.|\n)*?signal: AbortSignal\.timeout\(RESTORE_REQUEST_TIMEOUT_MS\),\n",
        "                skipJobRecovery: true,\n",
    ),
    (
        "the ADMET re-upload's timeout",
        r"                    skipJobRecovery: true,\n                    // Bounded for the reason(?:.|\n)*?signal: AbortSignal\.timeout\(RESTORE_REQUEST_TIMEOUT_MS\),\n",
        "                    skipJobRecovery: true,\n",
    ),
    (
        "the restore POST's timeout",
        r"            signal: AbortSignal\.timeout\(RESTORE_REQUEST_TIMEOUT_MS\),",
        "",
    ),
    # ── The reference ligand's predicted affinity ──
    (
        'labelling the prediction as a prediction and not as the SDF measurement',
        r"                html: `<b>\$\{v\.toFixed\(2\)\}</b><span>\$\{escapeHtml\(_AFFINITY_LABELS\[key\] \|\| key\)\} pred\.</span>`,",
        "                html: `<b>${v.toFixed(2)}</b><span>${escapeHtml(_AFFINITY_LABELS[key] || key)} exp.</span>`,",
    ),
    (
        'the predicted chip naming the type the generated cards lead with',
        r"        const key = _refPredValue\(_leadAffKey\(\)\) !== null\n"
        r"            \? _leadAffKey\(\)\n"
        r"            : _AFF_KEYS\.find\(k => _fin\(rp\.values\?\.\[k\]\) !== null\);",
        "        const key = 'pic50';",
    ),
    (
        'saying so when the checkpoint has no affinity head',
        r"    \} else if \(rp\?\.status === 'unsupported'\) \{\n        chips\.push\(\{\n            html: '<b class=\"rc-na\">",
        "    } else if (false) {\n        chips.push({\n            html: '<b class=\"rc-na\">",
    ),
    (
        'refusing to read a value that came with a non-ok status',
        r"    return rp\?\.status === 'ok' \? _fin\(rp\.values\?\.\[key\]\) : null;",
        "    return _fin(rp?.values?.[key]);",
    ),
    (
        'the reference in the analysis stamp, so a parked plot is redrawn after a swap',
        r"    return \[state\.jobId \|\| '', state\.iterationIdx, \(state\.generatedResults \|\| \[\]\)\.length,\n"
        r"            sel, affType, ref, refPred\]\.join\(':'\);",
        "    return [state.jobId || '', state.iterationIdx, (state.generatedResults || []).length,\n"
        "            sel, affType].join(':');",
    ),
    (
        "the banner's two statements being two statements",
        r"                    \$\{lines\.map\(l => `<div class=\"affinity-ref-line\">\$\{l\}</div>`\)\.join\(''\)\}",
        "                    ${lines.join(' ')}",
    ),
    (
        'the count of molecules that beat the predicted reference',
        r"v >= predVal\)\.length\} of `",
        "v > predVal).length} of `",
    ),
    # ── Which round the prediction belongs to (the cross-model trap) ──
    (
        'counting only the round whose model scored the reference',
        r"        const values = idx === -1 \? \[\] : \(rounds\[idx\]\.values \|\| \[\]\);",
        "        const values = rounds.flatMap(r => r.values || []);",
    ),
    (
        "drawing the predicted line over its own round's violin only",
        r"        const refPredIdx = _refPredRoundIdx\(rounds, refPred\);",
        "        const refPredIdx = 0;",
    ),
    (
        'refusing to locate an unstamped prediction among several rounds',
        r"    return rounds\.length === 1 \? 0 : -1;",
        "    return 0;",
    ),
    (
        "the pocket cutoff the reference was scored at, in the card's tooltip",
        r"                    \+ \(_fin\(rp\.pocket_cutoff\) !== null\n(?:.|\n)*?\n                        : ''\)",
        "                    + ''",
    ),
    (
        'the comparability caveat on the card tooltip',
        r"                    \+ 'Scored on the uploaded pose, not at the end of a '(?:.|\n)*?indicative, not calibrated\.',",
        "                    + '',",
    ),
    (
        'the comparability caveat on the banner',
        r"            \+ `<span class=\"affinity-ref-raw\">Same model, pocket and affinity`(?:.|\n)*?indicative, not calibrated\.</span>`",
        "            + ''",
    ),
    # ── The wiring: who writes the value, and who clears it ──
    (
        'stamping the prediction onto the reference at all',
        r"        _stampRefPredAffinity\(ligandAtSubmit, data\.ref_pred_affinity, state\.iterationIdx\);",
        "",
    ),
    (
        'the round stamp',
        r"        \? \{ \.\.\.refPred, round \}",
        "        ? { ...refPred }",
    ),
    (
        'the round stamp being the round the user sees',
        r"        _stampRefPredAffinity\(ligandAtSubmit, data\.ref_pred_affinity, state\.iterationIdx\);",
        "        _stampRefPredAffinity(ligandAtSubmit, data.ref_pred_affinity, state.iterationIdx - 1);",
    ),
    (
        'clearing the previous round when this one reports nothing',
        r"        : null;\n    return true;",
        "        : state.ligandData.ref_pred_affinity;\n    return true;",
    ),
    (
        'the identity check that stops a replaced reference inheriting the number',
        r"    if \(!ligandAtSubmit \|\| state\.ligandData !== ligandAtSubmit\) return false;",
        "    if (!state.ligandData) return false;",
    ),
    (
        'dropping the prediction when the checkpoint is swapped by hand',
        r"        // A hand-picked checkpoint: same reasoning as the finetune above\.\n"
        r"        _forgetRefPredAffinity\(\);",
        "        // A hand-picked checkpoint: same reasoning as the finetune above.",
    ),
    (
        'dropping it when a finetune produces a new model',
        r"                // same to its copy \(_drop_ref_pred_affinity\)\.\n"
        r"                _forgetRefPredAffinity\(\);",
        "                // same to its copy (_drop_ref_pred_affinity).",
    ),
    (
        'redrawing the card and any visible plot when the prediction is dropped',
        r"    state\.ligandData\.ref_pred_affinity = null;\n"
        r"    _showRefLigandCard\(\);\n"
        r"    if \(_activeViewerView === 'affinity' && state\.generatedResults\?\.length\) \{\n"
        r"        showAffinityDistribution\(\);\n    \}",
        "    state.ligandData.ref_pred_affinity = null;",
    ),
    (
        'the reference card following the sort the molecules were re-headlined with',
        r"    // molecules it is being compared with\. See _syncRefCardAff\(\)\.\n"
        r"    _syncRefCardAff\(\);",
        "    // molecules it is being compared with. See _syncRefCardAff().",
    ),
    (
        'dropping it when every round it could be labelled by is deleted',
        r"    // does the same to the server's copy\.\n    _forgetRefPredAffinity\(\);",
        "    // does the same to the server's copy.",
    ),
    (
        'writing the prediction into the session file',
        r"            refPredAffinity: state\.ligandData\.ref_pred_affinity \|\| null,",
        "            refPredAffinity: null,",
    ),
    (
        'reading it back out of one',
        r"        ref_pred_affinity: ligand\.refPredAffinity \|\| null,",
        "        ref_pred_affinity: null,",
    ),
    (
        'the banner calling the experimental value measured',
        r"            `<strong>Reference, measured:</strong> \$\{escapeHtml\(refAff\.p_label\)\} = \$\{refAff\.p_value\.toFixed\(2\)\}`",
        "            `<strong>Reference:</strong> ${escapeHtml(refAff.p_label)} = ${refAff.p_value.toFixed(2)}`",
    ),
    (
        'the card staying silent until something has actually been checked',
        r"    \} else if \(_resultsCtx\.hasAff \|\| rp\) \{",
        "    } else if (true) {",
    ),
]



@unittest.skipIf(NODE is None, "node is not installed; these scenarios need it")
class MutationTests(unittest.TestCase):
    """Delete a rule from app.js; at least one scenario must notice."""

    @classmethod
    def setUpClass(cls):
        cls.source = APP_JS.read_text()

    def test_every_rule_is_actually_covered(self):
        for description, pattern, replacement in MUTATIONS:
            with self.subTest(rule=description):
                mutated, n = re.subn(pattern, replacement, self.source, count=1)
                self.assertEqual(
                    n,
                    1,
                    f"the pattern for {description!r} no longer matches app.js, so "
                    "this mutation tests nothing. Re-point it at whatever the rule "
                    "looks like now, or delete the row if the rule is gone on "
                    "purpose.",
                )
                with tempfile.TemporaryDirectory() as tmp:
                    mutant = Path(tmp) / "app.js"
                    mutant.write_text(mutated)
                    outputs = []
                    for scenario in SCENARIOS:
                        proc = _run(scenario, app_js=mutant)
                        outputs.append(f"--- {scenario} ---\n{proc.stdout}{proc.stderr}")
                        if proc.returncode != 0:
                            break
                    else:
                        self.fail(
                            f"removing {description} from app.js left every scenario "
                            "green, so nothing covers it.\n" + "\n".join(outputs)
                        )


if __name__ == "__main__":
    unittest.main()
