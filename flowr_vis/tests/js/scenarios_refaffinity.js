// The reference ligand's two affinity numbers, as BEHAVIOUR: which chip the
// reference card draws, which lines the Affinity view's banner states, and when
// a parked plot has to be redrawn.
//
// Everything here is about one risk: the experimental value from the uploaded
// SDF and the model's own prediction are DIFFERENT QUANTITIES, and showing
// either as the other -- or showing a prediction that belongs to another
// molecule or another checkpoint -- is worse than showing nothing. A
// source-level test cannot see any of that, because it is all in which string
// comes out for which state.
//
// Each scenario is written to FAIL if the rule it is about is removed from
// app.js, and test_js_scenarios.py's MUTATIONS table checks those removals
// explicitly. Keep that table in step.
const { sandbox, ctx, vm, elFor } = require('./harness.js');
const run = (code) => vm.runInContext(code, ctx);

let fails = 0;
const ok = (cond, name, extra) => {
    if (cond) console.log('  PASS', name);
    else { console.log('  FAIL', name, extra === undefined ? '' : JSON.stringify(extra)); fails++; }
};

/** Four predicted values, as the worker reports them. */
const PRED = {
    status: 'ok',
    values: { pic50: 7.12, pki: 6.80, pkd: 7.00, pec50: 6.40 },
    detail: null,
    round: 2,
};

/** An experimental pKd, as crawl_sdf_affinity() reports one. */
const EXP = {
    p_label: 'pKd', p_value: 8.1, raw_tag: 'Kd (nM)',
    raw_value: 7.9, assay_type: 'Kd', unit: 'nM',
};

/** A generated round whose molecules carry all four predicted affinities. */
const RESULTS = [
    { properties: { pic50: 7.5, pki: 6.9, pkd: 7.2, pec50: 6.5 } },
    { properties: { pic50: 6.1, pki: 5.9, pkd: 6.0, pec50: 5.5 } },
    { properties: { pic50: 7.12, pki: 6.8, pkd: 7.0, pec50: 6.4 } },
];

/**
 * Put the page into a state and return the reference card's affinity row.
 *
 * `results` decides _resultsCtx (which affinity types this run produced and
 * therefore which one a card leads with), so the predicted chip's label is a
 * consequence of the molecules on screen and not of anything set here.
 */
function cardRow({ pred = null, exp = null, results = RESULTS, sort = null } = {}) {
    sandbox.state = sandbox.state || {};
    run('state.ligandData = ' + JSON.stringify({ ref_affinity: exp, ref_pred_affinity: pred }) + ';');
    run('_syncResultsCtx(' + JSON.stringify(results) + ');');
    run('_resultsView = { sort: ' + JSON.stringify(sort) + ", filter: 'all' };");
    return run('_refCardAffHtml()');
}

/** The chips, split so an assertion can talk about one of them. */
const chips = (html) => (html.match(/<span class="rc-aff-item"[\s\S]*?<\/span><\/span>/g) || []);

console.log('\nR1. both numbers, each labelled for what it is');
{
    const html = cardRow({ pred: PRED, exp: EXP });
    ok(/>7\.12<\/b><span>pIC50 pred\.</.test(html),
       "the model's prediction is shown and called a prediction", html);
    ok(/>8\.10<\/b><span>pKd exp\.</.test(html),
       'the measured value is shown and called a measurement', html);
    ok(chips(html).length === 2, 'as two separate groups, not one run-on string',
       chips(html).length);
    ok(html.indexOf('pred.') < html.indexOf('exp.'),
       'prediction first: it is the one comparable with the molecules beside it');
}

console.log('\nR2. a predicted pIC50 is never dressed up as the measured pKd');
{
    // The failure this guards is subtle and total: one number labelled with the
    // other's assay type. Neither label may appear without its own value.
    const html = cardRow({ pred: PRED, exp: EXP });
    ok(!/>7\.12<\/b><span>pKd/.test(html), 'the prediction does not take the SDF tag label');
    ok(!/>8\.10<\/b><span>pIC50/.test(html), 'and the measurement does not take pIC50');
    ok(!/7\.12[\s\S]*exp\.<\/span><\/span>\s*$/.test(chips(html)[0] || ''),
       'nor is the prediction marked exp.');
}

console.log('\nR3. the prediction names the type the cards are leading with');
{
    // Not a choice made in the card: the model predicts all four, and picking
    // one while the molecules lead with another puts two different heads'
    // numbers side by side.
    const dflt = cardRow({ pred: PRED, exp: EXP });
    ok(/pIC50 pred\./.test(dflt), 'pIC50 by default (the first type the run produced)');

    const sortedByPkd = cardRow({ pred: PRED, exp: EXP, sort: 'aff:pkd' });
    ok(/>7\.00<\/b><span>pKd pred\./.test(sortedByPkd),
       'sorting the list by pKd moves the reference chip to the pKd head', sortedByPkd);
    ok(!/pIC50 pred\./.test(sortedByPkd), 'and it does not keep the old one too');
}

console.log('\nR4. a model with no affinity head SAYS so');
{
    const html = cardRow({
        pred: { status: 'unsupported', values: null, detail: 'no head' },
        exp: EXP,
        results: [{ properties: { qed: 0.6 } }],
    });
    ok(/pred\. n\/a/.test(html), 'a dash and "n/a", never a blank and never a zero', html);
    ok(/does not predict affinity/.test(html),
       'and the reason is on the chip, where the user can read it', html);
    ok(!/>0\.00</.test(html), 'no fabricated 0.00');
    ok(/8\.10<\/b><span>pKd exp\./.test(html),
       'the measured value is still shown: it does not depend on the model');
}

console.log('\nR5. scoring that failed is distinguished from a model that cannot');
{
    const html = cardRow({
        pred: { status: 'failed', values: null, detail: 'pocket too small' },
        exp: EXP,
    });
    ok(/pred\. failed/.test(html), 'called a failure, not an absence', html);
    ok(/pocket too small/.test(html), "with the worker's own reason", html);
    ok(/did not affect the/.test(html),
       'and it says the molecules were not affected, because they were not', html);
}

console.log('\nR6. before the first Generate the card says nothing at all');
{
    // No prediction has been attempted and the molecules are not on screen, so
    // two dashes would assert an absence nobody has checked.
    const html = cardRow({ pred: null, exp: null, results: [{ properties: { qed: 0.6 } }] });
    ok(html === '', 'the row is empty, so `.rc-aff:empty` hides it', html);
}

console.log('\nR7. a reference with no SDF tag, once there IS a prediction');
{
    const html = cardRow({ pred: PRED, exp: null });
    ok(/7\.12<\/b><span>pIC50 pred\./.test(html), 'the prediction is shown', html);
    ok(/exp\. n\/a/.test(html), 'and the missing measurement is stated, not hidden', html);
    ok(/no recognised affinity tag/.test(html), 'with why', html);
}

console.log('\nR8. only a dict with a status is believed');
{
    // The value can arrive from a session FILE, which is user-supplied.
    for (const junk of ['7.4', 7.4, [], {}, true, null, { values: { pic50: 7 } }]) {
        run('state.ligandData = { ref_affinity: null, ref_pred_affinity: '
            + JSON.stringify(junk) + ' };');
        ok(run('_refPredAffinity()') === null,
           `junk in ref_pred_affinity is ignored: ${JSON.stringify(junk)}`);
    }
    run('state.ligandData = { ref_pred_affinity: ' + JSON.stringify(PRED) + ' };');
    ok(run("_refPredValue('pic50')") === 7.12, 'and a real one reads back');
    ok(run("_refPredValue('nonsense')") === null, 'an unknown key is null, not NaN');
    run('state.ligandData = { ref_pred_affinity: { status: "failed", values: { pic50: 9 } } };');
    ok(run("_refPredValue('pic50')") === null,
       'a value carried alongside a non-ok status is NOT read as a prediction');
}

/** Two rounds on one plot: round 1 from an earlier model, round 2 from this one. */
const TWO_ROUNDS = [
    { iteration: 0, values: [9.9, 9.8, 9.7], labels: [], indices: [0, 1, 2] },
    { iteration: 1, values: [7.5, 6.1, 7.12], labels: [], indices: [3, 4, 5] },
];

/** Render the banner for `data` with `pred` on the page, and return its HTML. */
function banner(key, data, exp, pred) {
    const refInfo = elFor('#affinity-ref-info-' + key);
    run('state.ligandData = { ref_affinity: ' + JSON.stringify(exp)
        + ', ref_pred_affinity: ' + JSON.stringify(pred) + ' };');
    sandbox.__data = data;
    sandbox.__refInfo = refInfo;
    run('_renderAffinityRefBanner(__refInfo, __data, ' + JSON.stringify(exp)
        + ', _refPredAffinity())');
    return refInfo;
}

console.log('\nR9. the Affinity view banner states both, and counts what beat the prediction');
{
    const data = { affinity_types: ['pic50'], distributions: { pic50: TWO_ROUNDS } };
    const refInfo = banner('r9', data, EXP, PRED);
    const html = refInfo.innerHTML;
    ok(/Reference, predicted:<\/strong> pIC50 = 7\.12/.test(html),
       'the prediction, named as one', html);
    ok(/Reference, measured:<\/strong> pKd = 8\.10/.test(html),
       'the measurement, named as one', html);
    ok((html.match(/affinity-ref-line/g) || []).length === 2,
       'on two lines, so they cannot be read as one statement');
    // Round 1's three molecules all score 9.7+, so a count across BOTH rounds
    // would be 5 of 6. The reference was scored by the round-2 model, so only
    // round 2's three molecules are a like-for-like comparison.
    ok(/2 of 3 molecules in round 2 score at or above it/.test(html),
       'and counts only the round whose model scored the reference', html);
    ok(/by the model that ran round 2/.test(html),
       'naming that round, so the user knows which model the baseline is from', html);
    ok(/indicative, not calibrated/.test(html),
       'with the comparability caveat stated, not implied away', html);
    ok(refInfo.classList.contains('hidden') === false, 'the banner is shown');
}

console.log('\nR9a. a prediction whose round is not on the plot is not counted at all');
{
    // The round-3 model scored the reference; the plot shows rounds 1 and 2,
    // both from different models. There is no honest count to give.
    const data = { affinity_types: ['pic50'], distributions: { pic50: TWO_ROUNDS } };
    const html = banner('r9a', data, null, { ...PRED, round: 3 }).innerHTML;
    ok(/pIC50 = 7\.12/.test(html), 'the value is still stated', html);
    ok(/not on this plot, so no count is shown/.test(html),
       'but no molecules are counted against it', html);
    ok(!/score at or above it/.test(html), 'and no count is invented', html);
}

console.log('\nR9b. the banner says nothing when there is nothing to say');
{
    const refInfo = elFor('#affinity-ref-info2');
    run('state.ligandData = { ref_affinity: null, ref_pred_affinity: null };');
    sandbox.__refInfo2 = refInfo;
    run('_renderAffinityRefBanner(__refInfo2, { affinity_types: ["pic50"], distributions: {} }, null, null)');
    ok(refInfo.innerHTML === '', 'empty');
    ok(refInfo.classList.contains('hidden'), 'and hidden, not an empty box');
}

console.log('\nR9c. a model with no head explains the missing line');
{
    const refInfo = elFor('#affinity-ref-info3');
    sandbox.__refInfo3 = refInfo;
    run('_renderAffinityRefBanner(__refInfo3, { affinity_types: ["pic50"], distributions: {} }, null,'
        + ' { status: "unsupported", values: null, detail: "x" })');
    ok(/does not predict affinity/.test(refInfo.innerHTML),
       'the banner says why, rather than leaving a plot with no reference line unexplained',
       refInfo.innerHTML);
}

console.log('\nR10. a parked plot is redrawn when the reference changes under it');
{
    // Set-as-Reference changes neither the job, the round, the molecule count,
    // the selection nor the affinity type, so without the reference in the stamp
    // the next tab press handed back a plot with the PREVIOUS reference's line.
    sandbox.__qsa = () => [];
    run('state.jobId = "AAA"; state.iterationIdx = 1; state.generatedResults = '
        + JSON.stringify(RESULTS) + ';');
    run('state.ligandData = { smiles_noH: "c1ccccc1", ref_pred_affinity: '
        + JSON.stringify(PRED) + ' };');
    const before = run('_analysisStamp()');
    run('state.ligandData = { smiles_noH: "CCO", ref_pred_affinity: '
        + JSON.stringify(PRED) + ' };');
    const afterSwap = run('_analysisStamp()');
    ok(before !== afterSwap, 'a different reference molecule is a different plot',
       [before, afterSwap]);

    run('state.ligandData = { smiles_noH: "c1ccccc1", ref_pred_affinity: '
        + JSON.stringify(PRED) + ' };');
    ok(run('_analysisStamp()') === before, 'and the same one is the same plot');

    run('state.ligandData.ref_pred_affinity = null;');
    ok(run('_analysisStamp()') !== before,
       'clearing the prediction (a checkpoint swap) also invalidates the plot',
       run('_analysisStamp()'));
}

// Wrapped in an async IIFE, because these drive async page functions and a
// top-level await would make node load this CommonJS file as ESM.
(async () => {
    // ───────────────────────────────────────────────────────────────────────────
    //  The WIRING, driven through the real functions.
    //
    //  Everything above calls a render helper directly, which proves the helper and
    //  nothing else: a mutant that deleted the CALL -- the per-round stamp in
    //  startGeneration, the invalidation in confirmLoadCheckpoint, the banner call
    //  in _renderAffinityPlots -- passed every one of them. These scenarios drive
    //  startGeneration, confirmLoadCheckpoint, _pollActiveLearning, setAsReference,
    //  _selectConformer, _renderAffinityPlots and the session round trip as the page
    //  does, with a stubbed fetch, and assert on what is left on state afterwards.
    // ───────────────────────────────────────────────────────────────────────────

    /** A JSON Response, as authFetch's callers expect one. */
    const J = (status, body) => new sandbox.Response(JSON.stringify(body),
        { status, headers: { 'Content-Type': 'application/json' } });

    /** A live SBDD page: protein, a reference carrying `pred`, one round on screen. */
    function livePage({ pred = PRED } = {}) {
        sandbox.__pred = pred;
        run(`
            state.jobId = 'AAA';
            state.workflowType = 'sbdd';
            state.pocketOnlyMode = false; state.lbddScratchMode = false;
            state._generating = false;
            state.genMode = 'denovo';
            state.proteinData = { filename: 'p.pdb' };
            state.ligandData = {
                filename: 'ref.sdf', smiles: 'c1ccccc1', smiles_noH: 'c1ccccc1',
                atoms: [], ref_affinity: null, ref_pred_affinity: __pred,
            };
            state.generatedResults = [{ id: 0, smiles: 'CCO', sdf: 'SDF', properties: { pic50: 7.5 } }];
            state.allGeneratedResults = [];
            state.iterationIdx = 1;
            state.fixedAtoms = new Set();
            state.heavyAtomMap = new Map();
            state.generatedModel = null; state.ligandModel = null;
            state.originalLigand = null;
            state._alFinetuned = false; state._alRound = 0;
            state.viewer = { removeModel() {}, render() {}, zoomTo() {}, setStyle() {},
                             setClickable() {}, setHoverable() {}, removeAllShapes() {},
                             addModel() { return { setStyle() {}, hide() {}, show() {} }; } };
        `);
    }

    /** A /generate + /job reply pair; `refPred` is what the worker reports. */
    function genFetch(refPred) {
        return async (url) => {
            if (url.includes('/generate')) return J(200, { ok: true });
            if (url.includes('/job/')) return J(200, {
                status: 'completed', progress: 100, n_generated: 1, elapsed_time: 1,
                mode: 'flowr', metrics: [], warnings: [], used_optimization: false,
                results: [{ id: 0, smiles: 'CCO', properties: { pic50: 7.5 } }],
                ref_pred_affinity: refPred,
            });
            return J(200, {});
        };
    }

    console.log('\nR11. a finished run stamps the prediction with the round it belongs to');
    {
        livePage({ pred: null });
        sandbox.fetch = genFetch({ status: 'ok', values: { pic50: 7.12 }, detail: null });
        await run('startGeneration()');
        const rp = run('state.ligandData.ref_pred_affinity');
        ok(rp?.status === 'ok', 'the worker’s value is kept', rp);
        // iterationIdx was 1 and the run makes it 2, which is the label the card and
        // the banner print. Off by one and the banner credits the wrong model.
        ok(rp?.round === 2, 'stamped with the round the user sees, not the one before it', rp);
    }

    console.log('\nR12. a reference replaced mid-run does NOT inherit the old one’s number');
    {
        // The blocker. "Set as Reference" is live during a run (_freezeSidebar only
        // freezes #setup-pane, and that button is in #results-panel), so the object
        // state.ligandData points at can be a different molecule by the time the
        // reply lands. Stamping it there attributes one compound's affinity to
        // another -- and labels it with the round that just finished.
        livePage({ pred: null });
        sandbox.fetch = genFetch({ status: 'ok', values: { pic50: 9.99 }, detail: null });
        const p = run('startGeneration()');
        run("state.ligandData = { filename: 'new.sdf', smiles: 'CCN', smiles_noH: 'CCN', atoms: [], ref_affinity: null };");
        await p;
        ok(!run('state.ligandData.ref_pred_affinity'),
           'the new reference carries no prediction at all',
           run('state.ligandData.ref_pred_affinity'));
        ok(run('state.ligandData.filename') === 'new.sdf', 'and it really is the new one');
    }

    console.log('\nR13. a round that reports nothing clears what the last one left');
    {
        // An LBDD round, or a de novo one, scores no reference. Keeping the previous
        // round's number would present it as this round's.
        livePage({ pred: PRED });
        sandbox.fetch = genFetch(null);
        await run('startGeneration()');
        ok(run('state.ligandData.ref_pred_affinity') === null,
           'the stale value is gone, not carried forward',
           run('state.ligandData.ref_pred_affinity'));
    }

    console.log('\nR14. swapping the checkpoint by hand drops it, and clears the card');
    {
        livePage({ pred: PRED });
        const affEl = elFor('#ref-card-aff');
        affEl.innerHTML = 'STALE';
        sandbox.fetch = async () => J(200, { name: 'other.ckpt' });
        await run("confirmLoadCheckpoint('/ckpts/other.ckpt')");
        ok(run('state.ligandData.ref_pred_affinity') === null,
           'the number is not attributed to a model the user has stopped running',
           run('state.ligandData.ref_pred_affinity'));
        ok(affEl.innerHTML !== 'STALE',
           'and the card is redrawn, not left showing it until the next round');
    }

    console.log('\nR15. a finished finetune drops it too');
    {
        livePage({ pred: PRED });
        const affEl = elFor('#ref-card-aff');
        affEl.innerHTML = 'STALE';
        sandbox.fetch = async () => J(200, {
            status: 'completed', finetuned_ckpt_path: '/x/ft.ckpt', progress: 100,
            metrics: {}, logs: [],
        });
        await run('_pollActiveLearning()');
        ok(run('state._alFinetuned') === true, 'the finetune is recorded');
        ok(run('state.ligandData.ref_pred_affinity') === null,
           'and the prediction from the PREVIOUS model is dropped',
           run('state.ligandData.ref_pred_affinity'));
        ok(affEl.innerHTML !== 'STALE', 'with the card redrawn');
    }

    console.log('\nR16. Set-as-Reference does not carry the old reference’s number over');
    {
        livePage({ pred: PRED });
        sandbox.fetch = async (url) => {
            if (url.includes('/set-reference/')) return J(200, {
                job_id: 'AAA', filename: 'reference_ligand.sdf', smiles: 'CCO',
                smiles_noH: 'CCO', sdf_data: 'SDF', atoms: [], ref_affinity: null,
                ref_properties: {},
            });
            return J(200, {});
        };
        await run('setAsReference(0)');
        ok(!run('state.ligandData.ref_pred_affinity'),
           'a different molecule starts with no prediction',
           run('state.ligandData.ref_pred_affinity'));
    }

    console.log('\nR17. picking another conformer does not carry it over either');
    {
        // The server rewrites the SAME filename in place here, so nothing downstream
        // can tell the molecule changed by looking at the path.
        livePage({ pred: PRED });
        run("state._conformerJobId = 'AAA';");
        sandbox.fetch = async () => J(200, {
            job_id: 'AAA', filename: 'reference_ligand.sdf', smiles: 'CCO',
            smiles_noH: 'CCO', sdf_data: 'SDF', atoms: [], ref_affinity: null,
        });
        await run("_selectConformer('AAA', 1, [{}, {}])");
        ok(!run('state.ligandData.ref_pred_affinity'),
           'a new conformer starts with no prediction',
           run('state.ligandData.ref_pred_affinity'));
    }

    console.log('\nR18. the prediction survives a save and reload');
    {
        livePage({ pred: PRED });
        const payload = run('_buildSessionPayload()');
        ok(payload.ligand?.refPredAffinity?.status === 'ok',
           'it is written into the session file', payload.ligand?.refPredAffinity);
        ok(payload.ligand?.refPredAffinity?.round === 2,
           'with its round, or the restored banner credits the wrong model');

        run('state.ligandData = null;');
        sandbox.__lig = { ...payload.ligand, atoms: [] };
        run("_restoreLigandUI(__lig, 'BBB')");
        const rp = run('state.ligandData.ref_pred_affinity');
        ok(rp?.status === 'ok' && rp.values?.pic50 === 7.12 && rp.round === 2,
           'and it is read back whole, so a reloaded session is not blank', rp);
    }

    // ── The plot itself ──
    const plots = [];
    sandbox.Plotly = { purge() {}, newPlot(id, traces, layout) { plots.push({ id, traces, layout }); } };

    /** Draw the pIC50 plot for `rounds` and return its captured layout. */
    function plot(rounds, { exp = null, pred = PRED } = {}) {
        plots.length = 0;
        elFor('#affinity-plot-container').innerHTML = '';
        elFor('#affinity-plot-container')._children.length = 0;
        run('state.ligandData = { ref_affinity: ' + JSON.stringify(exp)
            + ', ref_pred_affinity: ' + JSON.stringify(pred) + ' };');
        sandbox.__pd = {
            affinity_types: ['pic50'],
            distributions: { pic50: rounds },
            ref_affinity: exp,
        };
        run('_renderAffinityPlots(__pd)');
        return plots[0]?.layout || { shapes: [], annotations: [] };
    }

    console.log('\nR19. the predicted line is drawn, labelled, and only over its own round');
    {
        const layout = plot(TWO_ROUNDS);
        const pred = layout.annotations.filter(a => /^Ref pred:/.test(a.text || ''));
        ok(pred.length === 1, 'exactly one predicted annotation', layout.annotations.map(a => a.text));
        ok(pred[0].text === 'Ref pred: 7.12', 'carrying the predicted value', pred[0].text);
        // PRED.round is 2, which is TWO_ROUNDS[1] -- category position 1.
        ok(pred[0].xref === 'x' && pred[0].x === 0.5,
           'pinned to round 2’s violin, not to the plot edge', [pred[0].xref, pred[0].x]);
        const line = layout.shapes.find(sh => sh.y0 === 7.12);
        ok(!!line, 'and a line at that value', layout.shapes);
        ok(line.xref === 'x' && line.x0 === 0.5 && line.x1 === 1.5,
           'spanning round 2 only: rounds 1 and 2 came from different models',
           line && [line.xref, line.x0, line.x1]);
    }

    console.log('\nR20. the predicted line follows the plotted type, not the sorted one');
    {
        // The plot is pIC50; a list sorted by pKd must not move a pKd number onto it.
        run("_resultsView = { sort: 'aff:pkd', filter: 'all' };");
        const layout = plot([TWO_ROUNDS[1]]);
        const pred = layout.annotations.filter(a => /^Ref pred:/.test(a.text || ''));
        ok(pred.length === 1 && pred[0].text === 'Ref pred: 7.12',
           'the pIC50 value is drawn on the pIC50 plot (pKd is 7.00)', pred.map(a => a.text));
        run("_resultsView = { sort: null, filter: 'all' };");
    }

    console.log('\nR21. a prediction whose round is not on the plot draws no line');
    {
        const layout = plot(TWO_ROUNDS, { pred: { ...PRED, round: 3 } });
        ok(!layout.annotations.some(a => /^Ref pred:/.test(a.text || '')),
           'no annotation', layout.annotations.map(a => a.text));
        ok(!layout.shapes.some(sh => sh.y0 === 7.12),
           'and no line: a baseline over two other models’ rounds asserts nothing true',
           layout.shapes);
    }

    console.log('\nR22. the measured line stays off a plot of a different assay');
    {
        // EXP is a pKd. Drawing it across a pIC50 distribution asserts an
        // equivalence nobody measured, and the two annotations must not be swapped.
        const layout = plot([TWO_ROUNDS[1]], { exp: EXP });
        ok(!layout.annotations.some(a => /^Ref exp:/.test(a.text || '')),
           'the pKd measurement is not drawn on the pIC50 plot',
           layout.annotations.map(a => a.text));
        ok(layout.annotations.some(a => a.text === 'Ref pred: 7.12'),
           'while the prediction, which exists for every type, is');

        const onKd = plot([TWO_ROUNDS[1]], { exp: { ...EXP, p_label: 'pIC50' } });
        const exp = onKd.annotations.filter(a => /^Ref exp:/.test(a.text || ''));
        ok(exp.length === 1 && exp[0].text === 'Ref exp: 8.10',
           'and it IS drawn, named as a measurement, on the plot of its own type',
           onKd.annotations.map(a => a.text));
    }

    console.log('\nR23. the plot always draws the banner with it');
    {
        const refInfo = elFor('#affinity-ref-info');
        refInfo.innerHTML = '';
        plot([TWO_ROUNDS[1]], { exp: EXP });
        ok(/Reference, predicted:/.test(refInfo.innerHTML),
           'rendering the plots is what puts the reference banner above them',
           refInfo.innerHTML);
    }

    console.log('\nR24. the worker’s failure reason reaches the user, escaped');
    {
        const detail = '<img src=x onerror=alert(1)>';
        const html = cardRow({ pred: { status: 'failed', values: null, detail }, exp: null });
        ok(/failed/.test(html), 'the card says the scoring failed', html);
        ok(html.includes('&lt;img'), 'with the reason, HTML-escaped', html);
        ok(!html.includes('<img'), 'and not as live markup');

        const b = banner('r24', { affinity_types: ['pic50'], distributions: {} }, null,
                         { status: 'failed', values: null, detail }).innerHTML;
        ok(/scoring the reference failed/.test(b), 'the banner says so too', b);
        ok(b.includes('&lt;img') && !b.includes('<img'), 'also escaped', b);
    }

    console.log('\nR25. a quote in the SDF tag cannot break out of the chip’s title');
    {
        const html = cardRow({
            pred: PRED,
            exp: { ...EXP, raw_tag: '" onmouseover="alert(1)' },
        });
        ok(!/onmouseover="alert/.test(html), 'the attribute is escaped', html);
        ok(/&quot;/.test(html), 'as an entity', html);
    }

    console.log('\nR26. the chip’s tooltip says which model, which cutoff, and what the limit is');
    {
        const html = cardRow({ pred: { ...PRED, pocket_cutoff: 6 }, exp: null });
        ok(/round 2/.test(html), 'the round, so the model is identified', html);
        ok(/Pocket cut at 6/.test(html),
           'the pocket cutoff, which changes the number and is not 7 like the CLI protocol', html);
        ok(/indicative, not calibrated/.test(html),
           'and that it is not calibrated against the molecules beside it', html);
    }

    console.log('\nR27. the banner quotes the type the PLOT is of, not the sorted one');
    {
        // The two differ whenever the user sorts the list by one affinity and
        // picks another in the Affinity view's type selector. Reading the lead
        // key here put a pIC50 number under a "pKd = " label.
        run("_resultsView = { sort: 'aff:pic50', filter: 'all' };");
        run('_syncResultsCtx(' + JSON.stringify(RESULTS) + ');');
        const html = banner('r27',
            { affinity_types: ['pkd'], distributions: { pkd: [TWO_ROUNDS[1]] } },
            null, PRED).innerHTML;
        ok(/pKd = 7\.00/.test(html),
           "the plotted type's own value (pKd 7.00), not the sorted type's (pIC50 7.12)",
           html);
        ok(!/7\.12/.test(html), 'and the other number does not appear at all', html);
        run("_resultsView = { sort: null, filter: 'all' };");
    }

    console.log('\nR28. changing the sort re-headlines the reference card too');
    {
        // _applyResultsView() re-headlines every generated card with the sorted
        // affinity type. The reference card is in the same grid and is NOT one of
        // those cards, so without an explicit resync the molecules led with pKd
        // while the reference beside them still said pIC50 -- two different
        // heads' numbers presented as a comparison.
        const makeCard = (idx) => {
            const c = elFor('#card' + idx);
            c.dataset.idx = String(idx);
            c.parentElement = elFor('#results-list .current-round-body');
            return c;
        };
        const cards = [makeCard(0), makeCard(1)];
        elFor('#results-list .current-round-body').querySelectorAll = () => cards;

        run('state.ligandData = { ref_affinity: null, ref_pred_affinity: '
            + JSON.stringify(PRED) + ' };');
        run('state.generatedResults = ' + JSON.stringify(RESULTS.slice(0, 2)) + ';');
        run('_syncResultsCtx(' + JSON.stringify(RESULTS) + ');');

        const affEl = elFor('#ref-card-aff');
        run("_resultsView = { sort: 'aff:pic50', filter: 'all' }; _applyResultsView();");
        ok(/pIC50 pred\./.test(affEl.innerHTML),
           'sorted by pIC50, the reference leads with pIC50', affEl.innerHTML);
        run("_resultsView = { sort: 'aff:pkd', filter: 'all' }; _applyResultsView();");
        ok(/pKd pred\./.test(affEl.innerHTML),
           'sorted by pKd, it follows to pKd', affEl.innerHTML);
        ok(!/pIC50 pred\./.test(affEl.innerHTML),
           'and does not keep the old headline beside the new one', affEl.innerHTML);
        run("_resultsView = { sort: null, filter: 'all' };");
        elFor('#results-list .current-round-body').querySelectorAll = () => [];
    }

    console.log('\nR29. a VISIBLE affinity plot is redrawn when the model changes under it');
    {
        // The Affinity view is only checked for staleness when its tab is
        // pressed, so a plot already on screen kept its "by the model that ran
        // round 2" banner and its predicted line after the card beside it had
        // gone blank.
        livePage({ pred: PRED });
        run('__redrew = 0; showAffinityDistribution = () => { __redrew++; };');
        run("_activeViewerView = 'affinity';");
        run('_forgetRefPredAffinity();');
        ok(run('__redrew') === 1, 'the plot on screen is re-rendered', run('__redrew'));

        livePage({ pred: PRED });
        run("_activeViewerView = '3d';");
        run('_forgetRefPredAffinity();');
        ok(run('__redrew') === 1,
           'but a plot nobody is looking at is not refetched', run('__redrew'));
    }

    console.log('\nR30. Clear All drops the prediction, whose round no longer exists');
    {
        // The number is still the reference's and still this checkpoint's, but
        // it is stamped with a round that has just been deleted, and the card
        // keeps showing it next to an empty results panel.
        livePage({ pred: PRED });
        const affEl = elFor('#ref-card-aff');
        affEl.innerHTML = 'STALE';
        sandbox.fetch = async () => J(200, { status: 'cleared' });
        run('_executeClearAll();');
        ok(run('state.ligandData.ref_pred_affinity') === null,
           'the value goes with the rounds it was labelled by',
           run('state.ligandData.ref_pred_affinity'));
        ok(affEl.innerHTML !== 'STALE', 'and the card is redrawn');
    }

    console.log(fails === 0 ? '\nALL PASS' : `\n${fails} FAIL`);
    process.exit(fails ? 1 : 0);
})().catch((e) => {
    // A throw inside the IIFE would otherwise be an unhandled rejection,
    // which node reports on stderr while still exiting 0 -- a suite that
    // cannot fail is the thing this whole file exists to avoid.
    console.log('  FAIL the wiring scenarios threw', e && e.stack);
    process.exit(1);
});
