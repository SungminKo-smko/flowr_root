// The behaviour of the forgotten-job recovery that no source-level test can see:
// the repair barrier, the restore-from-file preference, the loss report's
// lifetime, and what each poller says when another request got there first.
//
// Each scenario is written to FAIL if the rule it is about is removed from
// app.js, and test_js_scenarios.py's MUTATIONS table checks every one of those
// removals explicitly. Keep that table in step: a rule added here without a row
// there is a rule nothing proves is covered.
const { sandbox, ctx, vm, toasts, elFor, makeEl } = require('./harness.js');
const run = (code) => vm.runInContext(code, ctx);

let fails = 0;
const ok = (cond, name, extra) => {
    if (cond) console.log('  PASS', name);
    else { console.log('  FAIL', name, extra === undefined ? '' : JSON.stringify(extra)); fails++; }
};
const jsonResp = (status, body) => new sandbox.Response(JSON.stringify(body), {
    status, headers: { 'Content-Type': 'application/json' } });
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

/**
 * A server where the prior-centre re-upload can be made SLOW, which is what
 * opens the window F2 is about.
 */
// `live` starts EMPTY: job AAA having been swept is the premise of every
// scenario here, so any request naming it 404s with the detail the client keys on.
function makeServer({ nextId = 'BBB', alValid = true, uploadDelayMs = 0, uploadsOk = true,
                      genDelayMs = 0, live = new Set() } = {}) {
    const srv = { calls: [], uploads: [], restores: 0, order: [] };
    srv.fetch = async (url, opts = {}) => {
        srv.calls.push({ url, body: opts.body, method: opts.method });
        if (url.endsWith('/api/session/restore')) {
            srv.restores++;
            live.add(nextId);
            return jsonResp(200, { job_id: nextId, status: 'restored', al_valid: alValid });
        }
        if (url.includes('/upload_prior_center/')) {
            if (uploadDelayMs) await sleep(uploadDelayMs);
            srv.uploads.push(url);
            srv.order.push('upload');
            return uploadsOk ? jsonResp(200, { filename: 'centre.xyz', prior_cloud: null })
                             : jsonResp(500, { detail: 'nope' });
        }
        if (url.includes('/upload/adme-model/')) {
            if (uploadDelayMs) await sleep(uploadDelayMs);
            srv.uploads.push(url);
            srv.order.push('upload');
            return uploadsOk
                ? jsonResp(200, { filename: 'adme_m.pt', model_url: `http://h/files/${nextId}/adme_m.pt?token=T` })
                : jsonResp(500, { detail: 'nope' });
        }
        if (url === '/generate' || url.includes('/active-learning/')) {
            srv.order.push('run');
            const body = typeof opts.body === 'string' ? JSON.parse(opts.body) : {};
            const id = body.job_id || url.split('/').pop();
            if (!live.has(id)) {
                // Delayed on purpose in one scenario, to land this 404 in the
                // middle of another request's repair.
                if (genDelayMs) await sleep(genDelayMs);
                return jsonResp(404, { detail: 'Job not found' });
            }
            return jsonResp(200, { job_id: id, status: 'generating' });
        }
        const seg = url.split('?')[0].split('/').filter(Boolean);
        const id = seg.find(s => /^[A-Z]{3}$/.test(s));
        if (id && !live.has(id)) return jsonResp(404, { detail: 'Job not found' });
        return jsonResp(200, { ok: true, status: 'restored', progress: 0, al_phase: 'preparing' });
    };
    return srv;
}

/**
 * A run-starting request that the recovery gate refuses.
 *
 * It THROWS rather than answering: the request is never sent, so there is no
 * server reply, and the message is what the caller's catch shows the user. This
 * is one behaviour for one condition -- the 404 gate used to hand back the
 * server's bare `{"detail":"Job not found"}` for the same situation.
 */
async function refused(promise) {
    try {
        const resp = await promise;
        return { threw: false, status: resp.status, message: null };
    } catch (e) {
        return { threw: true, status: null, message: e.message };
    }
}

// The ADMET rows a scenario has on screen; _LOSS_BLOCKS.adme asks which of
// them still carry the repair's `data-model-lost` marker.
// A /generate body of the shape startGeneration() builds, so the rules can be
// asked about a real request. They read the BODY now, not the live state.
const genBody = ({ mode = 'fragment_growing', coords = null, adme = null, job = 'BBB' } = {}) =>
    JSON.stringify({
        job_id: job,
        gen_mode: mode,
        ...(coords ? { prior_center_coords: coords } : {}),
        ...(adme ? { adme_filter: adme } : {}),
    });
const blocks = (opts) => run(`_recoveryBlocks('/generate', ${JSON.stringify(genBody(opts))})`);

const admeQsa = (rows) => (sel) => {
    if (sel === '#adme-filter-entries .adme-entry') return rows;
    if (sel.includes('[data-model-lost]')) return rows.filter(e => e.dataset.modelLost);
    return [];
};

let _admeRows = [];
const _markedAdmeRows = () => _admeRows;

function reset(srv) {
    sandbox.fetch = srv.fetch;
    toasts.length = 0;
    // The default: a run that WOULD read both the prior-centre file and the
    // ADMET models, so that a loss of either can still matter. _LOSS_BLOCKS asks
    // these questions of the live state now, and a scenario about a refusal has
    // to put the page in a state where the refusal is the right answer.
    sandbox.__qsa = (sel) => (sel.includes('[data-model-lost]')
        ? _markedAdmeRows().filter(e => e.dataset.modelLost) : []);
    elFor('#filter-adme').checked = true;
    _admeRows = [];
    run("state.jobId = 'AAA'; _jobRecoveredFrom = null; _jobRecoveredTo = null; "
      + "_jobRecoveredLosses = new Map(); _rematerializeInFlight = null; "
      + "_repairInFlight = null; _restoreInFlight = false; _sessionEpoch = 0; "
      + "state.proteinData = { filename: 'p.pdb', format: 'pdb', pdb_data: 'ATOM' }; "
      + "state.ligandData = { filename: 'l.sdf', sdf_data: 'SDF', atoms: [], bonds: [] }; "
      + "state.allGeneratedResults = []; state.generatedResults = []; state.fixedAtoms = new Set(); "
      + "state._alFinetuned = false; state._alCheckpointSaved = false; state._alCkptPath = null; "
      + "state._alRound = 0; state._conformerJobId = null; "
      + "state._uploadedPriorCenterFilename = null; state.genMode = 'fragment_growing'; state._priorPlacedCenter = null; "
      + "_initialCkptPath = '/ckpts/base.ckpt'; _selectedCkptPath = '/ckpts/base.ckpt';");
    elFor('#prior-center-file').files = [];
    elFor('#prior-center-filename').textContent = '';
    elFor('#model-card-name').textContent = '';
    elFor('#rank-reset-btn').classList.add('hidden');
}

(async () => {

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nF1. a session restored from a FILE shows the list it was saved with');
// The rule, on its own. restoreSession() cannot be driven in this harness (it
// touches the viewer, the markup and half the panels), so what is tested is the
// function that holds the rule -- which is exactly why it was extracted.
const ranked = {
    allGeneratedResults: [{ iteration: 0, results: [{ smiles: 'A' }, { smiles: 'B' }, { smiles: 'C' }] }],
    generatedResults: [{ smiles: 'C', _original_idx: 2 }, { smiles: 'B', _original_idx: 1 }],
};
let got = run(`_sessionCurrentResults(${JSON.stringify(ranked)}).map(r => r.smiles)`);
ok(JSON.stringify(got) === '["C","B"]',
   'the ranked list wins, so index 0 means the same molecule as the server\'s index 0', got);
ok(run(`_sessionIsRanked(${JSON.stringify(ranked)})`) === true, 'and it reads as ranked, so Reset is reachable');

const unranked = {
    allGeneratedResults: [{ iteration: 0, results: [{ smiles: 'A' }, { smiles: 'B' }] }],
    generatedResults: [{ smiles: 'A' }, { smiles: 'B' }],
};
got = run(`_sessionCurrentResults(${JSON.stringify(unranked)}).map(r => r.smiles)`);
ok(JSON.stringify(got) === '["A","B"]', 'an unranked session is unaffected', got);
ok(run(`_sessionIsRanked(${JSON.stringify(unranked)})`) === false, 'and does not get a Reset button');

// A file written before generatedResults was read back, and the degenerate shapes.
for (const [label, gen] of [
    ['no generatedResults key', { allGeneratedResults: [{ iteration: 2, results: [{ smiles: 'Z' }] }] }],
    ['generatedResults: []', { allGeneratedResults: [{ iteration: 0, results: [{ smiles: 'Z' }] }], generatedResults: [] }],
    ['generatedResults: null', { allGeneratedResults: [{ iteration: 0, results: [{ smiles: 'Z' }] }], generatedResults: null }],
]) {
    got = run(`_sessionCurrentResults(${JSON.stringify(gen)}).map(r => r.smiles)`);
    ok(JSON.stringify(got) === '["Z"]', `${label}: falls back to the last round`, got);
    ok(run(`_sessionIsRanked(${JSON.stringify(gen)})`) === false, `${label}: no Reset button`);
}
ok(JSON.stringify(run('_sessionCurrentResults({})')) === '[]', 'no rounds at all is an empty list');
ok(JSON.stringify(run('_sessionCurrentResults(undefined)')) === '[]', 'and so is no generation block');

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nF2. a run started DURING the repair waits for it');
let srv = makeServer({ uploadDelayMs: 60 });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
// Something harmless 404s and starts the recovery; while its repair is
// re-uploading, the user presses Generate.
const analysis = run("authFetch('/property-space/AAA')");
await sleep(20);                                  // inside the repair window
ok(run('_repairInFlight') !== null, 'the repair is in flight');
ok(run('state.jobId') === 'BBB', 'and state.jobId has already moved, which is the trap');
const gen = run("authFetch('/generate', { method: 'POST', body: JSON.stringify({ job_id: 'AAA', n: 1 }) })");
const genResp = await gen;
await analysis;
ok(srv.order.join(',') === 'upload,run',
   'the run was sent only after the re-upload finished', srv.order);
ok(genResp.status === 200, 'and it succeeded', genResp.status);
const genCall = srv.calls.find(c => c.url === '/generate');
ok(JSON.parse(genCall.body).job_id === 'BBB',
   're-addressed to the new job, so it did not need a wasted 404 first',
   genCall.body);

console.log('\nF2b. ... and is refused outright if the repair lost something');
srv = makeServer({ uploadDelayMs: 60, uploadsOk: false });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
const analysis2 = run("authFetch('/property-space/AAA')");
await sleep(20);
let threw = null;
try {
    await run("authFetch('/generate', { method: 'POST', body: JSON.stringify({ job_id: 'AAA' }) })");
} catch (e) { threw = e; }
await analysis2;
ok(threw !== null, 'it threw rather than running on a half-rebuilt session');
ok(threw && /was not started/.test(threw.message), 'with a message that says so', threw && threw.message);
ok(!srv.order.includes('run'), 'and no run request reached the server', srv.order);

console.log('\nF2b2. a 404 landing mid-repair waits, then succeeds if the repair was faithful');
// This request enters authFetch before any recovery exists, so it sails past
// the barrier; its 404 comes back while the repair is still re-uploading, and
// the memo shortcut it then takes does NOT wait for the repair. Reading the
// loss set at that moment meant reading the pessimistic "everything is lost"
// default, so a Generate that happened to land in the window failed with a raw
// 404 even though the recovery rebuilt the session perfectly. It has to wait
// and then decide on the truth.
srv = makeServer({ uploadDelayMs: 80, genDelayMs: 30 });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
let [, inflight] = await Promise.all([
    run("authFetch('/property-space/AAA')"),
    run("authFetch('/generate', { method: 'POST', body: JSON.stringify({ job_id: 'AAA' }) })"),
]);
ok(inflight.status === 200, 'the run went through rather than failing on a guess', inflight.status);
ok(srv.order.join(',') === 'run,upload,run',
   'and only after the re-upload: the 404, then the upload, then the retry', srv.order);
ok(toasts.length === 0, 'nothing was lost, so nothing was said', toasts);

console.log('\nF2b3. ... and is still refused when the repair really did lose something');
srv = makeServer({ uploadDelayMs: 80, genDelayMs: 30, uploadsOk: false });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
let [, inflightRef] = await Promise.all([
    run("authFetch('/property-space/AAA')"),
    refused(run("authFetch('/generate', { method: 'POST', body: JSON.stringify({ job_id: 'AAA' }) })")),
]);
ok(inflightRef.threw && /was not started/.test(inflightRef.message),
   'the run failed where the user can see it instead of sampling from the default centre',
   inflightRef);
ok(srv.calls.filter(c => c.url === '/generate').length === 1, 'sent once, not retried');

console.log('\nF2c. an ordinary request during the repair is NOT held up');
srv = makeServer({ uploadDelayMs: 60 });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
const analysis3 = run("authFetch('/property-space/AAA')");
await sleep(20);
const t0 = Date.now();
await run("authFetch('/job/BBB')");
ok(Date.now() - t0 < 40, 'reading a job did not wait on the uploads', Date.now() - t0);
await analysis3;

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nF5. a broken finetune chain resets the round counter too');
srv = makeServer({ alValid: false });
reset(srv);
run("state._alFinetuned = true; state._alCkptPath = '/jobs/AAA/finetuned_last.ckpt'; "
  + "state._alCheckpointSaved = false; state._alRound = 2; "
  + "_selectedCkptPath = '/jobs/AAA/finetuned_last.ckpt';");
await run("authFetch('/property-space/AAA')");
ok(run('state._alFinetuned') === false, 'the finetune flag is down');
ok(run('state._alRound') === 0,
   'and the round counter is back to 0, so the next round is Round 1 and not Round 3',
   run('state._alRound'));
ok(run('_selectedCkptPath') === '/ckpts/base.ckpt', 'the card and the server agree on the base checkpoint');
ok(toasts.some(t => /unsaved finetuned model was lost/.test(t.message)), 'and the user is told', toasts);

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nF9. a poller whose job someone else already recovered says LOST, not "could not"');
srv = makeServer();
reset(srv);
// Another request recovers AAA -> BBB first.
await run("authFetch('/property-space/AAA')");
ok(run('state.jobId') === 'BBB', 'the page is on the recovered job');
// Now the poller, which captured AAA before any of that, asks who replaced it.
const replacing = await run("_jobIdReplacing('AAA')");
ok(replacing === 'BBB',
   'the memo answers with the new id instead of null, so the poller reports a lost RUN '
   + 'and not a lost session', replacing);
ok(srv.restores === 1, 'and no second restore was made', srv.restores);

console.log('\nF9b. ... while a genuinely unrecoverable job still answers null');
srv = makeServer();
reset(srv);
ok(await run("_jobIdReplacing('ZZZ')") === null,
   'a job the page is not on and the memo does not know is not recovered');
ok(await run('_jobIdReplacing(null)') === null, 'and neither is nothing at all');

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nF10. the loss report outlives an ordinary toast');
srv = makeServer({ alValid: false });
reset(srv);
run('state._alFinetuned = true; state._alRound = 1;');
await run("authFetch('/property-space/AAA')");
ok(toasts.length === 1, 'one message, however many losses', toasts.length);
const loss = toasts[0];
ok(loss.dataset.sticky === '1', 'it is marked sticky, so the 5-toast cap evicts something else first');
ok(loss._timer === null, 'and has no auto-remove timer');
ok(/click to dismiss/.test(loss.message), 'the user is told how to get rid of it', loss.message);
loss._on && loss._on();
ok(loss.dismissed === true, 'clicking it dismisses it');

console.log('\nF10b. a failed re-upload clears the file input, not just the label');
srv = makeServer({ uploadsOk: false });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
const input = elFor('#prior-center-file');
input.files = [new sandbox.File('centre.xyz')];
input.value = 'C:\\fakepath\\centre.xyz';
await run("authFetch('/property-space/AAA')");
ok(input.value === '',
   'the input no longer holds the file, so re-picking the same one is a change event '
   + 'in every browser', input.value);

console.log('\nF10c. a conformer id from an OLDER job does not block Generate');
// The over-blocking bug. state._conformerJobId is never cleared after an upload
// or after a conformer is picked, so a stale id is the ordinary state of any
// session that ever used the SMILES path. Judged as a loss it made EVERY
// recovery lossy, and pressing Generate then produced
// `Generation failed: {"detail":"Job not found"}` -- the exact message this
// whole change exists to remove.
srv = makeServer();
reset(srv);
run("state._conformerJobId = 'OLD';");          // not the job that just expired
const stale = await run("authFetch('/generate', { method: 'POST', body: JSON.stringify({ job_id: 'AAA' }) })");
ok(stale.status === 200, 'Generate is not refused for a conformer list it never reads', stale.status);
ok(toasts.length === 0, 'and nothing irrelevant is said about conformers', toasts);
ok(run('state._conformerJobId') === 'OLD',
   'the stale id is left alone; _selectConformer() already refuses on it');

console.log('\nF10d. the conformer list that really did just die is still reported');
srv = makeServer();
reset(srv);
run("state._conformerJobId = 'AAA';");
await run("authFetch('/property-space/AAA')");
ok(run('state._conformerJobId') === null, 'the dead id is dropped');
ok(toasts.some(t => /conformer list was lost/.test(t.message)), 'and the loss is named', toasts);
ok(run("_jobRecoveredLosses.has('conformers')") === true, 'recorded as a conformer loss');
const genAfter = await run("authFetch('/generate', { method: 'POST', body: JSON.stringify({ job_id: 'BBB' }) })");
ok(genAfter.status === 200, 'which still does not stop a generation', genAfter.status);

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nG1. the ADMET model URL is re-addressed even when job_id already is');
// The barrier used to gate its rewrite behind _requestNamesJobId(url, body,
// _jobRecoveredFrom), which asks "does this request name the job that is gone?".
// Inside the repair window the answer is NO even for a stale body: state.jobId
// moved first, so Generate already carries job_id: <new>. What it still carries
// is adme_filter[].model_url read from entry.dataset.modelUrl, which the repair
// has not rewritten yet -- a /files/<old>/ URL the gate cannot see, because
// _requestNamesJobId() looks only at path segments and a top-level body.job_id.
// 200, no toast, nothing marked lost, and the worker's download fails:
// mol_filter.py then raises FileNotFoundError on a bare filename.
srv = makeServer({ uploadDelayMs: 60 });
reset(srv);
const admeEntry = makeEl('#adme-entry-1');
admeEntry.dataset.modelUrl = 'http://h/files/AAA/adme_m.pt?token=T';
admeEntry.dataset.modelFilename = 'adme_m.pt';
const admeFile = makeEl('.adme-model-file');
admeFile.files = [new sandbox.File('m.pt')];
const admeName = makeEl('.adme-model-name');
admeEntry.querySelector = (sel) => ({
    '.adme-model-file': admeFile, '.adme-model-name': admeName, '.adme-name': { value: 'Caco2' },
}[sel]);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
sandbox.__qsa = admeQsa([admeEntry]);
const kick = run("authFetch('/property-space/AAA')");
await sleep(20);                                   // inside the repair window
// Built the way startGeneration() builds it right now: the CURRENT job id, and
// the model URL as it stands in the DOM at this instant.
const staleBody = JSON.stringify({
    job_id: run('state.jobId'),
    adme_filter: [{ name: 'Caco2', model_file: 'adme_m.pt', model_url: admeEntry.dataset.modelUrl }],
});
ok(JSON.parse(staleBody).job_id === 'BBB', 'the body already names the NEW job, which is the trap');
ok(/\/files\/AAA\//.test(staleBody), 'while the model URL still names the old one');
const g1 = await run(`authFetch('/generate', { method: 'POST', body: ${JSON.stringify(staleBody)} })`);
await kick;
const g1call = srv.calls.find(c => c.url === '/generate');
ok(!/\/files\/AAA\//.test(g1call.body),
   'the /files/<old>/ URL was rewritten even though job_id matched nothing', g1call.body);
ok(/\/files\/BBB\//.test(g1call.body), 'and points at the job the model was re-uploaded into', g1call.body);
ok(g1.status === 200, 'the run was accepted', g1.status);

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nG2. putting back what was lost unblocks the runs it was blocking');
srv = makeServer({ uploadsOk: false });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
await run("authFetch('/property-space/AAA')");
ok(run("_jobRecoveredLosses.has('priorCenter')") === true, 'the loss is recorded');
const blocked = await refused(
    run("authFetch('/generate', { method: 'POST', body: JSON.stringify({ job_id: 'BBB' }) })"));
ok(blocked.threw === true, 'and Generate is refused', blocked);
// The user chooses the file again; the ordinary upload path runs.
sandbox.fetch = makeServer({ live: new Set(['BBB']) }).fetch;
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
await run("onPriorCenterFileChange({ files: [new File('centre.xyz')], value: 'x' })");
ok(run("_jobRecoveredLosses.has('priorCenter')") === false,
   'the loss is cleared, because the server has the file again');
ok(blocks() === false,
   'so Generate works -- without this the page told the user to fix something '
   + 'and then ignored that they had');

console.log('\nG2b. one ADMET model of two coming back does NOT unblock');
// Driven through a real recovery, so that the marker the repair writes is what
// is being tested and not a marker the test wrote itself.
srv = makeServer({ uploadsOk: false });
reset(srv);
const lost1 = makeEl('#adme-lost-1');
const lost2 = makeEl('#adme-lost-2');
for (const [i, e] of [lost1, lost2].entries()) {
    e.dataset.modelUrl = `http://h/files/AAA/m${i}.pt?token=T`;
    e.dataset.modelFilename = `m${i}.pt`;
    const f = makeEl(`.file-${i}`);
    f.files = [new sandbox.File(`m${i}.pt`)];
    const n = makeEl(`.name-${i}`);
    e.querySelector = (sel) => ({
        '.adme-model-file': f, '.adme-model-name': n, '.adme-name': { value: `prop${i}` },
    }[sel]);
}
sandbox.__qsa = admeQsa([lost1, lost2]);
await run("authFetch('/property-space/AAA')");
ok(run("_jobRecoveredLosses.has('adme')") === true, 'both models were lost');
ok(lost1.dataset.modelLost === '1' && lost2.dataset.modelLost === '1',
   'and the repair marked each entry it had to clear');
// The user re-uploads the first one.
delete lost1.dataset.modelLost;
run("_recoveryLossFixed('adme')");
ok(run("_jobRecoveredLosses.has('adme')") === true,
   'one of two back is not both back, so Generate stays refused');
ok(blocks({ adme: [{ name: 'prop0' }, { name: 'prop1' }] }) === true, 'still blocked');
delete lost2.dataset.modelLost;
run("_recoveryLossFixed('adme')");
ok(run("_jobRecoveredLosses.has('adme')") === false, 'both back, so the kind clears');
ok(blocks({ adme: [{ name: 'prop0' }, { name: 'prop1' }] }) === false, 'and Generate works again');
sandbox.__qsa = () => [];

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nG3. several losses are one message');
srv = makeServer({ alValid: false, uploadsOk: false });
reset(srv);
run("state._alFinetuned = true; state._alRound = 1; state._conformerJobId = 'AAA'; "
  + "state._uploadedPriorCenterFilename = 'centre.xyz';");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
await run("authFetch('/property-space/AAA')");
ok(run('_jobRecoveredLosses.size') === 3, 'three different things were lost',
   run('[..._jobRecoveredLosses]'));
ok(toasts.length === 1, 'and the user gets ONE message', toasts.map(t => t.message));
const all3 = toasts[0].message;
ok(/finetuned model was lost/.test(all3) && /prior-centre file was lost/.test(all3)
   && /conformer list was lost/.test(all3), 'naming all three', all3);

console.log('\nG3b. the same sentence twice is said once');
srv = makeServer();
reset(srv);
run("_reportRecoveryLosses([{ kind: 'adme', message: 'x was lost.' }, "
  + "{ kind: 'priorCenter', message: 'x was lost.' }])");
ok(toasts.length === 1 && (toasts[0].message.match(/x was lost\./g) || []).length === 1,
   'deduplicated', toasts[0] && toasts[0].message);

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nG4. the 5-toast cap evicts an ordinary toast, never the sticky one');
srv = makeServer();
reset(srv);
run("showStickyToast('read me', 'error')");
ok(toasts[0].dataset.sticky === '1', 'the loss message is marked sticky');
ok(toasts[0]._timer === null, 'with no auto-remove timer');
// The cap itself, in the real showToast (the harness keeps it as
// __realShowToast): five toasts already up, the OLDEST of them the sticky one.
const fake = (sticky) => {
    const el = makeEl(sticky ? 'sticky' : 'ordinary');
    if (sticky) el.dataset.sticky = '1';
    el.removed = false;
    el.remove = () => { el.removed = true; };
    return el;
};
const upFront = [fake(true), fake(false), fake(false), fake(false), fake(false)];
sandbox.__qsa = (sel) => (sel === '.toast' ? upFront.slice() : []);
run('__realShowToast("one more", "success")');
ok(upFront[0].removed === false,
   'the sticky message is still there even though it is the oldest');
ok(upFront[1].removed === true,
   'the oldest ORDINARY toast went instead, so five successes cannot push a '
   + 'list of things-to-do off the screen before it is read');
// And if every toast up is sticky, something still has to go.
const allSticky = [fake(true), fake(true), fake(true), fake(true), fake(true)];
sandbox.__qsa = (sel) => (sel === '.toast' ? allSticky.slice() : []);
run('__realShowToast("one more", "success")');
ok(allSticky[0].removed === true, 'with nothing else to drop, the oldest goes');
sandbox.__qsa = () => [];

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nG5. both pollers survive a recovery someone else performed');
srv = makeServer();
reset(srv);
await run("authFetch('/property-space/AAA')");       // AAA -> BBB, by another request
ok(await run("_jobIdReplacing('AAA')") === 'BBB', 'the memo answers for the generation poller');
ok(srv.restores === 1, 'with no second restore');
// The AL poller pins its job id, so the next tick asks about AAA and not BBB.
const alSrc = run("String(_pollActiveLearning)");
ok(/const pollJobId = state\.jobId;/.test(alSrc),
   'the AL poller captures the job id once, outside the loop');
ok(/al-status\/\$\{pollJobId\}/.test(alSrc),
   'and polls that id, not state.jobId, which another recovery moves');
ok(!/al-status\/\$\{state\.jobId\}/.test(alSrc),
   'so it cannot drift onto a job whose status is "restored" and spin for an hour');
ok(/_jobIdReplacing\(pollJobId\)/.test(alSrc), 'and reports a lost RUN, not a lost session');
const genSrc = run("String(pollGeneration)");
ok(/_jobIdReplacing\(jobId\)/.test(genSrc),
   'the generation poller likewise asks who replaced its own job id');

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nG6. every recovery request is bounded in time');
for (const [fn, label] of [
    ['_doRematerializeJob', 'the restore POST'],
    ['_reuploadPriorCenterFile', 'the prior-centre re-upload'],
    ['_reuploadAdmeModels', 'the ADMET re-upload'],
]) {
    const src = run(`String(${fn})`);
    ok(/AbortSignal\.timeout\(RESTORE_REQUEST_TIMEOUT_MS\)/.test(src),
       `${label} has a timeout, so a stalled server cannot wedge the repair, the `
       + 'barrier every later run waits on, and the loss report');
}

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nG7. restoreSession() itself, not just the rule it calls');
// The whole function, driven. The previous version of this check was a search of
// app.js for the rule's text, which could not tell whether restoreSession()
// still CALLS it -- and this is precisely where F1 regressed once: the right
// value was assigned and then overwritten two lines later.
function sessionFile(generation) {
    return {
        version: 1,
        workflow: { baseCkptPath: '/ckpts/base.ckpt', ckptPath: '/ckpts/base.ckpt', type: 'sbdd' },
        protein: { filename: 'p.pdb', format: 'pdb', pdbData: 'ATOM' },
        ligand: { filename: 'l.sdf', sdfData: 'SDF', atoms: [], bonds: [] },
        settings: {}, viewState: {}, generationParams: {}, activeLearning: {},
        generation,
    };
}
async function restoreFile(generation) {
    reset(makeServer({ live: new Set(['BBB']) }));
    // Everything the viewer is asked to do answers and draws nothing.
    run('state.viewer = new Proxy({}, { get: () => () => undefined });');
    elFor('#rank-reset-btn').classList.add('hidden');
    await run(`restoreSession(${JSON.stringify(sessionFile(generation))})`);
    return {
        shown: run('state.generatedResults.map(r => r.smiles)'),
        iterationIdx: run('state.iterationIdx'),
        resetHidden: elFor('#rank-reset-btn').classList.contains('hidden'),
    };
}

let out = await restoreFile({
    allGeneratedResults: [{ iteration: 0, results: [{ smiles: 'A' }, { smiles: 'B' }, { smiles: 'C' }] }],
    generatedResults: [{ smiles: 'C', _original_idx: 2 }, { smiles: 'B', _original_idx: 1 }],
    iterationIdx: 1,
});
ok(JSON.stringify(out.shown) === '["C","B"]',
   'a ranked session comes back RANKED, so checkbox 0 and the server\'s index 0 '
   + 'are the same molecule', out.shown);
ok(out.iterationIdx === 1, 'and the next round is still numbered from the last one', out.iterationIdx);
ok(out.resetHidden === false, 'with Reset on screen, since results_full exists to serve it');

out = await restoreFile({
    allGeneratedResults: [{ iteration: 2, results: [{ smiles: 'X' }, { smiles: 'Y' }] }],
    generatedResults: [{ smiles: 'X' }, { smiles: 'Y' }],
    iterationIdx: 3,
});
ok(JSON.stringify(out.shown) === '["X","Y"]', 'an unranked session is unchanged', out.shown);
ok(out.iterationIdx === 3, 'iterationIdx from the last round', out.iterationIdx);
ok(out.resetHidden === true, 'and no Reset button, because there is nothing to reset');

out = await restoreFile({
    allGeneratedResults: [{ iteration: 0, results: [{ smiles: 'Z' }] }],
    iterationIdx: 1,
});
ok(JSON.stringify(out.shown) === '["Z"]',
   'a file written before generatedResults was read back falls back to the round', out.shown);

out = await restoreFile({ allGeneratedResults: [], generatedResults: [] });
ok(JSON.stringify(out.shown) === '[]', 'an empty session restores empty', out.shown);
ok(out.resetHidden === true, 'and shows no Reset button');

out = await restoreFile({
    allGeneratedResults: [
        { iteration: 0, results: [{ smiles: 'A' }] },
        { iteration: 1, results: [{ smiles: 'B' }, { smiles: 'C' }] },
    ],
    generatedResults: [{ smiles: 'C', _original_idx: 1 }],
    iterationIdx: 2,
});
ok(JSON.stringify(out.shown) === '["C"]', 'the LAST round is the fallback, and ranking still wins', out.shown);
ok(out.iterationIdx === 2, 'numbered from the last round, not the first', out.iterationIdx);

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nG8. a run pressed AFTER a lossy recovery has finished is refused');
// The hole every other scenario here missed, and the one a browser found. The
// two checks this replaces sat inside conditions: one under `if
// (_repairInFlight)`, one in the 404 handler. Once a lossy recovery had
// FINISHED, neither held -- state.jobId was valid, so /generate answered 200 and
// a real run started, sampling from the default prior centre and reporting
// success. Reachable by the ordinary route: read the loss message, press
// Generate again.
//
// Note what makes this scenario different from F2b/F2b3: no repair is in flight
// and the request does not 404. It is an ordinary, successful-looking Generate.
srv = makeServer({ uploadsOk: false });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
await run("authFetch('/property-space/AAA')");      // recovery + repair, both finished
ok(run('_repairInFlight') === null, 'the repair is over');
ok(run('state.jobId') === 'BBB', 'the page is on a job that exists');
ok(run("_jobRecoveredLosses.has('priorCenter')") === true, 'with one thing lost');
srv.calls.length = 0;
const after = await refused(
    run("authFetch('/generate', { method: 'POST', body: JSON.stringify({ job_id: 'BBB' }) })"));
ok(after.threw && /was not started/.test(after.message),
   'the run is refused, instead of 200 and a silent default prior centre', after);
ok(srv.calls.length === 0, 'and nothing was sent at all', srv.calls.map(c => c.url));

console.log('\nG8b. ... while everything that does not start a run still goes through');
for (const url of [
    '/property-space/BBB', '/interaction-diagram/BBB', '/compute-interactions/BBB?ligand_idx=0',
    '/affinity-distribution/BBB', '/save-ligand/BBB', '/job/BBB', '/generate-conformers',
    '/checkpoints?workflow=sbdd', '/model-status',
]) {
    const resp = await refused(run(`authFetch(${JSON.stringify(url)}, { method: 'POST' })`));
    ok(resp.threw === false && resp.status === 200,
       `${url} is not a run and is not blocked`, resp);
}
ok(run("_recoveryBlocks('/generate-conformers', null)") === false,
   '/generate-conformers is not caught by the /generate prefix');

console.log('\nG8c. ... and the per-kind table still lets the wrong loss through');
srv = makeServer();
reset(srv);
run("state._conformerJobId = 'AAA';");
await run("authFetch('/property-space/AAA')");      // conformer loss, recovery finished
ok(run("_jobRecoveredLosses.has('conformers')") === true, 'a conformer loss is recorded');
const genOk = await refused(
    run("authFetch('/generate', { method: 'POST', body: JSON.stringify({ job_id: 'BBB' }) })"));
ok(genOk.threw === false && genOk.status === 200,
   'Generate is NOT refused for a conformer list no generation reads', genOk);
const alOk = await refused(
    run("authFetch('/active-learning/BBB', { method: 'POST', body: '{\"job_id\":\"BBB\",\"indices\":[0]}' })"));
ok(alOk.threw === false && alOk.status === 200, 'nor is a finetune', alOk);
const confBlocked = await refused(
    run("authFetch('/select-conformer/BBB', { method: 'POST', body: '{\"conformer_idx\":0}' })"));
ok(confBlocked.threw === true, 'but picking a conformer is', confBlocked);

console.log('\nG8d. ... and losses from an abandoned session do not follow the page');
srv = makeServer({ uploadsOk: false });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
await run("authFetch('/property-space/AAA')");
ok(blocks() === true, 'the run is blocked on the recovered job');
run("state.jobId = 'CCC';");                        // a fresh protein upload
ok(blocks() === false,
   'but not on a new one: those losses describe a session nobody is looking at');

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nG9. a recovery the server REFUSES says which refusal it was');
// Returning null in silence was fine while only a dead server could get here.
// The restore endpoint is now rate limited, and app.js POSTs it by itself on
// any "Job not found", so a user can reach the limit by ordinary use -- and got
// a bare 404 with an empty console.
function refusingServer(status, detail) {
    return {
        calls: [], restores: 0, uploads: [], order: [],
        fetch: async (url) => {
            if (url.endsWith('/api/session/restore')) return jsonResp(status, { detail });
            return jsonResp(404, { detail: 'Job not found' });
        },
    };
}

reset(refusingServer(429, 'Rate limit exceeded. Please wait.'));
let r429 = await run("authFetch('/property-space/AAA')");
ok(r429.status === 404, 'the caller still gets its own 404, as it always did', r429.status);
ok(toasts.length === 1, 'and one message explains why', toasts.map(t => t.message));
ok(/wait a moment/.test(toasts[0].message),
   'a 429 is told to wait, not to save and reload a session that is fine',
   toasts[0].message);
ok(/Nothing has been lost/.test(toasts[0].message), 'and reassured', toasts[0].message);
ok(toasts[0].dataset.sticky === '1', 'sticky, because it is an instruction');
ok(run('_jobRecoveredTo') === null, 'no memo was set: nothing was recovered');
ok(run('_jobRecoveredLosses.size') === 0,
   'and no losses were recorded: a refusal is not a lossy recovery');
ok(run("_recoveryBlocks('/generate')") === false,
   'so Generate is not blocked by a recovery that never happened');

reset(refusingServer(413, 'Session too large'));
const r413 = await run("authFetch('/property-space/AAA')");
ok(r413.status === 404, 'likewise for a session the server will not accept');
ok(/Save your session and reload/.test(toasts[0].message),
   'which IS a save-and-reload case, and says so', toasts[0].message);
ok(!/wait a moment/.test(toasts[0].message), 'and is not confused with the rate limit');

// A server that is simply gone: fetch itself rejects.
reset(refusingServer(429, 'x'));
sandbox.fetch = async (url) => {
    if (url.endsWith('/api/session/restore')) throw new Error('Failed to fetch');
    return jsonResp(404, { detail: 'Job not found' });
};
const rDown = await run("authFetch('/property-space/AAA')");
ok(rDown.status === 404, 'no unhandled rejection when the server is down');
ok(/Save your session and reload/.test(toasts[0].message), 'and the user is told', toasts[0].message);

// ─────────────────────────────────────────────────────────────────────────────
console.log('\nG10. a loss only blocks a run that could actually have used it');
// The same over-blocking as the conformer case, one grain finer.
// prior_center_filename goes into the payload only inside
// `if (mode === 'fragment_growing')`, and only when no centre has been placed by
// hand -- placed coordinates take priority and travel as numbers. Refusing
// regardless meant: fragment growing with an uploaded .xyz, a recovery loses it,
// the user clicks a centre in the viewer or switches to de novo, and Generate is
// refused for a file the run would not open. In de novo the panel is hidden, so
// there was no way to put it back and generation was dead for good.
srv = makeServer({ uploadsOk: false });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
await run("authFetch('/property-space/AAA')");
ok(run("_jobRecoveredLosses.has('priorCenter')") === true, 'the file was lost');
ok(blocks({ mode: 'fragment_growing' }) === true,
   'and fragment growing with no placed centre IS refused, which is the point');
ok(blocks({ mode: 'denovo' }) === false,
   'de novo never reads the file, so it is not refused -- and could not have '
   + 'put it back, because the panel is hidden');
ok(blocks({ mode: 'fragment_growing', coords: { x: 1, y: 2, z: 3 } }) === false,
   'a run that carries coordinates does not read the file');
ok(run("_jobRecoveredLosses.has('priorCenter')") === true,
   'and the loss is still on the record -- it is the refusal that is per request, '
   + 'not the record');

// The structural point: the DECISION follows the body, not the live state.
run("state.genMode = 'fragment_growing'; state._priorPlacedCenter = { x: 9, y: 9, z: 9 };");
ok(blocks({ mode: 'fragment_growing' }) === true,
   'a centre placed after the body was built does not excuse a body that has '
   + 'none -- the state and the request had drifted, and the state used to win');
run("state.genMode = 'denovo'; state._priorPlacedCenter = null;");
ok(blocks({ mode: 'fragment_growing' }) === true,
   'and a mode changed after the body was built does not excuse it either');

console.log('\nG10b. a placed centre does NOT forget the loss');
// The deleted behaviour, pinned so it cannot come back. Clearing the kind when a
// centre was placed looked right and was not: onModeChange(), clearPriorCloud()
// and resetPriorPosition() all null state._priorPlacedCenter unconditionally, so
// with the record gone there was nothing left to refuse. Measured route: lose
// the .xyz, switch to substructure inpainting, click an atom, switch back to
// fragment growing -- and Generate went out with neither a centre nor the file.
srv = makeServer({ uploadsOk: false });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
await run("authFetch('/property-space/AAA')");
run("state.priorCloud = { center: { x: 1, y: 2, z: 3 } }; _commitPriorPlacement();");
ok(run("_jobRecoveredLosses.has('priorCenter')") === true,
   'committing a placement leaves the record alone');
// The other half of the same fix, and it needs its own assertion: the
// fragment-COM path sets state._priorPlacedCenter too, and a clear there was
// just as wrong. In substructure mode those coordinates never even become
// prior_center_coords.
run("state.genMode = 'substructure_inpainting'; "
  + "state.fixedAtoms = new Set([0]); "
  + "state.ligandData = { ...state.ligandData, _atomByIdx: new Map("
  + "  [[0, { x: 2, y: 4, z: 6, atomicNum: 6 }]]) }; "
  + "_updateSubstructurePriorCloud();");
ok(run('JSON.stringify(state._priorPlacedCenter)') === '{"x":2,"y":4,"z":6}',
   'the fragment COM really was taken', run('JSON.stringify(state._priorPlacedCenter)'));
ok(run("_jobRecoveredLosses.has('priorCenter')") === true,
   'and so does a centre taken from the selected fragment');
// ...as does the Reset button, which means "fall back to the file or the
// default" -- with the file gone, that is the default, silently.
run("resetPriorPosition();");
ok(run("_jobRecoveredLosses.has('priorCenter')") === true,
   'and Reset does not mean "accept the default centre"');
run("state.genMode = 'fragment_growing'; state._priorPlacedCenter = { x: 1, y: 2, z: 3 };");
ok(blocks({ mode: 'fragment_growing', coords: { x: 1, y: 2, z: 3 } }) === false,
   'a run that uses those coordinates still goes ahead');
// ...and now the centre is cleared again, the way a mode switch or a Reset does.
run("state._priorPlacedCenter = null;");
ok(blocks({ mode: 'fragment_growing' }) === true,
   'while a run without them is refused again, which is the whole point');

console.log('\nG11. removing or switching off the ADMET filter clears its block');
async function admeLost() {
    srv = makeServer({ uploadsOk: false });
    reset(srv);
    const row = makeEl('#adme-row');
    row.dataset.modelUrl = 'http://h/files/AAA/m.pt?token=T';
    row.dataset.modelFilename = 'm.pt';
    const fi = makeEl('.f');
    fi.files = [new sandbox.File('m.pt')];
    row.querySelector = (sel) => ({
        '.adme-model-file': fi, '.adme-model-name': makeEl('.n'), '.adme-name': { value: 'Caco2' },
    }[sel]);
    _admeRows = [row];
    sandbox.__qsa = admeQsa(_admeRows);
    await run("authFetch('/property-space/AAA')");
    return row;
}

let row = await admeLost();
ok(run("_jobRecoveredLosses.has('adme')") === true, 'the model was lost');
ok(row.dataset.modelLost === '1', 'and its row is marked');
ok(blocks({ adme: [{ name: 'Caco2' }] }) === true, 'so Generate is refused');
// The ✕ button: the row goes, and with it the filter.
_admeRows = [];
sandbox.__qsa = admeQsa(_admeRows);
ok(blocks({ adme: [{ name: 'Caco2' }] }) === false,
   'removing the row removes the filter, so nothing is left to refuse -- and the '
   + 'marker a one-shot clear would look for went with it');
run("_recoveryLossFixed('adme')");
ok(run("_jobRecoveredLosses.has('adme')") === false, 'and the kind clears');

row = await admeLost();
ok(blocks({ adme: [{ name: 'Caco2' }] }) === true, 'refused again with the row back');
elFor('#filter-adme').checked = false;
ok(blocks() === false,
   'switching ADMET filtering off means buildAdmeFilterPayload() returns null, '
   + 'so the body carries no adme_filter and the lost model cannot reach the run');
run("buildAdmeFilterPayload()");
ok(run("_jobRecoveredLosses.has('adme')") === true,
   'the kind STAYS, because that model really is still missing -- it is the '
   + 'refusal that is lifted, not the record. Switch the filter back on and the '
   + 'run is refused again, which is right.');
elFor('#filter-adme').checked = true;
ok(blocks({ adme: [{ name: 'Caco2' }] }) === true, 'as here');

console.log('\nG12. the gate re-addresses a run URL built with the dead job id');
// A contract of the gate rather than a path a caller takes today:
// startActiveLearning() reads state.jobId when it builds the URL, and the 404
// retry re-addresses before calling the gate. _selectConformer() IS such a
// caller -- it uses a captured id -- but its own guard refuses first. Kept and
// tested rather than deleted, because the cost is three lines and the next
// caller that captures an id would otherwise send it to a job that is gone.
srv = makeServer();
reset(srv);
await run("authFetch('/property-space/AAA')");          // AAA -> BBB, faithfully
ok(run('_jobRecoveredLosses.size') === 0, 'a faithful recovery, so nothing is refused');
srv.calls.length = 0;
const staleUrl = await run("authFetch('/active-learning/AAA', { method: 'POST', body: '{\"indices\":[0]}' })");
ok(staleUrl.status === 200, 'a URL naming the dead job still succeeds', staleUrl.status);
ok(srv.calls.some(c => c.url === '/active-learning/BBB'),
   'because the gate rewrote the path segment', srv.calls.map(c => c.url));
ok(!srv.calls.some(c => c.url === '/active-learning/AAA'),
   'and the dead id was never sent -- no bare 404, no stray second restore');
ok(srv.restores === 1, 'exactly one restore for the whole scenario', srv.restores);

console.log('\nG13. a restore from a file forgets the previous recovery outright');
srv = makeServer({ uploadsOk: false });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
await run("authFetch('/property-space/AAA')");
ok(run('_jobRecoveredLosses.size') === 1 && run('_jobRecoveredTo') === 'BBB',
   'a lossy recovery is on the record');
// restoreSession() directly, NOT through restoreFile(), which resets this state
// itself and would hide whether the function clears it.
run('state.viewer = new Proxy({}, { get: () => () => undefined });');
await run(`restoreSession(${JSON.stringify(sessionFile({ allGeneratedResults: [], generatedResults: [] }))})`);
ok(run('_jobRecoveredTo') === null && run('_jobRecoveredFrom') === null,
   'the memo is cleared: it describes a session nobody is looking at');
ok(run('_jobRecoveredLosses.size') === 0, 'and so are its losses');

console.log('\nG14. a repeatedly refused recovery says it once');
reset(refusingServer(429, 'Rate limit exceeded. Please wait.'));
// The toasts already on screen, as showStickyToast() reads them.
sandbox.__qsa = (sel) => (sel === '.toast' ? toasts.slice() : []);
await run("authFetch('/property-space/AAA')");
await run("authFetch('/interaction-diagram/AAA', { method: 'POST' })");
await run("authFetch('/affinity-distribution/AAA')");
await run("authFetch('/property-space/AAA')");
ok(toasts.length === 1,
   'identical sticky instructions are not stacked', toasts.map(t => t.message));
// Deduped on the TEXT, not on stickiness: two different sticky messages are two
// different things to tell the user, and swallowing the second would have been
// the same silence this whole change is against. Without this assertion a
// dedupe that dropped every repeat sticky toast passed.
ok(run("showStickyToast('a lost ADMET model', 'error')") !== null
   && toasts.length === 2,
   'a sticky message that has not been said yet is shown alongside the first, '
   + 'not instead of it', toasts.map(t => t.message));
ok(run("showStickyToast('a lost ADMET model', 'error')") !== null
   && toasts.length === 2, 'and saying that one twice adds nothing');

console.log('\nG16. a second idle expiry does not forget the first one');
// The same session expiring twice. The first repair clears what it could not
// restore -- prior_center_filename null, no modelUrl on the ADMET rows -- so the
// second repair finds nothing to put back and reports no new loss. The kinds
// used to be overwritten with that empty report, and the ADMET case then let a
// run go out with model_file: null, which mol_filter.py skips with a warning: a
// run that silently did not filter.
const twiceLive = new Set();              // AAA has already been swept
let nextJob = 'BBB';
const twice = { calls: [], uploads: [], restores: 0, order: [] };
twice.fetch = async (url, opts = {}) => {
    twice.calls.push({ url, body: opts.body, method: opts.method });
    if (url.endsWith('/api/session/restore')) {
        twice.restores++;
        twiceLive.add(nextJob);
        return jsonResp(200, { job_id: nextJob, status: 'restored', al_valid: true });
    }
    if (url.includes('/upload/adme-model/') || url.includes('/upload_prior_center/')) {
        twice.uploads.push(url);
        return jsonResp(500, { detail: 'nope' });   // the bytes cannot go back
    }
    const seg = url.split('?')[0].split('/').filter(Boolean);
    const id = seg.find(s => /^[A-Z]{3}$/.test(s));
    if (id && !twiceLive.has(id)) return jsonResp(404, { detail: 'Job not found' });
    return jsonResp(200, { ok: true, status: 'restored', progress: 0 });
};
reset(twice);
const twiceRow = makeEl('#adme-row-2');
twiceRow.dataset.modelUrl = 'http://h/files/AAA/m.pt?token=T';
twiceRow.dataset.modelFilename = 'm.pt';
const twiceFile = makeEl('.f2');
twiceFile.files = [new sandbox.File('m.pt')];
twiceRow.querySelector = (sel) => ({
    '.adme-model-file': twiceFile, '.adme-model-name': makeEl('.n2'),
    '.adme-name': { value: 'Caco2' },
}[sel]);
sandbox.__qsa = admeQsa([twiceRow]);
await run("authFetch('/property-space/AAA')");
ok(run("_jobRecoveredLosses.has('adme')") === true,
   'the first recovery records the lost model');
ok(run('state.jobId') === 'BBB' && twiceRow.dataset.modelLost === '1',
   'the session moved to BBB and the row is marked');
// Now the rebuilt job expires too. Nothing is left for the repair to find: the
// row no longer has a modelUrl, so _reuploadAdmeModels() skips it entirely and
// reports nothing.
nextJob = 'CCC';
twiceLive.delete('BBB');
// Cleared, the way dismissing the toast clears it. Without this the assertion
// below passes on the FIRST recovery's toast and tests nothing at all -- which
// is how it was first written, and a mutation that reported only the fresh
// losses survived it.
toasts.length = 0;
await run("authFetch('/property-space/BBB')");
ok(run('_jobRecoveredFrom') === 'BBB' && run('_jobRecoveredTo') === 'CCC',
   'the second recovery moves the memo on');
ok(run("_jobRecoveredLosses.has('adme')") === true,
   'and carries the unresolved ADMET loss over -- the row still has no model');
ok(blocks({ adme: [{ name: 'Caco2' }], job: 'CCC' }) === true,
   'so the run is still refused rather than quietly unfiltered');
ok(toasts.some(t => /ADMET model for "Caco2"/.test(t.message)),
   'and the user is told again, in case the first toast was dismissed',
   toasts.map(t => t.message));

console.log('\nG16c. two ADMET models lost at once are both named');
// One loss per failed row, so a kind can carry several sentences. Keying the
// record by kind alone collapsed them: the toast named only the last row, and
// then the refusal said "put back what the message above says was lost" about a
// filter no message had ever mentioned. Fixing the one they were told about left
// them refused with nothing to go on.
srv = makeServer({ uploadsOk: false });
reset(srv);
const twoRows = ['Caco2', 'hERG'].map((propName, i) => {
    const row = makeEl(`#adme-two-${i}`);
    row.dataset.modelUrl = `http://h/files/AAA/${propName}.pt?token=T`;
    row.dataset.modelFilename = `${propName}.pt`;
    const fi = makeEl(`.f-${i}`);
    fi.files = [new sandbox.File(`${propName}.pt`)];
    row.querySelector = (sel) => ({
        '.adme-model-file': fi, '.adme-model-name': makeEl(`.n-${i}`),
        '.adme-name': { value: propName },
    }[sel]);
    return row;
});
_admeRows = twoRows;
sandbox.__qsa = admeQsa(_admeRows);
await run("authFetch('/property-space/AAA')");
ok(toasts.length === 1 && /Caco2/.test(toasts[0].message) && /hERG/.test(toasts[0].message),
   'one toast, naming both', toasts.map(t => t.message));
// And the refusal says the same thing, rather than pointing at a toast that may
// well have been dismissed by now.
let both = await refused(
    run("authFetch('/generate', { method: 'POST', body: '{\"job_id\":\"BBB\",\"adme_filter\":[{\"name\":\"Caco2\"},{\"name\":\"hERG\"}]}' })"));
ok(both.threw && /Caco2/.test(both.message) && /hERG/.test(both.message),
   'and the refusal itself names both, so the two cannot disagree', both.message);
// Put ONE back. The other is still missing, so the refusal stands -- and it now
// says which one, which is what the user needs to act on.
delete twoRows[1].dataset.modelLost;
twoRows[1].dataset.modelUrl = 'http://h/files/BBB/hERG.pt?token=T';
run("_recoveryLossFixed('adme')");
both = await refused(
    run("authFetch('/generate', { method: 'POST', body: '{\"job_id\":\"BBB\",\"adme_filter\":[{\"name\":\"Caco2\"},{\"name\":\"hERG\"}]}' })"));
ok(both.threw && /Caco2/.test(both.message),
   'fixing one leaves the other named in the refusal', both.message);

console.log('\nG16d. the message is written for one loss, two, or more');
// Measured in the browser and found wanting: each fragment is a whole sentence
// written to follow "...but ", so joining two with a space put a full stop in
// front of a lowercase word, and the closing "Put that back" was singular while
// two things were outstanding. One formatter now answers for both readers.
reset(makeServer({}));
const priorMsg = 'the uploaded prior-centre file was lost and has to be chosen again.';
const admeMsg = 'the ADMET model for "logP" was lost and has to be uploaded again.';
const say = (msgs) => {
    toasts.length = 0;
    run(`_reportRecoveryLosses(${JSON.stringify(msgs.map(m => ({ kind: 'adme', message: m })))})`);
    return toasts[0].message;
};
const one = say([priorMsg]);
ok(one.includes('registered again, but ' + priorMsg) && !/\(1\)/.test(one),
   'one loss is simply named, with no list furniture', one);
const two = say([priorMsg, admeMsg]);
ok(two.includes('but 2 things could not be rebuilt: (1) ' + priorMsg + ' (2) ' + admeMsg),
   'two are counted and numbered, so no sentence starts after a full stop in '
   + 'lower case', two);
// The refusal uses the same formatter, so it cannot drift -- and it agrees in
// number both at the lead-in and at the closing clause.
run(`_jobRecoveredLosses = new Map([['priorCenter', new Set([${JSON.stringify(priorMsg)}])]]);`);
let refusal = await refused(
    run("authFetch('/generate', { method: 'POST', body: '{\"job_id\":\"BBB\",\"gen_mode\":\"fragment_growing\"}' })"));
ok(refusal.threw && /part of it could not be rebuilt/.test(refusal.message)
   && / Put that back, then try again\.$/.test(refusal.message),
   'one outstanding loss: "part of it" and "Put that back"', refusal.message);
run(`_jobRecoveredLosses = new Map([['priorCenter', new Set([${JSON.stringify(priorMsg)}])],`
  + ` ['adme', new Set([${JSON.stringify(admeMsg)}])]]);`);
refusal = await refused(
    run("authFetch('/generate', { method: 'POST', body: '{\"job_id\":\"BBB\",\"gen_mode\":\"fragment_growing\"}' })"));
ok(refusal.threw && /parts of it could not be rebuilt/.test(refusal.message)
   && / Put those back, then try again\.$/.test(refusal.message)
   && refusal.message.includes('(1) ') && refusal.message.includes('(2) '),
   'two: "parts of it" and "Put those back", both named', refusal.message);

console.log('\nG16e. the real property name is used, and the unnamed row reads as English');
// The fallback used to quote a placeholder -- `the ADMET model for "a property"`
// -- which is what the browser measurement happened to hit, because its row had
// no value. An unnamed row cannot reach a run (buildAdmeFilterPayload skips a
// filter with no name, and so does _lostAdmeNames), but it is still reported.
const namedRow = (propName) => {
    srv = makeServer({ uploadsOk: false });
    reset(srv);
    const row = makeEl(`#adme-named-${propName || 'none'}`);
    row.dataset.modelUrl = 'http://h/files/AAA/m.pt?token=T';
    row.dataset.modelFilename = 'm.pt';
    const fi = makeEl('.fn');
    fi.files = [new sandbox.File('m.pt')];
    row.querySelector = (sel) => ({
        '.adme-model-file': fi, '.adme-model-name': makeEl('.nn'),
        '.adme-name': { value: propName },
    }[sel]);
    _admeRows = [row];
    sandbox.__qsa = admeQsa(_admeRows);
    return run("authFetch('/property-space/AAA')");
};
await namedRow('hERG');
ok(toasts.some(t => /the ADMET model for "hERG" was lost/.test(t.message)),
   'the name the user typed is what the message quotes', toasts.map(t => t.message));
await namedRow('   ');
ok(toasts.some(t => /the ADMET model on the unnamed filter row was lost/.test(t.message)),
   'and a blank name reads as a sentence rather than a quoted placeholder',
   toasts.map(t => t.message));

console.log('\nG16b. but not from a session nobody is looking at');
// Only when the job that vanished is the one the last recovery produced. A memo
// pointing somewhere else describes losses that are not this session's.
reset(makeServer({}));
run("_jobRecoveredTo = 'OTHER'; _jobRecoveredLosses = new Map([['adme', 'old news']]);");
await run("authFetch('/property-space/AAA')");
ok(run("_jobRecoveredLosses.has('adme')") === false,
   "another session's unresolved losses are not inherited");

console.log('\nG15. a reply with no job id is reported, not swallowed');
reset({
    calls: [], restores: 0, uploads: [], order: [],
    fetch: async (url) => (url.endsWith('/api/session/restore')
        ? jsonResp(200, { status: 'restored' })            // no job_id
        : jsonResp(404, { detail: 'Job not found' })),
});
const noId = await run("authFetch('/property-space/AAA')");
ok(noId.status === 404, 'the caller gets its own 404');
ok(toasts.length === 1 && /could not be registered again/.test(toasts[0].message),
   'and the user is told rather than left with an empty console', toasts.map(t => t.message));
ok(run('_jobRecoveredTo') === null, 'with no memo set');

console.log(fails === 0 ? '\nALL PASS' : `\n${fails} FAIL`);
process.exit(fails ? 1 : 0);
})();
