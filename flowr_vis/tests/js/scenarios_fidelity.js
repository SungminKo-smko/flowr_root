// Throwaway: the "silent only when faithful" rules added after review.
const { sandbox, ctx, log, vm, toasts, elFor, makeEl } = require('./harness.js');
const run = (code) => vm.runInContext(code, ctx);

let fails = 0;
const ok = (cond, name, extra) => {
    if (cond) console.log('  PASS', name);
    else { console.log('  FAIL', name, extra === undefined ? '' : JSON.stringify(extra)); fails++; }
};
const jsonResp = (status, body) => new sandbox.Response(JSON.stringify(body), {
    status, headers: { 'Content-Type': 'application/json' } });

function makeServer({ alValid = true, nextId = 'BBB', uploadsOk = true } = {}) {
    const srv = { calls: [], restores: 0, uploads: [] };
    srv.fetch = async (url, opts = {}) => {
        srv.calls.push({ url, body: opts.body, method: opts.method });
        if (url.endsWith('/api/session/restore')) {
            srv.restores++;
            return jsonResp(200, { job_id: nextId, status: 'restored', al_valid: alValid });
        }
        if (url.includes('/upload_prior_center/')) {
            srv.uploads.push(url);
            return uploadsOk ? jsonResp(200, { filename: 'centre.xyz', prior_cloud: null })
                             : jsonResp(500, { detail: 'nope' });
        }
        if (url.includes('/upload/adme-model/')) {
            srv.uploads.push(url);
            return uploadsOk
                ? jsonResp(200, { filename: 'adme_m.pt', model_url: `http://h/files/${nextId}/adme_m.pt?token=T` })
                : jsonResp(500, { detail: 'nope' });
        }
        if (url.includes(`/${nextId}`) || (typeof opts.body === 'string' && opts.body.includes(nextId))) {
            return jsonResp(200, { ok: true });
        }
        return jsonResp(404, { detail: 'Job not found' });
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
      + "_restoreInFlight = false; _sessionEpoch = 0; "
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
}

(async () => {
console.log('\nB1. an unsaved finetune that died with the job');
let srv = makeServer({ alValid: false });
reset(srv);
run("state._alFinetuned = true; state._alCheckpointSaved = false; "
  + "state._alCkptPath = '/jobs/AAA/finetuned_last.ckpt'; state._alRound = 2; "
  + "_selectedCkptPath = '/jobs/AAA/finetuned_last.ckpt';");
run('_updateModelCard()');
ok(elFor('#model-card-name').textContent === 'LoRA-finetuned (Round 2)',
   'the card claims the finetune before the recovery', elFor('#model-card-name').textContent);
let r = await run("authFetch('/interaction-diagram/AAA', {method:'POST'})");
ok(r.status === 200, 'the request still succeeded — the page keeps working', r.status);
ok(run('state._alFinetuned') === false, 'state._alFinetuned cleared');
ok(run('state._alCkptPath') === null, 'the dead path cleared');
ok(run('_selectedCkptPath') === '/ckpts/base.ckpt', 'selection back to the base ckpt', run('_selectedCkptPath'));
ok(elFor('#model-card-name').textContent === 'base',
   'the card now names what will actually run', elFor('#model-card-name').textContent);
ok(toasts.length === 1 && /unsaved finetuned model was lost/.test(toasts[0].message),
   'and the user is told once, plainly', toasts);
ok(toasts[0]?.type === 'error', 'as an error toast');

console.log('\nB1b. a page that never finetuned is told nothing');
srv = makeServer({ alValid: false });
reset(srv);
r = await run("authFetch('/interaction-diagram/AAA', {method:'POST'})");
ok(r.status === 200 && toasts.length === 0, 'al_valid:false alone is not a loss', toasts);
ok(run('_jobRecoveredLosses.size') === 0, 'and fidelity is intact');

console.log('\nB1c. a saved finetune the server still has is left alone');
srv = makeServer({ alValid: true });
reset(srv);
run("state._alFinetuned = true; state._alCheckpointSaved = true; state._alCkptPath = '/saved/ft.ckpt'; state._alRound = 1;");
await run("authFetch('/interaction-diagram/AAA', {method:'POST'})");
ok(run('state._alFinetuned') === true && toasts.length === 0, 'kept, and silent', toasts);

console.log('\nM1. the prior-centre file is re-uploaded from the live input');
srv = makeServer();
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
r = await run("authFetch('/property-space/AAA')");
ok(srv.uploads.some(u => u === '/upload_prior_center/BBB'),
   're-uploaded into the new job', srv.uploads);
ok(run('state._uploadedPriorCenterFilename') === 'centre.xyz', 'filename still valid');
ok(toasts.length === 0, 'faithful, so silent', toasts);
ok(run('_jobRecoveredLosses.size') === 0, 'fidelity intact');

console.log('\nM1b. no bytes to re-upload: cleared and reported');
srv = makeServer();
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [];                 // user reloaded, input empty
elFor('#prior-center-filename').textContent = 'centre.xyz';
r = await run("authFetch('/property-space/AAA')");
ok(run('state._uploadedPriorCenterFilename') === null,
   'the stale filename is cleared so the server cannot half-use it');
ok(elFor('#prior-center-filename').textContent === '', 'and the label stops showing it');
ok(toasts.length === 1 && /prior-centre file was lost/.test(toasts[0].message), 'reported', toasts);
ok(run('_jobRecoveredLosses.size') > 0, 'fidelity marked lost');
ok(r.status === 200, 'the analysis request itself still went through', r.status);

console.log('\nM1c. an upload that fails server-side is also reported');
srv = makeServer({ uploadsOk: false });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
await run("authFetch('/property-space/AAA')");
ok(run('state._uploadedPriorCenterFilename') === null && toasts.length === 1,
   'a 500 on the re-upload is a loss, not a silent success', toasts);

console.log('\nM2. the ADMET model is re-uploaded and the retried body re-addressed');
srv = makeServer();
reset(srv);
const entry = makeEl('#adme-entry-1');
entry.dataset.modelUrl = 'http://h/files/AAA/adme_m.pt?token=T';
entry.dataset.modelFilename = 'adme_m.pt';
const fileInput = makeEl('.adme-model-file');
fileInput.files = [new sandbox.File('m.pt')];
const nameSpan = makeEl('.adme-model-name');
nameSpan.textContent = 'adme_m.pt';
entry.querySelector = (sel) => ({ '.adme-model-file': fileInput, '.adme-model-name': nameSpan,
                                  '.adme-name': { value: 'Caco2' } }[sel]);
sandbox.__qsa = admeQsa([entry]);
const genBody = JSON.stringify({
    job_id: 'AAA',
    adme_filter: [{ name: 'Caco2', model_file: 'adme_m.pt', model_url: 'http://h/files/AAA/adme_m.pt?token=T' }],
});
r = await run(`authFetch('/generate', { method: 'POST', body: ${JSON.stringify(genBody)} })`);
ok(srv.uploads.some(u => u === '/upload/adme-model/BBB'), 're-uploaded into the new job', srv.uploads);
ok(entry.dataset.modelUrl.includes('/files/BBB/'), 'the entry now points at the new job', entry.dataset.modelUrl);
ok(toasts.length === 0, 'faithful, so silent', toasts);
const retried = srv.calls.at(-1);
ok(retried.url === '/generate', 'the generate retry happened', retried.url);
const sent = JSON.parse(retried.body);
ok(sent.job_id === 'BBB', 'body job_id rewritten');
ok(sent.adme_filter[0].model_url === 'http://h/files/BBB/adme_m.pt?token=T',
   'and so is the /files/ URL the worker downloads', sent.adme_filter[0].model_url);
ok(r.status === 200, 'the run was accepted', r.status);

console.log('\nM2b. no bytes: cleared, reported, and /generate NOT retried');
srv = makeServer();
reset(srv);
const entry2 = makeEl('#adme-entry-2');
entry2.dataset.modelUrl = 'http://h/files/AAA/adme_m.pt?token=T';
entry2.dataset.modelFilename = 'adme_m.pt';
const fi2 = makeEl('.adme-model-file'); fi2.files = [];
const ns2 = makeEl('.adme-model-name'); ns2.textContent = 'adme_m.pt';
entry2.querySelector = (sel) => ({ '.adme-model-file': fi2, '.adme-model-name': ns2,
                                   '.adme-name': { value: 'Caco2' } }[sel]);
sandbox.__qsa = admeQsa([entry2]);
let ref = await refused(run(`authFetch('/generate', { method: 'POST', body: ${JSON.stringify(genBody)} })`));
ok(ref.threw && /was not started/.test(ref.message),
   'the run is refused visibly instead of running without the filter', ref);
ok(entry2.dataset.modelUrl === undefined, 'the dead URL is cleared', entry2.dataset.modelUrl);
ok(ns2.textContent === 'No model selected', 'and the row stops naming the file', ns2.textContent);
ok(toasts.length === 1 && /ADMET model for "Caco2" was lost/.test(toasts[0].message), 'reported', toasts);
ok(run('state.jobId') === 'BBB', 'but the page still has a working job');

console.log('\nM2c. a lossy recovery still retries ordinary analysis requests');
srv = makeServer();
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");   // will be lost (no bytes)
r = await run("authFetch('/compute-interactions/AAA?ligand_idx=-1')");
ok(r.status === 200, 'interactions read only the ligands, so they are retried', r.status);
ok(run('_jobRecoveredLosses.size') > 0, 'even though fidelity was lost');

console.log('\nM2d. a lost unsaved finetune is REPORTED, and nothing is refused');
// Not gated, and this scenario asserted the opposite until round six showed the
// refusal had no exit: both Generate and finetuning were blocked until a
// finetune completed or the checkpoint was swapped, but finetuning was itself
// one of the blocked runs and the active checkpoint's swap button is disabled.
// With one checkpoint in ckpts/sbdd and one in ckpts/lbdd there was no way out
// of the session.
//
// Base IS an acceptable continuation here: the payload sent the base as
// workflow.ckptPath, so the rebuilt job runs it, and the repair resets the five
// AL variables and rewrites the card to say so. Nothing is silently wrong, and
// the message now says what will happen rather than contradicting it.
srv = makeServer({ alValid: false });
reset(srv);
run("state._alFinetuned = true; state._alCkptPath = '/jobs/AAA/finetuned_last.ckpt';");
ref = await refused(run("authFetch('/active-learning/AAA', { method: 'POST', body: '{\"job_id\":\"AAA\",\"indices\":[0]}' })"));
ok(ref.threw === false && ref.status === 200,
   'a finetune from the base checkpoint goes ahead', ref);
ok(run("_jobRecoveredLosses.has('finetune')") === true, 'the loss is on the record');
ok(toasts.some(t => /registered with on the landing page/.test(t.message)),
   'and the message says what will happen, which is what happens', toasts.map(t => t.message));
ok(run('state._alFinetuned') === false && run('state._alRound') === 0,
   'with the AL state reset so the card and the server agree');
const genAfterFinetuneLoss = await refused(
    run("authFetch('/generate', { method: 'POST', body: '{\"job_id\":\"AAA\"}' })"));
ok(genAfterFinetuneLoss.threw === false,
   'and generating is not refused either -- that is what had no exit');

console.log('\nM2e. ... and NOT by a loss a finetune does not depend on');
srv = makeServer({ uploadsOk: false });
reset(srv);
run("state._uploadedPriorCenterFilename = 'centre.xyz'");
elFor('#prior-center-file').files = [new sandbox.File('centre.xyz')];
r = await run("authFetch('/active-learning/AAA', { method: 'POST', body: '{\"job_id\":\"AAA\",\"indices\":[0]}' })");
ok(r.status === 200, 'a lost prior-centre file does not stop a finetune', r.status);
ok(run("_jobRecoveredLosses.has('priorCenter')") === true, 'though the loss is recorded');
ok(toasts.length === 1, 'and reported', toasts);

console.log('\nm4. the conformer list cannot survive, and says so');
srv = makeServer();
reset(srv);
run("state._conformerJobId = 'AAA'");
ref = await refused(run("authFetch('/select-conformer/AAA', { method:'POST', body: '{\"conformer_idx\":0}' })"));
ok(run('state._conformerJobId') === null, 'the stale conformer job id is dropped');
ok(toasts.some(t => /conformer list was lost/.test(t.message)), 'the loss is reported', toasts);
ok(ref.threw, 'and the select is not retried into a 400', ref);

console.log('\nm4b. _selectConformer refuses a grid whose job is gone');
reset(srv);
srv.calls.length = 0;          // this scenario asserts on "no call at all"
run("state._conformerJobId = null");
await run("_selectConformer('AAA', 0, [])");
ok(toasts.length === 1 && /conformer list has expired/.test(toasts[0].message),
   'it says so instead of firing a doomed request', toasts);
ok(!srv.calls.some(c => c.url.includes('/select-conformer/')), 'no request was made');

console.log('\nm1. _loadRefProperties keeps a 200 that crosses a recovery');
srv = makeServer();
sandbox.fetch = async (url, opts = {}) => {
    srv.calls.push({ url });
    if (url.endsWith('/api/session/restore')) { srv.restores++; return jsonResp(200, { job_id: 'BBB', al_valid: true }); }
    if (url.includes('/ligand-properties/AAA/')) return jsonResp(404, { detail: 'Job not found' });
    if (url.includes('/ligand-properties/BBB/')) return jsonResp(200, { properties: { NumHeavyAtoms: 9, MolWt: 180.1 } });
    return jsonResp(200, {});
};
toasts.length = 0;
run("state.jobId = 'AAA'; _jobRecoveredFrom = null; _jobRecoveredTo = null; _jobRecoveredLosses = new Map(); "
  + "_rematerializeInFlight = null; _restoreInFlight = false; _sessionEpoch = 0; _refLoad = null; _refChanges = 0; "
  + "state.proteinData = { filename:'p.pdb', format:'pdb', pdb_data:'ATOM' }; "
  + "state.ligandData = { filename:'l.sdf', sdf_data:'SDF', atoms: [], bonds: [], num_heavy_atoms: 9, smiles_noH: 'CC(=O)Oc1ccccc1' }; "
  + "state.allGeneratedResults = []; state.generatedResults = []; state.fixedAtoms = new Set(); "
  + "state._alFinetuned = false; state._conformerJobId = null; state._uploadedPriorCenterFilename = null; "
  + "_initialCkptPath = '/ckpts/base.ckpt'; _selectedCkptPath = '/ckpts/base.ckpt';");
await run('_loadRefProperties()');
ok(run('state.jobId') === 'BBB', 'the job was recovered mid-request', run('state.jobId'));
ok(run('!!state.ligandData.ref_properties') === true,
   'the 200 that arrived across the recovery was KEPT, not discarded');
ok(run('_refLoad') === null, 'and the load slot was released, so the tab is not wedged');

console.log('\nm1b. a RESET mid-request is still treated as stale');
toasts.length = 0;
sandbox.fetch = async (url) => {
    if (url.includes('/ligand-properties/')) { run("state.jobId = null"); return jsonResp(200, { properties: { NumHeavyAtoms: 9, MolWt: 180.1 } }); }
    return jsonResp(200, {});
};
run("state.jobId = 'CCC'; _refLoad = null; _refChanges = 0; _jobRecoveredFrom = null; _jobRecoveredTo = null; "
  + "state.ligandData = { filename:'l.sdf', atoms: [], bonds: [], num_heavy_atoms: 9, smiles_noH: 'CC' };");
await run('_loadRefProperties()');
ok(run('!!state.ligandData.ref_properties') === false,
   'a genuinely stale reply is still dropped');

console.log(fails === 0 ? '\nALL PASS' : `\n${fails} FAILURE(S)`);
process.exit(fails === 0 ? 0 : 1);
})();
