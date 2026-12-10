const { sandbox, ctx, log, vm } = require('./harness.js');
const run = (code) => vm.runInContext(code, ctx);

let fails = 0;
const ok = (cond, name, extra) => {
    if (cond) { console.log('  PASS', name); }
    else { console.log('  FAIL', name, extra === undefined ? '' : extra); fails++; }
};

function jsonResp(status, body) {
    return new sandbox.Response(JSON.stringify(body), {
        status, headers: { 'Content-Type': 'application/json' },
    });
}

// A fake server: JOBS is a Set of live job ids; restore mints a new one.
function makeServer({ live = new Set(['AAA']), restoreStatus = 200, nextId = 'BBB', onRestore } = {}) {
    const calls = [];
    const srv = {
        calls,
        restores: 0,
        fetch: async (url, opts = {}) => {
            calls.push({ url, body: opts.body, method: opts.method });
            if (url.endsWith('/api/session/restore')) {
                srv.restores++;
                if (onRestore) await onRestore();
                if (restoreStatus !== 200) return jsonResp(restoreStatus, { detail: 'File too large' });
                live.add(nextId);
                return jsonResp(200, { job_id: nextId, status: 'restored', al_valid: false });
            }
            // per-job endpoints: /thing/<id> or body.job_id
            const seg = url.split('?')[0].split('/').filter(Boolean);
            let id = seg.find(s => live.has(s) || /^[A-Z]{3}$/.test(s));
            if (!id && typeof opts.body === 'string') {
                try { id = JSON.parse(opts.body).job_id; } catch { /* ignore */ }
            }
            if (id && !live.has(id)) return jsonResp(404, { detail: 'Job not found' });
            return jsonResp(200, { ok: true, saw: id });
        },
    };
    return srv;
}

function reset(srv) {
    sandbox.fetch = srv.fetch;
    run("state.jobId = 'AAA'; _jobRecoveredFrom = null; _jobRecoveredTo = null; "
        + "_rematerializeInFlight = null; _restoreInFlight = false; _sessionEpoch = 0; "
        + "state.proteinData = { filename: 'p.pdb', format: 'pdb', pdb_data: 'ATOM' }; "
        + "state.ligandData = { filename: 'l.sdf', sdf_data: 'SDF', atoms: [], bonds: [] }; "
        + "state.allGeneratedResults = []; state.generatedResults = []; state.fixedAtoms = new Set();");
}

(async () => {
console.log('\n1. helpers');
ok(run("_urlWithJobId('/x/AAA?z=AAA', 'AAA', 'BBB')") === '/x/BBB?z=AAA',
   'url rewrite touches path segments only', run("_urlWithJobId('/x/AAA?z=AAA','AAA','BBB')"));
ok(run("_bodyWithJobId(JSON.stringify({job_id:'AAA',n:1}),'AAA','BBB')") === '{"job_id":"BBB","n":1}',
   'body rewrite replaces job_id');
ok(run("_bodyWithJobId('not json','AAA','BBB')") === 'not json', 'non-JSON body untouched');
ok(run("_requestNamesJobId('/job/AAA', undefined, 'AAA')") === true, 'names job in path');
ok(run("_requestNamesJobId('/generate', JSON.stringify({job_id:'AAA'}), 'AAA')") === true, 'names job in body');
ok(run("_requestNamesJobId('/select-conformer/ZZZ', undefined, 'AAA')") === false, 'other job not matched');
ok(run("_requestNamesJobId('/health', undefined, null)") === false, 'null job never matched');

console.log('\n2. a forgotten job is recovered and the request retried once');
let srv = makeServer({ live: new Set() });   // AAA already gone
reset(srv);
let r = await run("authFetch('/interaction-diagram/' + state.jobId, {method:'POST'})");
ok(r.status === 200, 'retry succeeded', r.status);
ok(srv.restores === 1, 'exactly one restore', srv.restores);
ok(run('state.jobId') === 'BBB', 'state.jobId moved to the new job', run('state.jobId'));
ok(srv.calls.at(-1).url === '/interaction-diagram/BBB', 'retried against the new id', srv.calls.at(-1).url);

console.log('\n3. single-flight: concurrent 404s cause ONE restore');
srv = makeServer({ live: new Set() });
reset(srv);
const urls = ['/compute-interactions/AAA?ligand_idx=-1', '/ligand-properties/AAA/-1',
              '/chemical-space/AAA?method=tsne', '/property-space/AAA', '/affinity-distribution/AAA'];
const rs = await Promise.all(urls.map(u => run(`authFetch(${JSON.stringify(u)})`)));
ok(srv.restores === 1, 'exactly one /api/session/restore for five overlapping 404s', srv.restores);
ok(rs.every(x => x.status === 200), 'all five retried successfully', rs.map(x => x.status));
ok(srv.calls.filter(c => c.url.includes('BBB')).length === 5, 'all five re-addressed');

console.log('\n4. single-flight: a late straggler reuses the memo, no second restore');
// Both requests are issued while the page is on AAA, but the straggler's own
// 404 only arrives AFTER the first request's recovery has finished -- so it
// cannot join the in-flight promise and has to fall back on the memo.
srv = makeServer({ live: new Set() });
const base4 = srv.fetch;
srv.fetch = async (u, o) => {
    if (u.startsWith('/ring-systems/')) await new Promise(r => setTimeout(r, 60));
    return base4(u, o);
};
reset(srv);
const [fast, straggler] = await Promise.all([
    run("authFetch('/property-space/AAA')"),
    run("authFetch('/ring-systems/AAA')"),
]);
ok(fast.status === 200, 'the fast request recovered and retried', fast.status);
ok(srv.restores === 1, 'straggler did NOT start a second restore', srv.restores);
ok(straggler.status === 200 && srv.calls.at(-1).url === '/ring-systems/BBB',
   'straggler re-addressed from the memo', srv.calls.at(-1).url);

console.log('\n5. the memo does not outlive its session');
srv = makeServer({ live: new Set(), nextId: 'BBB' });
reset(srv);
await run("authFetch('/property-space/AAA')");
run("state.jobId = 'AAA'; _sessionEpoch = 7;");   // a reset/upload moved the page off BBB
await run("authFetch('/ring-systems/AAA')");
ok(srv.restores === 2, 'a page no longer on the recovered job recovers afresh', srv.restores);

console.log('\n6. a 404 that is NOT a missing job never recovers');
for (const [detail, where] of [['File not found.', '/files/AAA/x.sdf'], ['Not Found', '/nope/AAA']]) {
    srv = makeServer({ live: new Set(['AAA']) });
    const base = srv.fetch;
    srv.fetch = async (u, o) => (u.includes('/AAA') && !u.includes('restore'))
        ? jsonResp(404, { detail }) : base(u, o);
    reset(srv);
    const resp = await run(`authFetch(${JSON.stringify(where)})`);
    ok(srv.restores === 0 && resp.status === 404, `detail "${detail}" ignored`, srv.restores);
    ok((await resp.json()).detail === detail, '... and its body is still readable by the caller');
}

console.log('\n7. a 400 for a missing ligand index never recovers');
srv = makeServer({ live: new Set(['AAA']) });
const base7 = srv.fetch;
srv.fetch = async (u, o) => u.includes('ligand_idx')
    ? jsonResp(400, { detail: 'Ligand index out of range.' }) : base7(u, o);
reset(srv);
let r7 = await run("authFetch('/compute-interactions/AAA?ligand_idx=99')");
ok(srv.restores === 0 && r7.status === 400, 'a 400 is left alone', srv.restores);

console.log('\n8. no infinite loop: a retry that 404s again is handed back');
srv = makeServer({ live: new Set(), nextId: 'CCC' });
const base8 = srv.fetch;
srv.fetch = async (u, o) => {
    if (u.endsWith('/api/session/restore')) { srv.restores++; return jsonResp(200, { job_id: 'CCC' }); }
    return jsonResp(404, { detail: 'Job not found' });     // never satisfied
};
reset(srv);
let r8 = await run("authFetch('/property-space/AAA')");
ok(r8.status === 404, 'caller gets the 404', r8.status);
ok(srv.restores === 1, 'exactly one restore, no recursion', srv.restores);

console.log('\n9. a restore POST that 413s does not recurse, and nothing throws');
srv = makeServer({ live: new Set(), restoreStatus: 413 });
reset(srv);
let r9 = await run("authFetch('/property-space/AAA')");
ok(r9.status === 404 && srv.restores === 1, 'one failed restore, original 404 returned', [r9.status, srv.restores]);
ok(run('state.jobId') === 'AAA', 'state.jobId untouched on failure');

console.log('\n10. server down: rejection is contained');
srv = makeServer({ live: new Set() });
const base10 = srv.fetch;
srv.fetch = async (u, o) => {
    if (u.endsWith('/api/session/restore')) { srv.restores++; throw new TypeError('Failed to fetch'); }
    return base10(u, o);
};
reset(srv);
let threw = null;
let r10 = await run("authFetch('/property-space/AAA')").catch(e => { threw = e; });
ok(threw === null, 'authFetch did not reject', threw && threw.message);
ok(r10.status === 404 && srv.restores === 1, 'original 404 returned', [r10 && r10.status, srv.restores]);

console.log('\n11. never during a session restore');
srv = makeServer({ live: new Set() });
reset(srv);
run('_restoreInFlight = true');
let r11 = await run("authFetch('/property-space/AAA')");
ok(srv.restores === 0 && r11.status === 404, 'no recovery while a restore holds the screen', srv.restores);
ok(run('state.jobId') === 'AAA', 'state.jobId left to the restore');

console.log('\n12. a restore that takes over mid-flight wins (epoch guard)');
srv = makeServer({ live: new Set(), nextId: 'BBB', onRestore: async () => {
    run("_sessionEpoch++; state.jobId = 'RRR';");       // a real restore's takeover
} });
reset(srv);
let r12 = await run("authFetch('/property-space/AAA')");
ok(run('state.jobId') === 'RRR', 'the restore\'s job id survives', run('state.jobId'));
ok(r12.status === 404, 'the stale request is not retried against a discarded job', r12.status);

console.log('\n13. an upload that lands mid-flight wins (no epoch bump)');
srv = makeServer({ live: new Set(), nextId: 'BBB', onRestore: async () => {
    run("state.jobId = 'UUU';");                        // uploadProtein(), no epoch change
} });
reset(srv);
let r13 = await run("authFetch('/property-space/AAA')");
ok(run('state.jobId') === 'UUU', 'the upload\'s job id survives', run('state.jobId'));
ok(r13.status === 404, 'the stale request is not retried', r13.status);

console.log('\n14. the payload builder is the one used by both paths');
srv = makeServer({ live: new Set() });
reset(srv);
await run("authFetch('/property-space/AAA')");
const sent = JSON.parse(srv.calls.find(c => c.url.endsWith('/api/session/restore')).body);
const built = JSON.parse(run('JSON.stringify(_buildSessionPayload())'));
ok(sent.version === 1, 'version 1, which the endpoint requires');
ok(sent.protein.pdbData === 'ATOM' && sent.ligand.sdfData === 'SDF', 'protein and ligand embedded');
ok(JSON.stringify(Object.keys(sent).sort()) === JSON.stringify(Object.keys(built).sort()),
   'recovery sends exactly the keys _buildSessionPayload() builds');

console.log('\n15. skipJobRecovery opts out entirely');
srv = makeServer({ live: new Set() });
reset(srv);
let r15 = await run("authFetch('/job/AAA', { skipJobRecovery: true })");
ok(srv.restores === 0 && r15.status === 404, 'opted-out call gets its raw 404', srv.restores);

console.log('\n16. pollGeneration reports a lost run and does not spin');
srv = makeServer({ live: new Set() });
reset(srv);
let pollErr = null;
await run("pollGeneration('AAA', document.getElementById('f'), document.getElementById('t'), undefined)")
    .catch(e => { pollErr = e; });
ok(pollErr !== null, 'the poller rejected rather than looping');
ok(pollErr && /results are lost/.test(pollErr.message), 'with a plain lost-run message', pollErr && pollErr.message);
ok(srv.restores === 1, 'and recovered the job anyway', srv.restores);
ok(run('state.jobId') === 'BBB', 'page left on a working job', run('state.jobId'));
const polls = srv.calls.filter(c => c.url.startsWith('/job/'));
ok(polls.length === 1, 'polled once, no backoff retries on a gone job', polls.length);

console.log('\n17. a captured job id still reads as current after a recovery');
srv = makeServer({ live: new Set() });
reset(srv);
await run("authFetch('/property-space/AAA')");
ok(run("_isCurrentJob('AAA')") === true, 'the forgotten id is still "this session"');
ok(run("_isCurrentJob('BBB')") === true, 'so is the id that replaced it');
ok(run("_isCurrentJob('ZZZ')") === false, 'an unrelated id is not');
run("state.jobId = null");
ok(run("_isCurrentJob('AAA')") === false, 'after a RESET nothing is current');
ok(run("_isCurrentJob(null)") === true, 'null matches a reset page, as `===` did');

console.log(fails === 0 ? '\nALL PASS' : `\n${fails} FAILURE(S)`);
process.exit(fails === 0 ? 0 : 1);
})();
