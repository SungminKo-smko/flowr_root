/* ==========================================================================
   PRIISM Visualization – Application JavaScript
   ========================================================================== */

const API_BASE = '';

/* ==========================================================================
   Forgotten-job recovery
   --------------------------------------------------------------------------
   The server drops a job (and deletes its upload directory — the protein and
   the ligand with it) once it has been idle for its TTL. An open page is
   therefore walking around with a job id the server may no longer have, and
   it finds out only when the next per-job request comes back 404. Before
   this, that 404 was the end of the Interactions panel, Generate, Save ligand
   and the prior-cloud preview, with nothing on screen to say why.

   It does not have to be. The page already holds everything the server needs
   to rebuild its side: _buildSessionPayload() embeds the protein PDB text,
   the ligand SDF and every generated round, and POST /api/session/restore
   consumes exactly that and hands back a fresh job id. So a lost job is
   recovered QUIETLY, in place, and the request that discovered it is retried
   once against the new id.

   Everything about that lives in authFetch below, the one funnel every fetch
   call site in this file goes through — there is no raw `fetch` here outside
   it, and there are over fifty call sites. A per-call-site fix would have had
   to be written fifty times and would have been missed on the fifty-first.
   ========================================================================== */

/* The server's exact 404 body for a job it no longer has. _get_user_job()
   (server.py) is the only place that raises it, and every per-job endpoint
   goes through that function, so this one string covers all of them.

   Matched exactly, because the server's OTHER 404s must not start a recovery
   and the detail is the only thing that distinguishes them:
     - "File not found."  GET /files/{job}/{name}, a missing file inside a job
                          that still exists;
     - "Not Found"        FastAPI's own answer to an unknown route, which no
                          amount of re-registering could fix.
   A missing ligand index is not in that list because it is a 400, not a 404
   (_ERR_LIGAND_IDX_RANGE), and so is create_denovo_job()'s "SBDD pocket-only
   mode requires an existing job_id" — the one call that answers a forgotten
   job with something other than this detail, and whose caller ignores the
   non-OK reply anyway; the prior-cloud preview that follows it does 404 here
   and does recover. Neither reaches the check below at all. */
const _JOB_GONE_DETAIL = 'Job not found';

/* The last recovery's outcome: the job id that was found to be gone, and the
   one that replaced it. This is the second half of single-flight.

   The in-flight promise in _rematerializeJob() covers requests whose 404s
   overlap. These two cover the ones that do not: the results panel fires
   several per-job requests together, and a slow one can come back 404 well
   after a faster one's recovery has already finished. Without this memo that
   straggler would start a SECOND /api/session/restore, create a second job
   and overwrite state.jobId with it, throwing away the job the earlier
   requests had just been re-addressed to. With it, the straggler is simply
   re-addressed to the job that already replaced its own. */
let _jobRecoveredFrom = null;
let _jobRecoveredTo = null;

/* WHAT that recovery failed to rebuild, as a set of _LOSS_BLOCKS keys. Written
   by the same recovery that writes the pair above.

   A recovery is silent only when it is faithful. Where it is not, the user is
   told (_reportRecoveryLosses) and the requests whose RESULT would depend on
   the missing piece are refused — see _recoveryBlocks(). Carrying on with a
   quietly wrong answer is worse than the 404 this feature replaced: the 404 at
   least stopped the user.

   A MAP of kind -> the SET of sentences the user was shown for it, keyed so
   that a rule can be looked up per kind and so that a SECOND recovery can carry
   forward what the first one never resolved.

   A set of sentences and not one sentence, because a kind can be lost more than
   once in a single recovery: _reuploadAdmeModels() pushes a loss per failed row,
   so losing the models for Caco2 and hERG together produced two `adme` entries.
   Collapsing them named only the last, and then the refusal told the user to put
   back "what the message above says was lost" when no message had ever mentioned
   Caco2 — they fixed hERG and were refused again with nothing to go on. The
   refusal now names every outstanding sentence itself, so the two cannot
   disagree even if the toast has been dismissed.

   A map and not a boolean, which is what it used to be, because one boolean
   made every loss block every run. state._conformerJobId is never cleared after
   an upload or a conformer pick, so any session that had ever generated
   conformers from a SMILES was judged lossy on every recovery, and pressing
   Generate then produced `Generation failed: {"detail":"Job not found"}` — the
   exact message this whole change exists to remove — alongside a toast about
   conformers that had nothing to do with generating. */
let _jobRecoveredLosses = new Map();

// The in-progress repair of a recovered job, or null. A run-starting request
// awaits it: see the barrier at the top of authFetch() for why state.jobId
// having moved is not enough to make such a request safe to send.
let _repairInFlight = null;

/**
 * Which kind of run a request starts, or null if it starts none.
 *
 * These three are the requests that begin GPU work from inputs a recovery can
 * fail to rebuild. Everything else the page asks for — interaction diagrams,
 * properties, chemical and property space, affinity distributions, saving
 * ligands — reads only the ligands and the protein, both of which are rebuilt
 * exactly, so those go ahead whatever else was lost.
 *
 * Matched on the whole path, not a substring: `/generate-conformers` must not
 * be caught by `/generate`.
 */
function _runKind(url) {
    const [path] = String(url).split('?');
    if (path === `${API_BASE}/generate`) return 'generate';
    if (path.startsWith(`${API_BASE}/active-learning/`)) return 'activeLearning';
    if (path.startsWith(`${API_BASE}/select-conformer/`)) return 'selectConformer';
    return null;
}

function _isRunStartingRequest(url) {
    return _runKind(url) !== null;
}

/**
 * For each thing a recovery can lose, which kinds of run it actually stops.
 *
 * Read from the request each run sends, not from intuition:
 *
 *  - `priorCenter` — the uploaded file _resolve_prior_center() reads while
 *    sampling. A generation field; absent, sampling falls back to the default
 *    centre with no error at all.
 *  - `adme` — `adme_filter[].model_url`, which the worker downloads for a
 *    generation run. Also a generation field.
 *  - `finetune` — the checkpoint itself: the model a run samples from AND the
 *    base the next finetuning round continues from. The only loss that stops
 *    both.
 *  - `conformers` — the server-computed conformer list, which only
 *    /select-conformer reads. The session payload does not carry it, so every
 *    recovery loses it; that is why it must not be allowed to stop a run.
 *
 * ActiveLearningRequest carries job_id, indices, prev_round_iterations, the
 * LoRA hyperparameters and ckpt_path — no adme_filter and no prior centre — so
 * neither of those can change a finetuning round's result.
 */
const _LOSS_BLOCKS = {
    priorCenter: {
        runs: ['generate'],
        // Only a run that will READ the file. prior_center_filename goes into
        // the payload inside `if (mode === 'fragment_growing')`, and only when
        // no centre has been placed by hand — placed coordinates take priority,
        // and in THAT branch they travel as prior_center_coords. Blocking
        // unconditionally meant: fragment growing with an uploaded .xyz, an idle
        // recovery loses it, the user switches to de novo — and Generate was
        // refused for a file the run would not have opened, with the panel
        // hidden so there was no way to re-upload. Generation was dead for the
        // rest of the session.
        //
        // Read from the BODY, not from state. The body is what will be sent; the
        // state can move between building it and sending it (the repair this
        // gate waits for takes as long as the uploads take, and the viewer's
        // placement listeners stay live because _freezeSidebar() disables the
        // pane, not the canvas). A centre committed inside that window made a
        // state-reading predicate pass while the body still carried no
        // coordinates and still named the lost file.
        stillMatters: (req) => {
            const mode = req && 'gen_mode' in req ? req.gen_mode : state?.genMode;
            if (mode !== 'fragment_growing') return false;
            // The body is authoritative when it exists: coordinates are written
            // only in the fragment-growing branch, so their absence there means
            // this run has none. A click in substructure mode also sets
            // state._priorPlacedCenter, and that one never becomes
            // prior_center_coords, which is why state cannot stand in for it.
            if (req && 'gen_mode' in req) return !req.prior_center_coords;
            return !state?._priorPlacedCenter;
        },
    },
    adme: {
        runs: ['generate'],
        // Only while this REQUEST carries a filter whose model the recovery
        // emptied. The body says which filters are in the run — none at all when
        // #filter-adme is off (buildAdmeFilterPayload returns null), and none for
        // a row that has been removed — and the marked rows say which NAMES lost
        // a model.
        //
        // Matched on the name alone, deliberately. The body's own model_url is
        // not evidence either way: the gate rewrites `/files/<old>/` to
        // `/files/<new>/` throughout the body before this runs, and it does that
        // unconditionally (it has to — see _gateRunStartingRequest), so a model
        // that was NEVER put back still arrives here with a plausible-looking
        // URL under the new job id. Reading it would have let exactly the run
        // this rule exists to stop go through.
        stillMatters: (req) => {
            const filters = Array.isArray(req?.adme_filter) ? req.adme_filter : [];
            if (filters.length === 0) return false;
            const lost = _lostAdmeNames();
            return filters.some(f => lost.has(f?.name));
        },
        // Separate from stillMatters(), and answering a different question: not
        // "can this loss still reach THIS run" but "has the user dealt with it at
        // all". A session can have several ADMET filters and lose more than one
        // model, so one successful re-upload must not clear the kind. Reads the
        // DOM because there is no request in hand here, and reads it fresh so it
        // is also right when a marked row was removed instead of refilled.
        unresolved: () => _lostAdmeNames().size > 0,
    },
    // REPORTED, never refused — and the two have to agree.
    //
    // The repair already makes the page and the server consistent: the payload
    // sent workflow.ckptPath = _initialCkptPath for an unsaved finetune, so the
    // rebuilt job runs that same checkpoint, and the repair
    // resets _alFinetuned, _alCkptPath, _alCheckpointSaved, _alRound and
    // _selectedCkptPath and rewrites the model card to match. Nothing is
    // silently wrong, and the message says what will happen: "the next round
    // continues from the checkpoint it was registered with".
    //
    // _initialCkptPath is NOT "the base checkpoint" in the user's sense: it is
    // whatever was registered on the landing page, and a mid-session swap
    // (confirmLoadCheckpoint) moves _selectedCkptPath without touching it. So a
    // session that swapped and then finetuned comes back on the landing-page
    // checkpoint, not the swapped one. The card is set from the same variable,
    // and server.py reads workflow.ckptPath, so the three agree — but the
    // message has to say which checkpoint it means, because the user cannot
    // guess it.
    //
    // Refusing on top of that contradicted the message and had no exit. Both
    // Generate and finetuning were blocked until a finetune completed or the
    // checkpoint was swapped — but finetuning was one of the blocked runs, and
    // the active checkpoint's own swap button is disabled, so a deployment with
    // one checkpoint in ckpts/sbdd and one in ckpts/lbdd left no way out at all.
    finetune: { runs: [] },
    conformers: {
        runs: ['selectConformer'],
        // Reachable, via the click's OWN 404. _selectConformer()'s
        // `state._conformerJobId !== jobId` check passes (no recovery has
        // happened yet), POST /select-conformer/<gone> answers 404, the recovery
        // nulls _conformerJobId and records this loss, and the retry is refused
        // here. A repair that throws outright is a second route, since that
        // marks every kind lost. An earlier version of this comment claimed the
        // rule could never fire, on the assumption that the recovery always
        // precedes the click.
    },
};

/**
 * The user has put back something a recovery lost, so stop refusing runs for it.
 *
 * Without this the refusal is permanent: the loss set is written once per
 * recovery and never revised, so re-choosing the prior-centre file left Generate
 * failing with the same message for the rest of the session — the page telling
 * the user to fix something and then ignoring that they had.
 *
 * Called from the ordinary success paths, not from the repair: it is the same
 * event either way (that input now exists on the server), and the ordinary path
 * is the one the user takes.
 *
 * `adme` is the one kind a single success does not settle, because a session can
 * have several ADMET filters and lose more than one model. The repair marks each
 * entry it had to clear with `dataset.modelLost`, so the kind is cleared only
 * once no entry still carries the marker.
 */
function _recoveryLossFixed(kind) {
    if (!_jobRecoveredLosses.has(kind)) return;
    // `adme` is the one kind a single success does not settle; its rule says so
    // with unresolved(). NOT stillMatters(), which asks whether the loss can
    // still affect a run — for the prior centre that stays true while the mode
    // is fragment growing, so reusing it here meant a successful re-upload never
    // cleared the block.
    const rule = _LOSS_BLOCKS[kind];
    if (rule?.unresolved && rule.unresolved()) return;
    _jobRecoveredLosses.delete(kind);
    console.info(`Recovery loss "${kind}" has been made good; runs needing it are allowed again.`);
}

/**
 * The names of the ADMET filters whose model a recovery could not put back.
 *
 * Names and not a count, so a request can be judged filter by filter: the body
 * carries the filters this run will apply, and only the ones that both lost a
 * model and are still in the run can affect it.
 */
function _lostAdmeNames() {
    const names = new Set();
    document.querySelectorAll('#adme-filter-entries .adme-entry[data-model-lost]')
        .forEach((entry) => {
            const name = entry.querySelector('.adme-name')?.value?.trim();
            if (name) names.add(name);
        });
    return names;
}

/**
 * Every sentence still outstanding, in {kind, message} form, deduplicated.
 *
 * One reading of the map for both the toast and the refusal, so that the two
 * cannot describe different subsets of the same problem.
 */
function _outstandingLossReport() {
    const seen = new Set();
    const out = [];
    for (const [kind, messages] of _jobRecoveredLosses) {
        for (const message of messages) {
            if (seen.has(message)) continue;
            seen.add(message);
            out.push({ kind, message });
        }
    }
    return out;
}

/**
 * The outstanding losses as prose, with the number agreement the readers need.
 *
 * ONE place that turns the fragments into a sentence, because there are two
 * readers — the sticky toast and the gate's refusal — and when they disagreed
 * about which losses they were describing, the refusal told the user to put back
 * something no message had named.
 *
 * NUMBERED rather than comma-joined. Each fragment is written to follow "…but "
 * and is a whole sentence ending in a full stop, and the finetune one is two
 * sentences with an em dash of its own, so "a, and b." put a full stop in front
 * of a lowercase word and read as a mistake. The numbers also tell the user how
 * many things they have to put back before a run will start, which is the thing
 * they actually need to know.
 *
 * @returns {{count: number, list: string, parts: string, those: string}}
 */
function _formatLosses(losses) {
    // Deduplicated here, so both readers get it: several losses can carry the
    // same sentence (a repair that failed outright reports every kind with one
    // explanation) and the user does not need to read it four times.
    const sentences = [...new Set(losses.map(l => l.message))];
    const many = sentences.length > 1;
    return {
        count: sentences.length,
        list: many
            ? sentences.map((s, i) => `(${i + 1}) ${s}`).join(' ')
            : (sentences[0] || ''),
        parts: many ? 'parts of it' : 'part of it',
        those: many ? 'those' : 'that',
    };
}

/**
 * Would sending this request run on something the recovery could not rebuild?
 *
 * `body` is the request body as it will go out, so that a rule can judge the
 * run that is actually being made rather than the state it was built from. The
 * two drift: this gate waits for the repair, and the page stays live while it
 * does.
 */
function _recoveryBlocks(url, body) {
    const kind = _runKind(url);
    if (!kind) return false;
    // The losses belong to the job that was recovered. Once the page has moved
    // off it — a fresh upload, a reset, a restore from a file — they describe a
    // session that is no longer on screen, and refusing a run on the NEW one
    // would be the same over-blocking in another costume. _jobRecoveredTo is
    // written in the same breath as the loss set, so it is never null here while
    // the set is non-empty.
    if (_jobRecoveredTo && state?.jobId !== _jobRecoveredTo) return false;
    let req = null;
    if (typeof body === 'string') {
        try {
            req = JSON.parse(body);
        } catch {
            req = null;      // a FormData or a non-JSON body: the rules fall back
        }
    }
    for (const lost of _jobRecoveredLosses.keys()) {
        const rule = _LOSS_BLOCKS[lost];
        if (!rule || !rule.runs.includes(kind)) continue;
        // A rule may ask whether the loss can still affect THIS run, reading the
        // request itself (`req`) rather than the live state, which can have moved
        // since the body was built. Where it says no, the run goes ahead:
        // refusing a run whose result cannot depend on what was lost is the same
        // over-blocking in a finer grain, and the user has no way to clear a
        // block they did not cause.
        if (rule.stillMatters && !rule.stillMatters(req)) continue;
        return true;
    }
    return false;
}

/**
 * The gate EVERY request that starts a run passes on its way out.
 *
 * This is the whole rule in one place, and it has to be on the outbound path.
 * The two checks it replaces sat inside conditions — one inside `if
 * (_repairInFlight)`, one inside the 404 handler — so a run was only ever
 * refused while a repair was still running, or when the request itself came
 * back 404. After a LOSSY RECOVERY HAD FINISHED neither was true: state.jobId
 * was valid, POST /generate answered 200, and a real run started that sampled
 * from the default prior centre and reported success. That is exactly the
 * outcome the rule exists to prevent, and it was reachable by the ordinary
 * route — press Generate a second time after reading the loss message.
 *
 * Three things happen here, in this order, and the order matters:
 *
 *  1. Wait for a repair in flight, so the decision is made on the real loss set
 *     rather than on the pessimistic default it starts from.
 *  2. Re-address the request. A body built before or during a recovery can name
 *     the job that is gone, and in the ADMET case the stale name is inside
 *     `adme_filter[].model_url` where no job-id test can see it. Both rewrites
 *     are no-ops when the old id does not occur.
 *  3. Refuse, if what was lost is something THIS kind of run depends on.
 *
 * Throwing, not answering with a 404: the request was never sent, so there is
 * no server reply to hand back, and the catch around it is where the user is
 * looking. The 404 gate used to return the server's original 404 instead, which
 * meant the same condition produced two different outcomes depending on how it
 * was reached — one of them a bare `{"detail":"Job not found"}`.
 *
 * Two of the three callers show e.message: startGeneration() puts it in a toast
 * AND the failure card, and startActiveLearning() writes it into
 * #al-error-message. _selectConformer() does NOT — its catch says only "Failed
 * to select conformer", so a conformer run refused here loses the detail. It CAN
 * reach this gate, by its own click's 404 (see the note on `conformers` in
 * _LOSS_BLOCKS); an earlier version of this paragraph said it could not, and
 * before that one claimed all three showed the message.
 *
 * @returns {Promise<{url: string, options: object}>} the request to send.
 */
async function _gateRunStartingRequest(url, options) {
    if (!_isRunStartingRequest(url)) return { url, options };
    if (_repairInFlight) await _repairInFlight;
    if (_jobRecoveredFrom && _jobRecoveredTo) {
        url = _urlWithJobId(url, _jobRecoveredFrom, _jobRecoveredTo);
        options = {
            ...options,
            body: _bodyWithJobId(options.body, _jobRecoveredFrom, _jobRecoveredTo),
        };
    }
    if (_recoveryBlocks(url, options.body)) {
        console.warn(
            `Refusing ${url}: the recovery could not rebuild `
            + `${[..._jobRecoveredLosses.keys()].join(', ')}, which this run needs.`,
        );
        // Naming every outstanding sentence, rather than saying "see the message
        // above": that message is a toast the user may have dismissed, and with
        // several losses it never listed them all anyway. Same formatter as the
        // toast, so the two always describe the same set in the same words.
        const { list, parts, those } = _formatLosses(_outstandingLossReport());
        throw new Error(
            'This run was not started: the session had to be registered again and '
            + `${parts} could not be rebuilt — ${list}`
            + ` Put ${those} back, then try again.`
        );
    }
    return { url, options };
}

/**
 * Is `jobId` still the job this page is on — counting a job that was
 * re-registered after the server forgot it as the same job?
 *
 * For a caller that captured state.jobId before an await and compares it
 * after. A bare `!==` is wrong for that now: a recovery replaces state.jobId
 * mid-flight, and such a guard would read the change as "RESET, or another
 * session loaded" and throw away an answer that is in fact about the session
 * still on screen.
 *
 * There are two such guards in this file and both were broken by it, in the
 * same way and silently: the prior-cloud preview dropped a cloud it had just
 * fetched, and _loadRefProperties() dropped a 200 and left the Properties tab
 * reading "Loading properties…" for ever. Both are features the forgotten job
 * used to break outright, so both would have gone on being broken for a new
 * reason with the recovery working perfectly underneath them.
 *
 * A RESET or a real session restore still reads as stale, which is what those
 * guards are there for: neither sets the memo, so neither can match here.
 */
function _isCurrentJob(jobId) {
    if (state.jobId === jobId) return true;
    return !!jobId && jobId === _jobRecoveredFrom && state.jobId === _jobRecoveredTo;
}

/**
 * Does this request actually name `jobId`?
 *
 * Asked BEFORE a recovery is started, not after it, so that a 404 from a
 * request addressed to some OTHER job cannot set a pointless re-registration
 * going. There is one such request in the app: POST /select-conformer/{id}
 * uses the conformer job (state._conformerJobId), which holds server-computed
 * conformers the session payload does not carry and so could not be rebuilt
 * from it anyway.
 *
 * Two places to look, because the job id is in the path for every per-job
 * endpoint except POST /generate, which carries it in the body (and POST
 * /active-learning/{job_id}, which carries it in both).
 */
function _requestNamesJobId(url, body, jobId) {
    if (!jobId) return false;
    const [path] = String(url).split('?');
    // Whole path segments, not a substring search: the id is 8 hex-ish
    // characters, short enough to turn up by accident inside a query value.
    if (path.split('/').includes(jobId)) return true;
    if (typeof body !== 'string') return false;
    try {
        const parsed = JSON.parse(body);
        return !!parsed && typeof parsed === 'object' && parsed.job_id === jobId;
    } catch {
        return false;
    }
}

/** Replace whole path segments equal to `oldId`. Query string left alone. */
function _urlWithJobId(url, oldId, newId) {
    const [path, query] = String(url).split('?');
    const rewritten = path.split('/').map(seg => (seg === oldId ? newId : seg)).join('/');
    return query === undefined ? rewritten : `${rewritten}?${query}`;
}

/**
 * Re-address a JSON body from `oldId` to `newId`.
 *
 * Two things in a body can name a job:
 *
 *  - the top-level `job_id`. POST /generate is why this matters: it is the one
 *    per-job endpoint whose job id is in the BODY and not in the path, so
 *    rewriting only the URL would retry Generate against the job that has just
 *    been established to be gone. Parsed and re-serialised rather than
 *    string-replaced, because an 8-character job id is short enough to collide
 *    with something else in a payload that also carries SMILES, filenames and
 *    float lists.
 *
 *  - a `/files/{job_id}/{name}` URL. The ADMET model the worker downloads is
 *    passed as one of these inside `adme_filter[].model_url`, built when the
 *    file was uploaded and so pointing into the deleted job directory. The
 *    recovery re-uploads the file under the same name before any retry, so the
 *    same path under the NEW id is the file the worker wants. Rewritten as
 *    text, on the whole body, because `/files/<the exact 8-char id>/` cannot
 *    occur in a SMILES string or a coordinate list, and because it then covers
 *    any future job-scoped URL without this function having to know the field.
 *
 * A FormData body (the uploads) names its job only in the path and is handed
 * back untouched, which is safe to re-send because fetch serialises a FormData
 * afresh for each request rather than consuming it.
 */
function _bodyWithJobId(body, oldId, newId) {
    if (typeof body !== 'string') return body;
    let out = body;
    try {
        const parsed = JSON.parse(out);
        if (parsed && typeof parsed === 'object' && parsed.job_id === oldId) {
            out = JSON.stringify({ ...parsed, job_id: newId });
        }
    } catch {
        /* not JSON: the /files/ rewrite below still applies */
    }
    return out.replaceAll(`/files/${oldId}/`, `/files/${newId}/`);
}

/**
 * @param {string} url
 * @param {object} [options]  Ordinary fetch init, plus one extra member:
 *   `skipJobRecovery: true` opts the call out of the recovery below and hands
 *   a 404 straight back. Three callers want that: the /api/session/restore
 *   POST that performs the recovery (it must not be able to recover from its
 *   own failure), and the two progress pollers, which have to report their run
 *   as LOST rather than silently re-address a poll at a job that was never
 *   running. fetch ignores init members it does not know, so it is left in
 *   place rather than deleted.
 */
async function authFetch(url, options = {}) {
    options.credentials = 'include';
    // ── The outbound gate for anything that starts a run ──
    const gated = await _gateRunStartingRequest(url, options);
    url = gated.url;
    options = gated.options;
    // Which job this request is about, taken BEFORE the fetch: a recovery
    // replaces state.jobId, so afterwards there is no way to recover what the
    // request was addressed to. `state` is declared below this function but is
    // long since initialised by the time any call reaches here.
    const jobIdAtIssue = state?.jobId ?? null;
    const resp = await fetch(url, options);

    if (resp.status !== 404 || options.skipJobRecovery) return resp;
    if (!_requestNamesJobId(url, options.body, jobIdAtIssue)) return resp;
    // clone(), because the caller still has to read this body on every path
    // that does not end in a retry. Only ever reached on a 404, whose body is
    // a few dozen bytes, so nothing is buffered on the happy path.
    const detail = await resp.clone().json().then(b => b?.detail).catch(() => null);
    if (detail !== _JOB_GONE_DETAIL) return resp;

    // Recovery declined or failed (server down, a restore in flight, a 413 on
    // an oversized session). _jobIdReplacing() never rejects, so there is no
    // unhandled rejection here; the caller gets the original 404 and its own
    // error path, which is what it would have had anyway.
    const newJobId = await _jobIdReplacing(jobIdAtIssue);
    if (!newJobId || newJobId === jobIdAtIssue) return resp;

    // The retry is a second outbound send, so it passes the SAME gate: the
    // recovery this request's own 404 just triggered may have lost something
    // this run needs. _gateRunStartingRequest() also waits for the repair, which
    // matters here because _jobIdReplacing() deliberately does not — the pollers
    // must not block on a repair — and the memo it answers from carries the
    // pessimistic "everything is lost" default until the repair finishes.
    const retry = await _gateRunStartingRequest(
        _urlWithJobId(url, jobIdAtIssue, newJobId),
        { ...options, body: _bodyWithJobId(options.body, jobIdAtIssue, newJobId) },
    );

    // Plain fetch, not authFetch: that IS the no-infinite-loop guarantee. One
    // retry, never re-entering this function, so a retry that 404s again (or
    // 500s) is handed to the caller exactly as it arrived. `credentials` is
    // already on `options` from the top of this function.
    return fetch(retry.url, retry.options);
}

/**
 * A readable message from a failed response.
 *
 * FastAPI answers a validation error with `detail` as an ARRAY of objects, so
 * `errBody.detail` straight into `new Error()` rendered the toast as
 * "[object Object]". Strings pass through; anything else is summarised.
 */
async function _errorDetail(resp, fallback = 'Request failed') {
    const body = await resp.json().catch(() => null);
    const detail = body?.detail;
    if (typeof detail === 'string' && detail) return detail;
    if (Array.isArray(detail) && detail.length > 0) {
        const first = detail[0];
        const where = Array.isArray(first?.loc) ? ` (${first.loc.join('.')})` : '';
        return `${first?.msg || 'invalid request'}${where}`;
    }
    return `${fallback} (HTTP ${resp.status})`;
}

/* ==========================================================================
   PRIISM palette — the single source for every colour and font used from JS
   --------------------------------------------------------------------------
   The design system itself lives in style.css `:root`. Anything that has a
   token there is READ FROM THE STYLESHEET at load time (`_cssVar`) instead of
   being copied, so the CSS and the JS can never drift apart. style.css is
   linked in <head> before this script, so the CSSOM is already populated when
   this module body runs; the second argument to `_cssVar` is a fallback for a
   missing or failed stylesheet only, never a second source of truth.

   Literals appear in exactly two places, each marked below:
     1. the categorical chart ramp slots the design system has no token for,
     2. pure black/white used as mixing endpoints by `_shade`.

   Everything the 3D viewer draws used to be a third site — the atom markers
   and the fragment-growing prior cloud were all hard-coded here. They are
   now the tokens --selected-viewer, --kept-viewer, --prior-cloud and
   --prior-center, so the viewer and the legends that describe it cannot
   drift. The viewer wants colours as integers rather than CSS strings; that
   conversion happens once in the VIEWER block below (`_hexToInt`), never at
   a call site, so a token stays the only place a value is written.
   ========================================================================== */

function _cssVar(name, fallback) {
    try {
        const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
        return v || fallback;
    } catch {
        return fallback;   // no document (tests, SSR) — fall back to the literal
    }
}

function _hexToRgb(hex) {
    const h = String(hex).trim().replace('#', '');
    const full = h.length === 3 ? h[0] + h[0] + h[1] + h[1] + h[2] + h[2] : h;
    return [
        Number.parseInt(full.substring(0, 2), 16),
        Number.parseInt(full.substring(2, 4), 16),
        Number.parseInt(full.substring(4, 6), 16),
    ];
}

/** `#RRGGBB` → the plain integer the viewer wants for a colour (0xRRGGBB). */
function _hexToInt(hex) {
    const [r, g, b] = _hexToRgb(hex);
    return (r << 16) | (g << 8) | b;
}

function _rgba(hex, alpha) {
    const [r, g, b] = _hexToRgb(hex);
    return `rgba(${r},${g},${b},${alpha})`;
}

/** Mix `hex` toward black (t < 0) or white (t > 0) by |t|. Used only to derive
 *  the darker outline of a token colour, so no new palette literal is needed. */
function _shade(hex, t) {
    const [r, g, b] = _hexToRgb(hex);
    const end = t < 0 ? 0 : 255;          // literal mixing endpoints (3)
    const k = Math.abs(t);
    const mix = (c) => Math.round(c + (end - c) * k);
    const hx = (c) => mix(c).toString(16).padStart(2, '0');
    return `#${hx(r)}${hx(g)}${hx(b)}`;
}

// ── PRIISM tokens, read from style.css :root ──
const PALETTE = {
    ground: _cssVar('--ground', '#EEF1F4'),
    surface: _cssVar('--surface', '#FFFFFF'),
    ink: _cssVar('--ink', '#18212C'),
    ink2: _cssVar('--ink-2', '#52606F'),
    ink3: _cssVar('--ink-3', '#8592A1'),
    line: _cssVar('--line', '#D5DBE3'),
    accent: _cssVar('--accent', '#2F45D3'),
    accentInk: _cssVar('--accent-ink', '#2335A8'),
    accentTint: _cssVar('--accent-tint', '#E9ECFC'),
    danger: _cssVar('--danger', '#C42B1C'),
    dangerTint: _cssVar('--danger-tint', '#FBECEA'),
    success: _cssVar('--success', '#1C6B5E'),
    successTint: _cssVar('--success-tint', '#E6F0EE'),
    warning: _cssVar('--warning', '#7E6117'),
    warningTint: _cssVar('--warning-tint', '#F3EFE4'),
    reference: _cssVar('--reference', '#7E6117'),
    selected: _cssVar('--selected', '#7A3FA8'),
    selectedTint: _cssVar('--selected-tint', '#F2EBF8'),
    selectedViewer: _cssVar('--selected-viewer', '#9B4DD8'),
    keptViewer: _cssVar('--kept-viewer', '#166E80'),
    priorCloud: _cssVar('--prior-cloud', '#9FA041'),
    priorCenter: _cssVar('--prior-center', '#545417'),
    fontUi: _cssVar('--font-ui', "'Archivo', system-ui, sans-serif"),
    fontData: _cssVar('--font-data', "'IBM Plex Mono', ui-monospace, monospace"),
};

/* ── Categorical chart ramp ──
   PRIISM ships accent + danger plus the two derived semantics, which is not
   enough for N series, so the ramp is built here.

   Construction rule: EVEN slots are blue-tilted (cool), ODD slots are
   yellow-tilted (warm), and lightness steps in pairs (dark, dark, light,
   light, dark, dark, mid, mid). Protanopes and deuteranopes lose the red–green
   axis but keep blue–yellow, so every adjacent pair — including the 7 → 0
   wrap when rounds cycle — differs on the one axis they can still see, and
   never on red-vs-green alone. Chroma is held low (and `line` sits at roughly
   the lightness of --accent / --danger) so the set reads as instrument labels
   rather than a default plotting palette.

   Slots 0 and 4 ARE the system's own accent and success, read at runtime.
   Slot 1 used to be --warning, which became a collision the moment --warning
   and --reference were split: --reference IS drawn inside the plot area, as
   the original-ligand line, marker and annotation, so a slot-1 series and the
   original-ligand reference were rendering in the identical bronze. Slot 1 is
   now its own sienna literal, 22.5 ΔE76 from --reference and 36.0 from
   --danger (the other semantic drawn as chart data).

   Slots 0 and 4 do NOT have that problem: --accent's only chart appearance is
   the modebar active state, which is chrome outside the plotting surface, and
   --success is only ever a DOM status dot. The rule to hold going forward: a
   semantic token may be a ramp slot only while nothing draws it as data.

   The rest are literals (1): the design system has no token for them.
   --selected is deliberately NOT in the ramp: it is reserved for the
   atom-selection highlight. */
const CHART_SERIES = [
    { line: PALETTE.accent, fill: '#8E9BE8' },   // 0 accent blue  cool  dark
    { line: '#85441A', fill: '#C2A28C' },        // 1 sienna       warm  dark
    { line: '#4F7FA8', fill: '#A8C0D6' },        // 2 steel blue   cool  light
    { line: '#A2742A', fill: '#DFC79A' },        // 3 amber-tan    warm  light
    { line: PALETTE.success, fill: '#86B5AC' },  // 4 slate-teal   cool  dark
    { line: '#8B3A62', fill: '#C892AA' },        // 5 plum         warm  dark
    { line: '#4A4A8C', fill: '#A3A3CE' },        // 6 indigo       cool  mid
    { line: '#6E6B3C', fill: '#BCB98E' },        // 7 olive        warm  mid
];

/* ── Chart chrome and the two fixed reference series ──
   The reference ligand is --danger and the original ligand is --reference:
   the original-ligand sidebar card band is `border-left: 3px solid
   var(--reference)` in style.css, so the chart series and the card stay the
   same colour. --reference rather than --warning on both sides — the original
   ligand is a baseline to compare against, not a problem state, and --warning
   is reserved for warnings. The darker marker outlines are derived with
   `_shade`, not hand-picked. */
const CHART = {
    font: PALETTE.fontUi,
    fontData: PALETTE.fontData,
    text: PALETTE.ink,
    textMuted: PALETTE.ink2,
    grid: PALETTE.line,
    zeroline: PALETTE.ink3,
    plotBg: PALETTE.surface,       // flat: PRIISM has no translucent panels
    paperBg: 'transparent',
    panelBg: PALETTE.surface,      // legend / annotation backgrounds
    panelBorder: PALETTE.line,
    reference: PALETTE.danger,
    referenceEdge: _shade(PALETTE.danger, -0.35),
    original: PALETTE.reference,
    originalEdge: _shade(PALETTE.reference, -0.35),
};

/* Shared Plotly layout chrome. Spread FIRST into every layout literal, so the
   per-chart keys below it still win. `colorway` matters even though the traces
   set their own colours: without it anything Plotly colours implicitly (a box
   inside a violin, an extra trace added later) silently reverts to Plotly's
   default blue/orange/green set. */
CHART.base = {
    colorway: CHART_SERIES.map(s => s.line),
    font: { family: CHART.font, size: 12, color: CHART.text },
    plot_bgcolor: CHART.plotBg,
    paper_bgcolor: CHART.paperBg,
    modebar: { color: PALETTE.ink3, activecolor: PALETTE.accent, bgcolor: 'transparent' },
    hoverlabel: {
        font: { family: CHART.fontData, size: 12, color: CHART.text },
        bgcolor: CHART.panelBg,
        bordercolor: CHART.panelBorder,
    },
};

/* ── 3D viewer ──
   Inherited by the coming Mol* migration: change viewer colours here only.

   Both atom markers are tokens (--selected-viewer, --kept-viewer) read from
   style.css, because the sidebar legends have to name exactly what the viewer
   draws. See the :root comment there for how each value was chosen; the short
   version:

   --selected-viewer (#9B4DD8) is not --selected (#7A3FA8). --selected is
   tuned for 1px borders and text on --surface, where it needs to clear
   4.5:1. In the viewer the same hue has two jobs working against it: the
   marker is a translucent sphere pair (inner 0.30, outer wireframe 0.55), so
   a dark value composites down to a near-neutral grey-lavender over the light
   --ground and stops reading as a colour at all; and it has to stay separable
   from Jmol CPK nitrogen (#3050F8), against which #7A3FA8 sits at ~1.17:1.
   --selected-viewer is the same hue with chroma and lightness raised. DOM
   chips and selection borders keep --selected, so the two still read as one
   hue family.

   --kept-viewer (#166E80) replaces an earlier --ink-2. The reasoning for grey
   was that "kept" is the neutral default and colour should mark the user's
   action — sound in the abstract, but in the inpainting modes kept and
   replaced atoms are on screen together and --ink-2 sat too close to CPK
   carbon grey #909090 to read as a marker at all. Legibility wins. The
   replacement is still in the system's register (cool, low chroma, at the
   same lightness and chroma as the derived semantics), just not neutral. */
const VIEWER_SELECTED = PALETTE.selectedViewer;

const VIEWER = {
    background: PALETTE.ground,      // was a warm cream; now the page ground
    selected: VIEWER_SELECTED,       // atoms the user picked / to be replaced
    unselected: PALETTE.keptViewer,  // atoms kept fixed
    label: PALETTE.ink,              // atom-index labels on the light ground
    surface: PALETTE.line,           // protein VDW surface veil (lit, so one
                                     // step off the ground is enough)
    hover: VIEWER_SELECTED,          // residue-hover cartoon wash
    interactionFallback: PALETTE.ink2,
    // Fragment-growing prior cloud. The viewer takes integers, not CSS strings,
    // so the tokens are converted here — once — rather than at the call
    // sites in the prior-cloud section far below. See the :root comment in
    // style.css for how the two values were chosen.
    priorCloud: _hexToInt(PALETTE.priorCloud),
    priorCenter: _hexToInt(PALETTE.priorCenter),
};

// Live viewer/DOM colour names used across the app. Thin view onto PALETTE —
// do not add literals here.
const COLORS = {
    bgViewer: VIEWER.background,
    labelDefault: VIEWER.label,
    proteinSurface: VIEWER.surface,
    replaced: VIEWER.selected,    // atoms being REPLACED / regenerated
    kept: VIEWER.unselected,      // atoms being KEPT / fixed
    hoverResidue: VIEWER.hover,
    // Legacy alias (fixedAtoms = atoms to replace, see naming note)
    fixed: VIEWER.selected,
    // Legend swatches. These describe what the viewer draws, so they use the
    // viewer tokens, not --selected: a dot that does not match the sphere it
    // explains is worse than a dot that is a shade off the chips beside it.
    // Both clear 3:1 on --surface as graphical objects (and --kept-viewer
    // clears 4.5:1), so they stay legible at 10px.
    replacedSwatch: PALETTE.selectedViewer,
    keptSwatch: PALETTE.keptViewer,
};

// Protein–ligand interaction cylinders. Taken from the categorical ramp, not
// from the semantic tokens: an H-bond is an observation, not a warning.
const INTERACTION_COLORS = {
    HBond: CHART_SERIES[0].line,      // accent blue
    SaltBridge: CHART_SERIES[5].line, // plum — warm, so it separates from the
                                      // H-bond blue for red-green dichromats
};

// Lasso overlay (2D canvas above the viewer). Precomputed because _drawLasso
// runs on every mousemove frame and must not re-parse a colour.
const LASSO = {
    stroke: PALETTE.accent,
    fill: _rgba(PALETTE.accent, 0.12),
};

// ── Round / iteration colours for multi-round generation ──
// Each generation round gets a ramp slot; cycles if > N rounds.
const ROUND_COLORS = CHART_SERIES.map(s => ({
    fill: s.fill,
    line: s.line,
    fillAlpha: _rgba(s.fill, 0.45),
}));

function _roundColor(iteration) {
    return ROUND_COLORS[iteration % ROUND_COLORS.length];
}

function _buildKdeColorscale(hexColor) {
    const [r, g, b] = _hexToRgb(hexColor);
    return [
        [0, `rgba(${r},${g},${b},0)`],
        [0.25, `rgba(${r},${g},${b},0.04)`],
        [0.5, `rgba(${r},${g},${b},0.12)`],
        [0.75, `rgba(${r},${g},${b},0.22)`],
        [1, `rgba(${r},${g},${b},0.35)`],
    ];
}

// ===== State =====
let state = {
    _currentUser: 'anonymous',
    workflowType: 'sbdd',           // 'sbdd' or 'lbdd'
    jobId: null,
    proteinData: null,
    ligandData: null,
    genMode: 'denovo',           // current generation mode
    fixedAtoms: new Set(),       // H-inclusive RDKit indices of atoms to REPLACE
    heavyAtomMap: new Map(),     // maps H-inclusive idx → heavy-atom-only idx
    viewer: null,
    surfaceOn: false,
    viewMode: 'complex',
    ligandModel: null,
    proteinModel: null,
    generatedResults: [],
    activeResultIdx: -1,
    generatedModel: null,
    iterationIdx: 0,                     // current generation round (increments each generation)
    allGeneratedResults: [],             // accumulated [{iteration, results}] across rounds
    atomLabels: [],
    selectionSpheres: [],
    selectionSphereMap: new Map(),   // idx → sphere handle for fast add/remove
    interactionShapes: [],           // 3D interaction cylinders/labels
    showingInteractions: null,       // 'both' | null
    refHasExplicitHs: false,         // whether uploaded ref ligand had Hs
    autoHighlightSpheres: [],        // spheres for auto-highlighted inpainting mask
    refLigandVisible: true,          // whether the reference ligand is shown
    genHsVisible: false,             // whether Hs are shown on generated ligands
    genUsedOptimization: false,      // whether optimize_gen_ligs or optimize_gen_ligs_hs was used
    numHeavyAtoms: null,              // user-specified or auto-detected number of heavy atoms
    pocketOnlyMode: false,           // SBDD: true when user proceeds without ligand (pocket-only de novo)
    lbddScratchMode: false,          // LBDD: true when generating from scratch (no reference)
    priorCloud: null,                // prior cloud data {center, points, ...}
    priorCloudSpheres: [],           // viewer sphere handles for the cloud
    priorCloudVisible: true,         // visibility toggle for the prior cloud
    priorCloudPlacing: false,        // whether the prior cloud is in placement/drag mode
    _priorDrag: null,                // transient drag state {startX, startY, startCenter, startPoints}
    _priorPlacedCenter: null,        // user-placed center coordinates {x, y, z} (overrides file)
    _uploadedPriorCenterFilename: null, // filename after early upload of prior center
    _generating: false,                  // concurrency guard for startGeneration
    anisotropicPrior: false,                 // anisotropic (directional) Gaussian prior
    refLigandComPrior: false,            // shift prior center to variable fragment CoM
    proteinFullAtom: false,              // toggle: show entire protein as sticks
    bindingSiteVisible: false,           // toggle: show pocket residues within 3.5Å as sticks
    _hoveredResidue: null,               // {resi, chain} of hovered protein residue (or null)
    _cachedBindingSiteSerials: null,     // cached result of _getBindingSiteSerials (invalidated on protein/ligand change)
    activeView: 'ref',                   // 'ref' | 'gen' — which ligand is shown full-atom
    // Belongs to the reference, so replacing ligandData can never leave the old values
    // behind. Null until loaded for a reference that came without (see _loadRefProperties).
    get refProperties() { return this.ligandData?.ref_properties || null; },
    originalLigand: null,                // original ligand data (before first set-as-reference swap)
};

// ── RDKit.js module (loaded asynchronously) ──
let RDKitModule = null;

// ── AbortController for active generation polling ──
let _activeGenerationController = null;

async function initRDKitLib() {
    if (typeof initRDKitModule === 'undefined') {
        console.warn('RDKit.js not loaded from CDN');
        return;
    }
    try {
        RDKitModule = await initRDKitModule();
        console.log('RDKit.js initialized');
    } catch (e) {
        console.warn('RDKit.js initialization failed:', e);
    }
}

// ===== Initialization =====
document.addEventListener('DOMContentLoaded', async () => {
    // Task 1: Ensure a completely clean slate on every page load / reload.
    // Clear any session-level caches that might leak across reloads.
    try { sessionStorage.clear(); } catch (e) { console.debug('sessionStorage unavailable:', e.message); }

    // Warn before navigating away (back button, swipe, refresh, tab/window close) when data is loaded
    window.addEventListener('beforeunload', (e) => {
        if (_suppressUnloadWarning) return;
        if (state.proteinData || state.ligandData || (state.generatedResults && state.generatedResults.length > 0)) {
            e.preventDefault();
        }
    });

    // Start with landing page
    initLandingPage();
    initRDKitLib();
    _initResultsPane();

    // Keyboard activation for role="button" elements (logo, ligand cards) that
    // carry only onclick handlers — Enter/Space should activate them too.
    document.addEventListener('keydown', (e) => {
        if (e.key !== 'Enter' && e.key !== ' ' && e.key !== 'Spacebar') return;
        const el = e.target.closest && e.target.closest('[role="button"][tabindex]');
        if (!el) return;
        // Don't hijack keys aimed at a real control nested inside the element
        // (e.g. the "Set as Reference" <button> inside a ligand card).
        if (e.target !== el && e.target.closest('button, a, input, select, textarea')) return;
        e.preventDefault();
        el.click();
    });

    // Filled-track sliders: paint each range slider's progress up to the thumb
    // via a --fill % that the CSS track gradient reads (WebKit/Blink; Firefox
    // uses native ::-moz-range-progress). Delegated input + an initial pass so
    // sliders revealed later are correct too.
    const _updateSliderFill = (el) => {
        const min = parseFloat(el.min) || 0, max = parseFloat(el.max), v = parseFloat(el.value) || 0;
        const pct = (isFinite(max) && max > min) ? ((v - min) / (max - min)) * 100 : 0;
        el.style.setProperty('--fill', pct.toFixed(2) + '%');
    };
    document.querySelectorAll('input[type="range"].slider').forEach(_updateSliderFill);
    document.addEventListener('input', (e) => {
        const t = e.target;
        if (t && t.matches && t.matches('input[type="range"].slider')) _updateSliderFill(t);
    });
});

function initMainApp() {
    initViewer();
    checkBackend();
    initTooltips();
    initResizeHandle();
    initFilterDiversityToggle();
    initAddNoiseToggle();
    initPropertyFilterToggle();
    initAdmeFilterToggle();

    // Task 2: Hide sidebar sections until both protein and ligand are uploaded
    _updateSidebarVisibility();

    // ── Main-app session file input ──
    // Bound once: initMainApp() runs again on every landing → app transition,
    // so without the flag the input would collect one more `change` listener
    // per transition. They would not each start a restore — the first one
    // clears `.value` synchronously, which empties `.files`, so every later
    // listener sees nothing to do — but they accumulate for the page's life and
    // the no-op only holds while that one line stays where it is.
    const mainSessionFile = document.getElementById('main-session-file');
    if (mainSessionFile && !mainSessionFile.dataset.changeBound) {
        mainSessionFile.dataset.changeBound = '1';
        mainSessionFile.addEventListener('change', () => {
            if (mainSessionFile.files.length) {
                _handleSessionFileSelect(mainSessionFile.files[0], false);
            }
            mainSessionFile.value = '';
        });
    }
}

// =========================================================================
// Landing Page – Checkpoint Selection
// =========================================================================

let _ckptData = { base: [], project: [] };
let _selectedCkptPath = null;
let _initialCkptPath = null;
let _selectedWorkflow = 'sbdd';

function onWorkflowSelect(wf) {
    _selectedWorkflow = wf;
    document.querySelectorAll('.workflow-card').forEach(c => c.classList.remove('selected'));
    const card = document.getElementById('wf-' + wf);
    if (card) card.classList.add('selected');
    // Re-fetch checkpoints for the selected workflow (sbdd → ckpts/sbdd, lbdd → ckpts/lbdd)
    _fetchCheckpoints(wf);
    _updateCkptDirText();
}

// Monotonic id: only the newest request may touch _ckptData / the selection.
let _ckptReqId = 0;
// 'loading' | 'error' | 'ok' -- drives the table placeholder row and Launch gating.
let _ckptStatus = 'ok';
let _ckptStatusMsg = '';

function _validCkptData(d) {
    return !!d && typeof d === 'object' && Array.isArray(d.base) && Array.isArray(d.project)
        && d.project.every(p => p && Array.isArray(p.checkpoints));
}

function _resetCkptSelection() {
    _selectedCkptPath = null;
    ['base-ckpt-select', 'project-ckpt-select'].forEach(id => {
        const sel = document.getElementById(id);
        if (sel) { sel.textContent = ''; sel.disabled = true; }
    });
    const btn = document.getElementById('launch-btn');
    if (btn) btn.disabled = true;
}

async function _fetchCheckpoints(workflow) {
    const reqId = ++_ckptReqId;
    // Drop the previous workflow's data and selection right away so a stale
    // path can never be launched against the new workflow.
    _ckptData = { base: [], project: [] };
    _ckptStatus = 'loading';
    _ckptStatusMsg = 'Loading checkpoints…';
    _resetCkptSelection();
    const activeType = () => document.querySelector('input[name="ckpt-type"]:checked')?.value || 'base';
    _renderCkptTable(activeType());
    _syncCkptSelectionUI();

    let data = null, errMsg = '';
    try {
        const resp = await authFetch(`${API_BASE}/checkpoints?workflow=${encodeURIComponent(workflow)}`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        data = await resp.json();
        if (!_validCkptData(data)) throw new Error('unexpected response shape');
    } catch (e) {
        console.error('Failed to fetch checkpoints', e);
        data = null;
        errMsg = (e && e.message) || 'request failed';
    }
    if (reqId !== _ckptReqId) return; // superseded by a newer request

    try {
        if (data) {
            _ckptData = data;
            _ckptStatus = 'ok';
            _ckptStatusMsg = '';
        } else {
            _ckptData = { base: [], project: [] };
            _ckptStatus = 'error';
            _ckptStatusMsg = `Could not load checkpoints (${errMsg})`;
        }
        populateBaseSelect();
        populateProjectSelect();
        _updateCkptDirText();
        onCkptTypeChange(activeType());
    } catch (e) {
        console.error('Failed to render checkpoints', e);
        _ckptStatus = 'error';
        _ckptStatusMsg = 'Could not display checkpoints';
        _resetCkptSelection();
        _renderCkptTable(activeType());
        _syncCkptSelectionUI();
    }
}

async function initLandingPage() {
    // Show the landing page (starts hidden to prevent flash before auth check)
    document.getElementById('landing-page')?.classList.remove('hidden');
    // Default workflow is sbdd
    _selectedWorkflow = 'sbdd';
    await _fetchCheckpoints('sbdd');

    // ── Session restore dropzone ──
    const dropzone = document.getElementById('landing-restore-dropzone');
    const fileInput = document.getElementById('landing-session-file');
    if (dropzone) {
        dropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropzone.classList.add('drag-over');
        });
        dropzone.addEventListener('dragleave', () => {
            dropzone.classList.remove('drag-over');
        });
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.classList.remove('drag-over');
            if (e.dataTransfer.files.length) {
                _handleSessionFileSelect(e.dataTransfer.files[0], true);
            }
        });
    }
    if (fileInput) {
        fileInput.addEventListener('change', () => {
            if (fileInput.files.length) {
                _handleSessionFileSelect(fileInput.files[0], true);
            }
            fileInput.value = '';
        });
    }
}

function populateBaseSelect() {
    const sel = document.getElementById('base-ckpt-select');
    sel.innerHTML = '';

    if (!_ckptData.base.length) {
        sel.innerHTML = '<option value="">No base checkpoints found</option>';
        sel.disabled = true;
        return;
    }

    const frag = document.createDocumentFragment();
    _ckptData.base.forEach((ckpt, i) => {
        const opt = document.createElement('option');
        opt.value = ckpt.path;
        opt.textContent = ckpt.name;
        frag.appendChild(opt);
    });
    sel.textContent = '';
    sel.appendChild(frag);
    sel.disabled = false;
    sel.removeEventListener('change', onCkptSelectChange);
    sel.addEventListener('change', onCkptSelectChange);
    onCkptSelectChange(); // trigger initial selection
}

function populateProjectSelect() {
    const sel = document.getElementById('project-ckpt-select');
    sel.innerHTML = '';

    if (!_ckptData.project.length) {
        sel.innerHTML = '<option value="">No project checkpoints found</option>';
        sel.disabled = true;
        return;
    }

    const frag = document.createDocumentFragment();
    _ckptData.project.forEach(proj => {
        // If a project has multiple ckpts, list them individually with project prefix
        proj.checkpoints.forEach(ckpt => {
            const opt = document.createElement('option');
            opt.value = ckpt.path;
            opt.textContent = proj.checkpoints.length > 1
                ? `${proj.project_id} / ${ckpt.name}`
                : proj.project_id;
            frag.appendChild(opt);
        });
    });
    sel.textContent = '';
    sel.appendChild(frag);
    sel.disabled = false;
    sel.removeEventListener('change', onCkptSelectChange);
    sel.addEventListener('change', onCkptSelectChange);
}

function onCkptTypeChange(type) {
    const baseGroup = document.getElementById('base-select-group');
    const projGroup = document.getElementById('project-select-group');

    if (type === 'base') {
        baseGroup.classList.remove('hidden');
        projGroup.classList.add('hidden');
    } else {
        baseGroup.classList.add('hidden');
        projGroup.classList.remove('hidden');
    }
    // The table shows only the active type's rows, so it is rebuilt here
    // (type switch / workflow reload) and merely re-highlighted on selection.
    _renderCkptTable(type);
    onCkptSelectChange();
}

function onCkptSelectChange() {
    const type = document.querySelector('input[name="ckpt-type"]:checked')?.value || 'base';
    const sel = type === 'base'
        ? document.getElementById('base-ckpt-select')
        : document.getElementById('project-ckpt-select');

    _selectedCkptPath = sel.value || null;
    const btn = document.getElementById('launch-btn');
    btn.disabled = !_selectedCkptPath || _ckptStatus !== 'ok';
    _syncCkptSelectionUI();
}

// ── Checkpoint table (visible control; the <select>s above remain the source of truth) ──

/** All checkpoints for the current workflow, flattened; project rows carry their project_id. */
function _allCkpts() {
    const out = (_ckptData.base || []).map(c => ({ ...c, _project: null }));
    (_ckptData.project || []).forEach(p => (p.checkpoints || []).forEach(c => out.push({ ...c, _project: p.project_id })));
    return out;
}

function _updateCkptDirText() {
    const el = document.getElementById('ckpt-dir-text');
    if (!el) return;
    const dir = _selectedWorkflow === 'lbdd' ? 'ckpts/lbdd' : 'ckpts/sbdd';
    const n = _allCkpts().length;
    el.innerHTML = `<code>${dir}</code> · ${n} checkpoint${n === 1 ? '' : 's'}`;
}

function _fmtBytes(n) {
    if (typeof n !== 'number' || !isFinite(n) || n < 0) return '—';
    if (n >= 1073741824) return (n / 1073741824).toFixed(2) + ' GB';
    return Math.max(1, Math.round(n / 1048576)) + ' MB';
}

function _fmtDate(t) {
    if (typeof t !== 'number' || !isFinite(t)) return '—';
    return new Date(t * 1000).toLocaleDateString('sv-SE'); // YYYY-MM-DD, local
}

function _ckptCell(text, cls) {
    const td = document.createElement('td');
    if (cls) td.className = cls;
    td.textContent = text;
    return td;
}

function _renderCkptTable(type) {
    const body = document.getElementById('ckpt-table-body');
    const table = document.getElementById('ckpt-table');
    if (!body) return;
    // Affinity prediction is an SBDD feature; the LBDD list has no meaningful affinity column.
    table?.classList.toggle('is-lbdd', _selectedWorkflow === 'lbdd');
    const hint = document.getElementById('ckpt-table-hint');
    if (hint) hint.textContent = type === 'base'
        ? 'pre-trained base checkpoints'
        : 'fine-tuned checkpoints, grouped by project';
    body.textContent = '';

    const rows = [];
    if (type === 'base') {
        (_ckptData.base || []).forEach(c => rows.push({ ckpt: c, project: null }));
    } else {
        (_ckptData.project || []).forEach(p => (p.checkpoints || []).forEach(c => rows.push({ ckpt: c, project: p.project_id })));
    }
    if (_ckptStatus !== 'ok' || !rows.length) {
        const tr = document.createElement('tr');
        tr.className = 'ckpt-empty' + (_ckptStatus === 'error' ? ' ckpt-error' : '');
        if (_ckptStatus === 'error') tr.setAttribute('role', 'alert');
        const td = _ckptCell(_ckptStatus !== 'ok' ? _ckptStatusMsg
            : (type === 'base' ? 'No base checkpoints found' : 'No project checkpoints found'));
        td.colSpan = 7;
        tr.appendChild(td);
        body.appendChild(tr);
        return;
    }

    const frag = document.createDocumentFragment();
    let lastProject = null;
    rows.forEach(({ ckpt, project }) => {
        if (project !== null && project !== lastProject) {
            const g = document.createElement('tr');
            g.className = 'ckpt-group';
            const gh = _ckptCell(project);
            gh.colSpan = 7;
            g.appendChild(gh);
            frag.appendChild(g);
            lastProject = project;
        }
        const meta = ckpt.meta || null; // null = unreadable / torch unavailable -> em dashes
        const tr = document.createElement('tr');
        tr.className = 'ckpt-row';
        tr.dataset.path = ckpt.path;

        const tdSel = document.createElement('td');
        tdSel.className = 'c-sel';
        const radio = document.createElement('input');
        radio.type = 'radio';
        radio.name = 'ckpt-row';
        radio.value = ckpt.path;
        radio.setAttribute('aria-label', `Select ${ckpt.name}`);
        radio.addEventListener('change', () => _pickCkptRow(ckpt.path));
        tdSel.appendChild(radio);
        tr.appendChild(tdSel);

        tr.appendChild(_ckptCell(ckpt.name, 'c-name'));
        tr.appendChild(_ckptCell(meta && meta.d_model != null ? String(meta.d_model) : '—', 'c-data'));

        const tdAff = document.createElement('td');
        tdAff.className = 'c-aff';
        if (meta && meta.affinity === true) {
            tdAff.innerHTML = '<span class="ckpt-badge yes">yes</span>';
        } else if (meta && meta.affinity === false) {
            tdAff.innerHTML = '<span class="ckpt-badge no">no</span>';
        } else {
            tdAff.textContent = '—';
        }
        tr.appendChild(tdAff);

        tr.appendChild(_ckptCell(meta && meta.dataset ? meta.dataset : '—', 'c-data'));
        tr.appendChild(_ckptCell(_fmtBytes(ckpt.size), 'c-data c-num'));
        tr.appendChild(_ckptCell(_fmtDate(ckpt.mtime), 'c-data'));

        // Whole row is the hit target; the radio keeps keyboard and AT semantics.
        tr.addEventListener('click', (e) => {
            if (e.target === radio) return;
            radio.checked = true;
            _pickCkptRow(ckpt.path);
        });
        frag.appendChild(tr);
    });
    body.appendChild(frag);
}

/** A table row was chosen: write it into the active hidden <select> and run the normal selection path. */
function _pickCkptRow(path) {
    const type = document.querySelector('input[name="ckpt-type"]:checked')?.value || 'base';
    const sel = document.getElementById(type === 'base' ? 'base-ckpt-select' : 'project-ckpt-select');
    if (!sel || sel.disabled) return;
    sel.value = path;
    onCkptSelectChange();
}

/** Re-highlight the chosen row and refresh the detail strip, summary line and no-affinity warning. */
function _syncCkptSelectionUI() {
    const path = _selectedCkptPath;
    document.querySelectorAll('#ckpt-table-body .ckpt-row').forEach(tr => {
        const on = tr.dataset.path === path;
        tr.classList.toggle('on', on);
        const r = tr.querySelector('input[type="radio"]');
        if (r) r.checked = on;
    });

    const ckpt = path ? _allCkpts().find(c => c.path === path) : null;
    const meta = ckpt?.meta || null;
    const isSbdd = _selectedWorkflow !== 'lbdd';

    const kv = document.getElementById('ckpt-detail-kv');
    if (kv) {
        kv.textContent = '';
        const add = (k, v) => {
            const row = document.createElement('div');
            row.className = 'ckpt-kv-row';
            const kk = document.createElement('span');
            kk.textContent = k;
            const vv = document.createElement('b');
            vv.textContent = v;
            row.append(kk, vv);
            kv.appendChild(row);
        };
        // The file name is already highlighted in the table, so it is not repeated here.
        if (!ckpt) {
            add('d_model', '—');
        } else {
            add('d_model', meta?.d_model != null ? String(meta.d_model) : '—');
            if (isSbdd) add('affinity head', meta ? (meta.affinity === true ? 'yes' : meta.affinity === false ? 'no' : '—') : '—');
            add('architecture', meta?.architecture || '—');
            add('trained on', meta?.dataset || '—');
            add('global step', meta?.global_step != null ? String(meta.global_step) : '—');
        }
    }

    // Choice-time warning: only a definite `false` warns. null (unreadable) stays silent.
    // SBDD only: the affinity head is an SBDD feature, so LBDD checkpoints must not trigger it.
    const warn = document.getElementById('landing-affinity-warn');
    if (warn) warn.classList.toggle('hidden', !(isSbdd && meta && meta.affinity === false));

    const sum = document.getElementById('landing-summary');
    if (sum) {
        sum.textContent = '';
        sum.append(isSbdd ? 'Structure-based · ' : 'Ligand-based · ');
        const b = document.createElement('b');
        b.textContent = ckpt ? ckpt.name : 'no checkpoint';
        sum.appendChild(b);
        if (meta && meta.d_model != null) sum.append(` · d_model ${meta.d_model}`);
    }
}

async function launchApp() {
    if (!_selectedCkptPath || _ckptStatus !== 'ok') return;
    // Snapshot so a workflow switch mid-request cannot mix path and workflow.
    const ckptPath = _selectedCkptPath;
    const workflow = _selectedWorkflow;

    const btn = document.getElementById('launch-btn');
    const status = document.getElementById('landing-status');

    btn.disabled = true;
    btn.innerHTML = 'Preparing…';
    status.className = 'landing-status status-loading';
    status.classList.remove('hidden');
    status.textContent = 'Registering checkpoint…';

    try {
        // Register the checkpoint selection on the server.
        // Model loading is DEFERRED until the user clicks "Generate".
        const resp = await authFetch(`${API_BASE}/register-checkpoint`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ckpt_path: ckptPath, workflow_type: workflow }),
        });
        await resp.json();

        state.workflowType = workflow;
        _initialCkptPath = ckptPath;

        status.className = 'landing-status status-success';
        status.textContent = 'Checkpoint registered. Entering app…';
        setTimeout(() => transitionToApp(), 500);

    } catch (e) {
        // Let the user in anyway — generation will fail gracefully.
        status.className = 'landing-status status-error';
        status.textContent = `Warning: ${e.message}. Entering app anyway…`;
        setTimeout(() => transitionToApp(), 1200);
    }
}



/**
 * Helper to update the top-right compute badge.
 * @param {string} label  – e.g. 'MPS', 'CUDA', 'CPU', 'WORKER OFFLINE'
 * @param {'idle'|'loading'|'loaded'|'error'} state
 */
function _updateDeviceBadge(label, state) {
    let badge = document.getElementById('device-badge');
    if (!badge) return;
    badge.textContent = label.toUpperCase();
    const cls = {
        idle: 'badge badge-idle',
        loading: 'badge badge-loading',
        loaded: 'badge badge-success',
        error: 'badge badge-error',
    };
    badge.className = cls[state] || 'badge badge-idle';
}

function transitionToApp() {
    const landing = document.getElementById('landing-page');
    const mainApp = document.getElementById('main-app');

    landing.classList.add('fade-out');
    setTimeout(() => {
        landing.classList.add('hidden');
        mainApp.classList.remove('hidden');
        initMainApp();
        _applyWorkflowMode(state.workflowType);
        _updateModelCard();
    }, 450);
}

/**
 * Shared state/UI teardown used by both returnToLanding() and resetCurrentSession().
 * @param {Object} opts
 * @param {boolean} [opts.generateBtnDisabled=false] - Disable the generate button after reset.
 * @param {boolean} [opts.resetWorkflow=false]        - Reset workflowType to 'sbdd'.
 * @param {boolean} [opts.clearFileInputs=false]      - Clear protein/ligand file inputs.
 */
function _resetAppState(opts = {}) {
    // ── Release the session-restore lock ──
    // A restore locks RESET away, so pressing it cannot normally race one. This
    // is the escape hatch if the lock ever did stick: RESET always gives back a
    // usable screen. Nothing here can interrupt a restore in progress.
    _setRestoreLock(false);

    // ── Abort any in-flight generation polling ──
    if (_activeGenerationController) {
        _activeGenerationController.abort();
        _activeGenerationController = null;
    }

    // ── Leave Mol*'s expanded viewport ──
    // RESET means a clean screen, and an expanded viewer hides the whole
    // workbench (the chrome is only `visibility:hidden`, so nothing here is
    // restoring a layout — one class on <html> comes off). Its weight differs
    // by caller: RESET in place leaves the viewer on screen, so Mol*'s own
    // button stays reachable and this only keeps RESET from carrying a setting
    // the user did not ask to keep; returnToLanding() then hides #main-app, and
    // there this IS the way out, with the adapter's MutationObserver as the
    // backup. Optional-called because older adapters lack the verb.
    state.viewer?.exitExpanded?.();
    // Same argument for the hydrogen filter: it is a way of looking at a molecule
    // that is about to be thrown away, and every other viewer display flag below
    // (refLigandVisible, genHsVisible, surfaceOn, bindingSiteVisible) is reset
    // here too. Leaving it on would hand the next upload a toolbar that says
    // "Show H" over a structure the user never hid anything on.
    setViewerHydrogensHidden(false);

    // ── Tear down 3D viewer contents ──
    if (state.generatedModel !== null) {
        state.viewer.removeModel(state.generatedModel);
        state.generatedModel = null;
    }
    if (state.ligandModel) {
        state.viewer.removeModel(state.ligandModel);
        state.ligandModel = null;
    }
    if (state.proteinModel) {
        state.viewer.removeModel(state.proteinModel);
        state.proteinModel = null;
    }
    clearInteractions3D();
    clearAutoHighlight();
    clearPriorCloud();
    closeMol2DOverlay();
    resetViewerAnalysisViews();
    const hoverCard = document.getElementById('residue-hover-card');
    if (hoverCard) hoverCard.style.display = 'none';
    state.atomLabels.forEach(l => state.viewer.removeLabel(l));
    state.atomLabels = [];
    state.selectionSpheres.forEach(s => state.viewer.removeShape(s));
    state.selectionSpheres = [];
    state.selectionSphereMap.clear();
    if (state.viewer) {
        state.viewer.removeAllSurfaces();
        state.viewer.render();
    }

    // Clean up overlay models
    _clearOverlayModels();

    // ── Reset JS state to factory defaults ──
    state.jobId = null;
    state.proteinData = null;
    state.ligandData = null;
    state.genMode = 'denovo';
    state.fixedAtoms.clear();
    state.heavyAtomMap.clear();
    state.generatedResults = [];
    state.activeResultIdx = -1;
    state.allGeneratedResults = [];
    state.iterationIdx = 0;
    state.surfaceOn = false;
    if (opts.resetWorkflow) {
        state.workflowType = 'sbdd';
        state.viewMode = 'complex';
    } else {
        state.viewMode = state.workflowType === 'lbdd' ? 'ligand' : 'complex';
    }
    state.refHasExplicitHs = false;
    state.autoHighlightSpheres = [];
    state.refLigandVisible = true;
    state.genHsVisible = false;
    state.genUsedOptimization = false;
    state.priorCloud = null;
    state.priorCloudSpheres = [];
    state.priorCloudVisible = true;
    state.priorCloudPlacing = false;
    state._priorDrag = null;
    state._priorPlacedCenter = null;
    state._uploadedPriorCenterFilename = null;
    state._generating = false;
    // Only restoreSession() raises this, but it must not outlive the restore:
    // left true it would make every later mode switch skip the prior-cloud
    // refresh (see onModeChange) for the rest of the page's life.
    state._restoringSession = false;
    state._restoreMaskFromSaved = false;
    state.anisotropicPrior = false;
    state.refLigandComPrior = false;
    state.proteinFullAtom = false;
    state.bindingSiteVisible = false;
    state._hoveredResidue = null;
    state._cachedBindingSiteSerials = null;
    state.interactionShapes = [];
    state.showingInteractions = null;
    state._conformerJobId = null;
    state.activeView = 'ref';

    // Active learning state
    state._alFinetuned = false;
    state._alCkptPath = null;
    state._alCheckpointSaved = false;
    state._alRound = 0;
    state._alCancelling = false;
    _selectedCkptPath = _initialCkptPath;
    _updateModelCard();

    // Original ligand (clear stale cross-session data)
    state.originalLigand = null;

    // De novo mode state
    state.numHeavyAtoms = null;
    state.pocketOnlyMode = false;
    state.lbddScratchMode = false;

    // ── Close AL modals if open ──
    document.getElementById('al-explain-modal')?.classList.add('hidden');
    document.getElementById('al-progress-modal')?.classList.add('hidden');

    // ── Reset all UI elements ──
    // Upload placeholders
    document.getElementById('protein-placeholder')?.classList.remove('hidden');
    document.getElementById('protein-success')?.classList.add('hidden');
    document.getElementById('ligand-placeholder')?.classList.remove('hidden');
    document.getElementById('ligand-success')?.classList.add('hidden');
    document.getElementById('ligand-info')?.classList.add('hidden');
    // The info card is only hidden, so clear the affinity row explicitly:
    // the next ligand re-shows the card and a leftover value would read as its own.
    _showRefAffinity(null);
    // Hide de novo UI
    document.getElementById('pocket-only-toggle')?.classList.add('hidden');
    document.getElementById('num-heavy-atoms-group')?.classList.add('hidden');
    document.getElementById('lbdd-scratch-group')?.classList.add('hidden');
    document.getElementById('pocket-only-btn')?.classList.remove('active');
    document.getElementById('lbdd-scratch-btn')?.classList.remove('active');
    // Reset RCSB fetch UI
    const rcsbInput = document.getElementById('rcsb-pdb-input');
    if (rcsbInput) rcsbInput.value = '';
    document.getElementById('rcsb-success')?.classList.add('hidden');
    const rcsbBtn = document.getElementById('rcsb-fetch-btn');
    if (rcsbBtn) rcsbBtn.disabled = false;
    // Restore all upload options and guidance banners (hidden by dynamic UI logic)
    document.getElementById('sbdd-guidance')?.classList.remove('hidden');
    document.getElementById('lbdd-guidance')?.classList.remove('hidden');
    document.getElementById('ligand-upload-group')?.classList.remove('hidden');
    document.getElementById('smiles-input-group')?.classList.remove('hidden');

    // Clear file inputs if requested
    if (opts.clearFileInputs) {
        const protFile = document.getElementById('protein-file');
        if (protFile) { protFile.value = ''; protFile.disabled = false; delete protFile.dataset.wasFrozen; }
        const ligFile = document.getElementById('ligand-file');
        if (ligFile) { ligFile.value = ''; ligFile.disabled = false; delete ligFile.dataset.wasFrozen; }
    }

    // Release stuck focus/drag state on upload areas
    document.querySelectorAll('.upload-area').forEach(a => a.classList.remove('drag-over'));
    if (document.activeElement) document.activeElement.blur();

    // Reset LBDD-specific UI
    const confPicker = document.getElementById('conformer-picker');
    if (confPicker) { confPicker.classList.add('hidden'); }
    const confGrid = document.getElementById('conformer-grid');
    if (confGrid) confGrid.innerHTML = '';
    const smilesInput = document.getElementById('smiles-input');
    if (smilesInput) smilesInput.value = '';
    const smilesFileName = document.getElementById('smiles-file-name');
    if (smilesFileName) smilesFileName.textContent = '';
    // Viewer overlay
    document.getElementById('viewer-overlay')?.classList.remove('hidden');
    // Results
    _hideFailureCard();
    const list = document.getElementById('results-list');
    if (list) { list.classList.add('hidden'); list.innerHTML = ''; }
    document.getElementById('results-placeholder')?.classList.remove('hidden');
    document.getElementById('gen-summary')?.classList.add('hidden');
    document.getElementById('bulk-actions')?.classList.add('hidden');
    document.getElementById('gen-hs-controls')?.classList.add('hidden');
    document.getElementById('save-section')?.classList.add('hidden');
    document.getElementById('analysis-section')?.classList.add('hidden');
    document.getElementById('ref-ligand-card-section')?.classList.add('hidden');
    // Metrics
    document.getElementById('metrics-panel')?.classList.add('hidden');
    const ml = document.getElementById('metrics-log');
    if (ml) ml.innerHTML = '';
    // Progress bar
    const progressContainer = document.getElementById('progress-container');
    if (progressContainer) progressContainer.classList.add('hidden');
    const pf = document.getElementById('progress-fill');
    if (pf) pf.style.width = '0%';
    const pt = document.getElementById('progress-text');
    if (pt) pt.textContent = 'Generating...';
    // Rank controls
    document.getElementById('rank-select-controls')?.classList.add('hidden');
    document.getElementById('rank-reset-btn')?.classList.add('hidden');
    // Affinity panel
    document.getElementById('affinity-panel-body')?.classList.add('hidden');
    document.getElementById('affinity-panel-chevron')?.classList.remove('expanded');
    // Reset generation mode to de novo
    const denovoRadio = document.querySelector('input[name="gen-mode"][value="denovo"]');
    if (denovoRadio) denovoRadio.checked = true;
    // Both inputs to the radios' `disabled` were cleared above (pocketOnlyMode /
    // lbddScratchMode, and the restore lock at the top), so re-derive it.
    _syncModeRadioAvailability();
    document.getElementById('atom-selection-section')?.classList.add('hidden');
    document.getElementById('fragment-growing-opts')?.classList.add('hidden');
    // Generate button
    const btn = document.getElementById('generate-btn');
    if (btn) {
        btn.disabled = !!opts.generateBtnDisabled;
        btn.innerHTML = '<span class="btn-icon"></span> Generate Ligands';
        btn.onclick = startGeneration;
    }
    // Hide Ligand button
    const hideLigBtn = document.getElementById('btn-hide-ligand');
    if (hideLigBtn) { hideLigBtn.textContent = 'Hide Ligand'; hideLigBtn.classList.remove('active'); }
    // Viewer toolbar toggles mirror the state flags reset above.
    document.querySelectorAll('#btn-surface, #btn-full-atom, #btn-binding-site, #btn-int-ref')
        .forEach(b => b.classList.remove('active'));
    document.querySelectorAll('#view-complex, #view-protein, #view-ligand')
        .forEach(b => b.classList.toggle('active', b.id === `view-${state.viewMode}`));
    // Status badge & device badge
    setBadge('idle', 'Ready');
    _updateDeviceBadge('NO GPU', 'idle');
    // Reset generation settings (mode, filters, etc.)
    _resetGenerationSettings();
    // Hide sidebar sections that need inputs
    _updateSidebarVisibility();
    // Unfreeze sidebar if it was frozen
    _freezeSidebar(false);
    // Programmatic reset: go back to the setup pane, and refresh the action-bar
    // summary explicitly (value writes above fire no input/change events).
    setWorkbenchStage('setup');
    _refreshRunSummary();
}

/** Re-derive the action-bar run summary (defined by the inline script in index.html). */
function _refreshRunSummary() {
    if (typeof window.updateRunSummary === 'function') window.updateRunSummary();
}

/**
 * Return to the landing / checkpoint-selection page, fully resetting
 * all application state so the user can start from scratch.
 */
function returnToLanding() { // NOSONAR
    if (state._generating && state.jobId) {
        authFetch(`${API_BASE}/cancel/${state.jobId}`, { method: 'POST' }).catch(() => { /* fire-and-forget cancel */ });
    }
    _resetAppState({ generateBtnDisabled: false, resetWorkflow: true });

    // ── Transition back to landing page ──
    document.getElementById('main-app').classList.add('hidden');
    const landing = document.getElementById('landing-page');
    landing.classList.remove('hidden', 'fade-out');

    // Reset landing page status text and launch button
    const status = document.getElementById('landing-status');
    if (status) { status.classList.add('hidden'); status.textContent = ''; }
    const launchBtn = document.getElementById('launch-btn');
    if (launchBtn) {
        launchBtn.disabled = !_selectedCkptPath || _ckptStatus !== 'ok';
        launchBtn.innerHTML = 'Launch';
    }
}

/**
 * Reset the current session without returning to the landing page.
 * Clears uploads, viewer, ligand/protein state, conformer picker,
 * SMILES input, and results so the user can re-upload fresh.
 */
function resetCurrentSession(silent = false) { // NOSONAR
    if (state._generating && state.jobId) {
        authFetch(`${API_BASE}/cancel/${state.jobId}`, { method: 'POST' }).catch(() => { /* fire-and-forget cancel */ });
    }
    _resetAppState({ generateBtnDisabled: true, clearFileInputs: true });
    _applyWorkflowMode(state.workflowType);
    if (!silent) showToast('Session reset — upload new files to start', 'info');
}

function initViewer() {
    const container = document.getElementById('viewer3d');
    state.viewer = ViewerAdapter.create(container, {
        backgroundColor: COLORS.bgViewer,
        antialias: true,
        id: 'mol-viewer',
        hoverDuration: 250,
    });
    // No picking is registered here (no models exist yet): renderLigand() and
    // renderProtein() register it per model, and it survives restyling.
    state.viewer.render();
    _attachLassoListeners();

    // Track whether mouse is inside the viewer canvas
    state._mouseInViewer = false;
    container.addEventListener('mouseenter', function () {
        state._mouseInViewer = true;
    });

    // Clear residue hover when cursor leaves the viewer canvas
    container.addEventListener('mouseleave', function () {
        state._mouseInViewer = false;
        const card = document.getElementById('residue-hover-card');
        if (card) card.style.display = 'none';
        _clearHoverHighlight();
    });
}

async function checkBackend() {
    const controller = new AbortController();
    const tid = setTimeout(() => controller.abort(), 5000);
    try {
        const resp = await authFetch(`${API_BASE}/health`, { signal: controller.signal });
        clearTimeout(tid);
        if (!resp.ok) throw new Error('Server error');
        const data = await resp.json();
        const dot = document.getElementById('backend-status');
        dot.style.color = data.status === 'ok' ? PALETTE.success : PALETTE.danger;
        dot.title = `Server: ${data.status} | RDKit: ${data.rdkit}`;
        // Create the compute badge (starts idle — no GPU allocated yet)
        let deviceBadge = document.getElementById('device-badge');
        if (!deviceBadge) {
            deviceBadge = document.createElement('span');
            deviceBadge.id = 'device-badge';
            deviceBadge.style.marginRight = '6px';
            deviceBadge.style.fontSize = '13px';
            dot.parentElement.insertBefore(deviceBadge, dot);
        }
        // Badge stays idle until Generate is clicked
        _updateDeviceBadge('NO GPU', 'idle');
    } catch (e) {
        clearTimeout(tid);
        console.debug('Status check failed:', e.message);
        document.getElementById('backend-status').style.color = PALETTE.danger;
    }
}

// ===== File Upload =====
function handleProteinDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    const file = e.dataTransfer.files[0];
    if (file) {
        const input = document.getElementById('protein-file');
        const dt = new DataTransfer();
        dt.items.add(file);
        input.files = dt.files;
        uploadProtein(input);
    }
}

function handleLigandDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    const file = e.dataTransfer.files[0];
    if (file) {
        const input = document.getElementById('ligand-file');
        const dt = new DataTransfer();
        dt.items.add(file);
        input.files = dt.files;
        uploadLigand(input);
    }
}

/**
 * Replacing the protein or the reference ligand wipes every generated round
 * (the results were conditioned on the old inputs and the server job is reset).
 * With the Setup stage editable after a run, that is one click away, so ask
 * first. Returns true when it is safe to proceed.
 *
 * @param {string} what   'protein' | 'ligand' | 'structure' (for the message)
 * @param {HTMLInputElement} [input]  file input to clear when the user cancels,
 *                                    so choosing the same file again re-fires change
 */
function _confirmDiscardResults(what, input) {
    const rounds = (state.allGeneratedResults || []).length;
    if (!(state.generatedResults || []).length && !rounds) return true;
    const n = (state.allGeneratedResults || []).reduce((a, r) => a + (r.results?.length || 0), 0)
        || state.generatedResults.length;
    const ok = window.confirm(
        `Loading a new ${what} deletes the ${n} generated ligand${n === 1 ? '' : 's'} `
        + 'from this session (they were generated for the current inputs). '
        + 'Save them first if you need them.\n\nContinue?'
    );
    if (!ok && input) input.value = '';
    return ok;
}

async function uploadProtein(input) { // NOSONAR
    const file = input.files[0];
    if (!file) return;
    if (!_confirmDiscardResults('protein', input)) return;

    // Which session this upload belongs to; checked again once it answers.
    const epoch = _sessionEpoch;
    setBadge('loading', 'Uploading…');
    const formData = new FormData();
    formData.append('file', file);

    try {
        const resp = await authFetch(`${API_BASE}/upload/protein`, {
            method: 'POST',
            body: formData,
        });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();

        // Something took the screen over while this upload was in flight — a
        // session restore, which owns the job and the results now. Drop this
        // response rather than run the reset block below over it; the discard
        // the user confirmed was about the old session, not this one.
        //
        // The epoch, not the lock: a slow upload whose response lands just
        // AFTER a successful restore has released the lock would otherwise wipe
        // the restored results with no prompt, and one that lands after a
        // restore which failed before taking over would be dropped for no
        // reason, leaving the badge stuck on "Uploading…".
        if (epoch !== _sessionEpoch) {
            console.warn('Upload discarded: the session it belonged to is gone.');
            return;
        }

        // Reset all state from previous job when re-uploading a protein
        if (state.generatedModel !== null) {
            state.viewer.removeModel(state.generatedModel);
            state.generatedModel = null;
        }
        // Remove previous ligand model, labels, and selection spheres
        if (state.ligandModel !== null) {
            state.viewer.removeModel(state.ligandModel);
            state.ligandModel = null;
        }
        state.atomLabels.forEach(l => state.viewer.removeLabel(l));
        state.atomLabels = [];
        state.selectionSpheres.forEach(s => state.viewer.removeShape(s));
        state.selectionSpheres = [];
        state.selectionSphereMap.clear();
        // Remove any surfaces
        if (state.surfaceOn) {
            state.viewer.removeAllSurfaces();
            state.surfaceOn = false;
            const surfBtn = document.getElementById('btn-surface');
            if (surfBtn) surfBtn.classList.remove('active');
        }
        state.generatedResults = [];
        state.activeResultIdx = -1;
        state.allGeneratedResults = [];
        state.iterationIdx = 0;
        state.ligandData = null;
        state.fixedAtoms.clear();
        state.heavyAtomMap.clear();
        state.refLigandVisible = true;
        state.genHsVisible = false;
        state.genUsedOptimization = false;
        // Reset Hide Ligand button
        const hideLigBtn = document.getElementById('btn-hide-ligand');
        if (hideLigBtn) { hideLigBtn.textContent = 'Hide Ligand'; hideLigBtn.classList.remove('active'); }
        clearInteractions3D();
        clearAutoHighlight();
        clearPriorCloud();
        state._uploadedPriorCenterFilename = null;
        closeMol2DOverlay();
        // Reset ligand upload UI
        document.getElementById('ligand-placeholder').classList.remove('hidden');
        document.getElementById('ligand-success').classList.add('hidden');
        document.getElementById('ligand-info')?.classList.add('hidden');
        // Reset results UI
        const list = document.getElementById('results-list');
        list.classList.add('hidden');
        list.innerHTML = '';
        document.getElementById('results-placeholder').classList.remove('hidden');
        document.getElementById('gen-summary').classList.add('hidden');
        document.getElementById('bulk-actions')?.classList.add('hidden');
        document.getElementById('gen-hs-controls')?.classList.add('hidden');
        document.getElementById('save-section')?.classList.add('hidden');
        // Reset generation mode to de novo
        state.genMode = 'denovo';
        const denovoRadio = document.querySelector('input[name="gen-mode"][value="denovo"]');
        if (denovoRadio) denovoRadio.checked = true;
        document.getElementById('atom-selection-section').classList.add('hidden');
        document.getElementById('fragment-growing-opts')?.classList.add('hidden');
        // Reset generation settings & filter options
        _resetGenerationSettings();
        // Reset metrics
        const metricsPanel = document.getElementById('metrics-panel');
        if (metricsPanel) metricsPanel.classList.add('hidden');
        const metricsLog = document.getElementById('metrics-log');
        if (metricsLog) metricsLog.innerHTML = '';

        state.jobId = data.job_id;
        state.proteinData = data;

        document.getElementById('protein-placeholder').classList.add('hidden');
        document.getElementById('protein-success').classList.remove('hidden');
        document.getElementById('protein-filename').textContent = data.filename;
        document.getElementById('viewer-overlay').classList.add('hidden');
        // Clear stale RCSB UI if user previously used RCSB fetch
        document.getElementById('rcsb-success')?.classList.add('hidden');
        const rcsbIn = document.getElementById('rcsb-pdb-input');
        if (rcsbIn) rcsbIn.value = '';
        // Show the pocket-only toggle (SBDD)
        const pocketToggle = document.getElementById('pocket-only-toggle');
        if (pocketToggle) pocketToggle.classList.remove('hidden');

        renderProtein(data.pdb_data, data.format);
        setBadge('success', 'Protein loaded');
        showToast(`Protein loaded: ${data.filename}`, 'success');
        updateGenerateBtn();
    } catch (e) {
        console.error(e);
        setBadge('error', 'Upload failed');
        let errMsg = 'Failed to upload protein file';
        try {
            const parsed = JSON.parse(e.message);
            if (parsed.detail) errMsg = parsed.detail;
        } catch (parseErr) {
            console.debug('Error parse failed:', parseErr.message);
            if (e.message && e.message.length < 300) errMsg = e.message;
        }
        showToast(errMsg, 'error');
    }
}


/**
 * Fetch a PDB structure from RCSB by PDB ID.
 * Downloads protein + ligand via the server, then loads them
 * into the viewer (same behavior as manual upload).
 */
async function fetchFromRCSB() {
    const input = document.getElementById('rcsb-pdb-input');
    const pdbId = (input.value || '').trim().toUpperCase();
    if (!pdbId || pdbId.length !== 4 || !/^[A-Za-z0-9]{4}$/.test(pdbId)) {
        showToast('Enter a valid 4-character PDB ID', 'error');
        return;
    }
    if (!_confirmDiscardResults('protein')) return;

    const fetchBtn = document.getElementById('rcsb-fetch-btn');
    fetchBtn.disabled = true;
    setBadge('loading', 'Fetching from RCSB…');
    // Which session this fetch belongs to; checked again once it answers.
    const epoch = _sessionEpoch;

    try {
        const resp = await authFetch(`${API_BASE}/fetch-rcsb`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ pdb_id: pdbId }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();

        // Same guard as the uploads, and for the same reason: this is the other
        // path that waits on an outside server, so it is the other one that can
        // answer after a session restore has taken the screen, the job id and
        // the results over — and then wipe all three with no prompt, since the
        // discard the user confirmed was about the session that is now gone.
        if (epoch !== _sessionEpoch) {
            console.warn('RCSB fetch discarded: the session it belonged to is gone.');
            return;
        }

        // ── Reset state from any previous job (same as uploadProtein) ──
        if (state.generatedModel !== null) {
            state.viewer.removeModel(state.generatedModel);
            state.generatedModel = null;
        }
        if (state.ligandModel !== null) {
            state.viewer.removeModel(state.ligandModel);
            state.ligandModel = null;
        }
        state.atomLabels.forEach(l => state.viewer.removeLabel(l));
        state.atomLabels = [];
        state.selectionSpheres.forEach(s => state.viewer.removeShape(s));
        state.selectionSpheres = [];
        state.selectionSphereMap.clear();
        if (state.surfaceOn) {
            state.viewer.removeAllSurfaces();
            state.surfaceOn = false;
            const surfBtn = document.getElementById('btn-surface');
            if (surfBtn) surfBtn.classList.remove('active');
        }
        state.generatedResults = [];
        state.activeResultIdx = -1;
        state.allGeneratedResults = [];
        state.iterationIdx = 0;
        state.ligandData = null;
        state.fixedAtoms.clear();
        state.heavyAtomMap.clear();
        state.refLigandVisible = true;
        state.genHsVisible = false;
        state.genUsedOptimization = false;
        state.pocketOnlyMode = false;
        state.lbddScratchMode = false;
        clearInteractions3D();
        clearAutoHighlight();
        clearPriorCloud();
        state._uploadedPriorCenterFilename = null;
        closeMol2DOverlay();
        // Reset ligand upload UI
        document.getElementById('ligand-placeholder').classList.remove('hidden');
        document.getElementById('ligand-success').classList.add('hidden');
        document.getElementById('ligand-info')?.classList.add('hidden');
        // Reset results UI
        const rl = document.getElementById('results-list');
        if (rl) { rl.classList.add('hidden'); rl.innerHTML = ''; }
        document.getElementById('results-placeholder')?.classList.remove('hidden');
        document.getElementById('gen-summary')?.classList.add('hidden');
        document.getElementById('bulk-actions')?.classList.add('hidden');
        document.getElementById('gen-hs-controls')?.classList.add('hidden');
        document.getElementById('save-section')?.classList.add('hidden');
        // Reset generation mode
        state.genMode = 'denovo';
        const denovoRadio = document.querySelector('input[name="gen-mode"][value="denovo"]');
        if (denovoRadio) denovoRadio.checked = true;
        document.getElementById('atom-selection-section').classList.add('hidden');
        document.getElementById('fragment-growing-opts')?.classList.add('hidden');
        _resetGenerationSettings();
        // Reset metrics
        const mp = document.getElementById('metrics-panel');
        if (mp) mp.classList.add('hidden');
        const ml = document.getElementById('metrics-log');
        if (ml) ml.innerHTML = '';

        // ── Store protein data ──
        state.jobId = data.job_id;
        state.proteinData = {
            job_id: data.job_id,
            filename: data.protein_filename,
            format: '.pdb',
            pdb_data: data.pdb_data,
        };

        // Update protein upload UI to show success
        document.getElementById('protein-placeholder').classList.add('hidden');
        document.getElementById('protein-success').classList.remove('hidden');
        document.getElementById('protein-filename').textContent = data.protein_filename;
        document.getElementById('viewer-overlay').classList.add('hidden');

        // Update RCSB success indicator
        document.getElementById('rcsb-success').classList.remove('hidden');

        // Render protein
        renderProtein(data.pdb_data, '.pdb');

        if (data.ligand_found && data.ligand) {
            // ── Ligand was found — load it ──
            state.ligandData = data.ligand;
            state.ligandData._atomByIdx = new Map();
            data.ligand.atoms.forEach(a => state.ligandData._atomByIdx.set(a.idx, a));

            // Build heavy-atom index map
            state.heavyAtomMap = new Map();
            let heavyIdx = 0;
            data.ligand.atoms.forEach(a => {
                if (a.atomicNum !== 1) {
                    state.heavyAtomMap.set(a.idx, heavyIdx);
                    heavyIdx++;
                }
            });

            // Update ligand upload UI
            document.getElementById('ligand-placeholder').classList.add('hidden');
            document.getElementById('ligand-success').classList.remove('hidden');
            document.getElementById('ligand-filename').textContent = data.ligand.filename;

            // Populate ligand info card
            const infoCard = document.getElementById('ligand-info');
            infoCard.classList.remove('hidden');
            document.getElementById('ligand-smiles').textContent = data.ligand.smiles_noH || data.ligand.smiles || 'N/A';
            document.getElementById('ligand-heavy-atoms').textContent = data.ligand.num_heavy_atoms;
            document.getElementById('ligand-total-atoms').textContent = data.ligand.num_atoms;
            state.refHasExplicitHs = data.ligand.has_explicit_hs || false;
            state.numHeavyAtoms = data.ligand.num_heavy_atoms;
            _showNumHeavyAtomsField(data.ligand.num_heavy_atoms, 'from RCSB — editable');

            // Ref affinity (not applicable for RCSB-fetched, so this hides the row)
            _showRefAffinity(data.ligand.ref_affinity);

            // Populate property filter panel
            if (data.ligand.ref_properties) {
                populatePropertyFilterPanel(data.ligand.ref_properties);
            }
            _showRefLigandCard();

            renderLigand(data.ligand.sdf_data);

            // Hide SBDD guidance and pocket-only toggle
            document.getElementById('sbdd-guidance')?.classList.add('hidden');
            document.getElementById('pocket-only-toggle')?.classList.add('hidden');

            // Show all generation modes again; `disabled` is left to
            // _syncModeRadioAvailability(), which also knows about the restore lock.
            document.querySelectorAll('input[name="gen-mode"]').forEach(r => {
                r.closest('.mode-option')?.classList.remove('hidden');
            });
            _syncModeRadioAvailability();
            document.getElementById('filter-cond-substructure')?.closest('.setting-group')?.classList.remove('hidden');

            document.getElementById('rcsb-loaded-label').textContent =
                `${pdbId} loaded (protein + ligand: ${data.ligand.ligand_id})`;
            setBadge('success', 'Complex loaded');
            showToast(`Loaded ${pdbId} from RCSB: protein + ligand ${data.ligand.ligand_id}`, 'success');

            _fetchAndRenderPriorCloudPreview();
        } else {
            // ── No ligand found — show protein, let user choose next step ──
            document.getElementById('rcsb-loaded-label').textContent =
                `${pdbId} loaded (protein only — no ligand found)`;

            // Show pocket-only toggle so user can choose de novo
            const pocketToggle = document.getElementById('pocket-only-toggle');
            if (pocketToggle) pocketToggle.classList.remove('hidden');

            setBadge('success', 'Protein loaded');
            showToast(`No ligand found in ${pdbId} — upload a ligand or continue in pocket-only de novo mode`, 'info');
        }

        updateGenerateBtn();
        _updateSidebarVisibility();
    } catch (e) {
        console.error(e);
        setBadge('error', 'RCSB fetch failed');
        let errMsg = `Failed to fetch PDB ${pdbId} from RCSB`;
        try {
            const parsed = JSON.parse(e.message);
            if (parsed.detail) errMsg = parsed.detail;
        } catch (_parseErr) {
            if (e.message && e.message.length < 300) errMsg = e.message;
        }
        showToast(errMsg, 'error');
    } finally {
        fetchBtn.disabled = false;
    }
}


async function uploadLigand(input) { // NOSONAR
    const file = input.files[0];
    if (!file) return;
    if (!_confirmDiscardResults('ligand', input)) return;

    const isLBDD = state.workflowType === 'lbdd';

    // In SBDD mode, protein must be uploaded first (creates the job)
    if (!isLBDD && !state.jobId) {
        showToast('Upload a protein first', 'error');
        return;
    }

    // Which session this upload belongs to; checked again once it answers.
    const epoch = _sessionEpoch;
    setBadge('loading', 'Uploading…');
    const formData = new FormData();
    formData.append('file', file);

    _beginRefChange();
    try {
        let resp, data;
        if (isLBDD && !state.jobId) {
            // LBDD: use /upload/molecule which creates a job without protein
            resp = await authFetch(`${API_BASE}/upload/molecule`, {
                method: 'POST',
                body: formData,
            });
        } else {
            resp = await authFetch(`${API_BASE}/upload/ligand/${state.jobId}`, {
                method: 'POST',
                body: formData,
            });
        }
        if (!resp.ok) throw new Error(await resp.text());
        data = await resp.json();

        // Something took the screen over while this upload was in flight — a
        // session restore, which owns the job and the results now. Drop this
        // response rather than run the reset block below over it; the discard
        // the user confirmed was about the old session, not this one.
        //
        // The epoch, not the lock: a slow upload whose response lands just
        // AFTER a successful restore has released the lock would otherwise wipe
        // the restored results with no prompt, and one that lands after a
        // restore which failed before taking over would be dropped for no
        // reason, leaving the badge stuck on "Uploading…".
        if (epoch !== _sessionEpoch) {
            console.warn('Upload discarded: the session it belonged to is gone.');
            return;
        }

        // For LBDD, the molecule upload returns a job_id
        if (isLBDD && data.job_id) {
            state.jobId = data.job_id;
        }

        // ── Reset ligand-dependent state from previous ligand ──
        if (state.generatedModel !== null) {
            state.viewer.removeModel(state.generatedModel);
            state.generatedModel = null;
        }
        state.generatedResults = [];
        state.activeResultIdx = -1;
        state.allGeneratedResults = [];
        state.iterationIdx = 0;
        state.fixedAtoms.clear();
        state.heavyAtomMap.clear();
        state.genHsVisible = false;
        state.genUsedOptimization = false;
        clearInteractions3D();
        clearAutoHighlight();
        clearPriorCloud();
        closeMol2DOverlay();
        // Reset results UI
        const resList = document.getElementById('results-list');
        if (resList) { resList.classList.add('hidden'); resList.innerHTML = ''; }
        document.getElementById('results-placeholder')?.classList.remove('hidden');
        document.getElementById('gen-summary')?.classList.add('hidden');
        document.getElementById('bulk-actions')?.classList.add('hidden');
        document.getElementById('gen-hs-controls')?.classList.add('hidden');
        document.getElementById('save-section')?.classList.add('hidden');
        document.getElementById('analysis-section')?.classList.add('hidden');
        // Reset metrics
        const mp = document.getElementById('metrics-panel');
        if (mp) mp.classList.add('hidden');
        const ml = document.getElementById('metrics-log');
        if (ml) ml.innerHTML = '';

        state.ligandData = data;

        // Build atom index map for O(1) lookups by idx
        state.ligandData._atomByIdx = new Map();
        data.atoms.forEach(a => state.ligandData._atomByIdx.set(a.idx, a));

        // Build mapping from H-inclusive RDKit indices → heavy-atom-only indices.
        // FLOWR removes hydrogens, so atom numbering changes. We must send
        // heavy-atom-only indices to the server for substructure inpainting.
        state.heavyAtomMap = new Map();
        let heavyIdx = 0;
        data.atoms.forEach(a => {
            if (a.atomicNum !== 1) {
                state.heavyAtomMap.set(a.idx, heavyIdx);
                heavyIdx++;
            }
        });

        document.getElementById('ligand-placeholder').classList.add('hidden');
        document.getElementById('ligand-success').classList.remove('hidden');
        document.getElementById('ligand-filename').textContent = data.filename;

        const infoCard = document.getElementById('ligand-info');
        infoCard.classList.remove('hidden');
        document.getElementById('ligand-smiles').textContent = data.smiles_noH || data.smiles || 'N/A';
        document.getElementById('ligand-heavy-atoms').textContent = data.num_heavy_atoms;
        document.getElementById('ligand-total-atoms').textContent = data.num_atoms;

        // Track whether the original file had explicit Hs
        state.refHasExplicitHs = data.has_explicit_hs || false;

        // Show detected reference affinity
        _showRefAffinity(data.ref_affinity);

        document.getElementById('viewer-overlay')?.classList.add('hidden');
        renderLigand(data.sdf_data);
        setBadge('success', state.proteinData ? 'Complex loaded' : 'Ligand loaded');
        showToast(`Ligand loaded: ${data.filename} (${data.num_heavy_atoms} heavy atoms)`, 'success');

        // ── De novo helpers: populate num_heavy_atoms from reference ligand ──
        state.numHeavyAtoms = data.num_heavy_atoms;
        _showNumHeavyAtomsField(data.num_heavy_atoms, 'from reference — editable');

        // ── Populate property filter panel with reference-based defaults ──
        if (data.ref_properties) {
            populatePropertyFilterPanel(data.ref_properties);
        }

        // Show the reference ligand card in right panel
        _showRefLigandCard();

        // If pocket-only / scratch mode was previously active, deactivate it
        // now that a real ligand has been provided.
        if (state.pocketOnlyMode) {
            state.pocketOnlyMode = false;
            document.getElementById('pocket-only-btn')?.classList.remove('active');
        }
        if (state.lbddScratchMode) {
            state.lbddScratchMode = false;
            document.getElementById('lbdd-scratch-btn')?.classList.remove('active');
        }

        // Hide unselected upload options and guidance text after successful upload
        if (isLBDD) {
            // LBDD: hide guidance, SMILES input, and scratch button
            document.getElementById('lbdd-guidance')?.classList.add('hidden');
            document.getElementById('smiles-input-group')?.classList.add('hidden');
            document.getElementById('lbdd-scratch-group')?.classList.add('hidden');
        } else {
            // SBDD: hide guidance and pocket-only toggle
            document.getElementById('sbdd-guidance')?.classList.add('hidden');
            document.getElementById('pocket-only-toggle')?.classList.add('hidden');
        }

        // A reference ligand exists, so the conditional modes are back on the
        // table. Show them; `disabled` is _syncModeRadioAvailability()'s, which
        // also keeps them locked while a session restore is in flight.
        document.querySelectorAll('input[name="gen-mode"]').forEach(r => {
            r.closest('.mode-option')?.classList.remove('hidden');
        });
        _syncModeRadioAvailability();
        // Re-show filter-substructure checkbox
        document.getElementById('filter-cond-substructure')?.closest('.setting-group')?.classList.remove('hidden');

        updateGenerateBtn();
        _updateSidebarVisibility();

        // Show prior cloud for the currently selected mode now that inputs
        // are available (de novo is the default).
        const hasSbddInputs = !isLBDD && state.proteinData && state.ligandData && state.jobId;
        const hasLbddInputs = isLBDD && state.ligandData && state.jobId;
        if (hasSbddInputs || hasLbddInputs) {
            if (state.genMode === 'substructure_inpainting') {
                _updateSubstructurePriorCloud();
            } else {
                _fetchAndRenderPriorCloudPreview();
            }
        }
    } catch (e) {
        console.error(e);
        setBadge('error', 'Upload failed');
        // Extract server error message (FastAPI returns {"detail": "..."})
        let errMsg = 'Failed to upload ligand file';
        try {
            const parsed = JSON.parse(e.message);
            if (parsed.detail) errMsg = parsed.detail;
        } catch (parseErr) {
            console.debug('Error parse failed:', parseErr.message);
            if (e.message && e.message.length < 300) errMsg = e.message;
        }
        showToast(errMsg, 'error');
    } finally {
        _endRefChange();
    }
}

// =========================================================================
// Pocket-Only Mode (SBDD) & Scratch Mode (LBDD) + Heavy Atoms Control
// =========================================================================

// True from the moment a session file has PASSED validation until the restore
// has finished or failed — not from the moment one is picked, so a file that is
// never going to load locks nothing. _handleSessionFileSelect() owns it and
// _setRestoreLock() is the only thing that writes it. Declared up here because
// its readers — _syncModeRadioAvailability(), uploadProtein() and uploadLigand()
// — all sit far above its own code; they run long after this line has, so the
// `let`'s temporal dead zone never comes into it.
let _restoreInFlight = false;

// The regions a restore rewrites. A restore takes a second or two and is NOT
// cancellable: making it interruptible correctly took five attempts and broke
// something new each time (a half-applied screen, a revived stale mode, a
// teardown that wiped a fresh upload), so the screen is locked instead and the
// restore always runs to completion. `inert` is the whole lock: one property per
// region, it stops pointer AND keyboard interaction and takes the region out of
// the tab order and the accessibility tree, and it does not touch `disabled`,
// so it cannot fight the handful of places that own that.
//
// The topbar is in the list for RESET and the logo specifically: those two were
// the source of every interruption bug, and they have no business running while
// the restore is half-written. The two viewer toolbar rows are here for the same
// reason — they are ordinary buttons, and hide-ligand pressed during the
// renderResults await sets state.refLigandVisible = false, which
// _restoreViewState() then never undoes. Only #viewer3d itself is left live: a
// shift+click there can add an atom to state.fixedAtoms, but the chips are drawn
// from that same state, so the screen and the request still agree — and making a
// canvas the Mol* adapter owns `inert` is not something this change can test.
const _RESTORE_LOCK_REGIONS = [
    '#landing-page', '.topbar', '#setup-pane', '#results-panel', '#actionbar',
    '#view-tabs', '.viewer-toolbar',
];

// Every request a restore waits on carries this as an AbortSignal timeout, which
// is what makes the lock safe to hold: there is no way to wait for ever, so the
// `finally` that releases it always runs. The restore awaits three fetches —
// /api/session/restore, /register-checkpoint and the prior-cloud preview
// (reached through renderResults too) — each with its own timeout, so the
// bound is ~90 s of locked screen, plus the 4 s dwell if it then fails.
// Bounded, not quick. Its fourth await, the 450 ms landing-transition
// setTimeout, is NOT bounded by its timer alone: a throw in the callback would
// leave the promise pending for ever, so the callback catches and rejects. The
// timer bounds the wait; that try/catch is what bounds the promise.
// (`inert` and `AbortSignal.timeout` are both of the same browser vintage as
// the Mol* build this app ships, so the lock and its escape stand or fall
// together rather than one without the other.)
const RESTORE_REQUEST_TIMEOUT_MS = 30000;

// How long the "this page will reload" toast stays up before the reload. Long
// enough to read, short enough that nobody thinks the app has hung — and the
// screen stays locked for the wait, so the delay cannot be used for anything.
const RELOAD_TOAST_DWELL_MS = 4000;

// Set only by _reloadAfterLostRestore(), which reloads on purpose after the
// session it was restoring is already gone: the unload warning would otherwise
// ask the user to confirm losing what has in fact been lost.
let _suppressUnloadWarning = false;

// Bumped every time something takes the screen over from under work that was
// already in flight — today only a session restore, at its point of no return.
// An upload captures it before its request and compares after, which is the
// only identity that works for uploadProtein(), whose whole job is to create
// the job id a staleness check would otherwise compare.
let _sessionEpoch = 0;

/**
 * Swallow a file dropped anywhere while the screen is locked.
 *
 * `inert` takes the drop zones out of event targeting, so a drop lands on the
 * document instead — and with no handler there the browser NAVIGATES to the
 * file, discarding the page. On the landing page there is no `beforeunload` to
 * warn about it either.
 */
function _swallowDrop(e) {
    e.preventDefault();
}

/**
 * Lock or unlock the screen for the duration of a session restore.
 *
 * Set once at the start of _handleSessionFileSelect() and released in its
 * `finally`, which is the only release. It cannot stick: every request the
 * restore waits on carries an AbortSignal timeout, so every path through that
 * `try` terminates and reaches the `finally` — and _resetAppState() lowers the
 * flag too, so RESET is still the escape hatch if anything ever gets past that.
 */
function _setRestoreLock(on) {
    _restoreInFlight = on;
    // querySelectorAll, not querySelector: a selector here may well match more
    // than one region, and locking the first only would be a silent half-lock.
    _RESTORE_LOCK_REGIONS.forEach(sel => {
        document.querySelectorAll(sel).forEach(el => { el.inert = on; });
    });
    const bind = on ? document.addEventListener : document.removeEventListener;
    bind.call(document, 'dragover', _swallowDrop);
    bind.call(document, 'drop', _swallowDrop);
    // The radios' own `disabled` reads the flag, so it agrees with the lock even
    // if an upload that was already in flight re-enables them underneath it.
    _syncModeRadioAvailability();
}

/**
 * The only writer of `disabled` on the generation-mode radios.
 *
 * Two independent things take them away and both have to be honoured at once:
 *
 *  - a de novo-only run (pocket-only / LBDD-from-scratch) has no reference
 *    ligand, so every conditional mode is off the table (_applyDenovoOnlyUI);
 *  - a session restore in flight is part-way through writing the panels, the
 *    selection and the prior cloud that a mode click would reconfigure
 *    (_restoreInFlight).
 *
 * There were four writers, and the restore lost to all of them:
 * _applyDenovoOnlyUI() runs inside the restore's own _applySavedSettingsToDom()
 * step and handed six of the seven radios back mid-restore, and fetchFromRCSB(),
 * uploadLigand() and _resetGenerationSettings() each re-enabled the lot. All
 * four now un-hide their `.mode-option` rows and call this, which is the only
 * place `disabled` is decided, so none of them can contradict the lock.
 */
function _syncModeRadioAvailability() {
    const denovoOnly = state.pocketOnlyMode || state.lbddScratchMode;
    document.querySelectorAll('input[name="gen-mode"]').forEach(r => {
        const needsRefLigand = r.value !== 'denovo';
        // `wasFrozen` is _freezeSidebar()'s marker, present exactly while it
        // holds a control. Honoured here so a sync during a live generation (or
        // during the post-generation lock) cannot hand the radios back mid-run;
        // _freezeSidebar(false) restores them from that same marker, which
        // records the denovo-only case correctly.
        r.disabled = _restoreInFlight || ('wasFrozen' in r.dataset)
            || (denovoOnly && needsRefLigand);
    });
}

/**
 * Put the input pane in (or out of) the "no reference ligand" shape that
 * pocket-only (SBDD) and scratch (LBDD) de novo need: without a reference
 * there is nothing for the conditional modes to keep or replace, so they go
 * away along with the ligand upload boxes and the substructure filter.
 *
 * Derived from state, so enablePocketOnlyMode(), enableLbddScratchMode() and
 * a session restore all put up the same screen. Re-showing what the modes
 * hid is left to _resetAppState() / _resetGenerationSettings(), which own the
 * "nothing loaded yet" screen.
 */
function _applyDenovoOnlyUI() {
    const on = state.pocketOnlyMode || state.lbddScratchMode;
    document.getElementById('pocket-only-btn')?.classList.toggle('active', state.pocketOnlyMode);
    document.getElementById('lbdd-scratch-btn')?.classList.toggle('active', state.lbddScratchMode);
    // Hide conditional modes that require a reference ligand. Their `disabled`
    // is not set here: _syncModeRadioAvailability() is its only writer, because
    // a session restore also wants them locked and this function runs from
    // inside the restore (via the pocketOnlyMode / lbddScratchMode writers).
    document.querySelectorAll('input[name="gen-mode"]:not([value="denovo"])').forEach(r => {
        r.closest('.mode-option')?.classList.toggle('hidden', on);
    });
    _syncModeRadioAvailability();
    // The filter-substructure checkbox (no substructure to filter against)
    document.getElementById('filter-cond-substructure')?.closest('.setting-group')?.classList.toggle('hidden', on);
    if (!on) return;
    // Unselected upload options and guidance text
    document.getElementById('ligand-upload-group')?.classList.add('hidden');
    document.getElementById('pocket-only-toggle')?.classList.add('hidden');
    document.getElementById('smiles-input-group')?.classList.add('hidden');
    document.getElementById('lbdd-scratch-group')?.classList.add('hidden');
    document.getElementById(state.lbddScratchMode ? 'lbdd-guidance' : 'sbdd-guidance')?.classList.add('hidden');
}

/**
 * Enable pocket-only de novo mode (SBDD).
 * The user uploaded a protein pocket file but no ligand.
 * Shows the num_heavy_atoms field and enables generation controls.
 */
async function enablePocketOnlyMode() {
    state.pocketOnlyMode = true;
    state.genMode = 'denovo';

    // Show the num heavy atoms field
    _showNumHeavyAtomsField(25, 'Pocket-only de novo (no reference ligand)');

    // Hide viewer overlay
    document.getElementById('viewer-overlay')?.classList.add('hidden');

    // Force de novo mode; the rest of the no-reference screen follows state
    const denovoRadio = document.querySelector('input[name="gen-mode"][value="denovo"]');
    if (denovoRadio) denovoRadio.checked = true;
    _applyDenovoOnlyUI();

    // Update UI
    updateGenerateBtn();
    _updateSidebarVisibility();

    // Create a de novo job on the server (no ligand needed)
    try {
        const resp = await authFetch(`${API_BASE}/create-denovo-job`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                job_id: state.jobId,
                num_heavy_atoms: state.numHeavyAtoms,
                workflow_type: 'sbdd',
            }),
        });
        if (resp.ok) {
            await resp.json();
            // job_id stays the same; job now has de novo metadata
        }
    } catch (e) {
        console.warn('Failed to create de novo job:', e);
    }

    // Fetch and render prior cloud preview at pocket COM
    _fetchAndRenderPriorCloudPreview();

    showToast('Pocket-only de novo mode enabled — specify the number of heavy atoms', 'info');
}

/**
 * Enable LBDD scratch mode — generate molecules without a reference.
 * Shows the num_heavy_atoms field and enables generation.
 */
async function enableLbddScratchMode() {
    state.lbddScratchMode = true;
    state.genMode = 'denovo';

    // Show the num heavy atoms field
    _showNumHeavyAtomsField(25, 'De novo from scratch (no reference molecule)');

    // Hide viewer overlay
    document.getElementById('viewer-overlay')?.classList.add('hidden');

    // Force de novo mode; the rest of the no-reference screen follows state
    const denovoRadio = document.querySelector('input[name="gen-mode"][value="denovo"]');
    if (denovoRadio) denovoRadio.checked = true;
    _applyDenovoOnlyUI();

    // Create a scratch job on the server
    try {
        const resp = await authFetch(`${API_BASE}/create-denovo-job`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                num_heavy_atoms: state.numHeavyAtoms,
                workflow_type: 'lbdd',
            }),
        });
        if (resp.ok) {
            const data = await resp.json();
            state.jobId = data.job_id;
        }
    } catch (e) {
        console.warn('Failed to create scratch job:', e);
    }

    updateGenerateBtn();
    _updateSidebarVisibility();

    // Render a prior cloud (centered at origin for LBDD scratch)
    _fetchAndRenderPriorCloudPreview();

    showToast('Scratch mode enabled — specify the number of heavy atoms to generate', 'info');
}

/**
 * Handle changes to the Number of Heavy Atoms input.
 * Dynamically updates the prior cloud preview.
 */
let _numHeavyAtomsDebounce = null;
function onNumHeavyAtomsChange() {
    const input = document.getElementById('num-heavy-atoms');
    const val = Number.parseInt(input?.value);
    if (!val || val < 1 || val > 200) return;
    state.numHeavyAtoms = val;

    // Debounce the prior cloud update to avoid excessive requests
    clearTimeout(_numHeavyAtomsDebounce);
    _numHeavyAtomsDebounce = setTimeout(() => {
        if (state.genMode === 'denovo' && state.jobId) {
            _fetchAndRenderPriorCloudPreview();
        }
    }, 250);

    updateGenerateBtn();
}

/**
 * Show the num-heavy-atoms field with optional reference count.
 */
function _showNumHeavyAtomsField(refCount, hintText) {
    const group = document.getElementById('num-heavy-atoms-group');
    // Only show the field visually when de novo mode is active
    if (group && state.genMode === 'denovo') group.classList.remove('hidden');
    const input = document.getElementById('num-heavy-atoms');
    if (input) {
        if (refCount != null) {
            input.value = refCount;
            state.numHeavyAtoms = refCount;
        }
    }
    const hint = document.getElementById('num-heavy-atoms-hint');
    if (hint && hintText) hint.textContent = hintText;
}

/**
 * Hide the num-heavy-atoms field.
 */
function _hideNumHeavyAtomsField() {
    const group = document.getElementById('num-heavy-atoms-group');
    if (group) group.classList.add('hidden');
    // The count is being discarded, so clear the box with it: left standing it
    // would read as the next ligand's / session's own value when the field is
    // revealed again.
    const input = document.getElementById('num-heavy-atoms');
    if (input) input.value = '';
    const hint = document.getElementById('num-heavy-atoms-hint');
    if (hint) hint.textContent = '';
    state.numHeavyAtoms = null;
}

// =========================================================================
// SMILES Input & Conformer Picker (LBDD)
// =========================================================================

async function submitSmiles() {
    const inp = document.getElementById('smiles-input');
    const smiles = inp?.value?.trim();
    if (!smiles) { showToast('Enter a SMILES string', 'error'); return; }

    const btn = document.getElementById('smiles-submit-btn');
    btn.disabled = true;
    btn.textContent = '…';
    setBadge('loading', 'Generating conformers…');

    try {
        const resp = await authFetch(`${API_BASE}/generate-conformers`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ smiles, max_confs: 10 }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();

        if (!data.conformers || data.conformers.length === 0) {
            showToast('No conformers could be generated', 'error');
            return;
        }

        // Store job_id from conformer generation
        state._conformerJobId = data.job_id;
        _recoveryLossFixed('conformers');

        // Show conformer picker
        _renderConformerGrid(data.conformers, data.job_id);
        setBadge('success', `${data.conformers.length} conformers`);
        showToast(`Generated ${data.conformers.length} conformers`, 'success');
    } catch (e) {
        console.error(e);
        showToast('Conformer generation failed: ' + e.message, 'error');
        setBadge('error', 'Failed');
    } finally {
        btn.disabled = false;
        btn.textContent = 'Generate 3D';
    }
}

function uploadSmilesFile(input) {
    const file = input.files[0];
    if (!file) return;
    file.text().then(raw => {
        const text = raw.trim();
        // Take first line, first column (space/tab separated)
        const firstSmiles = text.split('\n')[0].split(/\s/)[0].trim();
        if (firstSmiles) {
            document.getElementById('smiles-input').value = firstSmiles;
            document.getElementById('smiles-file-name').textContent = file.name;
        }
    });
}

function _renderConformerGrid(conformers, jobId) {
    const grid = document.getElementById('conformer-grid');
    const picker = document.getElementById('conformer-picker');
    grid.innerHTML = '';
    picker.classList.remove('hidden');

    // Hide the SMILES input and other upload options once conformers are shown
    document.getElementById('smiles-input-group')?.classList.add('hidden');
    document.getElementById('lbdd-guidance')?.classList.add('hidden');
    document.getElementById('ligand-upload-group')?.classList.add('hidden');
    document.getElementById('lbdd-scratch-group')?.classList.add('hidden');

    // Sort by energy (lowest first) — server already sorts, but ensure here.
    const sorted = conformers
        .map((c, i) => ({ ...c, _origIdx: i }))
        .sort((a, b) => (a.energy ?? Infinity) - (b.energy ?? Infinity));

    // Build a dropdown <select>
    const sel = document.createElement('select');
    sel.id = 'conformer-select';
    sel.className = 'conformer-select';
    sorted.forEach((conf, rank) => {
        const opt = document.createElement('option');
        opt.value = conf._origIdx;
        const eStr = conf.energy == null ? '—' : conf.energy.toFixed(2) + ' kcal/mol';
        opt.textContent = `Conformer #${rank + 1}  —  ${eStr}`;
        sel.appendChild(opt);
    });
    sel.onchange = () => _selectConformer(jobId, Number.parseInt(sel.value), conformers);
    grid.appendChild(sel);

    // Auto-select lowest-energy conformer (first in sorted list)
    if (sorted.length > 0) {
        _selectConformer(jobId, sorted[0]._origIdx, conformers);
    }
}

async function _selectConformer(jobId, confIdx, conformers) {
    // The conformer list lives only inside the server's job — /generate-conformers
    // computes it there and the session payload carries no `conformers` — so it
    // cannot survive the job being dropped and re-registered. state._conformerJobId
    // is the authority on whether it is still there: _repairRecoveredJob() clears it
    // on a recovery and _resetAppState() clears it on RESET, and either way this grid
    // is now showing conformers nothing on the server has. `jobId` is the id this
    // grid was built for and cannot be re-addressed (the recovered job has no
    // conformer list to re-address it to), which is why the check is here and not in
    // authFetch: without it the POST either 404'd with no recovery or, after one,
    // answered 400 "No conformers generated for this job."
    if (state._conformerJobId !== jobId) {
        showToast('The conformer list has expired — generate the conformers again '
            + 'from the SMILES.', 'error');
        return;
    }
    setBadge('loading', 'Loading conformer…');

    _beginRefChange();
    try {
        const resp = await authFetch(`${API_BASE}/select-conformer/${jobId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ conformer_idx: confIdx }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();

        // Now the SDF is saved as ligand for this job — update state as if uploaded
        // The reply has no properties. Another conformer of the same molecule keeps them
        // (and the user's filter ranges); a different molecule gets its own when this ends.
        const prev = state.ligandData;
        if (prev?.smiles_noH && prev.smiles_noH === data.smiles_noH) data.ref_properties = prev.ref_properties;
        state.jobId = data.job_id;
        state.ligandData = data;
        if (!data.ref_properties) populatePropertyFilterPanel(null);

        // Build atom index map for O(1) lookups by idx
        state.ligandData._atomByIdx = new Map();
        (data.atoms || []).forEach(a => state.ligandData._atomByIdx.set(a.idx, a));

        // Build heavy atom map
        state.heavyAtomMap = new Map();
        let heavyIdx = 0;
        (data.atoms || []).forEach(a => {
            if (a.atomicNum !== 1) {
                state.heavyAtomMap.set(a.idx, heavyIdx);
                heavyIdx++;
            }
        });

        // Update UI
        document.getElementById('ligand-placeholder')?.classList.add('hidden');
        document.getElementById('ligand-success')?.classList.remove('hidden');
        document.getElementById('ligand-filename').textContent = data.filename || 'conformer.sdf';

        const infoCard = document.getElementById('ligand-info');
        if (infoCard) {
            infoCard.classList.remove('hidden');
            document.getElementById('ligand-smiles').textContent = data.smiles_noH || data.smiles || '';
            document.getElementById('ligand-heavy-atoms').textContent = data.num_heavy_atoms || '';
            document.getElementById('ligand-total-atoms').textContent = data.num_atoms || '';
        }
        // A conformer comes from a typed SMILES, so it carries no SDF affinity
        // tag; this clears the row rather than leaving the old reference's value.
        _showRefAffinity(data.ref_affinity);
        _showRefLigandCard();

        document.getElementById('viewer-overlay')?.classList.add('hidden');
        if (data.sdf_data) renderLigand(data.sdf_data);

        setBadge('success', 'Conformer loaded');
        showToast(`Conformer #${confIdx + 1} selected`, 'success');

        // Populate num_heavy_atoms from conformer data (same as uploadLigand)
        state.numHeavyAtoms = data.num_heavy_atoms;
        _showNumHeavyAtomsField(data.num_heavy_atoms, 'from reference — editable');

        // Hide unselected upload options and guidance text (LBDD conformer path)
        document.getElementById('lbdd-guidance')?.classList.add('hidden');
        document.getElementById('ligand-upload-group')?.classList.add('hidden');
        document.getElementById('lbdd-scratch-group')?.classList.add('hidden');

        updateGenerateBtn();
        _updateSidebarVisibility();

        // Trigger prior cloud for the current mode (de novo is default)
        const isLBDD = state.workflowType === 'lbdd';
        const hasInputs = isLBDD
            ? (state.ligandData && state.jobId)
            : (state.proteinData && state.ligandData && state.jobId);
        if (hasInputs) {
            if (state.genMode === 'substructure_inpainting') {
                _updateSubstructurePriorCloud();
            } else {
                _fetchAndRenderPriorCloudPreview();
            }
        }
    } catch (e) {
        console.error(e);
        showToast('Failed to select conformer', 'error');
        setBadge('error', 'Failed');
    } finally {
        _endRefChange();
    }
}

// =========================================================================
// 3D Rendering
// =========================================================================

function renderProtein(pdbData, format) {
    // Remove previous protein model if re-uploading
    if (state.proteinModel !== null) {
        state.viewer.removeModel(state.proteinModel);
        state.proteinModel = null;
    }
    // Reset full-atom / binding-site toggles
    state.proteinFullAtom = false;
    state.bindingSiteVisible = false;
    const fullAtomBtn = document.getElementById('btn-full-atom');
    if (fullAtomBtn) fullAtomBtn.classList.remove('active');
    const bindingSiteBtn = document.getElementById('btn-binding-site');
    if (bindingSiteBtn) bindingSiteBtn.classList.remove('active');

    const fmt = (format === '.cif' || format === '.mmcif') ? 'cif' : 'pdb';
    state.proteinModel = state.viewer.addModel(pdbData, fmt);
    state._cachedBindingSiteSerials = null;
    applyProteinStyle();
    registerProteinHover();
    if (!state._restoringSession) state.viewer.zoomTo();
    state.viewer.render();
}

/**
 * Return the best available ligand model for binding-site/interaction
 * calculations — prefers the reference ligand, falls back to the
 * currently selected generated ligand.
 */
function _getActiveLigandModel() {
    return state.ligandModel || state.generatedModel;
}

function applyProteinStyle() {
    // No protein model yet (e.g. a hover/clear event firing during or right
    // after upload): nothing to style.
    if (!state.proteinModel) return;
    // Base cartoon — use bolder style in protein-only view
    const isProteinView = state.viewMode === 'protein';
    state.viewer.setStyle(
        { model: state.proteinModel },
        {
            cartoon: {
                color: 'spectrum',
                opacity: isProteinView ? 1 : 0.85,
                thickness: isProteinView ? 0.3 : 0.2,
            }
        }
    );

    // Full atom overlay: sticks on the entire protein
    if (state.proteinFullAtom) {
        state.viewer.addStyle(
            { model: state.proteinModel },
            {
                stick: { radius: 0.1, colorscheme: 'Jmol' },
            }
        );
    }

    // Binding site overlay: sticks on whole residues within 3.5Å of ligand
    if (state.bindingSiteVisible && _getActiveLigandModel()) {
        const bsSerials = _getBindingSiteSerials(3.5);
        if (bsSerials.length > 0) {
            state.viewer.addStyle(
                { model: state.proteinModel, serial: bsSerials },
                { stick: { radius: 0.15, colorscheme: 'Jmol' } }
            );
        }
    }
}

/**
 * Compute atom serial numbers of protein residues within `cutoff` Å of the
 * ligand. Selects whole residues (if any atom of a residue is within cutoff,
 * all atoms of that residue are included).
 */
function _getBindingSiteSerials(cutoff) {
    // Return cached result if available
    if (state._cachedBindingSiteSerials) return state._cachedBindingSiteSerials;

    const activeLigand = _getActiveLigandModel();
    if (!state.proteinModel || !activeLigand) return [];
    const ligAtoms = activeLigand.selectedAtoms({});
    const protAtoms = state.proteinModel.selectedAtoms({});
    if (!ligAtoms.length || !protAtoms.length) return [];
    const cutoffSq = cutoff * cutoff;

    // Find residues with at least one atom within cutoff of any ligand atom
    const nearbyResKeys = new Set();
    for (const pAtom of protAtoms) {
        for (const lAtom of ligAtoms) {
            const dx = pAtom.x - lAtom.x;
            const dy = pAtom.y - lAtom.y;
            const dz = pAtom.z - lAtom.z;
            if (dx * dx + dy * dy + dz * dz < cutoffSq) {
                nearbyResKeys.add(`${pAtom.chain}_${pAtom.resi}`);
                break;
            }
        }
    }

    // Collect all atom serial numbers from those residues
    const serials = [];
    for (const pAtom of protAtoms) {
        if (nearbyResKeys.has(`${pAtom.chain}_${pAtom.resi}`)) {
            serials.push(pAtom.serial);
        }
    }
    state._cachedBindingSiteSerials = serials;
    return serials;
}

function renderLigand(sdfData) {
    // Remove previous ligand model if re-uploading
    if (state.ligandModel !== null) {
        state.viewer.removeModel(state.ligandModel);
        state.ligandModel = null;
    }
    state.ligandModel = state.viewer.addModel(sdfData, 'sdf');
    state._cachedBindingSiteSerials = null;

    // 1. Apply visual style
    applyLigandStyleBase();

    // 2. Register atom picking for this model (it survives restyling)
    registerLigandPicking();

    if (!state._restoringSession) state.viewer.zoomTo({ model: state.ligandModel }, 300);
    state.viewer.render();
    addAtomLabels();
}

/** Base ligand style (sticks + spheres, Jmol colors) */
function applyLigandStyleBase() {
    state.viewer.setStyle(
        { model: state.ligandModel },
        {
            stick: { radius: 0.15, colorscheme: 'Jmol' },
            sphere: { radius: 0.3, colorscheme: 'Jmol' },
        }
    );
}

// Modes that support shift+click atom selection
const _ATOM_SELECT_MODES = new Set([
    'substructure_inpainting',
    'scaffold_hopping',
    'scaffold_elaboration',
    'linker_inpainting',
    'core_growing',
]);

/** Register shift+click atom picking on the reference ligand model (once per model). */
function registerLigandPicking() {
    if (!state.ligandModel) return;

    state.viewer.setClickable(
        { model: state.ligandModel },
        true,
        function (atom, viewer, event) {
            if (!state.ligandData) return;
            // Allow atom selection in all conditional modes
            if (!_ATOM_SELECT_MODES.has(state.genMode)) return;
            // Require Shift+click for atom selection
            if (!event?.shiftKey) return;
            // Only allow selecting heavy atoms (skip H)
            if (atom.elem === 'H') return;
            const idx = findLigandAtomIdx(atom);
            if (idx !== null) {
                // Double-check it's not H
                const atomInfo = state.ligandData._atomByIdx.get(idx);
                if (atomInfo?.atomicNum === 1) return;
                toggleAtom(idx);
            }
        }
    );
}

// ── RAF-batched render for hover — prevents multiple render() calls per frame ──
let _hoverRafId = null;
function _scheduleHoverRender() {
    if (_hoverRafId) return;
    _hoverRafId = requestAnimationFrame(() => {
        _hoverRafId = null;
        if (state.viewer) state.viewer.render();
    });
}

function _setHoverHighlight(resi, chain) {
    // Re-apply base protein styles (fast with binding-site caching)
    applyProteinStyle();
    // Add hover overlay on top (addStyle doesn't clear existing)
    const sel = { model: state.proteinModel, resi: resi, chain: chain };
    // Semi-transparent lavender cartoon highlight (visible but subtle)
    state.viewer.addStyle(sel, {
        cartoon: { color: COLORS.hoverResidue, opacity: 0.35 },
    });
    // Show full atom sticks with proper atom-type colors (Jmol scheme)
    state.viewer.addStyle(sel, {
        stick: { colorscheme: 'Jmol', radius: 0.15 },
    });
    _scheduleHoverRender();
}

function _clearHoverHighlight() {
    state._hoveredResidue = null;
    applyProteinStyle();  // resets to base styles (fast with cache)
    _scheduleHoverRender();
}

/** Register the residue hover card/highlight on the protein model (once per model). */
function registerProteinHover() {
    if (!state.proteinModel) return;
    const card = document.getElementById('residue-hover-card');
    if (!card) return;
    state.viewer.setHoverable(
        { model: state.proteinModel },
        true,
        function (atom) {
            if (!atom) return;
            // Ignore stale hover callbacks fired after mouse left viewer
            if (!state._mouseInViewer) return;
            // Update structured card content
            const nameEl = document.getElementById('residue-hover-name');
            const chainEl = document.getElementById('residue-hover-chain');
            if (nameEl) nameEl.textContent = atom.resn + ' ' + atom.resi;
            if (chainEl) chainEl.textContent = 'Chain ' + atom.chain;
            card.style.display = 'flex';

            // Skip re-render if same residue is already highlighted
            if (
                state._hoveredResidue &&
                state._hoveredResidue.resi === atom.resi &&
                state._hoveredResidue.chain === atom.chain
            ) return;

            // Highlight new residue
            state._hoveredResidue = { resi: atom.resi, chain: atom.chain };
            _setHoverHighlight(atom.resi, atom.chain);
        },
        function () {
            card.style.display = 'none';
            if (!state._hoveredResidue) return;
            _clearHoverHighlight();
        }
    );
}

// ── Dual-sphere selection tuning ──
const SELECTION_SPHERE = {
    inner: { radius: 0.36, opacity: 0.3 },
    outer: { radius: 0.48, opacity: 0.55, wireframe: true, linewidth: 1.5 },
};

function _addDualSphere(viewer, pos, color) {
    const inner = viewer.addSphere({
        center: pos,
        radius: SELECTION_SPHERE.inner.radius,
        color: color,
        opacity: SELECTION_SPHERE.inner.opacity,
        selectionMarker: true,  // opts the sphere in to the Mol* selection-marker path
    });
    const outer = viewer.addSphere({
        center: pos,
        radius: SELECTION_SPHERE.outer.radius,
        color: color,
        opacity: SELECTION_SPHERE.outer.opacity,
        wireframe: SELECTION_SPHERE.outer.wireframe,
        linewidth: SELECTION_SPHERE.outer.linewidth,
        selectionMarker: true,
    });
    return { inner, outer };
}

function _removeDualSphere(viewer, handle) {
    if (!handle) return;
    if (handle.inner) viewer.removeShape(handle.inner);
    if (handle.outer) viewer.removeShape(handle.outer);
}

function addAtomLabels() {
    state.atomLabels.forEach(l => state.viewer.removeLabel(l));
    state.atomLabels = [];

    // Remove old selection blobs
    state.selectionSpheres.forEach(s => state.viewer.removeShape(s));
    state.selectionSpheres = [];
    state.selectionSphereMap.clear();

    if (!state.ligandData) return;
    // Don't add labels/spheres when the ref ligand is hidden
    if (!state.refLigandVisible) return;

    state.ligandData.atoms.forEach((atom) => {
        if (atom.atomicNum === 1) return; // skip H

        // Plain label – no color changes for selected atoms
        const label = state.viewer.addLabel(
            `${atom.symbol}${atom.idx}`,
            {
                position: { x: atom.x, y: atom.y, z: atom.z },
                fontSize: 13,
                fontColor: COLORS.labelDefault,
                backgroundColor: 'transparent',
                backgroundOpacity: 0,
                showBackground: false,
                alignment: 'center',
            }
        );
        state.atomLabels.push(label);

        // Dual-sphere glow around selected atoms
        if (state.fixedAtoms.has(atom.idx)) {
            const pos = { x: atom.x, y: atom.y, z: atom.z };
            const pair = _addDualSphere(state.viewer, pos, COLORS.fixed);
            state.selectionSpheres.push(pair.inner, pair.outer);
            state.selectionSphereMap.set(atom.idx, pair);
        }
    });
    state.viewer.render();
}

/**
 * Update the visual highlight of fixed vs. unfixed atoms.
 */
function updateAtomHighlights() {
    if (!state.ligandModel || !state.ligandData) return;

    // 1. Reset base style (Jmol colors for all atoms – no color changes)
    applyLigandStyleBase();


    state.viewer.render();

    // 3. Redraw labels + selection blobs
    addAtomLabels();
}

function findLigandAtomIdx(clickedAtom) {
    if (!state.ligandData) return null;

    // The picked atom object already carries `index` and coordinates.
    // Match by 3D proximity to our server-side atom list (robust to any
    // index mismatch between the viewer's serial and RDKit's idx).
    let bestIdx = null;
    let bestDist = Infinity;

    state.ligandData.atoms.forEach((a) => {
        const dx = a.x - clickedAtom.x;
        const dy = a.y - clickedAtom.y;
        const dz = a.z - clickedAtom.z;
        const dist = dx * dx + dy * dy + dz * dz; // squared is fine for comparison
        if (dist < bestDist && dist < 0.25) {      // 0.5 Å threshold → 0.25 squared
            bestDist = dist;
            bestIdx = a.idx;
        }
    });

    return bestIdx;
}

// =========================================================================
// Generation Mode
// =========================================================================

const MODE_LABELS = {
    denovo: 'De Novo',
    substructure_inpainting: 'Substructure Inpainting',
    scaffold_hopping: 'Scaffold Hopping',
    scaffold_elaboration: 'Scaffold Elaboration',
    linker_inpainting: 'Linker Inpainting',
    core_growing: 'Core Growing',
    fragment_growing: 'Fragment Growing',
};

function onModeChange(mode) { // NOSONAR
    state.genMode = mode;

    // Show/hide number of heavy atoms field (only for de novo)
    const numHAGroup = document.getElementById('num-heavy-atoms-group');
    if (numHAGroup) {
        if (mode === 'denovo') {
            numHAGroup.classList.remove('hidden');
            // Pre-populate from reference ligand if available
            if (state.ligandData?.num_heavy_atoms && !state.numHeavyAtoms) {
                const input = document.getElementById('num-heavy-atoms');
                if (input) input.value = state.ligandData.num_heavy_atoms;
                state.numHeavyAtoms = state.ligandData.num_heavy_atoms;
            }
        } else {
            numHAGroup.classList.add('hidden');
        }
    }

    // Show/hide atom selection for all conditional modes that support shift+click
    const atomSection = document.getElementById('atom-selection-section');
    atomSection.classList.toggle('hidden', !_ATOM_SELECT_MODES.has(mode));

    // Show/hide fragment growing sub-options
    const fragOpts = document.getElementById('fragment-growing-opts');
    if (mode === 'fragment_growing') {
        fragOpts.classList.remove('hidden');
    } else {
        fragOpts.classList.add('hidden');
    }

    // Show/hide core growing sub-options
    const coreOpts = document.getElementById('core-growing-opts');
    if (coreOpts) {
        if (mode === 'core_growing') {
            coreOpts.classList.remove('hidden');
            _fetchRingSystemCount();
        } else {
            coreOpts.classList.add('hidden');
        }
    }

    // Show/hide anisotropic prior checkbox (applicable for conditional modes)
    const anisoModes = ['scaffold_hopping', 'scaffold_elaboration', 'linker_inpainting', 'core_growing', 'fragment_growing'];
    const anisoOpt = document.getElementById('anisotropic-prior-opt');
    if (anisoOpt) {
        if (anisoModes.includes(mode)) {
            anisoOpt.classList.remove('hidden');
        } else {
            anisoOpt.classList.add('hidden');
            // Reset when switching to non-applicable mode
            const cb = document.getElementById('anisotropic-prior-cb');
            if (cb) cb.checked = false;
            state.anisotropicPrior = false;
        }
    }

    // Show/hide ref-ligand CoM prior checkbox (applicable for scaffold_hopping, scaffold_elaboration, linker_inpainting, core_growing)
    const refComModes = ['scaffold_hopping', 'scaffold_elaboration', 'linker_inpainting', 'core_growing'];
    const refComOpt = document.getElementById('ref-ligand-com-prior-opt');
    if (refComOpt) {
        if (refComModes.includes(mode)) {
            refComOpt.classList.remove('hidden');
        } else {
            refComOpt.classList.add('hidden');
            const rcCb = document.getElementById('ref-ligand-com-prior-cb');
            if (rcCb) rcCb.checked = false;
            state.refLigandComPrior = false;
        }
    }

    // Clear manual atom selection when switching modes
    state.fixedAtoms.clear();
    updateSelectionUI();
    // Remove stale selection spheres (fixedAtoms is empty → removes all)
    _rebuildAllSpheres();

    // Clear previous auto-highlight spheres
    clearAutoHighlight();

    // Auto-highlight atoms for inpainting modes
    const autoModes = ['scaffold_hopping', 'scaffold_elaboration', 'linker_inpainting', 'core_growing', 'fragment_growing'];
    if (autoModes.includes(mode) && state.ligandData && state.jobId) {
        fetchAndHighlightInpaintingMask(mode);
    } else {
        // Rebuild spheres for substructure mode (or clear for denovo)
        _rebuildAllSpheres();
    }

    // Auto-select filter substructure for non-denovo modes
    const filterSubCb = document.getElementById('filter-cond-substructure');
    if (filterSubCb) {
        filterSubCb.checked = (mode !== 'denovo');
    }

    // A session restore applies its saved mode through here, but the cloud is
    // its own business: it has a saved centre and cloud that the lines below
    // would throw away, and a saved atom selection (cleared above, put back by
    // the restore) that the preview request depends on. The restore renders the
    // saved cloud, or fetches the preview once the selection is back, itself —
    // see "Re-render prior cloud" in restoreSession().
    if (state._restoringSession) return;

    // Prior cloud preview: show for all conditional modes, clear for denovo.
    // Also update if anisotropic prior is active (to show directional cloud shape).
    // Clear any user-placed center when switching modes so the new mode
    // starts with the default (pocket COM) position.
    state._priorPlacedCenter = null;
    _updatePriorCoordsDisplay(null);
    const resetBtn = document.getElementById('reset-prior-pos-btn');
    if (resetBtn) resetBtn.classList.add('hidden');

    if (mode !== 'denovo' && mode !== 'substructure_inpainting' && state.ligandData && state.jobId) {
        _fetchAndRenderPriorCloudPreview();
    } else if (mode === 'substructure_inpainting') {
        // Prior cloud will appear dynamically once atoms are selected
        clearPriorCloud();
    } else if (mode === 'denovo' && state.jobId && (state.ligandData || state.pocketOnlyMode || state.lbddScratchMode)) {
        // Show prior cloud at pocket COM for de novo mode (including pocket-only / scratch)
        _fetchAndRenderPriorCloudPreview();
    } else {
        _exitPriorPlacement();
        clearPriorCloud();
    }
}

/**
 * Handle anisotropic prior checkbox toggle.
 * Updates the prior cloud preview to show directional/shape-based cloud
 * instead of spherical when checked.
 */
function onAnisotropicPriorChange(checked) {
    state.anisotropicPrior = checked;

    // Re-fetch and render prior cloud preview with new anisotropic setting
    if (state.genMode !== 'denovo' && state.ligandData && state.jobId) {
        _fetchAndRenderPriorCloudPreview();
    }
}

/**
 * Handle ref-ligand CoM prior checkbox toggle.
 * Shifts the prior cloud center to the variable fragment CoM of the
 * reference ligand for applicable conditional modes.
 */
function onRefLigandComPriorChange(checked) {
    state.refLigandComPrior = checked;

    // Re-fetch and render prior cloud preview with new ref_ligand_com_prior setting
    if (state.genMode !== 'denovo' && state.ligandData && state.jobId) {
        _fetchAndRenderPriorCloudPreview();
    }
}

// =========================================================================
// Atom Selection
// =========================================================================

function toggleAtom(idx) {
    const wasSelected = state.fixedAtoms.has(idx);
    if (wasSelected) {
        state.fixedAtoms.delete(idx);
    } else {
        state.fixedAtoms.add(idx);
    }
    updateSelectionUI();
    // Fast path: only add/remove the single sphere — no style/clickable reset
    _updateSingleSphere(idx, !wasSelected);

    // For conditional modes with auto-highlight, also update the auto highlight
    // spheres to reflect the user's manual override
    if (state.genMode !== 'substructure_inpainting' && _ATOM_SELECT_MODES.has(state.genMode)) {
        _syncAutoHighlightWithSelection();
    }

    // Update prior cloud to reflect the selected fragment.
    // Only substructure_inpainting auto-shifts the prior to selected atoms' COM.
    // Other conditional modes use the standard prior cloud positioning
    // (controlled by anisotropic prior / ref ligand COM prior checkboxes).
    if (state.genMode === 'substructure_inpainting') {
        _debouncedSubstructurePriorCloud();
    } else if (_ATOM_SELECT_MODES.has(state.genMode)) {
        // For scaffold/linker/core modes: re-fetch the cloud preview
        // The server computes the correct grow_size from the molecule's mask
        // which may change based on the editing context
        _debouncedCloudPreview();
    }
}

/**
 * Update the prior cloud for substructure_inpainting mode.
 * Centers the cloud at the COM of the selected (to-be-replaced) atoms
 * so the user can see where new atoms will be generated.
 * If no atoms are selected, clears the prior cloud.
 */
function _updateSubstructurePriorCloud() {
    if (state.fixedAtoms.size === 0) {
        clearPriorCloud();
        return;
    }
    // Compute COM of selected (to-be-replaced) atoms
    let sx = 0, sy = 0, sz = 0, n = 0;
    state.fixedAtoms.forEach(idx => {
        const atom = state.ligandData?._atomByIdx?.get(idx);
        if (atom && atom.atomicNum !== 1) {
            sx += atom.x; sy += atom.y; sz += atom.z;
            n++;
        }
    });
    if (n === 0) {
        clearPriorCloud();
        return;
    }
    // Set the placed center to the selected fragment COM
    state._priorPlacedCenter = { x: sx / n, y: sy / n, z: sz / n };
    // Deliberately NOT _recoveryLossFixed('priorCenter'). The loss record is
    // permanent for the session; a placed centre is not. onModeChange(),
    // clearPriorCloud() and resetPriorPosition() all null
    // state._priorPlacedCenter unconditionally, so deleting the record here left
    // nothing to refuse afterwards: lose the .xyz, switch to substructure
    // inpainting, click an atom (this path), switch back to fragment growing,
    // and Generate went out with neither a centre nor the file. A click in this
    // mode never becomes prior_center_coords either — that is written only in
    // the fragment-growing branch. _LOSS_BLOCKS.priorCenter asks per request
    // instead, which lets a run with a live centre through without forgetting.
    _fetchAndRenderPriorCloudPreview();
}

/** Add or remove a single selection sphere without touching styles/clickable. */
function _updateSingleSphere(idx, selected) {
    const atom = state.ligandData?._atomByIdx?.get(idx);
    if (!atom || atom.atomicNum === 1) return;

    if (selected) {
        const pos = { x: atom.x, y: atom.y, z: atom.z };
        const pair = _addDualSphere(state.viewer, pos, COLORS.fixed);
        state.selectionSphereMap.set(idx, pair);
        state.selectionSpheres.push(pair.inner, pair.outer);
    } else {
        const pair = state.selectionSphereMap.get(idx);
        if (pair) {
            _removeDualSphere(state.viewer, pair);
            state.selectionSphereMap.delete(idx);
            for (const s of [pair.inner, pair.outer]) {
                const i = state.selectionSpheres.indexOf(s);
                if (i >= 0) state.selectionSpheres.splice(i, 1);
            }
        }
    }
    state.viewer.render();
}

// ── Lasso Tool ──────────────────────────────────────────────────────────────

let _lassoListenersAttached = false;

const _lassoState = {
    active: false,
    pending: false,
    startX: 0, startY: 0,
    points: [],
    canvas: null,
    ctx: null,
};

/** Convert a mouse event to coords local to #viewer3d container (immune to e.target changes). */
function _containerXY(e) {
    const rect = document.getElementById('viewer3d').getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
}

/** Convert 3D model position to coords local to #viewer3d container. */
function _modelToContainerXY(atom) {
    const p = state.viewer.modelToScreen({ x: atom.x, y: atom.y, z: atom.z });
    if (!p) return null;
    const rect = document.getElementById('viewer3d').getBoundingClientRect();
    const docEl = document.documentElement;
    return {
        x: p.x - (rect.left + window.scrollX - docEl.clientLeft),
        y: p.y - (rect.top + window.scrollY - docEl.clientTop)
    };
}

function _pointInPolygon(px, py, polygon) {
    let inside = false;
    for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
        const xi = polygon[i].x, yi = polygon[i].y;
        const xj = polygon[j].x, yj = polygon[j].y;
        if (((yi > py) !== (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi)) {
            inside = !inside;
        }
    }
    return inside;
}

function _ensureLassoCanvas() {
    if (_lassoState.canvas) return;
    const container = document.getElementById('viewer3d');
    if (!container) return;
    const c = document.createElement('canvas');
    c.className = 'lasso-canvas';
    c.width = container.clientWidth;
    c.height = container.clientHeight;
    container.appendChild(c);
    _lassoState.canvas = c;
    _lassoState.ctx = c.getContext('2d');
}

function _removeLassoCanvas() {
    if (_lassoState.canvas) {
        _lassoState.canvas.remove();
        _lassoState.canvas = null;
        _lassoState.ctx = null;
    }
    const container = document.getElementById('viewer3d');
    if (container) container.classList.remove('lasso-active');
}

function _drawLasso() {
    const { ctx, canvas, points } = _lassoState;
    if (!ctx || points.length < 2) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Fill
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
    ctx.closePath();
    ctx.fillStyle = LASSO.fill;
    ctx.fill();

    // Stroke
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
    ctx.strokeStyle = LASSO.stroke;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Closing dashed line
    const last = points.at(-1);
    ctx.beginPath();
    ctx.setLineDash([4, 4]);
    ctx.moveTo(last.x, last.y);
    ctx.lineTo(points[0].x, points[0].y);
    ctx.strokeStyle = LASSO.stroke;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.setLineDash([]);
}

function _completeLasso() {
    const { points } = _lassoState;
    _lassoState.active = false;
    _lassoState.pending = false;
    _removeLassoCanvas();

    if (points.length < 3) return;

    const viewer = state.viewer;
    if (!viewer || !state.ligandData) return;

    let changed = false;
    state.ligandData.atoms.forEach(atom => {
        if (atom.atomicNum === 1) return;
        if (state.fixedAtoms.has(atom.idx)) return;
        const screen = _modelToContainerXY(atom);
        if (!screen) return;
        if (_pointInPolygon(screen.x, screen.y, points)) {
            state.fixedAtoms.add(atom.idx);
            changed = true;
        }
    });

    if (changed) {
        _rebuildAllSpheres();
        updateSelectionUI();
        if (state.genMode !== 'substructure_inpainting' && _ATOM_SELECT_MODES.has(state.genMode)) {
            _syncAutoHighlightWithSelection();
        }
        if (state.genMode === 'substructure_inpainting') {
            _updateSubstructurePriorCloud();
        } else if (_ATOM_SELECT_MODES.has(state.genMode)) {
            _debouncedCloudPreview();
        }
        viewer.render();
    }
}

function _cancelLasso() {
    _lassoState.active = false;
    _lassoState.pending = false;
    _lassoState.points = [];
    _removeLassoCanvas();
}

/** Find nearest heavy atom to screen coords and toggle it (manual shift+click). */
function _handleShiftClick(screenX, screenY) {
    if (!state.viewer || !state.ligandData) return;
    const CLICK_RADIUS = 20;
    let bestIdx = null;
    let bestDist = CLICK_RADIUS;
    state.ligandData.atoms.forEach(atom => {
        if (atom.atomicNum === 1) return;
        const screen = _modelToContainerXY(atom);
        if (!screen) return;
        const dist = Math.hypot(screen.x - screenX, screen.y - screenY);
        if (dist < bestDist) {
            bestDist = dist;
            bestIdx = atom.idx;
        }
    });
    if (bestIdx !== null) {
        toggleAtom(bestIdx);
    }
}

function _attachLassoListeners() {
    if (_lassoListenersAttached) return;
    _lassoListenersAttached = true;
    const container = document.getElementById('viewer3d');
    if (!container) return;

    const DRAG_THRESHOLD = 5;
    const MIN_POINT_DIST = 3;

    container.addEventListener('mousedown', function (e) {
        if (!e.shiftKey) return;
        if (state.priorCloudPlacing) return;
        if (!_ATOM_SELECT_MODES.has(state.genMode)) return;
        if (e.button !== 0) return;

        const pos = _containerXY(e);
        _lassoState.startX = pos.x;
        _lassoState.startY = pos.y;
        _lassoState.points = [];
        _lassoState.active = false;
        _lassoState.pending = true;

        // Block Mol* from starting its own Shift+drag
        e.preventDefault();
        e.stopPropagation();
    }, true);

    container.addEventListener('mousemove', function (e) {
        if (!e.shiftKey) {
            if (_lassoState.active || _lassoState.pending) _cancelLasso();
            return;
        }
        if (state.priorCloudPlacing) return;
        if (!_lassoState.pending && !_lassoState.active) return;

        const pos = _containerXY(e);

        if (!_lassoState.active && _lassoState.pending && (e.buttons & 1)) {
            const dx = pos.x - _lassoState.startX;
            const dy = pos.y - _lassoState.startY;
            if (Math.hypot(dx, dy) >= DRAG_THRESHOLD) {
                _lassoState.active = true;
                _lassoState.points = [{ x: _lassoState.startX, y: _lassoState.startY }];
                _ensureLassoCanvas();
                container.classList.add('lasso-active');
            }
        }

        if (_lassoState.active) {
            const last = _lassoState.points.at(-1);
            const dx = pos.x - last.x;
            const dy = pos.y - last.y;
            if (Math.hypot(dx, dy) >= MIN_POINT_DIST) {
                _lassoState.points.push({ x: pos.x, y: pos.y });
                _drawLasso();
            }
        }

        e.preventDefault();
        e.stopPropagation();
    }, true);

    container.addEventListener('mouseup', function (e) {
        if (_lassoState.active) {
            _completeLasso();
            e.preventDefault();
            e.stopPropagation();
        } else if (_lassoState.pending) {
            // Didn't cross drag threshold → treat as shift+click
            _lassoState.pending = false;
            const pos = _containerXY(e);
            _handleShiftClick(pos.x, pos.y);
            e.preventDefault();
            e.stopPropagation();
        }
    }, true);

    document.addEventListener('keydown', function (e) {
        if (e.key === 'Escape' && _lassoState.active) _cancelLasso();
    });


    container.addEventListener('click', function (e) {
        if (!e.shiftKey) return;
        if (state.priorCloudPlacing) return;
        if (!_ATOM_SELECT_MODES.has(state.genMode)) return;
        e.stopPropagation();
    }, true);

    window.addEventListener('blur', _cancelLasso);
    window.addEventListener('resize', _cancelLasso);
}

function clearSelection() {
    state.fixedAtoms.clear();
    updateSelectionUI();
    _rebuildAllSpheres();
    if (state.genMode === 'substructure_inpainting') {
        _debouncedSubstructurePriorCloud();
    }
}

function selectAllAtoms() {
    if (!state.ligandData) return;
    state.fixedAtoms.clear();
    state.ligandData.atoms.forEach(a => {
        if (a.atomicNum !== 1) state.fixedAtoms.add(a.idx);
    });
    updateSelectionUI();
    _rebuildAllSpheres();
    if (state.genMode === 'substructure_inpainting') {
        _debouncedSubstructurePriorCloud();
    }
}

function selectHeavyAtoms() {
    selectAllAtoms();
}

/** Rebuild all selection spheres (batch operation). No style/clickable reset. */
function _rebuildAllSpheres() {
    // Remove existing selection spheres
    state.selectionSpheres.forEach(s => state.viewer.removeShape(s));
    state.selectionSpheres = [];
    state.selectionSphereMap.clear();

    // Don't add spheres when the ref ligand is hidden
    if (!state.refLigandVisible) return;

    if (state.ligandData) {
        state.ligandData.atoms.forEach(atom => {
            if (atom.atomicNum === 1) return;
            if (state.fixedAtoms.has(atom.idx)) {
                const pos = { x: atom.x, y: atom.y, z: atom.z };
                const pair = _addDualSphere(state.viewer, pos, COLORS.fixed);
                state.selectionSpheres.push(pair.inner, pair.outer);
                state.selectionSphereMap.set(atom.idx, pair);
            }
        });
    }
    state.viewer.render();
}

function updateSelectionUI() {
    const container = document.getElementById('selected-atoms-list');

    if (state.fixedAtoms.size === 0) {
        container.innerHTML = '<span class="muted-text">No atoms marked for replacement</span>';
        // Only hide legend if no auto-highlight is showing either
        if (state.genMode === 'substructure_inpainting') {
            _hideInpaintingLegend();
        }
        return;
    }

    const sorted = Array.from(state.fixedAtoms).sort((a, b) => a - b);
    const chips = sorted.map(idx => {
        const atom = state.ligandData?._atomByIdx?.get(idx);
        const label = atom ? `${atom.symbol}${idx}` : `#${idx}`;
        return `<span class="atom-chip" onclick="toggleAtom(${idx})" title="Click to deselect">
            ${label} <span class="chip-x">✕</span>
        </span>`;
    }).join('');

    container.innerHTML = chips;

    // Show legend for all modes that support atom selection
    if (_ATOM_SELECT_MODES.has(state.genMode)) {
        const nSelected = state.fixedAtoms.size;
        const totalHeavy = state.ligandData?.num_heavy_atoms || 0;
        const fixedModes = ['core_growing', 'fragment_growing'];
        const isFixedMode = fixedModes.includes(state.genMode);
        _showInpaintingLegend(state.genMode, totalHeavy - nSelected, nSelected, isFixedMode);
    }
}

// =========================================================================
// View Controls
// =========================================================================

function setViewMode(mode) { // NOSONAR
    state.viewMode = mode;
    const hoverCard = document.getElementById('residue-hover-card');
    if (hoverCard) hoverCard.style.display = 'none';
    state._hoveredResidue = null;
    // Only toggle active class on view-mode buttons, not all toolbar buttons
    document.querySelectorAll('#view-complex, #view-protein, #view-ligand').forEach(
        b => b.classList.remove('active')
    );
    document.getElementById(`view-${mode}`).classList.add('active');

    if (mode === 'complex') {
        if (state.proteinModel) applyProteinStyle();
        if (state.ligandModel) {
            if (state.generatedModel !== null && state.refLigandVisible) {
                // Keep reference ligand dimmed when a generated ligand is showing
                state.viewer.setStyle(
                    { model: state.ligandModel },
                    {
                        stick: { radius: 0.1, colorscheme: 'Jmol', opacity: 0.3 },
                        sphere: { radius: 0.15, colorscheme: 'Jmol', opacity: 0.3 },
                    }
                );
                addAtomLabels();
            } else if (state.refLigandVisible) {
                updateAtomHighlights();
            } else {
                state.viewer.setStyle({ model: state.ligandModel }, {});
            }
        }
        // Re-show generated ligand if it exists
        if (state.generatedModel !== null) {
            state.viewer.setStyle(
                { model: state.generatedModel },
                {
                    stick: { radius: 0.18, colorscheme: 'Jmol' },
                    sphere: { radius: 0.35, colorscheme: 'Jmol' },
                }
            );
        }
        // Restore auto-highlight spheres if needed (e.g. after returning from protein view)
        _restoreAutoHighlight();
        state.viewer.zoomTo();
    } else if (mode === 'protein') {
        if (state.proteinModel) {
            state.viewer.setStyle({ model: state.proteinModel },
                { cartoon: { color: 'spectrum', opacity: 1, thickness: 0.3 } });
            // Respect full-atom toggle in protein-only view
            if (state.proteinFullAtom) {
                state.viewer.addStyle(
                    { model: state.proteinModel },
                    { stick: { radius: 0.1, colorscheme: 'Jmol' } }
                );
            }
            // Respect binding-site toggle (ligand model data still exists even if hidden)
            if (state.bindingSiteVisible && state.ligandModel) {
                const bsSerials = _getBindingSiteSerials(3.5);
                if (bsSerials.length > 0) {
                    state.viewer.addStyle(
                        { model: state.proteinModel, serial: bsSerials },
                        { stick: { radius: 0.15, colorscheme: 'Jmol' } }
                    );
                }
            }
        }
        if (state.ligandModel) state.viewer.setStyle({ model: state.ligandModel }, {});
        // Hide generated ligand in protein-only view
        if (state.generatedModel !== null) {
            state.viewer.setStyle({ model: state.generatedModel }, {});
        }
        // Remove atom labels & selection spheres (they're independent of the model)
        state.atomLabels.forEach(l => state.viewer.removeLabel(l));
        state.atomLabels = [];
        state.selectionSpheres.forEach(s => state.viewer.removeShape(s));
        state.selectionSpheres = [];
        state.selectionSphereMap.clear();
        // Also hide auto-highlight spheres
        state.autoHighlightSpheres.forEach(s => {
            try { state.viewer.removeShape(s); } catch (e) { console.debug('Shape already removed:', e.message); }
        });
        state.autoHighlightSpheres = [];
        _hideInpaintingLegend();
        if (state.proteinModel) state.viewer.zoomTo({ model: state.proteinModel });
    } else if (mode === 'ligand') {
        if (state.proteinModel) state.viewer.setStyle({ model: state.proteinModel }, {});
        if (state.ligandModel) {
            if (state.generatedModel !== null && state.refLigandVisible) {
                // Keep reference ligand dimmed when a generated ligand is showing
                state.viewer.setStyle(
                    { model: state.ligandModel },
                    {
                        stick: { radius: 0.1, colorscheme: 'Jmol', opacity: 0.3 },
                        sphere: { radius: 0.15, colorscheme: 'Jmol', opacity: 0.3 },
                    }
                );
                addAtomLabels();
            } else if (state.refLigandVisible) {
                updateAtomHighlights();
            } else {
                state.viewer.setStyle({ model: state.ligandModel }, {});
            }
        }
        // Re-show generated ligand if it exists
        if (state.generatedModel !== null) {
            state.viewer.setStyle(
                { model: state.generatedModel },
                {
                    stick: { radius: 0.18, colorscheme: 'Jmol' },
                    sphere: { radius: 0.35, colorscheme: 'Jmol' },
                }
            );
        }
        // Restore auto-highlight spheres if needed (e.g. after returning from protein view)
        _restoreAutoHighlight();
        if (state.ligandModel) state.viewer.zoomTo({ model: state.ligandModel }, 200);
        else if (state.generatedModel) state.viewer.zoomTo({ model: state.generatedModel }, 200);
    }
    state.viewer.render();
}

function resetView() {
    state.viewer.zoomTo();
    state.viewer.render();
}

function toggleSurface() {
    if (!state.proteinModel) {
        showToast('Upload a protein first to toggle surface', 'error');
        return;
    }
    state.surfaceOn = !state.surfaceOn;
    const btn = document.getElementById('btn-surface');

    if (state.surfaceOn) {
        btn.classList.add('active');
        state.viewer.addSurface(
            state.viewer.SurfaceType.VDW,
            { opacity: 0.65, color: COLORS.proteinSurface },
            { model: state.proteinModel }
        );
        state.viewer.render();
    } else {
        state.viewer.removeAllSurfaces();
        btn.classList.remove('active');
        state.viewer.render();
    }
}

/**
 * Toggle full-atom stick representation of the entire protein.
 */
function toggleFullAtom() {
    if (!state.proteinModel) return;
    state.proteinFullAtom = !state.proteinFullAtom;
    document.getElementById('btn-full-atom')?.classList.toggle('active', state.proteinFullAtom);
    applyProteinStyle();
    state.viewer.render();
}

/**
 * Toggle binding-site view: show protein residues within 3.5 Å of the
 * reference ligand as sticks on top of the cartoon.
 */
function toggleBindingSite() {
    if (!state.proteinModel) return;
    if (!_getActiveLigandModel()) {
        showToast('Upload or generate a ligand first to show the binding site', 'error');
        return;
    }
    state.bindingSiteVisible = !state.bindingSiteVisible;
    document.getElementById('btn-binding-site')?.classList.toggle('active', state.bindingSiteVisible);
    state._cachedBindingSiteSerials = null;
    applyProteinStyle();
    state.viewer.render();
}

function centerOnLigand() {
    if (state.ligandModel) {
        state.viewer.zoomTo({ model: state.ligandModel }, 300);
        state.viewer.render();
    }
}

/**
 * Show confirmation dialog before clearing all generated ligands.
 * If there are accumulated rounds, warns about losing all history.
 */
function clearGeneratedLigands() {
    if (state.generatedResults.length === 0 && state.allGeneratedResults.length === 0) {
        showToast('No generated ligands to clear', 'warning');
        return;
    }
    const nRounds = state.allGeneratedResults.length;
    const totalLigs = state.allGeneratedResults.reduce(
        (sum, r) => sum + r.results.length, 0
    );
    const msg = document.getElementById('clear-confirm-msg');
    if (msg) {
        if (nRounds > 1) {
            msg.textContent = `This will permanently delete all ${totalLigs} generated ligands from ${nRounds} generation rounds.`;
        } else {
            msg.textContent = `This will permanently delete all ${totalLigs} generated ligand${totalLigs === 1 ? '' : 's'} and reset the generation history.`;
        }
    }
    openModal('clear-confirm-modal');
}

/**
 * Remove all cached overlay models from the viewer.
 */
function _clearOverlayModels() {
    if (!state.viewer) return;
    if (state._overlayCache) {
        state._overlayCache.forEach(e => {
            try { state.viewer.removeModel(e.model); } catch (err) { console.debug('Model already removed:', err.message); }
        });
        state._overlayCache.clear();
    }
}

/**
 * Actually clear all generated ligands (called after user confirms).
 */
function _executeClearAll() { // NOSONAR
    closeModal('clear-confirm-modal');

    // Remove generated model from viewer
    if (state.generatedModel !== null) {
        state.viewer.removeModel(state.generatedModel);
        state.generatedModel = null;
    }

    // Clear state
    state.generatedResults = [];
    state.activeResultIdx = -1;
    state.allGeneratedResults = [];
    state.iterationIdx = 0;
    state.activeView = 'ref';
    state.originalLigand = null;
    // The prediction is still the reference's and still this checkpoint's, but
    // it is stamped with the round it came from and every round has just been
    // deleted -- a number labelled "round 3" beside an empty history is worse
    // than no number. The next Generate puts a fresh one back. /clear-history
    // does the same to the server's copy.
    _forgetRefPredAffinity();

    // Hide original ligand card
    const origSection = document.getElementById('original-ligand-card-section');
    if (origSection) origSection.classList.add('hidden');

    // Clean up overlay models
    _clearOverlayModels();

    // Clear backend history (fire-and-forget)
    if (state.jobId) {
        authFetch(`${API_BASE}/clear-history/${state.jobId}`, { method: 'POST' })
            .catch(() => { /* best effort */ });
    }

    // Reset results panel UI
    const list = document.getElementById('results-list');
    list.classList.add('hidden');
    list.innerHTML = '';
    document.getElementById('results-placeholder').classList.remove('hidden');
    document.getElementById('gen-summary').classList.add('hidden');

    // Keep reference ligand card visible if ligand is still loaded;
    // just remove active highlight since there are no generated ligands
    const refCard = document.getElementById('ref-ligand-card');
    if (refCard) refCard.classList.remove('active');

    // Hide bulk-actions section
    const bulkActions = document.getElementById('bulk-actions');
    if (bulkActions) bulkActions.classList.add('hidden');

    // Clear metrics panel
    const metricsPanel = document.getElementById('metrics-panel');
    if (metricsPanel) metricsPanel.classList.add('hidden');
    const metricsLog = document.getElementById('metrics-log');
    if (metricsLog) metricsLog.innerHTML = '';

    // Hide generated H controls
    const hsControls = document.getElementById('gen-hs-controls');
    if (hsControls) hsControls.classList.add('hidden');
    state.genHsVisible = false;
    state.genUsedOptimization = false;

    // Hide rank-select controls and reset button
    const rankControls = document.getElementById('rank-select-controls');
    if (rankControls) rankControls.classList.add('hidden');
    const rankResetBtn = document.getElementById('rank-reset-btn');
    if (rankResetBtn) rankResetBtn.classList.add('hidden');

    // Collapse affinity panel body
    const affinityBody = document.getElementById('affinity-panel-body');
    if (affinityBody) affinityBody.classList.add('hidden');
    const affinityChevron = document.getElementById('affinity-panel-chevron');
    if (affinityChevron) affinityChevron.classList.remove('expanded');

    // Close 2D structure overlay
    closeMol2DOverlay();

    // Drop the analysis sub-tabs' plots — they describe ligands that no
    // longer exist — and put the viewer pane back on the 3D complex.
    resetViewerAnalysisViews();

    // Clear 3D interactions
    clearInteractions3D();

    // Hide save section
    const saveSection = document.getElementById('save-section');
    if (saveSection) saveSection.classList.add('hidden');

    // Hide analysis section (affinity + viz controls)
    const analysisSection = document.getElementById('analysis-section');
    if (analysisSection) analysisSection.classList.add('hidden');

    // Reset progress bar
    const progressContainer = document.getElementById('progress-container');
    progressContainer.classList.add('hidden');
    document.getElementById('progress-fill').style.width = '0%';
    document.getElementById('progress-text').textContent = 'Generating...';

    // ── Reset generation settings & filtering options to defaults ──
    _resetGenerationSettings();

    // Restore reference ligand to full opacity
    if (state.ligandModel) {
        updateAtomHighlights();
    }

    setBadge('idle', 'Ready');
    showToast('Generated ligands cleared', 'success');
    // Restore input-state badge if inputs are still loaded
    const inputBadge = _getInputBadgeText();
    if (inputBadge) setBadge('success', inputBadge);
    state.viewer.render();

    // The generated ligand is gone; frame the reference again (the view was
    // zoomed on the deleted ligand / stale whole-scene fit).
    _zoomToActiveLigand();
    state.viewer.render();

    // Inputs are still loaded: keep Generate enabled and re-derive which
    // sections / guidance show (_resetGenerationSettings re-applies workflow mode).
    updateGenerateBtn();
    _syncSidebarLock();

    // Nothing left to show in Results: back to the setup pane.
    setWorkbenchStage('setup');
}

/**
 * Reset all generation settings, generation mode, and filtering/post-processing
 * options back to their default values. Called when clearing generated ligands.
 */
function _resetGenerationSettings() {
    // ── Reset generation mode to De Novo ──
    state.genMode = 'denovo';
    const denovoRadio = document.querySelector('input[name="gen-mode"][value="denovo"]');
    if (denovoRadio) denovoRadio.checked = true;

    // Hide mode-dependent sections
    document.getElementById('atom-selection-section').classList.add('hidden');
    document.getElementById('fragment-growing-opts')?.classList.add('hidden');

    // Hide and reset anisotropic prior checkbox
    const anisoOpt = document.getElementById('anisotropic-prior-opt');
    if (anisoOpt) anisoOpt.classList.add('hidden');
    const anisoCb = document.getElementById('anisotropic-prior-cb');
    if (anisoCb) anisoCb.checked = false;
    state.anisotropicPrior = false;

    // Hide and reset ref-ligand CoM prior checkbox
    const refComOpt = document.getElementById('ref-ligand-com-prior-opt');
    if (refComOpt) refComOpt.classList.add('hidden');
    const refComCb = document.getElementById('ref-ligand-com-prior-cb');
    if (refComCb) refComCb.checked = false;
    state.refLigandComPrior = false;

    // Clear atom selection state
    state.fixedAtoms.clear();
    updateSelectionUI();

    // Reset fragment-growing inputs
    const growSizeInput = document.getElementById('grow-size');
    if (growSizeInput) growSizeInput.value = '5';
    const priorFileInput = document.getElementById('prior-center-file');
    if (priorFileInput) priorFileInput.value = '';
    const priorFilename = document.getElementById('prior-center-filename');
    if (priorFilename) priorFilename.textContent = '';
    state._uploadedPriorCenterFilename = null;
    state._priorPlacedCenter = null;
    _updatePriorCoordsDisplay(null);
    const resetPriorBtn = document.getElementById('reset-prior-pos-btn');
    if (resetPriorBtn) resetPriorBtn.classList.add('hidden');

    // Clear auto-highlight spheres and inpainting legend
    clearAutoHighlight();

    // Clear prior cloud (also exits placement mode internally)
    clearPriorCloud();

    // Reset de novo pocket-only / scratch state
    state.pocketOnlyMode = false;
    state.lbddScratchMode = false;
    state.numHeavyAtoms = null;
    _hideNumHeavyAtomsField();
    document.getElementById('pocket-only-btn')?.classList.remove('active');
    document.getElementById('lbdd-scratch-btn')?.classList.remove('active');
    // Show every generation mode's label again; `disabled` is derived, not set
    // here (see _syncModeRadioAvailability).
    document.querySelectorAll('input[name="gen-mode"]').forEach(r => {
        r.closest('.mode-option')?.classList.remove('hidden');
    });
    _syncModeRadioAvailability();
    // Re-show filter-substructure checkbox
    document.getElementById('filter-cond-substructure')?.closest('.setting-group')?.classList.remove('hidden');

    // Mode is now de novo — show the default prior cloud preview
    _fetchAndRenderPriorCloudPreview();

    // ── Filtering & post-processing checkboxes ──
    const _set = (id, val) => { const el = document.getElementById(id); if (el) el.checked = val; };

    _set('filter-valid-unique', true);        // default: checked
    _set('filter-cond-substructure', false);  // default: unchecked
    _set('filter-diversity', true);           // default: checked
    _set('sample-mol-sizes', false);          // default: unchecked
    _set('optimize-gen-ligs', false);         // default: unchecked
    _set('optimize-gen-ligs-hs', false);      // default: unchecked
    _set('calculate-pb-valid', false);        // default: unchecked
    _set('filter-pb-valid', false);           // default: unchecked
    _set('calculate-strain', false);          // default: unchecked

    // ── Add noise: default = checked with scale 0.1 ──
    _set('add-noise', true);
    const noiseSlider = document.getElementById('noise-scale');
    if (noiseSlider) noiseSlider.value = '0.1';
    const noiseVal = document.getElementById('noise-scale-val');
    if (noiseVal) noiseVal.textContent = '0.1';
    const noiseGroup = document.getElementById('noise-scale-group');
    if (noiseGroup) noiseGroup.classList.remove('hidden');

    // ── Diversity threshold: reset to 0.8, show sub-option ──
    const divSlider = document.getElementById('diversity-threshold');
    if (divSlider) divSlider.value = '0.8';
    const divVal = document.getElementById('div-thresh-val');
    if (divVal) divVal.textContent = '0.8';
    const divGroup = document.getElementById('diversity-threshold-group');
    if (divGroup) divGroup.classList.remove('hidden');

    // ── Generation settings sliders ──
    const _setSlider = (id, valId, val) => {
        const sl = document.getElementById(id);
        const sp = document.getElementById(valId);
        if (sl) sl.value = val;
        if (sp) sp.textContent = val;
    };
    _setSlider('n-samples', 'n-samples-val', '100');
    _updateActionBar();
    _setSlider('batch-size', 'batch-size-val', '25');
    _setSlider('integration-steps', 'steps-val', '100');
    _setSlider('pocket-cutoff', 'cutoff-val', '6.0');
    // Radios and sliders were set programmatically (no events): sync the summary.
    _refreshRunSummary();
}

/**
 * Toggle the visibility of the reference ligand in the 3D viewer.
 */
function toggleRefLigandVisibility() {
    if (!state.ligandModel) return;
    const btn = document.getElementById('btn-hide-ligand');

    state.refLigandVisible = !state.refLigandVisible;

    if (state.refLigandVisible) {
        // Restore: full if reference is active view or no gen model, dimmed otherwise
        if (state.activeView === 'ref' || state.generatedModel === null) {
            applyLigandStyleBase();
        } else {
            state.viewer.setStyle(
                { model: state.ligandModel },
                {
                    stick: { radius: 0.1, colorscheme: 'Jmol', opacity: 0.3 },
                    sphere: { radius: 0.15, colorscheme: 'Jmol', opacity: 0.3 },
                }
            );
        }
        // Re-show atom labels and selection spheres
        addAtomLabels();
        // Re-show auto-highlight if an inpainting mode is active
        const autoModes = ['scaffold_hopping', 'scaffold_elaboration', 'linker_inpainting', 'core_growing', 'fragment_growing'];
        if (autoModes.includes(state.genMode) && state.ligandData && state.jobId) {
            fetchAndHighlightInpaintingMask(state.genMode);
        }
    } else {
        // Hide: make transparent
        state.viewer.setStyle({ model: state.ligandModel }, {});
        // Remove atom labels, selection spheres, and auto-highlight spheres
        state.atomLabels.forEach(l => state.viewer.removeLabel(l));
        state.atomLabels = [];
        state.selectionSpheres.forEach(s => state.viewer.removeShape(s));
        state.selectionSpheres = [];
        state.selectionSphereMap.clear();
        state.autoHighlightSpheres.forEach(s => {
            try { state.viewer.removeShape(s); } catch (e) { console.debug('Shape already removed:', e.message); }
        });
        state.autoHighlightSpheres = [];
        _hideInpaintingLegend();
    }

    // Refresh 3D interactions (both show/hide paths need this)
    if (state.showingInteractions) {
        clearInteractions3D();
        showInteractions3D('both');
    }
    if (btn) {
        btn.textContent = state.refLigandVisible ? 'Hide Ligand' : 'Show Ligand';
        btn.classList.toggle('active', !state.refLigandVisible);
    }
    state.viewer.render();
}

// =========================================================================
// Hydrogens in the 3D view (display only)
// =========================================================================
// Not to be confused with removeRefHydrogens() / removeGenHydrogens() further
// down: those rewrite the molecule (the reference one over the server, at
// /ligand-remove-hs) and change what later requests carry. This one only tells
// Mol* to stop drawing hydrogens; every atom stays loaded, so switching it off
// draws them back where they were. The viewer owns the flag -- see
// setHideHydrogens() in viewer-adapter.js -- which is what makes it survive a
// reload of the structures: a new round, a conformer swap, Set-as-Reference and
// a session restore all build their representations through the adapter and come
// up filtered with no second call from here.
//
// NOT saved into the session file, and not kept across a page reload: it is a
// way of looking at the screen, like the camera, and persisting it would need a
// settings round-trip through server.py.

/** Single writer of the hydrogen filter and of the button that shows it. */
function setViewerHydrogensHidden(on) {
    state.viewer?.setHideHydrogens?.(on);
    // The label comes from what the viewer IS, not from what it was asked for. The
    // call above is optional-chained so an adapter without the verb cannot throw,
    // and this is what stops that case from leaving a button that says "Show H"
    // over a structure whose hydrogens are all still on screen.
    const hidden = !!state.viewer?.getHideHydrogens?.();
    const btn = document.getElementById('btn-hide-h');
    if (btn) {
        btn.textContent = hidden ? 'Show H' : 'Hide H';
        btn.classList.toggle('active', hidden);
    }
}

function toggleViewerHydrogens() {
    setViewerHydrogensHidden(!state.viewer?.getHideHydrogens?.());
    state.viewer?.render?.();
}

// =========================================================================
// Generation
// =========================================================================

function updateGenerateBtn() {
    const btn = document.getElementById('generate-btn');
    const isLBDD = state.workflowType === 'lbdd';

    // Standard path: need protein+ligand (SBDD) or ligand (LBDD).
    // De novo path: pocket-only (SBDD) or scratch (LBDD) need numHeavyAtoms + jobId.
    const standardReady = isLBDD ? !!state.ligandData : !!(state.proteinData && state.ligandData);
    const denovoReady = isLBDD
        ? (state.lbddScratchMode && state.numHeavyAtoms > 0 && !!state.jobId)
        : (state.pocketOnlyMode && !!state.proteinData && state.numHeavyAtoms > 0 && !!state.jobId);

    btn.disabled = !(standardReady || denovoReady);
    _updateSidebarVisibility();
}

/**
 * Task 2: Show/hide sidebar sections that should only be visible
 * when both a protein and a ligand have been uploaded.
 */
/**
 * Apply SBDD/LBDD mode: show/hide elements tagged with .sbdd-only / .lbdd-only.
 * Also updates subtitle and viewer overlay text.
 */
function _applyWorkflowMode(wf) {
    const isLBDD = wf === 'lbdd';

    // Show/hide tagged elements
    document.querySelectorAll('.sbdd-only').forEach(el => {
        if (isLBDD) el.classList.add('hidden');
        else el.classList.remove('hidden');
    });
    document.querySelectorAll('.lbdd-only').forEach(el => {
        if (isLBDD) el.classList.remove('hidden');
        else el.classList.add('hidden');
    });

    // Update topbar subtitle
    const sub = document.getElementById('topbar-subtitle');
    if (sub) sub.textContent = isLBDD ? 'Ligand-Based Molecule Generation' : 'Structure-Based Ligand Generation';

    // Update viewer overlay instructions
    const overlayTitle = document.getElementById('viewer-overlay-title');
    const overlayDesc = document.getElementById('viewer-overlay-desc');
    if (overlayTitle) overlayTitle.textContent = isLBDD ? 'Upload a Molecule' : 'Upload a Protein & Ligand';
    if (overlayDesc) overlayDesc.textContent = isLBDD
        ? 'Upload an SDF/MOL file, enter a SMILES string, or generate from scratch in the Set up run panel.'
        : 'Upload a protein structure (PDB/CIF) and optionally a ligand (SDF/MOL), or use pocket-only mode for de novo generation.';

    // Update ligand upload label
    const ligLabel = document.getElementById('ligand-upload-label');
    if (ligLabel) ligLabel.textContent = isLBDD ? 'Reference Molecule' : 'Ligand';

    // Update sidebar visibility rules
    _updateSidebarVisibility();
}

function _updateSidebarVisibility() {
    const isLBDD = state.workflowType === 'lbdd';
    // SBDD needs both; LBDD only needs a ligand (molecule).
    // De novo pocket-only / scratch modes also count as ready.
    const standardReady = isLBDD ? !!state.ligandData : !!(state.proteinData && state.ligandData);
    const denovoReady = isLBDD
        ? (state.lbddScratchMode && state.numHeavyAtoms > 0 && !!state.jobId)
        : (state.pocketOnlyMode && !!state.proteinData && state.numHeavyAtoms > 0 && !!state.jobId);
    const ready = standardReady || denovoReady;
    const sections = document.querySelectorAll('.panel-left .panel-section.needs-inputs');
    sections.forEach(s => {
        if (ready) {
            s.classList.remove('hidden');
        } else {
            s.classList.add('hidden');
        }
    });
    // Re-hide workflow-specific sections that shouldn't be visible
    // (avoids infinite recursion with _applyWorkflowMode)
    if (ready) {
        document.querySelectorAll('.panel-left .panel-section.needs-inputs.sbdd-only').forEach(el => {
            if (isLBDD) el.classList.add('hidden');
        });
        document.querySelectorAll('.panel-left .panel-section.needs-inputs.lbdd-only').forEach(el => {
            if (!isLBDD) el.classList.add('hidden');
        });
    }

    // Input hints belong to the "nothing chosen yet" state. _applyWorkflowMode
    // strips .hidden from every .sbdd-only element (the hint included), and
    // session restore / Clear all go through it with inputs still loaded, so
    // derive the hint's visibility from the loaded inputs here rather than
    // relying on each upload handler having hidden it once.
    const inputChosen = !!state.ligandData || state.pocketOnlyMode || state.lbddScratchMode;
    document.getElementById('sbdd-guidance')?.classList.toggle('hidden', isLBDD || inputChosen);
    document.getElementById('lbdd-guidance')?.classList.toggle('hidden', !isLBDD || inputChosen);
    if (inputChosen && !isLBDD) document.getElementById('pocket-only-toggle')?.classList.add('hidden');
}

async function startGeneration() { // NOSONAR
    // Standard path requires ligandData; de novo pocket-only / scratch path
    // only needs numHeavyAtoms (and protein for SBDD).
    const hasDenovoInputs = state.pocketOnlyMode || state.lbddScratchMode;
    if (!state.jobId) return;
    if (!state.ligandData && !hasDenovoInputs) return;
    // SBDD also requires protein
    if (state.workflowType !== 'lbdd' && !state.proteinData) return;
    if (state._generating) return;
    _hideFailureCard();
    state._generating = true;

    const btn = document.getElementById('generate-btn');
    btn.disabled = false;
    btn.innerHTML = '<span class="btn-icon"></span> Cancel Generation';
    btn.onclick = cancelGeneration;

    // Freeze sidebar inputs (only cancel button stays interactive)
    _freezeSidebar(true);

    // Guards passed and the run has started: flip to the Results stage here
    // (not in a click listener, which could not tell Generate from Cancel
    // because this function has already relabelled the button by then).
    if (typeof setWorkbenchStage === 'function') setWorkbenchStage('results');

    // Clear previous metrics/mol-detail on new generation
    const mp = document.getElementById('metrics-panel');
    if (mp) mp.classList.add('hidden');
    const ml = document.getElementById('metrics-log');
    if (ml) ml.innerHTML = '';
    closeMol2DOverlay();

    const progressContainer = document.getElementById('progress-container');
    progressContainer.classList.remove('hidden');
    const progressFill = document.getElementById('progress-fill');
    const progressText = document.getElementById('progress-text');
    progressFill.style.width = '5%';
    progressText.textContent = 'Submitting…';

    const nSamples = Number.parseInt(document.getElementById('n-samples').value);
    const batchSize = Number.parseInt(document.getElementById('batch-size').value);
    const steps = Number.parseInt(document.getElementById('integration-steps').value);
    const cutoff = Number.parseFloat(document.getElementById('pocket-cutoff').value);
    const isLBDD = state.workflowType === 'lbdd';

    // Build mode-specific payload — LBDD supports all the same gen modes as SBDD
    const mode = state.genMode;
    const payload = {
        job_id: state.jobId,
        workflow_type: state.workflowType,
        protein_path: isLBDD ? null : (state.proteinData?.filename || null),
        ligand_path: state.ligandData ? state.ligandData.filename : null,
        gen_mode: mode,
        fixed_atoms: (_ATOM_SELECT_MODES.has(mode) && state.fixedAtoms.size > 0)
            ? Array.from(state.fixedAtoms).map(
                idx => state.heavyAtomMap.get(idx)
            ).filter(idx => idx !== undefined)
            : [],
        n_samples: nSamples,
        batch_size: batchSize,
        integration_steps: steps,
        pocket_cutoff: isLBDD ? 6 : cutoff,

        // Random seed for reproducibility
        seed: (() => { const v = Number.parseInt(document.getElementById('gen-seed').value, 10); return Number.isNaN(v) ? 42 : v; })(),

        // De novo: num_heavy_atoms for placeholder ligand generation
        num_heavy_atoms: state.numHeavyAtoms || null,

        // Noise
        coord_noise_scale: document.getElementById('add-noise')?.checked
            ? Number.parseFloat(document.getElementById('noise-scale')?.value || '0.1')
            : 0,

        // Post-processing options
        sample_mol_sizes: document.getElementById('sample-mol-sizes')?.checked || false,
        filter_valid_unique: document.getElementById('filter-valid-unique')?.checked || false,
        filter_cond_substructure: document.getElementById('filter-cond-substructure')?.checked || false,
        filter_diversity: document.getElementById('filter-diversity')?.checked || false,
        diversity_threshold: Number.parseFloat(document.getElementById('diversity-threshold')?.value || '0.8'),
        optimize_gen_ligs: (!isLBDD && document.getElementById('optimize-gen-ligs')?.checked) || false,
        optimize_gen_ligs_hs: (!isLBDD && document.getElementById('optimize-gen-ligs-hs')?.checked) || false,
        calculate_pb_valid: (!isLBDD && document.getElementById('calculate-pb-valid')?.checked) || false,
        filter_pb_valid: (!isLBDD && document.getElementById('filter-pb-valid')?.checked) || false,
        calculate_strain_energies: document.getElementById('calculate-strain')?.checked || false,

        // Anisotropic prior (applicable for conditional modes)
        anisotropic_prior: state.anisotropicPrior,
        ref_ligand_com_prior: state.refLigandComPrior,

        // Core growing ring system selection
        ring_system_index: state._ringSystemIndex || 0,

        // Property & ADMET filters
        property_filter: buildPropertyFilterPayload(),
        adme_filter: buildAdmeFilterPayload(),
    };

    // LBDD-specific fields
    if (isLBDD) {
        payload.optimize_method = document.getElementById('lbdd-optimize-method')?.value || 'none';
    }

    // Fragment growing extras
    if (mode === 'fragment_growing') {
        payload.grow_size = _growSizeValue();

        // Priority: user-placed center coordinates > uploaded prior center file
        if (state._priorPlacedCenter) {
            // Send the exact 3D coordinates the user positioned interactively
            payload.prior_center_coords = {
                x: state._priorPlacedCenter.x,
                y: state._priorPlacedCenter.y,
                z: state._priorPlacedCenter.z,
            };
        } else if (state._uploadedPriorCenterFilename) {
            // Use the already-uploaded prior center filename (uploaded in onPriorCenterFileChange)
            payload.prior_center_filename = state._uploadedPriorCenterFilename;
        } else {
            // Fallback: upload now if a file is selected but wasn't uploaded yet
            const priorFileInput = document.getElementById('prior-center-file');
            if (priorFileInput && priorFileInput.files.length > 0) {
                const formData = new FormData();
                formData.append('file', priorFileInput.files[0]);
                const upResp = await authFetch(`${API_BASE}/upload_prior_center/${state.jobId}`, {
                    method: 'POST',
                    body: formData,
                });
                if (upResp.ok) {
                    const upData = await upResp.json();
                    payload.prior_center_filename = upData.filename;
                    state._uploadedPriorCenterFilename = upData.filename;
                    _recoveryLossFixed('priorCenter');
                }
            }
        }
    }

    // Which molecule the reference affinity coming back will belong to. The
    // server scores the ligand it holds at the moment /generate is posted, so
    // that is the moment to remember which object on this page that was. See
    // _stampRefPredAffinity() for why identity has to be checked afterwards.
    const ligandAtSubmit = state.ligandData;

    try {
        // 1. Submit generation request — this triggers GPU allocation
        _updateDeviceBadge('ALLOCATING…', 'loading');
        progressText.textContent = 'Allocating GPU…';
        progressFill.style.width = '2%';

        const resp = await authFetch(`${API_BASE}/generate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        if (!resp.ok) throw new Error(await resp.text());

        // Server accepted the job — switch text to Starting while we wait
        // for the first poll to determine the actual phase.
        progressText.textContent = 'Starting…';
        progressFill.style.width = '5%';
        // Only now is the ranked list this button would undo on its way out.
        // Hidden any earlier, a rejected request (bad gen mode or prior centre,
        // a run already going for this job) would leave the ranked list on
        // screen with no way back to the full round.
        document.getElementById('rank-reset-btn')?.classList.add('hidden');

        // 2. Poll for completion — progress text is driven by job status
        //    (allocating_gpu → Allocating GPU…, generating → Generating…)
        _activeGenerationController = new AbortController();
        const data = await pollGeneration(state.jobId, progressFill, progressText, _activeGenerationController.signal);

        progressFill.style.width = '100%';
        progressText.textContent = `Done! ${data.n_generated} ligands in ${data.elapsed_time}s`;

        state.generatedResults = data.results;
        // Accumulate results for multi-round tracking
        state.allGeneratedResults.push({
            iteration: state.iterationIdx,
            results: data.results,
        });
        state.iterationIdx++;

        // The reference ligand's PREDICTED affinity, scored by the worker with
        // this same checkpoint in this same run (see _refPredAffinity). Written
        // BEFORE renderResults(), which draws the reference card from it.
        _stampRefPredAffinity(ligandAtSubmit, data.ref_pred_affinity, state.iterationIdx);

        await renderResults(data);

        const modeLabel = data.mode === 'flowr' ? 'PRIISM' : (data.mode || 'Mock');
        setBadge('success', `${data.n_generated} generated`);
        showToast(`Generated ${data.n_generated} ligands in ${data.elapsed_time}s (${modeLabel})`, 'success');

        document.getElementById('gen-summary').classList.remove('hidden');
        document.getElementById('summary-count').textContent = data.n_generated;
        document.getElementById('summary-time').textContent = `${data.elapsed_time}s`;
        document.getElementById('summary-mode').textContent = modeLabel;
        document.getElementById('summary-gen-mode').textContent =
            MODE_LABELS[mode] || mode;
        const fixedRow = document.getElementById('summary-fixed-row');
        if (mode === 'substructure_inpainting') {
            fixedRow.classList.remove('hidden');
            document.getElementById('summary-fixed').textContent = state.fixedAtoms.size;
        } else {
            fixedRow.classList.add('hidden');
        }

        if (data.error) {
            showToast(`Note: ${data.error}`, 'error');
        }

        // Show generation warnings (e.g. fallback to de novo, sanitization issues)
        if (data.warnings && data.warnings.length > 0) {
            data.warnings.forEach(w => showToast(w, 'error'));
        }

    } catch (e) {
        if (e.name === 'AbortError') {
            console.debug('Generation polling aborted');
            // Clean up progress UI after cancel
            progressFill.style.width = '0%';
            progressText.textContent = '';
            progressContainer.classList.add('hidden');
            // Restore badge to input state
            const inputBadge = _getInputBadgeText();
            if (inputBadge) setBadge('success', inputBadge);
            else setBadge('idle', 'Ready');
            showToast('Generation cancelled', 'info');
        } else {
            console.error(e);
            progressFill.style.width = '0%';
            progressText.textContent = 'Generation failed';
            progressContainer.classList.add('hidden');
            setBadge('error', 'Failed');
            let errMsg = e.message || String(e);
            if (errMsg.includes('CUDA out of memory') || errMsg.includes('OutOfMemoryError')) {
                errMsg = 'CUDA out of memory \u2013 reduce batch size!';
            }
            showToast('Generation failed: ' + errMsg, 'error');
            _showFailureCard(errMsg, e.healthCheckAdvice || null);
        }
    } finally {
        _activeGenerationController = null;
    }

    // Run over. On SLURM the GPU is released ("NO GPU" is true); a persistent
    // local worker (MPS/CUDA/CPU) still owns its device, and claiming "NO GPU"
    // while it is up misreports the machine. Ask the worker instead of assuming.
    await _settleDeviceBadge();

    btn.disabled = false;
    btn.onclick = startGeneration;
    state._generating = false;
    _updateActionBar();   // idle label: "Generate N more" now that a round exists

    // Run finished: release the hard freeze so Set up run is editable again
    _syncSidebarLock();
}

/** Post-run compute badge: the worker's real device if it is still up, else idle. */
async function _settleDeviceBadge() {
    try {
        const r = await authFetch(`${API_BASE}/model-status`);
        if (r.ok) {
            const d = await r.json();
            const dev = (d.device || '').toString();
            if (d.worker_available !== false && dev && !['pending', 'unknown'].includes(dev.toLowerCase())) {
                _updateDeviceBadge(dev, 'loaded');
                return;
            }
        }
    } catch (e) {
        console.debug('Device status check failed:', e.message);
    }
    _updateDeviceBadge('NO GPU', 'idle');
}

/**
 * Cancel a running generation by notifying the server.
 * The pollGeneration loop will pick up the 'cancelled' status.
 */
async function cancelGeneration() {
    if (!state.jobId || !state._generating) return;
    const btn = document.getElementById('generate-btn');
    btn.disabled = true;
    btn.innerHTML = '<span class="btn-icon"></span> Cancelling…';
    if (_activeGenerationController) {
        _activeGenerationController.abort();
        _activeGenerationController = null;
    }
    try {
        await authFetch(`${API_BASE}/cancel/${state.jobId}`, { method: 'POST' });
    } catch (e) {
        console.warn('Cancel request failed:', e);
    }
}

/**
 * Synchronise the setup pane's lock with the run state.
 *
 * Only a live run freezes the pane (the hard freeze from _freezeSidebar(true)
 * in startGeneration, which makes this a no-op while it holds).
 *
 * History: in the old three-column layout the pane stayed locked after a run
 * until the user was viewing the reference ligand (activeView === 'ref'). That
 * guarded against editing the mask / mode / atom selection while the viewer
 * showed a *generated* ligand, which those settings do not describe. In the
 * two-stage workbench "Set up run" exists precisely to edit the setup and
 * generate N more, so the lock is gone; the same ambiguity is instead removed
 * at its source: entering the Setup stage switches the viewer back to the
 * reference ligand (see setWorkbenchStage). Swapping the protein / ligand
 * while results exist is guarded by _confirmDiscardResults().
 */
function _syncSidebarLock() {
    if (state._generating) return;                       // hard-freeze active
    _freezeSidebar(false);
    // The "select reference ligand" banner belonged to the soft lock; never show it.
    const overlay = document.getElementById('sidebar-lock-overlay');
    if (overlay) overlay.classList.add('hidden');
}

/**
 * Freeze / unfreeze sidebar inputs during generation.
 * The cancel button and 3D viewer remain interactive.
 */
function _freezeSidebar(freeze) {
    const panel = document.querySelector('.panel');
    if (!panel) return;
    const inputs = panel.querySelectorAll(
        'input:not(#generate-btn), select, button:not(#generate-btn), .slider'
    );
    inputs.forEach(el => {
        if (freeze) {
            // Only save original state on the first freeze; don't overwrite
            // if already frozen (e.g. generation freeze → post-gen lock)
            if (!('wasFrozen' in el.dataset)) {
                el.dataset.wasFrozen = el.disabled ? '1' : '0';
            }
            el.disabled = true;
        } else {
            // Restore only those that were not already disabled
            if (el.dataset.wasFrozen === '0') el.disabled = false;
            delete el.dataset.wasFrozen;
        }
    });
    if (freeze) {
        panel.classList.add('sidebar-frozen');
        // During a hard-freeze (generation), always hide the lock overlay
        // — it is only shown for the soft post-generation lock via _syncSidebarLock
        if (state._generating) {
            const overlay = document.getElementById('sidebar-lock-overlay');
            if (overlay) overlay.classList.add('hidden');
        }
    } else {
        panel.classList.remove('sidebar-frozen');
    }
    // #n-samples lives in the action bar, outside .panel, so the query above
    // misses it. Lock it only for a live run (_generating is set before the
    // freeze in startGeneration and cleared before _syncSidebarLock), so the
    // post-generation soft lock still allows "Generate N more".
    const ns = document.getElementById('n-samples');
    if (ns) ns.disabled = freeze && !!state._generating;
    // Unfreezing re-enables only the controls that were enabled when the freeze
    // began; a mode radio disabled for another reason keeps its `disabled` and
    // has no other owner to give it back, so ask the one that decides (it is
    // idempotent, and on freeze it agrees that they stay disabled).
    _syncModeRadioAvailability();
}

/**
 * Show the standalone failure card in the right panel.
 * Does NOT touch #results-list — existing round cards are preserved.
 */
function _showFailureCard(errMsg, advice) {
    const card = document.getElementById('generation-failure-card');
    if (!card) return;
    const msgEl = document.getElementById('failure-card-message');
    if (msgEl) {
        msgEl.textContent = errMsg;
        msgEl.title = errMsg;
    }
    // Show/hide advice section
    let adviceEl = document.getElementById('failure-card-advice');
    if (!adviceEl && advice) {
        adviceEl = document.createElement('p');
        adviceEl.id = 'failure-card-advice';
        adviceEl.className = 'failure-card-advice';
        if (msgEl?.parentNode) {
            msgEl.parentNode.insertBefore(adviceEl, msgEl.nextSibling);
        }
    }
    if (adviceEl) {
        if (advice) {
            adviceEl.textContent = advice;
            adviceEl.classList.remove('hidden');
        } else {
            adviceEl.textContent = '';
            adviceEl.classList.add('hidden');
        }
    }
    card.classList.remove('hidden');
    // Wire retry button (clone-and-replace to avoid listener stacking)
    const retryBtn = document.getElementById('failure-card-retry-btn');
    if (retryBtn) {
        const fresh = retryBtn.cloneNode(true);
        retryBtn.parentNode.replaceChild(fresh, retryBtn);
        fresh.addEventListener('click', () => {
            _hideFailureCard();
            startGeneration();
        });
    }
}

/**
 * Hide the failure card. Called at generation start and on full reset.
 */
function _hideFailureCard() {
    const card = document.getElementById('generation-failure-card');
    if (card) card.classList.add('hidden');
}

/**
 * Poll /job/{id} until status is 'completed', 'failed', or 'cancelled'.
 * Uses recursive setTimeout to avoid request stacking on slow networks.
 * Retries up to 3 times on transient network errors with exponential backoff.
 */
function pollGeneration(jobId, progressFill, progressText, signal) {
    return new Promise((resolve, reject) => {
        let currentPhase = null; // determined by first poll response
        let _allocationToast = null; // ref to dismiss early on fast transition
        let _pollFailures = 0;
        const MAX_POLL_FAILURES = 3;

        // Independent wall-clock timer that updates every second
        let _phaseStart = Date.now();
        let _currentPhaseLabel = 'Allocating GPU…';
        const _timerInterval = setInterval(() => {
            const secs = Math.floor((Date.now() - _phaseStart) / 1000);
            if (progressText) {
                progressText.textContent = `${_currentPhaseLabel} (${secs}s)`;
            }
        }, 1000);
        const _totalStart = Date.now();

        // Abort handling: if the signal fires, reject immediately
        if (signal) {
            signal.addEventListener('abort', () => {
                clearInterval(_timerInterval);
                reject(new DOMException('Generation polling aborted', 'AbortError'));
            }, { once: true });
        }

        const poll = async () => { // NOSONAR
            try {
                if (signal?.aborted) return;
                // skipJobRecovery: a progress poll must NOT be quietly
                // re-addressed (the AL poller opts out for the same reason).
                // authFetch()'s recovery would re-register the session and
                // retry the poll against a brand new job — which answers
                // status "restored", never "completed" — so the loop below
                // would spin on a run that is not happening until the
                // 30-minute timeout, with the progress bar promising results
                // all the while. The 404 is handled here instead, where the
                // run can be reported as lost.
                const resp = await authFetch(`${API_BASE}/job/${jobId}`, {
                    signal,
                    skipJobRecovery: true,
                });
                if (resp.status === 404) {
                    const detail = await resp.json().then(b => b?.detail).catch(() => null);
                    if (detail === _JOB_GONE_DETAIL) {
                        // The server has forgotten the job this run belonged
                        // to, so the run itself is gone with it — there are no
                        // results coming and no amount of retrying will find
                        // them. Not counted as a transient poll failure (the
                        // three backoff retries below would just repeat it).
                        //
                        // Recover the job anyway, so the rest of the page keeps
                        // working, then reject: startGeneration()'s catch hides
                        // the progress bar and shows the failure card, whose
                        // Retry button re-runs against the recovered job id. It
                        // does not touch state.generatedResults or re-render,
                        // so the molecules already on screen stay there.
                        clearInterval(_timerInterval);
                        // _jobIdReplacing(), not _rematerializeJob(): another
                        // request's 404 may have recovered this very job a
                        // moment ago, and _rematerializeJob() answers null for a
                        // job the page has already left. That null read as "the
                        // session could not be registered again" and sent the
                        // user off to save and reload a page that was in fact
                        // perfectly fine.
                        const recovered = await _jobIdReplacing(jobId);
                        reject(new Error(
                            recovered
                                ? 'The server dropped this run before it finished, so its '
                                  + 'results are lost. Your inputs and the ligands already '
                                  + 'on screen are intact — press Retry to run it again.'
                                : 'The server dropped this run before it finished, so its '
                                  + 'results are lost, and the session could not be '
                                  + 'registered again. Save your session and reload the page.'
                        ));
                        return;
                    }
                }
                if (!resp.ok) throw new Error(`Server returned ${resp.status}`);
                _pollFailures = 0;
                const data = await resp.json();

                // First poll: determine initial phase
                if (currentPhase === null) {
                    currentPhase = data.status;
                    if (currentPhase !== 'allocating_gpu') {
                        // No real allocation phase (local mode) —
                        // combine into one toast to avoid overlap.
                        try {
                            const msResp = await authFetch(`${API_BASE}/model-status`, { signal });
                            if (msResp.ok) {
                                const msData = await msResp.json();
                                const device = (msData.device || 'GPU').toUpperCase();
                                _updateDeviceBadge(device, 'loaded');
                                showToast(`GPU allocated on ${device}`, 'success');
                            } else {
                                _updateDeviceBadge('GPU', 'loaded');
                                showToast('GPU allocated', 'success');
                            }
                        } catch (e) {
                            console.debug('Status parse error:', e.message);
                            _updateDeviceBadge('GPU', 'loaded');
                            showToast('GPU allocated', 'success');
                        }
                        _phaseStart = Date.now();
                        _currentPhaseLabel = 'Starting…';
                    } else {
                        // Real allocation phase (SLURM) — show a persistent
                        // toast that we'll dismiss when allocation finishes.
                        _allocationToast = showToast('Allocating GPU…', 'success');
                    }
                }

                // Detect phase transition: allocating_gpu → any active status
                // (fires when there was a real allocation phase, e.g. SLURM)
                if (currentPhase === 'allocating_gpu' && data.status !== 'allocating_gpu') {
                    currentPhase = data.status;
                    _phaseStart = Date.now();
                    _currentPhaseLabel = 'Starting…';

                    // Dismiss the allocation toast early, then show the new one
                    if (_allocationToast) { _allocationToast.dismiss(); _allocationToast = null; }

                    try {
                        const msResp = await authFetch(`${API_BASE}/model-status`, { signal });
                        if (msResp.ok) {
                            const msData = await msResp.json();
                            const device = (msData.device || 'GPU').toUpperCase();
                            _updateDeviceBadge(device, 'loaded');
                            showToast(`GPU allocated on ${device}`, 'success');
                        } else {
                            _updateDeviceBadge('GPU', 'loaded');
                            showToast('GPU allocated', 'success');
                        }
                    } catch (e) {
                        if (e.name === 'AbortError') throw e;
                        console.debug('Status parse error:', e.message);
                        _updateDeviceBadge('GPU', 'loaded');
                        showToast('GPU allocated', 'success');
                    }
                }

                // Update progress bar and phase label based on job status
                if (data.status === 'allocating_gpu') {
                    progressFill.style.width = '3%';
                    if (_currentPhaseLabel !== 'Allocating GPU…') {
                        _currentPhaseLabel = 'Allocating GPU…';
                    }
                } else if (data.status === 'starting') {
                    progressFill.style.width = '5%';
                    if (_currentPhaseLabel !== 'Starting…') {
                        _phaseStart = Date.now();
                        _currentPhaseLabel = 'Starting…';
                    }
                } else if (data.status === 'loading_model') {
                    progressFill.style.width = '8%';
                    if (_currentPhaseLabel !== 'Loading model…') {
                        _phaseStart = Date.now();
                        _currentPhaseLabel = 'Loading model…';
                    }
                } else if (data.status === 'generating') {
                    const pct = Math.max(data.progress || 0, 10);
                    progressFill.style.width = `${Math.min(pct, 95)}%`;
                    if (_currentPhaseLabel !== 'Generating…') {
                        _phaseStart = Date.now();
                        _currentPhaseLabel = 'Generating…';
                    }
                }

                if (data.status === 'completed') {
                    clearInterval(_timerInterval);
                    resolve(data);
                } else if (data.status === 'cancelled') {
                    clearInterval(_timerInterval);
                    reject(new Error('Generation cancelled'));
                } else if (data.status === 'failed') {
                    clearInterval(_timerInterval);
                    const err = new Error(data.error || 'Generation failed');
                    err.healthCheckType = data.health_check_type || null;
                    err.healthCheckAdvice = data.health_check_advice || null;
                    reject(err);
                } else if (Math.floor((Date.now() - _totalStart) / 1000) > 1800) {
                    clearInterval(_timerInterval);
                    reject(new Error('Generation timed out after 30 minutes'));
                } else {
                    const pollMs = (() => {
                        if (!data) return 2000;
                        const s = data.status;
                        if (s === 'generating') return 1000;
                        if (s === 'loading_model') return 3000;
                        if (s === 'allocating_gpu' || s === 'starting' || s === 'queued') return 5000;
                        return 2000;
                    })();
                    setTimeout(poll, pollMs);
                }
            } catch (e) {
                if (e.name === 'AbortError') return; // handled by signal listener
                _pollFailures++;
                if (_pollFailures <= MAX_POLL_FAILURES) {
                    console.debug(`Poll retry ${_pollFailures}/${MAX_POLL_FAILURES}:`, e.message);
                    setTimeout(poll, 2000 * _pollFailures);
                    return;
                }
                clearInterval(_timerInterval);
                reject(e);
            }
        };
        setTimeout(poll, 1000);
    });
}

// =========================================================================
// Results grid — cards, 2D thumbnails, sort / show
//
// Every number on a card is read from the data the run actually returned
// (result.properties, the SDF-derived reference affinity). A field whose data
// is absent is left out — or shown as an em dash where its neighbours have
// one — and never filled with a placeholder. Today the worker returns
// MolWt / LogP / TPSA / H-bond / rotor counts for every ligand and
// pic50 / pki / pkd / pec50 only from an affinity-head checkpoint; it does NOT
// return per-ligand PoseBusters, strain, QED or SA (PB and strain are logged
// as run-level means only). The optional keys read below (_ligandFields) make
// those cells appear on their own if the worker ever starts sending them.
// =========================================================================

const _AFF_KEYS = ['pic50', 'pki', 'pkd', 'pec50'];

/** Finite number or null — never NaN, never a stringified placeholder. */
function _fin(v) {
    // Number() rejects trailing junk ("12abc") that parseFloat would accept.
    const n = typeof v === 'string' ? (v.trim() === '' ? NaN : Number(v)) : v;
    return typeof n === 'number' && Number.isFinite(n) ? n : null;
}

/** First finite value among `keys` of `p` (workers use aliases + RDKit names). */
function _pick(p, keys) {
    for (const k of keys) {
        const n = _fin(p?.[k]);
        if (n !== null) return n;
    }
    return null;
}

/**
 * Everything a card can show for one property dict.
 * @returns {{aff: {key:string,label:string,value:number}[], pb: (boolean|null),
 *            cells: [string,string][], ha: (number|null)}}
 */
function _ligandFields(p) {
    const aff = [];
    for (const key of _AFF_KEYS) {
        const v = _fin(p?.[key]);
        if (v !== null) aff.push({ key, label: _AFFINITY_LABELS[key], value: v });
    }
    const pbRaw = p?.pb_valid ?? p?.pb_pass ?? p?.posebusters_valid;
    const pb = pbRaw == null ? null : (pbRaw === true || pbRaw === 1 || pbRaw === 'True' || pbRaw === 'true');

    const cells = [];
    const add = (label, v, dp) => { if (v !== null) cells.push([label, v.toFixed(dp)]); };
    add('MW', _pick(p, ['mol_weight', 'MolWt']), 1);
    add('LogP', _pick(p, ['logp', 'LogP']), 1);
    add('TPSA', _pick(p, ['tpsa', 'TPSA']), 0);
    add('QED', _pick(p, ['qed', 'QED']), 2);
    add('SA', _pick(p, ['sa', 'SA', 'sa_score']), 1);
    add('strain', _pick(p, ['strain', 'strain_energy']), 1);
    // The mockup's 6-cell grid; QED / SA / strain have no data today, so the
    // remaining cells are filled with other properties the worker does return.
    add('HBD', _pick(p, ['NumHDonors']), 0);
    add('HBA', _pick(p, ['NumHAcceptors']), 0);
    add('RotB', _pick(p, ['NumRotatableBonds']), 0);
    return { aff, pb, cells: cells.slice(0, 6), ha: _pick(p, ['num_heavy_atoms', 'NumHeavyAtoms']) };
}

/** Run-level facts the cards and the toolbar both need. Rebuilt per render. */
let _resultsCtx = { hasAff: false, primary: null, affKeys: [], hasPb: false, hasQed: false };

function _syncResultsCtx(results) {
    const affKeys = _AFF_KEYS.filter(k => (results || []).some(r => _fin(r.properties?.[k]) !== null));
    _resultsCtx = {
        hasAff: affKeys.length > 0,
        primary: affKeys[0] || null,
        affKeys,
        hasPb: (results || []).some(r => _ligandFields(r.properties).pb !== null),
        hasQed: (results || []).some(r => _pick(r.properties, ['qed', 'QED']) !== null),
    };
}

/**
 * Show the reference ligand's experimental affinity in the setup pane's info
 * card, or hide that row when the ligand now loaded has none. The row is the
 * only place the value appears, so every path that replaces the reference must
 * call this: a value left from the previous reference reads as this one's.
 * Pass state.ligandData.ref_affinity (the ligand it belongs to), never a
 * remembered one.
 */
function _showRefAffinity(ra) {
    const el = document.getElementById('ligand-ref-affinity');
    if (!el) return;
    const v = _fin(ra?.p_value);
    if (v === null) {
        el.textContent = '';
        el.removeAttribute('title');
        el.closest('.info-row')?.classList.add('hidden');
        return;
    }
    el.textContent = `${ra.p_label}: ${v.toFixed(2)}`;
    el.title = `From SDF tag "${ra.raw_tag}"` + (ra.unit ? ` (${ra.assay_type} = ${ra.raw_value} ${ra.unit})` : '');
    el.closest('.info-row')?.classList.remove('hidden');
}

/**
 * Reference affinity as detected from the uploaded SDF (shown in the setup
 * pane's info card). Read from the loaded ligand, not from the card's text:
 * the card is hidden (not cleared) on reset, so its text outlives the ligand.
 */
function _refAffinity() {
    const ra = state.ligandData?.ref_affinity;
    const v = _fin(ra?.p_value);
    if (v === null || !ra.p_label) return null;
    return { label: ra.p_label, key: String(ra.p_label).toLowerCase(), value: v };
}

/**
 * The reference ligand's PREDICTED affinity: the model's own affinity head run
 * on the uploaded reference, in its own pocket, during the last Generate.
 *
 * Not the same quantity as _refAffinity() above, which is an EXPERIMENTAL value
 * crawled out of the SDF's property tags by whoever made the file. The two are
 * always shown side by side and separately labelled; neither ever stands in for
 * the other. The predicted one is what the generated molecules' numbers can
 * honestly be compared with, because it comes from the same head of the same
 * checkpoint in the same run.
 *
 * Why it lives on state.ligandData rather than being fetched when needed: it
 * belongs to exactly one molecule scored by exactly one model, and the card has
 * to draw without a round trip. Keeping it beside ref_affinity makes the
 * invalidation fall out of code that already exists -- every path that replaces
 * the reference (/upload/ligand, /set-reference, /select-conformer, the RCSB
 * fetch, undo-reference) assigns a whole new object from the server's reply, and
 * no reply carries this key, so a prediction made for the previous reference
 * cannot survive a reference swap. That is the one way this number could lie.
 *
 * Deliberately NOT cleared by Remove Hs / Add Hs: those mutate ligandData in
 * place and the server's /ligand-remove-hs and /ligand-add-hs only hand back a
 * re-rendered SDF -- they never repoint job["ligand_path"] -- so the file the
 * model would score is unchanged, and the model strips hydrogens itself before
 * featurising anyway. It IS cleared explicitly by a checkpoint swap and by a
 * finished finetune: the number would still be this molecule's, but from a model
 * the user has stopped running. server.py mirrors both rules in
 * _drop_ref_pred_affinity(); if you change one, change the other.
 *
 * @returns {{status: string, values: ?Object, detail: ?string, round: ?number,
 *            pocket_cutoff: ?number, noise_scale: ?number}|null}
 */
function _refPredAffinity() {
    const rp = state.ligandData?.ref_pred_affinity;
    return (rp && typeof rp === 'object' && typeof rp.status === 'string') ? rp : null;
}

/**
 * Record the reference's predicted affinity on the molecule it was computed FOR.
 *
 * `ligandAtSubmit` is the object state.ligandData pointed at when /generate was
 * posted; the server scored the reference it held at that moment. A run takes
 * minutes, and nothing stops the reference changing while it goes: "Set as
 * Reference" and "Use original as reference" replace state.ligandData wholesale
 * with no _generating guard, and _freezeSidebar() only freezes #setup-pane while
 * those buttons live in #results-panel. Without this check the new molecule
 * inherited the old one's prediction, stamped with the round that had just
 * finished -- a number for a different compound, presented as this round's.
 *
 * Identity, not value equality: two uploads of the same file are two references
 * as far as the server is concerned, and each is scored separately.
 *
 * Written unconditionally otherwise, INCLUDING to null: an LBDD run and a
 * de novo / pocket-only run report nothing, and the value left by a previous
 * SBDD round must not be read as this round's. The round number is stamped here
 * because only the page knows it, and the card says which round it came from.
 *
 * server.py has the same guard on its own copy (an epoch counter bumped by
 * _drop_ref_pred_affinity), because this page is not the only writer: the next
 * /job/<id> poll would otherwise hand the stale value straight back.
 *
 * @returns {boolean} true when the value was recorded.
 */
function _stampRefPredAffinity(ligandAtSubmit, refPred, round) {
    if (!ligandAtSubmit || state.ligandData !== ligandAtSubmit) return false;
    state.ligandData.ref_pred_affinity = (refPred && typeof refPred === 'object')
        ? { ...refPred, round }
        : null;
    return true;
}

/**
 * Forget the predicted reference affinity, and take it off the screen.
 *
 * Called when the MODEL changes under a reference that has not (a checkpoint
 * swap, a finished finetune, a recovery or restore that fell back to the base
 * checkpoint): the number is still this molecule's, but from a model the user
 * has stopped running. Also by Clear All, where the value is still true but the
 * round it is stamped with no longer exists. A change of REFERENCE does not come
 * here -- those paths replace state.ligandData wholesale, which drops the value
 * with the rest of the old molecule's data.
 *
 * Redrawing is part of the job, not the caller's. The reference card shows the
 * value, and the Affinity view draws it as a line and names the round in its
 * banner; a visible Affinity view is only re-rendered when its tab is pressed
 * (_analysisStamp), so without the redraw here the plot kept saying "by the
 * model that ran round 2" after the card beside it had gone blank.
 */
function _forgetRefPredAffinity() {
    if (!state.ligandData) return;
    state.ligandData.ref_pred_affinity = null;
    _showRefLigandCard();
    if (_activeViewerView === 'affinity' && state.generatedResults?.length) {
        showAffinityDistribution();
    }
}

/**
 * The predicted reference value for one affinity key, or null.
 *
 * `key` is always the key of whatever it is being compared against, never a
 * choice made here: the model predicts all four (pIC50/pKi/pKd/pEC50) and
 * picking one for the reference while the molecules lead with another would put
 * two different heads' numbers next to each other.
 */
function _refPredValue(key) {
    const rp = _refPredAffinity();
    return rp?.status === 'ok' ? _fin(rp.values?.[key]) : null;
}

/**
 * Which of the rounds on an affinity plot the reference prediction belongs to,
 * as an index into `rounds`, or -1 for "cannot say".
 *
 * The reference is scored once per run, by the checkpoint that ran THAT run. In
 * active learning the checkpoint changes between rounds, so a plot showing
 * rounds 1-3 is showing three models' output, and the prediction is only
 * like-for-like with one of them. Flattening every round into one count made
 * the banner compare a round-3 model's reference against round-1 molecules
 * scored by the base model, and the full-width line asserted the same thing
 * visually.
 *
 * `round` is 1-based (the label the user sees); `round.iteration` is 0-based.
 *
 * The fallback is deliberately narrow: with a single round on the plot there is
 * nothing to confuse it with, so an unstamped value (a session saved before the
 * stamp existed) still gets drawn. With several rounds, refusing to guess is the
 * only safe answer and the banner says the comparison is unavailable.
 */
function _refPredRoundIdx(rounds, refPred) {
    if (!Array.isArray(rounds) || rounds.length === 0) return -1;
    if (typeof refPred?.round === 'number') {
        const i = rounds.findIndex(r => (r.iteration ?? 0) + 1 === refPred.round);
        if (i !== -1) return i;
    }
    return rounds.length === 1 ? 0 : -1;
}

/**
 * The affinity type a card leads with: the one the list is sorted by when the
 * sort is an affinity, otherwise the first type the run produced (pIC50 first).
 */
function _leadAffKey() {
    const m = /^aff:(\w+)$/.exec(_resultsView.sort || '');
    return m ? m[1] : _resultsCtx.primary;
}

/** Inner HTML of a card's .rc-aff row ('' = no row). Other types go in the tooltip. */
function _affRowHtml(f, { force = false } = {}) {
    const main = f.aff.find(a => a.key === _leadAffKey()) || f.aff[0];
    if (!main && !force) return '';
    if (!main) return '<b class="rc-na">\u2014</b><span>n/a</span>';
    return `<b>${main.value.toFixed(2)}</b><span>${escapeHtml(main.label)}</span>`;
}

function _affTitle(f) {
    return f.aff.map(a => `${a.label} ${a.value.toFixed(2)}`).join('  \u00b7  ');
}

function _propsHtml(cells) {
    return cells.map(([k, v]) => `<span>${escapeHtml(k)}<em>${escapeHtml(v)}</em></span>`).join('');
}

// ── 2D thumbnails ──
// Same RDKit.js drawing path as the floating 2D overlay (get_svg_with_highlights),
// but drawn lazily — an IntersectionObserver draws a card only when it nears the
// viewport — and memoised by SMILES, so 500 cards cost ~a screenful of draws.
const _thumbCache = new Map();
let _thumbIO = null;

function _rgbUnit(hex) {
    return _hexToRgb(hex).map(c => Number((c / 255).toFixed(4)));
}

/**
 * RDKit's '-1' default entry does not reach elements that have a palette entry
 * of their own (C, halogens, S, P ...), so every common element is listed: all
 * of them take the stroke colour except N and O, which take two tokens.
 */
function _thumbPalette(stroke) {
    const pal = {};
    for (const z of [1, 5, 6, 9, 14, 15, 16, 17, 34, 35, 53]) pal[String(z)] = _rgbUnit(stroke);
    pal['-1'] = _rgbUnit(stroke);
    pal['7'] = _rgbUnit(PALETTE.success);
    pal['8'] = _rgbUnit(PALETTE.danger);
    return pal;
}

/** @returns {string|null} SVG markup, or null if RDKit is not ready / cannot parse. */
function _molThumbSvg(smiles, variant) {
    if (!RDKitModule || !smiles) return null;
    const key = `${variant}|${smiles}`;
    if (_thumbCache.has(key)) return _thumbCache.get(key);
    let mol = null;
    let svg = null;
    try {
        mol = RDKitModule.get_mol(smiles);
        if (mol) {
            try { mol.remove_all_hs(); } catch (e) { console.debug('remove_all_hs:', e.message); }
            // Strokes are ink (gold for reference-family cards); only N and O
            // take a colour, both from existing tokens, as in the mockup.
            const stroke = variant === 'ref' ? PALETTE.reference : PALETTE.ink;
            svg = mol.get_svg_with_highlights(JSON.stringify({
                width: 220, height: 92, bondLineWidth: 1.6, padding: 0.1,
                clearBackground: false,
                atomColourPalette: _thumbPalette(stroke),
            }));
        }
    } catch (e) {
        console.debug('Thumbnail draw failed:', e.message);
    } finally {
        if (mol) try { mol.delete(); } catch (e) { console.debug('Mol cleanup:', e.message); }
    }
    if (svg) _thumbCache.set(key, svg);
    return svg;
}

function _drawThumb(host, tries = 0) {
    if (!host || host.dataset.drawn || !host.isConnected) return;
    if (!RDKitModule) {
        // RDKit.js loads asynchronously; cards can render before it is up.
        if (tries < 40) setTimeout(() => _drawThumb(host, tries + 1), 250);
        return;
    }
    const svg = _molThumbSvg(host.dataset.smiles, host.dataset.variant || 'gen');
    if (svg) { host.innerHTML = svg; host.dataset.drawn = '1'; }
}

function _observeThumb(host) {
    if (!('IntersectionObserver' in window)) { _drawThumb(host); return; }
    if (!_thumbIO) {
        // root:null (the viewport) on purpose: at <=1024px the pane stops being
        // the scroller and the page scrolls instead; a viewport root handles both.
        _thumbIO = new IntersectionObserver((entries) => {
            for (const e of entries) {
                if (!e.isIntersecting) continue;
                _thumbIO.unobserve(e.target);
                _drawThumb(e.target);
            }
        }, { rootMargin: '240px 0px' });
    }
    _thumbIO.observe(host);
}

/**
 * The number a generated molecule is labelled with, and the one the user and
 * the plots name it by: its place in the round as generated. The array position
 * is not an identity — "Rank" replaces state.generatedResults with the round
 * re-ordered (and possibly truncated) by the server, which tags every entry
 * with _original_idx for exactly this reason, and the analysis plots keep
 * labelling by the generated position (local_idx). Without this, ranking would
 * renumber the cards and a molecule discussed as #7 would become someone else.
 */
function _resultNum(result, i) {
    return ((result?._original_idx != null) ? result._original_idx : i) + 1;
}

/** Build one ligand card. `i` indexes state.generatedResults (or the round's results when prev). */
function _buildLigandCard(result, i, opts = {}) {
    const prev = !!opts.prev;
    const num = _resultNum(result, i);
    const f = _ligandFields(result.properties);
    const card = document.createElement('div');
    card.className = prev ? 'result-card result-card-prev' : 'result-card';
    card.dataset.idx = String(i);
    if (!prev) {
        card.setAttribute('role', 'button');
        card.tabIndex = 0;
        card.onclick = (e) => {
            if (e.target.classList.contains('result-card-checkbox')) return;
            if (e.target.closest('.set-ref-btn')) return;
            showGeneratedLigand(i);
        };
    }
    const aff = _affRowHtml(f, { force: _resultsCtx.hasAff });
    const pbHtml = f.pb === null ? '' :
        `<span class="rc-pb ${f.pb ? 'pass' : 'fail'}">${f.pb ? 'PB ✓' : 'PB ✗'}</span>`;
    const haHtml = (f.pb === null && f.ha !== null) ? `<span class="rc-ha">${f.ha} HA</span>` : '';
    card.innerHTML = `
        <div class="rc-thumb" title="${escapeHtml(result.smiles || '')}">
            ${prev ? '' : `<input type="checkbox" class="result-card-checkbox save-ligand-cb" data-idx="${i}"
                   aria-label="Select ligand #${num}"
                   onchange="event.stopPropagation(); updateSaveSelectedCount()">`}
            <span class="rc-rank">#${num}</span>
            ${pbHtml}${haHtml}
            <div class="rc-draw" data-smiles="${escapeHtml(result.smiles || '')}" data-variant="gen"></div>
        </div>
        <div class="result-card-content rc-meta">
            ${aff ? `<div class="rc-aff" title="${escapeHtml(_affTitle(f))}">${aff}</div>` : ''}
            <div class="result-props rc-props">${_propsHtml(f.cells)}</div>
        </div>
        ${prev ? '' : '<button class="set-ref-btn" onclick="event.stopPropagation(); setAsReference(' + i + ')" title="Use this ligand as the new reference">Set as Reference</button>'}
    `;
    _observeThumb(card.querySelector('.rc-draw'));
    return card;
}

/** Cards of the current round, in their on-screen order. */
function _currentRoundCards() {
    const body = document.querySelector('#results-list .current-round-body');
    return body ? Array.from(body.querySelectorAll(':scope > .result-card[data-idx]')) : [];
}

// ── Toolbar: sort + show ──
let _resultsView = { sort: null, filter: 'all' };

const _SORTS = {
    // By the card's number, not its array position: after "Rank" the array is
    // the ranked order, and "generated" has to mean the generated order.
    gen: { label: 'generated', get: (r, i) => _resultNum(r, i), dir: 1 },
    qed: { label: 'QED ↓', get: r => _pick(r.properties, ['qed', 'QED']), dir: -1 },
    mw: { label: 'MW ↑', get: r => _pick(r.properties, ['mol_weight', 'MolWt']), dir: 1 },
    logp: { label: 'LogP ↑', get: r => _pick(r.properties, ['logp', 'LogP']), dir: 1 },
    tpsa: { label: 'TPSA ↑', get: r => _pick(r.properties, ['tpsa', 'TPSA']), dir: 1 },
    ha: { label: 'heavy atoms ↑', get: r => _pick(r.properties, ['num_heavy_atoms', 'NumHeavyAtoms']), dir: 1 },
};

function _sortOptions() {
    const opts = _resultsCtx.affKeys.map(k => ({
        value: `aff:${k}`, label: `${_AFFINITY_LABELS[k]} ↓`,
        get: r => _fin(r.properties?.[k]), dir: -1,
    }));
    if (_resultsCtx.hasQed) opts.push({ value: 'qed', ..._SORTS.qed });
    opts.push({ value: 'gen', ..._SORTS.gen });
    for (const k of ['mw', 'logp', 'tpsa', 'ha']) opts.push({ value: k, ..._SORTS[k] });
    return opts;
}

function _filterOptions() {
    const opts = [['all', 'All'], ['selected', 'Selected']];
    if (_resultsCtx.hasPb) opts.push(['pb', 'PB pass']);
    const ra = _refAffinity();
    if (ra && _resultsCtx.affKeys.includes(ra.key)) opts.push(['beat', `≥ reference ${ra.label}`]);
    return opts;
}

/** (Re)fill the two <select>s for the current result set, keeping a still-valid choice. */
function _populateResultsControls() {
    const sortSel = document.getElementById('results-sort');
    const filtSel = document.getElementById('results-filter');
    if (!sortSel || !filtSel) return;
    const sorts = _sortOptions();
    // Default: best predicted affinity first; else QED; else generation order.
    if (!sorts.some(o => o.value === _resultsView.sort)) _resultsView.sort = sorts[0].value;
    sortSel.innerHTML = sorts.map(o =>
        `<option value="${o.value}">${escapeHtml(o.label)}</option>`).join('');
    sortSel.value = _resultsView.sort;
    const filts = _filterOptions();
    if (!filts.some(o => o[0] === _resultsView.filter)) _resultsView.filter = 'all';
    filtSel.innerHTML = filts.map(([v, l]) => `<option value="${v}">${escapeHtml(l)}</option>`).join('');
    filtSel.value = _resultsView.filter;
}

function onResultsViewChange() {
    _resultsView.sort = document.getElementById('results-sort')?.value || _resultsView.sort;
    _resultsView.filter = document.getElementById('results-filter')?.value || 'all';
    _applyResultsView();
}

/**
 * Re-order and filter the current round's cards in the DOM. Cards keep their
 * data-idx (an index into state.generatedResults), so selection, checkboxes,
 * Set as Reference and the analysis plots are untouched by a re-sort — only
 * the visual (and tab) order changes.
 */
function _applyResultsView() {
    const cards = _currentRoundCards();
    if (cards.length === 0) return;
    const results = state.generatedResults || [];
    const spec = _sortOptions().find(o => o.value === _resultsView.sort) || _sortOptions()[0];
    const keyed = cards.map(c => {
        const idx = Number(c.dataset.idx);
        return { c, idx, v: spec.get(results[idx] || {}, idx) };
    });
    keyed.sort((a, b) => {
        // Missing values sink to the end whichever way the key runs.
        if (a.v === null && b.v === null) return a.idx - b.idx;
        if (a.v === null) return 1;
        if (b.v === null) return -1;
        return (a.v - b.v) * spec.dir || a.idx - b.idx;
    });
    // Sorting by an affinity type makes that type the card's headline number.
    const force = _resultsCtx.hasAff;
    for (const k of keyed) {
        const row = k.c.querySelector('.rc-aff');
        if (row) row.innerHTML = _affRowHtml(_ligandFields(results[k.idx]?.properties), { force });
    }
    // The reference card sits in the same grid and has to follow the same
    // headline, or the sort leaves it quoting a different affinity type from the
    // molecules it is being compared with. See _syncRefCardAff().
    _syncRefCardAff();
    const body = cards[0].parentElement;
    const frag = document.createDocumentFragment();
    keyed.forEach(k => frag.appendChild(k.c));
    body.appendChild(frag);

    const ra = _refAffinity();
    let shown = 0;
    for (const { c, idx } of keyed) {
        let ok = true;
        if (_resultsView.filter === 'selected') {
            ok = !!c.querySelector('.save-ligand-cb')?.checked;
        } else if (_resultsView.filter === 'pb') {
            ok = _ligandFields(results[idx]?.properties).pb === true;
        } else if (_resultsView.filter === 'beat' && ra) {
            const v = _fin(results[idx]?.properties?.[ra.key]);
            ok = v !== null && v >= ra.value;
        }
        c.classList.toggle('hidden', !ok);
        if (ok) shown++;
    }
    const countEl = document.getElementById('results-count');
    if (countEl) {
        const n = cards.length;
        // The topbar's Results badge already says "N"; the toolbar only speaks
        // up when a filter is hiding some (and so saves a row's worth of width).
        countEl.textContent = `${shown} of ${n}`;
        countEl.classList.toggle('hidden', shown === n);
    }
}

/** Index (into state.generatedResults) of the first card on screen, or 0. */
function _firstVisibleIdx() {
    const c = _currentRoundCards().find(el => !el.classList.contains('hidden'));
    return c ? Number(c.dataset.idx) : 0;
}

/**
 * "Compare" = the existing reference overlay: the reference at full opacity
 * with every ticked ligand drawn over it (_updateOverlayModels). No new view.
 */
function compareSelectedLigands() {
    if (!state.ligandModel) {
        showToast('No reference ligand to compare against', 'error');
        return;
    }
    if (getSelectedSaveIndices().length === 0) {
        showToast('Tick the ligands to compare first', 'error');
        return;
    }
    showReferenceLigandView();
}

function _syncCompareBtn() {
    const btn = document.getElementById('results-compare-btn');
    if (!btn) return;
    btn.disabled = !state.ligandModel || getSelectedSaveIndices().length === 0;
}

/**
 * The toolbar and the "More actions" disclosure belong to a result set. Every
 * path that clears results already hides #results-list, so follow its class
 * rather than patching each of those sites.
 */
function _initResultsPane() {
    const list = document.getElementById('results-list');
    if (!list) return;
    const sync = () => {
        const has = !list.classList.contains('hidden');
        document.getElementById('results-toolbar')?.classList.toggle('hidden', !has);
        document.getElementById('results-more')?.classList.toggle('hidden', !has);
        if (!has) {
            _thumbIO?.disconnect();
            const d = document.getElementById('results-more');
            if (d) d.open = false;
        }
    };
    new MutationObserver(sync).observe(list, { attributes: true, attributeFilter: ['class'] });
    sync();
}

// =========================================================================
// Results
// =========================================================================

async function renderResults(data) { // NOSONAR
    const placeholder = document.getElementById('results-placeholder');
    const list = document.getElementById('results-list');

    placeholder.classList.add('hidden');
    list.classList.remove('hidden');
    list.innerHTML = '';

    // Show bulk-actions section (select/save/clear controls)
    const bulkActions = document.getElementById('bulk-actions');
    if (bulkActions) bulkActions.classList.remove('hidden');

    // Show analysis section (affinity + viz buttons)
    const analysisSection = document.getElementById('analysis-section');
    if (analysisSection) analysisSection.classList.remove('hidden');

    // Refresh reference ligand card (un-highlight — generated ligand will be active)
    _showRefLigandCard();
    const refCard = document.getElementById('ref-ligand-card');
    if (refCard) refCard.classList.remove('active');

    // Track whether optimization was used (affects default H display)
    state.genUsedOptimization = data.used_optimization || false;
    state.genHsVisible = state.genUsedOptimization; // show Hs by default only if optimized

    // Show the hydrogen controls for generated ligands
    const hsControls = document.getElementById('gen-hs-controls');
    if (hsControls) hsControls.classList.remove('hidden');

    const currentIter = state.iterationIdx - 1; // just incremented
    const hasPrevRounds = state.allGeneratedResults.length > 1;

    // ── Current round header (collapsible) ──
    const currentSection = document.createElement('div');
    currentSection.className = 'current-round-section';
    {
        const hdr = document.createElement('div');
        hdr.className = 'round-header round-header-collapsible';
        const rc = _roundColor(currentIter);
        hdr.innerHTML = `<span class="round-dot" style="background:${rc.fill};border-color:${rc.line}"></span>` +
            `<span class="round-label">Round ${currentIter + 1}</span>` +
            `<span class="round-count">${data.results.length} ligand${data.results.length === 1 ? '' : 's'}</span>` +
            `<span class="round-chevron">&#x25B8;</span>`;
        const body = document.createElement('div');
        body.className = 'current-round-body';
        hdr.onclick = () => {
            const isCollapsed = hdr.classList.toggle('collapsed');
            body.classList.toggle('hidden', isCollapsed);
        };
        currentSection.appendChild(hdr);
        currentSection._body = body;
    }
    list.appendChild(currentSection);

    // ── Current round cards (interactive — for 3D viewer) ──
    const currentBody = currentSection._body;
    _syncResultsCtx(data.results);
    _thumbIO?.disconnect();
    const curFrag = document.createDocumentFragment();
    data.results.forEach((result, i) => {
        try {
            curFrag.appendChild(_buildLigandCard(result, i));
        } catch (e) {
            console.error(`Failed to render result card ${i}:`, e);
            const errCard = document.createElement('div');
            errCard.className = 'result-card result-card-error';
            errCard.innerHTML = `<div class="result-card-content"><span class="result-title">Ligand #${_resultNum(result, i)}</span><span class="muted-text">Render error</span></div>`;
            curFrag.appendChild(errCard);
        }
    });
    currentBody.appendChild(curFrag);
    currentSection.appendChild(currentBody);

    // ── Previous rounds (collapsed, expandable) ──
    if (hasPrevRounds) {
        // Insert previous rounds in reverse chronological order (newest first)
        for (let ri = state.allGeneratedResults.length - 2; ri >= 0; ri--) {
            const round = state.allGeneratedResults[ri];
            const iter = round.iteration;
            const rc = _roundColor(iter);
            const nLigs = round.results.length;

            const section = document.createElement('div');
            section.className = 'prev-round-section';

            const hdr = document.createElement('div');
            hdr.className = 'round-header round-header-collapsible collapsed';
            hdr.innerHTML = `<span class="round-dot" style="background:${rc.fill};border-color:${rc.line}"></span>` +
                `<span class="round-label">Round ${iter + 1}</span>` +
                `<span class="round-count">${nLigs} ligand${nLigs === 1 ? '' : 's'}</span>` +
                `<span class="round-chevron">&#x25B8;</span>`;
            hdr.onclick = () => {
                const body = section.querySelector('.prev-round-body');
                const isCollapsed = hdr.classList.toggle('collapsed');
                body.classList.toggle('hidden', isCollapsed);
            };
            section.appendChild(hdr);

            const body = document.createElement('div');
            body.className = 'prev-round-body hidden';
            round.results.forEach((result, j) => {
                try {
                    body.appendChild(_buildLigandCard(result, j, { prev: true }));
                } catch (e) {
                    console.error(`Failed to render prev-round card ${j}:`, e);
                    const errCard = document.createElement('div');
                    errCard.className = 'result-card result-card-prev result-card-error';
                    errCard.innerHTML = `<div class="result-card-content"><span class="result-title">Ligand #${_resultNum(result, j)}</span><span class="muted-text">Render error</span></div>`;
                    body.appendChild(errCard);
                }
            });
            section.appendChild(body);
            list.appendChild(section);
        }
    }

    // Show rank-select controls if any result has affinity data
    const hasAffinity = data.results.some(r => {
        const p = r.properties || {};
        return p.pic50 != null || p.pki != null || p.pkd != null || p.pec50 != null;
    });
    const rankControls = document.getElementById('rank-select-controls');
    if (rankControls) {
        rankControls.classList.toggle('hidden', !hasAffinity);
    }

    // Render metrics if available
    renderMetrics(data.metrics);

    // ── Restore prior cloud (awaited so it finishes before we dim the
    //    reference ligand — avoids race conditions with viewer.render()). ──
    // Substructure_inpainting: derive from selected atoms.
    // All other modes (incl. de novo): prefer worker-returned cloud, then
    //   fall back to server re-fetch.
    if (state.genMode === 'substructure_inpainting') {
        if (state.fixedAtoms.size > 0) {
            _updateSubstructurePriorCloud();
        } else {
            clearPriorCloud();
        }
    } else if (data.prior_cloud) {
        // Worker returned a cloud (all modes including de novo)
        renderPriorCloud(data.prior_cloud);
    } else {
        // Fallback: worker didn't return a cloud — re-fetch from server.
        // Await so the viewer.render() inside finishes before we dim the ref.
        await _fetchAndRenderPriorCloudPreview();
    }

    // Update save section + sync Select All toggle with fresh checkboxes
    updateSaveSection();
    updateSaveSelectedCount();

    // Toolbar: fill sort/show for this result set, then order the cards. The
    // ligand shown first is the top card on screen, not necessarily #1.
    _populateResultsControls();
    _applyResultsView();

    // ── Show first generated ligand (this also dims the reference) ──
    if (data.results.length > 0) showGeneratedLigand(_firstVisibleIdx(), { passive: true });
}

/**
 * @param {number} idx
 * @param {{passive?: boolean}} [opts]  passive = selected by the app, not by a
 *   user click (run completion, session restore, re-sort): refresh the 2D card
 *   only if it is already open instead of popping it over the 3D structure.
 */
function showGeneratedLigand(idx, opts = {}) { // NOSONAR
    if (idx < 0 || idx >= state.generatedResults.length) return;

    state.activeResultIdx = idx;
    state.activeView = 'gen';
    // Selecting a ligand is a request to look at it: the 3D canvas and the 2D
    // overlay are both hidden under an analysis tab, so return to the 3D view.
    if (_activeViewerView !== '3d') setViewerView('3d');

    // Un-highlight reference card, highlight only the clicked generated card
    const refCard = document.getElementById('ref-ligand-card');
    if (refCard) refCard.classList.remove('active');
    const resultsList = document.getElementById('results-list');
    if (resultsList) {
        // By data-idx, not DOM position: the toolbar can re-order the cards.
        resultsList.querySelectorAll('.result-card:not(.result-card-prev)').forEach((card) => {
            const on = Number(card.dataset.idx) === idx;
            card.classList.toggle('active', on);
            // A pick made from a plot or the 3D view should be visible in the grid.
            if (on && !opts.passive) card.scrollIntoView({ block: 'nearest' });
        });
    }

    const result = state.generatedResults[idx];

    try {
        // Remove previous generated model
        if (state.generatedModel !== null) {
            state.viewer.removeModel(state.generatedModel);
            state.generatedModel = null;
        }

        // Dim the reference ligand (respecting visibility toggle)
        if (state.ligandModel) {
            if (state.refLigandVisible) {
                state.viewer.setStyle(
                    { model: state.ligandModel },
                    {
                        stick: { radius: 0.1, colorscheme: 'Jmol', opacity: 0.3 },
                        sphere: { radius: 0.15, colorscheme: 'Jmol', opacity: 0.3 },
                    }
                );
            } else {
                state.viewer.setStyle({ model: state.ligandModel }, {});
            }
        }

        // Add generated ligand – pick the correct SDF based on H visibility preference
        const sdfToUse = _getGenSdf(result);
        if (sdfToUse) {
            state.generatedModel = state.viewer.addModel(sdfToUse, 'sdf');
            state.viewer.setStyle(
                { model: state.generatedModel },
                {
                    stick: { radius: 0.18, colorscheme: 'Jmol' },
                    sphere: { radius: 0.35, colorscheme: 'Jmol' },
                }
            );
        }

        // Protein visibility
        if (state.proteinModel && state.viewMode !== 'ligand') {
            // Invalidate binding-site cache when fallback ligand changes
            if (!state.ligandModel) state._cachedBindingSiteSerials = null;
            applyProteinStyle();
        }

        // Overlay models from the reference view are just hidden, not destroyed
        _updateOverlayModels();

        state.viewer.render();

        if (state.generatedModel && !state._restoringSession) {
            state.viewer.zoomTo({ model: state.generatedModel }, 300);
            state.viewer.render();
        }
    } catch (e) {
        console.error('Error displaying generated ligand:', e);
        showToast('Error displaying ligand: ' + e.message, 'error');
    }

    // Show 2D structure overlay (hide Interactions tab for LBDD)
    const _ov2d = document.getElementById('mol-2d-overlay');
    if (!opts.passive || (_ov2d && !_ov2d.classList.contains('hidden'))) {
        showMol2D(result.smiles, `Ligand #${_resultNum(result, idx)}`, result.properties, result.sdf || '');
    }
    document.getElementById('tab-interactions')?.classList.toggle('hidden', state.workflowType === 'lbdd');

    // Clear 3D interactions if showing (will re-show for new ligand if toggled)
    // Only for SBDD — LBDD has no protein so no protein-ligand interactions.
    if (state.showingInteractions) {
        clearInteractions3D();
        if (state.workflowType === 'lbdd') {
            state.showingInteractions = false;
        } else {
            showInteractions3D('both');
        }
    }

    // Lock sidebar while a generated ligand is active
    _syncSidebarLock();

}

// =========================================================================
// Reference ↔ Generated Ligand Switching
// =========================================================================

/**
 * Populate and show the reference ligand card in the right panel.
 * Called after ligand upload and after generation results.
 */
function _showRefLigandCard() { // NOSONAR
    const section = document.getElementById('ref-ligand-card-section');
    if (!section || !state.ligandData) return;
    if (state.pocketOnlyMode || state.lbddScratchMode) return;

    section.classList.remove('hidden');

    const titleEl = document.getElementById('ref-card-title');
    const badgeEl = document.getElementById('ref-card-badge');
    const smilesEl = document.getElementById('ref-card-smiles');
    const propsEl = document.getElementById('ref-card-props');
    const canvas = document.getElementById('ref-card-2d');

    // Use uploaded filename (without extension) as card title
    const rawName = document.getElementById('ligand-filename')?.textContent || '';
    const baseName = rawName.replace(/\.[^.]+$/, '') || 'Reference';
    if (titleEl) titleEl.textContent = baseName;
    const ha = document.getElementById('ligand-heavy-atoms')?.textContent || '';
    if (badgeEl) badgeEl.textContent = ha ? `${ha} HA` : '';

    // SMILES — always without explicit hydrogens
    const smiles = smilesWithoutH(document.getElementById('ligand-smiles')?.textContent) || '';
    if (smilesEl) smilesEl.textContent = smiles || '';

    // 2D structure: same lazy/cached RDKit thumbnail as the ligand cards, in the
    // reference's gold. The card sits in the first grid cell, so draw it now.
    _setCardThumb(canvas, smiles, 'ref');
    const card = document.getElementById('ref-ligand-card');
    if (card) card.title = smiles;

    // Affinity (predicted and/or experimental) and properties — only what exists.
    _syncRefCardAff();
    if (propsEl) propsEl.innerHTML = _propsHtml(_ligandFields(state.refProperties).cells);
}

/**
 * Redraw just the reference card's affinity row.
 *
 * Its own function because the row goes stale on its own, without the rest of
 * the card changing: _refCardAffHtml() leads with _leadAffKey(), which follows
 * the results sort, and changing the sort re-headlines the generated cards
 * in place (_applyResultsView) without going near the reference. Sorting by pKd
 * then left the molecules leading with pKd and the reference beside them still
 * saying pIC50 — two different heads' numbers presented as a comparison.
 * Calling the whole of _showRefLigandCard() there would redraw the thumbnail
 * too, which is the expensive part and has not changed.
 */
function _syncRefCardAff() {
    const affEl = document.getElementById('ref-card-aff');
    if (!affEl) return;
    affEl.innerHTML = _refCardAffHtml();
    affEl.classList.toggle('hidden', !affEl.innerHTML);
}

/**
 * The reference card's affinity row: the model's PREDICTION first, then the
 * EXPERIMENTAL value from the SDF, each with its own label.
 *
 * Both, never one in place of the other, and never relabelled as each other —
 * a predicted pIC50 shown as if it were the file's measured pKd would be the
 * worst outcome this feature could have. The predicted chip always names the
 * same affinity type the generated cards are leading with (_leadAffKey), so the
 * reference and the molecules beside it are the same head of the same model;
 * the other three predicted types are in its tooltip.
 *
 * The row is empty — and so hidden by `.rc-aff:empty` — until there is
 * something to say. The "n/a" placeholders are therefore gated on this session
 * having produced affinities (_resultsCtx.hasAff) or having reported on the
 * reference at all (`rp`): before the first Generate, a card with two dashes on
 * it would be asserting an absence nobody has checked yet. Afterwards the
 * placeholder carries the reason in its tooltip rather than being blank.
 */
function _refCardAffHtml() {
    const chips = [];
    const rp = _refPredAffinity();
    if (rp?.status === 'ok') {
        // The lead key, unless this prediction happens not to carry it.
        const key = _refPredValue(_leadAffKey()) !== null
            ? _leadAffKey()
            : _AFF_KEYS.find(k => _fin(rp.values?.[k]) !== null);
        const v = key ? _fin(rp.values[key]) : null;
        if (v !== null) {
            const all = _AFF_KEYS
                .filter(k => _fin(rp.values?.[k]) !== null)
                .map(k => `${_AFFINITY_LABELS[k]} ${_fin(rp.values[k]).toFixed(2)}`)
                .join('  \u00b7  ');
            chips.push({
                html: `<b>${v.toFixed(2)}</b><span>${escapeHtml(_AFFINITY_LABELS[key] || key)} pred.</span>`,
                title: 'Predicted by the model that generated'
                    + (rp.round ? ` round ${rp.round}` : ' these molecules')
                    + `: ${all}`
                    + (_fin(rp.pocket_cutoff) !== null
                        ? `. Pocket cut at ${_fin(rp.pocket_cutoff)} Å`
                        : '')
                    + '. '
                    // The honest caveat, stated rather than implied away. Same
                    // model, same pocket, same head -- but the reference is
                    // scored on the pose as uploaded (lig time 1), while a
                    // generated molecule's number is read at the last
                    // integration step of its own trajectory. The offset
                    // between those two readings is not known and nothing here
                    // corrects for it, so the tooltip tells the user to read
                    // the gap as a direction rather than a measurement.
                    + 'Scored on the uploaded pose, not at the end of a '
                    + 'generation trajectory like the molecules\' values: read '
                    + 'the gap as indicative, not calibrated.',
            });
        }
    } else if (rp?.status === 'unsupported') {
        chips.push({
            html: '<b class="rc-na">\u2014</b><span>pred. n/a</span>',
            title: 'This model does not predict affinity: the checkpoint has no '
                + 'affinity head, so there is nothing to compare against.',
        });
    } else if (rp?.status === 'failed') {
        chips.push({
            html: '<b class="rc-na">\u2014</b><span>pred. failed</span>',
            title: 'Scoring the reference failed, which did not affect the '
                + `generated molecules: ${rp.detail || 'no reason was given'}.`,
        });
    }

    const ra = _refAffinity();
    if (ra) {
        const raw = state.ligandData?.ref_affinity;
        chips.push({
            html: `<b>${ra.value.toFixed(2)}</b><span>${escapeHtml(ra.label)} exp.</span>`,
            title: `Measured, from the uploaded file's "${raw?.raw_tag}" tag`
                + (raw?.unit ? ` (${raw.assay_type} = ${raw.raw_value} ${raw.unit})` : ''),
        });
    } else if (_resultsCtx.hasAff || rp) {
        chips.push({
            html: '<b class="rc-na">\u2014</b><span>exp. n/a</span>',
            title: 'The uploaded file carries no recognised affinity tag, so this '
                + 'reference has no measured value.',
        });
    }

    return chips.map(c =>
        `<span class="rc-aff-item" title="${escapeHtml(c.title)}">${c.html}</span>`).join('');
}

/** Put a drawn thumbnail into a card's 2D slot (immediately; the card is on screen). */
function _setCardThumb(host, smiles, variant) {
    if (!host) return;
    host.innerHTML = '';
    host.dataset.smiles = smiles || '';
    host.dataset.variant = variant;
    delete host.dataset.drawn;
    if (smiles) _drawThumb(host);
}

/**
 * Show or update the "Original Ligand" card in the right panel.
 * This appears above the Reference Ligand card once the user has swapped
 * the reference via "Set as Reference" on a generated ligand.
 */
function _showOriginalLigandCard() { // NOSONAR
    const section = document.getElementById('original-ligand-card-section');
    if (!section) return;

    const orig = state.originalLigand;
    if (!orig) {
        section.classList.add('hidden');
        return;
    }
    section.classList.remove('hidden');

    const titleEl = document.getElementById('orig-card-title');
    const badgeEl = document.getElementById('orig-card-badge');
    const smilesEl = document.getElementById('orig-card-smiles');
    const propsEl = document.getElementById('orig-card-props');
    const canvas = document.getElementById('orig-card-2d');

    const baseName = (orig.filename || '').replace(/\.[^.]+$/, '') || 'Original';
    if (titleEl) titleEl.textContent = baseName;
    if (badgeEl) badgeEl.textContent = orig.num_heavy_atoms ? `${orig.num_heavy_atoms} HA` : '';

    const smiles = smilesWithoutH(orig.smiles_noH || orig.smiles) || '';
    if (smilesEl) smilesEl.textContent = smiles;

    _setCardThumb(canvas, smiles, 'ref');
    const card = document.getElementById('original-ligand-card');
    if (card) card.title = smiles;

    const ra = orig.ref_affinity;
    const affEl = document.getElementById('orig-card-aff');
    if (affEl) {
        const v = _fin(ra?.p_value);
        affEl.innerHTML = v !== null ? `<b>${v.toFixed(2)}</b><span>${escapeHtml(ra.p_label || '')} exp.</span>` : '';
        affEl.classList.toggle('hidden', !affEl.innerHTML);
    }
    if (propsEl) propsEl.innerHTML = _propsHtml(_ligandFields(orig.properties).cells);
}

/** Open 2D overlay for the original ligand. */
function showOriginalLigand2D() {
    const orig = state.originalLigand;
    if (!orig) return;
    showMol2D(orig.smiles_noH || orig.smiles, 'Original Ligand', orig.properties, orig.sdf_data || '');
}

/**
 * Restore the original ligand as the active reference.
 * Sends the original SDF to the /set-reference endpoint.
 */
async function setOriginalAsReference() {
    const orig = state.originalLigand;
    if (!orig?.sdf_data || !state.jobId) return;

    const allBtns = document.querySelectorAll('.set-ref-btn');
    allBtns.forEach(b => { b.disabled = true; });

    _beginRefChange();
    try {
        const resp = await authFetch(`${API_BASE}/set-reference/${state.jobId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sdf_data: orig.sdf_data }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();

        // Update state exactly as setAsReference does
        state.ligandData = data;
        state.ligandData._atomByIdx = new Map();
        data.atoms.forEach(a => state.ligandData._atomByIdx.set(a.idx, a));

        state.heavyAtomMap = new Map();
        let heavyIdx = 0;
        data.atoms.forEach(a => {
            if (a.atomicNum !== 1) {
                state.heavyAtomMap.set(a.idx, heavyIdx);
                heavyIdx++;
            }
        });

        state.numHeavyAtoms = data.num_heavy_atoms;
        state.refHasExplicitHs = data.has_explicit_hs || false;

        // Update ligand info card
        document.getElementById('ligand-smiles').textContent = data.smiles_noH || data.smiles || '';
        document.getElementById('ligand-heavy-atoms').textContent = data.num_heavy_atoms;
        document.getElementById('ligand-total-atoms').textContent = data.num_atoms;
        document.getElementById('ligand-filename').textContent = orig.filename || 'Original';

        // Reference affinity.
        // /set-reference re-reads the stored SDF and can lose its affinity tag;
        // the original ligand was captured with its tag, so fall back to that.
        // It is written onto ligandData so every reader sees the same value.
        state.ligandData.ref_affinity = data.ref_affinity || orig.ref_affinity || null;
        _showRefAffinity(state.ligandData.ref_affinity);

        _showNumHeavyAtomsField(data.num_heavy_atoms, 'from reference — editable');
        if (data.ref_properties) populatePropertyFilterPanel(data.ref_properties);

        // Remove existing 3D models
        if (state.generatedModel !== null) {
            state.viewer.removeModel(state.generatedModel);
            state.generatedModel = null;
        }
        _clearOverlayModels();
        if (state.ligandModel !== null) {
            state.viewer.removeModel(state.ligandModel);
            state.ligandModel = null;
        }

        renderLigand(data.sdf_data);
        state.fixedAtoms.clear();
        updateSelectionUI();
        clearAutoHighlight();

        // Switch to reference view
        state.activeView = 'ref';
        state.activeResultIdx = -1;
        _showRefLigandCard();
        const refCard = document.getElementById('ref-ligand-card');
        if (refCard) refCard.classList.add('active');
        document.querySelectorAll('.result-card:not(.ref-ligand-card)').forEach(c => c.classList.remove('active'));

        if (state.genMode === 'substructure_inpainting') {
            _updateSubstructurePriorCloud();
        } else {
            await _fetchAndRenderPriorCloudPreview();
        }

        const autoModes = ['scaffold_hopping', 'scaffold_elaboration', 'linker_inpainting', 'core_growing', 'fragment_growing'];
        if (autoModes.includes(state.genMode)) fetchAndHighlightInpaintingMask(state.genMode);

        const refSmiles = document.getElementById('ligand-smiles')?.textContent || '';
        if (refSmiles) _showRefMol2D(refSmiles);

        _syncSidebarLock();
        showToast('Original ligand restored as reference', 'success');
    } catch (e) {
        console.error('Failed to restore original as reference:', e);
        showToast('Failed to restore original ligand', 'error');
    } finally {
        _endRefChange();
        allBtns.forEach(b => { b.disabled = false; });
    }
}

/**
 * Switch the 3D viewer to show the reference ligand as full-atom.
 * Selected (checked) generated ligands are shown as transparent overlays.
 */
/** Zoom to the ligand under inspection, falling back to the whole scene. */
function _zoomToActiveLigand() {
    const model = (state.activeView === 'gen' && state.generatedModel) || state.ligandModel || state.generatedModel;
    if (model) state.viewer.zoomTo({ model }, 300);
    else state.viewer.zoomTo();
}

function showReferenceLigandView(opts = {}) {
    if (!state.ligandModel) return;
    // `quiet` = a programmatic switch (entering the Setup stage), not the user
    // asking to look at the reference: leave the active viewer tab alone and
    // do not pop the 2D overlay.
    const quiet = !!opts.quiet;
    // Under an analysis tab the 3D canvas is hidden; selecting the reference means look at it.
    if (!quiet && _activeViewerView !== '3d') setViewerView('3d');

    state.activeView = 'ref';

    // Highlight the reference card, un-highlight all generated cards
    const refCard = document.getElementById('ref-ligand-card');
    if (refCard) refCard.classList.add('active');
    document.querySelectorAll('.result-card:not(.ref-ligand-card)').forEach(c => c.classList.remove('active'));

    // Remove the currently displayed generated model
    if (state.generatedModel !== null) {
        state.viewer.removeModel(state.generatedModel);
        state.generatedModel = null;
    }
    state.activeResultIdx = -1;

    // Show reference ligand full-atom
    state.refLigandVisible = true;
    applyLigandStyleBase();

    // Show selected generated ligands as transparent overlays
    _updateOverlayModels();

    // Protein
    if (state.proteinModel && state.viewMode !== 'ligand') {
        applyProteinStyle();
    }

    state.viewer.zoomTo({ model: state.ligandModel }, 300);
    state.viewer.render();

    // Update 2D overlay: show reference SMILES
    const refSmiles = document.getElementById('ligand-smiles')?.textContent || '';
    if (refSmiles && !quiet) {
        _showRefMol2D(refSmiles);
    } else {
        closeMol2DOverlay();
    }

    // Clear/re-show interactions in reference-active mode
    if (state.showingInteractions) {
        clearInteractions3D();
        showInteractions3D('both');
    }

    // Update the eye-toggle button text
    const btn = document.getElementById('btn-hide-ligand');
    if (btn) {
        btn.textContent = 'Hide Ligand';
        btn.classList.remove('active');
    }

    // Unlock sidebar when reference is active
    _syncSidebarLock();
}

/**
 * Add/remove transparent overlay models for selected (checked) generated ligands.
 * Only shown when activeView === 'ref'.
 */
const _OVERLAY_STYLE = {
    stick: { radius: 0.1, colorscheme: 'Jmol', opacity: 0.3 },
    sphere: { radius: 0.15, colorscheme: 'Jmol', opacity: 0.3 },
};

/**
 * Overlay models are cached per result index and toggled with
 * handle visibility, so ticking a box neither re-parses nor re-adds anything.
 */
function _updateOverlayModels() {
    if (!state._overlayCache) state._overlayCache = new Map();
    const cache = state._overlayCache;
    const want = new Set(state.activeView === 'ref' ? getSelectedSaveIndices() : []);
    // Drop cached overlays whose result is gone or whose SDF changed.
    cache.forEach((e, idx) => {
        const r = state.generatedResults[idx];
        const sdf = r ? _getGenSdf(r) : null;
        if (!sdf || sdf !== e.sdf) {
            try { state.viewer.removeModel(e.model); } catch (err) { console.debug(err.message); }
            cache.delete(idx);
        }
    });
    want.forEach(idx => {
        const result = state.generatedResults[idx];
        const sdf = result ? _getGenSdf(result) : null;
        if (!sdf) return;
        let e = cache.get(idx);
        if (!e) {
            const model = state.viewer.addModel(sdf, 'sdf');
            state.viewer.setStyle({ model }, _OVERLAY_STYLE);
            e = { model, sdf };
            cache.set(idx, e);
        }
        state.viewer.setModelVisible(e.model, true);
    });
    cache.forEach((e, idx) => { if (!want.has(idx)) state.viewer.setModelVisible(e.model, false); });
    state.viewer.render();
}

// =========================================================================
// Set Generated Ligand as New Reference
// =========================================================================

/**
 * Replace the current reference ligand with a generated ligand.
 * Sends its SDF to the server, receives full ligand metadata,
 * then updates all client state exactly as a fresh upload would.
 * Previous rounds and finetuning history are preserved.
 */
async function setAsReference(idx) { // NOSONAR
    const result = state.generatedResults[idx];
    if (!result || !state.jobId) return;
    // Selecting a ligand is a request to look at it: the 3D canvas and the 2D
    // overlay are both hidden under an analysis tab, so return to the 3D view.
    if (_activeViewerView !== '3d') setViewerView('3d');

    const sdf = result.sdf_no_hs || result.sdf;
    if (!sdf) {
        showToast('No SDF data for this ligand', 'error');
        return;
    }

    // Disable button while loading
    const allBtns = document.querySelectorAll('.set-ref-btn');
    allBtns.forEach(b => { b.disabled = true; });

    _beginRefChange();
    try {
        const resp = await authFetch(`${API_BASE}/set-reference/${state.jobId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sdf_data: sdf }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();

        // Persist original ligand on first reference swap
        if (!state.originalLigand && data.original_ligand) {
            state.originalLigand = data.original_ligand;
        }

        // ── Update state exactly as uploadLigand does ──
        state.ligandData = data;
        state.ligandData._atomByIdx = new Map();
        data.atoms.forEach(a => state.ligandData._atomByIdx.set(a.idx, a));

        state.heavyAtomMap = new Map();
        let heavyIdx = 0;
        data.atoms.forEach(a => {
            if (a.atomicNum !== 1) {
                state.heavyAtomMap.set(a.idx, heavyIdx);
                heavyIdx++;
            }
        });

        state.numHeavyAtoms = data.num_heavy_atoms;
        state.refHasExplicitHs = data.has_explicit_hs || false;

        // Update ligand info card
        document.getElementById('ligand-smiles').textContent = data.smiles_noH || data.smiles || '';
        document.getElementById('ligand-heavy-atoms').textContent = data.num_heavy_atoms;
        document.getElementById('ligand-total-atoms').textContent = data.num_atoms;
        document.getElementById('ligand-filename').textContent = `Ligand #${_resultNum(result, idx)}`;

        // Reference affinity (a generated ligand has no SDF tag, so this hides the row)
        _showRefAffinity(data.ref_affinity);

        // De novo heavy atoms field
        _showNumHeavyAtomsField(data.num_heavy_atoms, 'from reference — editable');

        // Property filter panel
        if (data.ref_properties) {
            populatePropertyFilterPanel(data.ref_properties);
        }

        // Remove existing 3D ligand, generated model, and overlays
        if (state.generatedModel !== null) {
            state.viewer.removeModel(state.generatedModel);
            state.generatedModel = null;
        }
        _clearOverlayModels();
        if (state.ligandModel !== null) {
            state.viewer.removeModel(state.ligandModel);
            state.ligandModel = null;
        }

        // Render new reference in 3D
        renderLigand(data.sdf_data);

        // Reset atom selections (indices changed)
        state.fixedAtoms.clear();
        updateSelectionUI();
        clearAutoHighlight();

        // Switch to reference view
        state.activeView = 'ref';
        state.activeResultIdx = -1;
        _showOriginalLigandCard();
        _showRefLigandCard();
        const refCard = document.getElementById('ref-ligand-card');
        if (refCard) refCard.classList.add('active');
        document.querySelectorAll('.result-card:not(.ref-ligand-card):not(.original-ligand-card)').forEach(c => c.classList.remove('active'));

        // Refresh prior cloud for current gen mode
        if (state.genMode === 'substructure_inpainting') {
            _updateSubstructurePriorCloud();
        } else {
            await _fetchAndRenderPriorCloudPreview();
        }

        // Re-trigger auto-highlight for inpainting modes
        const autoModes = ['scaffold_hopping', 'scaffold_elaboration', 'linker_inpainting', 'core_growing', 'fragment_growing'];
        if (autoModes.includes(state.genMode)) {
            fetchAndHighlightInpaintingMask(state.genMode);
        }

        // Update 2D overlay
        const refSmiles = document.getElementById('ligand-smiles')?.textContent || '';
        if (refSmiles) {
            _showRefMol2D(refSmiles);
        }

        // Unlock sidebar
        _syncSidebarLock();

        showToast(`Ligand #${_resultNum(result, idx)} set as reference`, 'success');
    } catch (e) {
        console.error('Failed to set reference:', e);
        let errMsg = 'Failed to set reference';
        try {
            const p = JSON.parse(e.message);
            if (p.detail) errMsg = p.detail;
        } catch (parseErr) {
            console.debug('Error parse failed:', parseErr.message);
            if (e.message && e.message.length < 300) errMsg = e.message;
        }
        showToast(errMsg, 'error');
    } finally {
        _endRefChange();
        allBtns.forEach(b => { b.disabled = false; });
    }
}

// =========================================================================
// UI Helpers
// =========================================================================

function setBadge(type, text) {
    const badge = document.getElementById('status-badge');
    badge.className = `badge badge-${type}`;
    badge.textContent = text;
}

/** Return the appropriate status badge text based on current input state. */
function _getInputBadgeText() {
    if (state.proteinData && state.ligandData) return 'Complex loaded';
    if (state.proteinData) return 'Protein loaded';
    if (state.ligandData) return 'Ligand loaded';
    return null;
}

/**
 * Show a toast notification at the bottom of the screen.
 * Multiple simultaneous toasts stack upward automatically.
 * Returns the toast element (has a .dismiss() helper to remove early).
 */
function showToast(message, type = 'success') {
    // Cap active toasts at 5 — remove the oldest if at limit
    const existingToasts = document.querySelectorAll('.toast');
    if (existingToasts.length >= 5) {
        // The oldest that is not sticky, and only an actually-sticky one as a
        // last resort. A sticky toast is one the user has to read and act on
        // (so far: what a job recovery could not rebuild); five routine
        // successes must not be able to push it off the screen before they have.
        const oldest = Array.from(existingToasts).find(el => !el.dataset.sticky)
            || existingToasts[0];
        if (oldest._timer) clearTimeout(oldest._timer);
        oldest.remove();
    }

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    toast.dataset.toastId = String(Date.now()) + Math.random();
    document.body.appendChild(toast);

    // Stack above any existing toasts
    _repositionToasts();

    const removeToast = () => {
        toast.remove();
        _repositionToasts();
    };
    toast.dismiss = removeToast;
    const timer = setTimeout(removeToast, 3500);
    toast._timer = timer;
    return toast;
}

/**
 * A toast that stays until the user dismisses it.
 *
 * For a message that is a list of things to DO. The 3.5 s an ordinary toast
 * lasts is enough to notice a success and far too short to read "the unsaved
 * finetuned model was lost, so this session continues from the checkpoint it was
 * registered with on the landing page. The ADMET model for "logP" was lost and
 * has to be uploaded again." — and the user
 * cannot get it back, because nothing on the page records it. They would be
 * left with a page that had quietly changed under them and no idea why.
 */
function showStickyToast(message, type = 'error') {
    const text = message + '  (click to dismiss)';
    // One copy of any given sticky message. A recovery that keeps being refused
    // -- the rate limit is the realistic way -- reports once per flight, and a
    // straggler that 404s after a failed flight opens another; identical
    // instructions stacked five deep are just the same instruction, and they
    // push everything else off under the cap.
    const already = Array.from(document.querySelectorAll('.toast'))
        .find(el => el.dataset?.sticky && el.textContent === text);
    if (already) return already;
    const toast = showToast(text, type);
    if (toast._timer) clearTimeout(toast._timer);
    toast._timer = null;
    toast.dataset.sticky = '1';
    toast.style.cursor = 'pointer';
    toast.title = 'Click to dismiss';
    toast.addEventListener('click', () => toast.dismiss());
    return toast;
}

/** Reposition all visible toasts so they stack upward from the bottom. */
function _repositionToasts() {
    const toasts = Array.from(document.querySelectorAll('.toast'));
    const BASE_BOTTOM = 50;
    const GAP = 8;
    let offset = BASE_BOTTOM;
    // Oldest at the bottom, newest stacked above
    toasts.forEach(t => {
        t.style.bottom = offset + 'px';
        offset += t.offsetHeight + GAP;
    });
}

// =========================================================================
// Tooltips (custom popup from data-tooltip attribute)
// =========================================================================

function initTooltips() {
    document.querySelectorAll('.help-tooltip[data-tooltip]').forEach(el => {
        let popup = null;
        const show = () => {
            if (popup) return;
            popup = document.createElement('div');
            popup.className = 'tooltip-popup';
            popup.textContent = el.dataset.tooltip;
            document.body.appendChild(popup);
            // Position using fixed coords relative to viewport
            const rect = el.getBoundingClientRect();
            const pw = popup.offsetWidth;
            const ph = popup.offsetHeight;
            // Place above the ? icon
            let top = rect.top - ph - 10;
            let left = rect.left + rect.width / 2 - pw / 2;
            // Clamp to viewport edges
            if (left < 8) left = 8;
            if (left + pw > window.innerWidth - 8) left = window.innerWidth - pw - 8;
            if (top < 8) { top = rect.bottom + 8; } // flip below if no room above
            popup.style.top = top + 'px';
            popup.style.left = left + 'px';
            // Adjust arrow to point at the ? icon
            const arrowLeft = Math.max(10, Math.min(pw - 10, rect.left + rect.width / 2 - left));
            popup.style.setProperty('--arrow-left', arrowLeft + 'px');
        };
        const hide = () => {
            if (popup) { popup.remove(); popup = null; }
        };
        el.addEventListener('mouseenter', show);
        el.addEventListener('mouseleave', hide);
        el.addEventListener('click', (e) => {
            e.stopPropagation();
            popup ? hide() : show();
        });
    });
}

// =========================================================================
// Filter-diversity threshold toggle
// =========================================================================

function initFilterDiversityToggle() {
    const cb = document.getElementById('filter-diversity');
    const group = document.getElementById('diversity-threshold-group');
    if (cb && group) {
        cb.addEventListener('change', () => {
            group.classList.toggle('hidden', !cb.checked);
        });
    }
}

// =========================================================================
// Property filter panel toggle & population
// =========================================================================

/** All properties available for filtering, grouped by type. */
const PROPERTY_DEFS = [
    // Continuous
    { name: 'MolWt', label: 'Mol. Weight', type: 'cont', step: 1 },
    { name: 'LogP', label: 'LogP', type: 'cont', step: 0.1 },
    { name: 'TPSA', label: 'TPSA', type: 'cont', step: 1 },
    { name: 'FractionCSP3', label: 'Frac. CSP3', type: 'cont', step: 0.01 },
    // Discrete
    { name: 'NumHAcceptors', label: 'H Acceptors', type: 'disc', step: 1 },
    { name: 'NumHDonors', label: 'H Donors', type: 'disc', step: 1 },
    { name: 'NumRotatableBonds', label: 'Rot. Bonds', type: 'disc', step: 1 },
    { name: 'NumHeavyAtoms', label: 'Heavy Atoms', type: 'disc', step: 1 },
    { name: 'RingCount', label: 'Ring Count', type: 'disc', step: 1 },
    { name: 'NumAromaticRings', label: 'Arom. Rings', type: 'disc', step: 1 },
    { name: 'NumChiralCenters', label: 'Chiral Ctrs', type: 'disc', step: 1 },
    { name: 'NumHeteroatoms', label: 'Heteroatoms', type: 'disc', step: 1 },
    { name: 'NumAliphaticRings', label: 'Aliph. Rings', type: 'disc', step: 1 },
    { name: 'NumAromaticCarbocycles', label: 'Arom. Carbo.', type: 'disc', step: 1 },
    { name: 'NumAromaticHeterocycles', label: 'Arom. Hetero.', type: 'disc', step: 1 },
    { name: 'NumSaturatedCarbocycles', label: 'Sat. Carbo.', type: 'disc', step: 1 },
    { name: 'NumSaturatedHeterocycles', label: 'Sat. Hetero.', type: 'disc', step: 1 },
    { name: 'NumAliphaticCarbocycles', label: 'Aliph. Carbo.', type: 'disc', step: 1 },
    { name: 'NumAliphaticHeterocycles', label: 'Aliph. Hetero.', type: 'disc', step: 1 },
];

function initPropertyFilterToggle() {
    const cb = document.getElementById('filter-properties');
    const panel = document.getElementById('property-filter-panel');
    if (cb && panel) {
        cb.addEventListener('change', () => {
            panel.classList.toggle('hidden', !cb.checked);
        });
    }
}

/**
 * Populate the property filter panel with reference-based default ranges.
 * Called whenever the reference changes; without properties the panel is emptied,
 * because ranges around another molecule would be misleading.
 */
function populatePropertyFilterPanel(refProps) {
    const list = document.getElementById('property-filter-list');
    if (!list) return;
    list.innerHTML = '';
    if (!refProps) return;

    for (const def of PROPERTY_DEFS) {
        const refVal = _fin(refProps[def.name]);   // may come from a session file
        // Compute default ±20% range
        let defaultMin, defaultMax;
        if (refVal == null) {
            defaultMin = 0;
            defaultMax = 1;
        } else if (def.type === 'disc') {
            const delta = Math.max(1, Math.round(Math.abs(refVal) * 0.2));
            defaultMin = Math.max(0, refVal - delta);
            defaultMax = refVal + delta;
        } else {
            // continuous
            const delta = Math.abs(refVal) * 0.2;
            const minDelta = def.step * 2; // ensure minimum range
            const effectiveDelta = Math.max(delta, minDelta);
            defaultMin = Math.round((refVal - effectiveDelta) / def.step) * def.step;
            defaultMax = Math.round((refVal + effectiveDelta) / def.step) * def.step;
            // Round to reasonable precision
            defaultMin = Number.parseFloat(defaultMin.toFixed(3));
            defaultMax = Number.parseFloat(defaultMax.toFixed(3));
        }

        const row = document.createElement('div');
        row.className = 'prop-filter-row';
        row.dataset.propName = def.name;
        row.innerHTML = `
            <input type="checkbox" class="prop-cb" title="Enable ${def.label} filter">
            <span class="prop-name" title="${def.name} (ref: ${refVal == null ? 'N/A' : refVal})">${def.label}</span>
            <div class="prop-range-inputs">
                <input type="number" class="input-number prop-min" step="${def.step}" value="${defaultMin}" title="Minimum">
                <span class="prop-range-sep">–</span>
                <input type="number" class="input-number prop-max" step="${def.step}" value="${defaultMax}" title="Maximum">
            </div>
        `;

        // Toggle active state for visual feedback
        const cb = row.querySelector('.prop-cb');
        cb.addEventListener('change', () => {
            row.classList.toggle('active', cb.checked);
        });

        // Clicking the label toggles the checkbox
        const nameSpan = row.querySelector('.prop-name');
        nameSpan.addEventListener('click', () => {
            cb.checked = !cb.checked;
            cb.dispatchEvent(new Event('change'));
        });

        list.appendChild(row);
    }
}

/**
 * Build the property_filter payload array from active property filter rows.
 * Returns null if no properties are selected, otherwise array of {name, min, max}.
 */
function buildPropertyFilterPayload() {
    const cb = document.getElementById('filter-properties');
    if (!cb?.checked) return null;

    const rows = document.querySelectorAll('#property-filter-list .prop-filter-row');
    const filters = [];
    for (const row of rows) {
        const propCb = row.querySelector('.prop-cb');
        if (!propCb?.checked) continue;
        const name = row.dataset.propName;
        const minVal = row.querySelector('.prop-min')?.value;
        const maxVal = row.querySelector('.prop-max')?.value;
        filters.push({
            name,
            min: minVal === '' ? null : Number.parseFloat(minVal),
            max: maxVal === '' ? null : Number.parseFloat(maxVal),
        });
    }
    return filters.length > 0 ? filters : null;
}

// =========================================================================
// ADMET filter panel toggle & management
// =========================================================================

let _admeEntryCounter = 1;

function initAdmeFilterToggle() {
    const cb = document.getElementById('filter-adme');
    const panel = document.getElementById('adme-filter-panel');
    if (cb && panel) {
        cb.addEventListener('change', () => {
            panel.classList.toggle('hidden', !cb.checked);
        });
    }
    // Wire up model file input on the initial entry
    _wireAdmeFileInput(document.getElementById('adme-entry-0'));
}

function addAdmeEntry() {
    const container = document.getElementById('adme-filter-entries');
    if (!container) return;
    const idx = _admeEntryCounter++;
    const entry = document.createElement('div');
    entry.className = 'adme-entry';
    entry.id = `adme-entry-${idx}`;
    // The ✕ below also clears the ADMET loss record. index.html's first row
    // carries the same call on its own inline ✕ — it was added for this, because
    // without it removing that one row left `adme` in _jobRecoveredLosses and a
    // second recovery re-announced a filter that was no longer on the page. The
    // REFUSAL was right either way, since _LOSS_BLOCKS.adme re-reads the rows on
    // every request; it was the report that lied.
    entry.innerHTML = `
        <div class="adme-entry-row">
            <input type="text" class="input-text adme-name" placeholder="Property name"
                title="Name for this ADMET property (e.g. clearance, hERG)">
            <label class="btn btn-sm btn-outline adme-upload-btn">
                <span>Upload Model</span>
                <input type="file" class="adme-model-file" accept=".pt,.pth,.pkl,.joblib,.ckpt,.onnx,.bin" hidden>
            </label>
            <button type="button" class="btn btn-sm btn-outline"
                onclick="this.closest('.adme-entry').remove(); _recoveryLossFixed('adme')"
                title="Remove this filter">✕</button>
        </div>
        <div class="adme-entry-row">
            <label class="adme-range-label">Min</label>
            <input type="number" class="input-number adme-min" step="any" placeholder="—">
            <label class="adme-range-label">Max</label>
            <input type="number" class="input-number adme-max" step="any" placeholder="—">
        </div>
        <span class="adme-model-name" title="">No model selected</span>
    `;
    container.appendChild(entry);
    _wireAdmeFileInput(entry);
}

function _wireAdmeFileInput(entry) {
    if (!entry) return;
    const fileInput = entry.querySelector('.adme-model-file');
    const nameSpan = entry.querySelector('.adme-model-name');
    if (!fileInput) return;
    fileInput.addEventListener('change', async () => {
        const file = fileInput.files[0];
        if (!file) return;
        if (!state.jobId) {
            showToast('Upload a ligand first to create a job', 'error');
            return;
        }
        nameSpan.textContent = 'Uploading…';
        try {
            const formData = new FormData();
            formData.append('file', file);
            const resp = await authFetch(`${API_BASE}/upload/adme-model/${state.jobId}`, {
                method: 'POST',
                body: formData,
            });
            if (!resp.ok) throw new Error(await resp.text());
            const data = await resp.json();
            // Store the model URL on the entry element for payload construction
            entry.dataset.modelUrl = data.model_url || '';
            entry.dataset.modelFilename = data.filename || file.name;
            nameSpan.textContent = data.filename || file.name;
            nameSpan.title = data.model_url || '';
            delete entry.dataset.modelLost;
            _recoveryLossFixed('adme');
        } catch (err) {
            nameSpan.textContent = 'Upload failed';
            console.error('ADMET model upload failed:', err);
            showToast('ADMET model upload failed', 'error');
        }
    });
}

/**
 * Build the adme_filter payload array from ADMET filter entries.
 * Returns null if ADMET filtering is disabled or no entries configured.
 */
function buildAdmeFilterPayload() {
    const cb = document.getElementById('filter-adme');
    if (!cb?.checked) {
        // Switched off, so no ADMET model can reach the run. What lifts the
        // REFUSAL is _LOSS_BLOCKS.adme, which sees no adme_filter in the body;
        // this call does nothing at all while a marked row is still on the list,
        // because unresolved() correctly says the model is still missing. It is
        // here only to clear the record once the rows have gone too, and G11
        // asserts exactly that division.
        _recoveryLossFixed('adme');
        return null;
    }

    const entries = document.querySelectorAll('#adme-filter-entries .adme-entry');
    const filters = [];
    for (const entry of entries) {
        const name = entry.querySelector('.adme-name')?.value?.trim();
        if (!name) continue;
        const minVal = entry.querySelector('.adme-min')?.value;
        const maxVal = entry.querySelector('.adme-max')?.value;
        const modelFile = entry.dataset.modelFilename || null;
        filters.push({
            name,
            min: minVal === '' ? null : Number.parseFloat(minVal),
            max: maxVal === '' ? null : Number.parseFloat(maxVal),
            model_file: modelFile,
            model_url: entry.dataset.modelUrl || null,
        });
    }
    return filters.length > 0 ? filters : null;
}

// =========================================================================
// Add-noise slider toggle
// =========================================================================

function initAddNoiseToggle() {
    const cb = document.getElementById('add-noise');
    const group = document.getElementById('noise-scale-group');
    if (cb && group) {
        cb.addEventListener('change', () => {
            group.classList.toggle('hidden', !cb.checked);
        });
    }
}

// =========================================================================
// Prior center file pick handler
// =========================================================================

async function onPriorCenterFileChange(input) {
    const nameSpan = document.getElementById('prior-center-filename');
    if (nameSpan) {
        nameSpan.textContent = input.files.length > 0 ? input.files[0].name : '';
    }

    // If file was cleared — remove prior cloud & re-fetch without prior center
    if (input.files.length === 0) {
        state._uploadedPriorCenterFilename = null;
        _fetchAndRenderPriorCloudPreview();
        return;
    }

    // Upload the file immediately so the server can compute a prior-cloud preview
    if (!state.jobId) return;
    const formData = new FormData();
    formData.append('file', input.files[0]);
    try {
        const resp = await authFetch(`${API_BASE}/upload_prior_center/${state.jobId}`, {
            method: 'POST',
            body: formData,
        });
        if (!resp.ok) return;
        const data = await resp.json();
        // Store the uploaded filename for later use in generation payload
        state._uploadedPriorCenterFilename = data.filename;
        _recoveryLossFixed('priorCenter');
        // Clear any previously placed center (file takes precedence)
        state._priorPlacedCenter = null;
        _updatePriorCoordsDisplay(null);
        document.getElementById('reset-prior-pos-btn')?.classList.add('hidden');
        if (data.prior_cloud) {
            renderPriorCloud(data.prior_cloud);
        }
    } catch (e) {
        console.warn('Prior center upload/preview failed:', e);
    }
}

/**
 * Called when the grow-size input changes.
 * Re-fetches the prior-cloud preview with the new size and updates the legend.
 * Debounced to avoid server request per keystroke/spinner click.
 */
let _growSizeDebounceTimer = null;
function onGrowSizeChange() {
    // Update the inpainting legend text immediately (no server call needed)
    _updateGrowSizeLegend();

    clearTimeout(_growSizeDebounceTimer);
    _growSizeDebounceTimer = setTimeout(() => {
        if (state.genMode !== 'denovo' && state.jobId && state.ligandData) {
            _fetchAndRenderPriorCloudPreview();
        }
    }, 300);
}

/** Update the "To-be-generated" legend row with the current grow-size value. */
function _updateGrowSizeLegend() {
    if (state.genMode !== 'fragment_growing') return;
    const legend = document.getElementById('inpainting-legend');
    if (!legend) return;
    const growSize = _growSizeValue();
    // Find the second .legend-row (the "To-be-generated" row)
    const rows = legend.querySelectorAll('.legend-row');
    if (rows.length >= 2) {
        const span = rows[1].querySelector('span:last-child');
        if (span) span.textContent = `To-be-generated (${growSize} atoms)`;
    }
}

/**
 * Fetch the number of ring systems from the server and populate the dropdown.
 */
async function _fetchRingSystemCount() {
    if (!state.jobId || !state.ligandData) return;
    try {
        const resp = await authFetch(`${API_BASE}/ring-systems/${state.jobId}`);
        if (!resp.ok) return;
        const data = await resp.json();
        const n = data.num_ring_systems || 0;
        const select = document.getElementById('ring-system-index');
        if (!select) return;
        select.innerHTML = '';
        for (let i = 0; i < Math.max(n, 1); i++) {
            const opt = document.createElement('option');
            opt.value = i;
            opt.textContent = `Ring system ${i}`;
            select.appendChild(opt);
        }
        select.value = '0';
        state._ringSystemIndex = 0;
    } catch (e) {
        console.warn('Failed to fetch ring system count:', e);
    }
}

/**
 * Called when the ring system dropdown changes.
 * Re-fetches the inpainting mask with the selected ring system index.
 */
function onRingSystemIndexChange(value) {
    state._ringSystemIndex = Number.parseInt(value) || 0;
    if (state.genMode === 'core_growing' && state.ligandData && state.jobId) {
        fetchAndHighlightInpaintingMask('core_growing');
        // Update prior cloud to match the new ring system's replaced atom count
        _fetchAndRenderPriorCloudPreview();
    }
}

/**
 * Fetch a prior-cloud preview from the server and render it.
 * For fragment_growing, uses the grow_size slider value.
 * For other conditional modes, uses the reference ligand heavy atom count.
 * If the user has manually placed the cloud, re-centers the fetched cloud
 * at the user's chosen position.
 */
let _substructCloudTimeout = null;
function _debouncedSubstructurePriorCloud(delay = 200) {
    if (_substructCloudTimeout) clearTimeout(_substructCloudTimeout);
    _substructCloudTimeout = setTimeout(() => {
        _substructCloudTimeout = null;
        _updateSubstructurePriorCloud();
    }, delay);
}

let _cloudPreviewTimeout = null;
function _debouncedCloudPreview(delay = 300) {
    if (_cloudPreviewTimeout) clearTimeout(_cloudPreviewTimeout);
    _cloudPreviewTimeout = setTimeout(() => {
        _cloudPreviewTimeout = null;
        _fetchAndRenderPriorCloudPreview();
    }, delay);
}

async function _fetchAndRenderPriorCloudPreview() { // NOSONAR
    // Allow preview when we have a ligand OR are in pocket-only / scratch mode
    if (!state.jobId) return;
    if (!state.ligandData && !state.pocketOnlyMode && !state.lbddScratchMode) return;
    let cloudSize;
    if (state.genMode === 'fragment_growing') {
        cloudSize = _growSizeValue();
    } else if (_ATOM_SELECT_MODES.has(state.genMode) && state.fixedAtoms.size > 0) {
        // For ALL atom-select modes (substructure, scaffold, linker, core):
        // cloud size = number of user-selected atoms to be replaced
        cloudSize = state.fixedAtoms.size;
    } else {
        // For de novo / other modes use state.numHeavyAtoms (may come from
        // reference ligand or manual entry) or fall back to ligandData.
        cloudSize = state.numHeavyAtoms
            || state.ligandData?.num_heavy_atoms
            || _growSizeValue() || 20;
    }
    const pocketCutoff = Number.parseFloat(document.getElementById('pocket-cutoff')?.value) || 6;
    const genMode = state.genMode || 'fragment_growing';
    const ringIdx = state._ringSystemIndex || 0;
    const jobId = state.jobId;
    try {
        // Build query params
        const params = new URLSearchParams({
            grow_size: cloudSize,
            pocket_cutoff: pocketCutoff,
            anisotropic: state.anisotropicPrior,
            gen_mode: genMode,
            ring_system_index: ringIdx,
            ref_ligand_com_prior: state.refLigandComPrior,
        });

        // Include fixed atoms for modes that use atom selection
        if (_ATOM_SELECT_MODES.has(genMode) && state.fixedAtoms.size > 0) {
            const fixedArr = [...state.fixedAtoms];
            // Convert to heavy-atom indices for the server
            const heavyIndices = fixedArr
                .map(i => state.heavyAtomMap?.get(i))
                .filter(i => i !== undefined);
            if (heavyIndices.length > 0) {
                params.set('fixed_atoms', heavyIndices.join(','));
            }
        }

        // This reply describes `jobId`. If the job has changed by the time it is
        // in hand — RESET, or another session loaded — it describes nothing on
        // screen: drawing it would overwrite the new session's own cloud, and
        // state.priorCloud is saved into the next session file. Asked after
        // every await, the body download included: a large cloud takes long
        // enough on its own.
        //
        // _isCurrentJob(), not `===`: a job the server had forgotten and the
        // page re-registered mid-request is the SAME session, so the reply
        // still belongs on screen. One of the two guards of this shape in the
        // file — _loadRefProperties() is the other — and both would otherwise
        // have stayed broken for a new reason. See _isCurrentJob().
        const staleJob = () => !_isCurrentJob(jobId);
        const resp = await authFetch(
            `${API_BASE}/prior-cloud-preview/${jobId}?${params.toString()}`,
            // A session restore awaits this one (directly and through
            // renderResults) while the screen is locked, so it must not be able
            // to wait for ever. A timed-out preview just leaves the cloud
            // undrawn, which the catch below already handles.
            { signal: AbortSignal.timeout(RESTORE_REQUEST_TIMEOUT_MS) },
        );
        if (staleJob()) return;
        if (resp.ok) {
            const cloud = await resp.json();
            if (staleJob()) return;
            // Read the placed centre AFTER the awaits, never from before them:
            // during the fetch the user may have pressed "Reset position" or
            // uploaded a prior-centre file (both drop the centre, and the file
            // then takes precedence) or dragged out a new one. A centre captured
            // before would put the old coordinates back on screen and, because
            // the payload prefers a placed centre, into the next request too.
            const placedCenter = state._priorPlacedCenter;

            // If user has manually placed the cloud, shift to their chosen center
            if (placedCenter) {
                const dx = placedCenter.x - cloud.center.x;
                const dy = placedCenter.y - cloud.center.y;
                const dz = placedCenter.z - cloud.center.z;
                cloud.center = { ...placedCenter };
                cloud.points = cloud.points.map(p => ({
                    x: p.x + dx,
                    y: p.y + dy,
                    z: p.z + dz,
                }));
            }

            renderPriorCloud(cloud);

            // Restore placement UI state if center was placed
            if (placedCenter) {
                _updatePriorCoordsDisplay(placedCenter);
                const resetBtn = document.getElementById('reset-prior-pos-btn');
                if (resetBtn) resetBtn.classList.remove('hidden');
            }

        } else {
            // The centre the user placed (or a session restored) is a setting
            // the next request sends as prior_center_coords, not a property of
            // the cloud we failed to draw: clearPriorCloud() drops it, so put
            // it back with its readout. Read after the await for the same
            // reason as above — only a centre that is still current goes back,
            // one the user cleared meanwhile must stay cleared.
            const placedCenter = state._priorPlacedCenter;
            clearPriorCloud();
            if (placedCenter) {
                state._priorPlacedCenter = placedCenter;
                _updatePriorCoordsDisplay(placedCenter);
                document.getElementById('reset-prior-pos-btn')?.classList.remove('hidden');
            }
        }
    } catch (e) {
        console.warn('Prior cloud preview fetch failed:', e);
    }
}

// =========================================================================
// Two-stage workbench (set up run ↔ results)
// =========================================================================

/**
 * Action-bar state that depends on the stage and on whether results exist.
 *
 *  - primary: "Generate Ligands" for the first run; once a round exists the
 *    next run adds to it, so "Generate N more" with N = the Samples value.
 *  - secondary: "Load session" on the setup side; on the results side it is
 *    replaced by "Edit setup" (a stage switch), per the two-stage mockup.
 *
 * Never touches the primary while a run is live (it reads "Cancel Generation").
 */
function _updateActionBar() {
    const gen = document.getElementById('generate-btn');
    const load = document.getElementById('load-session-btn');
    const edit = document.getElementById('edit-setup-btn');
    const setupPane = document.getElementById('setup-pane');
    if (!gen || !setupPane) return;

    const inResults = setupPane.classList.contains('hidden');
    const hasResults = (state.generatedResults || []).length > 0;

    if (edit && load) {
        const showEdit = inResults && (hasResults || !!state._generating);
        edit.classList.toggle('hidden', !showEdit);
        load.classList.toggle('hidden', showEdit);
    }

    if (state._generating) return;
    const n = Number.parseInt(document.getElementById('n-samples')?.value, 10);
    const label = hasResults && n > 0 ? `Generate ${n} more` : 'Generate Ligands';
    gen.innerHTML = `<span class="btn-icon"></span> ${label}`;
}
// Samples is a range input in the bar: keep "Generate N more" in step with it.
document.addEventListener('input', (e) => {
    if (e.target && e.target.id === 'n-samples') _updateActionBar();
});

/**
 * Switch the right pane between its two states.
 *
 * The workbench is two panes, not three: the 3D viewer on the left and one
 * right pane that holds either the run setup or the results. Only one state
 * is in the DOM flow at a time (.hidden), and both states are the same width,
 * so the viewer pane keeps identical geometry across the switch — the
 * structure on screen must not jump when the user flips stage.
 *
 * @param {'setup'|'results'} stage
 */
function setWorkbenchStage(stage) {
    const isResults = stage === 'results';
    const setupPane = document.getElementById('setup-pane');
    const resultsPane = document.getElementById('results-panel');
    if (!setupPane || !resultsPane) return;

    setupPane.classList.toggle('hidden', isResults);
    resultsPane.classList.toggle('hidden', !isResults);

    if (!isResults) {
        // The floating 2D card describes a result / the reference the user
        // clicked in Results; it must not follow them into Set up run, where
        // it would cover the structure they are configuring against.
        closeMol2DOverlay();
        // The mask / mode / atom-selection controls describe the REFERENCE
        // ligand. While the viewer still shows a generated ligand (the state a
        // finished run leaves it in) they would be edited against the wrong
        // molecule - the ambiguity the old post-run lock existed to prevent -
        // so show the reference whenever the user is on the setup stage.
        if (state.activeView === 'gen' && state.ligandModel && !state._restoringSession) {
            showReferenceLigandView({ quiet: true });
        }
    }

    [['stage-tab-setup', !isResults], ['stage-tab-results', isResults]].forEach(([id, on]) => {
        const tab = document.getElementById(id);
        if (!tab) return;
        tab.classList.toggle('on', on);
        tab.setAttribute('aria-selected', on ? 'true' : 'false');
    });

    _updateActionBar();

    // The viewer box does not change size across the switch, but the two
    // panes can differ in scrollbar presence; a resize() is cheap insurance.
    if (state.viewer && typeof state.viewer.resize === 'function') {
        try { state.viewer.resize(); } catch (e) { /* viewer not ready yet */ }
    }
}

// =========================================================================
// Viewer sub-tabs (3D complex / chemical space / property space / affinity)
// =========================================================================

/**
 * The viewer pane's four views. `pane` is the body shown for the view, `ctl`
 * the toolbar group that becomes row 2 for it; '3d' has neither — its body is
 * the live #viewer3d canvas and its row 2 is the plain .viewer-toolbar.
 */
const VIEWER_VIEWS = {
    '3d': { tab: 'view-tab-3d', pane: null, ctl: null },
    chemspace: {
        tab: 'view-tab-chemspace', pane: 'chemspace-view', ctl: 'chemspace-controls',
        target: 'chemspace-plot', loading: 'chemspace-loading', load: () => showChemicalSpace(),
    },
    propspace: {
        tab: 'view-tab-propspace', pane: 'propspace-view', ctl: 'propspace-controls',
        target: 'propspace-grid', loading: 'propspace-loading', load: () => showPropertySpace(),
    },
    affinity: {
        tab: 'view-tab-affinity', pane: 'affinity-view', ctl: 'affinity-controls',
        target: 'affinity-plot-container', loading: 'affinity-loading', load: () => showAffinityDistribution(),
    },
};

let _activeViewerView = '3d';

/**
 * Identity of the result set an analysis plot was drawn from. A parked plot
 * whose stamp no longer matches is describing ligands that have since been
 * regenerated, re-ranked or cleared, so it must not simply be re-shown.
 *
 * @returns {string}
 */
function _analysisStamp() {
    // The plots are also filtered by the ligand checkboxes and (affinity) drawn
    // for one affinity type, so both belong to the identity of what was drawn.
    let sel = '';
    try { sel = _getSelectedOriginalIndices().join(','); } catch (e) { /* no results yet */ }
    const affType = document.getElementById('rank-affinity-type')?.value || '';
    // The reference ligand too: the Affinity and Chemical Space plots draw it as
    // a line / a point, and "Set as Reference" (or undo-reference, or picking
    // another conformer) changes none of the other four terms — same job, same
    // round, same molecules, same selection. So a parked plot was handed back on
    // the next tab press with the PREVIOUS reference's line still on it. Keyed
    // on the SMILES rather than on the drawn value, so a swap to a molecule that
    // has no affinity at all also counts as a change.
    const ref = state.ligandData?.smiles_noH || state.ligandData?.smiles || '';
    // And the reference's predicted affinity, which the Affinity view draws as a
    // second line. A checkpoint swap clears it without touching anything else
    // above, so without this term the swapped-away model's line would survive on
    // a parked plot. Status + round identifies it: the value itself only changes
    // with a Generate, which moves iterationIdx anyway.
    const rp = state.ligandData?.ref_pred_affinity;
    const refPred = rp ? `${rp.status}@${rp.round ?? ''}` : '';
    return [state.jobId || '', state.iterationIdx, (state.generatedResults || []).length,
            sel, affType, ref, refPred].join(':');
}

/** Record that `view`'s pane holds a successfully drawn plot for `stamp`. */
function _markAnalysisFresh(view, stamp) {
    const spec = VIEWER_VIEWS[view];
    const pane = spec && document.getElementById(spec.pane);
    const target = spec && document.getElementById(spec.target);
    if (!pane || !target) return;
    // An error / "nothing selected" message is not a plot: leave it unstamped
    // so the next tab press retries.
    const kids = target.children;
    if (kids.length === 0 || (kids.length === 1 && kids[0].classList.contains('modal-error'))) return;
    pane.dataset.stamp = stamp;
}

/**
 * What a view tab does when pressed.
 *
 * An analysis view that holds nothing yet — or holds a plot of a stale result
 * set — goes through its own loader (showChemicalSpace etc.), which checks
 * that there is a job to analyse, says so if there is not, and only then
 * switches the pane; so a tab press can never land the user on a blank body
 * or on last round's numbers. Otherwise the tab just switches, keeping the
 * plot and skipping the refetch.
 *
 * @param {'3d'|'chemspace'|'propspace'|'affinity'} view
 */
function selectViewerView(view) {
    const spec = VIEWER_VIEWS[view];
    if (!spec) return;
    if (view !== _activeViewerView && spec.load) {
        const loading = document.getElementById(spec.loading);
        const target = document.getElementById(spec.target);
        const pane = document.getElementById(spec.pane);
        const busy = loading && !loading.classList.contains('hidden');
        const onlyError = !!target && target.childElementCount === 1
            && target.firstElementChild.classList.contains('modal-error');
        const stale = !target || target.childElementCount === 0 || onlyError
            || !pane || pane.dataset.stamp !== _analysisStamp();
        if (!busy && stale) {
            spec.load();
            return;
        }
    }
    setViewerView(view);
}

/**
 * Switch the viewer pane's body between the 3D complex and the analysis views.
 *
 * Nothing is destroyed on the way out. #viewer3d keeps its Mol*
 * context — it is only taken out of flow by .analysis-active — and the Plotly
 * plots are likewise left mounted: every trace these views draw is SVG
 * (scatter, violin, histogram, histogram2dcontour), so a parked plot holds no
 * WebGL context and purging would only buy back DOM at the cost of a refetch
 * on every tab press.
 *
 * @param {'3d'|'chemspace'|'propspace'|'affinity'} view
 */
function setViewerView(view) {
    const spec = VIEWER_VIEWS[view];
    if (!spec) return;
    const container = document.querySelector('.viewer-container');
    if (!container) return;

    _activeViewerView = view;
    container.classList.toggle('analysis-active', view !== '3d');

    Object.entries(VIEWER_VIEWS).forEach(([key, s]) => {
        const on = key === view;
        const tab = document.getElementById(s.tab);
        if (tab) {
            tab.classList.toggle('on', on);
            tab.setAttribute('aria-selected', on ? 'true' : 'false');
        }
        if (s.pane) document.getElementById(s.pane)?.classList.toggle('hidden', !on);
        if (s.ctl) document.getElementById(s.ctl)?.classList.toggle('hidden', !on);
    });

    if (view === '3d') {
        // Back from a hidden state the canvas has stale dimensions — same
        // mechanism the stage switch uses.
        if (state.viewer && typeof state.viewer.resize === 'function') {
            try { state.viewer.resize(); state.viewer.render(); } catch (e) { /* not ready yet */ }
        }
    } else {
        // The stamp is NOT written here: it is written by each loader only
        // after its plot rendered successfully (_markAnalysisFresh).
        // A plot drawn while its pane was hidden measured 0×0; it is visible
        // now, so hand it the real box.
        resizeViewerPlots(view);
    }
}

/**
 * Re-measure the Plotly plots inside one viewer view (default: the active
 * one). Plotly does not reflow when its container changes size on its own.
 *
 * @param {string} [view]
 */
function resizeViewerPlots(view) {
    const spec = VIEWER_VIEWS[view || _activeViewerView];
    if (!spec || !spec.pane || typeof Plotly === 'undefined') return;
    const pane = document.getElementById(spec.pane);
    if (!pane || pane.classList.contains('hidden')) return;
    pane.querySelectorAll('.js-plotly-plot').forEach(el => {
        try { Plotly.Plots.resize(el); } catch (e) { console.debug('Plot resize skipped:', e.message); }
    });
}

/**
 * Empty the analysis sub-tabs and go back to the 3D complex.
 *
 * The plots are kept across tab switches, so whatever clears the generated
 * ligands has to clear them too — otherwise the next press of a view tab
 * shows a plot of results that no longer exist, and the "is this pane empty?"
 * test in selectViewerView() would skip the refetch.
 */
function resetViewerAnalysisViews() {
    Object.values(VIEWER_VIEWS).forEach(spec => {
        if (!spec.pane) return;
        const pane = document.getElementById(spec.pane);
        if (pane) {
            pane.querySelectorAll('.js-plotly-plot').forEach(el => {
                if (typeof Plotly !== 'undefined') {
                    try { Plotly.purge(el); } catch (e) { console.debug('Plot already purged:', e.message); }
                }
                // purge() leaves the marker class behind, and resizeViewerPlots
                // selects on it — strip it so a dead div is never re-measured.
                el.classList.remove('js-plotly-plot');
            });
        }
        const target = document.getElementById(spec.target);
        if (target) target.innerHTML = '';
        const loading = document.getElementById(spec.loading);
        if (loading) loading.classList.add('hidden');
        if (pane) delete pane.dataset.stamp;
    });
    const refInfo = document.getElementById('affinity-ref-info');
    if (refInfo) {
        refInfo.innerHTML = '';
        refInfo.classList.add('hidden');
    }
    setViewerView('3d');
}

// The viewer pane is flex:1, so every window resize changes its width.
(function () {
    let t = null;
    window.addEventListener('resize', () => {
        clearTimeout(t);
        t = setTimeout(() => resizeViewerPlots(), 120);
    });
})();

// =========================================================================
// Resizable right sidebar
// =========================================================================

/**
 * NOTE: the two-pane workbench has no drag handles — #panel-resize-handle and
 * #panel-resize-handle-left were removed with the three-column layout, so the
 * two blocks below bind nothing and this function is a no-op. It is kept (and
 * still called) rather than deleted so the side-pane widths stay a pure CSS
 * concern; if drag-resizing is ever wanted back, the handles are all that is
 * missing.
 */
function initResizeHandle() {
    const handle = document.getElementById('panel-resize-handle');
    const panel = document.getElementById('results-panel');
    const handleLeft = document.getElementById('panel-resize-handle-left');
    const panelLeft = document.querySelector('.panel:not(.panel-right)');
    const MIN_PANEL = 280;            // readable floor for a dragged panel
    const MIN_VIEWER = 360;           // keep in sync with .viewer-container min-width in style.css
    const HANDLE_SPACE = 10;

    // Right panel resize handle
    if (handle && panel) {
        let startX, startWidth;
        handle.addEventListener('mousedown', (e) => {
            e.preventDefault();
            startX = e.clientX;
            startWidth = panel.offsetWidth;
            handle.classList.add('active');

            const onMove = (ev) => {
                const delta = startX - ev.clientX;
                const otherW = panelLeft ? panelLeft.offsetWidth : 0;
                const maxW = window.innerWidth - otherW - MIN_VIEWER - HANDLE_SPACE;
                const newW = Math.max(MIN_PANEL, Math.min(maxW, startWidth + delta));
                panel.style.width = newW + 'px';
            };
            const onUp = () => {
                handle.classList.remove('active');
                document.removeEventListener('mousemove', onMove);
                document.removeEventListener('mouseup', onUp);
            };
            document.addEventListener('mousemove', onMove);
            document.addEventListener('mouseup', onUp);
        });
    }

    // Left panel resize handle
    if (handleLeft && panelLeft) {
        let startX, startWidth;
        handleLeft.addEventListener('mousedown', (e) => {
            e.preventDefault();
            startX = e.clientX;
            startWidth = panelLeft.offsetWidth;
            handleLeft.classList.add('active');

            const onMove = (ev) => {
                const delta = ev.clientX - startX;
                const otherW = panel ? panel.offsetWidth : 0;
                const maxW = window.innerWidth - otherW - MIN_VIEWER - HANDLE_SPACE;
                const newW = Math.max(MIN_PANEL, Math.min(maxW, startWidth + delta));
                panelLeft.style.width = newW + 'px';
            };
            const onUp = () => {
                handleLeft.classList.remove('active');
                document.removeEventListener('mousemove', onMove);
                document.removeEventListener('mouseup', onUp);
            };
            document.addEventListener('mousemove', onMove);
            document.addEventListener('mouseup', onUp);
        });
    }

    // Reset inline panel widths on viewport resize if they would cause overflow
    window.addEventListener('resize', () => {
        const vw = window.innerWidth;
        // Below the stacking breakpoint (style.css @media max-width:1024px) the
        // panels are full-width, so any dragged inline width must be cleared.
        if (vw <= 1024) {
            if (panel) panel.style.width = '';
            if (panelLeft) panelLeft.style.width = '';
            return;
        }
        const leftW = panelLeft ? panelLeft.offsetWidth : 0;
        const rightW = panel ? panel.offsetWidth : 0;
        if (leftW + rightW + HANDLE_SPACE + MIN_VIEWER > vw) {
            if (panel) panel.style.width = '';
            if (panelLeft) panelLeft.style.width = '';
        }
    });
}

// =========================================================================
// Metrics rendering
// =========================================================================

function renderMetrics(metrics) {
    const panel = document.getElementById('metrics-panel');
    const log = document.getElementById('metrics-log');
    if (!panel || !log) return;

    if (!metrics || metrics.length === 0) {
        panel.classList.add('hidden');
        return;
    }
    panel.classList.remove('hidden');
    log.innerHTML = metrics.map(m =>
        `<div class="metric-line">${escapeHtml(m)}</div>`
    ).join('');
}

function escapeHtml(text) {
    // Safe for element content and quoted attribute values.
    return String(text == null ? '' : text)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

/**
 * Return canonical SMILES with all explicit hydrogens removed.
 * Uses RDKit.js when available; falls back to the input string.
 */
function smilesWithoutH(smiles) {
    if (!smiles || !RDKitModule) return smiles || '';
    let mol = null;
    try {
        mol = RDKitModule.get_mol(smiles);
        if (!mol) return smiles;
        mol.remove_all_hs();
        return mol.get_smiles() || smiles;
    } catch (e) {
        console.debug('Canonicalization failed:', e.message);
        return smiles;
    } finally {
        if (mol) try { mol.delete(); } catch (error_) { console.debug('Mol cleanup:', error_.message); }
    }
}

// =========================================================================
// 2D molecule structure overlay (using RDKit.js client-side rendering)
// =========================================================================

/**
 * Put one ligand in the card. Everything the card shows comes from these arguments, so
 * no tab can describe another molecule.
 * @param {string} [sdf]  3D pose for the Interactions tab; default: the reference ligand
 */
function showMol2D(smiles, name, properties, sdf = state.ligandData?.sdf_data) { // NOSONAR
    _mol2DSdf = sdf || '';
    _mol2DRef = null;
    _resetInteractionDiagram();
    _renderMol2DProperties(properties);

    const overlay = document.getElementById('mol-2d-overlay');
    const canvas = document.getElementById('mol-2d-canvas');
    const smilesEl = document.getElementById('mol-2d-smiles');
    const nameEl = document.getElementById('mol-2d-name');
    if (!overlay || !canvas) return;

    if (!smiles) {
        overlay.classList.add('hidden');
        return;
    }

    // The overlay is display:none under .analysis-active; opening it means the
    // user wants to see it.
    if (_activeViewerView !== '3d') setViewerView('3d');
    overlay.classList.remove('hidden');
    if (nameEl) nameEl.textContent = name ?? '2D Structure';

    // Reset to structure tab when showing a new molecule
    switchMol2DTab('structure');

    // Render using RDKit.js (client-side, instant)
    if (RDKitModule) {
        let mol = null;
        try {
            mol = RDKitModule.get_mol(smiles);
            if (mol) {
                const svg = mol.get_svg_with_highlights(JSON.stringify({ width: 246, height: 145, minFontSize: 10 }));
                canvas.innerHTML = svg;
            } else {
                canvas.innerHTML = '<span class="muted-text">Invalid molecule</span>';
            }
        } catch (e) {
            console.debug('RDKit render failed, falling back:', e.message);
            _fallbackServerRender(smiles, canvas);
        } finally {
            if (mol) try { mol.delete(); } catch (error_) { console.debug('Mol cleanup:', error_.message); }
        }
    } else {
        _fallbackServerRender(smiles, canvas);
    }

    // SMILES — always without explicit Hs
    if (smilesEl) smilesEl.title = smilesEl.textContent = smilesWithoutH(smiles);
}

/** Put the current reference in the card. Its properties may still be on their way. */
function _showRefMol2D(smiles) {
    showMol2D(smiles, 'Reference ligand', state.refProperties);
    _mol2DRef = state.ligandData;
    _refreshRefProperties();
    _loadRefProperties();
}

function _fallbackServerRender(smiles, container) {
    // A fresh element per call: a late reply lands in one the card has already dropped.
    const card = container;
    container = document.createElement('div');
    container.innerHTML = '<span class="muted-text">Loading…</span>';
    card.replaceChildren(container);
    authFetch(`${API_BASE}/mol-image?smiles=${encodeURIComponent(smiles)}&width=246&height=145`)
        .then(resp => {
            if (!resp.ok) throw new Error('Failed');
            return resp.text();
        })
        .then(svg => { container.innerHTML = svg; })
        .catch(() => { container.innerHTML = '<span class="muted-text">Could not render</span>'; });
}

/** Hide the card because its ligand is gone or off stage. The user's own control is the title bar. */
function closeMol2DOverlay() {
    const overlay = document.getElementById('mol-2d-overlay');
    if (overlay) overlay.classList.add('hidden');
    _resetInteractionDiagram();
}

/**
 * Collapse the card to its title bar, or expand it. Only the user does this: showMol2D
 * never touches it, so a collapsed card stays collapsed while results are clicked through.
 */
function toggleMol2DCard() {
    const collapsed = document.getElementById('mol-2d-overlay').classList.toggle('collapsed');
    const btn = document.getElementById('mol-2d-toggle');
    btn.setAttribute('aria-expanded', String(!collapsed));
    btn.title = collapsed ? 'Expand card' : 'Collapse card';
}

/** Top-left grip: drag or arrow keys. The card is anchored bottom right, and CSS clamps the size. */
function initMol2DResize() {
    const overlay = document.getElementById('mol-2d-overlay');
    const grip = document.getElementById('mol-2d-resize');
    if (!overlay || !grip) return;

    const setSize = (w, h) => {
        // The diagram keeps its own size, so enlarging it leaves the other tabs compact.
        const p = overlay.classList.contains('interactions-active') ? '--diagram' : '--card';
        overlay.style.setProperty(`${p}-w`, `${w}px`);
        overlay.style.setProperty(`${p}-h`, `${h}px`);
    };
    let from = null;
    grip.addEventListener('pointerdown', (e) => {
        from = { x: e.clientX, y: e.clientY, w: overlay.offsetWidth, h: overlay.offsetHeight };
        grip.setPointerCapture(e.pointerId);
    });
    grip.addEventListener('pointermove', (e) => {
        if (from) setSize(from.w + from.x - e.clientX, from.h + from.y - e.clientY);
    });
    grip.addEventListener('lostpointercapture', () => { from = null; });
    grip.addEventListener('keydown', (e) => {
        const d = { ArrowLeft: [20, 0], ArrowRight: [-20, 0], ArrowUp: [0, 20], ArrowDown: [0, -20] }[e.key];
        if (!d) return;
        e.preventDefault();
        setSize(overlay.offsetWidth + d[0], overlay.offsetHeight + d[1]);
    });
}
initMol2DResize();

// =========================================================================
// 2D Overlay Tab Switching (Structure / Interactions / Properties)
// =========================================================================

const _MOL2D_PANES = { structure: 'mol-2d-canvas', interactions: 'mol-2d-interaction', properties: 'mol-2d-properties' };

function switchMol2DTab(tab) {
    for (const [key, pane] of Object.entries(_MOL2D_PANES)) {
        const on = key === tab;
        document.getElementById(pane).classList.toggle('hidden', !on);
        const btn = document.getElementById(`tab-${key}`);
        btn.classList.toggle('active', on);
        btn.setAttribute('aria-selected', String(on));
    }
    document.getElementById('mol-2d-info').classList.toggle('hidden', tab !== 'structure');
    document.getElementById('mol-2d-overlay').classList.toggle('interactions-active', tab === 'interactions');
    if (tab === 'interactions') _loadInteractionDiagram();
    if (tab === 'properties' && _mol2DRef) _loadRefProperties();   // tries again after a failure
}

// SDF of the ligand in the 2D card, set by showMol2D. It is sent to the server as is:
// result indices go stale as soon as a new run starts or the list is ranked.
let _mol2DSdf = '';
let _mol2DRef = null;      // state.ligandData while the card shows the reference, else null
let _diagramAbort = null;  // AbortController of the request in flight
let _diagramUrl = null;    // blob URL behind both <img> elements

/** Forget the diagram on screen and any reply still on its way. */
function _resetInteractionDiagram() {
    _diagramAbort?.abort();
    _diagramAbort = null;
    closeModal('diagram-modal');
    document.getElementById('diagram-modal-img')?.removeAttribute('src');
    const container = document.getElementById('mol-2d-interaction');
    if (container) {
        container.innerHTML = '';
        container.dataset.loaded = '';
    }
    if (_diagramUrl) URL.revokeObjectURL(_diagramUrl);
    _diagramUrl = null;
}

function _showDiagramMessage(text, isError = false) {
    const container = document.getElementById('mol-2d-interaction');
    const msg = document.createElement('p');
    msg.className = isError ? 'diagram-message is-error' : 'diagram-message';
    msg.textContent = text;
    container.replaceChildren(msg);
}

async function _loadInteractionDiagram() {
    const container = document.getElementById('mol-2d-interaction');
    if (!container || !state.jobId || container.dataset.loaded) return;

    if (!_mol2DSdf) {
        _showDiagramMessage('This ligand has no 3D pose to analyse.');
        return;
    }

    const abort = _diagramAbort = new AbortController();
    container.dataset.loaded = 'pending';
    _showDiagramMessage('Computing interactions…');
    try {
        const resp = await authFetch(`${API_BASE}/interaction-diagram/${state.jobId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sdf_data: _mol2DSdf }),
            signal: abort.signal,
        });
        const isSvg = resp.ok && (resp.headers.get('content-type') || '').includes('image/svg+xml');
        const body = isSvg ? await resp.text() : await resp.json().catch(() => ({}));
        if (abort.signal.aborted) return;   // the card has moved on
        if (isSvg) {
            _showInteractionDiagram(body);
        } else if (resp.ok && body.status === 'none') {
            _showDiagramMessage(body.message);
        } else {
            throw new Error(typeof body.detail === 'string' ? body.detail : `Server error (${resp.status})`);
        }
        container.dataset.loaded = 'true';
    } catch (e) {
        if (abort.signal.aborted) return;
        container.dataset.loaded = '';   // reopening the tab tries again
        _showDiagramMessage(`Could not show interactions. ${e.message}`, true);
    }
}

/** Show the SVG as an image: scripts and handlers never run inside an <img>. */
function _showInteractionDiagram(svg) {
    _diagramUrl = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }));
    const desc = new DOMParser().parseFromString(svg, 'image/svg+xml').querySelector('desc')?.textContent;

    const img = document.createElement('img');
    img.src = _diagramUrl;
    img.alt = desc ? `2D interaction diagram. ${desc}` : '2D interaction diagram';
    const hint = document.createElement('span');
    hint.className = 'diagram-open-hint';
    hint.textContent = 'Enlarge';
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'diagram-open';
    button.title = 'Enlarge diagram';
    button.append(img, hint);
    button.onclick = () => {
        const big = document.getElementById('diagram-modal-img');
        big.src = _diagramUrl;
        big.alt = img.alt;
        const name = document.getElementById('mol-2d-name').textContent;
        document.getElementById('diagram-modal-title').textContent = `Interactions: ${name}`;
        openModal('diagram-modal');
        document.getElementById('diagram-modal')._returnFocus = button;
        document.getElementById('diagram-modal-close').focus();
    };
    document.getElementById('mol-2d-interaction').replaceChildren(button);
}

// =========================================================================
// Save / Download Ligands
// =========================================================================

/**
 * Trigger a browser file download from in-memory string content.
 * Creates a temporary Blob URL, clicks an invisible anchor, and cleans up.
 */
function _downloadTextFile(content, filename, mimeType = 'chemical/x-mdl-sdfile') {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
}

// =========================================================================
// Session Save / Restore
// =========================================================================

function _deepCloneResults(allResults) {
    return allResults.map(round => ({
        iteration: round.iteration,
        results: round.results.map(r => ({ ...r })),
    }));
}

// ── session.generationParams: one descriptor per control ─────────────────────
// saveSession() reads this list and restoreSession() writes it back, so a
// control described here cannot be saved without being restored. `fire` names
// the event the control's own listener needs when a restore writes it: 'input'
// for the sliders whose label is drawn by one, 'change' for the two checkboxes
// that show and hide a slider group (see initAddNoiseToggle /
// initFilterDiversityToggle — resetCurrentSession() leaves both groups shown,
// so without the event an unticked box keeps its slider on screen).
// Deliberately NOT on grow-size: its listener also schedules a prior-cloud
// fetch, which would land after a restore and overwrite the cloud the session
// carries.
const _SESSION_GEN_PARAMS = [
    { key: 'nSamples', id: 'n-samples', kind: 'num', fallback: 100, fire: 'input' },
    { key: 'batchSize', id: 'batch-size', kind: 'num', fallback: 25, fire: 'input' },
    { key: 'integrationSteps', id: 'integration-steps', kind: 'num', fallback: 100, fire: 'input' },
    { key: 'pocketCutoff', id: 'pocket-cutoff', kind: 'num', fallback: 6, fire: 'input' },
    { key: 'addNoise', id: 'add-noise', kind: 'bool', fallback: true, fire: 'change' },
    { key: 'noiseScale', id: 'noise-scale', kind: 'num', fallback: 0.1, fire: 'input' },
    { key: 'sampleMolSizes', id: 'sample-mol-sizes', kind: 'bool', fallback: false },
    { key: 'filterValidUnique', id: 'filter-valid-unique', kind: 'bool', fallback: true },
    { key: 'filterCondSubstructure', id: 'filter-cond-substructure', kind: 'bool', fallback: false },
    { key: 'filterDiversity', id: 'filter-diversity', kind: 'bool', fallback: true, fire: 'change' },
    { key: 'diversityThreshold', id: 'diversity-threshold', kind: 'num', fallback: 0.8, fire: 'input' },
    { key: 'optimizeGenLigs', id: 'optimize-gen-ligs', kind: 'bool', fallback: false },
    { key: 'optimizeGenLigsHs', id: 'optimize-gen-ligs-hs', kind: 'bool', fallback: false },
    { key: 'calculatePbValid', id: 'calculate-pb-valid', kind: 'bool', fallback: false },
    { key: 'filterPbValid', id: 'filter-pb-valid', kind: 'bool', fallback: false },
    { key: 'calculateStrain', id: 'calculate-strain', kind: 'bool', fallback: false },
    // 'int': the only whole-number box, and the one control a browser lets the
    // user type out of range (min=1 max=50 are advisory on a typed number).
    // Saved by the same expression _growSizeValue() reads it with.
    { key: 'growSize', id: 'grow-size', kind: 'int', fallback: 5 },
    { key: 'lbddOptimizeMethod', id: 'lbdd-optimize-method', kind: 'str', fallback: 'uff' },
];

/**
 * A number control's value for every reader of it: the session, the request
 * payload and the labels.
 *
 * Keeps a legitimate 0 — #noise-scale has min="0", and 0 noise is what the
 * payload then sends — which `Number(v) || fallback` could not tell apart from
 * a blank box. Out-of-range values fall back instead, because #grow-size is
 * `type=number min=1 max=50` and a browser does not clamp a *typed* number: 0,
 * -3 and 999 can all sit in that box. `min`/`max` are applied only when the
 * attribute is really there — `Number(null)` is 0, so reading `min`
 * unconditionally would impose a floor of zero on every control that declares
 * none.
 *
 * What this does NOT do is make the box agree with the request: a typed 0 still
 * *shows* 0 while the run uses 5. Agreeing on the fallback is as far as reading
 * can get it; refusing the keystroke needs `min`/`max` enforcement in the
 * markup, which is not this file. (The sliders cannot go out of range at all,
 * typed or dragged: a range input clamps.)
 */
function _numFieldValue(el, fallback) {
    const raw = el?.value;
    const n = Number(raw);
    if (raw === '' || raw == null || !Number.isFinite(n)) return fallback;
    const bound = (attr, outside) => {
        const v = el.getAttribute(attr);
        return v !== null && v !== '' && Number.isFinite(Number(v)) && outside(Number(v));
    };
    if (bound('min', min => n < min) || bound('max', max => n > max)) return fallback;
    return n;
}

/**
 * The grow-size box as every reader of it must see it: a whole number of atoms,
 * within the box's own min/max. The payload, the prior-cloud preview, the
 * legend and the session all read it through here; `parseInt(...) || 5` used to
 * be copied into each, and it passed a typed -3 or 999 straight to the server
 * while the session recorded 5.
 */
function _growSizeValue() {
    return Math.trunc(_numFieldValue(document.getElementById('grow-size'), 5));
}

function _collectGenParams() {
    const out = {};
    _SESSION_GEN_PARAMS.forEach(({ key, id, kind, fallback }) => {
        const el = document.getElementById(id);
        if (kind === 'bool') out[key] = el?.checked ?? fallback;
        else if (kind === 'str') out[key] = el?.value || fallback;
        // Whole-number box: truncate as _growSizeValue() does, so the saved value
        // is exactly the one the request will carry.
        else if (kind === 'int') out[key] = Math.trunc(_numFieldValue(el, fallback));
        else out[key] = _numFieldValue(el, fallback);
    });
    return out;
}

/**
 * Write saved generation parameters onto their controls.
 * @param {Object} gp            session.generationParams (may be undefined)
 * @param {boolean} [fire=false] also fire each descriptor's `fire` event, so
 *                               slider labels and the two sub-option groups
 *                               follow the values written here
 */
function _applyGenParams(gp, fire = false) {
    if (!gp) return;
    _SESSION_GEN_PARAMS.forEach(({ key, id, kind, fire: evtName }) => {
        const el = document.getElementById(id);
        const val = gp[key];
        if (!el || val == null) return;
        if (kind === 'bool') el.checked = val;
        else el.value = val;
        if (fire && evtName) el.dispatchEvent(new Event(evtName));
    });
}

// ── session.settings: one writer per saved setting ───────────────────────────
// Each writer puts one saved setting on screen, reading the state the request
// payload reads, so the screen and the next request cannot disagree. They run
// as one step (_applySavedSettingsToDom) AFTER onModeChange(), which starts the
// mode from scratch and so reveals, clears or overwrites most of these
// controls. Every key saveSession() writes under `settings` needs an entry —
// new per-run settings belong there, and the check at the end of
// _applySavedSettingsToDom() is what makes a missing one loud.
const _SETTING_DOM_WRITERS = {
    // Chips, selection spheres and the inpainting highlight, the way toggleAtom()
    // redraws them after a manual change: onModeChange() drew all three from the
    // empty selection it had just made. With nothing saved, the highlight is the
    // server's default mask, which onModeChange() was allowed to fetch (see
    // fetchAndHighlightInpaintingMask) — leave that one alone.
    fixedAtoms: () => {
        if (!state.ligandData) return;
        updateSelectionUI();
        _rebuildAllSpheres();
        if (state.fixedAtoms.size > 0
            && state.genMode !== 'substructure_inpainting'
            && _ATOM_SELECT_MODES.has(state.genMode)) {
            _syncAutoHighlightWithSelection();
        }
    },
    // onModeChange() reveals this field for de novo but only fills it when
    // state.numHeavyAtoms is unset, which a restore has already set: without
    // this the box reads empty (or the last session's number) while the request
    // sends the saved count.
    numHeavyAtoms: () => {
        const input = document.getElementById('num-heavy-atoms');
        if (input) input.value = state.numHeavyAtoms ?? '';
        const hint = document.getElementById('num-heavy-atoms-hint');
        if (hint) hint.textContent = state.numHeavyAtoms == null ? '' : '(restored)';
    },
    // Both de novo-only flags drive the same screen; the call is idempotent.
    pocketOnlyMode: () => _applyDenovoOnlyUI(),
    lbddScratchMode: () => _applyDenovoOnlyUI(),
    // For a mode they do not apply to, onModeChange() unticks both boxes and
    // clears their state; for the modes that reveal them it writes neither box.
    // A session that predates them restores as false: unticked and off, as it was.
    anisotropicPrior: () => {
        const cb = document.getElementById('anisotropic-prior-cb');
        if (cb) cb.checked = state.anisotropicPrior;
    },
    refLigandComPrior: () => {
        const cb = document.getElementById('ref-ligand-com-prior-cb');
        if (cb) cb.checked = state.refLigandComPrior;
    },
    // DOM-only: nothing in state mirrors the seed, so this one reads the file.
    seed: (settings) => {
        const el = document.getElementById('gen-seed');
        if (el) el.value = settings.seed ?? 42;
    },
    // Saved at the top level rather than under settings, but it is a setting:
    // the readout and its reset button, for a centre the request sends as
    // prior_center_coords. Written both ways round, so a session without a
    // placed centre cannot inherit a readout from whatever ran before it.
    priorPlacedCenter: () => {
        _updatePriorCoordsDisplay(state._priorPlacedCenter);
        document.getElementById('reset-prior-pos-btn')
            ?.classList.toggle('hidden', !state._priorPlacedCenter);
    },
};

/**
 * Apply every saved setting to its control, in one step, from the state the
 * request payload reads. Call after onModeChange() during a restore.
 */
function _applySavedSettingsToDom(session) {
    const settings = session.settings || {};
    Object.values(_SETTING_DOM_WRITERS).forEach(write => write(settings));
    // onModeChange() also overwrites saved generation params (filter
    // substructure follows the mode), so re-assert that block as a whole:
    // cheaper than tracking which ones it touches today.
    _applyGenParams(session.generationParams);
    // Loud, not silent: a setting saveSession() added without a writer here
    // would otherwise show the screen one value and send the request another.
    Object.keys(settings).forEach(key => {
        if (!(key in _SETTING_DOM_WRITERS)) {
            console.warn(`Session setting "${key}" has no entry in _SETTING_DOM_WRITERS: `
                + 'the screen may disagree with the next generation request.');
        }
    });
}

/**
 * The session payload — the ONE place it is built.
 *
 * Two things send this object and they must agree about every field: saving a
 * session to a file (saveSession) and re-registering a job the server has
 * forgotten (_rematerializeJob). It was extracted here rather than copied for
 * exactly that reason — two code paths that were each supposed to agree about
 * session data and quietly drifted apart is the defect this file has produced
 * most often, and a second object literal would have been the third instance.
 *
 * It is a pure read of `state` plus two live DOM reads (the seed input and
 * _collectGenParams()), so a recovery sends the settings currently on screen,
 * which is what the user would expect of a page that never noticed anything
 * had gone wrong.
 *
 * `version: 1` is the contract POST /api/session/restore checks; it rejects
 * anything else outright.
 */
function _buildSessionPayload() {
    const session = {
        version: 1,
        savedAt: new Date().toISOString(),
        savedBy: state._currentUser || 'anonymous',
        workflow: {
            type: state.workflowType,
            baseCkptPath: _initialCkptPath,
            ckptPath: (state._alFinetuned && !state._alCheckpointSaved)
                ? _initialCkptPath
                : _selectedCkptPath,
        },
        protein: state.proteinData ? {
            filename: state.proteinData.filename,
            format: state.proteinData.format,
            pdbData: state.proteinData.pdb_data,
        } : null,
        ligand: state.ligandData ? {
            filename: state.ligandData.filename,
            sdfData: state.ligandData.sdf_data,
            smiles: state.ligandData.smiles,
            smilesNoH: state.ligandData.smiles_noH,
            hasExplicitHs: state.ligandData.has_explicit_hs,
            numAtoms: state.ligandData.num_atoms,
            numHeavyAtoms: state.ligandData.num_heavy_atoms,
            atoms: state.ligandData.atoms,
            bonds: state.ligandData.bonds,
            refProperties: state.ligandData.ref_properties,
            // Carried because the server cannot recover it: it parses this from
            // the uploaded SDF's property tags, and `sdfData` above is a mol
            // block rebuilt from the parsed molecule, which no longer has them.
            // POST /api/session/restore reads this key for exactly that reason.
            refAffinity: state.ligandData.ref_affinity || null,
            // And the PREDICTED one, for the same reason: the server cannot
            // re-derive it either (it costs a GPU forward pass, and nothing but
            // a Generate produces one), so without this a reloaded session
            // showed the experimental number next to a blank where the model's
            // own prediction had been. See _refPredAffinity().
            refPredAffinity: state.ligandData.ref_pred_affinity || null,
        } : null,
        generation: {
            genMode: state.genMode,
            genUsedOptimization: state.genUsedOptimization,
            refHasExplicitHs: state.refHasExplicitHs,
            iterationIdx: state.iterationIdx,
            activeResultIdx: state.activeResultIdx,
            allGeneratedResults: _deepCloneResults(state.allGeneratedResults),
            generatedResults: state.generatedResults,
        },
        settings: {
            fixedAtoms: Array.from(state.fixedAtoms),
            numHeavyAtoms: state.numHeavyAtoms,
            pocketOnlyMode: state.pocketOnlyMode,
            lbddScratchMode: state.lbddScratchMode,
            anisotropicPrior: state.anisotropicPrior,
            refLigandComPrior: state.refLigandComPrior,
            seed: (() => { const v = Number.parseInt(document.getElementById('gen-seed')?.value, 10); return Number.isNaN(v) ? 42 : v; })(),
        },
        viewState: {
            viewMode: state.viewMode,
            activeView: state.activeView,
            surfaceOn: state.surfaceOn,
            refLigandVisible: state.refLigandVisible,
            genHsVisible: state.genHsVisible,
            proteinFullAtom: state.proteinFullAtom,
            bindingSiteVisible: state.bindingSiteVisible,
            priorCloudVisible: state.priorCloudVisible,
        },
        generationParams: _collectGenParams(),
        originalLigand: state.originalLigand,
        priorCloud: state.priorCloud,
        priorPlacedCenter: state._priorPlacedCenter,
        activeLearning: {
            finetuned: state._alFinetuned && state._alCheckpointSaved,
            ckptPath: (state._alFinetuned && state._alCheckpointSaved) ? state._alCkptPath : null,
            round: state._alRound || 0,
        },
    };

    return session;
}

/**
 * The ligand list a saved session should put ON SCREEN.
 *
 * `generatedResults` first, the last round only as a fallback. This must be
 * character-for-character the rule POST /api/session/restore applies when it
 * rebuilds `job["results"]` (see the long comment there): the screen and the
 * server index the same list, so the save checkboxes, the active-learning
 * selection and compute-interactions' `ligand_idx` all name a different
 * molecule the moment the two rules differ. If you change one, change both.
 *
 * restoreSession() used to assign `generatedResults` and then overwrite it with
 * the last round, so a RANKED session restored from a file put the unranked
 * round on screen. At HEAD the server did the same, so the two agreed — on the
 * wrong list, silently dropping the saved ranking. The server alone preferring
 * `generatedResults` made them disagree instead, which is worse: a round
 * [A, B, C] ranked to [C, B] showed A, B, C while the server held C, B, so
 * checkbox 0 meant A and index 0 meant C.
 *
 * A session file written before this change needs nothing special. For an
 * unranked session the two keys hold the same ligands in the same order — the
 * client has one array and saves it under both — so preferring `generatedResults`
 * changes nothing. For a ranked one the file has always carried the ranked list
 * and it is only now read, so the session restores the way it was saved.
 */
function _sessionCurrentResults(gen) {
    const current = gen?.generatedResults;
    if (Array.isArray(current) && current.length > 0) return current;
    const rounds = gen?.allGeneratedResults;
    const last = Array.isArray(rounds) && rounds.length > 0 ? rounds.at(-1) : null;
    return last?.results || [];
}

/**
 * Was Rank & select in effect when this session was saved?
 *
 * NOT the same test the server makes, and deliberately so — only the list
 * SELECTION above has to match it exactly. The server asks whether any entry
 * carries rank_select()'s `_original_idx`, to decide whether to hand back
 * `results_full`; this asks that OR whether the list is shorter than the round,
 * to decide whether a button belongs on screen. rank_select() tags every entry
 * it keeps, so in practice the two agree; where they could not, the generous
 * test is the safe one here, because an unnecessary Reset button costs nothing
 * (Reset is idempotent and `results_full` is there to serve it) while a missing
 * one leaves a ranked list with no way out.
 *
 * One known consequence: /reset-rank restores `results_full` without stripping
 * the `_original_idx` tags, so a session saved AFTER a Reset still looks ranked
 * here and gets the button. Pressing it answers 400 "No rank selection to
 * reset." — untidy, not harmful, and not worth special-casing on the client
 * when the tags are the server's to clear.
 */
function _sessionIsRanked(gen) {
    const current = _sessionCurrentResults(gen);
    const rounds = gen?.allGeneratedResults;
    const last = Array.isArray(rounds) && rounds.length > 0 ? rounds.at(-1) : null;
    const round = last?.results || [];
    if (current === round || round.length === 0) return false;
    return current.length !== round.length
        || current.some(r => r?._original_idx != null);
}

function saveSession() {
    const json = JSON.stringify(_buildSessionPayload());
    const ts = new Date().toISOString().replaceAll(/[:.]/g, '-').slice(0, 19);
    _downloadTextFile(json, `priism-session-${ts}.json`, 'application/json');
    showToast('Session saved', 'success');
}

/* ==========================================================================
   Re-registering a job the server has forgotten
   --------------------------------------------------------------------------
   Driven by the one 404 that means "I no longer have that job". authFetch()
   is where that is detected for every ordinary request — see the long comment
   at the top of this file — and the two progress pollers call in here
   directly, because they opt out of the automatic retry and have a lost run
   to report as well as a job to recover.
   ========================================================================== */

// The in-flight recovery — `{ job, promise }` — shared by every request whose
// 404 overlaps it. The results panel fires several per-job requests at once, so
// concurrent 404s are the normal case and not an edge case: without this they
// would each POST /api/session/restore, create a job apiece, and leave
// state.jobId pointing at whichever happened to answer last while every other
// request had been re-addressed to a different one.
//
// `job` is recorded alongside the promise so a caller can only JOIN a flight
// that is recovering the job it was itself addressed to. Sharing the result
// across two different job ids would re-address a request to a job that never
// replaced its own — a narrow window (state.jobId would have to change between
// two requests whose 404s overlap) and a cheap thing to rule out.
//
// Cleared when it settles, so a LATER failure can start a fresh recovery; the
// _jobRecoveredFrom / _jobRecoveredTo memo at the top of this file covers the
// gap between "cleared" and "a straggler's 404 finally arrives".
let _rematerializeInFlight = null;

/**
 * Give the server back the job it forgot, and report the new job id.
 *
 * Silent when, and only when, the rebuild is FAITHFUL.
 *
 * restoreSession() takes the screen over — it resets the app, re-renders every
 * panel, transitions off the landing page, re-applies the saved mode and bumps
 * _sessionEpoch at its point of no return — because the user asked for a
 * DIFFERENT session and that is what they are owed. This function is the
 * opposite case: the session on screen is already the one being re-registered,
 * so when everything comes back there is nothing to render differently, no
 * mode to re-apply, no transition to make and nothing to tell the user. The
 * only difference between such a page and one whose job was never forgotten is
 * the job id inside its request URLs, which nothing on screen displays.
 *
 * Not everything always comes back, though, and "invisible" was the wrong goal
 * for those cases. An unsaved LoRA finetune, an uploaded prior-centre file and
 * an uploaded ADMET model all die with the job directory, and the server will
 * happily carry on without them: the next run silently uses the base
 * checkpoint, the default prior centre and no ADMET filter, and reports
 * success. Each of those used to end in a visible 404, which at least stopped
 * the user. So _repairRecoveredJob() puts back what it can, corrects the
 * screen wherever it is still claiming something that is gone, and
 * _reportRecoveryLosses() says so in one plain message. authFetch() then
 * declines to retry the requests whose result would have depended on the
 * missing piece.
 *
 * It never rejects. Every failure path returns null, because its callers are
 * `await`ed from inside authFetch() with nothing above them to catch a throw:
 * a server that is down rather than merely forgetful must not turn into an
 * unhandled rejection.
 *
 * @param {string|null} goneJobId  the job id the 404 was addressed to
 * @returns {Promise<string|null>} the new job id, or null if nothing changed
 */
/**
 * The job id that has replaced `goneJobId`, recovering it if nobody has yet.
 *
 * The memo branch is a straggler: another request already recovered from
 * exactly this job id and the page is still on the job that replaced it. The
 * `state.jobId` test is what keeps the memo from outliving its session — after
 * a reset, an upload or a restore the page is on a job this memo knows nothing
 * about, so it falls through and recovers properly.
 *
 * Both progress pollers go through this and not straight to _rematerializeJob(),
 * which answers null for a job the page has already left. A poller reaching
 * that null cannot tell "someone else recovered this a moment ago" from "the
 * session could not be registered again" — and told the user the second when
 * the first was true, which sends them off to save and reload for nothing.
 */
async function _jobIdReplacing(goneJobId) {
    if (!goneJobId) return null;
    if (goneJobId === _jobRecoveredFrom && state.jobId === _jobRecoveredTo) {
        return _jobRecoveredTo;
    }
    return _rematerializeJob(goneJobId);
}

function _rematerializeJob(goneJobId) {
    if (!goneJobId) return Promise.resolve(null);
    if (_rematerializeInFlight) {
        return _rematerializeInFlight.job === goneJobId
            ? _rematerializeInFlight.promise
            : Promise.resolve(null);
    }
    const promise = _doRematerializeJob(goneJobId)
        .finally(() => { _rematerializeInFlight = null; });
    _rematerializeInFlight = { job: goneJobId, promise };
    return promise;
}

async function _doRematerializeJob(goneJobId) {
    if (state.jobId !== goneJobId) {
        // The page has already left the job that 404'd — an upload or a restore
        // handed it a new one while that request was in flight. There is
        // nothing to recover: the request belonged to a session the page is no
        // longer in.
        console.warn('Job recovery skipped: the page has already moved to another job.');
        return null;
    }
    if (_restoreInFlight) {
        // Never during a restore. A restore owns state.jobId and the screen
        // for its whole duration, is not interruptible, and locks the UI
        // precisely so that nothing writes a job id from under it. A recovery
        // here would produce the half-applied state that lock exists for.
        console.warn('Job recovery skipped: a session restore is in flight.');
        return null;
    }

    // Which session this recovery belongs to, taken BEFORE the request and
    // checked again once it answers — the identity uploadProtein() and
    // uploadLigand() already use for the same reason. Two halves, because one
    // does not cover the other:
    //  - the epoch catches a restore that reaches its point of no return while
    //    this POST is in flight. _restoreInFlight above cannot: it is lowered
    //    in _handleSessionFileSelect()'s `finally`, so a POST that outlives the
    //    restore would find the flag down and write its job id over the
    //    restored one — the restore's is the newer and the screen is already
    //    its.
    //  - state.jobId catches everything that replaces the job WITHOUT bumping
    //    the epoch, which is every upload: uploadProtein(), /upload/molecule
    //    and _selectConformer() each assign state.jobId directly and none of
    //    them touches the epoch. An upload that lands first has given the page
    //    a job holding the user's NEW file; this recovery would put the old one
    //    back. `goneJobId` is the value to compare against — it was equal to
    //    state.jobId at the top of this function, which is checked above.
    const epoch = _sessionEpoch;

    let body;
    try {
        body = JSON.stringify(_buildSessionPayload());
    } catch (e) {
        console.warn('Job recovery skipped: could not build a session payload.', e);
        return null;
    }

    let data;
    let status = null;
    try {
        const resp = await authFetch(`${API_BASE}/api/session/restore`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body,
            // Bounded like the restore path's own requests: an unbounded wait
            // here would hold the single-flight promise open and park every
            // other 404'd request behind it for ever.
            signal: AbortSignal.timeout(RESTORE_REQUEST_TIMEOUT_MS),
            // The recovery must not be able to recover from itself. This POST
            // can legitimately fail with a 413 (a session over the server's
            // 50 MB cap) or a 404 (the route missing on an older server), and
            // either answer re-entering this function is the infinite loop.
            skipJobRecovery: true,
        });
        status = resp.status;
        if (!resp.ok) {
            _reportFailedRecovery(resp.status,
                await _errorDetail(resp, 'the server would not re-register it'));
            return null;
        }
        data = await resp.json();
    } catch (e) {
        // Server down, or the 30 s timeout fired. Swallowed on purpose — see
        // the "never rejects" note above.
        _reportFailedRecovery(null, e?.message || String(e));
        return null;
    }

    const newJobId = data?.job_id;
    if (!newJobId) {
        _reportFailedRecovery(status, 'it answered without a job id');
        return null;
    }
    // Two of the three fields /api/session/restore answers with are used:
    // `job_id` here, and `al_valid` in _repairRecoveredJob() below. `status` is
    // always the literal "restored" and says nothing.
    //
    // ref_affinity is deliberately not among them. It USED to be described here
    // as something the server re-derives from the SDF it has just written, which
    // was wrong twice over: that crawl returned None every time (sdfData is a
    // mol block, and the SD tags the affinity was read from on upload are not in
    // one), and the server has no other source for it. The payload carries the
    // page's own copy as `ligand.refAffinity` and the endpoint now stores that,
    // so the value on screen and the value the server answers
    // /affinity-distribution with are the same one — and it is the one already
    // in state.ligandData here, so there is nothing to read back.
    if (epoch !== _sessionEpoch || state.jobId !== goneJobId) {
        console.warn('Job recovery discarded: a newer session owns the page now.');
        return null;
    }
    state.jobId = newJobId;
    // state.proteinData.job_id / state.ligandData.job_id are deliberately NOT
    // updated: they are written on upload and never read back anywhere in this
    // file. Touching them would imply they mean something.
    // Set BEFORE the repair below, not after, so that _isCurrentJob() starts
    // telling the truth the instant state.jobId moves. A prior-cloud or
    // reference-properties reply landing during the repair would otherwise read
    // as stale and be dropped — and _loadRefProperties() dropping one wedges
    // the Properties tab, which is precisely the defect m1 was about.
    // What the PREVIOUS recovery of this same session never resolved, captured
    // before the memo below overwrites it.
    //
    // A second idle expiry rebuilds from the same payload, and the first repair
    // has already cleared the things it could not restore — the prior-centre
    // filename is null, the ADMET rows have no modelUrl — so the second repair
    // finds nothing to put back, reports no loss, and used to overwrite the set
    // with an empty one. The ADMET case was the bad one: the row still carried
    // its modelLost marker, the kind was gone, the payload went out with
    // model_file: null, and mol_filter.py skipped the criterion with a warning.
    // A run that silently did not filter — which is the whole thing this is for.
    //
    // Only for the same session: a memo pointing at another job describes losses
    // that are not ours to carry.
    const carriedLosses = goneJobId === _jobRecoveredTo
        ? new Map([..._jobRecoveredLosses].map(([k, msgs]) => [k, new Set(msgs)]))
        : new Map();
    _jobRecoveredFrom = goneJobId;
    _jobRecoveredTo = newJobId;
    // EVERY kind until the repair has actually finished. A straggler's 404 can
    // arrive inside that window and take the memo shortcut in authFetch(), which
    // does not wait for this function; with the previous recovery's empty set
    // still here it would retry a /generate before the re-uploaded files were
    // back. authFetch() now awaits _repairInFlight before acting on this, so the
    // cost is a wait rather than a refusal in every case it can reach — but the
    // default has to be the safe one for any path that reads it without waiting.
    _jobRecoveredLosses = new Map(
        Object.keys(_LOSS_BLOCKS).map(
            k => [k, new Set(['the session was still being rebuilt.'])],
        ),
    );
    console.info(`Job ${goneJobId} had expired on the server; re-registered as ${newJobId}.`);

    // Put back what can be put back, correct the screen where it is still
    // claiming something that is gone, and tell the user once. Awaited BEFORE
    // this returns, so the retry authFetch() is about to make — a /generate in
    // particular — sees the re-uploaded files and the real loss set.
    //
    // Published on _repairInFlight for the length of it, so that a run-starting
    // request issued DURING the repair waits instead of racing it (authFetch()
    // explains what that race cost). Wrapped so the promise always resolves and
    // always clears the barrier: a throw in here must not leave every later
    // Generate waiting on a promise that never settles.
    let losses = [];
    const repair = (async () => {
        try {
            losses = await _repairRecoveredJob(goneJobId, newJobId, data);
        } catch (e) {
            console.error('Job repair failed outright:', e);
            // Unknown cause, so assume the worst: every kind is lost.
            losses = Object.keys(_LOSS_BLOCKS).map(kind => ({
                kind,
                message: 'part of the session could not be rebuilt on the server.',
            }));
        }
    })();
    _repairInFlight = repair;
    try {
        await repair;
    } finally {
        _repairInFlight = null;
    }
    // Carried and fresh UNIONED per kind, never one replacing the other. Two
    // ADMET models lost in the same recovery are two sentences under `adme`, and
    // a carried sentence for a model that is still missing survives a fresh
    // report about a different one.
    _jobRecoveredLosses = new Map(carriedLosses);
    for (const { kind, message } of losses) {
        if (!_jobRecoveredLosses.has(kind)) _jobRecoveredLosses.set(kind, new Set());
        _jobRecoveredLosses.get(kind).add(message);
    }
    // Reported together, and not only the new ones: a carried-over loss is still
    // true, and the toast that announced it the first time may well have been
    // dismissed. showStickyToast() drops an exact duplicate, so saying it again
    // costs nothing when it is still on screen.
    _reportRecoveryLosses(_outstandingLossReport());
    return newJobId;
}

/**
 * Rebuild the parts of a recovered job that POST /api/session/restore cannot,
 * and name whatever is left over.
 *
 * The session payload carries the protein, the ligand and every generated
 * round, so those come back exactly. Three things do not travel in it and died
 * with the job's upload directory; each is dealt with here, and each that
 * cannot be is returned as a sentence for the user.
 *
 * @returns {Promise<{kind: string, message: string}[]>} one entry per thing that
 *   is gone: `kind` is a _LOSS_BLOCKS key, so that only the runs it really
 *   affects are refused, and `message` is a plain sentence for the user.
 */
async function _repairRecoveredJob(goneJobId, newJobId, data) {
    const losses = [];

    // ── 1. An unsaved LoRA finetune ──
    // _buildSessionPayload sends activeLearning.ckptPath only for a finetune
    // the user has SAVED; an unsaved one lives at finetuned_last.ckpt inside
    // the job directory, so it is already deleted and the payload sends null.
    // The server answers al_valid: false and the recovered job's
    // finetuned_ckpt_path is None — the next round would come from the base
    // checkpoint while the model card still read "LoRA-finetuned (Round N)",
    // and the next AL round would restart from base with the chain broken.
    //
    // Checked against state._alFinetuned, not against al_valid alone: a page
    // that never finetuned also gets al_valid: false, and has lost nothing.
    // `=== false`, so a server too old to send the field at all says nothing
    // rather than clearing a finetune that may well still be there.
    if (state._alFinetuned && data?.al_valid === false) {
        state._alFinetuned = false;
        state._alCkptPath = null;
        state._alCheckpointSaved = false;
        // The round counter as well. The finetuning CHAIN is what broke, not
        // just the latest link: the next round starts from the registered
        // checkpoint,
        // so it is round 1 again. Left at 2, _pollActiveLearning()'s
        // `state._alRound = (state._alRound || 0) + 1` made the next card read
        // "LoRA-finetuned (Round 3)" for a model that had been finetuned once.
        // This is the same four-plus-one reset confirmLoadCheckpoint() does when
        // the user switches model by hand, and for the same reason.
        state._alRound = 0;
        // _selectedCkptPath too: _updateModelCard() falls back to it once
        // _alFinetuned is down, and it still points at the dead
        // finetuned_last.ckpt, and _initialCkptPath is what the payload sent as
        // workflow.ckptPath and therefore what the recovered job will actually
        // run, so the card and the server agree again.
        _selectedCkptPath = _initialCkptPath;
        // The one writer of the card, as it is everywhere else. This is the
        // part the user keeps: the card stops claiming a model that is gone.
        _updateModelCard();
        // Same reason the model card is rewritten: the reference's predicted
        // affinity came from the finetuned model that is gone, and the next
        // round will come from the base checkpoint instead. A manual swap clears
        // it (confirmLoadCheckpoint) precisely so no number is attributed to a
        // model that is not running; a recovery that falls back to base must not
        // be the one path that keeps it. The loss itself is already reported
        // below, so there is nothing extra to say.
        _forgetRefPredAffinity();
        losses.push({
            kind: 'finetune',
            message: 'the unsaved finetuned model was lost, so this session '
                + 'continues from the checkpoint it was registered with on the '
                + 'landing page — if you swapped checkpoints after that, the swap '
                + 'is undone too. The model card now shows what will be used.',
        });
    }

    // ── 2. The conformer list (LBDD from SMILES) ──
    // Computed server-side by /generate-conformers and held only in the job;
    // the session payload has no `conformers`. The new job has none, so
    // /select-conformer answers 400 "No conformers generated for this job".
    // Drop the id rather than leave the grid looking live — _selectConformer()
    // reads it and says so plainly.
    //
    // ONLY the job that has this moment expired. Widening it to "any id that is
    // not the new job's" was a mistake: _conformerJobId is never cleared after
    // an upload or after a conformer is picked, so a stale id is the ordinary
    // state of any session that ever used the SMILES path, and reporting it made
    // every such recovery look lossy. _selectConformer()'s own guard already
    // refuses a stale grid with a message of its own, so nothing is silently
    // wrong in that case — there is simply nothing to announce.
    if (state._conformerJobId === goneJobId) {
        state._conformerJobId = null;
        losses.push({
            kind: 'conformers',
            message: 'the conformer list was lost, so picking a different conformer '
                + 'needs them generated again from the SMILES.',
        });
    }

    // ── 3 and 4. Uploaded files, which the client still holds ──
    const priorLoss = await _reuploadPriorCenterFile(newJobId);
    if (priorLoss) losses.push(priorLoss);
    losses.push(...await _reuploadAdmeModels(newJobId));

    return losses;
}

/**
 * Re-upload the fragment-growing prior-centre file into the recovered job.
 *
 * The client DOES still hold the bytes: `#prior-center-file` is a live
 * `<input type="file">` and nothing clears its `files` list after the upload,
 * so the same File object can simply be sent again. That is the faithful
 * outcome and the common one.
 *
 * Without it the failure is silent in the worst way: the filename rides along
 * on the retried /generate body, _resolve_prior_center() finds no such file in
 * the new job directory and returns (None, None) with no error at all, and
 * fragment growing quietly uses the default centre.
 *
 * Hand-placed coordinates are not affected — state._priorPlacedCenter travels
 * in the request body as numbers and takes priority over the file anyway.
 *
 * @returns {Promise<{kind: string, message: string}|null>} null when there was
 *   nothing to do or it was put back.
 */
async function _reuploadPriorCenterFile(newJobId) {
    if (!state._uploadedPriorCenterFilename) return null;
    const input = document.getElementById('prior-center-file');
    const file = input?.files?.[0];
    if (file) {
        try {
            const formData = new FormData();
            formData.append('file', file);
            const resp = await authFetch(`${API_BASE}/upload_prior_center/${newJobId}`, {
                method: 'POST',
                body: formData,
                // Its own failure must not start another recovery.
                skipJobRecovery: true,
                // Bounded, like the restore POST itself. Without it a server
                // that accepts the connection and then stalls leaves this
                // await pending for ever, and with it the repair, the
                // _repairInFlight barrier every later run-starting request now
                // waits on, and the loss report the user needs in order to act.
                // Same 30 s the restore POST uses, which already carries bodies
                // this size.
                signal: AbortSignal.timeout(RESTORE_REQUEST_TIMEOUT_MS),
            });
            if (resp.ok) {
                const up = await resp.json();
                // Same name in, same name out, so the filename already in the
                // retried /generate body still resolves. Re-read it anyway
                // rather than assume. The preview cloud in the reply is
                // ignored: the one on screen is the same cloud, and redrawing
                // it is exactly the kind of visible churn this path avoids.
                state._uploadedPriorCenterFilename = up.filename
                    || state._uploadedPriorCenterFilename;
                return null;
            }
        } catch (e) {
            console.warn('Prior-centre re-upload failed:', e?.message || e);
        }
    }
    // Could not put it back. Clear the name so the server is never handed a
    // filename it cannot honour, and blank the label that is still showing it.
    state._uploadedPriorCenterFilename = null;
    const nameSpan = document.getElementById('prior-center-filename');
    if (nameSpan) nameSpan.textContent = '';
    // The input's own value too, and this is not tidying. The file is still
    // selected in it, so whether re-picking that same file fires `change` — the
    // only thing that would upload it again — is up to the browser; clearing
    // the value makes the next pick a genuine change in every browser, and
    // stops the input from claiming a file the server does not have.
    if (input) input.value = '';
    return {
        kind: 'priorCenter',
        message: 'the uploaded prior-centre file was lost and has to be chosen again.',
    };
}

/**
 * Re-upload every ADMET model into the recovered job.
 *
 * Same shape as the prior centre, and the bytes are likewise still here:
 * each `.adme-entry` keeps its own live `.adme-model-file` input. What makes
 * this one worth repairing rather than merely reporting is where the reference
 * lives — `entry.dataset.modelUrl` is a /files/{job_id}/... URL built at upload
 * time, so it points into the deleted directory.
 *
 * What follows from that is worse than it sounds, and worth being exact about:
 * worker.py's failed download only logs a warning and leaves `model_file` as
 * the bare filename it came in as (it rewrites it to an absolute path only on
 * success), so ADMEFilter._load_model() then raises
 * `FileNotFoundError: ADME model not found: <bare filename>`. The run does NOT
 * proceed without the filter — it dies, with an error about a file the user
 * never named, from a filter they did not touch. (worker.py is not ours to
 * change; this is the client side of it.)
 *
 * A successful re-upload returns a URL under the new job id, and
 * _bodyWithJobId() rewrites the copy already serialised into the retried
 * /generate body to match.
 */
async function _reuploadAdmeModels(newJobId) {
    const losses = [];
    const entries = document.querySelectorAll('#adme-filter-entries .adme-entry');
    for (const entry of entries) {
        if (!entry.dataset.modelUrl) continue;      // no model on this filter
        const file = entry.querySelector('.adme-model-file')?.files?.[0];
        let ok = false;
        if (file) {
            try {
                const formData = new FormData();
                formData.append('file', file);
                const resp = await authFetch(`${API_BASE}/upload/adme-model/${newJobId}`, {
                    method: 'POST',
                    body: formData,
                    skipJobRecovery: true,
                    // Bounded for the reason the prior-centre upload above
                    // spells out, and it matters more here: this loop is
                    // sequential, so one stalled model would hold up every
                    // model after it as well.
                    signal: AbortSignal.timeout(RESTORE_REQUEST_TIMEOUT_MS),
                });
                if (resp.ok) {
                    const up = await resp.json();
                    entry.dataset.modelUrl = up.model_url || '';
                    entry.dataset.modelFilename = up.filename || entry.dataset.modelFilename;
                    ok = !!entry.dataset.modelUrl;
                }
            } catch (e) {
                console.warn('ADMET model re-upload failed:', e?.message || e);
            }
        }
        if (!ok) {
            // The name the user typed into this row. Quoting a placeholder read
            // badly when there is none — `the ADMET model for "a property"` — and
            // an unnamed row cannot reach a run anyway, because
            // buildAdmeFilterPayload() skips a filter with no name (and so does
            // _lostAdmeNames(), so this loss will never refuse one). It is still
            // worth reporting, so it has to be a sentence.
            const name = entry.querySelector('.adme-name')?.value?.trim();
            // Clear both, so buildAdmeFilterPayload() stops sending a reference
            // to a file that is gone, and the row stops naming it. The filter
            // itself stays on the list with no model, which is the same shape a
            // filter has before a model is ever picked.
            delete entry.dataset.modelUrl;
            delete entry.dataset.modelFilename;
            // Marked, so _recoveryLossFixed('adme') can tell one re-uploaded
            // model from all of them.
            entry.dataset.modelLost = '1';
            // And the input, so that re-picking the same model file is a real
            // change event in every browser — see the prior-centre path.
            const fileInput = entry.querySelector('.adme-model-file');
            if (fileInput) fileInput.value = '';
            const nameSpan = entry.querySelector('.adme-model-name');
            if (nameSpan) {
                nameSpan.textContent = 'No model selected';
                nameSpan.title = '';
            }
            losses.push({
                kind: 'adme',
                message: name
                    ? `the ADMET model for "${name}" was lost and has to be uploaded again.`
                    : 'the ADMET model on the unnamed filter row was lost and has to '
                      + 'be uploaded again.',
            });
        }
    }
    return losses;
}

/**
 * Say that a recovery FAILED, and say which kind of failure it was.
 *
 * Returning null in silence was defensible while the only way to get here was a
 * server that had gone away — the caller's own 404 was then the honest answer
 * and the user had bigger problems. POST /api/session/restore is now rate
 * limited (ten a minute, like every other job-creating endpoint), and that
 * limit is reachable in ordinary use, because app.js POSTs it by itself on any
 * "Job not found". A user who hit it got a bare 404 and an empty console.
 *
 * 429 is worth its own sentence because it is the one case that fixes itself:
 * waiting is the whole remedy, and telling someone to save and reload instead
 * would throw away a session that was never in danger.
 *
 * Does NOT touch _jobRecoveredFrom/_jobRecoveredTo or _jobRecoveredLosses.
 * Nothing was recovered, so there is no memo to set and nothing was lost — the
 * page is still on the job it was on, and the caller returns null, which every
 * caller already handles. The no-throw contract is unchanged: this only warns
 * and shows a toast.
 */
function _reportFailedRecovery(status, detail) {
    console.warn(`Job recovery failed (HTTP ${status ?? 'no response'}):`, detail);
    const message = status === 429
        ? 'The server is refusing to register this session again just now (too many '
          + 'requests in the last minute). Nothing has been lost — wait a moment and '
          + 'try again.'
        : 'This session had expired on the server and could not be registered again '
          + `(${detail}). Save your session and reload the page.`;
    showStickyToast(message, 'error');
}

/**
 * Say, once and plainly, what a recovery could not rebuild.
 *
 * One message however many things were lost, because they all have the same
 * cause and the user only needs to act on the list. The lasting record is the
 * screen itself — _repairRecoveredJob() has already corrected the model card
 * and blanked the filenames that were claiming files the server no longer has
 * — and this is the explanation for why it changed under them.
 *
 * Nothing is said when the list is empty. That is the whole point: a faithful
 * recovery is not news.
 *
 * Sticky, not a 3.5 s toast: every sentence in this list is an instruction to
 * do something, and this message is the only place the reason is written down.
 */
function _reportRecoveryLosses(losses) {
    if (losses.length === 0) return;
    console.warn('Job recovery was not faithful:', losses);
    const { count, list } = _formatLosses(losses);
    showStickyToast(
        'The server had dropped this session after an hour idle and it has been '
        + 'registered again, but '
        + (count > 1 ? `${count} things could not be rebuilt: ` : '')
        + list,
        'error',
    );
}

function _restoreProteinUI(protein, jobId) {
    state.proteinData = {
        job_id: jobId,
        filename: protein.filename,
        format: protein.format,
        pdb_data: protein.pdbData,
    };
    document.getElementById('protein-placeholder')?.classList.add('hidden');
    document.getElementById('protein-success')?.classList.remove('hidden');
    const nameEl = document.getElementById('protein-filename');
    if (nameEl) nameEl.textContent = protein.filename;
    document.getElementById('viewer-overlay')?.classList.add('hidden');
    renderProtein(protein.pdbData, protein.format);
}

function _restoreLigandUI(ligand, jobId) {
    state.ligandData = {
        job_id: jobId,
        filename: ligand.filename,
        smiles: ligand.smiles,
        smiles_noH: ligand.smilesNoH,
        has_explicit_hs: ligand.hasExplicitHs,
        sdf_data: ligand.sdfData,
        atoms: ligand.atoms,
        bonds: ligand.bonds,
        num_atoms: ligand.numAtoms,
        num_heavy_atoms: ligand.numHeavyAtoms,
        ref_properties: ligand.refProperties,
        // Sessions saved before this was recorded have none: the row then stays
        // empty rather than keeping the value of whatever was loaded before.
        ref_affinity: ligand.refAffinity || null,
        // Likewise for the predicted one. A session saved before the first
        // Generate has none, and that is the honest state: the card then shows
        // the experimental value alone, and the next Generate adds the other.
        ref_pred_affinity: ligand.refPredAffinity || null,
    };

    // Rebuild _atomByIdx map
    state.ligandData._atomByIdx = new Map();
    state.ligandData.atoms.forEach(a => state.ligandData._atomByIdx.set(a.idx, a));

    // Rebuild heavyAtomMap
    state.heavyAtomMap = new Map();
    let heavyIdx = 0;
    state.ligandData.atoms.forEach(a => {
        if (a.atomicNum !== 1) {
            state.heavyAtomMap.set(a.idx, heavyIdx);
            heavyIdx++;
        }
    });

    populatePropertyFilterPanel(state.refProperties);
    _loadRefProperties();

    document.getElementById('ligand-placeholder')?.classList.add('hidden');
    document.getElementById('ligand-success')?.classList.remove('hidden');
    const lnameEl = document.getElementById('ligand-filename');
    if (lnameEl) lnameEl.textContent = ligand.filename;
    const infoCard = document.getElementById('ligand-info');
    if (infoCard) infoCard.classList.remove('hidden');
    const smilesEl = document.getElementById('ligand-smiles');
    if (smilesEl) smilesEl.textContent = ligand.smilesNoH || ligand.smiles || 'N/A';
    const haEl = document.getElementById('ligand-heavy-atoms');
    if (haEl) haEl.textContent = ligand.numHeavyAtoms;
    const taEl = document.getElementById('ligand-total-atoms');
    if (taEl) taEl.textContent = ligand.numAtoms;
    _showRefAffinity(state.ligandData.ref_affinity);

    document.getElementById('viewer-overlay')?.classList.add('hidden');
    renderLigand(ligand.sdfData);
}

function _restoreViewState(vs) {
    if (vs.surfaceOn && state.proteinModel) toggleSurface();
    if (vs.proteinFullAtom && state.proteinModel) toggleFullAtom();
    if (vs.bindingSiteVisible && state.proteinModel && _getActiveLigandModel()) toggleBindingSite();
    // Through the toggle, like the three above: it is the only path that also
    // takes away the labels, the selection spheres and the inpainting
    // highlight the restore has just drawn (they would otherwise hang in empty
    // space over a hidden ligand) and relabels the button. Hand-rolling the
    // style here also did not hide anything: the Mol* adapter has no
    // `hidden` style flag, so the "hidden" sticks and spheres were drawn.
    if (vs.refLigandVisible === false && state.ligandModel && state.refLigandVisible) {
        toggleRefLigandVisibility();
    }
    if (vs.genHsVisible !== state.genHsVisible) {
        state.genHsVisible = vs.genHsVisible;
    }
    state.viewMode = vs.viewMode || 'complex';
    state.activeView = vs.activeView || 'ref';

    // ── Prior cloud visibility ──
    if (vs.priorCloudVisible === false && state.priorCloudSpheres?.length > 0) {
        state.priorCloudVisible = false;
        state.priorCloudSpheres.forEach(s => s.opacity = 0);
        const btn = document.getElementById('toggle-prior-cloud');
        if (btn) btn.classList.remove('active');
        state.viewer.render();
    }
}

async function restoreSession(session, fromLanding, progress = {}) {
    // A restore is not cancellable: _handleSessionFileSelect() locks the screen
    // (RESET, the logo, the sidebar, the viewer toolbar and the mode radios) for
    // the whole of it and releases the lock in one `finally`. So nothing below
    // needs to ask whether the screen it is writing still exists.
    //
    // `progress.screenTakenOver` tells the caller how much there is to undo if
    // this throws. The file has already been parsed and validated, so a failure
    // here is a server or render failure, not a bad pick.

    // ── Recreate the server-side job FIRST ──
    // This is the only request that can fail before the takeover below, and it
    // is deliberately the FIRST thing that happens: nothing on the CLIENT has
    // been touched until it answers, so a rejection costs the user nothing they
    // can see. It is not a promise about the server: this endpoint writes
    // ckpt_path and workflow_type (server.py:631-634) before it parses the
    // blocks that can still make it fail, so a 500 late in the handler leaves
    // the server changed. Undoing that needs a server-side change; what is in
    // reach here is not making a false claim about it.
    //
    // The /register-checkpoint POST that used to run AHEAD of this now runs
    // after it (_registerRestoredCheckpoint), which is what keeps a pre-arming
    // rejection from moving the user's checkpoint selection as well.
    //
    // Known and not fixed here: if this times out the server may still finish
    // creating the job, and the client never learns its id, so the job's files
    // sit in the job directory until the server's own cleanup takes them.
    // Owning up to that needs a cancel endpoint, which is server.py's side of
    // the line.
    const resp = await authFetch(`${API_BASE}/api/session/restore`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(session),
        // The lock is only safe because the requests a restore waits on cannot
        // hang for ever: on a timeout they reject, the restore fails like any
        // other failure, and the `finally` that releases the lock always runs.
        signal: AbortSignal.timeout(RESTORE_REQUEST_TIMEOUT_MS),
    });
    if (!resp.ok) {
        throw new Error(await _errorDetail(resp, 'Server failed to restore session'));
    }
    const data = await resp.json();

    // ── The point of no return ──
    // Everything below belongs to the restored session, and none of it can be
    // put back: the job id, the checkpoint and the workflow all move at once,
    // and the transition replaces the screen. A failure from here on does NOT
    // try to undo any of it — the caller reloads the page instead. Five
    // separate defects came out of attempting a partial rollback (an LBDD
    // layout left over `state` saying SBDD, a server left on the failed
    // session's checkpoint, a lock dropped by the teardown it was meant to
    // outlive, a rollback that overshot a Swap, a second throw skipping the
    // rollback entirely); there is nothing left here to keep in agreement.
    progress.screenTakenOver = true;
    state.jobId = data.job_id;
    // Before the transition, because initMainApp() builds the layout from them,
    // and before the POST, which sends what they end up saying. The POST aligns
    // the USER SETTING with the model card; the restored job itself follows the
    // server's own resolution, which it stored when it recreated the job
    // (server.py:695) and which /generate prefers over the setting
    // (server.py:3776-3780). The two agree unless a checkpoint has gone
    // missing, in which case the server's fallback wins for this job and the
    // card is the thing that is wrong.
    _initialCkptPath = session.workflow.baseCkptPath || session.workflow.ckptPath;
    _selectedCkptPath = session.workflow.ckptPath || _initialCkptPath;
    _selectedWorkflow = session.workflow.type;
    state.workflowType = session.workflow.type;
    _sessionEpoch++;
    // A different session is on screen now, so an earlier recovery's losses are
    // about a job nobody is looking at. _recoveryBlocks() would already ignore
    // them (state.jobId no longer matches _jobRecoveredTo), but leaving them in
    // place means the state says something untrue, and the next reader of it may
    // not make the same check.
    _jobRecoveredFrom = null;
    _jobRecoveredTo = null;
    _jobRecoveredLosses = new Map();
    await _registerRestoredCheckpoint();

    // ── Transition to main app if from landing ──
    if (fromLanding) {
        const landing = document.getElementById('landing-page');
        const mainApp = document.getElementById('main-app');
        landing.classList.add('fade-out');
        await new Promise((resolve, reject) => {
            setTimeout(() => {
                // try/catch, because a throw in a setTimeout callback goes to
                // the global handler, not to whoever is awaiting the promise:
                // initMainApp() failing used to leave this promise pending for
                // ever, so restoreSession never settled, the `finally` never
                // ran, and the lock stayed on with RESET inside it — the one
                // state this design must not be able to reach.
                try {
                    landing.classList.add('hidden');
                    mainApp.classList.remove('hidden');
                    initMainApp();
                    resolve();
                } catch (e) {
                    reject(e);
                }
            }, 450);
        });
    } else {
        resetCurrentSession(true);
    }

    // ── Re-take what the transition cleared ──
    // resetCurrentSession() drops the job id, forces _selectedCkptPath back to
    // _initialCkptPath and releases the lock (it goes through _resetAppState,
    // the escape hatch). Re-take all three; on the landing path none of them has
    // changed and this is simply idempotent.
    state.jobId = data.job_id;
    _selectedCkptPath = session.workflow.ckptPath || _initialCkptPath;
    _setRestoreLock(true);

    // ── Restore state properties ──
    state.genMode = session.generation?.genMode || 'denovo';
    state.genUsedOptimization = session.generation?.genUsedOptimization || false;
    state.refHasExplicitHs = session.generation?.refHasExplicitHs || false;
    state.iterationIdx = session.generation?.iterationIdx || 0;
    state.activeResultIdx = session.generation?.activeResultIdx ?? -1;

    const rawAll = session.generation?.allGeneratedResults || [];
    state.allGeneratedResults = rawAll.map(round => ({
        iteration: round.iteration,
        results: round.results,
    }));
    state.generatedResults = _sessionCurrentResults(session.generation);
    if (state.allGeneratedResults.length > 0) {
        const lastRound = state.allGeneratedResults.at(-1);
        state.iterationIdx = lastRound.iteration + 1;
        // Ranking in effect, so Reset has to be reachable: the rebuilt job
        // carries `results_full` for exactly this, and without the button the
        // list came back ranked with no way out of it.
        document.getElementById('rank-reset-btn')
            ?.classList.toggle('hidden', !_sessionIsRanked(session.generation));
    }

    // Settings
    state.fixedAtoms = new Set(session.settings?.fixedAtoms || []);
    state.numHeavyAtoms = session.settings?.numHeavyAtoms ?? null;
    state.pocketOnlyMode = session.settings?.pocketOnlyMode || false;
    state.lbddScratchMode = session.settings?.lbddScratchMode || false;
    state.anisotropicPrior = session.settings?.anisotropicPrior || false;
    state.refLigandComPrior = session.settings?.refLigandComPrior || false;

    // ── Restore generation parameters ──
    // Before the mode is applied: onModeChange() and the prior-cloud preview
    // read some of these controls (grow size). _applySavedSettingsToDom()
    // re-asserts them afterwards, for the ones the mode overwrites.
    _applyGenParams(session.generationParams, true);

    // Original ligand, prior cloud
    state.originalLigand = session.originalLigand || null;
    state.priorCloud = session.priorCloud || null;
    state._priorPlacedCenter = session.priorPlacedCenter || null;

    // Active learning
    state._alFinetuned = session.activeLearning?.finetuned || false;
    state._alCkptPath = session.activeLearning?.ckptPath || null;
    state._alCheckpointSaved = !!state._alFinetuned;
    state._alRound = session.activeLearning?.round || 0;

    // Server-side validation: if AL ckpt didn't exist on server, clear frontend state
    const alCkptLost = state._alFinetuned && data.al_valid === false;
    if (alCkptLost) {
        state._alFinetuned = false;
        state._alCkptPath = null;
        state._alCheckpointSaved = false;
    }
    _updateModelCard();

    // Clear transient state
    state._conformerJobId = null;
    state.showingInteractions = null;

    // ── Suppress intermediate zoomTo() during restore ──
    state._restoringSession = true;

    // ── Restore protein & ligand ──
    if (session.protein) _restoreProteinUI(session.protein, data.job_id);
    if (session.ligand) _restoreLigandUI(session.ligand, data.job_id);

    // The saved reference prediction came from the finetuned model the server
    // could not find, so it is not the model this session will run. Cleared HERE
    // and not beside the alCkptLost check above, because _restoreLigandUI() is
    // what puts state.ligandData -- and the saved value on it -- in place.
    if (alCkptLost) _forgetRefPredAffinity();

    // ── Apply workflow mode ──
    _applyWorkflowMode(state.workflowType);
    _updateSidebarVisibility();

    // ── Apply the restored generation mode the way a click on it would ──
    // Setting state.genMode above only changes the mode internally: the radio,
    // the mode's own panels, the inpainting highlight and the prior cloud all
    // stay on de novo, so the screen contradicts the mode that would be used.
    // A saved selection is what the request will send, so the restore draws the
    // highlight from it; with nothing saved the request falls back to the
    // server's default mask, and the screen has to show that instead — so the
    // mask fetch inside onModeChange() is only suppressed in the first case.
    state._restoreMaskFromSaved = (session.settings?.fixedAtoms || []).length > 0;
    // The radio is only the visible half. Ticking it and applying the mode are
    // separate concerns, and the mode must be applied whether or not the radio
    // was found: when the lookup failed, the old code silently skipped BOTH the
    // mode and the selection, which is the audit's original finding (the panels
    // stayed on de novo while the request sent the saved mode). A missing radio
    // now says so instead.
    const modeRadio = document.querySelector(`input[name="gen-mode"][value="${state.genMode}"]`);
    if (modeRadio) {
        modeRadio.checked = true;
    } else {
        console.warn(
            `Session restore: no gen-mode radio for "${state.genMode}"; the mode is `
            + 'applied but the radio and the run summary will not show it.'
        );
        showToast(`Unknown generation mode "${state.genMode}" in session`, 'error');
    }
    onModeChange(state.genMode);
    // onModeChange() starts the mode from scratch (it is written for a user
    // picking a new one), so put the saved selection it cleared back. Every
    // control it revealed, cleared or overwrote is written from state in one
    // step below (_applySavedSettingsToDom).
    state.fixedAtoms = new Set(session.settings?.fixedAtoms || []);

    // ── Render generated results ──
    if (state.generatedResults.length > 0) {
        await renderResults({
            results: state.generatedResults,
            used_optimization: state.genUsedOptimization,
            // The cloud the run produced, so renderResults() shows it instead of
            // re-fetching a preview (which would overwrite state.priorCloud and,
            // on a failed fetch, the placed centre with it).
            prior_cloud: state.priorCloud,
        });
        if (state.activeResultIdx >= 0 && state.activeResultIdx < state.generatedResults.length) {
            showGeneratedLigand(state.activeResultIdx, { passive: true });
        }
        // Sync Select All button with checkbox state
        updateSaveSelectedCount();
    }

    // ── Put every saved setting on screen ──
    // The one step that writes the controls onModeChange() revealed, cleared or
    // overwrote, all of them, from the state the request payload reads. Runs
    // after the results so nothing in rendering them can undo it.
    _applySavedSettingsToDom(session);

    // ── Re-render prior cloud ──
    // onModeChange() leaves the cloud to us (see the guard there). A session
    // with results has had its saved cloud drawn by renderResults() above;
    // otherwise prefer the saved one, and without it fetch the preview now that
    // the selection and the placed centre are back, since both go into it.
    if (state.generatedResults.length === 0) {
        if (state.priorCloud) {
            renderPriorCloud(state.priorCloud);
        } else if (state.genMode !== 'substructure_inpainting') {
            await _fetchAndRenderPriorCloudPreview();
        }
    }

    // ── Clear the restore flags, then apply final view + zoom ──
    state._restoringSession = false;
    state._restoreMaskFromSaved = false;
    _restoreViewState(session.viewState || {});
    // Frame the ligand (the generated one when that is what the session was
    // showing), as the normal upload / generation paths do. A bare zoomTo()
    // fits the whole protein and leaves the ligand a few pixels wide.
    _zoomToActiveLigand();
    state.viewer.render();

    // Restore writes proteinData/ligandData directly, bypassing the upload
    // handlers that normally enable the button.
    updateGenerateBtn();
    _syncSidebarLock();

    // Programmatic restores (seed, non-bubbling events, radios) bypass the
    // summary's listeners; refresh it and land on the stage that has content.
    _refreshRunSummary();
    setWorkbenchStage(state.generatedResults.length > 0 ? 'results' : 'setup');

    showToast('Session restored', 'success');
}

// A session file is bigger than any hand-written JSON but smaller than the
// uploads this app already takes (the server caps those at 50 MB,
// server.py:534), so that is the bound used here too. The point is not to be
// strict, it is that file.text() + JSON.parse on a multi-hundred-MB file
// freezes or kills the tab — which would lose the very unsaved session the
// validation below exists to protect.
const MAX_SESSION_FILE_BYTES = 50 * 1024 * 1024;

// The two workflows the app is built around; _applyWorkflowMode() gives
// anything else the SBDD layout, which is why an unknown value has to be
// refused rather than restored.
const _WORKFLOW_TYPES = new Set(['sbdd', 'lbdd']);

/** An abort from AbortSignal.timeout() says nothing useful on its own. */
function _restoreFailureReason(e) {
    return e.name === 'TimeoutError' ? 'the server did not answer in time' : e.message;
}

/**
 * Align the user's registered checkpoint setting with the restored session.
 *
 * What this does NOT do is choose the model the restored job runs. /generate
 * resolves gen_req.ckpt_path -> job.finetuned_ckpt_path -> job.ckpt_path ->
 * the user setting (server.py:3776-3780), and /api/session/restore has already
 * stored its own resolved path in the job (server.py:695), so the job wins and
 * this POST writes only the setting (server.py:2138).
 *
 * It is still needed, for the case where the setting is all that is left:
 * when BOTH ckptPath and baseCkptPath are missing, the restore endpoint logs
 * "clearing ckpt_path", sets a LOCAL variable to None and skips its write
 * (server.py:624-634), so without this POST the server would silently keep
 * whatever was registered before — launch on checkpoint A, restore a session
 * whose checkpoint came off another machine, and the card says B while the run
 * uses A. Sending the path unconditionally makes that fail loudly with
 * "Checkpoint not found" (worker.py:390) instead.
 *
 * Known gap, filed as a server-side change (the restore endpoint should return
 * the path it resolved): when only ckptPath is missing, the endpoint stores
 * baseCkptPath in the job while this POST registers the missing path. The job
 * then generates from the base checkpoint while the card shows the missing one,
 * and the next protein upload or RCSB fetch, which reads the setting, fails
 * with "Checkpoint not found". One session, two behaviours. HEAD is silent in
 * the same case; this at least makes half of it loud.
 *
 * It sends _selectedCkptPath, the path the model card shows, so the setting and
 * the card agree; sending baseCkptPath (as the old pre-flight POST did) would
 * overshoot a fine-tuned or swapped checkpoint.
 *
 * Placement: after /api/session/restore has succeeded, which is the whole
 * point. Before it, this was the one thing that moved the user's checkpoint
 * selection on a restore that then failed — and no rollback for that survived
 * review. After it, a pre-arming rejection cannot touch it at all, and here it
 * is past the point of no return, where a failure reloads anyway.
 *
 * Its own failure is not fatal: the server keeps what the restore endpoint
 * resolved, which is at least a file that exists. But it is not silent either,
 * because that value can disagree with the model card.
 */
async function _registerRestoredCheckpoint() {
    try {
        const resp = await authFetch(`${API_BASE}/register-checkpoint`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                ckpt_path: _selectedCkptPath,
                workflow_type: _selectedWorkflow,
            }),
            signal: AbortSignal.timeout(RESTORE_REQUEST_TIMEOUT_MS),
        });
        if (!resp.ok) throw new Error(await _errorDetail(resp));
    } catch (e) {
        console.warn('Checkpoint registration failed during restore:', e.message);
        showToast('The server may not have this session\'s checkpoint '
            + 'registered. Re-select it before generating.', 'error');
    }
}

// True from the moment a file is picked until the load has finished or failed —
// taken synchronously, BEFORE the first await, which `_restoreInFlight` cannot
// be: that one is the screen lock and must not go up for a file that turns out
// to be unreadable. Without this, a large file still being read plus a second
// small file gave two concurrent restores.
let _sessionLoadBusy = false;

/**
 * Pick a session file and restore it. Uninterruptible, by design.
 *
 * Three phases, and the order of them is the whole point:
 *
 *  1. Read, parse and validate the file. NOTHING is locked or changed yet, so a
 *     wrong pick — an old version, a results export, a truncated download — is
 *     a toast and nothing else. The running session, unsaved results included,
 *     is untouched. (Doing this inside the locked `try` was briefly a way to
 *     lose three rounds of work to a mistyped filename.)
 *  2. Lock the screen and run the restore. RESET, the logo, the mode radios,
 *     the viewer toolbar and both "Load session" inputs are inside the locked
 *     regions (and a file dropped anywhere is swallowed while it holds), and
 *     every request the restore waits on carries an AbortSignal timeout (see
 *     RESTORE_REQUEST_TIMEOUT_MS), so the `try` always terminates and the
 *     `finally` that releases the lock always runs.
 *  3. On failure, one of exactly two things, decided by whether the restore got
 *     as far as taking the session over (`progress.screenTakenOver`):
 *       - not yet: say so and stop. Nothing has been written, client or server,
 *         so there is nothing to undo and the user keeps their session.
 *       - already: the old session is gone and cannot be reconstructed, so the
 *         user is told and sent to a freshly loaded landing page. There is no
 *         partial rollback any more; see _reloadAfterLostRestore().
 */
async function _handleSessionFileSelect(file, fromLanding) {
    if (!file) return;
    if (_sessionLoadBusy) {
        showToast('A session is already loading', 'info');
        return;
    }
    if (!file.name.endsWith('.json')) {
        showToast('Please select a .json session file', 'error');
        return;
    }
    if (file.size > MAX_SESSION_FILE_BYTES) {
        const mb = (file.size / 1024 / 1024).toFixed(0);
        showToast(`That file is ${mb} MB; session files are capped at `
            + `${MAX_SESSION_FILE_BYTES / 1024 / 1024} MB`, 'error');
        return;
    }

    _sessionLoadBusy = true;
    try {
        await _loadSessionFile(file, fromLanding);
    } finally {
        _sessionLoadBusy = false;
    }
}

async function _loadSessionFile(file, fromLanding) {
    // ── Phase 1: nothing is locked and nothing has changed ──
    let session;
    try {
        session = JSON.parse(await file.text());
        _validateSessionSchema(session);
    } catch (e) {
        console.error('Session file rejected:', e);
        showToast('Not a usable session file: ' + e.message, 'error');
        return;
    }

    const status = fromLanding ? document.getElementById('landing-status') : null;
    if (status) {
        status.className = 'landing-status status-loading';
        status.classList.remove('hidden');
        status.textContent = 'Restoring session\u2026';
    }

    // restoreSession() raises this at the point it takes the session over (see
    // "the point of no return" there). Per call, so overlapping calls — which
    // _sessionLoadBusy already refuses — could not read each other's.
    const progress = { screenTakenOver: false };

    // ── Phase 2: locked ──
    _setRestoreLock(true);
    let failure = null;
    try {
        await restoreSession(session, fromLanding, progress);
    } catch (e) {
        failure = e;
        console.error('Session restore failed:', e);
    } finally {
        if (status) status.classList.add('hidden');
        // restoreSession() clears both on the way out, but a throw in between
        // would skip that and leave the guards in onModeChange() and in the
        // mask fetch armed for good.
        state._restoringSession = false;
        state._restoreMaskFromSaved = false;
        // ── Phase 3 ──
        if (failure && progress.screenTakenOver) {
            await _reloadAfterLostRestore(failure);
            // Deliberately NOT released. location.reload() returns at once and
            // navigation happens later, so releasing here would hand back a
            // half-restored screen for the rest of the current page's life.
            // This is the one path with no escape hatch behind it: #reset-
            // session-btn is inside .topbar, which the lock makes `inert`, so
            // if the reload were refused the user would have to reload by hand.
            // Accepted, because a refused location.reload() is not a state this
            // app can be in without the browser already having taken over.
            return;
        }
        if (failure) {
            // "on screen", not "unchanged": /api/session/restore writes the
            // server's ckpt_path and workflow_type before it parses the blocks
            // that can still make it fail, so a late 500 does leave the server
            // changed. What is true is that nothing the user is looking at moved.
            showToast('Could not load that session: ' + _restoreFailureReason(failure)
                + '. Nothing on screen was changed.', 'error');
        }
        // The single release. Harmless when a teardown has already lowered the
        // flag, and harmless if the drop guards were never bound.
        _setRestoreLock(false);
    }
}

/**
 * End a restore that failed after it had already taken the session over.
 *
 * There is no way back to the old session from here: its job id, checkpoint,
 * workflow and screen were all replaced before the failure, and the five
 * attempts at putting them back one by one are what rounds six to eight were
 * spent on. So this does the one thing that cannot be half-done — reloads the
 * page, which lands on a clean landing page with every module variable at its
 * initial value. The server may still hold the failed session's checkpoint:
 * launchApp()'s own /register-checkpoint POST normally replaces it, but that
 * call is not load-bearing there — it enters the app even if it fails — so this
 * is "very likely rewritten", not "guaranteed".
 *
 * The toast is shown first and the reload delayed so the user reads why. The
 * lock is RE-TAKEN for the wait rather than assumed: whichever step failed may
 * have gone through resetCurrentSession(), whose _resetAppState() releases it,
 * and a four-second window on a half-restored screen is exactly the kind of
 * half-state this design is meant not to have. The unload guard is suppressed
 * deliberately: it would otherwise ask the user to confirm losing a session
 * that is already lost.
 */
async function _reloadAfterLostRestore(failure) {
    _setRestoreLock(true);
    const why = _restoreFailureReason(failure);
    showToast(`Session restore failed (${why}). The partly loaded session cannot `
        + 'be repaired, so this page will reload to a clean start. Nothing was '
        + 'saved over your session file.', 'error');
    _suppressUnloadWarning = true;
    await new Promise(resolve => setTimeout(resolve, RELOAD_TOAST_DWELL_MS));
    location.reload();
}

/**
 * Everything the restore assumes about the file, checked while refusing still
 * costs the user nothing.
 *
 * This is phase 1's whole value: once the restore has started it cannot be
 * undone, so a field that is wrong in a way the restore does not notice turns
 * into a session that loads "successfully" and then misbehaves — an unknown
 * genMode that leaves the de novo radio ticked and Generate enabled until the
 * server rejects the run, a string "false" in a checkbox param that is truthy
 * and shows the box ticked, an unknown workflow type that silently gets the
 * SBDD layout. All three are cheap to catch here.
 *
 * Deliberately NOT checked: a stale job id (the restore recreates the job
 * server-side and overwrites it) and the size of `results` (big is slow, not
 * wrong).
 */
function _validateSessionSchema(session) {
    if (session.version !== 1) throw new Error('Unsupported session version');
    if (!session.workflow?.type || !session.workflow?.ckptPath) {
        throw new Error('Invalid session file: missing workflow data');
    }
    if (!_WORKFLOW_TYPES.has(session.workflow.type)) {
        throw new Error(`Unknown workflow type "${session.workflow.type}"`);
    }

    // Read off the radios rather than duplicated here, so adding a mode to
    // index.html cannot leave this list behind. If the markup ever stops
    // matching, skip the check instead of rejecting every file.
    const mode = session.generation?.genMode;
    const modes = [...document.querySelectorAll('input[name="gen-mode"]')].map(r => r.value);
    if (mode != null && modes.length > 0 && !modes.includes(mode)) {
        throw new Error(`Unknown generation mode "${mode}"`);
    }

    // ── Shapes the restore dereferences without checking ──
    // The server accepts all four of these and answers 200; the client then
    // throws PAST the arming point, where the only end state left is a reload
    // that loses unsaved work. Hand-edited and hand-merged files are exactly
    // what phase 1 is for, so they are caught here, where refusing is free.
    const lig = session.ligand;
    if (lig != null && !Array.isArray(lig.atoms)) {
        // _restoreLigandUI() does state.ligandData.atoms.forEach() unguarded.
        throw new Error('Invalid session file: the ligand has no atom list');
    }
    const rounds = session.generation?.allGeneratedResults;
    if (rounds != null) {
        if (!Array.isArray(rounds)) {
            throw new Error('Invalid session file: allGeneratedResults is not a list');
        }
        // A null round, or one with no results, throws on the .map() that
        // rebuilds them and again in every renderer that reads round.results.
        rounds.forEach((round, i) => {
            if (round == null || !Array.isArray(round.results)) {
                throw new Error(`Invalid session file: generation round ${i + 1} has no results`);
            }
        });
    }
    const fixed = session.settings?.fixedAtoms;
    if (fixed != null && !Array.isArray(fixed)) {
        // new Set(non-iterable) throws; new Set("abc") silently makes three.
        throw new Error('Invalid session file: fixedAtoms is not a list');
    }

    // Types, from the same descriptors that save and restore these: a wrong
    // type here does not throw on restore, it just puts up a control that
    // disagrees with the value behind it.
    const gp = session.generationParams;
    if (gp != null) {
        if (typeof gp !== 'object' || Array.isArray(gp)) {
            throw new Error('Invalid session file: generationParams is not an object');
        }
        const EXPECTED = { bool: 'boolean', num: 'number', int: 'number', str: 'string' };
        for (const { key, kind } of _SESSION_GEN_PARAMS) {
            const want = EXPECTED[kind];
            if (gp[key] == null || !want || typeof gp[key] === want) continue;
            throw new Error(`Setting "${key}" should be a ${want}, not a ${typeof gp[key]}`);
        }
    }
}

/**
 * Build a combined multi-molecule SDF string from a results array.
 * Each molecule's SDF block ends with "$$$$\n" as per the standard format.
 * @param {Array} results - Array of result objects with .sdf property
 * @param {Array} [indices] - Optional subset of indices; if omitted, uses all results
 */
function _buildCombinedSdf(results, indices) {
    const parts = [];
    const idxList = indices || results.map((_, i) => i);
    for (const idx of idxList) {
        const r = results[idx];
        if (!r?.sdf) continue;
        let block = r.sdf.trimEnd();
        // Ensure each molecule block ends with the $$$$ record separator
        if (!block.endsWith('$$$$')) block += '\n$$$$';
        parts.push(block);
    }
    return parts.join('\n');
}

function updateSaveSection() {
    const section = document.getElementById('save-section');
    if (!section) return;

    if (state.generatedResults.length === 0 || state.workflowType === 'lbdd') {
        section.classList.add('hidden');
        return;
    }
    section.classList.remove('hidden');
}

/** Result-card checkboxes whose card is not hidden by the results filter. */
function _visibleSaveCbs(checkedOnly) {
    return Array.from(document.querySelectorAll('.save-ligand-cb')).filter(cb =>
        (!checkedOnly || cb.checked) && !cb.closest('.result-card')?.classList.contains('hidden'));
}

function toggleAllSaveCheckboxes() {
    const cbs = _visibleSaveCbs(false);
    const allChecked = cbs.length > 0 && cbs.every(cb => cb.checked);
    const newState = !allChecked;
    cbs.forEach(cb => cb.checked = newState);
    // Update toggle button visual state
    const btn = document.getElementById('select-all-toggle-btn');
    if (btn) btn.classList.toggle('btn-toggled', newState);
    updateSaveSelectedCount();
    _updateOverlayModels();
}

function updateSaveSelectedCount() {
    // Under the "Selected" filter a checkbox change changes which cards qualify.
    if (_resultsView.filter === 'selected') _applyResultsView();
    const ligandCount = _visibleSaveCbs(true).length;
    const cbs = _visibleSaveCbs(false);
    const el = document.getElementById('bulk-actions-count');
    if (el) el.textContent = `${ligandCount} selected`;
    // Sync toggle button visual with checkbox state
    const btn = document.getElementById('select-all-toggle-btn');
    if (btn) btn.classList.toggle('btn-toggled', cbs.length > 0 && ligandCount === cbs.length);
    _syncCompareBtn();
    _updateOverlayModels();
}

function getSelectedSaveIndices() {
    return _visibleSaveCbs(true).map(cb => Number.parseInt(cb.dataset.idx, 10));
}

/**
 * Map checked checkbox positions to original (pre-rank-select) indices.
 * After rank & select, state.generatedResults[i]._original_idx gives the
 * original position in the generation results. Without rank & select,
 * the checkbox index IS the original index.
 */
function _getSelectedOriginalIndices() {
    const checkedPositions = getSelectedSaveIndices();
    return checkedPositions.map(i => {
        const r = state.generatedResults[i];
        return (r?._original_idx != null) ? r._original_idx : i;
    });
}

/**
 * Inverse of the _original_idx mapping: given an ORIGINAL (pre-rank-select)
 * generation index, return its CURRENT position in state.generatedResults, or
 * -1 if it is no longer present (e.g. filtered out by a top-N rank & select).
 *
 * Chemical-space and affinity plot points carry the server's original index,
 * but showGeneratedLigand() indexes state.generatedResults positionally. After
 * rank & select that array is reordered/truncated (each entry tagged with
 * _original_idx), so the two index spaces diverge and clicking a point would
 * otherwise open the WRONG ligand. Without rank & select _original_idx is
 * absent, so this is the identity (pos === origIdx) and behaviour is unchanged.
 */
function _originalIdxToPosition(origIdx) {
    const results = state.generatedResults || [];
    for (let i = 0; i < results.length; i++) {
        const oi = results[i] ? results[i]._original_idx : undefined;
        if ((oi != null ? oi : i) === origIdx) return i;
    }
    return -1;
}

/**
 * Filter server-returned ligand array by current checkbox selection.
 * Previous rounds are always included (their ligands were "kept").
 * Current round is filtered to only checked ligands.
 * If nothing is selected in the current round, current-round ligands are excluded.
 */
function _filterLigandsBySelection(ligands) {
    const currentIter = state.iterationIdx > 0 ? state.iterationIdx - 1 : 0;
    const selectedOriginal = _getSelectedOriginalIndices();
    const selectedSet = new Set(selectedOriginal);
    return ligands.filter(l => {
        if ((l.iteration ?? 0) !== currentIter) return true;
        return selectedSet.has(l.local_idx ?? l.idx);
    });
}

/**
 * Filter affinity distribution data by current checkbox selection.
 * Affinity data uses round-based parallel arrays {values[], labels[], indices[]}.
 * Previous rounds are kept in full; current round is filtered to checked indices.
 */
function _filterAffinityBySelection(data) {
    const currentIter = state.iterationIdx > 0 ? state.iterationIdx - 1 : 0;
    const selectedOriginal = _getSelectedOriginalIndices();
    const selectedSet = new Set(selectedOriginal);
    const filteredDistributions = {};
    const filteredTypes = [];
    for (const affType of (data.affinity_types || [])) {
        const rounds = data.distributions[affType];
        if (!rounds) continue;
        const filteredRounds = [];
        for (const round of rounds) {
            if ((round.iteration ?? 0) !== currentIter) {
                filteredRounds.push(round);
                continue;
            }
            const vals = [], labs = [], idxs = [];
            for (let i = 0; i < round.indices.length; i++) {
                if (selectedSet.has(round.indices[i])) {
                    vals.push(round.values[i]);
                    labs.push(round.labels[i]);
                    idxs.push(round.indices[i]);
                }
            }
            if (vals.length > 0) filteredRounds.push({ iteration: round.iteration, values: vals, labels: labs, indices: idxs });
        }
        if (filteredRounds.length > 0) {
            filteredDistributions[affType] = filteredRounds;
            filteredTypes.push(affType);
        }
    }
    return { ...data, affinity_types: filteredTypes, distributions: filteredDistributions };
}

async function saveSelectedLigands() {
    const indices = getSelectedSaveIndices();
    if (indices.length === 0) {
        showToast('No ligands selected for saving', 'error');
        return;
    }

    try {
        const resp = await authFetch(`${API_BASE}/save-selected-ligands/${state.jobId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ indices }),
        });
        const data = await resp.json();
        showToast(`Saved ${data.saved_count} ligands to output/`, 'success');
        _showSaveStatus(`Saved ${data.saved_count} files to output/`);
    } catch (e) {
        showToast('Error saving ligands: ' + e.message, 'error');
    }

    const jobTag = state.jobId ? `_${state.jobId.slice(0, 8)}` : '';

    // Download current round's selected ligands
    const currentRound = state.allGeneratedResults.length > 0
        ? state.allGeneratedResults.length
        : 1;
    const sdf = _buildCombinedSdf(state.generatedResults, indices);
    if (sdf) {
        const filename = `priism_round${currentRound}_selected${jobTag}_${indices.length}ligands.sdf`;
        _downloadTextFile(sdf, filename);
    }

    // Also download all previous rounds as separate files
    if (state.allGeneratedResults.length > 1) {
        for (let ri = 0; ri < state.allGeneratedResults.length - 1; ri++) {
            const round = state.allGeneratedResults[ri];
            const roundSdf = _buildCombinedSdf(round.results);
            if (roundSdf) {
                const fn = `priism_round${round.iteration + 1}${jobTag}_${round.results.length}ligands.sdf`;
                _downloadTextFile(roundSdf, fn);
            }
        }
    }

    showToast(`Downloaded ligands from ${state.allGeneratedResults.length} round(s)`, 'success');
    _showSaveStatus(`Downloaded ligands from ${state.allGeneratedResults.length} round(s)`);
}

async function saveAllLigands() {
    if (!state.jobId) return;
    try {
        const resp = await authFetch(`${API_BASE}/save-all-ligands/${state.jobId}`, { method: 'POST' });
        const data = await resp.json();
        showToast(`Saved ${data.saved_count} ligands to output/`, 'success');
        _showSaveStatus(`Saved ${data.saved_count} files to output/`);
    } catch (e) {
        showToast('Error saving ligands: ' + e.message, 'error');
    }

    const jobTag = state.jobId ? `_${state.jobId.slice(0, 8)}` : '';
    let totalDownloaded = 0;

    // Download one SDF file per round
    const rounds = state.allGeneratedResults.length > 0
        ? state.allGeneratedResults
        : [{ iteration: 0, results: state.generatedResults }];

    for (const round of rounds) {
        const sdf = _buildCombinedSdf(round.results);
        if (!sdf) continue;
        const nLigs = round.results.length;
        const filename = `priism_round${round.iteration + 1}${jobTag}_${nLigs}ligands.sdf`;
        _downloadTextFile(sdf, filename);
        totalDownloaded += nLigs;
    }

    if (totalDownloaded === 0) {
        showToast('No SDF data available', 'error');
        return;
    }

    showToast(`Downloaded ${totalDownloaded} ligands across ${rounds.length} round(s)`, 'success');
    _showSaveStatus(`Downloaded ${totalDownloaded} ligands across ${rounds.length} round(s)`);
}

function _showSaveStatus(msg) {
    const el = document.getElementById('save-status');
    if (!el) return;
    el.classList.remove('hidden');
    el.textContent = msg;
    setTimeout(() => el.classList.add('hidden'), 4000);
}

// =========================================================================
// Active Learning
// =========================================================================

function _getALSelectedIndices() {
    return getSelectedSaveIndices();
}

function _estimateEpochs(n) {
    if (n <= 100) return 2;
    if (n <= 300) return 3;
    if (n <= 500) return 5;
    if (n <= 1000) return 8;
    return 10;
}

function _estimateAccBatches(n) {
    if (n <= 100) return 2;
    if (n <= 300) return 3;
    if (n <= 500) return 5;
    if (n <= 1000) return 8;
    return 12;
}

async function showActiveLearningModal() {
    const indices = _getALSelectedIndices();
    if (indices.length === 0) {
        showToast('Select ligands first (use checkboxes on ligand cards)', 'warning');
        return;
    }

    // Populate round selection checkboxes (optional: select ligands from previous rounds)
    const roundSelContainer = document.getElementById('al-round-selection');
    if (roundSelContainer) {
        if (state.allGeneratedResults.length > 1) {
            roundSelContainer.classList.remove('hidden');
            roundSelContainer.innerHTML = '<p class="al-round-sel-label">Include ligands from previous rounds:</p>';
            state.allGeneratedResults.forEach((round, ri) => {
                // Skip the current (latest) round — those are selected via checkboxes
                if (ri === state.allGeneratedResults.length - 1) return;
                const iter = round.iteration;
                const n = round.results.length;
                const rc = _roundColor(iter);
                const id = `al-round-cb-${iter}`;
                const row = document.createElement('label');
                row.className = 'al-round-cb-row';
                row.innerHTML = `<input type="checkbox" id="${id}" class="al-round-cb" data-iteration="${iter}" checked>` +
                    `<span class="round-dot" style="background:${rc.fill};border-color:${rc.line}"></span> ` +
                    `Round ${iter + 1} <span class="muted-text">(${n} ligands)</span>`;
                roundSelContainer.appendChild(row);
            });
        } else {
            roundSelContainer.classList.add('hidden');
            roundSelContainer.innerHTML = '';
        }
    }

    document.getElementById('al-n-selected').textContent = indices.length;
    document.getElementById('al-epochs-input').value = _estimateEpochs(indices.length);
    document.getElementById('al-lr-input').value = '5e-4';
    document.getElementById('al-batch-cost-input').value = 4;
    document.getElementById('al-acc-batches-input').value = _estimateAccBatches(indices.length);

    // Populate base model selector
    const alCkptSelect = document.getElementById('al-ckpt-select');
    if (alCkptSelect) {
        alCkptSelect.innerHTML = '<option value="">Loading…</option>';
        try {
            const ckptResp = await authFetch(`${API_BASE}/checkpoints?workflow=sbdd`);
            const ckptData = await ckptResp.json();
            let options = '';
            const currentPath = _selectedCkptPath || '';

            if (ckptData.base) {
                for (const ckpt of ckptData.base) {
                    const sel = ckpt.path === currentPath ? ' selected' : '';
                    options += `<option value="${escapeHtml(ckpt.path)}"${sel}>${escapeHtml(ckpt.name)}</option>`;
                }
            }
            if (ckptData.project) {
                for (const proj of ckptData.project) {
                    for (const ckpt of proj.checkpoints) {
                        const sel = ckpt.path === currentPath ? ' selected' : '';
                        options += `<option value="${escapeHtml(ckpt.path)}"${sel}>${escapeHtml(proj.project_id)} / ${escapeHtml(ckpt.name)}</option>`;
                    }
                }
            }

            alCkptSelect.innerHTML = options || '<option value="">No checkpoints found</option>';
        } catch (e) {
            console.debug('Failed to load checkpoints for AL modal:', e.message);
            alCkptSelect.innerHTML = '<option value="">Failed to load</option>';
        }
    }

    openModal('al-explain-modal');
}

async function startActiveLearning() {
    const indices = _getALSelectedIndices();
    if (indices.length === 0 || !state.jobId) return;

    // Gather selected previous round iterations
    const prevRoundIters = [];
    document.querySelectorAll('.al-round-cb:checked').forEach(cb => {
        prevRoundIters.push(Number.parseInt(cb.dataset.iteration, 10));
    });

    closeModal('al-explain-modal');
    state._alCancelling = false;

    // Show progress modal (locks screen)
    const modal = document.getElementById('al-progress-modal');
    modal.classList.remove('hidden');
    document.getElementById('al-progress-training').style.display = 'block';
    document.getElementById('al-progress-done').style.display = 'none';
    document.getElementById('al-progress-error').style.display = 'none';
    document.getElementById('al-progress-cancelled')?.style.setProperty('display', 'none');
    document.getElementById('al-cancel-btn')?.removeAttribute('disabled');
    document.getElementById('al-phase1-fill').style.width = '0%';
    document.getElementById('al-phase1-pct').textContent = '0%';
    document.getElementById('al-phase1-section').classList.remove('completed');
    document.getElementById('al-phase2-section').style.display = 'none';
    document.getElementById('al-phase2-fill').style.width = '0%';
    document.getElementById('al-phase2-pct').textContent = '0%';
    document.getElementById('al-progress-message').textContent = 'Starting LoRA finetuning...';

    try {
        // Start AL finetuning
        const resp = await authFetch(`${API_BASE}/active-learning/${state.jobId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                job_id: state.jobId,
                indices,
                prev_round_iterations: prevRoundIters,
                epochs: Number.parseInt(document.getElementById('al-epochs-input').value, 10) || null,
                lr: Number.parseFloat(document.getElementById('al-lr-input').value) || 5e-4,
                batch_cost: Number.parseInt(document.getElementById('al-batch-cost-input').value, 10) || 4,
                acc_batches: Number.parseInt(document.getElementById('al-acc-batches-input').value, 10) || null,
                ckpt_path: document.getElementById('al-ckpt-select')?.value || null,
            }),
        });
        if (!resp.ok) {
            throw new Error(await _errorDetail(resp, 'Failed to start active learning'));
        }

        // Poll for progress
        await _pollActiveLearning();

    } catch (e) {
        document.getElementById('al-progress-training').style.display = 'none';
        document.getElementById('al-progress-error').style.display = 'block';
        document.getElementById('al-error-message').textContent = e.message;
    }
}

async function _pollActiveLearning() { // NOSONAR
    const timeout = 3600000; // 1 hour
    const start = Date.now();
    // The job the finetune was started on, captured ONCE. Re-reading
    // state.jobId every tick meant that the moment anything else moved it --
    // another request recovering this job being the way that happens now -- this
    // loop silently began polling a different job. The recovered one answers 200
    // with status "restored", which is none of the terminal statuses below, so
    // it sat here for the full hour above with both phase bars at 0% and Cancel
    // disabled, claiming a finetune the server had no record of. Pinned, the
    // next tick 404s on a job id that is gone and takes the branch below, which
    // is the truth: that run is lost.
    const pollJobId = state.jobId;

    while (Date.now() - start < timeout) {
        await new Promise(r => setTimeout(r, 2000));

        try {
            // skipJobRecovery, for the same reason pollGeneration() opts out:
            // a recovered job answers status "restored", never "completed", so
            // letting authFetch() quietly re-address this poll would leave both
            // phase bars sitting at 0% for the full hour below, claiming a
            // finetune was under way that the server has no record of. It takes
            // the pinned id above to make that hold: opting out stops THIS call
            // from being re-addressed, it cannot stop the id from moving between
            // ticks.
            const resp = await authFetch(`${API_BASE}/al-status/${pollJobId}`, {
                skipJobRecovery: true,
            });
            if (resp.status === 404) {
                const detail = await resp.json().then(b => b?.detail).catch(() => null);
                if (detail === _JOB_GONE_DETAIL) {
                    // The job this finetune belonged to is gone, so the run is
                    // too. Recover the job so the rest of the page keeps
                    // working (the throw below lands in this loop's own catch,
                    // which puts the message in the AL error panel and returns
                    // — no spinner left behind), but do not pretend the
                    // checkpoint it was producing exists.
                    await _jobIdReplacing(pollJobId);
                    throw new Error(
                        'The server dropped this job before the finetune finished, so '
                        + 'the run and its checkpoint are lost. Your ligands and '
                        + 'selection are intact — start the round again when ready.'
                    );
                }
            }
            if (!resp.ok) continue;
            const data = await resp.json();

            const pct = data.progress || 0;
            const phase = data.al_phase || 'preparing';

            if (phase === 'preparing') {
                document.getElementById('al-phase1-fill').style.width = pct + '%';
                document.getElementById('al-phase1-pct').textContent = pct + '%';
            } else if (phase === 'training') {
                // Mark phase 1 as completed
                const p1 = document.getElementById('al-phase1-section');
                if (!p1.classList.contains('completed')) {
                    p1.classList.add('completed');
                    document.getElementById('al-phase1-fill').style.width = '100%';
                    document.getElementById('al-phase1-pct').textContent = '✓';
                }
                // Show and update phase 2
                document.getElementById('al-phase2-section').style.display = 'block';
                document.getElementById('al-phase2-fill').style.width = pct + '%';
                document.getElementById('al-phase2-pct').textContent = pct + '%';
            }

            if (data.status_message) {
                document.getElementById('al-progress-message').textContent = data.status_message;
            }

            if (data.status === 'completed') {
                // Store finetuned checkpoint info
                state._alFinetuned = true;
                state._alCkptPath = data.finetuned_ckpt_path;
                state._alCheckpointSaved = false;
                state._alRound = (state._alRound || 0) + 1;
                _selectedCkptPath = data.finetuned_ckpt_path;
                // The finetune IS a different model, so the reference's
                // predicted affinity no longer comes from the one that will run
                // next. Dropping it is what makes the card say nothing rather
                // than attribute the old model's number to the new one; the
                // next Generate re-scores the reference. server.py does the
                // same to its copy (_drop_ref_pred_affinity).
                _forgetRefPredAffinity();
                _updateModelCard();
                // There is a finetuned checkpoint again, so an earlier
                // recovery's complaint about having lost one no longer applies.
                _recoveryLossFixed('finetune');

                document.getElementById('al-progress-training').style.display = 'none';
                document.getElementById('al-progress-done').style.display = 'block';
                return;
            } else if (data.status === 'cancelled') {
                document.getElementById('al-progress-training').style.display = 'none';
                document.getElementById('al-progress-cancelled').style.display = 'block';
                return;
            } else if (data.status === 'failed') {
                throw new Error(data.error || 'Active learning finetuning failed');
            }
        } catch (e) {
            if (e.message && !e.message.includes('fetch')) {
                document.getElementById('al-progress-training').style.display = 'none';
                document.getElementById('al-progress-error').style.display = 'block';
                document.getElementById('al-error-message').textContent = e.message;
                return;
            }
        }
    }

    document.getElementById('al-progress-training').style.display = 'none';
    document.getElementById('al-progress-error').style.display = 'block';
    document.getElementById('al-error-message').textContent = 'Finetuning timed out.';
}

function closeActiveLearningDone() {
    document.getElementById('al-progress-modal').classList.add('hidden');
    if (state._alFinetuned) {
        _updateModelCard();
        showToast('Finetuned model active — next generation will use it', 'success');
    }
}

// =========================================================================
// Model Card – Save / Load
// =========================================================================

function _updateModelCard() {
    // Show/hide save button based on whether AL has finetuned a model
    const saveBtn = document.getElementById('model-save-btn');
    if (saveBtn) saveBtn.classList.toggle('hidden', !state._alFinetuned);

    // Update current model name display
    const nameEl = document.getElementById('model-card-name');
    if (nameEl) {
        if (state._alFinetuned) {
            const round = state._alRound || 1;
            nameEl.textContent = `LoRA-finetuned (Round ${round})`;
        } else {
            const path = _selectedCkptPath || '';
            const parts = path.replaceAll('\\', '/').split('/');
            const fname = parts[parts.length - 1] || '\u2014';
            nameEl.textContent = fname.replace(/\.ckpt$/, '');
        }
    }

    // Collapse save/load expansions
    document.getElementById('model-save-expand')?.classList.add('hidden');
    document.getElementById('model-load-expand')?.classList.add('hidden');
}

function expandSaveCheckpoint() {
    if (!state.jobId || !state._alFinetuned) return;

    const expand = document.getElementById('model-save-expand');
    const loadExpand = document.getElementById('model-load-expand');
    if (loadExpand) loadExpand.classList.add('hidden');

    expand.classList.toggle('hidden');
    if (!expand.classList.contains('hidden')) {
        const input = document.getElementById('model-save-name');
        input.value = '';
        input.focus();
        document.getElementById('model-save-status').classList.add('hidden');
    }
}

async function confirmSaveCheckpoint() {
    if (!state.jobId || !state._alFinetuned) return;

    const input = document.getElementById('model-save-name');
    const statusEl = document.getElementById('model-save-status');
    const name = (input.value || '').trim();

    if (!name) {
        statusEl.textContent = 'Please enter a name.';
        statusEl.className = 'model-save-status error';
        statusEl.classList.remove('hidden');
        return;
    }

    if (!/^[a-zA-Z0-9_-]{1,64}$/.test(name)) {
        statusEl.textContent = 'Use 1\u201364 alphanumeric characters, hyphens, or underscores.';
        statusEl.className = 'model-save-status error';
        statusEl.classList.remove('hidden');
        return;
    }

    const confirmBtn = document.getElementById('model-save-confirm');
    confirmBtn.disabled = true;

    try {
        const resp = await authFetch(`${API_BASE}/save-checkpoint/${state.jobId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name }),
        });
        if (!resp.ok) {
            statusEl.textContent = await _errorDetail(resp, 'Failed to save checkpoint');
            statusEl.className = 'model-save-status error';
            statusEl.classList.remove('hidden');
            return;
        }
        const data = await resp.json();
        state._alCkptPath = data.path;
        state._alCheckpointSaved = true;
        _selectedCkptPath = data.path;

        statusEl.textContent = '\u2713 Checkpoint saved to ckpts folder';
        statusEl.className = 'model-save-status';
        statusEl.classList.remove('hidden');
        input.disabled = true;

        // Update model name without collapsing the save section
        const nameEl = document.getElementById('model-card-name');
        if (nameEl) {
            nameEl.textContent = data.name;
        }
        // Keep the status visible, then collapse
        setTimeout(() => {
            const expandEl = document.getElementById('model-save-expand');
            if (expandEl) expandEl.classList.add('hidden');
            input.disabled = false;
            _updateModelCard();
        }, 2500);
    } catch (e) {
        statusEl.textContent = 'Failed to save: ' + e.message;
        statusEl.className = 'model-save-status error';
        statusEl.classList.remove('hidden');
    } finally {
        confirmBtn.disabled = false;
    }
}

async function showLoadCheckpointList() {
    const expand = document.getElementById('model-load-expand');
    const saveExpand = document.getElementById('model-save-expand');
    if (saveExpand) saveExpand.classList.add('hidden');

    // Toggle
    if (!expand.classList.contains('hidden')) {
        expand.classList.add('hidden');
        return;
    }

    const list = document.getElementById('model-load-list');
    list.innerHTML = '<div class="model-load-loading">Loading checkpoints\u2026</div>';
    expand.classList.remove('hidden');

    try {
        const workflow = state.workflowType || 'sbdd';
        const resp = await authFetch(`${API_BASE}/checkpoints?workflow=${workflow}`);
        const data = await resp.json();

        let html = '';
        const currentPath = _selectedCkptPath || '';

        if (data.base && data.base.length > 0) {
            html += '<div class="model-load-group-title">Base Models</div>';
            for (const ckpt of data.base) {
                const isActive = ckpt.path === currentPath;
                html += `<button class="model-load-item${isActive ? ' active-ckpt' : ''}" data-path="${escapeHtml(ckpt.path)}"${isActive ? ' disabled' : ''}>${escapeHtml(ckpt.name)}${isActive ? ' \u2713' : ''}</button>`;
            }
        }
        if (data.project && data.project.length > 0) {
            html += '<div class="model-load-group-title">Project Models</div>';
            for (const proj of data.project) {
                for (const ckpt of proj.checkpoints) {
                    const isActive = ckpt.path === currentPath;
                    html += `<button class="model-load-item${isActive ? ' active-ckpt' : ''}" data-path="${escapeHtml(ckpt.path)}"${isActive ? ' disabled' : ''}>${escapeHtml(proj.project_id)} / ${escapeHtml(ckpt.name)}${isActive ? ' \u2713' : ''}</button>`;
                }
            }
        }

        if (!html) html = '<div class="model-load-loading">No checkpoints found</div>';
        list.innerHTML = html;

        list.querySelectorAll('.model-load-item:not(.active-ckpt)').forEach(btn => {
            btn.addEventListener('click', () => confirmLoadCheckpoint(btn.dataset.path));
        });
    } catch (e) {
        console.debug('Failed to load checkpoints:', e.message);
        list.innerHTML = '<div class="model-load-loading">Failed to load checkpoints</div>';
    }
}

async function confirmLoadCheckpoint(ckptPath) {
    if (!state.jobId) {
        showToast('No active session', 'error');
        return;
    }

    try {
        const resp = await authFetch(`${API_BASE}/swap-checkpoint/${state.jobId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ckpt_path: ckptPath }),
        });
        if (!resp.ok) {
            showToast(await _errorDetail(resp, 'Failed to load checkpoint'), 'error');
            return;
        }
        const data = await resp.json();
        _selectedCkptPath = ckptPath;
        state._alFinetuned = false;
        state._alCkptPath = null;
        state._alCheckpointSaved = false;
        state._alRound = 0;
        // A hand-picked checkpoint: same reasoning as the finetune above.
        _forgetRefPredAffinity();
        _updateModelCard();
        // The user has chosen the model by hand, so whatever a recovery lost
        // about the previous one is settled: this is the model that will run.
        _recoveryLossFixed('finetune');
        document.getElementById('model-load-expand')?.classList.add('hidden');
        showToast(`Model switched to "${data.name}"`, 'success');
    } catch (e) {
        showToast('Failed to load checkpoint: ' + e.message, 'error');
    }
}

async function cancelActiveLearning() {
    if (!state.jobId || state._alCancelling) return;
    state._alCancelling = true;

    const btn = document.getElementById('al-cancel-btn');
    if (btn) {
        btn.disabled = true;
        btn.textContent = 'Cancelling…';
    }

    try {
        await authFetch(`${API_BASE}/cancel/${state.jobId}`, { method: 'POST' });
    } catch (e) { console.debug('Server stop notification failed:', e.message); }
}

// =========================================================================
// 3D Interaction Visualization
// =========================================================================

async function showInteractions3D(target) { // NOSONAR
    if (!state.jobId) return;

    const btnRef = document.getElementById('btn-int-ref');

    // Toggle off if already showing
    if (state.showingInteractions === 'both') {
        clearInteractions3D();
        return;
    }

    clearInteractions3D();
    state.showingInteractions = 'both';

    const hasRefLigand = !!state.ligandData && !state.pocketOnlyMode && !state.lbddScratchMode;
    let totalInteractions = 0;

    if (state.activeView === 'ref') {
        // ── Reference is the full-atom view ──
        // Show full interactions for reference
        if (hasRefLigand) {
            try {
                const refResp = await authFetch(`${API_BASE}/compute-interactions/${state.jobId}?ligand_idx=-1`);
                if (refResp.ok) {
                    const refData = await refResp.json();
                    totalInteractions += (refData.interactions || []).length;
                    renderInteractions3D(refData.interactions, 'ref', false);
                }
            } catch (e) {
                console.warn('Failed to compute ref interactions:', e);
            }
        }
        // Also show dimmed interactions for the first selected generated ligand (if any)
        const selectedIndices = getSelectedSaveIndices();
        if (selectedIndices.length > 0) {
            const firstIdx = selectedIndices[0];
            try {
                const genResp = await authFetch(`${API_BASE}/compute-interactions/${state.jobId}?ligand_idx=${firstIdx}`);
                if (genResp.ok) {
                    const genData = await genResp.json();
                    totalInteractions += (genData.interactions || []).length;
                    renderInteractions3D(genData.interactions, 'gen', true);
                }
            } catch (e) {
                console.warn('Failed to compute gen interactions:', e);
            }
        }
    } else {
        // ── Generated ligand is the full-atom view (existing behaviour) ──
        const hasGenSelected = state.activeResultIdx >= 0;

        // Show interactions for reference ligand (dimmed if gen is also showing)
        if (hasRefLigand && state.refLigandVisible) {
            try {
                const refResp = await authFetch(`${API_BASE}/compute-interactions/${state.jobId}?ligand_idx=-1`);
                if (refResp.ok) {
                    const refData = await refResp.json();
                    totalInteractions += (refData.interactions || []).length;
                    renderInteractions3D(refData.interactions, 'ref', hasGenSelected);
                }
            } catch (e) {
                console.warn('Failed to compute ref interactions:', e);
            }
        }

        // Show full interactions for generated ligand
        if (hasGenSelected) {
            try {
                const genResp = await authFetch(`${API_BASE}/compute-interactions/${state.jobId}?ligand_idx=${state.activeResultIdx}`);
                if (genResp.ok) {
                    const genData = await genResp.json();
                    totalInteractions += (genData.interactions || []).length;
                    renderInteractions3D(genData.interactions, 'gen', false);
                }
            } catch (e) {
                console.warn('Failed to compute gen interactions:', e);
            }
        }
    }

    // Provide user feedback
    if (!hasRefLigand && state.activeResultIdx < 0) {
        showToast('Select a generated ligand first to show interactions', 'warning');
        clearInteractions3D();
        return;
    }

    if (btnRef) btnRef.classList.add('active');
    if (totalInteractions > 0) {
        showToast(`Showing ${totalInteractions} interaction(s)`, 'success');
    } else {
        showToast('No interactions found for the selected ligand(s)', 'info');
    }
}

function renderInteractions3D(interactions, source, dimmed) {
    // Collect unique interacting residues for stick display
    const interactingResidues = new Set();
    // dimmed=true → transparent thin ref interactions alongside a generated ligand
    const opacity = dimmed ? 0.3 : 1;
    const cylRadius = dimmed ? 0.04 : 0.06;

    interactions.forEach(inter => {
        const color = INTERACTION_COLORS[inter.type] || VIEWER.interactionFallback;
        const p = inter.protein;
        const l = inter.ligand;

        // Track interacting residues
        interactingResidues.add(`${p.chain}:${p.res_seq}`);

        // Dashed cylinder for the interaction
        const cyl = state.viewer.addCylinder({
            start: { x: p.x, y: p.y, z: p.z },
            end: { x: l.x, y: l.y, z: l.z },
            radius: cylRadius,
            color: color,
            opacity: opacity,
            dashed: true,
            dashLength: 0.15,
            gapLength: 0.08,
            fromCap: 1,
            toCap: 1,
        });
        state.interactionShapes.push(cyl);
    });

    // Show interacting residues as sticks on top of cartoon
    if (state.proteinModel && interactingResidues.size > 0) {
        interactingResidues.forEach(resKey => {
            const [chain, resSeq] = resKey.split(':');
            const sel = { model: state.proteinModel, chain: chain, resi: Number.parseInt(resSeq) };
            state.viewer.addStyle(sel, {
                stick: { radius: 0.12, colorscheme: 'Jmol' },
            });
        });
    }

    state.viewer.render();
}

function clearInteractions3D() {
    state.interactionShapes.forEach(s => {
        try { state.viewer.removeShape(s); } catch (e) { console.debug('Shape already removed:', e.message); }
    });
    state.interactionShapes = [];
    state.showingInteractions = null;

    // Reset protein style to remove residue sticks
    if (state.proteinModel) {
        applyProteinStyle();
    }

    const btnRef = document.getElementById('btn-int-ref');
    if (btnRef) btnRef.classList.remove('active');

    state.viewer.render();
}

// =========================================================================
// Prior Cloud Visualisation (Fragment Growing)
// =========================================================================

// Dark olive pair from --prior-cloud / --prior-center, already converted to
// viewer integers in VIEWER. These were a lavender/purple literal pair, which
// put the cloud, the selection marker and Mn in the same violet family on
// screen in exactly the mode where all three can be visible at once.
const PRIOR_CLOUD_COLOR = VIEWER.priorCloud;
const PRIOR_CENTER_COLOR = VIEWER.priorCenter;  // darker: it is the draggable point
const PRIOR_CLOUD_OPACITY = 0.35;
const PRIOR_CLOUD_RADIUS = 0.35;
const PRIOR_CENTER_RADIUS = 0.55;

/**
 * Render the prior point cloud in the viewer.
 * Called after generation results arrive for fragment_growing mode.
 *
 * @param {Object} cloud  – {center, points, n_atoms, has_prior_center}
 */
function renderPriorCloud(cloud) {
    _clearPriorCloudSpheres();
    if (!cloud?.points || cloud.points.length === 0) return;

    state.priorCloud = cloud;
    state.priorCloudVisible = true;

    // Centre marker (slightly larger, brighter)
    const cs = state.viewer.addSphere({
        center: { x: cloud.center.x, y: cloud.center.y, z: cloud.center.z },
        radius: PRIOR_CENTER_RADIUS,
        color: PRIOR_CENTER_COLOR,
        opacity: 0.5,
    });
    state.priorCloudSpheres.push(cs);

    // Cloud points
    cloud.points.forEach(pt => {
        const s = state.viewer.addSphere({
            center: { x: pt.x, y: pt.y, z: pt.z },
            radius: PRIOR_CLOUD_RADIUS,
            color: PRIOR_CLOUD_COLOR,
            opacity: PRIOR_CLOUD_OPACITY,
        });
        state.priorCloudSpheres.push(s);
    });

    // Show the toggle button
    const btn = document.getElementById('toggle-prior-cloud');
    if (btn) {
        btn.classList.add('active');
    }
    document.getElementById('prior-cloud-sep')?.classList.remove('hidden');
    document.getElementById('prior-cloud-group')?.classList.remove('hidden');

    state.viewer.render();
}

/** Remove all prior-cloud spheres and hide the toggle button. */
function clearPriorCloud() {
    _exitPriorPlacement();
    _clearPriorCloudSpheres();
    state.priorCloud = null;
    state.priorCloudVisible = false;
    state._priorPlacedCenter = null;
    state._priorDrag = null;
    _updatePriorCoordsDisplay(null);

    const btn = document.getElementById('toggle-prior-cloud');
    if (btn) {
        btn.classList.remove('active');
    }
    document.getElementById('prior-cloud-sep')?.classList.add('hidden');
    document.getElementById('prior-cloud-group')?.classList.add('hidden');
    const resetBtn = document.getElementById('reset-prior-pos-btn');
    if (resetBtn) resetBtn.classList.add('hidden');
}

/** Remove only the visual spheres (preserves placement state). */
function _clearPriorCloudSpheres() {
    state.priorCloudSpheres.forEach(s => {
        try { state.viewer.removeShape(s); } catch (e) { console.debug('Shape already removed:', e.message); }
    });
    state.priorCloudSpheres = [];
    if (state.viewer) state.viewer.render();
}

/** Toggle prior-cloud visibility. */
function togglePriorCloud() {
    if (!state.priorCloud) return;

    if (state.priorCloudVisible) {
        // Hide spheres but keep data
        state.priorCloudSpheres.forEach(s => {
            try { state.viewer.removeShape(s); } catch (e) { console.debug('Shape already removed:', e.message); }
        });
        state.priorCloudSpheres = [];
        state.priorCloudVisible = false;
    } else {
        // Re-render from stored data
        state.priorCloudVisible = true;
        const cloud = state.priorCloud;

        const cs = state.viewer.addSphere({
            center: { x: cloud.center.x, y: cloud.center.y, z: cloud.center.z },
            radius: PRIOR_CENTER_RADIUS,
            color: PRIOR_CENTER_COLOR,
            opacity: 0.5,
        });
        state.priorCloudSpheres.push(cs);

        cloud.points.forEach(pt => {
            const s = state.viewer.addSphere({
                center: { x: pt.x, y: pt.y, z: pt.z },
                radius: PRIOR_CLOUD_RADIUS,
                color: PRIOR_CLOUD_COLOR,
                opacity: PRIOR_CLOUD_OPACITY,
            });
            state.priorCloudSpheres.push(s);
        });
    }

    const btn = document.getElementById('toggle-prior-cloud');
    if (btn) btn.classList.toggle('active', state.priorCloudVisible);

    state.viewer.render();
}

// =========================================================================
// Prior Cloud Interactive Placement (Fragment Growing)
// =========================================================================

/**
 * Toggle the "Place Prior Cloud" mode.
 * When active, Shift+click places the cloud center at the clicked 3D position,
 * and Shift+drag moves the cloud in the screen plane.
 * Normal rotation/zoom works without Shift.
 */
function togglePriorPlacement() {
    if (!state.priorCloud) {
        showToast('No prior cloud available — upload a ligand first', 'error');
        return;
    }
    state.priorCloudPlacing = !state.priorCloudPlacing;
    const btn = document.getElementById('place-prior-btn');
    const canvas = document.getElementById('viewer3d');

    if (state.priorCloudPlacing) {
        btn.classList.add('placing');
        btn.innerHTML = '<span id="place-prior-icon"></span> Placing…';
        canvas.classList.add('prior-placing');
        _attachPriorPlacementListeners();
        showToast('Placement mode ON — Shift+click to place, Shift+drag to move the cloud. Release Shift to rotate/zoom normally.', 'success');
    } else {
        btn.classList.remove('placing');
        btn.innerHTML = '<span id="place-prior-icon"></span> Place';
        canvas.classList.remove('prior-placing', 'prior-dragging');
        _detachPriorPlacementListeners();
    }
}

/** Exit placement mode cleanly (e.g. when switching generation modes). */
function _exitPriorPlacement() {
    if (!state.priorCloudPlacing) return;
    state.priorCloudPlacing = false;
    const btn = document.getElementById('place-prior-btn');
    if (btn) {
        btn.classList.remove('placing');
        btn.innerHTML = '<span id="place-prior-icon"></span> Place';
    }
    const canvas = document.getElementById('viewer3d');
    if (canvas) {
        canvas.classList.remove('prior-placing', 'prior-dragging');
    }
    _detachPriorPlacementListeners();
}

/**
 * Reset user-placed prior cloud position back to the default
 * (ligand center of mass or prior center file).
 */
function resetPriorPosition() {
    state._priorPlacedCenter = null;
    _updatePriorCoordsDisplay(null);
    document.getElementById('reset-prior-pos-btn').classList.add('hidden');
    // Re-fetch from server (default position)
    _fetchAndRenderPriorCloudPreview();
    showToast('Prior cloud position reset to default', 'success');
}

/** Update the coordinate display next to the Place button. */
function _updatePriorCoordsDisplay(center) {
    const el = document.getElementById('prior-coords-display');
    if (!el) return;
    if (center) {
        el.textContent = `(${center.x.toFixed(1)}, ${center.y.toFixed(1)}, ${center.z.toFixed(1)})`;
    } else {
        el.textContent = '';
    }
}

// ── Placement event handlers ──

let _priorPlacementHandlers = null;

function _attachPriorPlacementListeners() {
    if (_priorPlacementHandlers) return;
    const canvas = document.getElementById('viewer3d');

    const onMouseDown = (e) => {
        if (!state.priorCloudPlacing || !state.priorCloud) return;
        if (!e.shiftKey) return; // Only intercept when Shift is held

        e.preventDefault();
        e.stopPropagation();

        const rect = canvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;

        // Store drag start state
        state._priorDrag = {
            startX: e.clientX,
            startY: e.clientY,
            screenX: sx,
            screenY: sy,
            startCenter: { ...state.priorCloud.center },
            startPoints: state.priorCloud.points.map(p => ({ ...p })),
            moved: false,
        };
        canvas.classList.add('prior-dragging');
    };

    const onMouseMove = (e) => {
        if (!state._priorDrag) return;

        e.preventDefault();
        e.stopPropagation();

        const dx = e.clientX - state._priorDrag.startX;
        const dy = e.clientY - state._priorDrag.startY;

        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) {
            state._priorDrag.moved = true;
        }

        // Convert screen-space delta to world-space delta using the viewer's
        // model-view-projection setup. the viewer's modelToScreen gives the
        // local screen/world mapping; its pseudoinverse maps screen movement
        // to world movement.
        const worldDelta = _screenDeltaToWorld(dx, dy, state._priorDrag.startCenter);

        // Apply delta to all cloud points
        const sc = state._priorDrag.startCenter;
        const newCenter = {
            x: sc.x + worldDelta.x,
            y: sc.y + worldDelta.y,
            z: sc.z + worldDelta.z,
        };

        const newPoints = state._priorDrag.startPoints.map(p => ({
            x: p.x + worldDelta.x,
            y: p.y + worldDelta.y,
            z: p.z + worldDelta.z,
        }));

        // Update cloud data and re-render spheres
        state.priorCloud.center = newCenter;
        state.priorCloud.points = newPoints;
        _rerenderPriorCloudSpheresDebounced();
    };

    const onMouseUp = (e) => {
        if (!state._priorDrag) return;

        e.preventDefault();
        e.stopPropagation();

        canvas.classList.remove('prior-dragging');

        if (!state._priorDrag.moved) {
            // It was a Shift+click (not a drag) — place the cloud center
            // at the clicked 3D position (finding the closest depth reference)
            const rect = canvas.getBoundingClientRect();
            const sx = e.clientX - rect.left;
            const sy = e.clientY - rect.top;
            _placePriorAtScreenPos(sx, sy);
        }

        // Commit placement
        _commitPriorPlacement();
        state._priorDrag = null;
    };

    const onWheel = (e) => {
        if (!state.priorCloudPlacing || !state.priorCloud || !e.shiftKey) return;

        e.preventDefault();
        e.stopPropagation();

        // Shift+scroll moves the cloud along the camera's depth (Z) axis
        // Scale speed with zoom level for consistent feel
        const viewer = state.viewer;
        const c = state.priorCloud.center;
        const screenC = viewer.modelToScreen(c);
        const probe = viewer.modelToScreen({ x: c.x + 1, y: c.y, z: c.z });
        const pixPerAng = Math.hypot(probe.x - screenC.x, probe.y - screenC.y);
        const speed = Math.max(0.05, 50 / Math.max(pixPerAng, 1));
        const delta = e.deltaY > 0 ? -speed : speed;

        const depthDelta = _screenDepthToWorld(delta);

        state.priorCloud.center.x += depthDelta.x;
        state.priorCloud.center.y += depthDelta.y;
        state.priorCloud.center.z += depthDelta.z;

        state.priorCloud.points.forEach(p => {
            p.x += depthDelta.x;
            p.y += depthDelta.y;
            p.z += depthDelta.z;
        });

        _rerenderPriorCloudSpheres();
        _commitPriorPlacement();
    };

    // Use capture phase to intercept before Mol*'s own camera controls
    canvas.addEventListener('mousedown', onMouseDown, true);
    document.addEventListener('mousemove', onMouseMove, true);
    document.addEventListener('mouseup', onMouseUp, true);
    canvas.addEventListener('wheel', onWheel, { capture: true, passive: false });

    const onKeyDown = (e) => {
        if (e.key === 'Escape' && state.priorCloudPlacing) {
            togglePriorPlacement();
        }
    };
    document.addEventListener('keydown', onKeyDown);

    const onBlur = () => {
        if (state._priorDrag) {
            const canvasEl = document.getElementById('viewer3d');
            if (canvasEl) canvasEl.classList.remove('prior-dragging');
            _commitPriorPlacement();
            state._priorDrag = null;
        }
    };
    window.addEventListener('blur', onBlur);

    _priorPlacementHandlers = { onMouseDown, onMouseMove, onMouseUp, onWheel, onKeyDown, onBlur };
}

function _detachPriorPlacementListeners() {
    if (!_priorPlacementHandlers) return;
    const canvas = document.getElementById('viewer3d');
    const h = _priorPlacementHandlers;

    canvas.removeEventListener('mousedown', h.onMouseDown, true);
    document.removeEventListener('mousemove', h.onMouseMove, true);
    document.removeEventListener('mouseup', h.onMouseUp, true);
    canvas.removeEventListener('wheel', h.onWheel, true);
    document.removeEventListener('keydown', h.onKeyDown);
    window.removeEventListener('blur', h.onBlur);

    _priorPlacementHandlers = null;
    state._priorDrag = null;
}

/**
 * Convert a screen-space pixel delta (dx, dy) to a world-space delta vector.
 *
 * Uses the viewer's modelToScreen to compute the mapping between screen
 * axes and world axes, accounting for the current zoom level.
 */
function _screenDeltaToWorld(dx, dy, refCenter) {
    // Convert screen-space pixel delta to world-space delta via differential
    // projection. Uses the viewer's modelToScreen to build a local Jacobian,
    // then computes the pseudoinverse to map 2D screen displacement back to 3D.
    const viewer = state.viewer;
    const c = refCenter || state.priorCloud?.center;
    if (!c) return { x: 0, y: 0, z: 0 };

    // Get screen position of the reference center
    const screenCenter = viewer.modelToScreen({ x: c.x, y: c.y, z: c.z });

    // Project small world-space offsets to screen, compute the
    // screen-to-world ratio, then scale.
    const eps = 1;  // 1 Angstrom probe
    const probeX = viewer.modelToScreen({ x: c.x + eps, y: c.y, z: c.z });
    const probeY = viewer.modelToScreen({ x: c.x, y: c.y + eps, z: c.z });
    const probeZ = viewer.modelToScreen({ x: c.x, y: c.y, z: c.z + eps });

    // Screen-space displacements per 1Å along each world axis
    const dxWx = probeX.x - screenCenter.x;
    const dyWx = probeX.y - screenCenter.y;
    const dxWy = probeY.x - screenCenter.x;
    const dyWy = probeY.y - screenCenter.y;
    const dxWz = probeZ.x - screenCenter.x;
    const dyWz = probeZ.y - screenCenter.y;

    // Solve 2D linear system: [dxWx dxWy dxWz] [wx]   [dx]
    //                         [dyWx dyWy dyWz] [wy] = [dy]
    // Since this is under-determined (3 unknowns, 2 equations), we pick
    // the minimum-norm solution in the screen plane (ignore depth movement
    // for XY drag — depth is handled by Shift+scroll).
    // We use the pseudoinverse approach: A^T (A A^T)^-1 b
    const A = [
        [dxWx, dxWy, dxWz],
        [dyWx, dyWy, dyWz],
    ];

    // A * A^T  (2x2 matrix)
    const AAT = [
        [A[0][0] * A[0][0] + A[0][1] * A[0][1] + A[0][2] * A[0][2],
        A[0][0] * A[1][0] + A[0][1] * A[1][1] + A[0][2] * A[1][2]],
        [A[1][0] * A[0][0] + A[1][1] * A[0][1] + A[1][2] * A[0][2],
        A[1][0] * A[1][0] + A[1][1] * A[1][1] + A[1][2] * A[1][2]],
    ];

    const det = AAT[0][0] * AAT[1][1] - AAT[0][1] * AAT[1][0];
    if (Math.abs(det) < 1e-12) return { x: 0, y: 0, z: 0 };

    // (A A^T)^-1
    const AATinv = [
        [AAT[1][1] / det, -AAT[0][1] / det],
        [-AAT[1][0] / det, AAT[0][0] / det],
    ];

    // (A A^T)^-1 * b
    const tmp = [
        AATinv[0][0] * dx + AATinv[0][1] * dy,
        AATinv[1][0] * dx + AATinv[1][1] * dy,
    ];

    // A^T * tmp = world delta
    return {
        x: A[0][0] * tmp[0] + A[1][0] * tmp[1],
        y: A[0][1] * tmp[0] + A[1][1] * tmp[1],
        z: A[0][2] * tmp[0] + A[1][2] * tmp[1],
    };
}

/**
 * Convert a depth delta (in arbitrary units) to a world-space displacement
 * along the camera's viewing direction.
 */
function _screenDepthToWorld(delta) {
    const viewer = state.viewer;
    const c = state.priorCloud?.center;
    if (!c) return { x: 0, y: 0, z: 0 };

    const screenC = viewer.modelToScreen({ x: c.x, y: c.y, z: c.z });
    const eps = 1;

    // Probe along each axis to find which world direction corresponds to screen depth
    const probeX = viewer.modelToScreen({ x: c.x + eps, y: c.y, z: c.z });
    const probeY = viewer.modelToScreen({ x: c.x, y: c.y + eps, z: c.z });
    const probeZ = viewer.modelToScreen({ x: c.x, y: c.y, z: c.z + eps });

    // Screen Z component per world axis
    const dzWx = probeX.z - screenC.z;
    const dzWy = probeY.z - screenC.z;
    const dzWz = probeZ.z - screenC.z;

    // Normalize to get the world-space direction of screen depth
    const norm = Math.hypot(dzWx, dzWy, dzWz);
    if (norm < 1e-12) return { x: 0, y: 0, z: 0 };

    return {
        x: (dzWx / norm) * delta,
        y: (dzWy / norm) * delta,
        z: (dzWz / norm) * delta,
    };
}

/**
 * Place the prior cloud center at a 3D position derived from the screen
 * click. Uses the ligand center of mass depth as the reference depth plane.
 */
function _placePriorAtScreenPos(sx, sy) {
    if (!state.priorCloud || !state.ligandData) return;
    const viewer = state.viewer;

    // Use the current cloud center's screen position for depth reference
    const c = state.priorCloud.center;
    const screenC = viewer.modelToScreen(c);

    // Project back: find the world point at (sx, sy) at the same depth as the cloud center
    // Using the same differential approach as _screenDeltaToWorld
    const dx = sx - screenC.x;
    const dy = sy - screenC.y;

    const worldDelta = _screenDeltaToWorld(dx, dy);

    // Shift all cloud points by this delta
    const oldCenter = { ...state.priorCloud.center };
    state.priorCloud.center = {
        x: oldCenter.x + worldDelta.x,
        y: oldCenter.y + worldDelta.y,
        z: oldCenter.z + worldDelta.z,
    };

    state.priorCloud.points = state.priorCloud.points.map(p => ({
        x: p.x - oldCenter.x + state.priorCloud.center.x,
        y: p.y - oldCenter.y + state.priorCloud.center.y,
        z: p.z - oldCenter.z + state.priorCloud.center.z,
    }));

    _rerenderPriorCloudSpheres();
}

/** Re-draw all prior cloud spheres at their current positions. */
function _rerenderPriorCloudSpheres() {
    // Remove existing spheres
    state.priorCloudSpheres.forEach(s => {
        try { state.viewer.removeShape(s); } catch (e) { console.debug('Shape already removed:', e.message); }
    });
    state.priorCloudSpheres = [];

    if (!state.priorCloud || !state.priorCloudVisible) return;

    const cloud = state.priorCloud;

    // Centre marker
    const cs = state.viewer.addSphere({
        center: { x: cloud.center.x, y: cloud.center.y, z: cloud.center.z },
        radius: PRIOR_CENTER_RADIUS,
        color: PRIOR_CENTER_COLOR,
        opacity: 0.5,
    });
    state.priorCloudSpheres.push(cs);

    // Cloud points
    cloud.points.forEach(pt => {
        const s = state.viewer.addSphere({
            center: { x: pt.x, y: pt.y, z: pt.z },
            radius: PRIOR_CLOUD_RADIUS,
            color: PRIOR_CLOUD_COLOR,
            opacity: PRIOR_CLOUD_OPACITY,
        });
        state.priorCloudSpheres.push(s);
    });

    state.viewer.render();
}

/** Debounced version of _rerenderPriorCloudSpheres for use during drag. */
let _priorRenderRAF = null;
function _rerenderPriorCloudSpheresDebounced() {
    if (_priorRenderRAF) return;
    _priorRenderRAF = requestAnimationFrame(() => {
        _rerenderPriorCloudSpheres();
        _priorRenderRAF = null;
    });
}

/**
 * Commit the current cloud center as the user's chosen placement.
 * Stores coordinates locally and updates the display.
 */
function _commitPriorPlacement() {
    if (!state.priorCloud) return;

    const center = state.priorCloud.center;
    state._priorPlacedCenter = { ...center };
    // No _recoveryLossFixed('priorCenter') here either, for the reason given in
    // _updateSubstructurePriorCloud(): this centre can be cleared again, and
    // ↺ Reset clearing it means "fall back to the file or the default" — with
    // the file gone that is the default, silently, which is exactly what the
    // refusal exists to stop.
    _updatePriorCoordsDisplay(center);

    const resetBtn = document.getElementById('reset-prior-pos-btn');
    if (resetBtn) resetBtn.classList.remove('hidden');
}

// =========================================================================
// Auto-Highlight Inpainting Mask
// =========================================================================

function clearAutoHighlight() {
    state.autoHighlightSpheres.forEach(s => {
        try { state.viewer.removeShape(s); } catch (e) { console.debug('Shape already removed:', e.message); }
    });
    state.autoHighlightSpheres = [];
    _hideInpaintingLegend();
}

/**
 * Restore auto-highlight spheres if an inpainting mode is active and
 * the ref ligand is visible. Called when switching back from protein view.
 */
function _restoreAutoHighlight() {
    if (!state.refLigandVisible) return;
    const autoModes = ['scaffold_hopping', 'scaffold_elaboration', 'linker_inpainting', 'core_growing', 'fragment_growing'];
    if (autoModes.includes(state.genMode) && state.ligandData && state.jobId && state.autoHighlightSpheres.length === 0) {
        fetchAndHighlightInpaintingMask(state.genMode);
    }
}

async function fetchAndHighlightInpaintingMask(mode) {
    if (!state.jobId || !state.ligandData) return;
    // A session restore that HAS a saved selection draws the highlight from it:
    // onModeChange() gets here before that selection is back, so the server's
    // default mask would land after it and contradict the selection chips. With
    // no saved selection the default mask is what the request falls back to, so
    // it is also what the screen should show — let the fetch through, as for
    // fragment_growing, which keeps no selection at all.
    if (state._restoringSession && state._restoreMaskFromSaved && _ATOM_SELECT_MODES.has(mode)) return;
    // Don't add highlight spheres when the ref ligand is hidden
    if (!state.refLigandVisible) return;
    clearAutoHighlight();

    try {
        let maskUrl = `${API_BASE}/inpainting-mask/${state.jobId}?mode=${mode}`;
        if (mode === 'core_growing' && state._ringSystemIndex !== undefined) {
            maskUrl += `&ring_system_index=${state._ringSystemIndex}`;
        }
        const resp = await authFetch(maskUrl);
        if (!resp.ok) {
            if (resp.status === 501) {
                console.warn('Inpainting mask not available');
                return;
            }
            throw new Error(await resp.text());
        }
        const data = await resp.json();

        // Re-check after async fetch: user may have changed mode or hidden the ligand
        if (!state.refLigandVisible) return;
        if (state.genMode !== mode) return;

        // Modes where selected atoms are KEPT fixed (show blue blobs)
        const fixedModes = ['core_growing', 'fragment_growing'];
        const isFixedMode = fixedModes.includes(mode);

        // For fixed-atom modes, highlight BOTH fixed (blue) and replaced (red).
        // For replaced-atom modes, highlight the replaced atoms in red.
        const fixedIndices = data.fixed || [];
        const replacedIndices = data.replaced || [];

        // Pre-populate fixedAtoms with the auto-detected replaced atoms
        // so the user can shift+click to modify them
        if (_ATOM_SELECT_MODES.has(mode) && mode !== 'substructure_inpainting') {
            // Only pre-populate if user hasn't already made a manual selection
            if (state.fixedAtoms.size === 0) {
                // Filter to heavy atoms only for fixedAtoms
                replacedIndices.forEach(idx => {
                    const a = state.ligandData._atomByIdx.get(idx);
                    if (a && a.atomicNum !== 1) {
                        state.fixedAtoms.add(idx);
                    }
                });
                // Store the auto-detected mask for reference
                state._autoDetectedMask = new Set(state.fixedAtoms);
                updateSelectionUI();
            }
        }

        // Draw fixed atoms (blue) – only for modes that keep atoms fixed
        if (isFixedMode) {
            fixedIndices.forEach(idx => {
                const atom = state.ligandData._atomByIdx.get(idx);
                if (!atom || atom.atomicNum === 1) return;
                const pos = { x: atom.x, y: atom.y, z: atom.z };
                const pair = _addDualSphere(state.viewer, pos, COLORS.kept);
                state.autoHighlightSpheres.push(pair.inner, pair.outer);
            });
        }

        // Draw replaced atoms (red) – all modes show these
        replacedIndices.forEach(idx => {
            const atom = state.ligandData._atomByIdx.get(idx);
            if (!atom || atom.atomicNum === 1) return;
            const pos = { x: atom.x, y: atom.y, z: atom.z };
            const pair = _addDualSphere(state.viewer, pos, COLORS.replaced);
            state.autoHighlightSpheres.push(pair.inner, pair.outer);
        });

        state.viewer.render();

        // Count only heavy atoms (skip H) for accurate legend labels
        const nFixedHeavy = fixedIndices.filter(idx => {
            const a = state.ligandData._atomByIdx.get(idx);
            return a && a.atomicNum !== 1;
        }).length;
        const nReplacedHeavy = replacedIndices.filter(idx => {
            const a = state.ligandData._atomByIdx.get(idx);
            return a && a.atomicNum !== 1;
        }).length;

        // Show inline legend
        _showInpaintingLegend(mode, nFixedHeavy, nReplacedHeavy, isFixedMode);
    } catch (e) {
        console.warn('Failed to fetch inpainting mask:', e);
    }
}

/**
 * Sync the auto-highlight spheres to reflect manual atom selection changes.
 * Rebuild the visual highlighting based on the current fixedAtoms set.
 */
function _syncAutoHighlightWithSelection() {
    if (!state.ligandData) return;
    // Clear old auto-highlight spheres
    state.autoHighlightSpheres.forEach(s => {
        try { state.viewer.removeShape(s); } catch (e) { console.debug('Shape already removed:', e.message); }
    });
    state.autoHighlightSpheres = [];

    const fixedModes = ['core_growing', 'fragment_growing'];
    const isFixedMode = fixedModes.includes(state.genMode);
    const totalHeavy = state.ligandData?.num_heavy_atoms || 0;

    // Draw all non-selected atoms (kept/fixed) in blue for fixed modes
    // Draw all selected atoms (to-be-replaced) in red
    state.ligandData._atomByIdx.forEach((atom, idx) => {
        if (atom.atomicNum === 1) return;
        const isSelected = state.fixedAtoms.has(idx);
        if (isFixedMode) {
            const color = isSelected ? COLORS.replaced : COLORS.kept;
            const pos = { x: atom.x, y: atom.y, z: atom.z };
            const pair = _addDualSphere(state.viewer, pos, color);
            state.autoHighlightSpheres.push(pair.inner, pair.outer);
        } else if (isSelected) {
            // For replaced-atom modes, only show selected atoms in red
            const pos = { x: atom.x, y: atom.y, z: atom.z };
            const pair = _addDualSphere(state.viewer, pos, COLORS.replaced);
            state.autoHighlightSpheres.push(pair.inner, pair.outer);
        }
    });

    state.viewer.render();

    // Update legend with current counts
    const nSelected = state.fixedAtoms.size;
    const nFixed = totalHeavy - nSelected;
    _showInpaintingLegend(state.genMode, nFixed, nSelected, isFixedMode);
}

/** Show a small legend below the mode selector explaining the blob colors. */
function _showInpaintingLegend(mode, nFixed, nReplaced, isFixedMode) {
    let legend = document.getElementById('inpainting-legend');
    if (!legend) {
        legend = document.createElement('div');
        legend.id = 'inpainting-legend';
        legend.className = 'inpainting-legend';
        // Insert after the mode-selector container
        const modeSelector = document.querySelector('.mode-selector');
        if (modeSelector) {
            modeSelector.after(legend);
        } else {
            return;
        }
    }

    if (mode === 'substructure_inpainting') {
        // Substructure mode: user-selected atoms will be replaced/regenerated
        const nSelected = nReplaced;
        const nKept = nFixed;
        legend.innerHTML = `
            <div class="legend-row">
                <span class="legend-dot" style="background:${COLORS.keptSwatch}"></span>
                <span>Fixed (${nKept} atoms)</span>
            </div>
            <div class="legend-row">
                <span class="legend-dot" style="background:${COLORS.replacedSwatch}"></span>
                <span>To-be-generated (${nSelected} atoms)</span>
            </div>
        `;
    } else if (isFixedMode) {
        // For fragment_growing, the "replaced" count is 0 — show grow_size instead
        const isFragGrowing = (mode === 'fragment_growing');
        const growSize = isFragGrowing
            ? _growSizeValue()
            : nReplaced;
        const replacedLabel = isFragGrowing
            ? `To-be-generated (${growSize} atoms)`
            : `To-be-replaced (${nReplaced} atoms)`;

        legend.innerHTML = `
            <div class="legend-row">
                <span class="legend-dot" style="background:${COLORS.keptSwatch}"></span>
                <span>To-be-fixed (${nFixed} atoms)</span>
            </div>
            <div class="legend-row">
                <span class="legend-dot" style="background:${COLORS.replacedSwatch}"></span>
                <span>${replacedLabel}</span>
            </div>
        `;
    } else {
        legend.innerHTML = `
            <div class="legend-row">
                <span class="legend-dot" style="background:${COLORS.replacedSwatch}"></span>
                <span>To-be-replaced (${nReplaced} atoms)</span>
            </div>
        `;
    }
    legend.classList.remove('hidden');
}

function _hideInpaintingLegend() {
    const legend = document.getElementById('inpainting-legend');
    if (legend) legend.classList.add('hidden');
}

// =========================================================================
// Modal Utilities
// =========================================================================

function openModal(id) {
    const modal = document.getElementById(id);
    if (modal) modal.classList.remove('hidden');
}

function closeModal(id) {
    const modal = document.getElementById(id);
    if (modal) {
        // Purge any Plotly plots to free WebGL/canvas resources. The three
        // analysis views have moved into the viewer pane as sub-tabs, so no
        // dialog currently holds a plot; the sweep stays as a guard for any
        // that lands in one later.
        modal.querySelectorAll('[id^="propspace-plot-"], #chemspace-plot, [id^="affinity-plot-"]').forEach(el => {
            try { Plotly.purge(el); } catch (e) { console.debug('Plot already purged:', e.message); }
        });
        modal.classList.add('hidden');
        modal._returnFocus?.focus();
        modal._returnFocus = null;
    }
}

function onModalOverlayClick(event, modalId) {
    if (event.target.classList.contains('modal-overlay') || event.target.classList.contains('al-overlay')) {
        closeModal(modalId);
    }
}

// Close modals on ESC key
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        document.querySelectorAll('.modal-overlay:not(.hidden)').forEach(m => {
            closeModal(m.id);
        });
    }
});

// =========================================================================
// Chemical Space Visualization
// =========================================================================

let _chemSpaceCurrentMethod = 'pca';

async function showChemicalSpace() {
    if (!state.jobId || (state.generatedResults.length === 0 && state.allGeneratedResults.length === 0)) {
        showToast('Generate ligands first', 'error');
        return;
    }
    setViewerView('chemspace');
    // This loader always draws PCA; make the method toggle say so.
    document.querySelectorAll('#chemspace-method-toggle .method-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.method === 'pca');
    });
    await _fetchAndRenderChemSpace('pca');
}

function switchChemSpaceMethod(method) {
    // Update toggle buttons
    document.querySelectorAll('#chemspace-method-toggle .method-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.method === method);
    });
    _fetchAndRenderChemSpace(method);
}

async function _fetchAndRenderChemSpace(method) {
    _chemSpaceCurrentMethod = method;
    const stamp = _analysisStamp();
    document.getElementById('chemspace-view')?.removeAttribute('data-stamp');
    const loading = document.getElementById('chemspace-loading');
    const plotDiv = document.getElementById('chemspace-plot');
    loading.classList.remove('hidden');
    plotDiv.innerHTML = '';

    try {
        const resp = await authFetch(`${API_BASE}/chemical-space/${state.jobId}?method=${method}`);
        if (!resp.ok) {
            const errText = await resp.text();
            throw new Error(errText);
        }
        const data = await resp.json();
        loading.classList.add('hidden');
        data.ligands = _filterLigandsBySelection(data.ligands);
        if (data.ligands.length === 0) {
            plotDiv.innerHTML = '<div class="modal-error">No ligands selected. Use the checkboxes or Select All to choose ligands for visualization.</div>';
            return;
        }
        _renderChemSpacePlot(data);
        _markAnalysisFresh('chemspace', stamp);
    } catch (e) {
        loading.classList.add('hidden');
        plotDiv.innerHTML = `<div class="modal-error">Failed to compute chemical space: ${escapeHtml(e.message)}</div>`;
    }
}

function _renderChemSpacePlot(data) {
    const plotDiv = document.getElementById('chemspace-plot');
    if (typeof Plotly === 'undefined') {
        plotDiv.innerHTML = '<div class="modal-error">Plotly.js failed to load. Check your internet connection.</div>';
        return;
    }
    const method = data.method;

    // Axis labels
    const axisLabels = {
        pca: ['PC 1', 'PC 2'],
        tsne: ['t-SNE 1', 't-SNE 2'],
        umap: ['UMAP 1', 'UMAP 2'],
    };
    const [xLabel, yLabel] = axisLabels[method] || ['Dim 1', 'Dim 2'];

    // Group ligands by iteration round
    const roundMap = new Map(); // iteration → [{x,y,text,idx,localIdx,iteration}]
    data.ligands.forEach(l => {
        const iter = l.iteration ?? 0;
        if (!roundMap.has(iter)) roundMap.set(iter, []);
        const p = l.properties || {};
        roundMap.get(iter).push({
            x: l.x, y: l.y, idx: l.idx, localIdx: l.local_idx ?? l.idx, iteration: iter,
            text: `<b>Round ${iter + 1} · Ligand #${(l.local_idx ?? l.idx) + 1}</b><br>` +
                `MW: ${p.MolWt ?? '–'}<br>` +
                `LogP: ${p.LogP ?? '–'}<br>` +
                `TPSA: ${p.TPSA ?? '–'}<br>` +
                `Fsp3: ${p.FractionCSP3 ?? '–'}<br>` +
                `HBA: ${p.NumHAcceptors ?? '–'}<br>` +
                `RotBonds: ${p.NumRotatableBonds ?? '–'}`,
        });
    });

    // Build one trace per round
    const useGl = data.ligands.length > 500;
    const traces = [];
    const sortedRounds = Array.from(roundMap.keys()).sort((a, b) => a - b);
    const latestIter = sortedRounds.length > 0 ? sortedRounds.at(-1) : 0;

    // ── KDE density contours (one per round, rendered behind scatter points) ──
    const MIN_POINTS_FOR_KDE = 5;
    sortedRounds.forEach(iter => {
        const pts = roundMap.get(iter);
        if (pts.length < MIN_POINTS_FOR_KDE) return;
        const rc = _roundColor(iter);
        const [lr, lg, lb] = _hexToRgb(rc.line);
        traces.push({
            x: pts.map(p => p.x),
            y: pts.map(p => p.y),
            type: 'histogram2dcontour',
            colorscale: _buildKdeColorscale(rc.fill),
            ncontours: 12,
            showscale: false,
            showlegend: false,
            hoverinfo: 'skip',
            contours: {
                coloring: 'fill',
                showlines: true,
            },
            line: { width: 0.5, color: `rgba(${lr},${lg},${lb},0.25)` },
        });
    });

    sortedRounds.forEach(iter => {
        const pts = roundMap.get(iter);
        const rc = _roundColor(iter);
        traces.push({
            x: pts.map(p => p.x),
            y: pts.map(p => p.y),
            mode: 'markers',
            type: useGl ? 'scattergl' : 'scatter',
            name: `Round ${iter + 1}`,
            text: pts.map(p => p.text),
            hovertemplate: '%{text}<extra></extra>',
            customdata: pts.map(p => ({ localIdx: p.localIdx, iteration: p.iteration })),
            marker: {
                size: 9,
                color: rc.fill,
                line: { width: 1.5, color: rc.line },
                opacity: 0.85,
            },
        });
    });

    // Reference ligand trace
    const refP = data.reference.properties || {};
    const refText = `<b>Reference Ligand</b><br>` +
        `MW: ${refP.MolWt ?? '–'}<br>` +
        `LogP: ${refP.LogP ?? '–'}<br>` +
        `TPSA: ${refP.TPSA ?? '–'}<br>` +
        `Fsp3: ${refP.FractionCSP3 ?? '–'}<br>` +
        `HBA: ${refP.NumHAcceptors ?? '–'}<br>` +
        `RotBonds: ${refP.NumRotatableBonds ?? '–'}`;

    traces.push({
        x: [data.reference.x],
        y: [data.reference.y],
        mode: 'markers',
        type: 'scatter',
        name: 'Reference',
        text: [refText],
        hovertemplate: '%{text}<extra></extra>',
        marker: {
            size: 16,
            color: CHART.reference,
            symbol: 'x',
            line: { width: 2.5, color: CHART.referenceEdge },
            opacity: 1,
        },
    });

    // Original ligand trace (shown when reference has been swapped)
    if (data.original) {
        const origP = data.original.properties || {};
        const origText = `<b>Original Ligand</b><br>` +
            `MW: ${origP.MolWt ?? '–'}<br>` +
            `LogP: ${origP.LogP ?? '–'}<br>` +
            `TPSA: ${origP.TPSA ?? '–'}<br>` +
            `Fsp3: ${origP.FractionCSP3 ?? '–'}<br>` +
            `HBA: ${origP.NumHAcceptors ?? '–'}<br>` +
            `RotBonds: ${origP.NumRotatableBonds ?? '–'}`;

        traces.push({
            x: [data.original.x],
            y: [data.original.y],
            mode: 'markers',
            type: 'scatter',
            name: 'Original',
            text: [origText],
            hovertemplate: '%{text}<extra></extra>',
            marker: {
                size: 14,
                color: CHART.original,
                symbol: 'diamond',
                line: { width: 2, color: CHART.originalEdge },
                opacity: 1,
            },
        });
    }

    const layout = {
        ...CHART.base,
        xaxis: {
            title: xLabel,
            gridcolor: CHART.grid,
            zerolinecolor: CHART.zeroline,
        },
        yaxis: {
            title: yLabel,
            gridcolor: CHART.grid,
            zerolinecolor: CHART.zeroline,
        },
        plot_bgcolor: CHART.plotBg,
        paper_bgcolor: 'transparent',
        margin: { l: 60, r: 30, t: 30, b: 60 },
        font: { family: CHART.font, size: 13, color: CHART.text },
        legend: {
            x: 1, y: 1, xanchor: 'right',
            bgcolor: CHART.panelBg,
            bordercolor: CHART.panelBorder,
            borderwidth: 1,
        },
        hovermode: 'closest',
    };

    const config = {
        responsive: true,
        displayModeBar: true,
        modeBarButtonsToRemove: ['lasso2d', 'select2d'],
        displaylogo: false,
    };

    Plotly.purge(plotDiv);
    Plotly.newPlot(plotDiv, traces, layout, config);

    // Click on generated ligand dot → show that ligand in the sidebar
    // Only responds to clicks on the latest round (those are in state.generatedResults)
    plotDiv.on('plotly_click', (eventData) => {
        const point = eventData.points[0];
        if (point?.data.name === 'Reference') return;
        const cd = point?.customdata;
        if (cd && cd.iteration === latestIter) {
            // cd.localIdx is the ORIGINAL index; translate to the current array
            // position so rank & select still selects the clicked ligand.
            const pos = _originalIdxToPosition(cd.localIdx);
            if (pos >= 0) showGeneratedLigand(pos);
        }
    });
}

// =========================================================================
// Property Space Visualization (Violin Plots)
// =========================================================================

async function showPropertySpace() {
    if (!state.jobId || (state.generatedResults.length === 0 && state.allGeneratedResults.length === 0)) {
        showToast('Generate ligands first', 'error');
        return;
    }
    setViewerView('propspace');
    const stamp = _analysisStamp();
    document.getElementById('propspace-view')?.removeAttribute('data-stamp');

    const loading = document.getElementById('propspace-loading');
    const grid = document.getElementById('propspace-grid');
    loading.classList.remove('hidden');
    grid.innerHTML = '';

    try {
        const resp = await authFetch(`${API_BASE}/property-space/${state.jobId}`);
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();
        loading.classList.add('hidden');
        data.ligands = _filterLigandsBySelection(data.ligands);
        if (data.ligands.length === 0) {
            grid.innerHTML = '<div class="modal-error">No ligands selected. Use the checkboxes or Select All to choose ligands for visualization.</div>';
            return;
        }
        _renderPropertySpacePlots(data);
        _markAnalysisFresh('propspace', stamp);
    } catch (e) {
        loading.classList.add('hidden');
        grid.innerHTML = `<div class="modal-error">Failed to compute properties: ${escapeHtml(e.message)}</div>`;
    }
}

function _renderPropertySpacePlots(data) {
    const grid = document.getElementById('propspace-grid');
    grid.innerHTML = '';
    if (typeof Plotly === 'undefined') {
        grid.innerHTML = '<div class="modal-error">Plotly.js failed to load. Check your internet connection.</div>';
        return;
    }

    const refProps = data.reference || {};
    const origProps = data.original || null;
    const allProps = data.property_names || [];
    const contProps = new Set(data.continuous_properties || []);

    // Determine distinct iterations present in the data
    const iterations = new Set(data.ligands.map(l => l.iteration ?? 0));
    const sortedIters = Array.from(iterations).sort((a, b) => a - b);
    const multiRound = sortedIters.length > 1;

    allProps.forEach(propName => { // NOSONAR
        // Collect values per round for this property
        const roundValues = new Map(); // iteration → values[]
        data.ligands.forEach(lig => {
            const v = lig.properties?.[propName];
            if (v === null || v === undefined) return;
            const iter = lig.iteration ?? 0;
            if (!roundValues.has(iter)) roundValues.set(iter, []);
            roundValues.get(iter).push(v);
        });
        // Skip if no values at all
        const totalValues = Array.from(roundValues.values()).reduce((s, a) => s + a.length, 0);
        if (totalValues === 0) return;

        const refVal = refProps[propName];
        const origVal = origProps?.[propName] ?? null;
        const hasOrig = origVal !== null && origVal !== undefined;
        const isContinuous = contProps.has(propName);
        const hasRef = refVal !== null && refVal !== undefined;

        // Create container div
        const div = document.createElement('div');
        div.className = 'propspace-cell';
        const plotId = `propspace-plot-${propName}`;
        div.innerHTML = `<div id="${plotId}" class="propspace-violin"></div>`;
        grid.appendChild(div);

        // Format display name
        const displayName = _propDisplayName(propName);

        if (isContinuous) {
            const traces = [];
            sortedIters.forEach(iter => {
                const vals = roundValues.get(iter);
                if (!vals || vals.length === 0) return;
                const rc = _roundColor(iter);
                traces.push({
                    type: 'violin',
                    y: vals,
                    name: `Round ${iter + 1}`,
                    box: { visible: true },
                    meanline: { visible: true },
                    fillcolor: rc.fillAlpha,
                    line: { color: rc.line, width: 1.5 },
                    points: vals.length <= 50 ? 'all' : false,
                    jitter: 0.3,
                    pointpos: -1.5,
                    marker: { color: rc.line, size: 4, opacity: 0.6 },
                    hoverinfo: 'y',
                    spanmode: 'hard',
                });
            });

            const annotations = [];
            if (hasRef) {
                annotations.push({
                    y: refVal, x: 0, xref: 'x', yref: 'y',
                    text: `Ref: ${typeof refVal === 'number' ? refVal.toFixed(2) : refVal}`,
                    showarrow: true, arrowhead: 0, arrowwidth: 1.5, arrowcolor: CHART.reference,
                    ax: 65, ay: 0,
                    font: { color: CHART.reference, size: 11, family: CHART.fontData },
                    bgcolor: CHART.panelBg, bordercolor: CHART.reference, borderwidth: 1, borderpad: 3,
                });
            }
            if (hasOrig) {
                annotations.push({
                    y: origVal, x: 0, xref: 'x', yref: 'y',
                    text: `Orig: ${typeof origVal === 'number' ? origVal.toFixed(2) : origVal}`,
                    showarrow: true, arrowhead: 0, arrowwidth: 1.5, arrowcolor: CHART.original,
                    ax: -65, ay: 0,
                    font: { color: CHART.original, size: 11, family: CHART.fontData },
                    bgcolor: CHART.panelBg, bordercolor: CHART.original, borderwidth: 1, borderpad: 3,
                });
            }

            const shapes = [];
            if (hasRef) {
                shapes.push({
                    type: 'line', xref: 'paper', x0: 0.05, x1: 0.95,
                    y0: refVal, y1: refVal, yref: 'y',
                    line: { color: CHART.reference, width: 2, dash: 'dash' },
                });
            }
            if (hasOrig) {
                shapes.push({
                    type: 'line', xref: 'paper', x0: 0.05, x1: 0.95,
                    y0: origVal, y1: origVal, yref: 'y',
                    line: { color: CHART.original, width: 2, dash: 'dot' },
                });
            }

            Plotly.newPlot(plotId, traces, {
                ...CHART.base,
                yaxis: { gridcolor: CHART.grid, zeroline: false },
                xaxis: { title: { text: displayName, font: { size: 12 } }, showticklabels: multiRound, zeroline: false },
                plot_bgcolor: CHART.plotBg,
                paper_bgcolor: 'transparent',
                margin: { l: 55, r: 20, t: 20, b: 45 },
                font: { family: CHART.font, size: 11, color: CHART.text },
                showlegend: multiRound,
                legend: multiRound ? { x: 1, y: 1, xanchor: 'right', bgcolor: CHART.panelBg } : undefined,
                annotations: annotations,
                shapes: shapes,
            }, { responsive: true, displayModeBar: false });
        } else {
            // Histogram — overlay one per round
            const traces = [];
            sortedIters.forEach(iter => {
                const vals = roundValues.get(iter);
                if (!vals || vals.length === 0) return;
                const rc = _roundColor(iter);
                traces.push({
                    type: 'histogram',
                    x: vals,
                    name: `Round ${iter + 1}`,
                    marker: {
                        color: rc.fillAlpha,
                        line: { color: rc.line, width: 1 },
                    },
                    hoverinfo: 'x+y',
                    xbins: { size: 1 },
                    opacity: multiRound ? 0.7 : 1,
                });
            });

            const annotations = [];
            const shapes = [];
            if (hasRef) {
                shapes.push({
                    type: 'line', yref: 'paper', y0: 0, y1: 1,
                    x0: refVal, x1: refVal, xref: 'x',
                    line: { color: CHART.reference, width: 2.5, dash: 'dash' },
                });
                annotations.push({
                    x: refVal, y: 1, xref: 'x', yref: 'paper',
                    text: `Ref: ${refVal}`, showarrow: false,
                    font: { color: CHART.reference, size: 11, family: CHART.fontData },
                    bgcolor: CHART.panelBg, bordercolor: CHART.reference, borderwidth: 1, borderpad: 3, yanchor: 'bottom',
                });
            }
            if (hasOrig) {
                shapes.push({
                    type: 'line', yref: 'paper', y0: 0, y1: 1,
                    x0: origVal, x1: origVal, xref: 'x',
                    line: { color: CHART.original, width: 2, dash: 'dot' },
                });
                annotations.push({
                    x: origVal, y: 0.9, xref: 'x', yref: 'paper',
                    text: `Orig: ${origVal}`, showarrow: false,
                    font: { color: CHART.original, size: 11, family: CHART.fontData },
                    bgcolor: CHART.panelBg, bordercolor: CHART.original, borderwidth: 1, borderpad: 3, yanchor: 'bottom',
                });
            }

            Plotly.newPlot(plotId, traces, {
                ...CHART.base,
                xaxis: { title: displayName, dtick: 1, gridcolor: CHART.grid },
                yaxis: { title: 'Count', gridcolor: CHART.grid },
                plot_bgcolor: CHART.plotBg,
                paper_bgcolor: 'transparent',
                margin: { l: 50, r: 20, t: 20, b: 45 },
                font: { family: CHART.font, size: 11, color: CHART.text },
                showlegend: multiRound,
                legend: multiRound ? { x: 1, y: 1, xanchor: 'right', bgcolor: CHART.panelBg } : undefined,
                barmode: multiRound ? 'overlay' : undefined,
                bargap: 0.08,
                annotations: annotations,
                shapes: shapes,
            }, { responsive: true, displayModeBar: false });
        }
    });
}

// =========================================================================
// Affinity Distribution Visualization
// =========================================================================

const _AFFINITY_LABELS = {
    pic50: 'pIC50',
    pki: 'pKi',
    pkd: 'pKd',
    pec50: 'pEC50',
};

// One fixed series per affinity type, taken from the categorical ramp so the
// cool/warm alternation (and therefore the dichromat separation) is preserved.
const _AFFINITY_COLORS = Object.fromEntries(
    ['pic50', 'pki', 'pkd', 'pec50'].map((key, i) => [key, {
        fill: _rgba(CHART_SERIES[i].fill, 0.45),
        line: CHART_SERIES[i].line,
        marker: _shade(CHART_SERIES[i].line, -0.15),
    }])
);

async function showAffinityDistribution() {
    if (!state.jobId || state.generatedResults.length === 0) {
        showToast('Generate ligands first', 'error');
        return;
    }
    setViewerView('affinity');
    const stamp = _analysisStamp();
    document.getElementById('affinity-view')?.removeAttribute('data-stamp');

    const loading = document.getElementById('affinity-loading');
    const container = document.getElementById('affinity-plot-container');
    const refInfo = document.getElementById('affinity-ref-info');
    loading.classList.remove('hidden');
    container.innerHTML = '';
    refInfo.classList.add('hidden');
    refInfo.innerHTML = '';

    try {
        const resp = await authFetch(`${API_BASE}/affinity-distribution/${state.jobId}`);
        if (!resp.ok) {
            const errText = await resp.text();
            throw new Error(errText);
        }
        let data = await resp.json();
        loading.classList.add('hidden');
        data = _filterAffinityBySelection(data);
        if (data.affinity_types.length === 0) {
            container.innerHTML = '<div class="modal-error">No ligands selected. Use the checkboxes or Select All to choose ligands for visualization.</div>';
            return;
        }
        // Show only the selected affinity type
        const selectedType = document.getElementById('rank-affinity-type')?.value || 'pic50';
        if (data.affinity_types?.includes(selectedType)) {
            data.affinity_types = [selectedType];
        }
        _renderAffinityPlots(data);
        _markAnalysisFresh('affinity', stamp);
    } catch (e) {
        loading.classList.add('hidden');
        container.innerHTML = `<div class="modal-error">Failed to load affinity data: ${escapeHtml(e.message)}</div>`;
    }
}

/**
 * The Affinity view's banner: what is known about the reference ligand, with
 * the model's PREDICTION and the SDF's measurement stated as the two different
 * things they are.
 *
 * Three cases have to read differently, and all three happen:
 *  * a prediction and a measurement -> both, each named, plus how many of the
 *    molecules IN THE ROUND THAT PRODUCED IT beat the predicted one (the only
 *    like-for-like count available, which is the whole reason the prediction
 *    exists; see _refPredRoundIdx() for why it is one round and not all of
 *    them);
 *  * a prediction only (no affinity tag in the uploaded file) -> the banner is
 *    still useful, where before there was no banner at all;
 *  * no prediction because the checkpoint has no affinity head -> this view is
 *    normally unreachable then, since /affinity-distribution answers 400 when
 *    no molecule carries an affinity either. It is kept for the case where a
 *    round generated with an affinity model is still on screen after a swap to
 *    one without: the banner then says so instead of leaving the missing line
 *    unexplained.
 *
 * `data.affinity_types[0]` is the type being drawn (showAffinityDistribution
 * narrows the list to the selected one), so the "beats the reference" count is
 * about the plot the user is looking at and names its type. NOT _leadAffKey():
 * the results sort and the Affinity view's type selector are independent, and
 * reading the sort here put one head's number under the other's label.
 *
 * Every predicted line also carries the comparability caveat. The reference goes
 * through fm_pocket._predict_affinity on the pose as uploaded, at lig time
 * 1-1e-4; a generated molecule's affinity is read at the LAST integration step
 * of its own trajectory. Same model, same pocket, same head, different point of
 * the trajectory, and the offset between the two readings has not been measured.
 * Nothing here corrects for it, so the banner says so.
 */
function _renderAffinityRefBanner(refInfo, data, refAff, refPred) {
    if (!refInfo) return;
    const lines = [];

    const affType = (data.affinity_types || [])[0] || null;
    const predVal = refPred?.status === 'ok' && affType ? _refPredValue(affType) : null;
    if (predVal !== null) {
        const label = _AFFINITY_LABELS[affType] || affType;
        const rounds = data.distributions?.[affType] || [];
        // ONE round's molecules, never all of them: see _refPredRoundIdx().
        const idx = _refPredRoundIdx(rounds, refPred);
        const values = idx === -1 ? [] : (rounds[idx].values || []);
        const roundLabel = idx === -1 ? '' : `round ${(rounds[idx].iteration ?? 0) + 1}`;
        const count = idx === -1
            // Several rounds on the plot and no way to tell which model scored
            // the reference. Saying so beats quoting a count across models.
            ? 'the round it was scored in is not on this plot, so no count is shown'
            : `${values.filter(v => _fin(v) !== null && v >= predVal).length} of `
              + `${values.length} molecule${values.length === 1 ? '' : 's'} in `
              + `${roundLabel} score at or above it`;
        lines.push(
            `<strong>Reference, predicted:</strong> ${escapeHtml(label)} = ${predVal.toFixed(2)}`
            + `<span class="affinity-ref-raw">`
            + (roundLabel
                ? `by the model that ran ${escapeHtml(roundLabel)} \u2014 `
                : 'by this model \u2014 ')
            + `${escapeHtml(count)}</span>`
            // The caveat, every time the number is shown. Stated and not
            // corrected for: the reference is scored on the pose as uploaded,
            // the molecules at the end of their own generation trajectory, and
            // the offset between those two readings has not been measured.
            + `<span class="affinity-ref-raw">Same model, pocket and affinity`
            + ` type as those molecules, but scored on the uploaded pose rather`
            + ` than at the end of a generation trajectory: read the gap as`
            + ` indicative, not calibrated.</span>`
        );
    } else if (refPred?.status === 'unsupported') {
        lines.push('<strong>Reference, predicted:</strong> unavailable'
            + '<span class="affinity-ref-raw">this model does not predict affinity'
            + ' \u2014 the checkpoint has no affinity head</span>');
    } else if (refPred?.status === 'failed') {
        lines.push('<strong>Reference, predicted:</strong> unavailable'
            + `<span class="affinity-ref-raw">scoring the reference failed: `
            + `${escapeHtml(refPred.detail || 'no reason was given')}</span>`);
    }

    if (refAff) {
        const rawDesc = refAff.unit
            ? `${refAff.assay_type} = ${refAff.raw_value} ${refAff.unit}`
            : `${refAff.assay_type} = ${refAff.raw_value}`;
        lines.push(
            `<strong>Reference, measured:</strong> ${escapeHtml(refAff.p_label)} = ${refAff.p_value.toFixed(2)}`
            + `<span class="affinity-ref-raw">from the uploaded file's`
            + ` <code>${escapeHtml(refAff.raw_tag)}</code> tag: ${escapeHtml(rawDesc)}</span>`
        );
    }

    if (lines.length === 0) {
        refInfo.innerHTML = '';
        refInfo.classList.add('hidden');
        return;
    }
    refInfo.classList.remove('hidden');
    refInfo.innerHTML = `
            <div class="affinity-ref-banner">
                <span class="affinity-ref-icon"></span>
                <div class="affinity-ref-text">
                    ${lines.map(l => `<div class="affinity-ref-line">${l}</div>`).join('')}
                </div>
            </div>
        `;
}

function _renderAffinityPlots(data) {
    const container = document.getElementById('affinity-plot-container');
    const refInfo = document.getElementById('affinity-ref-info');
    container.innerHTML = '';

    if (typeof Plotly === 'undefined') {
        container.innerHTML = '<div class="modal-error">Plotly.js failed to load.</div>';
        return;
    }

    const refAff = data.ref_affinity;
    // The predicted reference comes from the page's own copy, not from this
    // reply: it belongs to one molecule scored by one checkpoint, and keeping it
    // where the card reads it from means the card and the plot can never show
    // two different numbers for the same reference. See _refPredAffinity().
    const refPred = _refPredAffinity();

    _renderAffinityRefBanner(refInfo, data, refAff, refPred);

    // Create one plot per affinity type
    data.affinity_types.forEach((affType) => {
        const rounds = data.distributions[affType];
        if (!rounds || rounds.length === 0) return;

        const label = _AFFINITY_LABELS[affType] || affType;
        const plotId = `affinity-plot-${affType}`;

        const plotWrapper = document.createElement('div');
        plotWrapper.className = 'affinity-plot-wrapper';
        plotWrapper.innerHTML = `
            <h3 class="affinity-plot-title">${escapeHtml(label)} Distribution</h3>
            <div id="${plotId}" class="affinity-plot"></div>
        `;
        container.appendChild(plotWrapper);

        const traces = [];
        const annotations = [];
        const shapes = [];
        let allValues = [];

        // One violin trace per round
        rounds.forEach((round) => {
            const iter = round.iteration;
            const values = round.values;
            const rc = _roundColor(iter);
            const n = values.length;
            allValues = allValues.concat(values);

            traces.push({
                type: 'violin',
                y: values,
                x: values.map(() => `Round ${iter + 1}`),
                name: `Round ${iter + 1}`,
                legendgroup: `round${iter}`,
                box: { visible: true, fillcolor: CHART.panelBg, width: 0.12 },
                meanline: { visible: true, color: rc.line, width: 2 },
                fillcolor: rc.fillAlpha,
                line: { color: rc.line, width: 1.5 },
                points: n <= 80 ? 'all' : 'outliers',
                jitter: 0.45,
                pointpos: -1.8,
                marker: { color: rc.line, size: 5, opacity: 0.7 },
                hovertemplate: `${label}: %{y:.2f}<br>Round ${iter + 1}<extra>%{text}</extra>`,
                text: round.labels,
                customdata: round.indices.map(i => ({ iteration: iter, index: i })),
                spanmode: 'hard',
                bandwidth: n > 5 ? undefined : 0.3,
                scalemode: 'width',
                width: 0.7,
            });
        });

        // ── Reference lines ──
        // The PREDICTED one first, and on the left. It is the comparison that
        // actually holds: same affinity head, same checkpoint, same run as the
        // round it is drawn over, so a molecule above the line beats the
        // reference by the only measure both were scored on. It exists for
        // whichever type is being drawn, so unlike the experimental line it is
        // never missing because the plot happens to show pKi instead of pIC50.
        //
        // Drawn over ONE round's violin, not across the plot. The reference is
        // scored once per run by the checkpoint of that run, and in active
        // learning each round has a different checkpoint; a full-width line
        // asserted a baseline for rounds whose model never produced it. The
        // x coordinates are category positions (integer n = nth violin, which
        // is the order `rounds` is iterated in above), ±0.5 to cover the slot.
        const refPredVal = _refPredValue(affType);
        const refPredIdx = _refPredRoundIdx(rounds, refPred);
        if (refPredVal !== null && refPredIdx !== -1) {
            shapes.push({
                type: 'line',
                xref: 'x',
                x0: refPredIdx - 0.5,
                x1: refPredIdx + 0.5,
                y0: refPredVal,
                y1: refPredVal,
                yref: 'y',
                // Bronze and dotted against the experimental line's red dashes:
                // two reference baselines on one plot have to be told apart on
                // hue AND on dash, and --reference is the system's baseline
                // token (CHART.original) with nothing else drawing it here.
                line: { color: CHART.original, width: 2, dash: 'dot' },
            });
            annotations.push({
                y: refPredVal,
                // Pinned to its own violin too, and left of it, where the
                // experimental annotation is right-anchored at the plot edge:
                // when the two values are close the labels would otherwise sit
                // on top of each other and neither could be read.
                x: refPredIdx - 0.5,
                xref: 'x',
                yref: 'y',
                text: `Ref pred: ${refPredVal.toFixed(2)}`,
                showarrow: false,
                font: { color: CHART.original, size: 12, family: CHART.fontData },
                bgcolor: CHART.panelBg,
                bordercolor: CHART.original,
                borderwidth: 1,
                borderpad: 4,
                xanchor: 'left',
            });
        }

        // The EXPERIMENTAL one, only on the plot whose type it actually is: the
        // SDF carries one specific assay (a pKd, say), and drawing it across a
        // pIC50 distribution would assert an equivalence nobody measured.
        if (refAff) {
            const refKeyMap = { 'pIC50': 'pic50', 'pKi': 'pki', 'pKd': 'pkd', 'pEC50': 'pec50' };
            const mappedKey = refKeyMap[refAff.p_label];

            if (mappedKey === affType) {
                const refVal = refAff.p_value;
                shapes.push({
                    type: 'line',
                    xref: 'paper',
                    x0: 0,
                    x1: 0.95,
                    y0: refVal,
                    y1: refVal,
                    yref: 'y',
                    line: { color: CHART.reference, width: 2, dash: 'dash' },
                });
                annotations.push({
                    y: refVal,
                    x: 0.97,
                    xref: 'paper',
                    yref: 'y',
                    // "exp." even when it is the only line: the number is a
                    // measurement and must not read as the model's output.
                    text: `Ref exp: ${refVal.toFixed(2)}`,
                    showarrow: false,
                    font: { color: CHART.reference, size: 12, family: CHART.fontData },
                    bgcolor: CHART.panelBg,
                    bordercolor: CHART.reference,
                    borderwidth: 1,
                    borderpad: 4,
                    xanchor: 'right',
                });
            }
        }

        // Overall stats annotation
        const nTotal = allValues.length;
        const mean = allValues.reduce((a, b) => a + b, 0) / nTotal;
        const std = Math.sqrt(allValues.reduce((a, b) => a + (b - mean) ** 2, 0) / nTotal);
        const sorted = [...allValues].sort((a, b) => a - b);
        const median = nTotal % 2 === 0
            ? (sorted[nTotal / 2 - 1] + sorted[nTotal / 2]) / 2
            : sorted[Math.floor(nTotal / 2)];

        annotations.push({
            x: 1,
            y: 0,
            xref: 'paper',
            yref: 'paper',
            text: [
                `n = ${nTotal}`,
                `mean = ${mean.toFixed(2)}`,
                `median = ${median.toFixed(2)}`,
                `std = ${std.toFixed(2)}`,
            ].join('<br>'),
            showarrow: false,
            font: { size: 11, family: CHART.fontData, color: CHART.textMuted },
            bgcolor: CHART.panelBg,
            bordercolor: CHART.panelBorder,
            borderwidth: 1,
            borderpad: 6,
            xanchor: 'right',
            yanchor: 'bottom',
            align: 'left',
        });

        const layout = {
            ...CHART.base,
            yaxis: {
                title: { text: label, font: { size: 14 } },
                gridcolor: CHART.grid,
                zeroline: false,
            },
            xaxis: {
                zeroline: false,
            },
            plot_bgcolor: CHART.plotBg,
            paper_bgcolor: 'transparent',
            margin: { l: 65, r: 85, t: 15, b: 40 },
            font: { family: CHART.font, size: 12, color: CHART.text },
            showlegend: rounds.length > 1,
            legend: { orientation: 'h', y: -0.15, x: 0.5, xanchor: 'center' },
            annotations: annotations,
            shapes: shapes,
            height: 380,
            violinmode: 'group',
        };

        const config = {
            responsive: true,
            displayModeBar: true,
            modeBarButtonsToRemove: ['lasso2d', 'select2d', 'zoom2d', 'pan2d'],
            displaylogo: false,
        };

        Plotly.purge(plotId);
        Plotly.newPlot(plotId, traces, layout, config);

        // Click → show ligand in sidebar (only works for current round)
        document.getElementById(plotId).on('plotly_click', (eventData) => {
            const cd = eventData.points[0]?.customdata;
            if (typeof cd?.index === 'number' && cd.iteration === state.iterationIdx - 1) {
                // cd.index is the ORIGINAL index; translate to the current array
                // position so rank & select still selects the clicked ligand.
                const pos = _originalIdxToPosition(cd.index);
                if (pos >= 0) showGeneratedLigand(pos);
            }
        });
    });

    // If no plots were rendered
    if (container.children.length === 0) {
        container.innerHTML = '<div class="modal-error">No affinity data to display.</div>';
    }
}

// =========================================================================
// Per-Ligand Properties Panel (in 2D Overlay)
// =========================================================================

// Human-friendly display names for RDKit property keys
const _PROP_DISPLAY_NAMES = {
    MolWt: 'Mol. Weight',
    LogP: 'LogP',
    FractionCSP3: 'Fsp3',
    TPSA: 'TPSA',
    NumHAcceptors: 'H-Bond Acceptors',
    NumHDonors: 'H-Bond Donors',
    NumRotatableBonds: 'Rotatable Bonds',
    NumAromaticRings: 'Aromatic Rings',
    NumRings: 'Rings',
    NumHeavyAtoms: 'Heavy Atoms',
    NumAtoms: 'Atoms',
    NumChiralCenters: 'Chiral Centers',
    NumAlerts: 'PAINS Alerts',
    QED: 'QED',
    SA: 'SA Score',
    BertzCT: 'Bertz CT',
};

const _PHYSICAL_PROPS = ['MolWt', 'LogP', 'FractionCSP3', 'TPSA'];

function _propDisplayName(name) {
    if (_PROP_DISPLAY_NAMES[name]) return _PROP_DISPLAY_NAMES[name];
    // Fallback: smart camelCase splitting that keeps consecutive caps together
    return name
        .replaceAll(/([a-z0-9])([A-Z])/g, '$1 $2')   // camelCase boundary
        .replaceAll(/([A-Z]+)([A-Z][a-z])/g, '$1 $2') // e.g. "TPSAValue" → "TPSA Value"
        .trim();
}

// ── Properties of a reference that came without them ──
// Uploads and "Set as Reference" return them. A conformer made from SMILES does not, and
// neither do sessions saved from one, so those ask the server for its current reference.

let _refLoad = null;     // { ligand, jobId, abort, error } of the request under way or failed
let _refChanges = 0;     // requests under way that replace the server's reference

/** Call around every request that replaces the server's reference: until it is
    settled, "the current reference" may mean another molecule there than here. */
function _beginRefChange() {
    _refChanges++;
    _refLoad?.abort.abort();
    _refLoad = null;
}

function _endRefChange() {
    _refChanges--;
    _loadRefProperties();
}

/** Fetch the reference's properties if it has none and no request is under way. */
async function _loadRefProperties() {
    const ligand = state.ligandData;
    const jobId = state.jobId;
    if (!ligand || !jobId || ligand.ref_properties || _refChanges > 0) return;
    if (_refLoad?.ligand === ligand && _refLoad.jobId === jobId && !_refLoad.error) return;

    _refLoad?.abort.abort();
    const load = _refLoad = { ligand, jobId, abort: new AbortController(), error: null };
    // _isCurrentJob(), not `state.jobId === jobId`: a job the server had
    // forgotten and the page re-registered mid-request is the SAME session, so
    // the reply still describes the ligand on screen. With the bare comparison
    // this discarded a perfectly good 200 and left the Properties tab reading
    // "Loading properties…" with no request outstanding and no error — the
    // panel never recovered, because `_refLoad` keeps this load as the current
    // one and the early return above then refuses to start another.
    const isCurrent = () => _refLoad === load && state.ligandData === ligand
        && _isCurrentJob(jobId);
    _refreshRefProperties();
    try {
        const resp = await authFetch(`${API_BASE}/ligand-properties/${jobId}/-1`, { signal: load.abort.signal });
        const body = await resp.json().catch(() => ({}));
        if (!isCurrent()) return;
        if (!resp.ok || !body.properties) {
            throw new Error(typeof body.detail === 'string' ? body.detail : `Server error (${resp.status})`);
        }
        if (!_isSameMolecule(ligand, body.properties)) throw new Error('The server has a different reference ligand.');
        ligand.ref_properties = body.properties;
        _refLoad = null;
        populatePropertyFilterPanel(body.properties);
    } catch (e) {
        if (!isCurrent()) return;
        load.error = e.message;
    }
    _refreshRefProperties();
}

/** The reply names no molecule. If an earlier change reached the server but its reply was
    lost, the two sides disagree; size and weight catch that. */
function _isSameMolecule(ligand, props) {
    if (props.NumHeavyAtoms !== ligand.num_heavy_atoms) return false;
    let mol = null;
    try {
        mol = RDKitModule?.get_mol(ligand.smiles_noH || ligand.smiles);
        return !mol || Math.abs(JSON.parse(mol.get_descriptors()).amw - props.MolWt) < 0.1;
    } catch (e) {
        console.debug('Reference check skipped:', e.message);
        return true;
    } finally {
        mol?.delete();
    }
}

/** Redraw the reference's values where they are on screen: its result card and the molecule card. */
function _refreshRefProperties() {
    const cells = document.getElementById('ref-card-props');
    if (cells) cells.innerHTML = _propsHtml(_ligandFields(state.refProperties).cells);
    if (_mol2DRef && _mol2DRef === state.ligandData) {
        const error = _refLoad?.error;
        _renderMol2DProperties(state.refProperties, error ? `Could not load properties. ${error}` : 'Loading properties…', !!error);
    }
}

/**
 * Fill the Properties tab and the summary line from the property dict of the ligand in
 * the card. Never looked up by result index: an index stops naming the same ligand once
 * a run starts or the list is ranked.
 */
function _renderMol2DProperties(properties, emptyText = 'No properties stored for this ligand', isError = false) {
    const container = document.getElementById('mol-2d-properties');
    if (!container) return;

    // Both worker aliases and canonical RDKit names
    const summary = properties ? [
        ['MW', properties.mol_weight ?? properties.MolWt],
        ['TPSA', properties.tpsa ?? properties.TPSA],
        ['logP', properties.logp ?? properties.LogP],
    ] : [];
    document.getElementById('mol-2d-props').innerHTML =
        summary.map(([k, v]) => `<span>${k} ${escapeHtml(v ?? '–')}</span>`).join('');

    const row = (name) => {
        const v = properties?.[name];
        if (v === undefined) return '';
        const cont = _PHYSICAL_PROPS.includes(name) && typeof v === 'number';
        const cls = name === 'NumAlerts' && v > 0 ? 'prop-value prop-alert' : 'prop-value';
        return `<tr><td class="prop-name">${escapeHtml(_propDisplayName(name))}</td>`
            + `<td class="${cls}">${escapeHtml(cont ? v.toFixed(3) : v ?? '–')}</td></tr>`;
    };
    const group = (title, names) => {
        const rows = names.map(row).join('');
        return rows && `<tr class="prop-group-header"><td colspan="2">${title}</td></tr>${rows}`;
    };
    const html = group('Physical Properties', _PHYSICAL_PROPS)
        + group('Structural Properties', PROPERTY_DEFS.map(d => d.name).filter(n => !_PHYSICAL_PROPS.includes(n)))
        + group('Alerts', ['NumAlerts']);
    container.innerHTML = html
        ? `<table class="prop-table">${html}</table>`
        : `<p class="diagram-message${isError ? ' is-error' : ''}">${escapeHtml(emptyText)}</p>`;
}

// Drag-over visual effects
document.querySelectorAll('.upload-area').forEach(area => {
    area.addEventListener('dragover', (e) => {
        e.preventDefault();
        area.classList.add('drag-over');
    });
    area.addEventListener('dragleave', () => {
        area.classList.remove('drag-over');
    });
    // Click anywhere on the upload area opens the file dialog
    area.addEventListener('click', (e) => {
        if (e.target.tagName === 'A') return; // let browse link handle itself
        const fileInput = area.querySelector('input[type="file"]');
        if (fileInput && !fileInput.disabled) fileInput.click();
    });
});

// =========================================================================
// Reference Ligand Hydrogens (Add / Remove)
// =========================================================================

async function removeRefHydrogens() {
    if (!state.jobId) return;
    try {
        const resp = await authFetch(`${API_BASE}/ligand-remove-hs/${state.jobId}`, { method: 'POST' });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();

        // Update ligand data
        state.ligandData.atoms = data.atoms;
        state.ligandData._atomByIdx = new Map(data.atoms.map(a => [a.idx, a]));
        state.ligandData.bonds = data.bonds;
        state.ligandData.smiles = data.smiles;
        state.ligandData.sdf_data = data.sdf_data;
        state.ligandData.num_atoms = data.num_atoms;
        state.ligandData.num_heavy_atoms = data.num_heavy_atoms;
        state.ligandData.has_explicit_hs = false;

        // Rebuild heavy-atom index mapping (atom indices changed)
        state.heavyAtomMap = new Map();
        let heavyIdx = 0;
        data.atoms.forEach(a => {
            if (a.atomicNum !== 1) {
                state.heavyAtomMap.set(a.idx, heavyIdx);
                heavyIdx++;
            }
        });

        // Clear stale atom selections and auto-highlights
        state.fixedAtoms.clear();
        updateSelectionUI();
        clearAutoHighlight();

        // Update info card – always show SMILES without H
        document.getElementById('ligand-smiles').textContent = data.smiles_noH || data.smiles || 'N/A';
        document.getElementById('ligand-heavy-atoms').textContent = data.num_heavy_atoms;
        document.getElementById('ligand-total-atoms').textContent = data.num_atoms;

        // Re-render ligand in 3D
        if (state.ligandModel !== null) {
            state.viewer.removeModel(state.ligandModel);
            state.ligandModel = null;
        }
        renderLigand(data.sdf_data);

        // Re-trigger auto-highlight for inpainting modes after H change
        const autoModes = ['scaffold_hopping', 'scaffold_elaboration', 'linker_inpainting', 'core_growing', 'fragment_growing'];
        if (autoModes.includes(state.genMode)) {
            fetchAndHighlightInpaintingMask(state.genMode);
        }
        if (state.genMode === 'fragment_growing') {
            _fetchAndRenderPriorCloudPreview();
        }

        showToast('Hydrogens removed', 'success');
    } catch (e) {
        showToast('Failed to remove hydrogens: ' + e.message, 'error');
    }
}

async function addRefHydrogens() {
    if (!state.jobId) return;
    try {
        const resp = await authFetch(`${API_BASE}/ligand-add-hs/${state.jobId}`, { method: 'POST' });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();

        // Update ligand data
        state.ligandData.atoms = data.atoms;
        state.ligandData._atomByIdx = new Map(data.atoms.map(a => [a.idx, a]));
        state.ligandData.bonds = data.bonds;
        state.ligandData.smiles = data.smiles;
        state.ligandData.sdf_data = data.sdf_data;
        state.ligandData.num_atoms = data.num_atoms;
        state.ligandData.num_heavy_atoms = data.num_heavy_atoms;
        state.ligandData.has_explicit_hs = true;

        // The viewer's Hide H filter comes off for the same reason as in
        // addGenHydrogens(): the user just asked for these hydrogens, and a
        // display filter must not be what answers them.
        setViewerHydrogensHidden(false);

        // Rebuild heavy-atom index mapping (atom indices changed)
        state.heavyAtomMap = new Map();
        let heavyIdx = 0;
        data.atoms.forEach(a => {
            if (a.atomicNum !== 1) {
                state.heavyAtomMap.set(a.idx, heavyIdx);
                heavyIdx++;
            }
        });

        // Clear stale atom selections and auto-highlights
        state.fixedAtoms.clear();
        updateSelectionUI();
        clearAutoHighlight();

        // Update info card – always show SMILES without H
        document.getElementById('ligand-smiles').textContent = data.smiles_noH || data.smiles || 'N/A';
        document.getElementById('ligand-heavy-atoms').textContent = data.num_heavy_atoms;
        document.getElementById('ligand-total-atoms').textContent = data.num_atoms;

        // Re-render ligand in 3D
        if (state.ligandModel !== null) {
            state.viewer.removeModel(state.ligandModel);
            state.ligandModel = null;
        }
        renderLigand(data.sdf_data);

        // Re-trigger auto-highlight for inpainting modes after H change
        const autoModes = ['scaffold_hopping', 'scaffold_elaboration', 'linker_inpainting', 'core_growing', 'fragment_growing'];
        if (autoModes.includes(state.genMode)) {
            fetchAndHighlightInpaintingMask(state.genMode);
        }
        if (state.genMode === 'fragment_growing') {
            _fetchAndRenderPriorCloudPreview();
        }

        showToast('Hydrogens added', 'success');
    } catch (e) {
        showToast('Failed to add hydrogens: ' + e.message, 'error');
    }
}

// =========================================================================
// Generated Ligand Hydrogens (Add / Remove)
// =========================================================================

/**
 * Return the appropriate SDF string for the active generated ligand
 * based on the current H visibility preference.
 *
 * When optimization was used and Hs are removed then re-added, we fall
 * back to sdf_with_hs (which contains the optimized H positions).
 */
function _getGenSdf(result) {
    if (!result) return null;
    if (state.genHsVisible) {
        // Prefer the optimized SDF with Hs (preserves optimized H coordinates)
        return result.sdf_with_hs || result.sdf;
    } else {
        return result.sdf_no_hs || result.sdf;
    }
}

/**
 * Remove hydrogens from the currently displayed generated ligand.
 */
function removeGenHydrogens() {
    state.genHsVisible = false;
    _refreshGenLigandDisplay();
    showToast('Generated ligand Hs removed', 'success');
}

/**
 * Add hydrogens to the currently displayed generated ligand.
 * If optimization was used, this restores the optimized H positions
 * (from sdf_with_hs stored on the result).
 */
function addGenHydrogens() {
    state.genHsVisible = true;
    // Asking for hydrogens back is also asking to see them: without this the
    // viewer's own Hide H filter would swallow the ones this just loaded, and the
    // button would look broken.
    setViewerHydrogensHidden(false);
    _refreshGenLigandDisplay();
    showToast('Generated ligand Hs added', 'success');
}

/**
 * Re-render the active generated ligand with the current H preference.
 */
function _refreshGenLigandDisplay() {
    if (state.activeResultIdx < 0 || state.activeResultIdx >= state.generatedResults.length) return;

    const result = state.generatedResults[state.activeResultIdx];

    // Remove previous generated model
    if (state.generatedModel !== null) {
        state.viewer.removeModel(state.generatedModel);
        state.generatedModel = null;
    }

    const sdfToUse = _getGenSdf(result);
    if (sdfToUse) {
        state.generatedModel = state.viewer.addModel(sdfToUse, 'sdf');
        state.viewer.setStyle(
            { model: state.generatedModel },
            {
                stick: { radius: 0.18, colorscheme: 'Jmol' },
                sphere: { radius: 0.35, colorscheme: 'Jmol' },
            }
        );
    }

    state.viewer.render();
}

// ---------------------------------------------------------------------------
// Predicted Affinity Panel
// ---------------------------------------------------------------------------

function toggleAffinityPanel() {
    const body = document.getElementById('affinity-panel-body');
    const chevron = document.getElementById('affinity-panel-chevron');
    if (!body) return;
    const isHidden = body.classList.contains('hidden');
    body.classList.toggle('hidden', !isHidden);
    if (chevron) chevron.classList.toggle('expanded', isHidden);
}

function onAffinityTypeChange() {
    // No-op for now; the affinity type selection is read when
    // "Show Distribution" or "Rank" is clicked.
}

function _rerenderResultsList() {
    const list = document.getElementById('results-list');
    list.innerHTML = '';

    // ── Collapsible round header ──
    const currentIter = Math.max(0, state.iterationIdx - 1);
    const rc = _roundColor(currentIter);
    const nLigs = state.generatedResults.length;

    const section = document.createElement('div');
    section.className = 'current-round-section';
    const hdr = document.createElement('div');
    hdr.className = 'round-header round-header-collapsible';
    hdr.innerHTML = `<span class="round-dot" style="background:${rc.fill};border-color:${rc.line}"></span>` +
        `<span class="round-label">Round ${currentIter + 1}</span>` +
        `<span class="round-count">${nLigs} ligand${nLigs === 1 ? '' : 's'}</span>` +
        `<span class="round-chevron">&#x25B8;</span>`;
    const body = document.createElement('div');
    body.className = 'current-round-body';
    hdr.onclick = () => {
        const isCollapsed = hdr.classList.toggle('collapsed');
        body.classList.toggle('hidden', isCollapsed);
    };
    section.appendChild(hdr);

    _syncResultsCtx(state.generatedResults);
    _thumbIO?.disconnect();
    const frag = document.createDocumentFragment();
    state.generatedResults.forEach((result, i) => frag.appendChild(_buildLigandCard(result, i)));
    body.appendChild(frag);

    section.appendChild(body);
    list.appendChild(section);
    updateSaveSelectedCount();
    _populateResultsControls();
    _applyResultsView();

    if (state.generatedResults.length > 0) showGeneratedLigand(_firstVisibleIdx(), { passive: true });
}

async function applyRankSelect() {
    if (!state.jobId || state.generatedResults.length === 0) return;

    const affinityType = document.getElementById('rank-affinity-type').value;
    const topNInput = document.getElementById('rank-top-n').value;
    const topN = topNInput ? Number.parseInt(topNInput) : null;

    try {
        const resp = await authFetch(`${API_BASE}/rank-select/${state.jobId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ affinity_type: affinityType, top_n: topN }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();

        // Update state and re-render
        state.generatedResults = data.results;
        // Remove current generated model
        if (state.generatedModel !== null) {
            state.viewer.removeModel(state.generatedModel);
            state.generatedModel = null;
        }
        state.activeResultIdx = -1;

        _rerenderResultsList();
        updateSaveSection();

        // Show reset button
        document.getElementById('rank-reset-btn').classList.remove('hidden');

        const label = { pic50: 'pIC50', pki: 'pKi', pkd: 'pKd', pec50: 'pEC50' }[affinityType];
        showToast(`Ranked by ${label}` + (topN ? ` (top ${topN})` : ''), 'success');
    } catch (e) {
        showToast('Rank & select failed: ' + e.message, 'error');
    }
}

async function resetRankSelect() {
    if (!state.jobId) return;

    try {
        const resp = await authFetch(`${API_BASE}/reset-rank/${state.jobId}`, {
            method: 'POST',
        });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();

        state.generatedResults = data.results;
        if (state.generatedModel !== null) {
            state.viewer.removeModel(state.generatedModel);
            state.generatedModel = null;
        }
        state.activeResultIdx = -1;

        _rerenderResultsList();
        updateSaveSection();

        document.getElementById('rank-reset-btn').classList.add('hidden');
        showToast('Rank selection reset', 'success');
    } catch (e) {
        showToast('Reset failed: ' + e.message, 'error');
    }
}
