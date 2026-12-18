/* ViewerAdapter: the single choke point between app.js and the 3D viewer.
 *
 * The viewer is Mol* (5.7.0, vendored under /static/lib/molstar/). app.js
 * keeps a small synchronous verb set (addModel / setStyle /
 * zoomTo / addSphere / setClickable ...); this adapter translates it to
 * Mol* state-tree operations. The Mol* bundle is loaded lazily and every
 * mutating call is queued behind init, so callers never wait.
 *
 * Usage: const v = ViewerAdapter.create(containerEl, opts);  v.addModel(...)
 */
(function () {
    'use strict';

    try {
        const want = new URLSearchParams(location.search).get('viewer');
        if (want && want.toLowerCase() !== 'molstar') {
            console.warn('[ViewerAdapter] ?viewer=' + want + ' is ignored: the 3Dmol backend was removed, Mol* is the only viewer.');
        }
    } catch (e) { /* ignore */ }

    /* ======================================================================
       Mol* backend: protein + ligand display, camera, picking, selection
       markers, surfaces, MolViewSpec meshes (prior cloud, interaction lines),
       DOM atom labels and PNG export.
       ====================================================================== */
    const MOLSTAR_BASE = '/static/lib/molstar/';
    let _molstarLibPromise = null;

    function _loadMolstarLib() {
        if (_molstarLibPromise) return _molstarLibPromise;
        _molstarLibPromise = new Promise(function (resolve, reject) {
            ['molstar.css', 'theme/light.css'].forEach(function (f) {
                const l = document.createElement('link');
                l.rel = 'stylesheet'; l.href = MOLSTAR_BASE + f;
                document.head.appendChild(l);
            });
            // No 1px plugin border (the box keeps exactly the geometry of its container). Mol*'s native viewport button column stays visible.
            const st = document.createElement('style');
            st.textContent = '#viewer3d .msp-plugin-content{border:0!important}';
            document.head.appendChild(st);
            const sc = document.createElement('script');
            sc.src = MOLSTAR_BASE + 'molstar.js';
            sc.onload = function () { resolve(window.molstar); };
            sc.onerror = function () { reject(new Error('failed to load Mol* bundle')); };
            document.head.appendChild(sc);
        });
        return _molstarLibPromise;
    }

    function _cssColor(name, fallback) {
        try {
            const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
            return v || fallback;
        } catch (e) { return fallback; }
    }

    function _toInt(c) {
        if (typeof c === 'number') return c;
        let h = String(c).trim().replace('#', '');
        if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
        return parseInt(h.substring(0, 6), 16);
    }

    // Minimal synchronous atom parsers so model.selectedAtoms({}) works before
    // (and independently of) the async Mol* load. Atom order == file order.
    function _parseAtoms(text, fmt) {
        const atoms = [];
        const lines = String(text).split(/\r?\n/);
        if (fmt === 'pdb') {
            for (const ln of lines) {
                if (!(ln.startsWith('ATOM') || ln.startsWith('HETATM'))) continue;
                atoms.push({
                    index: atoms.length, serial: parseInt(ln.substr(6, 5), 10),
                    atom: ln.substr(12, 4).trim(), resn: ln.substr(17, 3).trim(),
                    chain: ln.substr(21, 1).trim(), resi: parseInt(ln.substr(22, 4), 10),
                    x: parseFloat(ln.substr(30, 8)), y: parseFloat(ln.substr(38, 8)), z: parseFloat(ln.substr(46, 8)),
                    elem: (ln.substr(76, 2).trim() || ln.substr(12, 4).trim().replace(/[^A-Za-z]/g, '').substr(0, 1)),
                });
            }
        } else if (fmt === 'sdf') {
            const n = parseInt(String(lines[3] || '').substr(0, 3), 10);
            for (let i = 0; i < n; i++) {
                const ln = lines[4 + i] || '';
                atoms.push({
                    index: i, serial: i, x: parseFloat(ln.substr(0, 10)), y: parseFloat(ln.substr(10, 10)),
                    z: parseFloat(ln.substr(20, 10)), elem: ln.substr(31, 3).trim(), chain: '', resi: 1,
                });
            }
        }
        return atoms;
    }

    function _createMolstar(containerEl, opts) {
        opts = opts || {};
        const logged = new Set();
        function notYet(verb) {
            if (!logged.has(verb)) {
                logged.add(verb);
                console.debug('[molstar-backend] not yet: ' + verb);
            }
        }
        const bg = opts.backgroundColor || _cssColor('--ground', '#EEF1F4');
        const models = new Map();        // model handle -> entry (the structure-ref registry)
        let nextId = 1;
        let mv = null;                   // molstar Viewer once ready
        let L = null;                    // molstar.lib.structure
        let queue = Promise.resolve();

        const host = document.createElement('div');
        host.style.cssText = 'position:absolute;inset:0;';
        containerEl.appendChild(host);

        function enqueue(fn) {
            queue = queue.then(fn).catch(function (e) { console.warn('[molstar-backend]', e); });
            return queue;
        }

        const ready = _loadMolstarLib().then(function (molstar) {
            return molstar.Viewer.create(host, {
                viewportBackgroundColor: bg,
                layoutIsExpanded: false, layoutShowControls: false, layoutShowRemoteState: false,
                layoutShowSequence: true, layoutShowLog: false, layoutShowLeftPanel: true,
                collapseLeftPanel: false, collapseRightPanel: false,
                viewportShowExpand: true, viewportShowSelectionMode: true, viewportShowAnimation: false,
            }).then(function (viewer) {
                mv = viewer; L = molstar.lib.structure;
                try {
                    // Mol* auto-resets the camera whenever a newly committed renderable lies
                    // outside the current view (e.g. selection markers). The app never wants the camera to
                    // move on its own and calls zoomTo explicitly where it does.
                    viewer.plugin.canvas3d.setProps({ camera: { manualReset: true } });
                    // Hover/pick one atom, not its whole residue (a ligand is a single residue).
                    viewer.plugin.managers.interactivity.setProps({ granularity: 'element' });
                    viewer.plugin.canvas3d.setProps({ renderer: {
                        backgroundColor: _toInt(bg),
                        highlightColor: _toInt(_cssColor('--selected-viewer', '#9B4DD8')),
                        selectColor: _toInt(_cssColor('--accent', '#2F45D3')),
                    } });
                } catch (e) { console.debug('[molstar-backend] renderer props', e); }
                _fit();
                _initPicking(viewer);
                return _initMvsTemplate(viewer).then(function () { return _quietBehaviors(viewer); }).then(function () { return viewer; });
            });
        });
        ready.catch(function (e) { console.error('[molstar-backend] init failed', e); });
        queue = ready.then(function () { }, function () { });

        // Keep Mol*'s drawing buffer in step with the container; never at 0x0.
        function _fit() {
            if (!mv) return;
            const r = containerEl.getBoundingClientRect();
            if (r.width < 1 || r.height < 1) return;
            try { mv.plugin.handleResize(); } catch (e) { /* ignore */ }
        }
        if (typeof ResizeObserver !== 'undefined') new ResizeObserver(_fit).observe(containerEl);

        // ---- Mol*'s expand ("maximize") button -> the app's chrome steps aside ----
        // Mol*'s viewport button toggles plugin.layout.state.isExpanded, which only
        // puts `.msp-layout-expanded` (position:fixed; inset:0) on the plugin
        // content; it is NOT the browser Fullscreen API (its command explicitly
        // clears expandToFullscreen, the separate control hidden behind the
        // button's hover box). Nothing told the page about it, so the workbench
        // chrome kept painting over a viewer that is meant to be alone on screen:
        // the fixed plugin content has z-index:auto, while .view-tabs (11),
        // .viewer-toolbar (10) and .mol-2d-overlay (15) are flex items with a
        // positive z-index, and the side pane's positioned descendants come later
        // in tree order.
        //
        // The flag is mirrored onto <html> as one class; style.css does the rest
        // (search "viewer-expanded" there). Nothing in this file ever writes to a
        // chrome element, so "restore" is removing that one class - no per-element
        // state to put back, and the chrome keeps its own `hidden` classes, its
        // scroll positions and its selections because the CSS hides it with
        // visibility, which destroys no boxes.
        //
        // Driven off layout.events.updated, not off a click handler on Mol*'s
        // button, so Mol*'s Settings > Layout params or any plugin command are
        // honoured too. Its command object (PluginCommands.Layout.Update) is not
        // exported by the vendored bundle - layout.updateProps is what that
        // command dispatches to, and the only published route back out.
        const EXPANDED_CLASS = 'viewer-expanded';
        let expandedOn = false;
        let hideWatcher = null;

        function _onLayoutUpdated() {
            const on = !!(mv && mv.plugin.layout.state.isExpanded);
            if (on === expandedOn) return;   // layout.events.updated fires for every layout prop
            expandedOn = on;
            if (on) _blurChrome();
            document.documentElement.classList.toggle(EXPANDED_CLASS, on);
            _watchViewerOffScreen(on);
            // The class moves #viewer3d to position:fixed;inset:0, and Mol* sizes its
            // drawing buffer from that box. The ResizeObserver above fires as well;
            // this only makes the first frame after the toggle the right size.
            _fit();
        }

        // Entering expanded hides the chrome with visibility, and a control that is
        // visibility:hidden is not focusable - but the focus does not necessarily
        // leave it. Chromium moves focus to the body by itself; WebKit does not
        // focus a <button> on click at all, so on Safari the caret can still be in
        // (say) the SMILES field when Mol*'s button is pressed, and the next
        // keystrokes would go into an input nobody can see. Dropping the focus here
        // settles it the same way in every browser.
        //
        // Only outside the viewer: a keyboard user who reached Mol*'s expand button
        // with Tab must keep it focused, or there is no key that gets them back out.
        // The focus is NOT put back on exit, deliberately - el.focus() scrolls its
        // scroll container to reveal the element, and moving a side pane's scroll
        // offset is exactly the kind of residue this whole change promises not to
        // leave. Losing the caret is the smaller of the two.
        function _blurChrome() {
            const el = document.activeElement;
            if (!el || el === document.body || el === document.documentElement) return;
            if (containerEl.contains(el)) return;
            if (typeof el.blur === 'function') el.blur();
        }

        // The way back out for the paths where the app parks the 3D canvas while it
        // is expanded (an analysis view tab, or returning to the landing page):
        // the chrome is hidden, so no control is reachable - not even Mol*'s own
        // expand button, which goes off screen with the canvas. Mol* stays the only
        // owner of the flag; this just asks it to clear it, exactly as its button
        // does (that command clears expandToFullscreen with it).
        function _leaveExpanded() {
            if (!mv || !mv.plugin.layout.state.isExpanded) return;
            try {
                mv.plugin.layout.updateProps({ isExpanded: false, expandToFullscreen: false });
            } catch (e) {
                // Mol* kept the flag: at least hand the chrome back rather than
                // leave the user on a screen with nothing on it.
                console.warn('[molstar-backend] could not leave the expanded layout', e);
                expandedOn = false;
                document.documentElement.classList.remove(EXPANDED_CLASS);
                _watchViewerOffScreen(false);
            }
        }

        function _viewerOnScreen() {
            // No client rect: display:none on the container or on anything above it.
            if (!containerEl.getClientRects().length) return false;
            // visibility is inherited, so this also catches a hidden ancestor.
            return getComputedStyle(containerEl).visibility !== 'hidden';
        }

        // Attributes, not a poll or a timer: the app takes the canvas off screen by
        // class only (.analysis-active on the viewer pane, .hidden on #main-app), so
        // a class/style/hidden change on the container or on one of its ancestors is
        // the only way that can happen. The decision is then made from the computed
        // style, so this does not have to know which class names the app uses.
        // Live only while expanded.
        function _watchViewerOffScreen(on) {
            if (!on || typeof MutationObserver === 'undefined') {
                if (hideWatcher) { hideWatcher.disconnect(); hideWatcher = null; }
                return;
            }
            if (hideWatcher) return;
            hideWatcher = new MutationObserver(function () {
                if (expandedOn && !_viewerOnScreen()) _leaveExpanded();
            });
            for (let el = containerEl; el; el = el.parentElement) {
                hideWatcher.observe(el, { attributes: true, attributeFilter: ['class', 'style', 'hidden'] });
            }
        }

        ready.then(function (viewer) {
            try {
                // The spec's initial value is applied through layout.setProps, which
                // fires no event, so read it once here.
                _onLayoutUpdated();
                viewer.plugin.layout.events.updated.subscribe(_onLayoutUpdated);
            } catch (e) {
                console.warn('[molstar-backend] layout.events.updated unavailable: ' +
                    'the expanded viewport will not hide the app chrome', e);
            }
        });

        // ---- selectors -> Mol* loci ----
        function _locusFor(entry, sel) {
            const structure = entry.structure;
            if (!sel || (sel.serial === undefined && sel.resi === undefined)) return null;
            const SP = L.StructureProperties;
            const serials = sel.serial !== undefined ? new Set([].concat(sel.serial)) : null;
            const resis = sel.resi !== undefined ? new Set([].concat(sel.resi).map(Number)) : null;
            const q = L.Queries.generators.atoms({
                atomTest: function (ctx) {
                    const e = ctx.element;
                    if (serials && !serials.has(SP.atom.id(e))) return false;
                    if (resis && !resis.has(SP.residue.auth_seq_id(e))) return false;
                    if (sel.chain !== undefined && SP.chain.auth_asym_id(e) !== sel.chain) return false;
                    return true;
                },
            });
            const res = q(new L.QueryContext(structure));
            return L.StructureSelection.toLociWithSourceUnits(res);
        }

        function _modelsFor(sel) {
            if (sel && sel.model && sel.model.__molstarEntry) return [sel.model.__molstarEntry];
            if (sel && sel.model) return [];
            return Array.from(models.values());
        }

        async function _clearReps(entry) {
            if (!entry.compRefs.length) return;
            const b = mv.plugin.state.data.build();
            entry.compRefs.forEach(function (r) { b.delete(r); });
            entry.compRefs = [];
            entry.reps = [];
            await b.commit();
        }

        // ---- hydrogen display filter ----
        // A VIEW filter, never an edit. Mol*'s own `ignoreHydrogens` type param drops
        // the hydrogens from the ball-and-stick visuals' geometry; the structures keep
        // every atom they were loaded with, so switching it off draws them back exactly
        // where they were - no reload, no camera move - and nothing downstream of the
        // viewer (the SDF the app sends, the properties it computes, the atom indices
        // the selection is keyed on) can tell it was ever on. That is the whole reason
        // it is done here and not by loading a hydrogen-free copy of the molecule,
        // which is what the app's own "Remove Hs" buttons do.
        //
        // It is read inside _repParams, i.e. at the moment each representation is
        // built, so anything loaded while it is on comes up filtered without a second
        // call: a new round's ligand, a conformer swap, Set-as-Reference, the overlay
        // models and a session restore all arrive through addModel/setStyle.
        //
        // Only the ball-and-stick branch gets it. Cartoon draws backbone, never
        // hydrogens, and the molecular surface is built with ignoreHydrogens:true
        // already (see _applySurface), so neither can disagree with this flag.
        let hideH = false;

        function _repParams(style) {
            const out = [];
            const col = function (st) {
                if (st.color === 'spectrum') return { color: 'sequence-id' };
                if (st.color !== undefined && st.colorscheme === undefined) return { color: 'uniform', colorParams: { value: _toInt(st.color) } };
                return { color: 'element-symbol', colorParams: { carbonColor: { name: 'element-symbol', params: {} } } };
            };
            const A = function (v) {
                return v === undefined ? 1 : v;
            };
            if (style.cartoon) {
                const c = style.cartoon;
                out.push(Object.assign({ type: 'cartoon', typeParams: {
                    alpha: A(c.opacity),
                    sizeFactor: c.thickness === undefined ? 0.2 : c.thickness,
                } }, col(c)));
            }
            if (style.stick || style.sphere || style.line) {
                const st = style.stick || style.line || {};
                const sp = style.sphere;
                const sr = st.radius === undefined ? 0.15 : st.radius;
                const op = Math.min(st.opacity === undefined ? 1 : st.opacity, sp && sp.opacity !== undefined ? sp.opacity : 1);
                out.push(Object.assign({ type: 'ball-and-stick', typeParams: {
                    alpha: A(op), sizeFactor: sr,
                    sizeAspectRatio: sp ? Math.max(0.2, (sp.radius === undefined ? 0.3 : sp.radius) / sr * 0.5) : 1,
                    ignoreHydrogens: hideH,
                } }, col(sp && !style.stick ? sp : st)));
            }
            return out;
        }

        // Flat plan of every representation an entry should have:
        // [{item, selKey, spec}] in creation order.
        function _planFor(entry) {
            const plan = [];
            entry.styles.forEach(function (item, i) {
                _repParams(item.style).forEach(function (spec) {
                    plan.push({ item: item, i: i, spec: spec });
                });
            });
            return plan;
        }
        // The signature says when the component/representation TREE has to be rebuilt.
        // alpha and ignoreHydrogens are left out of it because both are patched into
        // the existing representations in place (see _flush), which is what keeps the
        // hydrogen toggle from tearing the scene down and back up.
        function _shapeSig(plan) {
            return JSON.stringify(plan.map(function (p) {
                const tp = Object.assign({}, p.spec.typeParams);
                delete tp.alpha; delete tp.ignoreHydrogens;
                return [p.i, p.item.sel, Object.assign({}, p.spec, { typeParams: tp })];
            }));
        }
        function _isEmptyStyle(styles) {
            return styles.every(function (it) { return !it.sel && !Object.keys(it.style).length; });
        }

        // Full rebuild of an entry's components/representations (async).
        async function _rebuild(entry, plan) {
            await _clearReps(entry);
            const bs = mv.plugin.builders.structure;
            const comps = new Map();
            for (const p of plan) {
                let comp = comps.get(p.i);
                if (comp === undefined) {
                    const loci = _locusFor(entry, p.item.sel);
                    if (loci) {
                        if (L.StructureElement.Loci.isEmpty(loci)) { comps.set(p.i, null); continue; }
                        const bundle = L.StructureElement.Bundle.fromLoci(loci);
                        comp = await bs.tryCreateComponentFromExpression(entry.structRef,
                            L.StructureElement.Bundle.toExpression(bundle), 'priism-' + entry.id + '-' + p.i);
                    } else {
                        comp = await bs.tryCreateComponentStatic(entry.structRef, 'all', { label: 'priism-all' });
                    }
                    comps.set(p.i, comp || null);
                    if (comp) entry.compRefs.push(comp.ref);
                }
                if (!comp) continue;
                const rep = await bs.representation.addRepresentation(comp, p.spec);
                entry.reps.push({
                    ref: rep && rep.ref,
                    alpha: p.spec.typeParams.alpha,
                    ignoreH: p.spec.typeParams.ignoreHydrogens,   // undefined for cartoon
                });
            }
            entry.shapeSig = _shapeSig(plan);
        }

        // Apply the pending style/visibility state of a set of entries. Rebuilds
        // run one by one; changes to the two in-place type params (alpha and the
        // hydrogen filter) and visibility flips are merged into a single state
        // transaction / a single hierarchy call.
        async function _flush(entries) {
            const patchB = mv.plugin.state.data.build();
            let patchN = 0;
            const toHide = [], toShow = [];
            for (const entry of entries) {
                if (!entry.structure || entry.removed) continue;
                const wantHidden = _isEmptyStyle(entry.styles);
                if (!wantHidden) {
                    const plan = _planFor(entry);
                    const sig = _shapeSig(plan);
                    if (!entry.shapeSig || sig !== entry.shapeSig || entry.reps.length !== plan.length) {
                        await _rebuild(entry, plan);
                        entry.hiddenApplied = undefined; // new cells: force an explicit show/hide below
                    } else {
                        plan.forEach(function (p, k) {
                            const r = entry.reps[k];
                            if (!r || !r.ref) return;
                            const a = p.spec.typeParams.alpha, ih = p.spec.typeParams.ignoreHydrogens;
                            if (r.alpha === a && r.ignoreH === ih) return;
                            patchB.to(r.ref).update(function (old) {
                                if (!old || !old.type || !old.type.params) return;
                                old.type.params.alpha = a;
                                // undefined for cartoon, which has no such param.
                                if (ih !== undefined) old.type.params.ignoreHydrogens = ih;
                            });
                            r.alpha = a; r.ignoreH = ih; patchN++;
                        });
                    }
                }
                const hide = wantHidden || entry.hidden;
                if (hide !== entry.hiddenApplied) (hide ? toHide : toShow).push(entry);
            }
            if (patchN) await patchB.commit();
            const H = mv.plugin.managers.structure.hierarchy;
            const refOf = function (entry) {
                return H.current.structures.find(function (s) { return s.cell.transform.ref === entry.structRef.ref; });
            };
            const hs = toHide.map(refOf).filter(Boolean), ss = toShow.map(refOf).filter(Boolean);
            if (hs.length) H.toggleVisibility(hs, 'hide');
            if (ss.length) H.toggleVisibility(ss, 'show');
            // Mol* un-hides the whole subtree on show: re-hide a surface that is switched off.
            toShow.forEach(function (e) { if (e.surf && !e.surf.shown) _setSurfaceShown(e, false); });
            toHide.forEach(function (e) { e.hiddenApplied = true; });
            toShow.forEach(function (e) { e.hiddenApplied = false; });
        }

        const pendingFlush = new Set();
        let flushScheduled = false;
        function _scheduleStyle(entry) {
            pendingFlush.add(entry);
            if (flushScheduled) return;
            flushScheduled = true;
            // Coalesce every style/visibility call made in this JS tick.
            Promise.resolve().then(function () {
                flushScheduled = false;
                const list = Array.from(pendingFlush); pendingFlush.clear();
                enqueue(function () { return _flush(list); });
            });
        }

        function _styleVerb(replace) {
            return function (sel, style) {
                _modelsFor(sel).forEach(function (entry) {
                    const full = !sel || (sel.serial === undefined && sel.resi === undefined);
                    const item = { sel: full ? null : { serial: sel.serial, resi: sel.resi, chain: sel.chain }, style: style || {} };
                    if (replace && full) entry.styles = [item]; else entry.styles.push(item);
                    _scheduleStyle(entry);
                });
            };
        }

        function addModel(data, fmt) {
            const f = String(fmt || 'pdb').toLowerCase();
            const entry = {
                id: nextId++, fmt: f, structRef: null, structure: null, compRefs: [], reps: [], styles: [],
                shapeSig: null, hidden: false, hiddenApplied: false, removed: false, refs: {},
                atoms: _parseAtoms(data, f === 'cif' || f === 'mmcif' ? 'cif' : f),
            };
            const handle = {
                id: entry.id, __molstarEntry: entry,
                selectedAtoms: function () { return entry.atoms.slice(); },
            };
            models.set(handle, entry);
            enqueue(async function () {
                if (entry.removed) return;
                const b = mv.plugin.builders;
                const msFmt = (f === 'cif' || f === 'mmcif') ? 'mmcif' : f;
                const raw = await b.data.rawData({ data: String(data), label: 'priism-model-' + entry.id });
                const traj = await b.structure.parseTrajectory(raw, msFmt);
                const model = await b.structure.createModel(traj);
                const struct = await b.structure.createStructure(model);
                entry.refs = { data: raw.ref, trajectory: traj.ref, model: model.ref, structure: struct.ref };
                entry.structRef = struct; entry.structure = struct.data;
                if (entry.removed) { await _removeEntries([entry]); return; }
                await _flush([entry]);
            });
            return handle;
        }

        // Remove several models in one state transaction.
        async function _removeEntries(list) {
            const b = mv && mv.plugin.state.data.build();
            list.forEach(function (entry) {
                entry.removed = true;
                if (b && entry.refs.data) b.delete(entry.refs.data);
                entry.structure = null; entry.compRefs = []; entry.reps = []; entry.surf = null;
            });
            if (b) { try { await b.commit(); } catch (e) { /* ignore */ } }
        }

        const pendingRemove = [];
        function removeModel(handle) {
            if (!handle || !handle.__molstarEntry) return;
            const entry = handle.__molstarEntry;
            entry.removed = true;
            models.delete(handle);
            pendingRemove.push(entry);
            if (pendingRemove.length > 1) return;
            Promise.resolve().then(function () {
                const list = pendingRemove.splice(0);
                enqueue(function () { return _removeEntries(list); });
            });
        }

        // Visibility / alpha of a whole model without touching its structure
        // (no re-parse): handled by _flush via cell state / representation params.
        function setModelVisible(handle, visible) {
            if (!handle || !handle.__molstarEntry) return;
            handle.__molstarEntry.hidden = !visible;
            _scheduleStyle(handle.__molstarEntry);
        }

        // Turn the hydrogen display filter on or off for everything on screen and for
        // everything loaded after it. Every entry is re-flushed, which patches the
        // param into the live representations rather than rebuilding them.
        function setHideHydrogens(on) {
            on = !!on;
            if (on === hideH) return;
            hideH = on;
            models.forEach(function (entry) { _scheduleStyle(entry); });
        }
        function zoomTo(sel, ms) {
            const targets = _modelsFor(sel);
            // Defer one microtask so style/visibility calls made earlier in this tick are
            // flushed first: camera.reset() frames the VISIBLE bounds, and the app expects the whole complex.
            Promise.resolve().then(function () { enqueue(async function () {
                if (!mv) return;
                const dur = ms || 0;
                const loaded = targets.filter(function (e) { return e.structure && !e.removed; });
                if (!loaded.length) return;
                if (!sel || !sel.model) {
                    // Let the visibility changes of the flush above reach the scene bounds.
                    await new Promise(function (r) { requestAnimationFrame(function () { requestAnimationFrame(r); }); });
                    mv.plugin.managers.camera.reset(undefined, dur);
                } else {
                    mv.plugin.managers.camera.focusLoci(L.StructureElement.Loci.all(loaded[0].structure), { durationMs: dur, extraRadius: 0, minRadius: 3 });
                }
            }); });
        }

        // Mol*'s own click behaviours (toggle-select the residue, focus it, centre the
        // camera on it) and hover tooltip would fight the app's selection UI: the app
        // owns selection state (state.fixedAtoms) and only wants pick callbacks. Strip the
        // click bindings of those behaviours (hover highlight stays) and the label tooltip.
        async function _quietBehaviors(viewer) {
            try {
                const pl = viewer.plugin;
                const ids = ['representation-select-loci', 'representation-focus-loci', 'camera-focus-loci'];
                const b = pl.state.behaviors.build();
                let n = 0;
                pl.state.behaviors.cells.forEach(function (cell, ref) {
                    const id = String(cell.transform.transformer.id);
                    if (!ids.some(function (x) { return id.endsWith(x); })) return;
                    b.to(ref).update(function (old) {
                        if (old && old.bindings) {
                            Object.keys(old.bindings).forEach(function (k) { old.bindings[k] = { triggers: [], action: '', description: '' }; });
                        }
                    });
                    n++;
                });
                if (n) await b.commit();
                const lm = pl.managers.lociLabels;
                if (lm && typeof lm.clearProviders === 'function') lm.clearProviders();
                else if (lm && Array.isArray(lm.providers)) lm.providers.length = 0;
            } catch (e) { console.warn('[molstar-backend] quiet behaviors', e); }
        }

        // ---- picking: click / hover -> app callbacks ----
        // Registrations are keyed by model entry ('*' = every model); they survive
        // restyling, and re-registering the same key simply replaces the callback.
        const clickRegs = new Map();
        const hoverRegs = new Map();
        let lastHover = null;            // {key, reg}

        function _regKeys(sel) {
            if (sel && sel.model) return sel.model.__molstarEntry ? [sel.model.__molstarEntry] : [];
            return ['*'];
        }
        function _setReg(map, sel, on, val) {
            _regKeys(sel).forEach(function (k) { if (on) map.set(k, val); else map.delete(k); });
        }
        function _regFor(map, entry) {
            return map.has(entry) ? map.get(entry) : (map.has('*') ? map.get('*') : null);
        }

        // Loci -> {entry, atom} where `atom` carries index/serial/elem/resn/resi/chain/x/y/z.
        // Sticks/bonds are hit as Bond loci: resolve to the bond end nearer the pointer.
        function _bondLocation(loci, page) {
            const SE = L.StructureElement;
            const bd = loci.bonds && loci.bonds[0];
            if (!bd) return null;
            const la = SE.Location.create(loci.structure, bd.aUnit, bd.aUnit.elements[bd.aIndex]);
            const lb = SE.Location.create(loci.structure, bd.bUnit, bd.bUnit.elements[bd.bIndex]);
            if (!page) return la;
            const SP = L.StructureProperties;
            const cv = _canvasEl(), r = cv && cv.getBoundingClientRect();
            if (!r) return la;
            const d = function (l) {
                const p = _projectClient(SP.atom.x(l), SP.atom.y(l), SP.atom.z(l));
                return p ? Math.hypot(p.x - (page[0] - window.scrollX), p.y - (page[1] - window.scrollY)) : Infinity;
            };
            return d(la) <= d(lb) ? la : lb;
        }
        function _atomFromLoci(loci, page) {
            const SE = L.StructureElement;
            if (!loci) return null;
            let loc = null;
            if (loci.kind === 'bond-loci') loc = _bondLocation(loci, page);
            else if (SE.Loci.is(loci) && !SE.Loci.isEmpty(loci)) loc = SE.Loci.getFirstLocation(loci);
            if (!loc) return null;
            const st = loc.structure, root = st.root || st;
            let entry = null;
            models.forEach(function (e) { if (!entry && e.structure && (e.structure === root || e.structure === st)) entry = e; });
            if (!entry || entry.removed) return null;
            const SP = L.StructureProperties;
            const si = SP.atom.sourceIndex(loc);
            const parsed = entry.atoms[si];
            return {
                entry: entry,
                atom: {
                    index: si,
                    serial: parsed ? parsed.serial : SP.atom.id(loc),
                    elem: SP.atom.type_symbol(loc),
                    atom: SP.atom.auth_atom_id(loc),
                    resn: SP.atom.auth_comp_id(loc),
                    resi: SP.residue.auth_seq_id(loc),
                    chain: SP.chain.auth_asym_id(loc),
                    x: SP.atom.x(loc), y: SP.atom.y(loc), z: SP.atom.z(loc),
                },
            };
        }

        function _initPicking(viewer) {
            const ib = viewer.plugin.behaviors.interaction;
            ib.click.subscribe(function (e) {
                try {
                    if (!clickRegs.size || !e.current) return;
                    const hit = _atomFromLoci(e.current.loci, e.page);
                    if (!hit) return;
                    const cb = _regFor(clickRegs, hit.entry);
                    if (!cb) return;
                    const m = e.modifiers || {};
                    cb(hit.atom, own, {
                        shiftKey: !!m.shift, ctrlKey: !!m.control, altKey: !!m.alt, metaKey: !!m.meta,
                        button: e.button, clientX: e.page ? e.page[0] : undefined, clientY: e.page ? e.page[1] : undefined,
                    }, containerEl);
                } catch (err) { console.warn('[molstar-backend] click', err); }
            });
            ib.hover.subscribe(function (e) {
                try {
                    const hit = e.current ? _atomFromLoci(e.current.loci, e.page) : null;
                    const reg = hit ? _regFor(hoverRegs, hit.entry) : null;
                    if (lastHover && (!reg || lastHover.reg !== reg)) {
                        const prev = lastHover; lastHover = null;
                        if (prev.reg.off) prev.reg.off(null, own);
                    }
                    if (!hit || !reg) return;
                    lastHover = { reg: reg };
                    if (reg.on) reg.on(hit.atom, own, e, containerEl);
                } catch (err) { console.warn('[molstar-backend] hover', err); }
            });
        }

        // ---- projection ----
        function _canvasEl() {
            return host.querySelector('.msp-viewport canvas') || host.querySelector('canvas');
        }
        const _pv = new Float32Array(4);
        // CSS client coordinates of a world point, or null.
        function _projectClient(x, y, z) {
            if (!mv) return null;
            const cv = _canvasEl();
            if (!cv || !cv.width || !cv.height) return null;
            const cam = mv.plugin.canvas3d.camera;
            cam.project(_pv, [x, y, z]);
            if (!isFinite(_pv[0]) || !isFinite(_pv[1])) return null;
            const r = cv.getBoundingClientRect();
            return {
                x: _pv[0] * r.width / cv.width + r.left,
                y: (cv.height - _pv[1]) * r.height / cv.height + r.top,
                z: _pv[2],
            };
        }
        // Page coordinates (client + scroll - documentElement client offset).
        function modelToScreen(c) {
            const one = function (a) {
                const p = _projectClient(a.x, a.y, a.z);
                if (!p) return { x: 0, y: 0, z: 0 };
                const de = document.documentElement;
                return { x: p.x + window.scrollX - de.clientLeft, y: p.y + window.scrollY - de.clientTop, z: p.z };
            };
            return Array.isArray(c) ? c.map(one) : one(c);
        }

        function selectedAtoms(sel) {
            const out = [];
            const arr = function (v) { return v === undefined ? null : new Set([].concat(v)); };
            const serial = arr(sel && sel.serial), resi = arr(sel && sel.resi && [].concat(sel.resi).map(Number)),
                elem = arr(sel && sel.elem), chain = arr(sel && sel.chain), resn = arr(sel && sel.resn);
            _modelsFor(sel).forEach(function (e) {
                e.atoms.forEach(function (a) {
                    if (serial && !serial.has(a.serial)) return;
                    if (resi && !resi.has(Number(a.resi))) return;
                    if (elem && !elem.has(a.elem)) return;
                    if (chain && !chain.has(a.chain)) return;
                    if (resn && !resn.has(a.resn)) return;
                    out.push(a);
                });
            });
            return out;
        }

        // ---- selection markers: spheres (real geometry) ----
        // Mol* 5.7 does not export MeshBuilder, so spheres with equal
        // (radius, colour, opacity) share ONE synthetic PDB structure drawn as a
        // non-pickable uniform-size spacefill representation. A group is rebuilt
        // (new data node first, then old one deleted) once per JS tick when its
        // membership changes. Only spheres flagged `selectionMarker` are drawn;
        // others (prior cloud) go through the MolViewSpec mesh path below.
        const markerGroups = new Map();
        const dirtyGroups = new Set();
        let markerFlushScheduled = false;
        let nextMarkerId = 1;

        function _markerPdb(items) {
            const lines = [];
            let i = 0;
            items.forEach(function (it) {
                i++;
                const x = it.spec.center.x.toFixed(3).padStart(8), y = it.spec.center.y.toFixed(3).padStart(8),
                    z = it.spec.center.z.toFixed(3).padStart(8);
                lines.push('HETATM' + String(i % 100000).padStart(5) + '  C   MRK A' + String(i % 10000).padStart(4) +
                    '    ' + x + y + z + '  1.00  0.00           C  ');
            });
            lines.push('END');
            return lines.join('\n');
        }

        async function _rebuildMarkerGroup(g) {
            const plugin = mv.plugin, b = plugin.builders;
            const oldRef = g.ref; g.ref = null;
            if (g.items.size) {
                const raw = await b.data.rawData({ data: _markerPdb(g.items), label: 'priism-marker' });
                const traj = await b.structure.parseTrajectory(raw, 'pdb');
                const model = await b.structure.createModel(traj);
                const struct = await b.structure.createStructure(model);
                const alpha = g.wire ? Math.min(g.opacity, 0.35) : g.opacity;
                const rep = await b.structure.representation.addRepresentation(struct, {
                    type: 'spacefill', typeParams: { alpha: alpha, ignoreHydrogens: false },
                    color: 'uniform', colorParams: { value: g.color },
                    size: 'uniform', sizeParams: { value: g.radius },
                });
                g.ref = raw.ref;
                try {
                    const cell = plugin.state.data.cells.get(rep.ref);
                    cell.obj.data.repr.setState({ pickable: false });
                } catch (e) { console.debug('[molstar-backend] marker pickable', e); }
            } else {
                markerGroups.delete(g.key);
            }
            if (oldRef) {
                const bd = plugin.state.data.build(); bd.delete(oldRef);
                await bd.commit();
            }
        }

        function _scheduleMarkers(g) {
            dirtyGroups.add(g);
            if (markerFlushScheduled) return;
            markerFlushScheduled = true;
            Promise.resolve().then(function () {
                markerFlushScheduled = false;
                const list = Array.from(dirtyGroups); dirtyGroups.clear();
                enqueue(async function () { for (const g of list) await (g.mvs ? _rebuildMvsGroup(g) : _rebuildMarkerGroup(g)); });
            });
        }

        // ---- prior cloud / interaction lines: Mol* MolViewSpec primitive meshes ----
        // The bundle has no exported MeshBuilder, but its MolViewSpec extension draws real
        // GPU meshes: `ellipsoid` (a sphere) and `tube` (with dash_length). mvs.loadMVS
        // cannot be used at runtime because it replaces the whole state tree, so at init
        // (empty state) one throwaway loadMVS captures the three transformers and their
        // default params; afterwards the same 3-node subtree (inline data -> mesh shape ->
        // shape representation) is applied directly into the live tree. All shapes with
        // the same opacity share ONE subtree (one mesh), so 1000+ cloud points stay cheap.
        // Like marker groups, a group is rebuilt (new subtree first, then the old one
        // deleted) once per JS tick.
        let mvsTpl = null;
        async function _initMvsTemplate(viewer) {
            try {
                const pl = viewer.plugin, mvs = window.molstar.PluginExtensions.mvs;
                const props0 = JSON.parse(JSON.stringify(pl.canvas3d.props));
                const bld = mvs.createBuilder();
                const pr = bld.primitives({ opacity: 0.5 });
                pr.sphere({ center: [0, 0, 0], radius: 1, color: '#ffffff' });
                pr.tube({ start: [0, 0, 0], end: [1, 0, 0], radius: 0.1, color: '#ffffff', dash_length: 0.2 });
                await mvs.loadMVS(pl, bld.getState(), { keepCamera: true, sanityChecks: false });
                // loadMVS always records a state snapshot (no option to skip it). Left in
                // place it shows a snapshot bar whose entry restores this warm-up tree.
                pl.managers.snapshot.clear();
                const T = {}, tpl = {};
                pl.state.data.cells.forEach(function (c) {
                    const id = c.transform.transformer.id;
                    if (c.transform.params === undefined) return;
                    if (!T[id]) T[id] = c.transform.transformer;
                    if (id === 'mvs.mvs-inline-primitive-data') tpl.node = JSON.parse(JSON.stringify(c.transform.params.node));
                    if (id === 'mvs.shape-representation-3d' && !tpl.repr) tpl.repr = JSON.parse(JSON.stringify(c.transform.params));
                });
                const del = pl.state.data.build();
                pl.state.data.cells.forEach(function (c, k) { if (k !== _MVS_ROOT) del.delete(k); });
                await del.commit();
                pl.canvas3d.setProps(props0);
                tpl.data = T['mvs.mvs-inline-primitive-data']; tpl.mesh = T['mvs.mvs-build-primitive-shape']; tpl.rep = T['mvs.shape-representation-3d'];
                if (tpl.data && tpl.mesh && tpl.rep && tpl.node && tpl.repr) {
                    tpl.sphere = tpl.node.children.find(function (c) { return c.params.kind === 'ellipsoid'; });
                    tpl.tube = tpl.node.children.find(function (c) { return c.params.kind === 'tube'; });
                    mvsTpl = tpl;
                }
            } catch (e) { console.warn('[molstar-backend] mvs template', e); }
        }

        const _MVS_ROOT = '-=root=-';
        async function _rebuildMvsGroup(g) {
            const plugin = mv.plugin;
            const oldRefs = g.refs; g.refs = [];
            if (g.items.size && mvsTpl) {
                const hex = function (c) { return '#' + _toInt(c).toString(16).padStart(6, '0'); };
                const node = JSON.parse(JSON.stringify(mvsTpl.node));
                node.params.opacity = g.opacity;
                node.children = [];
                g.items.forEach(function (it) {
                    const sp = it.spec, col = hex(sp.color === undefined ? 0xffffff : sp.color);
                    if (it.kind === 'sphere') {
                        const ch = JSON.parse(JSON.stringify(mvsTpl.sphere));
                        Object.assign(ch.params, { center: [sp.center.x, sp.center.y, sp.center.z], radius: sp.radius, color: col });
                        node.children.push(ch);
                    } else {
                        const ch = JSON.parse(JSON.stringify(mvsTpl.tube));
                        Object.assign(ch.params, { start: [sp.start.x, sp.start.y, sp.start.z], end: [sp.end.x, sp.end.y, sp.end.z],
                            radius: sp.radius === undefined ? 0.1 : sp.radius, color: col, dash_length: sp.dashed ? (sp.dashLength || 0.15) : null });
                        node.children.push(ch);
                    }
                });
                const bd = plugin.state.data.build();
                const d = bd.toRoot().apply(mvsTpl.data, { node: node });
                const m = d.apply(mvsTpl.mesh, { kind: 'mesh' });
                const r = m.apply(mvsTpl.rep, Object.assign({}, mvsTpl.repr, { alpha: g.opacity }));
                g.refs = [d.ref];
                await bd.commit();
                try { plugin.state.data.cells.get(r.ref).obj.data.repr.setState({ pickable: false }); } catch (e) { /* ignore */ }
            } else if (!g.items.size) {
                mvsGroups.delete(g.key);
            } else {
                notYet('mvs shapes (template unavailable)');
            }
            if (oldRefs.length) {
                const bd = plugin.state.data.build();
                oldRefs.forEach(function (r) { if (plugin.state.data.cells.has(r)) bd.delete(r); });
                await bd.commit();
            }
        }
        const mvsGroups = new Map();
        function _addMvsShape(kind, spec) {
            const opacity = spec.opacity === undefined ? 1 : spec.opacity;
            const key = 'mvs|' + opacity;
            let g = mvsGroups.get(key);
            if (!g) { g = { key: key, mvs: true, opacity: opacity, items: new Set(), refs: [] }; mvsGroups.set(key, g); }
            const item = { _molstarShape: true, kind: kind, spec: spec, group: g };
            g.items.add(item);
            _scheduleMarkers(g);
            return item;
        }

        function addSphere(spec) {
            if (!spec || !spec.center) { notYet('addSphere (no center)'); return { _molstarNoop: true }; }
            if (!spec.selectionMarker) return _addMvsShape('sphere', spec);
            const color = _toInt(spec.color === undefined ? 0xffffff : spec.color);
            const opacity = spec.opacity === undefined ? 1 : spec.opacity;
            const wire = !!spec.wireframe;
            const key = [spec.radius, color, opacity, wire].join('|');
            let g = markerGroups.get(key);
            if (!g) {
                g = { key: key, radius: spec.radius, color: color, opacity: opacity, wire: wire, items: new Set(), ref: null };
                markerGroups.set(key, g);
            }
            const item = { _molstarMarker: true, id: nextMarkerId++, spec: spec, group: g };
            g.items.add(item);
            _scheduleMarkers(g);
            return item;
        }
        function addCylinder(spec) {
            if (!spec || !spec.start || !spec.end) { notYet('addCylinder (no ends)'); return { _molstarNoop: true }; }
            return _addMvsShape('tube', spec);
        }
        function removeShape(h) {
            if (!h || !h.group) return;
            if ((h._molstarMarker || h._molstarShape) && h.group.items.delete(h)) _scheduleMarkers(h.group);
        }

        // ---- surfaces: molecular-surface representation per model ----
        // One extra component+representation per model, created lazily and then only
        // shown/hidden and re-alpha'd (never rebuilt), so toggling adds no state cells.
        async function _applySurface(entry, want) {
            if (!entry.structure || entry.removed) return;
            const plugin = mv.plugin;
            let s = entry.surf;
            if (!s) {
                const bs = plugin.builders.structure;
                // Own tag key: tryCreateComponentStatic('all') would REUSE the component _rebuild
                // makes (same 'static-all' tag) and delete the surface with it.
                const comp = await bs.tryCreateComponent(entry.structRef,
                    { type: { name: 'static', params: 'all' }, nullIfEmpty: true, label: 'priism-surface' }, 'priism-surface');
                if (!comp || entry.removed) return;
                const rep = await bs.representation.addRepresentation(comp, {
                    type: 'molecular-surface', typeParams: { alpha: want.alpha, ignoreHydrogens: true },
                    color: 'uniform', colorParams: { value: want.color },
                });
                s = entry.surf = { comp: comp.ref, rep: rep.ref, alpha: want.alpha, color: want.color, shown: true };
                try { plugin.state.data.cells.get(rep.ref).obj.data.repr.setState({ pickable: false }); } catch (e) { /* ignore */ }
                return;
            }
            if (want.alpha !== s.alpha || want.color !== s.color) {
                const b = plugin.state.data.build();
                b.to(s.rep).update(function (old) {
                    old.type.params.alpha = want.alpha;
                    old.colorTheme.params.value = want.color;
                });
                await b.commit();
                s.alpha = want.alpha; s.color = want.color;
            }
            await _setSurfaceShown(entry, true);
        }
        async function _setSurfaceShown(entry, on) {
            const s = entry.surf;
            if (!s || entry.removed) return;
            s.shown = on;
            if (mv.plugin.state.data.cells.has(s.rep)) await mv.plugin.state.data.updateCellState(s.rep, { isHidden: !on });
        }
        function addSurface(type, style, sel) {
            const want = {
                alpha: style && style.opacity !== undefined ? style.opacity : 1,
                color: _toInt(style && style.color !== undefined ? style.color : 0xffffff),
            };
            const targets = _modelsFor(sel);
            targets.forEach(function (e) { e.surfWant = true; });
            return enqueue(function () { return Promise.all(targets.map(function (e) { return _applySurface(e, want); })); }).then(function () { return 0; });
        }
        function removeAllSurfaces() {
            models.forEach(function (e) { e.surfWant = false; });
            const list = Array.from(models.values());
            enqueue(function () { return Promise.all(list.map(function (e) { return _setSurfaceShown(e, false); })); });
        }

        // ---- atom labels: DOM overlay projected through modelToScreen ----
        // (Mol* has no exported Text geometry builder in 5.7.)
        const labelLayer = document.createElement('div');
        labelLayer.style.cssText = 'position:absolute;inset:0;overflow:hidden;pointer-events:none;z-index:2;';
        containerEl.appendChild(labelLayer);
        const labels = new Set();
        let labelRaf = 0;
        function _placeLabels() {
            labelRaf = 0;
            if (!labels.size) return;
            const cr = containerEl.getBoundingClientRect();
            labels.forEach(function (l) {
                const p = _projectClient(l.pos.x, l.pos.y, l.pos.z);
                if (!p) { l.el.style.display = 'none'; return; }
                l.el.style.display = '';
                l.el.style.transform = 'translate(' + (p.x - cr.left).toFixed(1) + 'px,' + (p.y - cr.top).toFixed(1) + 'px) translate(-50%,-50%)';
            });
        }
        function _scheduleLabels() { if (!labelRaf) labelRaf = requestAnimationFrame(_placeLabels); }
        ready.then(function (viewer) {
            viewer.plugin.canvas3d.didDraw.subscribe(_scheduleLabels);
        });
        function addLabel(text, spec) {
            spec = spec || {};
            if (!spec.position) return { _molstarNoop: true };
            const el = document.createElement('div');
            el.textContent = text;
            const fc = spec.fontColor === undefined ? '#333' : (typeof spec.fontColor === 'number' ? '#' + spec.fontColor.toString(16).padStart(6, '0') : spec.fontColor);
            el.style.cssText = 'position:absolute;left:0;top:0;white-space:nowrap;font:' + (spec.fontSize || 13) +
                'px/1 sans-serif;color:' + fc + ';text-shadow:0 0 2px #fff,0 0 2px #fff;display:none;';
            labelLayer.appendChild(el);
            const l = { _molstarLabel: true, el: el, pos: { x: spec.position.x, y: spec.position.y, z: spec.position.z } };
            labels.add(l);
            _scheduleLabels();
            return l;
        }
        function removeLabel(l) {
            if (!l || !l._molstarLabel) return;
            labels.delete(l);
            if (l.el.parentNode) l.el.parentNode.removeChild(l.el);
        }

        // ---- PNG export: Mol*'s viewport screenshot helper (canvas-size PNG), with the
        // DOM atom labels composited on top (they are not part of the WebGL canvas). ----
        async function pngURI() {
            await ready;
            const uri = await mv.plugin.helpers.viewportScreenshot.getImageDataUri();
            if (!labels.size) return uri;
            const img = new Image();
            img.src = uri;
            await img.decode();
            const c = document.createElement('canvas');
            c.width = img.naturalWidth; c.height = img.naturalHeight;
            const g = c.getContext('2d');
            g.drawImage(img, 0, 0);
            const cv = _canvasEl(), cr = cv.getBoundingClientRect();
            const k = c.width / cr.width;
            g.textAlign = 'center'; g.textBaseline = 'middle';
            labels.forEach(function (l) {
                const p = _projectClient(l.pos.x, l.pos.y, l.pos.z);
                if (!p) return;
                const x = (p.x - cr.left) * k, y = (p.y - cr.top) * k;
                g.font = (parseFloat(l.el.style.fontSize) || 13) * k + 'px sans-serif';
                g.lineWidth = 3 * k; g.strokeStyle = '#fff'; g.strokeText(l.el.textContent, x, y);
                g.fillStyle = l.el.style.color || '#333'; g.fillText(l.el.textContent, x, y);
            });
            return c.toDataURL('image/png');
        }
        async function downloadPng(filename) {
            const a = document.createElement('a');
            a.href = await pngURI();
            a.download = filename || 'viewer.png';
            document.body.appendChild(a); a.click(); a.remove();
        }

        const own = {
            backend: 'molstar',
            pngURI: pngURI,
            downloadPng: downloadPng,
            ready: ready,
            models: models,
            getRefs: function (handle) { return handle && handle.__molstarEntry ? handle.__molstarEntry.refs : null; },
            get molstar() { return mv; },
            SurfaceType: { VDW: 1, MS: 2, SAS: 3, SES: 4 },
            addModel: addModel,
            removeModel: removeModel,
            setStyle: _styleVerb(true),
            addStyle: _styleVerb(false),
            zoomTo: zoomTo,
            render: function () { if (mv) { try { mv.plugin.canvas3d.requestDraw(); } catch (e) { /* ignore */ } } },
            resize: _fit,
            // Read-only view of Mol*'s expanded layout, plus the way out of it.
            // There is deliberately no way IN from here: Mol*'s own viewport button
            // is the single control, so the two can never disagree. app.js can call
            // exitExpanded() from a teardown (an in-place RESET leaves the viewer
            // expanded and empty today) without having to know about Mol*.
            isExpanded: function () { return expandedOn; },
            exitExpanded: _leaveExpanded,
            // Hydrogens: a display filter over whatever is loaded, see _repParams.
            setHideHydrogens: setHideHydrogens,
            getHideHydrogens: function () { return hideH; },
            setModelVisible: setModelVisible,
            selectedAtoms: selectedAtoms,
            modelToScreen: modelToScreen,
            setClickable: function (sel, on, cb) { _setReg(clickRegs, sel, on !== false, cb); },
            setHoverable: function (sel, on, onHover, onUnhover) {
                _setReg(hoverRegs, sel, on !== false, { on: onHover, off: onUnhover });
            },
            addSphere: addSphere, removeShape: removeShape,
            addLabel: addLabel, removeLabel: removeLabel,
            addSurface: addSurface, removeAllSurfaces: removeAllSurfaces, addCylinder: addCylinder,
        };
        return own;
    }

    window.ViewerAdapter = {
        create: function (containerEl, opts) { return _createMolstar(containerEl, opts); },
    };
})();
