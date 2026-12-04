/* ViewerAdapter: the single choke point between app.js and the 3D viewer.
 *
 * Stage 0 of the 3Dmol -> Mol* migration: only the 3Dmol backend exists and
 * every call is a pass-through with 3Dmol's own signatures, so call sites and
 * behaviour are unchanged. Later stages add other backends behind the
 * `?viewer=` URL flag (wins) / localStorage `priism.viewer`.
 *
 * Usage: const v = ViewerAdapter.create(containerEl, opts);  v.addModel(...)
 */
(function () {
    'use strict';

    const IMPLEMENTED = ['3dmol', 'molstar'];

    function _requestedBackend() {
        let want = null;
        try { want = new URLSearchParams(location.search).get('viewer'); } catch (e) { /* ignore */ }
        if (!want) {
            try { want = localStorage.getItem('priism.viewer'); } catch (e) { /* ignore */ }
        }
        return want ? String(want).toLowerCase() : 'molstar';
    }

    function _resolveBackend() {
        const want = _requestedBackend();
        if (!IMPLEMENTED.includes(want)) {
            console.warn('[ViewerAdapter] viewer backend "' + want + '" is not implemented; falling back to Mol*.');
            return 'molstar';
        }
        return want;
    }

    function _create3Dmol(containerEl, opts) {
        const raw = $3Dmol.createViewer(containerEl, opts);
        const own = {
            backend: '3dmol',
            raw: raw,
            // 3Dmol constants / statics exposed so app.js needs no $3Dmol global.
            SurfaceType: $3Dmol.SurfaceType,
            setSyncSurface: function (on) { return $3Dmol.setSyncSurface(on); },
        };
        // Pass-through for every other member (methods bound to the viewer,
        // properties such as hoverTimeout read/written on the viewer itself).
        return new Proxy(own, {
            get(target, prop) {
                if (prop in target) return target[prop];
                const val = raw[prop];
                return typeof val === 'function' ? val.bind(raw) : val;
            },
            set(target, prop, value) {
                if (prop in target) { target[prop] = value; } else { raw[prop] = value; }
                return true;
            },
            has(target, prop) { return prop in target || prop in raw; },
        });
    }


    /* ======================================================================
       Mol* backend (stage 1: protein + ligand display, camera, resize).
       Default backend. ?viewer=3dmol / localStorage priism.viewer=3dmol selects legacy 3Dmol.
       The Mol* bundle is loaded lazily; every mutating call is queued behind
       init so the synchronous 3Dmol-shaped API of app.js keeps working.
       Verbs outside stage 1 are logged no-ops.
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
            // Canvas only: no Mol* chrome, and no 1px plugin border (the box must
            // keep exactly the geometry the 3Dmol canvas has).
            const st = document.createElement('style');
            // Both rules are lifted by body.priism-molstar-panel (Mol* panel toggle).
            st.textContent = 'body:not(.priism-molstar-panel) #viewer3d .msp-plugin-content{border:0!important}' +
                'body:not(.priism-molstar-panel) #viewer3d .msp-viewport-controls{display:none!important}';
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
                viewportShowExpand: false, viewportShowControls: false, viewportShowSettings: false,
                viewportShowSelectionMode: false, viewportShowAnimation: false,
                viewportShowTrajectoryControls: false, viewportShowReset: false,
                viewportShowScreenshotControls: false,
            }).then(function (viewer) {
                mv = viewer; L = molstar.lib.structure;
                try {
                    viewer.plugin.canvas3d.setProps({ renderer: {
                        backgroundColor: _toInt(bg),
                        highlightColor: _toInt(_cssColor('--selected-viewer', '#9B4DD8')),
                        selectColor: _toInt(_cssColor('--accent', '#2F45D3')),
                    } });
                } catch (e) { console.debug('[molstar-backend] renderer props', e); }
                _fit();
                return viewer;
            });
        });
        ready.catch(function (e) { console.error('[molstar-backend] init failed', e); });
        queue = ready.then(function () { }, function () { });

        // Mol* own panels (sidebar, sequence, viewport buttons). They render inside
        // `host`, which is absolutely positioned in the container, so the outer box
        // never changes.
        function setPanelVisible(on) {
            document.body.classList.toggle('priism-molstar-panel', !!on);
            return ready.then(function () {
                try {
                    mv.plugin.layout.setProps({
                        showControls: !!on,
                        regionState: { left: 'full', right: 'full', top: 'full', bottom: 'hidden' },
                    });
                    // 5.7: setProps changes the state but the layout React component is not
                    // re-rendered; nudge it explicitly.
                    mv.plugin.layout.events.updated.next(undefined);
                } catch (e) { console.warn('[molstar-backend] panel', e); }
                setTimeout(_fit, 50);
            });
        }

        // Keep Mol*'s drawing buffer in step with the container; never at 0x0.
        function _fit() {
            if (!mv) return;
            const r = containerEl.getBoundingClientRect();
            if (r.width < 1 || r.height < 1) return;
            try { mv.plugin.handleResize(); } catch (e) { /* ignore */ }
        }
        if (typeof ResizeObserver !== 'undefined') new ResizeObserver(_fit).observe(containerEl);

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

        function _repParams(style, opacityOverride) {
            const out = [];
            const col = function (st) {
                if (st.color === 'spectrum') return { color: 'sequence-id' };
                if (st.color !== undefined && st.colorscheme === undefined) return { color: 'uniform', colorParams: { value: _toInt(st.color) } };
                return { color: 'element-symbol', colorParams: { carbonColor: { name: 'element-symbol', params: {} } } };
            };
            const A = function (v) {
                if (opacityOverride !== null && opacityOverride !== undefined) return opacityOverride;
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
                } }, col(sp && !style.stick ? sp : st)));
            }
            return out;
        }

        // Flat plan of every representation an entry should have:
        // [{item, selKey, spec}] in creation order.
        function _planFor(entry) {
            const plan = [];
            entry.styles.forEach(function (item, i) {
                _repParams(item.style, entry.opacity).forEach(function (spec) {
                    plan.push({ item: item, i: i, spec: spec });
                });
            });
            return plan;
        }
        function _shapeSig(plan) {
            return JSON.stringify(plan.map(function (p) {
                const tp = Object.assign({}, p.spec.typeParams); delete tp.alpha;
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
                entry.reps.push({ ref: rep && rep.ref, alpha: p.spec.typeParams.alpha });
            }
            entry.shapeSig = _shapeSig(plan);
        }

        // Apply the pending style/visibility state of a set of entries. Rebuilds
        // run one by one; alpha-only changes and visibility flips are merged into
        // a single state transaction / a single hierarchy call.
        async function _flush(entries) {
            const alphaB = mv.plugin.state.data.build();
            let alphaN = 0;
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
                            if (r && r.ref && r.alpha !== p.spec.typeParams.alpha) {
                                const a = p.spec.typeParams.alpha;
                                alphaB.to(r.ref).update(function (old) {
                                    if (old && old.type && old.type.params) old.type.params.alpha = a;
                                });
                                r.alpha = a; alphaN++;
                            }
                        });
                    }
                }
                const hide = wantHidden || entry.hidden;
                if (hide !== entry.hiddenApplied) (hide ? toHide : toShow).push(entry);
            }
            if (alphaN) await alphaB.commit();
            const H = mv.plugin.managers.structure.hierarchy;
            const refOf = function (entry) {
                return H.current.structures.find(function (s) { return s.cell.transform.ref === entry.structRef.ref; });
            };
            const hs = toHide.map(refOf).filter(Boolean), ss = toShow.map(refOf).filter(Boolean);
            if (hs.length) H.toggleVisibility(hs, 'hide');
            if (ss.length) H.toggleVisibility(ss, 'show');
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
                shapeSig: null, hidden: false, hiddenApplied: false, opacity: null, removed: false, refs: {},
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
                entry.structure = null; entry.compRefs = []; entry.reps = [];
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
        function setModelOpacity(handle, alpha) {
            if (!handle || !handle.__molstarEntry) return;
            handle.__molstarEntry.opacity = alpha === null || alpha === undefined ? null : Math.max(0, Math.min(1, alpha));
            _scheduleStyle(handle.__molstarEntry);
        }

        function zoomTo(sel, ms) {
            const targets = _modelsFor(sel);
            enqueue(async function () {
                if (!mv) return;
                const dur = ms || 0;
                const loaded = targets.filter(function (e) { return e.structure && !e.removed; });
                if (!loaded.length) return;
                if (!sel || !sel.model) {
                    mv.plugin.managers.camera.reset(undefined, dur);
                } else {
                    mv.plugin.managers.camera.focusLoci(L.StructureElement.Loci.all(loaded[0].structure), { durationMs: dur });
                }
            });
        }

        const own = {
            backend: 'molstar',
            ready: ready,
            models: models,
            getRefs: function (handle) { return handle && handle.__molstarEntry ? handle.__molstarEntry.refs : null; },
            get molstar() { return mv; },
            SurfaceType: { VDW: 1, MS: 2, SAS: 3, SES: 4 },
            setSyncSurface: function () { notYet('setSyncSurface'); },
            addModel: addModel,
            removeModel: removeModel,
            setStyle: _styleVerb(true),
            addStyle: _styleVerb(false),
            zoomTo: zoomTo,
            render: function () { if (mv) { try { mv.plugin.canvas3d.requestDraw(); } catch (e) { /* ignore */ } } },
            resize: _fit,
            setPanelVisible: setPanelVisible,
            setModelVisible: setModelVisible,
            setModelOpacity: setModelOpacity,
            batch: function (fn) { return fn(); }, // calls in one tick are coalesced already
            clear: function () { Array.from(models.keys()).forEach(removeModel); },
            removeAllModels: function () { Array.from(models.keys()).forEach(removeModel); },
            // Harmless-value stubs (stage 1 does not draw these).
            selectedAtoms: function () { notYet('selectedAtoms'); return []; },
            modelToScreen: function () { notYet('modelToScreen'); return { x: 0, y: 0, z: 0 }; },
            addSurface: function () { notYet('addSurface'); return Promise.resolve(0); },
        };
        const stubs = {};
        return new Proxy(own, {
            get(target, prop) {
                if (prop in target) return target[prop];
                if (typeof prop === 'symbol' || prop === 'then') return undefined;
                if (prop in stubs) return stubs[prop];
                if (/^(add|remove|set|enable|show|hide|get|center|rotate|translate|pngURI|spin|clear|vibrate|animate)/.test(prop)) {
                    stubs[prop] = function () { notYet(prop); return /^add/.test(prop) ? { _molstarNoop: true } : null; };
                    return stubs[prop];
                }
                return undefined;
            },
            set(target, prop, value) { target[prop] = value; return true; },
            has(target, prop) { return prop in target; },
        });
    }

    window.ViewerAdapter = {
        create: function (containerEl, opts) {
            if (_resolveBackend() === 'molstar') return _createMolstar(containerEl, opts);
            return _create3Dmol(containerEl, opts);
        },
    };
})();
