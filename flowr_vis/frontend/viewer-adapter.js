/* ViewerAdapter: the single choke point between app.js and the 3D viewer.
 *
 * Stage 0 of the 3Dmol -> Mol* migration: only the 3Dmol backend exists and
 * every call is a pass-through with 3Dmol's own signatures, so call sites and
 * behaviour are unchanged. Later stages add other backends behind the
 * `?viewer=` URL flag / localStorage `priism.viewer`.
 *
 * Usage: const v = ViewerAdapter.create(containerEl, opts);  v.addModel(...)
 */
(function () {
    'use strict';

    const IMPLEMENTED = ['3dmol'];

    function _requestedBackend() {
        let want = null;
        try { want = new URLSearchParams(location.search).get('viewer'); } catch (e) { /* ignore */ }
        if (!want) {
            try { want = localStorage.getItem('priism.viewer'); } catch (e) { /* ignore */ }
        }
        return want ? String(want).toLowerCase() : '3dmol';
    }

    function _resolveBackend() {
        const want = _requestedBackend();
        if (!IMPLEMENTED.includes(want)) {
            console.warn('[ViewerAdapter] viewer backend "' + want + '" is not implemented; falling back to 3Dmol.');
            return '3dmol';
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

    window.ViewerAdapter = {
        create: function (containerEl, opts) {
            _resolveBackend();
            return _create3Dmol(containerEl, opts);
        },
    };
})();
