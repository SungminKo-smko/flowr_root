// Run app.js in node against a stubbed DOM, so the forgotten-job recovery can be
// tested as BEHAVIOUR and not just as text that is present in the file.
//
// Why a vm context and not jsdom: app.js is one 11k-line script of top-level
// function declarations with no module system and no exports, and jsdom is not a
// declared dependency of this repo (nor is any JS test runner). vm.runInContext
// gives every one of those declarations as a property of the sandbox global,
// which is what lets a scenario call authFetch() directly and replace showToast.
//
// The element stub has a real backing store keyed by selector, so textContent,
// dataset, classList and files round-trip and an assertion about the screen means
// something. It is NOT a browser: layout, events and CSS do not exist here, so a
// scenario may only assert about state and about the calls that were made.
const fs = require('fs');
const path = require('path');
const vm = require('vm');
// FLOWR_APP_JS points this at a MUTANT copy of app.js. test_js_scenarios.py uses
// it to check that these scenarios actually fail when a rule is deleted -- a
// suite that cannot fail is the thing this whole file exists to avoid.
const APP_JS = process.env.FLOWR_APP_JS
    || path.join(__dirname, '..', '..', 'frontend', 'app.js');
const src = fs.readFileSync(APP_JS, 'utf8');

// ── A minimal element with a real backing store, so textContent/dataset/files
//    round-trip and assertions about the screen mean something. ──
const registry = new Map();          // id/selector key -> element
function makeEl(key = '') {
    const store = {
        _key: key, textContent: '', innerHTML: '', title: '', value: '42',
        checked: false, disabled: false, files: [], style: {}, id: key,
        dataset: {},
        classList: {
            _s: new Set(),
            add(...c) { c.forEach(x => this._s.add(x)); },
            remove(...c) { c.forEach(x => this._s.delete(x)); },
            toggle(c, on) { if (on === undefined) { this._s.has(c) ? this._s.delete(c) : this._s.add(c); } else if (on) this._s.add(c); else this._s.delete(c); },
            contains(c) { return this._s.has(c); },
        },
        _children: [],
        getAttribute() { return '42'; },
        setAttribute() {},
        removeAttribute() {},
        hasAttribute() { return false; },
        focus() {}, blur() {}, scrollIntoView() {},
        getBoundingClientRect() { return { top: 0, left: 0, width: 0, height: 0, bottom: 0, right: 0 }; },
        insertAdjacentHTML() {},
        addEventListener() {}, removeEventListener() {}, dispatchEvent() {},
        appendChild(c) { store._children.push(c); return c; },
        insertBefore(c) { store._children.push(c); return c; },
        replaceChild() {},
        remove() {},
        click() {},
        cloneNode() { return makeEl(key); },
        closest() { return store; },
        querySelector(sel) { return elFor(`${key} ${sel}`); },
        querySelectorAll() { return []; },
        // appendChild() already records into _children; exposing it as .children
        // is what lets a scenario assert that something was actually appended
        // (and what _renderAffinityPlots's own "did I draw anything" check reads).
        get children() { return store._children; },
        // Plotly's event API, used as elementNode.on('plotly_click', fn).
        on() {},
        get parentNode() { return store; },
    };
    return store;
}
function elFor(key) {
    if (!registry.has(key)) registry.set(key, makeEl(key));
    return registry.get(key);
}

const toasts = [];
const log = [];
const sandbox = {
    console: { log: (...a) => log.push(['log', ...a]), warn: (...a) => log.push(['warn', ...a]),
               info: (...a) => log.push(['info', ...a]), debug: () => {}, error: (...a) => log.push(['error', ...a]) },
    document: {
        documentElement: elFor(':root'), body: elFor('body'),
        getElementById: (id) => elFor('#' + id),
        querySelector: (s) => elFor(s),
        querySelectorAll: (s) => sandbox.__qsa(s),
        createElement: () => makeEl('<new>'),
        createDocumentFragment: () => makeEl('<fragment>'),
        createTextNode: () => makeEl('<text>'),
        addEventListener() {}, removeEventListener() {},
    },
    // Overridable per test; default: nothing matches.
    __qsa: () => [],
    getComputedStyle: () => ({ getPropertyValue: () => '' }),
    window: { confirm: () => true, addEventListener() {}, location: { reload() {} }, matchMedia: () => ({ matches: false, addEventListener() {} }) },
    navigator: { userAgent: 'node' },
    URL: { createObjectURL: () => 'blob:x', revokeObjectURL() {} },
    Blob: class {},
    File: class { constructor(name) { this.name = name; } },
    FormData: class { constructor() { this._d = []; } append(k, v) { this._d.push([k, v]); } },
    AbortController, AbortSignal, Headers, Response, Request,
    setTimeout, clearTimeout, setInterval, clearInterval,
    Promise, Map, Set, Date, JSON, Math, Number, Array, Object, String, Error, DOMException,
    fetch: null,
    localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox;
const ctx = vm.createContext(sandbox);
try {
    vm.runInContext(src, ctx, { filename: 'app.js' });
} catch (e) {
    console.log('EVAL FAILED:', e.message);
    process.exit(1);
}
// Capture toasts instead of rendering them. showToast is a top-level function
// declaration, so it is a property of the vm global and can be replaced.
// Enough of a toast element for showStickyToast() to work on, since what it does
// to the returned object -- clearing the timer, marking it sticky -- is part of
// what the scenarios check.
// Kept, so a scenario can exercise the real function's own logic (its 5-toast
// cap, which decides WHICH toast to evict) with a stand-in toast list.
vm.runInContext('__realShowToast = showToast;', ctx);
vm.runInContext(
    'showToast = (m, t) => { const el = { message: m, textContent: m, type: t, dataset: {}, style: {},'
    + ' title: "", _timer: setTimeout(() => {}, 0), dismissed: false,'
    + ' dismiss() { this.dismissed = true; }, addEventListener(ev, fn) { this._on = fn; } };'
    + ' __toast(el); return el; };',
    ctx,
);
sandbox.__toast = (el) => toasts.push(el);

console.log('app.js evaluated in node OK');
module.exports = { sandbox, ctx, log, vm, toasts, elFor, makeEl, registry };
