import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

const source = readFileSync(new URL('../comfyui_nodes/snapref/web/snapref.js', import.meta.url), 'utf8');

test('a removed slot cannot receive its pending upload', async () => {
  const body = source.match(/const setFile = async \(f\) => \{([\s\S]*?)\n  \};/)[1];
  let finish;
  const context = vm.createContext({ uploadVersion: 0, uploadFile: () => new Promise(resolve => { finish = resolve; }),
    w: { name: { value: 'B.png', options: { values: [] } } }, render() {}, node: { setDirtyCanvas() {} } });
  const setFile = vm.runInContext(`(async (f) => {${body}})`, context);
  const pending = setFile({ type: 'image/png' });
  context.uploadVersion++;
  context.w.name.value = 'C.png';
  finish('replacement-B.png');
  await pending;
  assert.equal(context.w.name.value, 'C.png');
  const current = setFile({ type: 'image/png' });
  finish('new-C.png');
  await current;
  assert.equal(context.w.name.value, 'new-C.png');
});

const topLevel = (name) => source.match(new RegExp(`(?:async )?function ${name}\\([\\s\\S]*?\\n\\}\\n`))[0];

test('pasted or node-dropped pictures go to a free slot, not always the first', () => {
  const pickSlot = vm.runInNewContext(`(${topLevel('pickSlot')})`);
  const plain = (r) => JSON.parse(JSON.stringify(r));
  assert.deepEqual(plain(pickSlot([false, false, false], 2, 8)), { slot: 0, shown: 2 });
  assert.deepEqual(plain(pickSlot([true, false, false], 2, 8)), { slot: 1, shown: 2 });
  assert.deepEqual(plain(pickSlot([true, true, false], 2, 8)), { slot: 2, shown: 3 });
  assert.deepEqual(plain(pickSlot([true, false, true, true], 4, 8)), { slot: 1, shown: 4 });
  assert.deepEqual(plain(pickSlot(Array(8).fill(true), 8, 8)), { slot: 0, shown: 8 });
});

test('cards take files and images dragged from ComfyUI itself, not other sites', async () => {
  const fetched = [];
  const context = vm.createContext({
    location: { href: 'http://127.0.0.1:8188/', origin: 'http://127.0.0.1:8188' }, URL,
    File: class { constructor(parts, name, opts) { this.name = name; this.type = opts.type; } },
    fetch: async (url) => { fetched.push(String(url)); return { ok: true, blob: async () => ({ type: 'image/png' }) }; },
  });
  vm.runInContext(`${topLevel('transferSource')}\n${topLevel('resolveImage')}`, context);
  const dt = (files, uri = '') => ({ files, getData: (t) => (t === 'text/uri-list' ? uri : '') });
  const png = { type: 'image/png', name: 'a.png' };
  const pick = (d) => vm.runInContext('(d) => resolveImage(transferSource(d))', context)(d);
  assert.equal(await pick(dt([png])), png);
  assert.equal(await pick(dt([{ type: 'text/plain' }])), null);
  const own = await pick(dt([], 'http://127.0.0.1:8188/api/view?filename=out_0001.png&type=output'));
  assert.equal(own.name, 'out_0001.png');
  assert.equal(await pick(dt([], 'https://example.com/x.png')), null);
  assert.equal(await pick(dt([], '# comment')), null);
  assert.deepEqual(fetched, ['http://127.0.0.1:8188/api/view?filename=out_0001.png&type=output']);
});

test('restoring saved rows preserves height; adding a row grows once', () => {
  const body = source.match(/const syncAll = \(resize = true\) => \{([\s\S]*?)\n      \};/)[1];
  const node = { properties: { snapref_slots: 3 }, size: [440, 800], computeSize: () => [440, 620], setSize(size) { this.size = size; } };
  const context = vm.createContext({ rows: 1, MAX_REFERENCES: 8, node, segButtons: [], modeW: {},
    refWidgets: [{ name: { value: 'A' } }, { name: { value: 'B' } }, { name: { value: 'C' } }],
    pictures: Array.from({ length: 8 }, () => ({ el: {}, render() {} })),
    viewUrl: name => name || null, add: {}, panel: { style: {} }, minHeight: () => 620, fid: { sync() {} } });
  const sync = vm.runInContext(`((resize = true) => {${body}})`, context);
  sync(false);
  sync();
  assert.equal(node.size[1], 800);
  node.properties.snapref_slots = 5;
  sync();
  sync();
  assert.equal(node.size[1], 1040);
});

const plain = (r) => JSON.parse(JSON.stringify(r));
const KEEP = '1 keeps every detail of the picture · lower follows your prompt more freely';

test('modeCopy gives the style copy and falls back to cs', () => {
  const modeCopy = vm.runInNewContext(`(${topLevel('modeCopy')})`);
  assert.deepEqual(plain(modeCopy('Style')), { key: 'style', accent: '#a98bf5', tag: 'STYLE',
    empty1: 'Artwork in the style you want', emptyN: 'optional · same artist', prompt: 'Write the character and the scene',
    fidelity: "1 follows the picture's look closely · lower follows your prompt more freely" });
  assert.deepEqual(plain(modeCopy('Character')), { key: 'char', accent: '#5b9cf5', tag: 'REFERENCE',
    empty1: 'Character picture', emptyN: 'optional · same character',
    prompt: 'Write the scene · add artist tags for the style', fidelity: KEEP });
  const cs = { key: 'cs', accent: '#ff6b35', tag: 'REFERENCE', empty1: 'Character picture',
    emptyN: 'optional · same character', prompt: 'Write only the scene', fidelity: KEEP };
  assert.deepEqual(plain(modeCopy('Character & Style')), cs);
  for (const unknown of ['Something else', undefined, null, '']) assert.deepEqual(plain(modeCopy(unknown)), cs);
  assert.equal(modeCopy('style').key, 'style');   // the node's mode keys work too
});

test('styleSupport reads the adapter table', () => {
  const styleSupport = vm.runInNewContext(`(${topLevel('styleSupport')})`);
  const info = { adapters: {
    'snapref_v2s_pre.safetensors': { modes: ['cs', 'char', 'style'], style: true },
    'snapref_v2a.safetensors': { modes: ['cs', 'char'], style: false },
    'snapref_partial.safetensors': { error: 'ValueError: header cut short (file incomplete)' },
  } };
  assert.equal(styleSupport(info, 'snapref_v2s_pre.safetensors'), true);
  assert.equal(styleSupport(info, 'snapref_v2a.safetensors'), false);
  assert.equal(styleSupport(info, 'snapref_partial.safetensors'), null);   // error: unknown, keep Style usable
  assert.equal(styleSupport(info, 'snapref_new.safetensors'), null);       // not in the table
  assert.equal(styleSupport(null, 'snapref_v2a.safetensors'), null);       // the request failed
  assert.equal(styleSupport({}, 'snapref_v2a.safetensors'), null);
  assert.equal(styleSupport(info.adapters, 'snapref_v2a.safetensors'), false);   // the bare table works too
});

test('style mode kept with a warning when the adapter lacks it', () => {
  const ctx = vm.createContext({});
  vm.runInContext(`${topLevel('modeNotice')}\n${topLevel('pickMode')}\n${topLevel('modeButton')}`, ctx);
  const notice = 'This adapter has no Style mode. Choose snapref_v2s_pre or another style adapter.';
  assert.equal(ctx.modeNotice('Style', false), notice);
  assert.equal(ctx.modeNotice('Style', null), '');
  assert.equal(ctx.modeNotice('Style', true), '');
  assert.equal(ctx.modeNotice('Character', false), '');
  // a saved Style value stays Style; clicking the dim Style button changes nothing, the others still work
  assert.equal(ctx.pickMode('Style', 'Style', false), 'Style');
  assert.equal(ctx.pickMode('Character', 'Style', false), 'Character');
  assert.equal(ctx.pickMode('Style', 'Character', false), 'Character');
  assert.equal(ctx.pickMode('Character', 'Style', null), 'Style');
  assert.equal(ctx.pickMode('Character', 'Style', true), 'Style');
  const tip = 'Style needs an adapter with a style branch (e.g. snapref_v2s_pre)';
  assert.deepEqual(plain(ctx.modeButton('Style', 'Style', false)), { on: true, dis: true, title: tip });
  assert.deepEqual(plain(ctx.modeButton('Style', 'Character', false)), { on: false, dis: true, title: tip });
  assert.deepEqual(plain(ctx.modeButton('Style', 'Character', null)), { on: false, dis: false, title: '' });
  assert.deepEqual(plain(ctx.modeButton('Character', 'Character', false)), { on: true, dis: false, title: '' });
});

test('the mode bar lays out every mode in one row', () => {
  const seg = source.match(/\.sr-seg \{[^}]*\}/)[0];
  assert.match(seg, /grid-auto-flow: column/);
  assert.doesNotMatch(seg, /grid-template-columns/);
  assert.match(source, /\.sr-seg button\.dis \{/);
});

// ---------------------------------------------------------------------------------------------- Mix

test('Mix roles: one mode per slot, the slot default for a missing or unknown entry', () => {
  const parseRoles = vm.runInNewContext(`(${topLevel('parseRoles')})`);
  // the same cases as tests/test_mix_rules.py (the node reads the text the same way)
  assert.deepEqual(plain(parseRoles('', 4)), ['char', 'style', 'style', 'style']);
  assert.deepEqual(plain(parseRoles(undefined, 2)), ['char', 'style']);
  assert.deepEqual(plain(parseRoles('style,cs,char', 4)), ['style', 'cs', 'char', 'style']);
  assert.deepEqual(plain(parseRoles(' char , style ', 2)), ['char', 'style']);
  assert.deepEqual(plain(parseRoles('image', 3)), ['char', 'style', 'style']);   // a workflow saved before Mix
  assert.deepEqual(plain(parseRoles('style,,pose', 3)), ['style', 'style', 'style']);
});

test('Mix roles follow their pictures when a slot is removed', () => {
  const after = vm.runInNewContext(`(${topLevel('rolesAfterRemove')})`);
  const roles = ['char', 'cs', 'style', 'char', 'style', 'style', 'style', 'style'];
  // four slots shown, slot 2 removed: slots 3 and 4 move up, the freed last slot goes back to its default
  assert.deepEqual(plain(after(roles, 2, 4)), ['char', 'style', 'char', 'style', 'style', 'style', 'style', 'style']);
  // two slots shown: nothing moves, the second slot is cleared
  assert.deepEqual(plain(after(['char', 'cs'], 2, 2)), ['char', 'style']);
  assert.deepEqual(plain(after(['cs', 'char', 'cs'], 3, 3)), ['cs', 'char', 'style']);
});

test('every Mix role has its own colour and wording', () => {
  const roleCopy = vm.runInNewContext(`(${topLevel('roleCopy')})`);
  const modeCopy = vm.runInNewContext(`(${topLevel('modeCopy')})`);
  for (const key of ['cs', 'char', 'style']) {
    const role = roleCopy(key);
    assert.equal(role.key, key);
    assert.equal(role.accent, modeCopy(key).accent);   // a role looks like the mode of the same name
    assert.ok(role.short.length <= 5 && role.title.length > 10);
  }
  assert.equal(roleCopy('cs').tag, 'CHARACTER');
  assert.equal(roleCopy('char').tag, 'CHARACTER');
  assert.equal(roleCopy('style').tag, 'STYLE');
  assert.equal(roleCopy('style').empty, modeCopy('Style').empty1);
  assert.equal(roleCopy('something').key, 'char');
});

test('Mix has its own accent and the prompt line follows the pictures', () => {
  const modeCopy = vm.runInNewContext(`(${topLevel('modeCopy')})`);
  const mix = modeCopy('Mix');
  assert.equal(mix.key, 'mix');
  assert.ok(!['#ff6b35', '#5b9cf5', '#a98bf5'].includes(mix.accent));
  assert.equal(modeCopy('mix').key, 'mix');
  const mixPrompt = vm.runInNewContext(`(${topLevel('mixPrompt')})`);
  const scene = 'Write only the scene';
  assert.equal(mixPrompt(['char', 'style'], [true, true]), scene);
  assert.equal(mixPrompt(['cs', 'style'], [true, false]), scene);                                   // C&S brings its look
  assert.equal(mixPrompt(['char', 'style'], [true, false]), 'Write the scene · add artist tags for the style');
  assert.equal(mixPrompt(['char', 'style'], [false, true]), 'Write the character and the scene');   // style pictures only
  assert.equal(mixPrompt(['char', 'style'], [false, false]), scene);
  assert.equal(mixPrompt(['style', 'char', 'style'], [true, true, false]), scene);
});

test('Mix is dimmed like Style on an adapter without a style branch', () => {
  const ctx = vm.createContext({});
  vm.runInContext(`${topLevel('modeNotice')}\n${topLevel('pickMode')}\n${topLevel('modeButton')}`, ctx);
  assert.equal(ctx.modeNotice('Mix', false), 'This adapter has no Style mode, which Mix needs. Choose snapref_v2s_pre or another style adapter.');
  assert.equal(ctx.modeNotice('Mix', null), '');
  assert.equal(ctx.modeNotice('Mix', true), '');
  assert.equal(ctx.pickMode('Mix', 'Mix', false), 'Mix');                 // a saved Mix value stays
  assert.equal(ctx.pickMode('Character', 'Mix', false), 'Character');     // the dim button does nothing
  assert.equal(ctx.pickMode('Character', 'Mix', null), 'Mix');
  assert.equal(ctx.pickMode('Mix', 'Style', true), 'Style');
  const tip = 'Mix needs an adapter with a style branch (e.g. snapref_v2s_pre)';
  assert.deepEqual(plain(ctx.modeButton('Mix', 'Character', false)), { on: false, dis: true, title: tip });
  assert.deepEqual(plain(ctx.modeButton('Mix', 'Mix', true)), { on: true, dis: false, title: '' });
});

test('the socket node says what is connected and what to write', () => {
  const ctx = vm.createContext({});
  vm.runInContext(`${topLevel('mixPrompt')}\n${topLevel('socketStatus')}`, ctx);
  const s = (c, st, mode = 'Character') => plain(ctx.socketStatus(c, st, mode));
  assert.deepEqual(s(0, 0), { character: 'not connected', style: 'not connected', prompt: 'Connect a character or a style picture' });
  assert.deepEqual(s(1, 1), { character: '1 connected', style: '1 connected', prompt: 'Write only the scene' });
  assert.deepEqual(s(2, 0), { character: '2 connected', style: 'not connected', prompt: 'Write the scene · add artist tags for the style' });
  assert.equal(s(1, 0, 'Character & Style').prompt, 'Write only the scene');
  assert.equal(s(0, 2).prompt, 'Write the character and the scene');
});

test('Mix cards are numbered within their own kind', () => {
  const roleRank = vm.runInNewContext(`(${topLevel('roleRank')})`);
  const roles = ['char', 'style', 'style', 'cs'];
  assert.equal(roleRank(roles, 1), 1);   // CHARACTER
  assert.equal(roleRank(roles, 2), 1);   // STYLE, not "STYLE 2": it is the first style picture
  assert.equal(roleRank(roles, 3), 2);   // STYLE 2
  assert.equal(roleRank(roles, 4), 2);   // CHARACTER 2: C&S and Char are both character pictures
});

test('the role switch and the wider Mix cards are styled', () => {
  assert.match(source, /\.sr-role \{/);
  assert.match(source, /\.sr-role\[hidden\]/);
  assert.match(source, /\.sr-panel\[data-mode="mix"\] \.sr-cards \{/);
});

const duoFns = () => vm.runInNewContext(`${topLevel('modeCopy')}${topLevel('duoSupport')}${topLevel('duoModes')}${topLevel('duoCheck')}`
  + `${topLevel('pickDuo')}${topLevel('duoCopy')}${topLevel('duoPrompt')}${topLevel('duoNotice')}`
  + '({ modeCopy, duoSupport, duoModes, duoCheck, pickDuo, duoCopy, duoPrompt, duoNotice })');

test('Two characters: the adapter table says which files have the branch', () => {
  const { duoSupport, duoModes } = duoFns();
  const info = { adapters: { 'v3.safetensors': { modes: ['cs', 'char', 'duo'], style: false, duo: true },
    'v2a.safetensors': { modes: ['cs', 'char'], style: false, duo: false }, 'old.safetensors': { modes: ['cs'], style: false },
    'bad.safetensors': { error: 'x' } }, two_characters: ['cs'] };
  assert.equal(duoSupport(info, 'v3.safetensors'), true);
  assert.equal(duoSupport(info, 'v2a.safetensors'), false);
  for (const name of ['old.safetensors', 'bad.safetensors', 'missing.safetensors']) assert.equal(duoSupport(info, name), null);
  assert.equal(duoSupport(null, 'v3.safetensors'), null);
  assert.deepEqual([...duoModes(info)], ['cs']);
  assert.deepEqual([...duoModes(null)], ['cs', 'char', 'mix']);   // an older server: every character mode
});

test('Two characters: dimmed in Style, in a mode it is not offered in, and without the branch', () => {
  const { duoCheck, pickDuo } = duoFns();
  const all = ['cs', 'char', 'mix'];
  for (const mode of ['Character & Style', 'Character', 'Mix']) {
    assert.equal(duoCheck(mode, true, true, all).dis, false);
    assert.equal(duoCheck(mode, false, null, all).dis, false);   // unknown adapter: usable, the node reports problems
    assert.equal(duoCheck(mode, true, false, all).dis, true);
    assert.match(duoCheck(mode, true, false, all).title, /no 2-character branch/);
    assert.equal(duoCheck(mode, false, false, all).note, 'this adapter has no 2-character branch');   // the reason, in sight
    assert.equal(duoCheck(mode, false, true, all).note, 'every picture is a different character');
  }
  assert.equal(duoCheck('Style', false, true, all).note, 'not used in Style');
  assert.equal(duoCheck('Character', false, true, ['cs']).note, 'not available in Character');
  assert.equal(duoCheck('Style', true, true, all).dis, true);
  assert.equal(duoCheck('Character', true, true, ['cs']).dis, true);
  assert.match(duoCheck('Character', true, true, ['cs']).title, /not available in Character/);
  assert.equal(duoCheck('Character & Style', true, true, ['cs']).on, true);   // the saved value is shown as it is
  assert.equal(pickDuo(false, false), true);
  assert.equal(pickDuo(true, false), false);
  assert.equal(pickDuo(false, true), false);   // a dimmed check cannot be turned on
  assert.equal(pickDuo(true, true), false);    // but it can be turned off
});

test('Two characters: the cards and the prompt line say what to give', () => {
  const { modeCopy, duoCopy, duoPrompt } = duoFns();
  const cs = duoCopy(modeCopy('Character & Style'), true);
  assert.equal(cs.tag, 'CHARACTER');
  assert.equal(cs.emptyN, 'optional · the other character');
  assert.equal(duoCopy(modeCopy('Character & Style'), false).emptyN, 'optional · same character');
  assert.equal(duoCopy(modeCopy('Style'), true).tag, 'STYLE');   // style pictures stay what they are
  assert.equal(duoPrompt(0, 'Write only the scene'), null);
  assert.match(duoPrompt(1, 'Write only the scene'), /Describe the OTHER character/);
  assert.match(duoPrompt(2, 'Write only the scene'), /^Write only the scene · keep the people tag/);
});

test('Two characters: a warning for what cannot work', () => {
  const { duoNotice } = duoFns();
  const all = ['cs', 'char', 'mix'];
  assert.equal(duoNotice('Character & Style', false, false, all, 5), '');
  assert.equal(duoNotice('Character & Style', true, true, all, 2), '');
  assert.equal(duoNotice('Style', true, false, all, 5), '');
  assert.match(duoNotice('Character & Style', true, false, all, 1), /no 2-character branch/);
  assert.match(duoNotice('Character', true, true, ['cs'], 1), /not available in Character/);
  assert.match(duoNotice('Mix', true, true, all, 3), /one picture per character, two at most/);
});

test('Two characters: the check is a hidden widget drawn in the panel', () => {
  assert.match(source, /"mix_roles", "two_characters"\];/);
  assert.match(source, /\.sr-duo \{/);
  assert.match(source, /\.sr-duo\.dis span \{ color: #ffb454; \}/);   // a dimmed check says why, readably
  assert.match(source, /duoLabel\.textContent = state\.note;/);
  assert.match(source, /foot\.append\(duo, fid\.el, hint, promptLine, warn\);/);
});

test('Two characters: a workflow saved before the check opens with it off', () => {
  const savedDuo = vm.runInNewContext(`(${topLevel('savedDuo')})`);
  assert.equal(savedDuo('image'), false);   // saved by the Mix node: the upload widget's value sits in this place
  assert.equal(savedDuo(''), false);        // saved before Mix
  assert.equal(savedDuo(undefined), false);
  assert.equal(savedDuo(false), false);
  assert.equal(savedDuo(true), true);
  // the node applies it when a workflow is loaded
  assert.match(source, /if \(duoW\) duoW\.value = savedDuo\(duoW\.value\);/);
});

test('GUI perf: no backdrop-filter blur layers and WebP preview thumbnails', () => {
  assert.doesNotMatch(source, /backdrop-filter/);
  assert.equal((source.match(/\.sr-card \{/g) || []).length, 1);
  const ctx = vm.createContext({ api: { apiURL: (u) => `/api${u}` } });
  const viewUrl = vm.runInContext(`(${topLevel('viewUrl')})`, ctx);
  assert.equal(viewUrl('none'), null);
  assert.equal(viewUrl('sub/pic.png'), '/api/view?filename=pic.png&type=input&subfolder=sub&preview=webp;85');
});

test('GUI perf: fetchAdapterInfo caches known adapters and deduplicates concurrent fetches', async () => {
  let fetches = 0;
  let resolveFetch;
  const ctx = vm.createContext({
    adapterInfoCache: null,
    adapterInfoPending: null,
    api: {
      fetchApi: () => {
        fetches++;
        return new Promise((r) => { resolveFetch = r; });
      },
    },
  });
  vm.runInContext(`${topLevel('hasAdapterEntry')}\n${topLevel('fetchAdapterInfo')}`, ctx);
  const p1 = ctx.fetchAdapterInfo('v3.safetensors');
  const p2 = ctx.fetchAdapterInfo('v3.safetensors');
  assert.equal(fetches, 1);   // concurrent callers share one in-flight request
  resolveFetch({ ok: true, json: async () => ({ adapters: { 'v3.safetensors': { style: true, duo: true } } }) });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1, r2);
  // Cached hit for known adapter does not hit server again
  const r3 = await ctx.fetchAdapterInfo('v3.safetensors');
  assert.equal(r3, r1);
  assert.equal(fetches, 1);
  // Unknown adapter triggers a refresh
  const p4 = ctx.fetchAdapterInfo('new_v4.safetensors');
  assert.equal(fetches, 2);
  resolveFetch({ ok: true, json: async () => ({ adapters: { 'v3.safetensors': { style: true }, 'new_v4.safetensors': { style: true } } }) });
  await p4;
});

test('GUI perf: card render reuses <img> when URL is unchanged and slider commits canvas on change', () => {
  assert.match(source, /if \(imgUrl !== url\)/);
  assert.match(source, /imgEl\.decoding = "async"/);
  assert.match(source, /r\.addEventListener\("change", \(\) => \{ onCommit\?\.\(Number\(r\.value\)\); \}\);/);
  assert.doesNotMatch(source, /r\.addEventListener\("input", \(\) => \{ set\(Number\(r\.value\)\); paint\(\); node\.setDirtyCanvas/);
});
