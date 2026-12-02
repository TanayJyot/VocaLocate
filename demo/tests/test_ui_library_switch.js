// Exercise real library selection, readiness and search coordination with a controlled engine.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../src/vocalocate_demo/ui/app.js'), 'utf8');
const context = vm.createContext({ console, setTimeout, clearTimeout,
  document: { querySelector: () => ({ hidden: false, lastChild: { textContent: "" } }) } });
const withoutBoot = source.replace(/\nboot\(\);\s*$/, '\n');
assert.notEqual(withoutBoot, source, 'app.js must end with boot(); so the test can skip it');
vm.runInContext(withoutBoot, context);
vm.runInContext(`
  globalThis.state = S;
  globalThis.requests = [];
  globalThis.searches = [];
  globalThis.notices = [];
  globalThis.rendered = [];
  render = () => {};
  renderResults = () => rendered.push(S.results.library);
  clearResults = () => { S.results = null; S.resultsQuery = null; S.sel = -1; };
  stopPlayback = () => {};
  showNotice = (msg) => notices.push(msg);
  announce = () => {};
  pollSoon = () => {};
  api = (path, opts) => {
    requests.push({path, body: opts && opts.body});
    if (path === '/api/search') return new Promise((resolve, reject) => searches.push({resolve, reject}));
    if (path === '/api/libraries') return Promise.resolve({name: opts.body.name});
    return Promise.resolve({});
  };
  globalThis.add = addLibrary;
  globalThis.remove = removeLib;
  globalThis.select = selectLibrary;
  globalThis.receive = applyStatus;
  globalThis.start = requestSearch;
`, context);
const s = context.state;
const lib = (name, state = 'ready', root = '/' + name) => ({ name, state, roots: [root], models_ready: state === 'ready' ? ['shared'] : [] });
const status = (libraries) => ({ libraries, models: [{name: 'shared'}], settings: {model: 'shared'}, text_state: 'ready', boot: {state: 'ready'} });
const tick = () => new Promise(resolve => setImmediate(resolve));
const result = (library) => ({library, results: [{name: library + '.wav'}]});
const searchCount = () => context.requests.filter(r => r.path === '/api/search').length;
const latestSearch = () => context.requests.filter(r => r.path === '/api/search').at(-1).body;

async function main() {
  s.status = status([lib('A')]); s.statusKey = JSON.stringify(s.status); s.lib = 'A'; s.model = 'shared';
  const query = {kind: 'audio', b64: 'recording', url: 'blob:recording'};
  s.query = query; s.hint = 'metallic'; s.results = result('A');

  // New folders on Unix and Windows clear old results, preserve inputs, and wait for readiness.
  await context.add('/new/B');
  assert.equal(s.lib, 'B'); assert.equal(s.results, null); assert.equal(s.query, query); assert.equal(s.hint, 'metallic');
  assert.equal(s.waiting, true); assert.match(context.notices.at(-1), /vocal imitation is ready/i);
  context.receive(status([lib('A'), lib('B', 'scanning', '/new/B')]));
  assert.equal(searchCount(), 0);
  context.receive(status([lib('A'), lib('B', 'ready', '/new/B')]));
  assert.equal(searchCount(), 1); assert.equal(latestSearch().library, 'B'); assert.equal(latestSearch().audio, 'recording'); assert.equal(latestSearch().text, 'metallic');
  context.searches.at(-1).resolve(result('B')); await tick();
  assert.equal(s.results.library, 'B');

  // An already indexed library searches immediately with the same inputs.
  context.select('A');
  assert.equal(s.results, null); assert.equal(searchCount(), 2); assert.equal(latestSearch().library, 'A');
  context.searches.at(-1).resolve(result('A')); await tick();
  await context.add('C:\\Audio\\Dogs');
  assert.equal(s.lib, 'Dogs'); assert.equal(s.results, null); assert.equal(s.query, query);
  // A fast index may already be ready in the first status update.
  context.receive(status([lib('A'), lib('B'), lib('Dogs', 'ready', 'C:\\Audio\\Dogs')]));
  assert.equal(latestSearch().library, 'Dogs'); assert.equal(searchCount(), 3);
  context.searches.at(-1).resolve(result('Dogs')); await tick();

  // An old search's 503 must not replace the new library's waiting state or message.
  context.select('A');
  const oldFailure = context.searches.at(-1);
  context.receive(status([lib('A'), lib('B', 'scanning'), lib('Dogs')]));
  context.select('B');
  const waitingNotice = context.notices.at(-1);
  oldFailure.reject({status: 503, message: 'old library warming up'}); await tick();
  assert.equal(s.lib, 'B'); assert.equal(s.results, null); assert.equal(s.waiting, true);
  assert.equal(context.notices.at(-1), waitingNotice);
  context.receive(status([lib('A'), lib('B'), lib('Dogs')]));
  assert.equal(latestSearch().library, 'B');
  context.searches.at(-1).resolve(result('B')); await tick();

  // A late response from A must not flash after choosing an unready B.
  context.select('A');
  const oldSearch = context.searches.at(-1);
  context.receive(status([lib('A'), lib('B', 'scanning'), lib('Dogs')]));
  context.select('B');
  assert.equal(s.waiting, true); assert.equal(s.results, null);
  oldSearch.resolve(result('A')); await tick();
  assert.equal(s.results, null); assert.notEqual(context.rendered.at(-1), 'A');
  context.receive(status([lib('A'), lib('B'), lib('Dogs')]));
  assert.equal(latestSearch().library, 'B');
  context.searches.at(-1).resolve(result('B')); await tick();
  assert.equal(s.results.library, 'B');

  // Rapid A -> B -> A invalidates the first A response even though the name matches again.
  context.select('A'); const firstA = context.searches.at(-1);
  context.select('B'); context.select('A');
  firstA.resolve(result('old-A')); await tick();
  assert.equal(s.results, null); assert.equal(latestSearch().library, 'A');
  context.searches.at(-1).resolve(result('A')); await tick(); assert.equal(s.results.library, 'A');

  // Readiness during an old in-flight search queues a search for the new library.
  context.select('B'); const oldB = context.searches.at(-1);
  context.receive(status([lib('A', 'scanning'), lib('B')]));
  context.select('A'); assert.equal(s.waiting, true);
  context.receive(status([lib('A'), lib('B')])); assert.equal(s.pending, true);
  oldB.resolve(result('old-B')); await tick();
  assert.equal(s.results, null); assert.equal(latestSearch().library, 'A');
  context.searches.at(-1).resolve(result('A')); await tick();
  assert.equal(s.results.library, 'A');

  // Failed indexing reports an error rather than promising a search indefinitely.
  context.receive(status([lib('A'), lib('B', 'scanning')])); context.select('B');
  const failed = {...lib('B', 'error'), message: 'folder not found'};
  context.receive(status([lib('A'), failed]));
  assert.equal(s.waiting, false); assert.match(context.notices.at(-1), /folder not found/);

  // Selecting an already failed library must report the error immediately, even without another poll.
  context.select('A'); context.searches.at(-1).resolve(result('A')); await tick();
  context.select('B');
  assert.equal(s.waiting, false); assert.match(context.notices.at(-1), /folder not found/);

  // Automatic fallback applies the newly reported model setting before starting the search.
  s.model = 'old';
  const fallback = {...lib('Fallback'), models_ready: ['old', 'shared']};
  context.receive({...status([fallback]), models: [{name: 'old'}, {name: 'shared'}]});
  assert.equal(latestSearch().library, 'Fallback'); assert.equal(latestSearch().model, 'shared');
  context.searches.at(-1).resolve(result('Fallback')); await tick();

  // A slow add response must not undo a more recent library choice.
  context.receive(status([lib('Fallback'), lib('A')]));
  vm.runInContext(`
    globalThis.finishAdd = null;
    const normalApi = api;
    api = (path, opts) => path === '/api/libraries'
      ? new Promise(resolve => { finishAdd = resolve; }) : normalApi(path, opts);
  `, context);
  const adding = context.add('/new/Slow');
  context.select('A');
  context.finishAdd({name: 'Slow'}); await adding;
  assert.equal(s.lib, 'A');
  context.searches.at(-1).resolve(result('A')); await tick();

  // Deleting a library invalidates any status response started before the deletion.
  const previousStatusGeneration = s.statusGeneration;
  await context.remove(lib('A'));
  assert.equal(s.statusGeneration, previousStatusGeneration + 1);
}
main().catch(err => { console.error(err); process.exitCode = 1; });
