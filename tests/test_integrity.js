const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const test = require('node:test');

const context = vm.createContext({});
vm.runInContext(fs.readFileSync('integrity.js', 'utf8'), context);
test('comparison ignores current and future entries, nulls and unchanged values', () => {
  const before = {updated_at:'2026-12-24', spark:{}, drivers:{flows:10,return:40,yields:8,extension:99,drawdown:30,correlation:null}};
  const now = {updated_at:'2026-12-28', drivers:{flows:10,return:44,yields:0,extension:70,drawdown:29,correlation:80}};
  const result = context.goldComparison([before, {...before,updated_at:now.updated_at}, {...before,updated_at:'2026-12-29'}],now);
  assert.equal(result.previous, before);
  assert.deepEqual(Array.from(result.movers, m => m.delta), [-29,-8,4]);
  assert.equal(context.goldComparison([], now).comparable, 0);
});
test('published assets match the root', () => {
  for (const path of ['integrity.js','gold.js','index.html','silver/index.html','silver/silver.js','silver/silver.css'])
    assert.equal(fs.readFileSync(path,'utf8'),fs.readFileSync('public/'+path,'utf8'));
});

test('Gold renders real data with and without the published archive', async () => {
  for (const offline of [false,true]) {
    const elements = {};
    function element() {
      return {classList:{add(){},remove(){}}, addEventListener(){}, setAttribute(){},
        replaceChildren(){}, append(){}, value:'balanced'};
    }
    const document = {
      getElementById(id) {return elements[id] ??= element();},
      querySelectorAll:() => [], createElement:element
    };
    const sandbox = vm.createContext({document, fetch:async path => {
      if (offline && path.includes('history/')) throw Error('offline');
      return {json:async () => JSON.parse(fs.readFileSync(path, 'utf8'))};
    }});
    vm.runInContext(fs.readFileSync('integrity.js','utf8'),sandbox);
    await vm.runInContext(fs.readFileSync('gold.js','utf8'),sandbox);
    assert.equal(elements.status.textContent,require('../data.json').regime.state, elements.horizonRows?.innerHTML);
    assert.match(elements.dailyStrip.innerHTML, offline ? /Comparison unavailable/ : /Regime vs \d{4}/);
  }
});
