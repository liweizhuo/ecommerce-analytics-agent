"""Cache regression runs the actual browser functions with a deterministic HTTP transport."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))


def test_dashboard_request_reuse_scope_isolation_and_failed_retry():
    script = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const source = fs.readFileSync('app/studio_web/studio.js', 'utf8').replace(/initializeStudio\(\);\s*$/, '');
let calls = 0, fail = false;
const context = {
  document: {getElementById: () => ({}), addEventListener: () => {}},
  window: {addEventListener: () => {}},
  fetch: async () => { calls++; if(fail) throw Error('offline'); return {ok:true,json:async()=>({value:calls})}; },
  console, Map, WeakMap, Promise
};
vm.createContext(context); vm.runInContext(source, context);
(async () => {
  const scope = {start:'2017-01-01',end:'2017-12-31',state:'全部',category:'全部',min_orders:100};
  const first = context.dashboardPayload('经营总览',scope);
  assert.strictEqual(first,context.dashboardPayload('经营总览',{...scope}));
  await first; assert.equal(calls,1);
  await context.dashboardPayload('经营总览',scope); assert.equal(calls,1);
  await context.dashboardPayload('经营总览',{...scope,state:'SP'}); assert.equal(calls,2);
  await context.dashboardPayload('履约分析',scope); assert.equal(calls,3);
  fail=true; await assert.rejects(context.dashboardPayload('失败',scope));
  fail=false; await context.dashboardPayload('失败',scope); assert.equal(calls,5);
  for(let n=0;n<22;n++) await context.dashboardPayload('module'+n,scope);
  await context.dashboardPayload('经营总览',scope); assert.equal(calls,28);
  assert.equal(vm.runInContext('dashboardCache.size',context),20);
})().catch(e=>{console.error(e);process.exitCode=1});
"""
    result = subprocess.run(["node", "-e", script], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
