import assert from 'node:assert/strict';
import { test } from 'node:test';
import { displayCoverage, formatLabelCoverage, labelCoverage, recentProjectActivity, selectProjects, summarizeProjects,
    totalProjectCoverage, projectPaths } from '../apps/desktop/src/lib/projects.ts';

test('keeps empty, zero, complete, partial and invalid coverage distinct', () => {
    assert.deepEqual(labelCoverage(0, 0), {status:'empty', percentage:null, pending:0, inconsistent:false});
    assert.equal(labelCoverage(13, 0).status, 'not-started');
    assert.equal(labelCoverage(13, 13).status, 'complete');
    for (const pair of [[4, 5], [-2, 0], [4, 2.3], [null, 0], [4, undefined], ['4', 4]]) {
        assert.equal(labelCoverage(...pair).status, 'unavailable');
    }
    assert.equal(labelCoverage(4, 5).inconsistent, true);
    assert.equal(labelCoverage(undefined, 3).inconsistent, false);
    const near = labelCoverage(10_000, 9_999);
    assert.equal(near.status, 'in-progress');
    assert.equal(near.pending, 1);
    assert.equal(displayCoverage(near), 99.9);
    assert.notEqual(formatLabelCoverage(near), formatLabelCoverage(labelCoverage(8, 8)));
    assert.equal(labelCoverage(1803, 580).pending, 1223);
});

const rows = [
    { id:'c', name:'Item 10', description:'Recipientes', analysis_type:'detection', images_total:100, labeled_images:80 },
    { id:'a', name:'Item 2', description:'Rotulação São Paulo', analysis_type:'detection', images_total:80, labeled_images:20,
        created_at:'2025-03-01', updated_at:'2025-06-01', last_run_at:'2025-04-02' },
    { id:'b', name:'Item 2', analysis_type:'classification', images_total:20, labeled_images:20, updated_at:'2025-05-01' },
    { id:'d', name:'Legacy', analysis_type:'pose', images_total:4, labeled_images:10 },
];
const defaults = {query:'',type:'all',status:'all',sort:'updated',direction:'desc'};
const select = changes => selectProjects(rows,{...defaults,...changes}).map(row=>row.id);

test('combines accent-folded name/description search with real type and label status', () => {
    assert.deepEqual(select({query:' sao PAULO ', type:'detection', status:'in-progress'}), ['a']);
    assert.deepEqual(select({query:'item 2', type:'classification', status:'complete'}), ['b']);
    assert.deepEqual(select({query:'item 2', status:'empty'}), []);
    assert.deepEqual(select({type:'unknown', status:'unavailable'}), ['d']);
    assert.deepEqual(summarizeProjects(rows),{total:4,types:{detection:2,classification:1,unknown:1}});
});

test('sorts known values in either direction before absent values and keeps a stable tie', () => {
    assert.deepEqual(select({sort:'name', direction:'asc'}), ['a','b','c','d']);
    assert.deepEqual(select({sort:'pending', direction:'asc'}), ['b','c','a','d']);
    assert.deepEqual(select({sort:'coverage', direction:'desc'}), ['b','c','a','d']);
    assert.deepEqual(select({sort:'updated', direction:'asc'}), ['b','a','c','d']);
    assert.deepEqual(select({sort:'images', direction:'desc'}), ['c','a','b','d']);
});

test('uses weighted global coverage and rejects inconsistent individual counts', () => {
    const aggregate = totalProjectCoverage(rows.slice(0,3));
    assert.equal(aggregate.percentage, 60);
    assert.equal(aggregate.pending, 80);
    assert.equal(totalProjectCoverage(rows).percentage, null);
});

test('activity uses explicit creation dates and project actions encode their ID', () => {
    assert.deepEqual(recentProjectActivity(rows).map(item=>[item.project.id,item.type]), [['a','run'], ['a','created']]);
    assert.deepEqual(projectPaths('ano é'), {dataset:'/projects/ano%20%C3%A9/dataset',
        train:'/projects/ano%20%C3%A9/train/setup',results:'/projects/ano%20%C3%A9/models'});
});
