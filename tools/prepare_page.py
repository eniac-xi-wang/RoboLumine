"""Recompute the published comparisons from per-episode counts. No GPU needed."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'docs'
POLICIES = ('robolumine', 'openvla')
GROUPS = {'native':1500, 'yaw_m30':1500, 'yaw_p30':1500, 'recovery':100,
          'gain':300, 'combined':300, 'timed':300}
CLIPS = ('milk', 'bowl', 'drawer', 'bottle', 'stove', 'basket')


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def counts(rows, drops=False):
    out = []
    for model in POLICIES:
        valid = [r for r in rows if not drops or r[model+'_drop']=='True']
        out.append([sum(int(r[model]) for r in valid), len(valid)])
    return out


def collect():
    with (ROOT/'data/paired.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert Counter(r['group'] for r in rows) == GROUPS
    lookup = {(x['group'],x['task'],int(x['initial'])):x for x in rows}
    assert len(lookup)==len(rows)==5500
    summary = read('data/results.json')
    stats = {}
    def add(key, group, original, drops=False):
        pair = counts(group,drops)
        for val, name in zip(pair,('toolarm','openvla')):
            check = original[name]['after_drop'] if drops else original[name]
            assert val==[check['success'],check['n']], (key,val,check)
        stats[key] = pair
    for key in GROUPS:
        group = [r for r in rows if r['group']==key]
        add(key,group,summary[key]['overall'])
        for suite in ('libero_spatial','libero_object','libero_goal'):
            subset = [r for r in group if r['suite']==suite]
            if subset:
                add(key+'_'+suite[7:],subset,summary[key][suite])
    add('yaw',[r for r in rows if r['group'].startswith('yaw_')],summary['both_yaws'])
    add('drop',[r for r in rows if r['group']=='recovery'],summary['recovery']['recovery'],True)
    add('unseen',[r for r in rows if r['group']=='native' and not r['exact_overlap']],
        summary['native']['no_exact_state_match'])
    clips=[]
    for name in CLIPS:
        c=read('media/'+name+'.json')
        row=lookup[c['group'],c['task'],c['initial']]
        assert c['id']==name and c['success'] and row['robolumine']=='1'
        assert c['steps']==int(row['robolumine_steps']) and c['fps']==20
        assert row['robolumine_drop']==str(c['valid_drop'])
        assert c['trace'][0]['start']==0 and c['trace'][-1]['end']==c['steps']
        assert all(x['end']==y['start'] for x,y in zip(c['trace'],c['trace'][1:]))
        assert all(len(t['cmd'])==7 and t['end']-t['start'] in range(1,5) for t in c['trace'])
        assert (ROOT/'media'/(name+'.mp4')).read_bytes()[4:8]==b'ftyp'
        assert (ROOT/'media'/(name+'.jpg')).is_file()
        # Keyframes and translations attach to actual planning ticks. Chapter
        # names are navigation labels, kept separate from the model's words.
        trace = c['trace']
        starts = [t['start'] for t in trace]
        assert starts == list(range(0, c['steps'], 4))
        assert trace[0]['think']
        assert all(len(t['action']) == 7 and abs(t['action'][6]) <= 1
                   and all(abs(axis) <= 4 for axis in t['action'][:6]) for t in trace)
        chapters = [row[0] for row in c['chapters']]
        assert chapters[0] == 0 and sorted(set(chapters)) == chapters
        assert set(chapters) <= set(starts)
        for tick in trace:
            assert tick['think'] == bool(tick.get('plan')) == bool(tick.get('plan_zh'))
            if tick['think']:
                assert not tick['forced']
                assert (ROOT/'frames'/f"{name}-{tick['start']}.jpg").read_bytes()[:2] == b'\xff\xd8'
        meta = ('id','steps','task','language','initial','trigger','group','fps','yaw','drop_cm','chapters')
        clips.append({k:c[k] for k in meta} | {
            'plans': [t['start'] for t in trace if t['think']],
            'reasoning': [[t['plan'], t['plan_zh']] for t in trace if t['think']],
            'actions': [t['action'] for t in trace],
            'overrides': [t['start'] for t in trace if t['forced']],
        })
    return stats,clips


def figure(stats,title,subtitle,items):
    h=155+len(items)*82
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {h}" width="900" height="{h}" role="img">',
           f'<title>{title}</title><desc>{subtitle}</desc>',
           '<rect width="100%" height="100%" fill="#fff"/>',
           '<g font-family="Arial,sans-serif" fill="#17191c">',
           f'<text x="32" y="46" font-weight="700" font-size="26">{title}</text>',
           f'<text x="32" y="76" font-size="15">{subtitle}</text>']
    colors=['#ef501b','#899098']
    for j,n in enumerate(('RoboLumine','OpenVLA')):
        x=567+154*j
        parts.append(f'<rect x="{x}" y="33" fill="{colors[j]}" width="14" height="14"/><text x="{x+22}" y="46" font-size="16">{n}</text>')
    for i,(key,name) in enumerate(items):
        y=107+i*82
        parts.append(f'<text x="32" y="{y+29}" font-weight="600" font-size="17">{name}</text>')
        for j,(a,n) in enumerate(stats[key]):
            width=460*a/n
            top=y+j*25
            parts.append(f'<rect x="217" y="{top}" width="460" height="17" rx="3" fill="#efefed"/>')
            parts.append(f'<rect x="217" y="{top}" width="{width:.2f}" height="17" rx="3" fill="{colors[j]}"/>')
            parts.append(f'<text x="770" y="{top+14}" text-anchor="end" font-size="17" font-weight="600">{a/n:.2%}</text>')
            parts.append(f'<text x="876" y="{top+14}" text-anchor="end" font-size="14" fill="#505259">{a}/{n}</text>')
    parts.append(f'<text x="32" y="{h-25}" font-size="14" fill="#505259">LIBERO simulation  /  Task success  /  0–100%  /  One seed  /  Counts at right</text></g></svg>')
    return '\n'.join(parts)+'\n'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    opt=p.parse_args()
    stats,clips=collect()
    payload={'stats':stats,'clips':clips}
    files={'results.js':'window.EXPERIMENT = '+json.dumps(payload,ensure_ascii=False,indent=2)+';\n'}
    figures={
        'overview':('Camera shift and recovery','Recovery counts only objects that fell at least 4 cm.',
                    [('native','Original view'),('yaw_m30','Yaw −30°'),('yaw_p30','Yaw +30°'),('yaw','Both yaw angles'),('drop','After a drop')]),
        'suites':('Original camera pose','Ten tasks per suite, with 50 initial states per task.',
                  [('native_spatial','Spatial'),('native_object','Object'),('native_goal','Goal'),('native','All suites')]),
        'stress':('Additional interventions','Delay uses measured latency in simulation. The release row includes all 100 trials.',
                  [('gain','Action gain'),('combined','Gain + yaw 30°'),('recovery','Release protocol'),('timed','Latency replay')])}
    for name,args in figures.items():
        files['figures/'+name+'.svg']=figure(stats,*args)
    for name,data in files.items():
        dest=ROOT/name
        if opt.check:
            assert dest.read_text()==data, f'Out of date: {dest}'
        else:
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(data,encoding='utf-8')
    print(len(clips), 'replays,', sum(len(c['plans']) for c in clips), 'plans,',
          sum(len(c['actions']) for c in clips), 'control ticks, 5,500 pairs and 3 figures verified.')


if __name__=='__main__':
    main()
