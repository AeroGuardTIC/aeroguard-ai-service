"""AeroGuard DH11-C04: isolated orchestration of the existing C01-C03 engines."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
import zipfile

MODEL = '099f0888865a713681763e62e75f413419fe9544bf77231355d2c5a88e0a3817'
BASE = '0edd38c344d99e26b4d61fae6d09075132e8c4dbd4a7e744cd6e009611e654da'
SPECS = [
    ('C01', 'aeroguard_dh11c01_engine.py', '7250c623bcbd738713a700e852c0ace05ad091344cfd05547489f1e6a03721d5', 'DH11C01_Engine_Report.json', 'ENGINE_EXECUTED'),
    ('C02', 'aeroguard_dh11c02_events.py', '8dad6f5a51764e897c587376c889740e267de0f1501fdd0a33df7f2e9f004a09', 'DH11C02_Event_Engine_Report.json', 'EVENT_ENGINE_EXECUTED'),
    ('C03', 'aeroguard_dh11c03_highlights.py', '29630341ae3a86644a59e8e01fc9185514d22b240fc1039e4eb4df426193cd84', 'DH11C03_Highlight_Engine_Report.json', 'HIGHLIGHT_ENGINE_EXECUTED'),
]

def need(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path, data):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)

def verify(protected):
    for p, digest in protected.items():
        need(p.is_file() and sha(p) == digest, f'Integrity mismatch: {p}')

def validate_stage(report, spec, source_hash):
    code, _, _, _, status = spec
    need(report['stage'] == 'DH11-' + code and report['status'] == status,
         f'{code} report rejected: {report.get("status")}')
    need(report['source_sha256'] == source_hash and report['model_sha256'] == MODEL,
         f'{code} source/model mismatch')
    need(report['baseline_integrity']=='NOT_APPLICABLE' and report['input_integrity']=='PASS',f'{code} integrity mismatch')
    need(report['processing_mode']=='FRESH' and report.get('regression') is None,f'{code} unexpected regression')
    need(report['source_is_baseline']==(source_hash==BASE),f'{code} source identity mismatch')
    need(report['fastapi_modified'] is False, f'{code} changed API')


def run_stage(root, out, scripts, spec, args, source_hash, timeout):
    code, name, digest, report_name, _ = spec
    script = scripts / name
    need(sha(script) == digest, f'{code} source changed')
    before = {p.resolve() for p in root.glob('DH11' + code + '_*') if p.is_dir()}
    cmd = [sys.executable, '-u', '-B', str(script), '--workspace', str(root), *args]
    log = out / (code + '_execution.log')
    announced = []
    print('\nStarting', code, flush=True)
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    with log.open('x', encoding='utf-8') as f:
        proc = subprocess.run(cmd, cwd=str(scripts), env=env, stdout=f,
                              stderr=subprocess.STDOUT, timeout=timeout)
    rc=proc.returncode
    for line in log.read_text(encoding='utf-8',errors='replace').splitlines():
        if line.startswith('Workspace:'):
            announced.append(Path(line.split(':',1)[1].strip()).resolve())
    need(rc == 0, f'{code} exit code {rc}; see {log}')
    need(len(announced) == 1, f'{code} did not announce exactly one workspace')
    run = announced[0]
    need(run.parent == root and run.name.startswith('DH11' + code + '_') and run not in before and run.is_dir(),
         f'{code} did not create a fresh workspace')
    rp = run / report_name
    report = load(rp)
    validate_stage(report, spec, source_hash)
    for filename, digest in report.get('output_hashes', {}).items():
        need(Path(filename).name == filename and sha(run / filename) == digest, f'{code} output hash mismatch: {filename}')
    print(code, 'accepted:', run, flush=True)
    return run, rp, report

def verify_package(folder):
    mp = folder / 'SHA256_Manifest.json'
    manifest = load(mp)
    expected = {r['path']: r for r in manifest}
    need(len(expected) == len(manifest), 'Duplicate manifest paths')
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
    need(actual == set(expected) | {mp.name}, 'Package membership mismatch')
    for rel, r in expected.items():
        p = (folder / rel).resolve()
        need(not Path(rel).is_absolute() and p.is_relative_to(folder) and p.is_file(), 'Unsafe package path')
        need(p.stat().st_size == r['bytes'] and sha(p) == r['sha256'], f'Package mismatch: {rel}')
    zpath = folder.with_suffix('.zip')
    with zipfile.ZipFile(zpath) as z:
        need(len(z.namelist()) == len(actual) and set(z.namelist()) == actual and z.testzip() is None, 'ZIP membership/CRC mismatch')
        need(z.read(mp.name) == mp.read_bytes(), 'ZIP manifest differs')
        for rel, r in expected.items():
            with z.open(rel) as f:
                h = hashlib.sha256(); size = 0
                for b in iter(lambda: f.read(1048576), b''): h.update(b); size += len(b)
            need(size == r['bytes'] and h.hexdigest() == r['sha256'], f'ZIP hash mismatch: {rel}')
    return zpath, len(manifest)

def run(workspace, scripts_dir, video, model, timeout=900):
    root = Path(workspace).resolve(strict=True)
    scripts = Path(scripts_dir).resolve(strict=True)
    source = Path(video).resolve(strict=True)
    model = Path(model).resolve(strict=True)
    config = scripts / 'tracker_config.yaml'
    need(source.is_file() and model.is_file() and config.is_file(),'Input/config must be files')
    need(sha(model)==MODEL,'Frozen Exp10 checkpoint mismatch')
    need(timeout>0,'Stage timeout must be positive')
    source_hash = sha(source)
    protected = {source:source_hash, model:MODEL, config:sha(config)}
    for _, name, digest, _, _ in SPECS: protected[scripts / name] = digest
    protected[Path(__file__).resolve()] = sha(__file__)
    verify(protected)
    out = root / ('DH11C04_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    print('Pipeline workspace:', out, flush=True)
    print('Input:', source, flush=True)
    print('Baseline input:', source_hash == BASE, flush=True)
    report = {'stage':'DH11-C04','status':'FAILED','source_sha256':source_hash,'model_sha256':MODEL,
              'source_is_baseline':source_hash == BASE,'stages':[], 'physical_identity_verified':False,
              'independent_footage_verified':False,'browser_seek_verified':False,'backend_integration_verified':False,
              'gps_verified':False,'production_approved':False}
    try:
        a, ap, ar = run_stage(root,out,scripts,SPECS[0],['--video',str(source),'--model',str(model),'--tracker-config',str(config)],source_hash,timeout)
        protected[ap] = sha(ap)
        for name,digest in ar['output_hashes'].items(): protected[a/name] = digest
        report['stages'].append({'stage':'C01','workspace':str(a),'report_sha256':sha(ap),'status':ar['status']})
        b, bp, br = run_stage(root,out,scripts,SPECS[1],['--engine-dir',str(a)],source_hash,timeout)
        need(br['engine_report_sha256'] == sha(ap), 'C02/C01 provenance mismatch')
        protected[bp] = sha(bp)
        for name,digest in br['output_hashes'].items(): protected[b/name] = digest
        report['stages'].append({'stage':'C02','workspace':str(b),'report_sha256':sha(bp),'status':br['status']})
        c, cp, cr = run_stage(root,out,scripts,SPECS[2],['--engine-dir',str(a),'--event-dir',str(b),'--video',str(source)],source_hash,timeout)
        need(cr['engine_report_sha256']==sha(ap) and cr['event_report_sha256']==sha(bp), 'C03 provenance mismatch')
        report['stages'].append({'stage':'C03','workspace':str(c),'report_sha256':sha(cp),'status':cr['status']})
        p = load(c/'highlight_events.json'); s = p['summary']
        need(ar['frames_processed']==br['frames']==cr['frames_rendered']==p['video']['frame_count'], 'Frame count mismatch')
        for key in ('raw_detections','associated_detections','candidate_track_ids'):
            payload_key = 'candidate_tracking_ids' if key=='candidate_track_ids' else key
            need(ar[key]==br[key]==cr[key]==s[payload_key], 'Count mismatch: '+key)
        need(ar['unassigned_detections']==br['unassigned_preserved']==cr['unassigned_preserved']==s['unassigned_detections'], 'Unassigned count mismatch')
        need(s['raw_detections']==s['associated_detections']+s['unassigned_detections'], 'Raw accounting mismatch')
        need(br['temporal_events']==cr['highlight_events']==s['highlight_events']==len(p['events']), 'Event count mismatch')
        need(cr['evidence_images']==3*len(p['events']), 'Evidence count mismatch')
        need(p['video']['source_sha256']==source_hash and p['model']['sha256']==MODEL, 'Payload provenance mismatch')
        vp = (c/p['video']['path']).resolve()
        need(vp.is_relative_to(c) and sha(vp)==p['video']['sha256'], 'Video hash mismatch')
        need(br['event_accounting']==cr['event_accounting']==cr['image_integrity']=='PASS', 'Stage integrity failure')
        need(ar['new_yolo_inference'] is True and ar['model_modified'] is False and cr['model_modified'] is False, 'Inference/model status mismatch')
        zip_path, count = verify_package(c)
        verify(protected)
        report.update(status='PASS',scope='EXPERIMENTAL_FRESH_INPUT_EXECUTION',processing_mode='FRESH',regression=None,
                      summary=s,frames=p['video']['frame_count'],evidence_images=cr['evidence_images'],
                      max_sync_difference_ms=cr['max_sync_difference_ms'],highlight_package=str(c),highlight_zip=str(zip_path),
                      highlight_zip_sha256=sha(zip_path),package_manifest_files=count,baseline_integrity='NOT_APPLICABLE',input_integrity='PASS',
                      model_modified=False,existing_fastapi_modified=False,duplicate_validation='PENDING',
                      new_yolo_inference=True,visual_evidence_validation='PENDING')
    except BaseException as exc:
        report['error']=str(exc) or type(exc).__name__
        report['status']='FAILED'
        try: verify(protected); report['protected_input_integrity']='PASS'
        except Exception as integrity: report['protected_input_integrity']='FAIL'; report['integrity_error']=str(integrity)
        save(out/'DH11C04_Pipeline_Report.json',report)
        raise
    save(out/'DH11C04_Pipeline_Report.json',report)
    print('\nDH11-C04 FINAL RESULTS',flush=True)
    print(json.dumps(report,indent=2),flush=True)
    print('Report:',out/'DH11C04_Pipeline_Report.json',flush=True)
    print('DH11-C04: PASS',flush=True)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',required=True)
    parser.add_argument('--scripts-dir',default=str(Path(__file__).resolve().parent))
    parser.add_argument('--video',required=True)
    parser.add_argument('--model',required=True)
    parser.add_argument('--stage-timeout',type=int,default=900)
    args=parser.parse_args()
    run(args.workspace,args.scripts_dir,args.video,args.model,args.stage_timeout)
