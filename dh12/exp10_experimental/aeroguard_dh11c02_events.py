"""DH11-C02: experimental event generation from a verified C01 run; no inference or API changes."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

MODEL = '099f0888865a713681763e62e75f413419fe9544bf77231355d2c5a88e0a3817'
BASELINE = '0edd38c344d99e26b4d61fae6d09075132e8c4dbd4a7e744cd6e009611e654da'
CLASSES = {0:'Artificial Container',1:'Breeding Place',2:'Drain-Inlet',3:'Tire'}
RAW_FIELDS = ['frame_index','class_id','class_name','confidence','xMin','yMin','xMax','yMax']
GAP = 5

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()

def load(p): return Path(p).read_text(encoding='utf-8')
def read_json(p): return json.loads(load(p))
def read_csv(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def write_json(p, obj):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)

def verify(protected):
    for p, digest in protected.items():
        require(p.is_file() and sha(p)==digest, f'Changed or missing: {p}')

def build_events(tracked, fps, gap=GAP, duplicate_links=None, background_ids=None):
    duplicate_links = duplicate_links or {}
    background_ids = background_ids or set()
    groups = defaultdict(list)
    for r in tracked: groups[int(r['track_id'])].append(r)
    events, objects = [], []
    for tid, rows in sorted(groups.items()):
        rows.sort(key=lambda r:int(r['frame_index']))
        frames = [int(r['frame_index']) for r in rows]
        require(len(frames)==len(set(frames)), 'Duplicate tracking ID within frame')
        all_classes = Counter(r['class_name'] for r in rows)
        segments = []
        for r in rows:
            if not segments or int(r['frame_index'])-int(segments[-1][-1]['frame_index'])-1>gap:
                segments.append([])
            segments[-1].append(r)
        candidate = f'OBJ-{tid:03d}'
        objects.append(dict(candidate_id=candidate, track_id=tid, associated_detections=len(rows),
                            event_count=len(segments), observed_classes=dict(all_classes), mixed_class_track=len(all_classes)>1,
                            suspected_duplicate_track_ids=duplicate_links.get(tid,[]),physical_identity_verified=False))
        for n, segment in enumerate(segments,1):
            fr = [int(r['frame_index']) for r in segment]
            scores = [float(r['confidence']) for r in segment]
            classes = Counter(r['class_name'] for r in segment)
            gaps = [b-a-1 for a,b in zip(fr,fr[1:])]
            flags = []
            if len(all_classes)>1: flags.append('MIXED_CLASS_TRACK')
            if tid in duplicate_links: flags.append('POSSIBLE_DUPLICATE_ID')
            if tid in background_ids: flags.append('BACKGROUND_FP_CANDIDATE')
            if len(segment)==1: flags.append('SINGLE_DETECTION_EVENT')
            if any(gaps): flags.append('CONTAINS_DETECTION_GAPS')
            best=max(segment,key=lambda r:float(r['confidence']))
            events.append(dict(event_id=f'EVT-{tid:03d}-{n:03d}',candidate_id=candidate,track_id=tid,
                first_frame=fr[0],last_frame=fr[-1],start_time_seconds=round(fr[0]/fps,6),
                last_detection_seconds=round(fr[-1]/fps,6),end_time_seconds=round((fr[-1]+1)/fps,6),
                duration_seconds=round((fr[-1]-fr[0]+1)/fps,6),detection_count=len(segment),missing_frames=sum(gaps),
                maximum_gap_frames=max(gaps,default=0),observed_classes=dict(classes),
                display_label=next(iter(classes)) if len(classes)==1 else 'Mixed-class candidate',
                maximum_confidence=round(max(scores),6),mean_confidence=round(sum(scores)/len(scores),6),
                representative_frame_candidate=int(best['frame_index']),raw_detection_ids=[int(r['raw_detection_id']) for r in segment],
                review_flags=flags,review_status='PENDING_HUMAN_VALIDATION',confirmed_breeding_site=None,gps=None))
    events.sort(key=lambda e:(e['first_frame'],e['track_id'],e['event_id']))
    return events, objects

EVENT_FIELDS = ['event_id','candidate_id','track_id','first_frame','last_frame','start_time_seconds','last_detection_seconds','end_time_seconds','duration_seconds','detection_count','missing_frames','maximum_gap_frames','observed_classes','display_label','maximum_confidence','mean_confidence','representative_frame_candidate','raw_detection_ids','review_flags','review_status','confirmed_breeding_site','gps']

def run(workspace, engine_dir):
    root=Path(workspace).resolve(strict=True)
    src=Path(engine_dir).resolve(strict=True)
    require(src.is_relative_to(root), 'Engine run must be inside workspace')
    protected={}
    rp=src/'DH11C01_Engine_Report.json'; report=read_json(rp)
    protected[rp]=sha(rp)
    require(report['stage']=='DH11-C01' and report['status']=='ENGINE_EXECUTED' and report['model_sha256']==MODEL and report['baseline_integrity']=='NOT_APPLICABLE' and report['input_integrity']=='PASS' and report['processing_mode']=='FRESH' and report['regression'] is None,'Unaccepted C01 run')
    names={'raw_detections.csv','tracked_detections.csv','unassigned_detections.csv','frame_timestamps.csv','source_pts.log','tracker_config.yaml'}
    require(set(report['output_hashes'])==names,'Unexpected C01 output manifest')
    for name,digest in report['output_hashes'].items(): protected[src/name]=digest
    verify(protected)
    fps=float(report['fps']); n=int(report['frames_processed']); w=int(report['width']); h=int(report['height'])
    require(math.isfinite(fps) and fps>0 and min(n,w,h)>0,'Invalid video metadata')
    pts=read_csv(src/'frame_timestamps.csv')
    require([int(r['frame_index']) for r in pts]==list(range(n)), 'Invalid PTS indexing')
    times=[float(r['pts_seconds']) for r in pts]
    require(all(math.isfinite(t) and abs(t-i/fps)<=.001 for i,t in enumerate(times)) and all(b>a for a,b in zip(times,times[1:])), 'Non-CFR or invalid PTS')
    raw=read_csv(src/'raw_detections.csv'); tracked=read_csv(src/'tracked_detections.csv'); unassigned=read_csv(src/'unassigned_detections.csv')
    require((len(raw),len(tracked),len(unassigned))==(report['raw_detections'],report['associated_detections'],report['unassigned_detections']),'Count mismatch')
    for r in raw:
        frame=int(r['frame_index']); cid=int(r['class_id']); score=float(r['confidence']); x1,y1,x2,y2=[float(r[k]) for k in RAW_FIELDS[4:]]
        require(0<=frame<n and CLASSES.get(cid)==r['class_name'] and .249999<=score<=1 and 0<=x1<x2<=w and 0<=y1<y2<=h,'Invalid raw detection')
    ids=[]
    for rows, associated in ((tracked,True),(unassigned,False)):
        for r in rows:
            i=int(r['raw_detection_id']); ids.append(i)
            require(0<=i<len(raw) and all(r[k]==raw[i][k] for k in RAW_FIELDS),'Raw mapping mismatch')
            require(abs(float(r['timestamp_seconds'])-int(r['frame_index'])/fps)<=.000001,'Timestamp mismatch')
            require((bool(r['track_id'])==associated) and (not associated or int(r['track_id'])>0),'Invalid track ID')
            require(r['tracking_status']==('ASSOCIATED_EXPERIMENTAL' if associated else 'NO_CONFIRMED_TRACK'),'Unexpected tracking status')
    require(sorted(ids)==list(range(len(raw))),'Raw accounting mismatch')
    # Fresh mode never inherits baseline-only human review flags.
    is_baseline=report['source_sha256']==BASELINE
    require(bool(report['source_is_baseline'])==is_baseline,'Source identity inconsistency')
    duplicate_links={}; background=set()
    events,objects=build_events(tracked,fps,GAP,duplicate_links,background)
    require(len(objects)==report['candidate_track_ids'],'Track count mismatch')
    require(sum(o['mixed_class_track'] for o in objects)==report['mixed_class_tracks'],'Mixed-class count mismatch')
    require(sorted(i for e in events for i in e['raw_detection_ids'])==sorted(int(r['raw_detection_id']) for r in tracked),'Event accounting mismatch')
    require(len({e['event_id'] for e in events})==len(events),'Duplicate event IDs')
    for e in events:
        require(0<=e['first_frame']<=e['last_frame']<n and e['maximum_gap_frames']<=GAP and e['start_time_seconds']<e['end_time_seconds']<=n/fps+.000001,'Event bounds mismatch')
    regression=None
    out=root/('DH11C02_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); out.mkdir(exist_ok=False)
    package=dict(project='AeroGuard Phase 2',stage='DH11-C02',model_name='aeroguard-exp10',model_version='exp10-dh12-experimental',status='EXPERIMENTAL',fps=fps,frame_count=n,video_duration_seconds=round(n/fps,6),maximum_gap_frames=GAP,timestamp_method='zero-based frame index / verified constant FPS',end_time_convention='exclusive end of last observed frame',raw_detections=len(raw),associated_detections=len(tracked),unassigned_detections=len(unassigned),candidate_track_count=len(objects),confirmed_unique_objects=None,event_count=len(events),source_sha256=report['source_sha256'],events=events)
    write_json(out/'temporal_events.json',package); write_json(out/'candidate_objects.json',objects); write_json(out/'unassigned_review_queue.json',unassigned)
    with (out/'temporal_events.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=EVENT_FIELDS);writer.writeheader()
        for e in events: writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in e.items()})
    verify(protected)
    result=dict(stage='DH11-C02',status='REVIEW_REQUIRED' if regression and regression['status']!='PASS' else 'EVENT_ENGINE_EXECUTED',source_sha256=report['source_sha256'],model_sha256=MODEL,engine_report_sha256=sha(rp),frames=n,fps=fps,raw_detections=len(raw),associated_detections=len(tracked),unassigned_preserved=len(unassigned),candidate_track_ids=len(objects),temporal_events=len(events),review_flag_counts=dict(Counter(f for e in events for f in e['review_flags'])),gap_frames=GAP,gap_seconds=GAP/fps,baseline_review_flags_reused=False,processing_mode="FRESH",source_is_baseline=is_baseline,regression=regression,event_accounting='PASS',baseline_integrity='NOT_APPLICABLE',input_integrity='PASS',physical_identity_verified=False,cross_track_merging=False,new_yolo_inference=False,fastapi_modified=False,output_hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()})
    write_json(out/'DH11C02_Event_Engine_Report.json',result)
    print('Workspace:',out);print(json.dumps(result,indent=2));print('DH11-C02:',result['status'])
    return result

def self_test():
    def r(i,f,t=1,c='Artificial Container',score=.5): return dict(raw_detection_id=i,frame_index=f,track_id=t,class_name=c,confidence=score)
    assert build_events([],60)==([],[])
    e,o=build_events([r(0,0),r(1,6),r(2,13)],60); assert [x['detection_count'] for x in e]==[2,1] and e[0]['missing_frames']==5
    e,o=build_events([r(0,0),r(1,1,c='Breeding Place'),r(2,1,t=2)],30);assert len(e)==2 and 'MIXED_CLASS_TRACK' in e[0]['review_flags'] and not o[1]['mixed_class_track']
    try: build_events([r(0,0),r(1,0)],60)
    except ValueError: pass
    else: raise AssertionError('Duplicate track/frame not rejected')
    print('Synthetic event tests: 4/4 PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace');p.add_argument('--engine-dir');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test: self_test()
    else:
        if not a.workspace or not a.engine_dir: p.error('--workspace and --engine-dir required')
        result=run(a.workspace,a.engine_dir)
        if result['status']=='REVIEW_REQUIRED': raise SystemExit(2)
