"""Experimental Exp10 reusable detection/tracking engine. No existing API changes."""
import argparse
import csv
import hashlib
import inspect
import json
import math
import re
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

EXPECTED_MODEL = '099f0888865a713681763e62e75f413419fe9544bf77231355d2c5a88e0a3817'
CLASSES = {0: 'Artificial Container', 1: 'Breeding Place', 2: 'Drain-Inlet', 3: 'Tire'}
RAW_FIELDS = ['frame_index', 'class_id', 'class_name', 'confidence', 'xMin', 'yMin', 'xMax', 'yMax']
TRACK_FIELDS = ['raw_detection_id', *RAW_FIELDS, 'timestamp_seconds', 'track_id', 'tracked_xMin', 'tracked_yMin', 'tracked_xMax', 'tracked_yMax', 'tracking_status']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows, fields):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def verify(protected):
    for p, digest in protected.items():
        if not p.is_file() or sha256(p) != digest:
            raise RuntimeError(f'Protected file changed or missing: {p}')


def extract_pts(video, fps, log):
    import imageio_ffmpeg
    # Full decode, presentation order. Restrict this prototype to zero-offset CFR.
    p = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-hide_banner',
                        '-loglevel', 'info', '-i', str(video), '-map', '0:v:0',
                        '-vf', 'showinfo', '-an', '-f', 'null', '-'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300)
    log.write_text(p.stderr, encoding='utf-8')
    if p.returncode:
        raise RuntimeError('FFmpeg decode failed; inspect source_pts.log')
    matches = re.findall(r'\bn:\s*(\d+)\s+pts:\s*-?\d+\s+pts_time:\s*([^\s]+)', p.stderr)
    pts = [float(t) for _, t in matches]
    if not pts or [int(n) for n, _ in matches] != list(range(len(pts))):
        raise RuntimeError('Invalid PTS sequence')
    if not all(math.isfinite(t) for t in pts) or not all(b > a for a,b in zip(pts,pts[1:])):
        raise RuntimeError('Non-monotonic timestamps')
    if abs(pts[0]) > .001 or max(abs(t-i/fps) for i,t in enumerate(pts)) > .001:
        raise RuntimeError('Nonzero-offset or non-CFR source: unsupported in C01; preserve source unchanged')
    return pts


def associate(rows, tracks, frame, fps):
    """Map tracker output to unchanged raw rows, preserving unassigned rows."""
    import numpy as np
    tracks = np.asarray(tracks)
    assigned = {}
    used_tracks = set()
    if tracks.size:
        if tracks.ndim != 2 or tracks.shape[1] != 8 or not np.isfinite(tracks).all():
            raise RuntimeError(f'Unexpected tracker output shape: {tracks.shape}')
        for t in tracks:
            i, tid = int(t[7]), int(t[4])
            if i != t[7] or tid != t[4] or tid <= 0 or not 0 <= i < len(rows) or i in assigned or tid in used_tracks:
                raise RuntimeError('Invalid/duplicate tracker mapping')
            row = rows[i]
            if t[6] != row['class_id'] or not np.isclose(t[5], row['confidence'], atol=1e-6, rtol=0):
                raise RuntimeError('Tracker class/confidence mapping mismatch')
            assigned[i] = t
            used_tracks.add(tid)
    result = []
    for i, row in enumerate(rows):
        record = dict(row, timestamp_seconds=round(frame/fps, 6))
        t = assigned.get(i)
        if t is None:
            record['tracking_status'] = 'NO_CONFIRMED_TRACK'
        else:
            record.update(track_id=int(t[4]), tracked_xMin=float(t[0]), tracked_yMin=float(t[1]),
                          tracked_xMax=float(t[2]), tracked_yMax=float(t[3]), tracking_status='ASSOCIATED_EXPERIMENTAL')
        result.append(record)
    return result


def run(workspace, source, model, tracker_config):
    import cv2
    import numpy as np
    import yaml
    import ultralytics
    import torch
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    root = Path(workspace).resolve(strict=True)
    model_path = Path(model).resolve(strict=True)
    video = Path(source).resolve(strict=True)
    config_path = Path(tracker_config).resolve(strict=True)
    if not model_path.is_file() or sha256(model_path) != EXPECTED_MODEL:
        raise RuntimeError('Frozen Exp10 checkpoint mismatch')
    if not video.is_file():
        raise RuntimeError('Input must be a video file')
    source_hash = sha256(video)
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    expected_config = {'tracker_type':'bytetrack','track_high_thresh':.25,'track_low_thresh':.1,
                       'new_track_thresh':.25,'track_buffer':30,'match_thresh':.8,'fuse_score':True}
    if config != expected_config:
        raise RuntimeError('Tracker config differs from recorded settings')
    protected = {model_path: EXPECTED_MODEL, video: source_hash, config_path: sha256(config_path)}
    verify(protected)
    assert ultralytics.__version__ == '8.4.183', 'Ultralytics differs from recorded environment'
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open source video')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0 or min(width,height) <= 0:
        raise RuntimeError('Invalid video metadata')
    out = root / ('DH11C01_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    print('Workspace:', out, flush=True)
    try:
        pts = extract_pts(video, fps, out/'source_pts.log')
        print('PTS verified:', len(pts), 'frames; FPS:', fps, flush=True)
        model = YOLO(str(model_path))
        assert dict(model.names) == CLASSES
        args = SimpleNamespace(**config)
        kwargs = {'args': args}
        if 'frame_rate' in inspect.signature(BYTETracker).parameters:
            kwargs['frame_rate'] = fps
        tracker = BYTETracker(**kwargs)
        raw, tracking = [], []
        count = 0
        stream = model.predict(source=str(video), stream=True, save=False, save_frames=False,
                               imgsz=512, conf=.25, iou=.70, max_det=300, vid_stride=1,
                               device='cpu', verbose=False)
        try:
            for frame, result in enumerate(stream):
                if frame >= len(pts) or tuple(result.orig_shape) != (height,width):
                    raise RuntimeError('Frame count/dimensions differ from source metadata')
                data = result.boxes.data.detach().cpu().numpy().astype(np.float32, copy=False)
                if data.ndim != 2 or data.shape[1] != 6 or len(data)>300 or not np.isfinite(data).all():
                    raise RuntimeError('Invalid detector boxes')
                rows = []
                for x1,y1,x2,y2,conf,cls in data:
                    cid=int(cls)
                    if cls!=cid or cid not in CLASSES or not .249999 <= conf <= 1 or not 0<=x1<x2<=width or not 0<=y1<y2<=height:
                        raise RuntimeError('Invalid raw detection')
                    row=dict(frame_index=frame,class_id=cid,class_name=CLASSES[cid],confidence=float(conf),
                             xMin=float(x1),yMin=float(y1),xMax=float(x2),yMax=float(y2))
                    rows.append(dict(raw_detection_id=len(raw),**row))
                    raw.append(row)
                tracks = tracker.update(Boxes(data, orig_shape=(height,width)))
                tracking.extend(associate(rows, tracks, frame, fps))
                count += 1
                if count % 50 == 0: print('Processed:', count, '/', len(pts), flush=True)
        finally:
            stream.close()
        if count != len(pts) or tracker.frame_id != count:
            raise RuntimeError('Detector/tracker frame accounting mismatch')
        assert sorted(r['raw_detection_id'] for r in tracking) == list(range(len(raw)))
        associated = [r for r in tracking if 'track_id' in r]
        unassigned = [r for r in tracking if 'track_id' not in r]
        write_csv(out/'raw_detections.csv', raw, RAW_FIELDS)
        write_csv(out/'tracked_detections.csv', associated, TRACK_FIELDS)
        write_csv(out/'unassigned_detections.csv', unassigned, TRACK_FIELDS)
        write_csv(out/'frame_timestamps.csv', [{'frame_index':i,'pts_seconds':t} for i,t in enumerate(pts)], ['frame_index','pts_seconds'])
        (out/'tracker_config.yaml').write_bytes(config_path.read_bytes())
        regression = None
        verify(protected)
        classes_by_track = {}
        for r in associated: classes_by_track.setdefault(r['track_id'],set()).add(r['class_name'])
        report = {'stage':'DH11-C01','status':'REVIEW_REQUIRED' if regression and regression['status']!='PASS' else 'ENGINE_EXECUTED',
                  'source_sha256':source_hash,'model_sha256':EXPECTED_MODEL,'source_is_baseline':source_hash == '0edd38c344d99e26b4d61fae6d09075132e8c4dbd4a7e744cd6e009611e654da','processing_mode':'FRESH',
                  'independent_footage_verified':False,'fps':fps,'width':width,'height':height,'frames_processed':count,
                  'raw_detections':len(raw),'associated_detections':len(associated),'unassigned_detections':len(unassigned),
                  'candidate_track_ids':len(classes_by_track),'mixed_class_tracks':sum(len(v)>1 for v in classes_by_track.values()),
                  'class_counts':dict(Counter(r['class_name'] for r in raw)),'regression':regression,
                  'ultralytics':ultralytics.__version__,'torch':torch.__version__,'confidence':.25,'nms_iou':.70,'imgsz':512,
                  'effective_lost_track_buffer':getattr(tracker,'max_frames_lost',getattr(tracker,'max_time_lost',None)),
                  'baseline_integrity':'NOT_APPLICABLE','input_integrity':'PASS','physical_identity_verified':False,'fastapi_modified':False,
                  'model_modified':False,'retraining_performed':False,'new_yolo_inference':True,
                  'output_hashes':{p.name:sha256(p) for p in out.iterdir() if p.is_file()}}
        write_json(out/'DH11C01_Engine_Report.json',report)
        print(json.dumps(report,indent=2),flush=True)
        print('DH11-C01:',report['status'],flush=True)
    except Exception as exc:
        verify(protected)
        write_json(out/'DH11C01_Failure.json',{'status':'FAILED','error':str(exc),'baseline_integrity':'NOT_APPLICABLE','input_integrity':'PASS'})
        raise


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',required=True)
    p.add_argument('--video',required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--tracker-config',required=True)
    args=p.parse_args()
    run(args.workspace,args.video,args.model,args.tracker_config)
