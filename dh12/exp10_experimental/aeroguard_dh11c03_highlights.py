"""DH11-C03: experimental evidence/highlight generation from verified C01/C02 runs."""
import argparse,csv,hashlib,json,math,re,shutil,subprocess,zipfile
from pathlib import Path
from datetime import datetime
from collections import defaultdict,Counter

MODEL='099f0888865a713681763e62e75f413419fe9544bf77231355d2c5a88e0a3817'
BASELINE='0edd38c344d99e26b4d61fae6d09075132e8c4dbd4a7e744cd6e009611e654da'
FIELDS=['frame_index','class_id','class_name','confidence','xMin','yMin','xMax','yMax']
CLASSES={0:'Artificial Container',1:'Breeding Place',2:'Drain-Inlet',3:'Tire'}
IMAGE_KEYS=['original_image','annotated_image','cropped_image']

def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def js(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):
    with Path(p).open('x',encoding='utf-8') as f: json.dump(x,f,indent=2,allow_nan=False)
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def csvsave(p,data,fields):
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
def verify(protected):
    for p,h in protected.items(): need(p.is_file() and sha(p)==h,f'Changed/missing: {p}')
def cropbox(row,w,h):
    x,y,X,Y=[float(row[k]) for k in FIELDS[4:]]
    need(all(math.isfinite(v) for v in (x,y,X,Y)) and 0<=x<X<=w and 0<=y<Y<=h,'Invalid box')
    return [math.floor(x),math.floor(y),math.ceil(X),math.ceil(Y)]
def category(e):
    f=e['review_flags']
    return 'BACKGROUND_REVIEW' if 'BACKGROUND_FP_CANDIDATE' in f else 'CLASS_OR_DUPLICATE_REVIEW' if any(k in f for k in ('MIXED_CLASS_TRACK','POSSIBLE_DUPLICATE_ID')) else 'GENERAL_REVIEW'
def pts_check(video,fps,n,log):
    import imageio_ffmpeg
    p=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','info','-i',str(video),'-map','0:v:0','-vf','showinfo','-an','-f','null','-'],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=600)
    log.write_text(p.stderr,encoding='utf-8')
    need(p.returncode==0,'Output decode failed')
    hits=re.findall(r'\bn:\s*(\d+)\s+pts:\s*-?\d+\s+pts_time:\s*([^\s]+)',p.stderr)
    need([int(i) for i,t in hits]==list(range(n)),'Output PTS frame count mismatch')
    times=[float(t) for i,t in hits]
    need(all(math.isfinite(t) for t in times) and all(b>a for a,b in zip(times,times[1:])),'Invalid output PTS')
    need(max(abs(t-i/fps) for i,t in enumerate(times))<=.001,'Output not aligned to CFR grid')
    return times

def generate(video,out,raw,tracked,unassigned,events,fps,n,w,h,source_pts):
    import cv2,imageio_ffmpeg,numpy as np
    need(w%2==0 and h%2==0,'Odd dimensions unsupported by H264/yuv420p prototype')
    need(len(source_pts)==n and all(math.isfinite(t) and abs(t-i/fps)<=.001 for i,t in enumerate(source_pts)),'Invalid source PTS')
    byid={int(r['raw_detection_id']):r for r in tracked}
    allids=[]; byframe=defaultdict(list); groups=defaultdict(set)
    for assigned,rr in [(True,tracked),(False,unassigned)]:
        for r in rr:
            i=int(r['raw_detection_id']);f=int(r['frame_index']);allids.append(i)
            need(0<=i<len(raw) and all(r[k]==raw[i][k] for k in FIELDS),'Raw detection mapping mismatch')
            need(0<=f<n and CLASSES.get(int(r['class_id']))==r['class_name'] and .249999<=float(r['confidence'])<=1,'Invalid detection')
            cropbox(r,w,h)
            need(bool(r.get('track_id'))==assigned,'Tracking status mismatch')
            if assigned: groups[int(r['track_id'])].add(r['class_name'])
            byframe[f].append(r)
    need(sorted(allids)==list(range(len(raw))),'Raw accounting failed')
    chosen=defaultdict(list);members=[];seen=set()
    for e in events:
        eid=e['event_id'];need(re.fullmatch(r'EVT-\d+-\d+',eid) and eid not in seen,'Invalid event ID');seen.add(eid)
        rr=[byid[i] for i in e['raw_detection_ids']];members.extend(e['raw_detection_ids'])
        need(rr and len(rr)==e['detection_count'] and all(int(r['track_id'])==e['track_id'] for r in rr),'Invalid event members')
        ff=sorted(int(r['frame_index']) for r in rr)
        need(len(ff)==len(set(ff)) and (ff[0],ff[-1])==(e['first_frame'],e['last_frame']),'Event frame mismatch')
        need(abs(e['start_time_seconds']-ff[0]/fps)<=1e-6 and abs(e['end_time_seconds']-(ff[-1]+1)/fps)<=1e-6,'Event timing mismatch')
        r=max(rr,key=lambda r:float(r['confidence']));f=int(r['frame_index'])
        need(f==e['representative_frame_candidate'],'Evidence frame mismatch');chosen[f].append((e,r))
    need(sorted(members)==sorted(byid),'Event accounting mismatch')
    for d in ['media','verification','evidence_frames/original','evidence_frames/annotated','evidence_frames/cropped']:(out/d).mkdir(parents=True,exist_ok=False)
    def image(rel,img):
        p=out/rel;need(img.size>0 and cv2.imwrite(str(p),img),'Image write failed')
        check=cv2.imread(str(p));need(check is not None and np.array_equal(check,img),'PNG round trip mismatch')
        return dict(path=rel,sha256=sha(p),width=img.shape[1],height=img.shape[0])
    cap=cv2.VideoCapture(str(video));temp=out/'review_temp.mp4';final=out/'media/Tracked_Review_H264.mp4'
    need(cap.isOpened(),'Source video open failed')
    writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():cap.release();raise RuntimeError('Video writer failed')
    f=0;drawn=0;highlights=[]
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            need(f<n and frame.shape[:2]==(h,w),'Decoded frame mismatch')
            vis=frame.copy()
            for r in byframe[f]:
                x,y,X,Y=cropbox(r,w,h);tid=r.get('track_id');mixed=tid and len(groups[int(tid)])>1
                col=(0,0,255) if not tid else (0,165,255) if mixed else (0,220,0)
                label=(f'ID {tid}'+(' MIXED' if mixed else '') if tid else 'UNASSIGNED')+f" | {r['class_name']} {float(r['confidence']):.2f}"
                cv2.rectangle(vis,(x,y),(X-1,Y-1),col,2);cv2.putText(vis,label,(x,max(16,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.4,col,1,cv2.LINE_AA);drawn+=1
            cv2.rectangle(vis,(0,0),(w-1,min(25,h-1)),(0,0,0),-1)
            cv2.putText(vis,f'Frame {f} | {f/fps:.3f}s | Boxes: {len(byframe[f])}',(8,18),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA);writer.write(vis)
            for e,r in chosen[f]:
                x,y,X,Y=cropbox(r,w,h);name=f"{e['event_id']}_F{f:04d}.png";ann=frame.copy()
                cat=category(e);col=(0,0,255) if cat=='BACKGROUND_REVIEW' else (0,165,255) if cat=='CLASS_OR_DUPLICATE_REVIEW' else (0,220,0)
                cv2.rectangle(ann,(x,y),(X-1,Y-1),col,2)
                cv2.rectangle(ann,(0,0),(w-1,min(86,h-1)),(0,0,0),-1)
                for j,label in enumerate([e['event_id']+' | '+e['candidate_id'],f"{r['class_name']} | Conf: {float(r['confidence']):.3f}",f'Frame: {f} | Time: {source_pts[f]:.6f}s','EXPERIMENTAL - HUMAN REVIEW PENDING']):
                    cv2.putText(ann,label,(8,18+j*20),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
                ims={key:image(f'evidence_frames/{kind}/{name}',im) for key,kind,im in zip(IMAGE_KEYS,['original','annotated','cropped'],[frame,ann,frame[y:Y,x:X]])}
                highlights.append(dict(e,seek_time_seconds=e['start_time_seconds'],evidence_seek_time_seconds=source_pts[f],review_category=cat,representative_detection=dict(raw_detection_id=int(r['raw_detection_id']),frame_index=f,class_id=int(r['class_id']),class_name=r['class_name'],confidence=float(r['confidence']),bbox_xyxy=[float(r[k]) for k in FIELDS[4:]],crop_area_ratio=round((X-x)*(Y-y)/(w*h),6)),evidence=ims))
            f+=1
            if f%100==0:print('Rendered:',f,'/',n,flush=True)
    finally:cap.release();writer.release()
    need(f==n and drawn==len(raw) and len(highlights)==len(events),'Render accounting mismatch')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','error','-n','-i',str(temp),'-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(final)],check=True,timeout=600)
    times=pts_check(final,fps,n,out/'verification/output_pts.log')
    cap=cv2.VideoCapture(str(final));count=0
    try:
        need(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-fps)<.001,'Output FPS mismatch')
        while True:
            ok,frame=cap.read()
            if not ok:break
            need(frame.shape[:2]==(h,w),'Output dimensions mismatch');count+=1
    finally:cap.release()
    need(count==n,'Output frame count mismatch');diff=max(abs(a-b) for a,b in zip(source_pts,times));need(diff<=.001,'Source/output PTS mismatch')
    temp.unlink()
    highlights.sort(key=lambda e:(e['start_time_seconds'],e['event_id']))
    return highlights,final,diff

def run(workspace,engine_dir,event_dir,video):
    root=Path(workspace).resolve(strict=True);a=Path(engine_dir).resolve(strict=True);b=Path(event_dir).resolve(strict=True)
    need(a.is_relative_to(root) and b.is_relative_to(root),'Run directories must be inside workspace')
    protected={}
    ap=a/'DH11C01_Engine_Report.json';bp=b/'DH11C02_Event_Engine_Report.json';ar=js(ap);br=js(bp)
    protected.update({ap:sha(ap),bp:sha(bp)})
    need(ar['status']=='ENGINE_EXECUTED' and br['status']=='EVENT_ENGINE_EXECUTED' and ar['model_sha256']==br['model_sha256']==MODEL and br['engine_report_sha256']==sha(ap),'Engine/event provenance mismatch')
    for r in (ar,br):
        need(r.get('processing_mode')=='FRESH' and r.get('input_integrity')=='PASS' and r.get('baseline_integrity')=='NOT_APPLICABLE' and r.get('regression') is None,'Fresh-stage status mismatch')
    for d,r,expected in [(a,ar,{'frame_timestamps.csv','raw_detections.csv','source_pts.log','tracked_detections.csv','tracker_config.yaml','unassigned_detections.csv'}),(b,br,{'candidate_objects.json','temporal_events.csv','temporal_events.json','unassigned_review_queue.json'})]:
        need(set(r['output_hashes'])==expected,'Unexpected input manifest')
        for k,h in r['output_hashes'].items():protected[d/k]=h
    video=Path(video).resolve(strict=True);protected[video]=ar['source_sha256']
    need(ar['source_sha256']==br['source_sha256'],'Source mismatch');verify(protected)
    fps=float(ar['fps']);n=int(ar['frames_processed']);w=int(ar['width']);h=int(ar['height'])
    need(math.isfinite(fps) and fps>0 and min(n,w,h)>0 and br['frames']==n and br['fps']==fps,'Invalid dimensions/FPS')
    pr=rows(a/'frame_timestamps.csv');need([int(r['frame_index']) for r in pr]==list(range(n)),'Invalid frame index');pts=[float(r['pts_seconds']) for r in pr]
    raw=rows(a/'raw_detections.csv');tr=rows(a/'tracked_detections.csv');un=rows(a/'unassigned_detections.csv');ep=js(b/'temporal_events.json');ev=ep['events'];objs=js(b/'candidate_objects.json')
    need((len(raw),len(tr),len(un),len(ev),len(objs))==(ar['raw_detections'],ar['associated_detections'],ar['unassigned_detections'],br['temporal_events'],ar['candidate_track_ids']),'Count mismatch')
    need(ep['source_sha256']==ar['source_sha256'] and ep['frame_count']==n and ep['fps']==fps,'Event metadata mismatch')
    out=root/('DH11C03_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(exist_ok=False);print('Workspace:',out,flush=True)
    highlights,final,diff=generate(video,out,raw,tr,un,ev,fps,n,w,h,pts)
    regression=None
    (out/'data').mkdir()
    for p in [a/'raw_detections.csv',a/'tracked_detections.csv',a/'unassigned_detections.csv',a/'tracker_config.yaml',b/'candidate_objects.json',b/'temporal_events.json',b/'unassigned_review_queue.json']:
        dest=out/'data'/p.name;shutil.copy2(p,dest);need(sha(dest)==protected[p],'Copy mismatch')
    shutil.copy2(a/'frame_timestamps.csv',out/'verification/frame_timestamps.csv')
    payload=dict(schema_version='0.1-experimental',project='AeroGuard Phase 2',module='Duplicate Handling and Highlights',model=dict(name='aeroguard-exp10',version='exp10-dh12-experimental',status='EXPERIMENTAL',sha256=MODEL),video=dict(path=final.relative_to(out).as_posix(),sha256=sha(final),source_sha256=ar['source_sha256'],width=w,height=h,fps=fps,frame_count=n,duration_seconds=round(n/fps,6)),summary=dict(raw_detections=len(raw),associated_detections=len(tr),unassigned_detections=len(un),candidate_tracking_ids=len(objs),highlight_events=len(ev),confirmed_unique_objects=None,confirmed_breeding_sites=None),configuration=dict(detection_confidence=ar['confidence'],nms_iou=ar['nms_iou'],event_gap_tolerance_frames=ep['maximum_gap_frames'],timestamp_method=ep['timestamp_method']),validation=dict(timestamp_synchronization='PASS',duplicate_identity_review='PENDING',visual_evidence_review='PENDING',browser_seeking='PENDING',gps_synchronization='NOT_TESTED'),events=highlights)
    save(out/'highlight_events.json',payload)
    csv_fields=['event_id','candidate_id','track_id','label','start_time_seconds','end_time_seconds','duration_seconds','detection_count','seek_time_seconds','evidence_seek_time_seconds','maximum_confidence','review_category','review_flags','original_image','annotated_image','cropped_image','review_status']
    cr=[]
    for e in highlights:
        r={k:e[k] for k in csv_fields if k not in ['label','review_flags',*IMAGE_KEYS]};r.update(label=e['display_label'],review_flags='|'.join(e['review_flags']),**{k:e['evidence'][k]['path'] for k in IMAGE_KEYS});cr.append(r)
    csvsave(out/'highlight_events.csv',cr,csv_fields)
    need([r['event_id'] for r in rows(out/'highlight_events.csv')]==[e['event_id'] for e in highlights],'CSV alignment failed')
    images={v['path']:v['sha256'] for e in highlights for v in e['evidence'].values()};need(len(images)==3*len(ev),'Image accounting failed');verify({out/p:h for p,h in images.items()});verify(protected)
    report=dict(stage='DH11-C03',status='REVIEW_REQUIRED' if regression and regression['status']!='PASS' else 'HIGHLIGHT_ENGINE_EXECUTED',source_sha256=ar['source_sha256'],model_sha256=MODEL,engine_report_sha256=sha(ap),event_report_sha256=sha(bp),frames_rendered=n,raw_detections=len(raw),associated_detections=len(tr),unassigned_preserved=len(un),candidate_track_ids=len(objs),highlight_events=len(ev),evidence_images=len(images),review_category_counts=dict(Counter(e['review_category'] for e in highlights)),max_sync_difference_ms=diff*1000,regression=regression,event_accounting='PASS',image_integrity='PASS',baseline_integrity='NOT_APPLICABLE',input_integrity='PASS',processing_mode='FRESH',source_is_baseline=ar['source_sha256']==BASELINE,new_yolo_inference=False,model_modified=False,fastapi_modified=False,physical_identity_verified=False,browser_seek_verified=False,independent_footage_verified=False,visual_evidence_validation='PENDING')
    save(out/'DH11C03_Highlight_Engine_Report.json',report)
    manifest=[dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file()];save(out/'SHA256_Manifest.json',manifest)
    zpath=out.with_suffix('.zip')
    with zipfile.ZipFile(zpath,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out).as_posix())
    with zipfile.ZipFile(zpath) as z:
        need(z.testzip() is None,'ZIP CRC failed')
        for r in manifest:
            content=z.read(r['path']);need(len(content)==r['bytes'] and hashlib.sha256(content).hexdigest()==r['sha256'],'ZIP manifest mismatch')
    verify(protected);print(json.dumps(report,indent=2));print('ZIP integrity: PASS');print('Highlight ZIP:',zpath);print('DH11-C03:',report['status']);return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',required=True);p.add_argument('--engine-dir',required=True);p.add_argument('--event-dir',required=True);p.add_argument('--video',required=True);a=p.parse_args();r=run(a.workspace,a.engine_dir,a.event_dir,a.video)
    if r['status']=='REVIEW_REQUIRED':raise SystemExit(2)
