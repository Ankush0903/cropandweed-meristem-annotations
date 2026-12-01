"""Click-annotation server for apical-meristem ground truth on CropAndWeed broadleaf weeds.

Sample (fixed seed, stored in ground_truth/sample.json on first run):
  --n_plants broadleaf weeds (CropOrWeed2 'Weed' minus Fine24 'Grasses') from the YOLO test split that
  YOLO detected (matched in results/cropandweed_meristem/<--run>/mde/mde_per_weed.csv, so every
  method can be scored on them), at most --max_per_image per image, GT box diagonal >= --min_diag px.
  Stratified 2 x 3: CropAndWeed stem point at its box center (<= 2 px, likely a default) vs placed
  elsewhere, x small / medium / large plants.

Blind: the page shows only the weed's box - never the CropAndWeed stem, the box center or any VLM point.

Usage:  python annotate_cnw_meristem.py [--round 1] [--port 8766]
Then open http://localhost:8766 (VS Code forwards the port automatically).
Every click is saved immediately to ground_truth/round<N>/<image>.json:
  {"image": ..., "complete": bool, "plants": {plant_id: {"x": px, "y": px, "visible": bool}}}
Round 2 shows the same plants in a different order, to measure annotator repeatability.
"""
import argparse
import csv
import json
import os
import random
import sys
import threading
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import numpy as np
import pandas as pd

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
CNW = f'{ROOT}/Dataset/cropandweed-dataset'
GT_DIR = f'{ROOT}/ground_truth'
sys.path.insert(0, f'{CNW}/cnw')
from utilities.datasets import DATASETS  # noqa: E402

PAGE = """<!doctype html><meta charset="utf-8"><title>Meristem annotation</title>
<style>
body{font:14px system-ui;margin:12px 16px;background:#1e1e1e;color:#eee}
#row{display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap}
canvas{background:#000;display:block}
#zoom{cursor:crosshair;width:640px;height:640px}
#over{width:760px}
button{font-size:14px;margin-right:6px}
.k{background:#444;border-radius:3px;padding:0 4px}
#done{color:#6f6;font-weight:bold}
</style>
<p>Click the <b>apical meristem (crown)</b> of the <b>yellow-boxed weed</b>: the point where the youngest leaves
emerge, seen from above. Several shoots &rarr; the main one. Hidden or too blurry &rarr; <span class="k">n</span>.</p>
<p>Keys: <span class="k">Enter</span>/<span class="k">&rarr;</span> next &nbsp; <span class="k">&larr;</span> previous
&nbsp; <span class="k">n</span> not visible &nbsp; <span class="k">h</span> hide/show box</p>
<p id="info"></p>
<div id="row">
 <div><canvas id="zoom" width="640" height="640"></canvas>
  <p><button onclick="go(-1)">&larr; Prev</button><button onclick="go(1)">Next &rarr;</button>
  <button onclick="notVisible()">Not visible (n)</button><span id="status"></span></p></div>
 <div><canvas id="over"></canvas><p style="color:#aaa">Overview: yellow = current weed, green = done,
 grey = still to do in this image.</p></div>
</div>
<script>
let plants=[],ann={},i=0,showBox=true,img=new Image(),imgName=null;
const zoom=document.getElementById('zoom'),zc=zoom.getContext('2d');
const over=document.getElementById('over'),oc=over.getContext('2d');
async function init(){const r=await (await fetch('/api/state')).json();plants=r.plants;ann=r.ann;
 i=plants.findIndex(p=>!rec(p));if(i<0)i=0;show();}
function rec(p){return (ann[p.image]||{})[p.plant_id];}
function win(p){const [x1,y1,x2,y2]=p.box,W=img.naturalWidth,H=img.naturalHeight;
 const s=Math.min(Math.max(Math.max(x2-x1,y2-y1)*2.2,96),W,H);
 const sx=Math.min(Math.max((x1+x2)/2-s/2,0),W-s),sy=Math.min(Math.max((y1+y2)/2-s/2,0),H-s);return [sx,sy,s];}
function show(){const p=plants[i];
 if(p.image!==imgName){imgName=p.image;img.onload=draw;img.src='/img/'+encodeURIComponent(p.image);}else draw();}
function draw(){const p=plants[i],[sx,sy,s]=win(p),k=640/s,r=rec(p);
 zc.imageSmoothingEnabled=true;zc.clearRect(0,0,640,640);zc.drawImage(img,sx,sy,s,s,0,0,640,640);
 if(showBox){const [x1,y1,x2,y2]=p.box;zc.strokeStyle='#ffd400';zc.lineWidth=2;zc.setLineDash([8,6]);
  zc.strokeRect((x1-sx)*k-4,(y1-sy)*k-4,(x2-x1)*k+8,(y2-y1)*k+8);zc.setLineDash([]);}
 if(r&&r.visible){const cx=(r.x-sx)*k,cy=(r.y-sy)*k;zc.fillStyle='#ff00ff';zc.strokeStyle='#fff';zc.lineWidth=2;
  zc.beginPath();zc.arc(cx,cy,6,0,7);zc.fill();zc.stroke();}
 const W=img.naturalWidth,H=img.naturalHeight,ok=760/W;over.width=760;over.height=Math.round(H*ok);
 oc.drawImage(img,0,0,over.width,over.height);
 for(const q of plants.filter(q=>q.image===p.image)){const [a,b,c,d]=q.box;
  oc.strokeStyle=q===p?'#ffd400':(rec(q)?'#3c3':'#999');oc.lineWidth=q===p?3:2;oc.strokeRect(a*ok-3,b*ok-3,(c-a)*ok+6,(d-b)*ok+6);}
 const inImg=plants.filter(q=>q.image===p.image),doneImg=inImg.filter(rec).length;
 const done=plants.filter(rec).length,images=[...new Set(plants.map(q=>q.image))];
 const imgsDone=images.filter(n=>plants.filter(q=>q.image===n).every(rec)).length;
 document.getElementById('info').innerHTML=`Weed ${i+1}/${plants.length} &middot; ${done} annotated &middot; image `+
  `${images.indexOf(p.image)+1}/${images.length} (${imgsDone} complete) &middot; ${p.image} &middot; weed ${doneImg}/${inImg.length} here &middot; ${p.species}`+
  (done===plants.length?' &nbsp;<span id="done">All weeds annotated - you can tell Claude.</span>':'');
 document.getElementById('status').textContent=r?(r.visible?` saved (${r.x}, ${r.y})`:' marked not visible'):'';}
async function save(r){const p=plants[i];(ann[p.image]=ann[p.image]||{})[p.plant_id]=r;draw();
 const res=await fetch('/api/save',{method:'POST',body:JSON.stringify({image:p.image,plant_id:p.plant_id,rec:r})});
 if(!res.ok)alert('Save failed - check the server terminal');}
zoom.addEventListener('click',e=>{const [sx,sy,s]=win(plants[i]),k=s/zoom.clientWidth;
 save({x:Math.round((sx+e.offsetX*k)*10)/10,y:Math.round((sy+e.offsetY*k)*10)/10,visible:true});});
function notVisible(){save({x:null,y:null,visible:false});}
function go(d){i=Math.min(plants.length-1,Math.max(0,i+d));show();}
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight'||e.key==='Enter')go(1);
 else if(e.key==='ArrowLeft')go(-1);else if(e.key==='n')notVisible();else if(e.key==='h'){showBox=!showBox;draw();}});
init();
</script>"""


def parse_arguments():
    ap = argparse.ArgumentParser(description='annotate apical meristems of CropAndWeed broadleaf weeds')
    ap.add_argument('--round', type=int, default=1)
    ap.add_argument('--port', type=int, default=8766)
    ap.add_argument('--run', default='meristem-context', help='results/cropandweed_meristem/<run> to sample from')
    ap.add_argument('--n_plants', type=int, default=100)
    ap.add_argument('--max_per_image', type=int, default=2)
    ap.add_argument('--min_diag', type=float, default=40, help='skip weeds smaller than this (GT box diagonal, px)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gt_dir', default=GT_DIR, help='folder with sample.json and round<k>/ (default: the original sample)')
    return ap.parse_args()


def build_pool(args):
    """All YOLO-detected broadleaf weeds eligible for the sample, with stem type and size stratum."""
    cow2, fine24 = DATASETS['CropOrWeed2'], DATASETS['Fine24']
    weed_ids = {s for s, t in cow2.mapping.items() if cow2.get_label_name(t) == 'Weed'}
    grass_ids = {s for s, t in fine24.mapping.items() if fine24.get_label_name(t) == 'Grasses'}
    broadleaf = weed_ids - grass_ids

    matched = pd.read_csv(f'{ROOT}/results/cropandweed_meristem/{args.run}/mde/mde_per_weed.csv')
    pool = []
    for image, g in matched.groupby('image'):
        rows = list(csv.reader(open(f'{CNW}/data/bboxes/CropAndWeed/{os.path.splitext(image)[0]}.csv')))
        for _, m in g.iterrows():
            box = (m.gt_x1, m.gt_y1, m.gt_x2, m.gt_y2)
            for pid, (l, t, r, b, lab, sx, sy) in enumerate(rows):
                if (float(l), float(t), float(r), float(b)) == box and int(lab) in broadleaf:
                    diag = float(np.hypot(float(r) - float(l), float(b) - float(t)))
                    if diag >= args.min_diag:
                        off = float(np.hypot((float(l) + float(r)) / 2 - float(sx), (float(t) + float(b)) / 2 - float(sy)))
                        pool.append(dict(image=image, plant_id=str(pid), box=[float(l), float(t), float(r), float(b)],
                                         cnw_label=int(lab), species=DATASETS['CropAndWeed'].get_label_name(int(lab)),
                                         det_id=int(m.det_id), diag=diag, cnw_stem=[float(sx), float(sy)],
                                         stem_type='at_center' if off <= 2 else 'placed'))
                    break
    cuts = np.quantile([p['diag'] for p in pool], [1 / 3, 2 / 3])
    for p in pool:
        p['size'] = 'small' if p['diag'] < cuts[0] else 'medium' if p['diag'] < cuts[1] else 'large'
    return pool, cuts


def build_sample(args):
    """Stratified random sample of YOLO-detected broadleaf weeds; stem points are kept server-side only."""
    pool, cuts = build_pool(args)
    rng = random.Random(args.seed)
    strata = defaultdict(list)
    for p in pool:
        strata[(p['stem_type'], p['size'])].append(p)
    for s in strata.values():
        rng.shuffle(s)
    per_image, chosen = defaultdict(int), []
    quota = args.n_plants // len(strata)
    for key in sorted(strata):  # equal quota per stratum, then top up from whatever is left
        for p in strata[key]:
            if sum(c['stem_type'] == key[0] and c['size'] == key[1] for c in chosen) >= quota:
                break
            if per_image[p['image']] < args.max_per_image:
                chosen.append(p)
                per_image[p['image']] += 1
    rest = [p for s in strata.values() for p in s if p not in chosen]
    rng.shuffle(rest)
    for p in rest:
        if len(chosen) >= args.n_plants:
            break
        if per_image[p['image']] < args.max_per_image:
            chosen.append(p)
            per_image[p['image']] += 1
    return {'params': {k: v for k, v in vars(args).items() if k not in ('round', 'port', 'gt_dir')},
            'size_cuts_px': cuts.tolist(), 'pool_size': len(pool), 'plants': chosen}


def main():
    args = parse_arguments()
    os.makedirs(args.gt_dir, exist_ok=True)
    sample_path = f'{args.gt_dir}/sample.json'
    if not os.path.exists(sample_path):
        with open(sample_path, 'w') as f:
            json.dump(build_sample(args), f, indent=1)
    sample = json.load(open(sample_path))

    # plants grouped by image; image order shuffled per round
    by_image = defaultdict(list)
    for p in sample['plants']:
        by_image[p['image']].append(p)
    images = sorted(by_image)
    random.Random(1000 + args.round).shuffle(images)
    plants = [{k: p[k] for k in ('image', 'plant_id', 'box', 'species')} for im in images for p in by_image[im]]

    out_dir = f'{args.gt_dir}/round{args.round}'
    os.makedirs(out_dir, exist_ok=True)
    ann = {}
    for im in images:
        path = f'{out_dir}/{os.path.splitext(im)[0]}.json'
        if os.path.exists(path):
            ann[im] = json.load(open(path))['plants']
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        timeout = 15  # drop idle connections (browser/VS Code preconnects) instead of hanging

        def log_message(self, *a):
            pass

        def send(self, body, ctype):
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/':
                self.send(PAGE.encode(), 'text/html')
            elif self.path == '/api/state':
                self.send(json.dumps({'plants': plants, 'ann': ann}).encode(), 'application/json')
            elif self.path.startswith('/img/'):
                name = os.path.basename(unquote(self.path[5:]))
                if name not in by_image:
                    return self.send_error(404)
                self.send(open(f'{CNW}/data/images/{name}', 'rb').read(), 'image/jpeg')
            else:
                self.send_error(404)

        def do_POST(self):
            msg = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            image, pid = msg['image'], str(msg['plant_id'])
            if image not in by_image or pid not in {p['plant_id'] for p in by_image[image]}:
                return self.send_error(400)
            with lock:
                ann.setdefault(image, {})[pid] = msg['rec']
                complete = all(p['plant_id'] in ann[image] for p in by_image[image])
                path = f'{out_dir}/{os.path.splitext(image)[0]}.json'
                with open(path + '.tmp', 'w') as f:
                    json.dump({'image': image, 'round': args.round, 'complete': complete, 'plants': ann[image]}, f,
                              indent=1)
                os.replace(path + '.tmp', path)
            if complete:
                n_done = sum(all(p['plant_id'] in ann.get(im, {}) for p in by_image[im]) for im in images)
                print(f'saved {image} ({n_done}/{len(images)} images complete)', flush=True)
            self.send(b'ok', 'text/plain')

    done = sum(len(v) for v in ann.values())
    print(f'{len(plants)} weeds in {len(images)} images, {done} already annotated -> {out_dir}')
    print(f'Open http://localhost:{args.port}')
    ThreadingHTTPServer(('127.0.0.1', args.port), H).serve_forever()


if __name__ == '__main__':
    main()
