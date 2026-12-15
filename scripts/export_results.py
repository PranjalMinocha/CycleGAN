"""Regenerate the public explorer from original checkpoint inference. No training."""
import json
import hashlib
import platform
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
from inference import ROOT, restore, preprocess, rgb8

SAMPLES_PER_DIRECTION = 8
WEB = ROOT / 'web'

def main():
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    ab, meta_ab = restore('AtoB')
    ba, meta_ba = restore('BtoA')
    manifest = {'version':1, 'checkpointStep':2250, 'inputShape':[256,256,3], 'sampleKind':'Repository training images; not a held-out evaluation', 'inference':'Precomputed with the original saved weights; no inference runs on the website', 'models':{'AtoB':meta_ab,'BtoA':meta_ba}, 'runtime':{'tensorflow':tf.__version__,'python':platform.python_version()}, 'samples':[]}
    for direction, folder, forward, backward in [('AtoB','Tr1/TrainT1',ab,ba),('BtoA','Tr2/TrainT2',ba,ab)]:
        paths = sorted((ROOT/folder).glob('*.png'), key=lambda p:int(p.stem.split('#')[1]))
        for n,i in enumerate(np.linspace(0,len(paths)-1,SAMPLES_PER_DIRECTION,dtype=int)):
            path=paths[i];x=preprocess(path);start=time.perf_counter()
            generated=np.asarray(forward(x[None],training=False))[0]
            reconstructed=np.asarray(backward(generated[None],training=False))[0]
            seconds=time.perf_counter()-start
            if not (np.isfinite(generated).all() and np.isfinite(reconstructed).all()):raise ValueError('Non-finite inference')
            sample_id=f'{direction.lower()}-{n+1:02d}'
            error=np.mean(np.abs(reconstructed-x),axis=-1)/2
            heat=np.stack([np.minimum(error*2,1),np.clip(error*2-1,0,1),np.zeros_like(error)],axis=-1)
            entry={'id':sample_id,'direction':direction,'source':path.relative_to(ROOT).as_posix(),'sourceSha256':hashlib.sha256(path.read_bytes()).hexdigest(),'cycleMAE':float(error.mean()),'cycleRMSE':float(np.sqrt(np.mean(((reconstructed-x)/2)**2))),'offlineSeconds':round(seconds,3),'files':{},'sha256':{}}
            for name,array in [('input',rgb8(x)),('generated',rgb8(generated)),('reconstructed',rgb8(reconstructed)),('error',np.rint(heat*255).astype(np.uint8))]:
                rel=f'results/{sample_id}-{name}.png';dest=WEB/rel;dest.parent.mkdir(exist_ok=True,parents=True);Image.fromarray(array).save(dest)
                entry['files'][name]=rel;entry['sha256'][name]=hashlib.sha256(dest.read_bytes()).hexdigest()
            manifest['samples'].append(entry)
            print(sample_id,'cycle MAE',round(entry['cycleMAE'],4),'seconds',round(seconds,2),flush=True)
    (WEB/'results.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('Exported',len(manifest['samples']),'verified forward/cycle results',flush=True)

if __name__=='__main__':main()
