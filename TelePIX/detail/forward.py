"""Optional local non-Test frozen checkpoint regression from the submission tree."""
import os,sys,json,hashlib
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
base=Path(__file__).resolve().parent
os.chdir(base/'source')
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from PIL import Image
import torch
from sim.g7_act import modules
from sim.g7_inputs import MODELS,SHAS
from sim.g4_train import read_state,initialize
from sim.g4_data import tensors
from sim.g4_model import Decision

def main(folder):
    spec=json.loads((base/'data/dev/fixed.json').read_bytes())
    for name in 'ABC':
        path=folder/MODELS[name]
        data,marker=read_state(path)
        assert marker['sha256']==SHAS[name]
        x=spec[name]
        frames=np.stack([np.asarray(Image.open(base/'data/dev'/n)) for n in x['images']])
        assert frames.shape==(2,256,256,3)
        if name=='B':
            initialize()
            model=Decision(data['stats'])
            model.load_state_dict(data['model'],strict=True)
            model.cuda().eval()
            px,keep=tensors([(frames,[True,True])],'11','cuda')
            y,=model.predict(px,keep)
            assert keep.tolist()==[[True,True]] and y==x['expected'] and int(y['defect'])==spec['C']['goal']
            print('B',y)
        else:
            _,policy,train=modules(name)
            train.initialize()
            exp=data['experiment']
            assert not exp['TEST_ONLY'] and exp['settings']==train.settings()
            model=train.validate(data,exp).cuda().eval()
            model.reset()
            proc=train.Processor(exp['stats'],'cpu')
            obs={k:torch.from_numpy(f.copy()).permute(2,0,1).contiguous()[None].float()/255 for k,f in zip(policy.VIEWS,frames)}
            q=np.array(x['q'],dtype='<f4')
            if name=='C':assert list(q[7:])==[1-x['goal'],x['goal']]
            obs[policy.STATE]=torch.from_numpy(q)[None]
            z=policy.predict(model,{k:v.cuda() for k,v in proc.manual(obs).items()}).cpu()
            assert z.shape==(1,20,7) and torch.isfinite(z).all() and x['prediction']==z.tolist()
            assert proc.undo(z).tolist()==x['actions'] and x['actions'][0][0]==x['target']
            print(name,marker['step'],z.shape,'normalized and inverse exact')
    print(torch.__version__,torch.cuda.get_device_name())
if __name__=='__main__':
    assert __debug__
    main(Path(sys.argv[1]).resolve())
