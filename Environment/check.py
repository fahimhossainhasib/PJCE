"""Check dependencies; CUDA is required only with --require-gpu."""
from pathlib import Path
import argparse
import importlib
import json
import platform
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-gpu', action='store_true')
    args = parser.parse_args()
    records = {}
    for name in ['numpy','scipy','pandas','sklearn','numba','matplotlib','torch','transformers','tokenizers','accelerate','datasets','safetensors','sentencepiece']:
        module = importlib.import_module(name)
        records[name] = {'version': getattr(module,'__version__','unknown'), 'path': module.__file__}
    import torch
    assert torch.arange(10,device='cpu').sum().item()==45
    available = torch.cuda.is_available()
    if args.require_gpu:
        if not available:
            raise RuntimeError('CUDA is required for expert export/fine-tuning. CPU ensemble tasks do not require CUDA.')
        assert torch.arange(10,device='cuda').sum().item()==45
    subprocess.run([sys.executable,'-m','pip','check'],check=True)
    record = {'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'gpu_available':available,'gpu':torch.cuda.get_device_name() if available else None,'packages':records,'passed':True}
    destination = PROJECT/'Outputs/environment_check.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__':
    main()
