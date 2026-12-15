"""Retrieve exactly the committed public Git LFS checkpoint objects."""
from pathlib import Path
import urllib.request
import hashlib
ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'.artifacts/checkpoints'
EXPECTED={'AtoB':('e1470ae4ae8f41628089b1d82625aceac9bbed42ca4c06d79946091e4ec6f133',141316360),'BtoA':('0dfd8198ff79746704687cd058323597d7b94bb0c0e5bd458160c6b8007fdc4e',141316304)}

def main():
 TARGET.mkdir(parents=True,exist_ok=True)
 for direction,(digest,size) in EXPECTED.items():
  name=f'g_model_{direction}_002250.h5';path=TARGET/name
  if not path.exists():
   partial=path.with_suffix('.partial')
   with urllib.request.urlopen(f'https://media.githubusercontent.com/media/PranjalMinocha/CycleGAN/main/Generator%20Models/{name}',timeout=60) as response,partial.open('wb') as out:
    while chunk:=response.read(1024*1024):out.write(chunk)
   if partial.stat().st_size!=size or hashlib.sha256(partial.read_bytes()).hexdigest()!=digest:raise ValueError(f'Checkpoint integrity mismatch: {name}')
   partial.replace(path)
  if path.stat().st_size!=size or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError(f'Checkpoint integrity mismatch: {name}')
  print('Verified',name)
if __name__=='__main__':main()
