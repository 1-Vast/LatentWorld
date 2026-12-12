"""Recover the exact C-stage dispatcher from the later file that added D."""
from pathlib import Path
from sources import sha

source = Path('evaluate.py').read_text()
prefix = source[:source.index('if code in')]
suffix = source[source.index('        from training import'):]
code = prefix+"if code=='b':\n        from evaluate_context import context_step as evaluate_one\n"+suffix
folder = Path('history')
folder.mkdir(exist_ok=True)
target = folder/'evaluate.py'
target.write_text(code.replace("['b','c','d']","['b','c']"))
assert sha(target)=='a808c822a132e6a53ad3245cd35f8755308f1aa1dae6e6f54da859634b37d614'
files = sorted(Path('orthogonal').glob('*.pt'))+[target,Path('evaluate_context.py'),Path('evaluate_bound.py')]
assert len(files)==18
manifest = ''.join(f'{sha(f)}  {f.name if f==target else f}\n' for f in files)
p = Path('evidence/development_c.sha256')
p.write_text(manifest)
assert sha(p)=='8da8b4d0542f505ac718e3c676c7c747e48c7205cb033123ac40c1a09a460abd'
