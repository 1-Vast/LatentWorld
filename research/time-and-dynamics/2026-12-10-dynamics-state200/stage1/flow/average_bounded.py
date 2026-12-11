"""Sensitivity: bound an average velocity in scaled clock coordinates then decode physical units."""
from pathlib import Path
import runpy
import sys
root=Path(__file__).resolve().parent
s=(root/'average.py').read_text()
s=s.replace('return x+h*(mean+self.adjust(ctx)@self.U.T)','return x+(-torch.expm1(-h))*(mean+self.adjust(ctx)@self.U.T)')
s=s.replace('np.load(out/\'axes.npz\')','np.load(out.parent/\'axes.npz\')')
out=Path(sys.argv[3]);out.mkdir(exist_ok=True)
exec(compile(s,str(root/'average.py'),'exec'),{'__name__':'__main__','__file__':str(root/'average.py')})
