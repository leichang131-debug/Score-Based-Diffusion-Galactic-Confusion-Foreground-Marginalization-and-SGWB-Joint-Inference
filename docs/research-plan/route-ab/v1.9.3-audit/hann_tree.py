"""Independent fixed front end. No signal, injection parameters or data fitted."""
import sys
from pathlib import Path
source=Path(__file__).with_name('whitened_tree.py')
a,b=source.read_text().split('anchor=np.load(sys.argv[1])[np.ix_(ix,ix)]')
exec(compile(a,str(source),'exec'))
folder=Path(sys.argv[1])
nfft=17214
h=np.hanning(nfft)
phi=2*np.pi/nfft*np.arange(87,482)[:,None]*np.arange(nfft)
G=[]
for vals in (np.cos(phi),np.sin(phi)):
    H=vals*h
    H-=H.mean(1,keepdims=True)
    G.append(cholesky(H@H.T,lower=True))
groups=np.arange(4740).reshape(-1,12).T
L=[G[(i//3)%2] for i in range(12)]
exec(compile('def whiten(R):'+b.split('def whiten(R):')[1].replace("'fixed_","'hann_"),str(source),'exec'))
