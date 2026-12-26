"""Use the repository response generator and the existing 64-observation test, no new draws."""
import sys
from pathlib import Path
dest=Path(sys.argv[1]); dest.mkdir(parents=True,exist_ok=True)
src=Path('docs/research-plan/route-ab/v1.9.2-audit/spectral_information.py')
prefix,tail=src.read_text().split('gb=np.zeros((4740,4740))')
exec(compile(prefix.replace('yield active,np.stack','yield bands[ix[0]],active,np.stack'),str(src),'exec'))
from sgwb_diffusion.physics.foreground import target_band_power
ka=np.load(root/'p66-tdcii-lc54/known-answer.npz')
with np.load(s1['CACHE']) as a:
    ids=a['populated_band_indices']
    power=target_band_power(a['band_edges_hz'],np.vstack((theta[None],ka['theta']))[:,2:6],hubble,a['reference_frequency_hz'].item())[:,ids]
mom=np.zeros((len(ids),4740,4740))
for i,active,c,s in bank():
    ii=index[:,active].ravel()
    mom[np.flatnonzero(ids==i)[0]][np.ix_(ii,ii)]+=(c.T@c+s.T@s)/2
msg('accumulated')
exec(compile('pos=np.arange(395)'+tail.split('pos=np.arange(395)')[1].split('C=gb+mat(psd)')[0],str(src),'exec'))
for row in (list(map(int,sys.argv[2:])) or [*ka['far'].ravel(),25]):
    v=ka['theta'][row]
    _,ast,sw=s1['spectrum_components'](f,v)
    ps=v[0]**2*(t['acc_transfer']*1e-30)+v[1]**2*(t['oms_transfer']*1e-24)+s1['sgwb_xyz_psd'](f,ast+sw,t['response'],hubble)
    C=mat(U@ps@U.T)+np.einsum('b,bij->ij',power[row+1]/power[0],mom)
    np.save(dest/f'far-{row}.npy',C)
    msg('saved',row)
