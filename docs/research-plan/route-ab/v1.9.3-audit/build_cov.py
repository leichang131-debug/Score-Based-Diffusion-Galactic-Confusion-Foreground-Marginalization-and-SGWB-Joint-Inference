"""Rebuild the native 2-day physical anchor exactly as in the repository's audited calculation."""
from pathlib import Path
import sys
dst = Path(sys.argv[1])
src = Path("docs/research-plan/route-ab/v1.9.2-audit/spectral_information.py")
part = src.read_text().split("\ndel gb\n")[0]
assert part.strip().endswith("C=gb+mat(psd)")
exec(compile(part,str(src),"exec"))
np.save(dst, C)
msg('built', C.shape)
