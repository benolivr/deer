"""1-mile units along each route with carcasses and crash reports placed on them. Writes data/audit/units_1mi.pkl."""
import sys

from deer.units import build

L = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
o = build(L)
u, d, c = o["units"], o["deer"], o["crashes"]
print(f"{len(u):,} units, {u.len.sum():,.0f} mi; deer placed {(d.unit >= 0).mean():.3f}; "
      f"crashes placed {(c.unit >= 0).mean():.3f}")
assert u.len.max() <= L + 1e-9 and (u.len > 0).all()
