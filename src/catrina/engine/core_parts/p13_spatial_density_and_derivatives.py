# CATRINA engine, part p13_spatial_density_and_derivatives: Spatial density and derivatives
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 10060-10092 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# Spatial density and derivatives
# -----------------------------------------------------------------------------

def _qtaim_occupied_small_derivative_triplets(ao):
    """Return authoritative scalar-AO derivative triplets for kinetic-balance derivatives.

    For PySCF ``eval_ao(..., deriv=3)`` the slots are:
      0:v, 1:x, 2:y, 3:z, 4:xx, 5:xy, 6:xz, 7:yy, 8:yz, 9:zz,
      10:xxx, 11:xxy, 12:xxz, 13:xyy, 14:xyz, 15:xzz,
      16:yyy, 17:yyz, 18:yzz, 19:zzz.

    The first spatial derivative of the small component requires the
    corresponding second scalar derivatives; the second spatial derivative
    requires the corresponding third scalar derivatives.
    """
    if len(ao) < 20:
        raise ValueError(
            f"PySCF deriv=3 AO inventory incomplete: got {len(ao)} slots, need 20"
        )

    first = (
        (ao[4], ao[5], ao[6]),  # d/dx of small component
        (ao[5], ao[7], ao[8]),  # d/dy
        (ao[6], ao[8], ao[9]),  # d/dz
    )
    second = (
        (ao[10], ao[11], ao[12]),  # d2/dx2: (xxx,xxy,xxz)
        (ao[13], ao[16], ao[17]),  # d2/dy2: (xyy,yyy,yyz)
        (ao[15], ao[18], ao[19]),  # d2/dz2: (xzz,yzz,zzz)
    )
    return first, second
