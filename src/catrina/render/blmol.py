# blmol: molecules for Blender. Original by C. Scott Hartley (https://github.com/scotthartley/blmol, MIT
# licence, LICENSE_blmol.txt next to this file); all elements, multiple bonds and material textures by
# C. A. S. Jimenez-Rosas for ALEBRIJE 5.2 (Barrera et al., J. Comput. Chem., submitted 2026). This copy is the
# ALEBRIJE 5.2 version, used by CATRINA's Blender renderer (catrina.render) without other changes than the
# removal of a hard-coded user path. It runs inside Blender (bpy), not in CATRINA's Python.
#" ""Scripts for loading molecular geometries into Blender.
#
#    Main use is to define the "molecule" object, which can be used to
#   draw models of molecular coordinates.
#
#  The first developer was: Scott Hartley
#  and the source code is located at: https://github.com/scotthartley/blmol
#
#  Improvements such as including all elements, drawing multiple bonds 
#  and manipulating material textures were developed by: CASJR
#
#    Is mandatory install this script from disk before call itself
#" ""

import sys
import time
import os
import re
import numpy as np

# Declaring bl_info removes the warning
# "fake_module: addon missing 'bl_info' gives bad performance!"
bl_info = {
    "name": "blmol",
    "author": "Scott Hartley; improvements by CASJR",
    "version": (2, 0, 0),
    "blender": (3, 0, 0),
    "category": "Import-Export",
    "description": "Draw molecules (atoms, single/double/triple bonds) from PDB files",
}


def register():      # nothing to register: blmol is used as a module (import blmol)
    pass


def unregister():
    pass


try:
    import bpy
    import bmesh
    bpy_avail = True
except ImportError:
    bpy_avail = False



# Dictionary of color definitions (RGB + alpha tuples). Blender RGB
# colors can be conveniently determined by using a uniform png of the
# desired color as a background image, then using the eyedropper.
#Colors from Jmol format

# ============================================================
# Default element colors (CPK/Jmol scheme) by atomic number
# ============================================================

COLORS = {
    'FFFFFF': (1.0, 1.0, 1.0, 1.0),  # H
    'D9FFFF': (0.851, 1.0, 1.0, 1.0),  # He
    'CC80FF': (0.8, 0.502, 1.0, 1.0),  # Li
    'C2FF00': (0.757, 1.0, 0.0, 1.0),  # Be
    'FFB5B5': (1.0, 0.71, 0.71, 1.0),  # B
    '909090': (0.565, 0.565, 0.565, 1.0),  # C
    '3050F8': (0.188, 0.314, 0.972, 1.0),  # N
    'FF0D0D': (1.0, 0.051, 0.051, 1.0),  # O
    '90E050': (0.565, 0.878, 0.314, 1.0),  # F
    'B3E3F5': (0.702, 0.89, 0.961, 1.0),  # Ne
    'AB5CF2': (0.671, 0.361, 0.949, 1.0),  # Na
    '8AFF00': (0.541, 1.0, 0.0, 1.0),  # Mg
    'BFA6A6': (0.749, 0.651, 0.651, 1.0),  # Al
    'F0C8A0': (0.941, 0.784, 0.627, 1.0),  # Si
    'FF8000': (1.0, 0.502, 0.0, 1.0),  # P
    'FFFF30': (1.0, 1.0, 0.188, 1.0),  # S
    '1FF01F': (0.122, 0.941, 0.122, 1.0),  # Cl
    '80D1E3': (0.502, 0.82, 0.89, 1.0),  # Ar
    '8F40D4': (0.561, 0.251, 0.831, 1.0),  # K
    '3DFF00': (0.239, 1.0, 0.0, 1.0),  # Ca
    'E6E6E6': (0.902, 0.902, 0.902, 1.0),  # Sc
    'BFC2C7': (0.749, 0.761, 0.78, 1.0),  # Ti
    'A6A6AB': (0.651, 0.651, 0.671, 1.0),  # V
    '8A99C7': (0.541, 0.6, 0.78, 1.0),  # Cr
    '9C7AC7': (0.612, 0.478, 0.78, 1.0),  # Mn
    'E06633': (0.878, 0.4, 0.2, 1.0),  # Fe
    'F090A0': (0.941, 0.565, 0.627, 1.0),  # Co
    '50D050': (0.314, 0.816, 0.314, 1.0),  # Ni
    'C88033': (0.784, 0.502, 0.2, 1.0),  # Cu
    '7D80B0': (0.49, 0.502, 0.69, 1.0),  # Zn
    'C28F8F': (0.757, 0.561, 0.561, 1.0),  # Ga
    '668F8F': (0.4, 0.561, 0.561, 1.0),  # Ge
    'BD80E3': (0.741, 0.502, 0.89, 1.0),  # As
    'FFA100': (1.0, 0.631, 0.0, 1.0),  # Se
    'A62929': (0.651, 0.161, 0.161, 1.0),  # Br
    '5CB8D1': (0.361, 0.722, 0.82, 1.0),  # Kr
    '702EB0': (0.439, 0.18, 0.69, 1.0),  # Rb
    '00FF00': (0.0, 1.0, 0.0, 1.0),  # Sr
    '94FFFF': (0.58, 1.0, 1.0, 1.0),  # Y
    '94E0E0': (0.58, 0.878, 0.878, 1.0),  # Zr
    '73C2C9': (0.451, 0.761, 0.788, 1.0),  # Nb
    '54B5B5': (0.329, 0.71, 0.71, 1.0),  # Mo
    '3B9E9E': (0.231, 0.62, 0.62, 1.0),  # Tc
    '248F8F': (0.141, 0.561, 0.561, 1.0),  # Ru
    '0A7D8C': (0.039, 0.49, 0.549, 1.0),  # Rh
    '006985': (0.0, 0.412, 0.522, 1.0),  # Pd
    'C0C0C0': (0.753, 0.753, 0.753, 1.0),  # Ag
    'FFD98F': (1.0, 0.851, 0.561, 1.0),  # Cd
    'A67573': (0.651, 0.463, 0.451, 1.0),  # In
    '668080': (0.4, 0.502, 0.502, 1.0),  # Sn
    '9E63B5': (0.62, 0.388, 0.71, 1.0),  # Sb
    'D47A00': (0.831, 0.478, 0.0, 1.0),  # Te
    '940094': (0.58, 0.0, 0.58, 1.0),  # I
    '429EB0': (0.259, 0.62, 0.69, 1.0),  # Xe
    '57178F': (0.341, 0.09, 0.561, 1.0),  # Cs
    '00C900': (0.0, 0.788, 0.0, 1.0),  # Ba
    '70D4FF': (0.439, 0.831, 1.0, 1.0),  # La
    'FFFFC7': (1.0, 1.0, 0.78, 1.0),  # Ce
    'D9FFC7': (0.851, 1.0, 0.78, 1.0),  # Pr
    'C7FFC7': (0.78, 1.0, 0.78, 1.0),  # Nd
    'A3FFC7': (0.639, 1.0, 0.78, 1.0),  # Pm
    '8FFFC7': (0.561, 1.0, 0.78, 1.0),  # Sm
    '61FFC7': (0.38, 1.0, 0.78, 1.0),  # Eu
    '45FFC7': (0.271, 1.0, 0.78, 1.0),  # Gd
    '30FFC7': (0.188, 1.0, 0.78, 1.0),  # Tb
    '1FFFC7': (0.122, 1.0, 0.78, 1.0),  # Dy
    '00FF9C': (0.0, 1.0, 0.612, 1.0),  # Ho
    '00E675': (0.0, 0.902, 0.459, 1.0),  # Er
    '00D452': (0.0, 0.831, 0.322, 1.0),  # Tm
    '00BF38': (0.0, 0.749, 0.22, 1.0),  # Yb
    '00AB24': (0.0, 0.671, 0.141, 1.0),  # Lu
    '4DC2FF': (0.302, 0.761, 1.0, 1.0),  # Hf
    '4DA6FF': (0.302, 0.651, 1.0, 1.0),  # Ta
    '2194D6': (0.129, 0.58, 0.839, 1.0),  # W
    '267DAB': (0.149, 0.49, 0.671, 1.0),  # Re
    '266696': (0.149, 0.4, 0.588, 1.0),  # Os
    '175487': (0.09, 0.329, 0.529, 1.0),  # Ir
    'D0D0E0': (0.816, 0.816, 0.878, 1.0),  # Pt
    'FFD123': (1.0, 0.82, 0.141, 1.0),  # Au
    'B8B8D0': (0.722, 0.722, 0.816, 1.0),  # Hg
    'A6544D': (0.651, 0.329, 0.302, 1.0),  # Tl
    '575961': (0.341, 0.349, 0.38, 1.0),  # Pb
    '9E4FB5': (0.62, 0.31, 0.71, 1.0),  # Bi
    'AB5C00': (0.671, 0.361, 0.0, 1.0),  # Po
    '754F45': (0.459, 0.31, 0.271, 1.0),  # At
    '428296': (0.259, 0.51, 0.588, 1.0),  # Rn
    '420066': (0.259, 0.0, 0.4, 1.0),  # Fr
    '007D00': (0.0, 0.49, 0.0, 1.0),  # Ra
    '70ABFA': (0.439, 0.671, 0.98, 1.0),  # Ac
    '00BAFF': (0.0, 0.729, 1.0, 1.0),  # Th
    '00A1FF': (0.0, 0.631, 1.0, 1.0),  # Pa
    '008FFF': (0.0, 0.561, 1.0, 1.0),  # U
    '0080FF': (0.0, 0.502, 1.0, 1.0),  # Np
    '006BFF': (0.0, 0.42, 1.0, 1.0),  # Pu
    '545CF2': (0.329, 0.361, 0.949, 1.0),  # Am
    '785CE3': (0.471, 0.361, 0.89, 1.0),  # Cm
    '8A4FE3': (0.541, 0.31, 0.89, 1.0),  # Bk
    'A136D4': (0.631, 0.212, 0.831, 1.0),  # Cf
    'B31FD4': (0.698, 0.122, 0.831, 1.0),  # Es
    'B31FBA': (0.698, 0.122, 0.729, 1.0),  # Fm
    'B30DA6': (0.698, 0.051, 0.651, 1.0),  # Md
    'BD0D87': (0.741, 0.051, 0.529, 1.0),  # No
    'C70066': (0.78, 0.0, 0.4, 1.0),  # Lr
    'CC0059': (0.8, 0.0, 0.349, 1.0),  # Rf
    'D1004F': (0.82, 0.0, 0.31, 1.0),  # Db
    'D90045': (0.851, 0.0, 0.271, 1.0),  # Sg
    'E00038': (0.878, 0.0, 0.22, 1.0),  # Bh
    'E6002E': (0.902, 0.0, 0.18, 1.0),  # Hs
    'EB0026': (0.922, 0.0, 0.149, 1.0),  # Mt
    'white': (1.0, 1.0, 1.0, 1.0)  # Extra color for unknowns
}


#'white': (1.0, 1.0, 1.0, 1.0)

ATOMIC_NUMBERS = {
    'H': 1,
    'HE': 2,
    'LI': 3,
    'BE': 4,
    'B': 5,
    'C': 6,
    'N': 7,
    'O': 8,
    'F': 9,
    'NE': 10,
    'NA': 11,
    'MG': 12,
    'AL': 13,
    'SI': 14,
    'P': 15,
    'S': 16,
    'CL': 17,
    'AR': 18,
    'K': 19,
    'CA': 20,
    'SC': 21,
    'TI': 22,
    'V': 23,
    'CR': 24,
    'MN': 25,
    'FE': 26,
    'CO': 27,
    'NI': 28,
    'CU': 29,
    'ZN': 30,
    'GA': 31,
    'GE': 32,
    'AS': 33,
    'SE': 34,
    'BR': 35,
    'KR': 36,
    'RB': 37,
    'SR': 38,
    'Y': 39,
    'ZR': 40,
    'NB': 41,
    'MO': 42,
    'TC': 43,
    'RU': 44,
    'RH': 45,
    'PD': 46,
    'AG': 47,
    'CD': 48,
    'IN': 49,
    'SN': 50,
    'SB': 51,
    'TE': 52,
    'I': 53,
    'XE': 54,
    'CS': 55,
    'BA': 56,
    'LA': 57,
    'CE': 58,
    'PR': 59,
    'ND': 60,
    'PM': 61,
    'SM': 62,
    'EU': 63,
    'GD': 64,
    'TB': 65,
    'DY': 66,
    'HO': 67,
    'ER': 68,
    'TM': 69,
    'YB': 70,
    'LU': 71,
    'HF': 72,
    'TA': 73,
    'W': 74,
    'RE': 75,
    'OS': 76,
    'IR': 77,
    'PT': 78,
    'AU': 79,
    'HG': 80,
    'TL': 81,
    'PB': 82,
    'BI': 83,
    'PO': 84,
    'AT': 85,
    'RN': 86,
    'FR': 87,
    'RA': 88,
    'AC': 89,
    'TH': 90,
    'PA': 91,
    'U': 92,
    'NP': 93,
    'PU': 94,
    'AM': 95,
    'CM': 96,
    'BK': 97,
    'CF': 98,
    'ES': 99,
    'FM': 100,
    'MD': 101,
    'NO': 102,
    'LR': 103,
    'RF': 104,
    'DB': 105,
    'SG': 106,
    'BH': 107,
    'HS': 108,
    'MT': 109,
    'DS': 110,
    'RG': 111,
    'CN': 112,
    'NH': 113,
    'FL': 114,
    'MC': 115,
    'LV': 116,
    'TS': 117,
    'OG': 118
}

# Dictionary of Van der Waals radii, by atomic number, from Wolfram
# Alpha.
RADII = {
    1: 1.20,   # Hydrogen
    2: 1.40,   # Helium
    3: 1.82,   # Lithium
    4: 1.53,   # Beryllium
    5: 1.92,   # Boron
    6: 1.70,   # Carbon
    7: 1.55,   # Nitrogen
    8: 1.52,   # Oxygen
    9: 1.47,   # Fluorine
    10: 1.54,  # Neon
    11: 2.27,  # Sodium
    12: 1.73,  # Magnesium
    13: 1.84,  # Aluminum
    14: 2.10,  # Silicon
    15: 1.80,  # Phosphorus
    16: 1.80,  # Sulfur
    17: 1.75,  # Chlorine
    18: 1.88,  # Argon
    19: 2.75,  # Potassium
    20: 2.31,  # Calcium
    21: 2.15,  # Scandium
    22: 2.11,  # Titanium
    23: 2.07,  # Vanadium
    24: 2.06,  # Chromium
    25: 2.05,  # Manganese
    26: 2.04,  # Iron
    27: 2.00,  # Cobalt
    28: 1.97,  # Nickel
    29: 1.96,  # Copper
    30: 1.39,  # Zinc
    31: 1.87,  # Gallium
    32: 2.11,  # Germanium
    33: 1.85,  # Arsenic
    34: 1.90,  # Selenium
    35: 1.85,  # Bromine
    36: 2.02,  # Krypton
    37: 3.03,  # Rubidium
    38: 2.49,  # Strontium
    39: 2.19,  # Yttrium
    40: 2.15,  # Zirconium
    41: 2.08,  # Niobium
    42: 2.06,  # Molybdenum
    43: 2.04,  # Technetium
    44: 2.02,  # Ruthenium
    45: 2.00,  # Rhodium
    46: 1.98,  # Palladium
    47: 1.95,  # Silver
    48: 1.92,  # Cadmium
    49: 1.89,  # Indium
    50: 1.85,  # Tin
    51: 1.81,  # Antimony
    52: 1.78,  # Tellurium
    53: 1.98,  # Iodine
    54: 2.16,  # Xenon
    55: 3.43,  # Cesium
    56: 2.68,  # Barium
    57: 2.43,  # Lanthanum
    58: 2.42,  # Cerium
    59: 2.40,  # Praseodymium
    60: 2.39,  # Neodymium
    61: 2.38,  # Promethium
    62: 2.36,  # Samarium
    63: 2.35,  # Europium
    64: 2.34,  # Gadolinium
    65: 2.33,  # Terbium
    66: 2.31,  # Dysprosium
    67: 2.29,  # Holmium
    68: 2.28,  # Erbium
    69: 2.27,  # Thulium
    70: 2.25,  # Ytterbium
    71: 2.24,  # Lutetium
    72: 2.23,  # Hafnium
    73: 2.21,  # Tantalum
    74: 2.19,  # Tungsten
    75: 2.17,  # Rhenium
    76: 2.16,  # Osmium
    77: 2.14,  # Iridium
    78: 2.12,  # Platinum
    79: 2.10,  # Gold
    80: 2.08,  # Mercury
    81: 2.06,  # Thallium
    82: 2.04,  # Lead
    83: 2.02,  # Bismuth
    84: 2.00,  # Polonium
    85: 1.98,  # Astatine
    86: 1.95,  # Radon
    87: 3.00,  # Francium (estimated)
    88: 2.80,  # Radium (estimated)
    89: 2.60,  # Actinium (estimated)
    90: 2.40,  # Thorium
    91: 2.30,  # Protactinium
    92: 2.20,  # Uranium
    93: 2.10,  # Neptunium
    94: 2.00,  # Plutonium
    95: 1.90,  # Americium
    96: 1.80,  # Curium
    97: 1.70,  # Berkelium
    98: 1.60,  # Californium
    99: 1.50,  # Einsteinium
    100: 1.40,  # Fermium
    101: 1.30,  # Mendelevium
    102: 1.20,  # Nobelium
    103: 1.10,  # Lawrencium
    104: 1.00,  # Rutherfordium
    105: 0.90,  # Dubnium
    106: 0.80,  # Seaborgium
    107: 0.70,  # Bohrium
    108: 0.60,  # Hassium
    109: 0.50,  # Meitnerium
    110: 0.40,  # Darmstadtium
    111: 0.30,  # Roentgenium
    112: 0.20,  # Copernicium
    113: 0.10,  # Nihonium
    114: 0.05,  # Flerovium
    115: 0.03,  # Moscovium
    116: 0.02,  # Livermorium
    117: 0.01,  # Tennessine
    118: 0.00,  # Oganesson
}

# Dictionaries of colors for drawing elements, by atomic number. Used by
# several functions when the `color = 'by_element'` option is passed.

# COLORS holds the Jmol colours of H (Z=1) ... Mt (Z=109), in order of Z, plus 'white'.
# Jmol defines no colour for Ds..Og (Z=110-118): those elements are drawn 'white'.
# (Before, range(118) was used here -> IndexError at import, every render failed.)
# NOTE: the keys must stay unique and in order of Z; two elements with the same hex
# code would collapse into one key and shift the colours of all heavier elements.
HEX_COLORS_LIST = [key for key in COLORS if key != 'white']
ELEMENT_COLORS = {z: (HEX_COLORS_LIST[z - 1] if z <= len(HEX_COLORS_LIST) else 'white')
                  for z in range(1, 119)}


def _element_color(at_num):
    return ELEMENT_COLORS.get(at_num, 'white')


# Conversion factors for 1 BU. Default is typically 1 nm. Assumes
# geometries are input with coords in angstroms.
UNIT_CONV = {
    'nm': 0.1,
    'A': 1.0
    }


def _create_new_material(name, color):

    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    mat.roughness = 0.2
    mat.metallic = 0.5
    mat.specular_color = (1, 1, 1)
    mat.specular_intensity = 0.2

    return mat


class Atom:

    def __init__(self, atomic_number, location, id_num):
        self.at_num = atomic_number
        self.location = location  # np.array
        self.id_num = id_num

    def draw(self, color='by_element', radius=None, units='nm',
             scale=1.0, subsurf_level=2, segments=16):

        # The corrected location (i.e., scaled to units.)
        loc_corr = tuple(c*UNIT_CONV[units] for c in self.location)

        # Work out the sphere radius in BU.
        if not radius:
            rad_adj = (RADII.get(self.at_num) or 1.5)*UNIT_CONV[units]*scale
        else:
            rad_adj = radius*UNIT_CONV[units]*scale

        # Create sphere as bmesh.
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm,
                                  u_segments=segments,
                                  v_segments=segments,
                                  radius=rad_adj)

        for f in bm.faces:
            f.smooth = True

        # Convert to mesh.
        me = bpy.data.meshes.new("Mesh")
        bm.to_mesh(me)
        bm.free()

        # Assign mesh to object and place in space.
        atom_sphere = bpy.data.objects.new("atom({})_{}".format(
                            self.at_num, self.id_num), me)
        bpy.context.collection.objects.link(atom_sphere)

        atom_sphere.location = loc_corr

        # Assign subsurface modifier, if requested
        if subsurf_level != 0:
            atom_sphere.modifiers.new('Subsurf', 'SUBSURF')
            atom_sphere.modifiers['Subsurf'].levels = subsurf_level

        # Color atom and assign material
        if color == 'by_element':
            atom_color = _element_color(self.at_num)
        else:
            atom_color = color

        if atom_color not in bpy.data.materials:
            _create_new_material(atom_color, COLORS[atom_color])

        atom_sphere.data.materials.append(bpy.data.materials[atom_color])

        return atom_sphere

def _join(objects, name):
    # Join `objects` into one object named `name`; returns it (None if nothing to join).
    objects = [o for o in objects if o is not None]
    if not objects:
        return None
    for obj in bpy.context.selected_objects:
        obj.select_set(state=False)
    for obj in objects:
        obj.select_set(state=True)
    bpy.context.view_layer.objects.active = objects[0]
    if len(objects) > 1:
        bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.name = name
    return joined


class Bond:

    def __init__(self, atom1, atom2, bond_order=1):
        self.atom1 = atom1
        self.atom2 = atom2
        self.bond_order = bond_order  # Store the bond order

        # Orders > 3 cannot be drawn and 0 makes no sense: clamp to 1..3
        self.bond_order = min(3, max(1, int(bond_order)))

    @staticmethod
    def _draw_half(location, length, rot_angle, rot_axis, element,
                radius=0.2, color='by_element', units='nm',
                vertices=64, edge_split=False, offset=0):
#        "" "
#        Draws one half of a bond as a cylinder using Blender's API. The cylinder
#        is created with specified location, length, rotation, and other properties.
#
#        Parameters:
#            location (tuple): The initial location of the cylinder.
#            length (float): The length of the cylinder (half the bond length).
#            rot_angle (float): The rotation angle to align the cylinder.
#            rot_axis (array): The axis of rotation for the cylinder.
#            element (str): The element symbol to determine the color.
#            radius (float): The radius of the cylinder. Default is 0.2.
#            color (str): Color of the cylinder ('by_element' or a specific color).
#            units (str): Units for dimensions ('nm', 'Å', etc.). Default is 'nm'.
#            vertices (int): Number of vertices for the cylinder mesh. Default is 64.
#            edge_split (bool): Whether to apply edge splitting for smooth shading.
#            offset (float): Offset to apply for creating multiple bonds.
#
#        Returns:
#            bpy.types.Object: The created cylinder object.
#        " ""
        # Convert the location, length, and radius to the correct units
        loc_corr = tuple(c * UNIT_CONV[units] for c in location)  # Adjust location
        len_corr = length * UNIT_CONV[units]  # Adjust length
        radius_corr = radius * UNIT_CONV[units]  # Adjust radius

        # Create a cylinder mesh representing half the bond
        bpy.ops.mesh.primitive_cylinder_add(vertices=vertices,  # Define mesh detail
                                            radius=radius_corr,  # Cylinder radius
                                            depth=len_corr,  # Cylinder length
                                            location=loc_corr,  # Initial location
                                            end_fill_type='NOTHING')  # Open ends

        # Calculate the rotation matrix for the cylinder alignment
        rot_matrix_z = rot_axis / np.linalg.norm(rot_axis)  # Normalize rotation axis (z)
        rot_matrix_y = np.cross(rot_matrix_z, [0, 0, 1])  # Orthogonal vector (y)
        rot_matrix_x = np.cross(rot_matrix_y, rot_matrix_z)  # Orthogonal vector (x)
        rot_matrix_y = rot_matrix_y / np.linalg.norm(rot_matrix_y)  # Normalize (y)
        rot_matrix_x = rot_matrix_x / np.linalg.norm(rot_matrix_x)  # Normalize (x)
        rot_matrix = [rot_matrix_x, rot_matrix_y, rot_matrix_z]  # Full rotation matrix

        # Apply rotation to align the cylinder with the bond axis
        bpy.ops.transform.rotate(value=rot_angle, orient_axis='Z',
                                orient_matrix=rot_matrix,
                                constraint_axis=(False, False, True))

        # Apply translation for offset if needed (e.g., for multiple bonds)
        bpy.ops.transform.translate(value=(offset, 0, 0))

        # Smooth the shading for a better visual appearance
        bpy.ops.object.shade_smooth()

        # Optionally, apply an edge-split modifier for smoother edges
        if edge_split:
            bpy.ops.object.modifier_add(type='EDGE_SPLIT')  # Add edge-split modifier
            bpy.ops.object.modifier_apply(modifier='EdgeSplit')  # Apply the modifier

        # Determine the color of the bond
        if color == 'by_element':  # Use element-based color if specified
            bond_color = _element_color(element)
        else:
            bond_color = color  # Use the specified color

        # Create a new material if it does not already exist
        if bond_color not in bpy.data.materials:
            _create_new_material(bond_color, COLORS[bond_color])

        # Assign the material to the current object
        bpy.context.object.data.materials.append(bpy.data.materials[bond_color])

        # Return the created cylinder object
        return bpy.context.object
    


    def draw(self, radius=0.2, color='by_element', units='nm',
            vertices=64, edge_split=False):

    #    " ""
    #    Draws a chemical bond as cylinders in Blender, with options to adjust
    #    the bond radius, color, and other properties.
    #
    #    Args:
    #        radius (float): Radius of the bond cylinder.
    #        color (str): Color of the bond, default is determined by the element type.
    #        units (str): Unit of measurement for dimensions (default: nanometers).
    #        vertices (int): Number of vertices for the cylinder mesh.
    #        edge_split (bool): Whether to apply edge split modifier for smoother shading.
    #
    #    Returns:
    #        bpy.types.Object: The created bond object in Blender.
    #    " ""

        created_objects = []  # List to store created Blender objects.

        # Calculate the bond center and vector.
        center_loc = (self.atom1.location + self.atom2.location) / 2
        bond_vector = self.atom1.location - self.atom2.location
        import numpy as np
        length = np.linalg.norm(bond_vector)  # Length of the bond.
        if length < 1e-6:
            print(f"Skipping zero-length bond {self.atom1.id_num}-{self.atom2.id_num}")
            return None

        # Normalize the bond axis.
        bond_axis = bond_vector / length
        cyl_axis = np.array((0, 0, 1))  # Default cylinder axis.
        rot_axis = np.cross(bond_axis, cyl_axis)  # Rotation axis for alignment.

        # Special case: Bond axis (anti)parallel to the cylinder axis (tolerance, not ==).
        if np.linalg.norm(rot_axis) < 1e-8:
            rot_axis = np.array((1.0, 0.0, 0.0))

        # Calculate the rotation angle for alignment (clip: rounding can give |cos| > 1).
        angle = -np.arccos(np.clip(np.dot(cyl_axis, bond_axis), -1.0, 1.0))

        # Offset step for multi-bond displacement.
        offset_step = 0.085

        # Base offset vector for multi-bond displacements.
        base_offset_vector = np.array([1, 1, 1])

        # Handle single bonds.
        if self.bond_order == 1:
            # Draw the first half of the bond.
            start_center = (self.atom1.location + center_loc) / 2
            created_objects.append(Bond._draw_half(start_center, length / 2, angle,
                                                rot_axis, self.atom1.at_num, radius, color,
                                                units, vertices, edge_split))

            # Draw the second half of the bond.
            end_center = (self.atom2.location + center_loc) / 2
            created_objects.append(Bond._draw_half(end_center, length / 2, angle,
                                                rot_axis, self.atom2.at_num, radius, color,
                                                units, vertices, edge_split))

        # Function to calculate orthogonal displacement vectors for multi-bonds.

        def calculate_offset_vectors(bond_axis, bond_order, offset_step):
#            " ""
#            Generates offset vectors orthogonal to the bond axis for multi-bonds.
#
#            Args:
#                bond_axis (ndarray): The bond axis vector.
#                bond_order (int): The bond order (2 for double, 3 for triple).
#                offset_step (float): Step size for offsets.
#
#            Returns:
#                list: A list of offset vectors for the bond cylinders.
#            " ""

            # Normalize the bond axis.
            bond_axis = bond_axis / np.linalg.norm(bond_axis) if np.linalg.norm(bond_axis) > 1e-6 else bond_axis

            # Arbitrary vector for cross-product calculation.
            arbitrary_vector = np.array([1.0, 0.0, 0.0])
            if np.allclose(np.abs(bond_axis), arbitrary_vector, atol=1e-6):
                arbitrary_vector = np.array([0.0, 1.0, 0.0])

            # Calculate two orthogonal vectors.
            ortho_vector1 = np.cross(bond_axis, arbitrary_vector)
            
            # Avoid division by zero: check if the norm of ortho_vector1 is too small.
            norm_ortho_vector1 = np.linalg.norm(ortho_vector1)
            if norm_ortho_vector1 > 1e-6:
                ortho_vector1 /= norm_ortho_vector1
            else:
                ortho_vector1 = np.array([1, 0, 0])  # default fallback in case of numerical issues

            ortho_vector2 = np.cross(bond_axis, ortho_vector1)
            
            # Avoid division by zero again.
            norm_ortho_vector2 = np.linalg.norm(ortho_vector2)
            if norm_ortho_vector2 > 1e-6:
                ortho_vector2 /= norm_ortho_vector2
            else:
                ortho_vector2 = np.array([0, 1, 0])  # default fallback

            # Adjust offset step based on bond order.
            adjusted_offset_step = offset_step * (1 + 0.5 * (bond_order - 1))

            # Generate displacement vectors.
            offset_vectors = []
            if bond_order == 2:
                offset_vectors = [
                    -0.5 * adjusted_offset_step * ortho_vector1,
                    0.5 * adjusted_offset_step * ortho_vector1
                ]
            elif bond_order == 3:
                num_offsets = bond_order - 1
                for i in range(-num_offsets // 2, num_offsets // 2 + 1):
                    offset = i * adjusted_offset_step
                    offset_vectors.append(offset * ortho_vector1)
            
            return offset_vectors


        # Handle double and triple bonds.
        if self.bond_order in [2, 3]:
            offset_vectors = calculate_offset_vectors(bond_axis, self.bond_order, offset_step)
            reduction_factor = 1 - 0.25 * (self.bond_order - 1)  # Adjust radius for multi-bonds.
            adjusted_radius = radius * reduction_factor

            for offset_vector in offset_vectors:
                bond_center = (self.atom1.location + self.atom2.location) / 2 + offset_vector
                created_objects.append(
                    Bond._draw_half(
                        bond_center,  # Center of the bond cylinder.
                        length,  # Total bond length.
                        angle,
                        rot_axis,
                        self.atom1.at_num,  # Reference element.
                        adjusted_radius,  # Adjusted radius.
                        color,
                        units,
                        vertices,
                        edge_split,
                        offset_vector[0],
                    )
                )

        # Join the cylinders into a single bond object with a meaningful name.
        return _join(created_objects, "bond_{}({})_{}({})".format(
            self.atom1.id_num, self.atom1.at_num, self.atom2.id_num,
            self.atom2.at_num))

class Molecule:

#   " ""
#    Represents a molecular structure, including its atoms and bonds.
#   " ""

    def __init__(self, name='molecule', atoms=None, bonds=None):

#   " ""
#        Initializes a Molecule object.
#
#        Parameters:
#        - name (str): Name of the molecule.
#        - atoms (list): List of Atom objects in the molecule.
#        - bonds (list): List of Bond objects in the molecule.
#   " ""

        self.name = name
        self.atoms = atoms if atoms is not None else []
        self.bonds = bonds if bonds is not None else []

    def add_atom(self, atom):

#       " ""
#        Adds an atom to the molecule.
#
#        Parameters:
#        - atom (Atom): The atom to be added.
#       " ""

        self.atoms.append(atom)

    def add_bond(self, atom1_id, atom2_id, bond_order=1):

#       " ""
#        Adds a bond between two atoms in the molecule.
#
#        Parameters:
#        - atom1_id (int): ID of the first atom.
#        - atom2_id (int): ID of the second atom.
#        - bond_order (int): Order of the bond (e.g., single, double, triple).
#       " ""

        # CONECT records list every bond twice (once from each atom): if the bond
        # already exists keep a single cylinder set with the highest order.
        existing = self.search_bondids(atom1_id, atom2_id)
        if existing is not None:
            existing.bond_order = min(3, max(existing.bond_order, int(bond_order)))
            return

        # Locate atoms by their ID numbers.
        atom1 = next((atom for atom in self.atoms if atom.id_num == atom1_id), None)
        atom2 = next((atom for atom in self.atoms if atom.id_num == atom2_id), None)

        if atom1 and atom2:
            # Create and append the bond.
            bond = Bond(atom1, atom2, bond_order)
            self.bonds.append(bond)
            print(f"Bond added between {atom1.id_num} and {atom2.id_num} with bond order {bond_order}")
        else:
            print(f"Error: Could not find atoms {atom1_id} or {atom2_id}")

    def search_atomid(self, id_to_search):

#       " ""
#        Searches for an atom by its unique ID.
#
#        Parameters:
#        - id_to_search (int): ID of the atom to search for.
#
#        Returns:
#        - Atom: The atom object if found, otherwise None.
#        " ""
 
        for atom in self.atoms:
            if atom.id_num == id_to_search:
                return atom
        return None

    def search_bondids(self, id1, id2):

#        " ""
#        Searches for a bond by the IDs of the connected atoms.
#
#        Parameters:
#        - id1 (int): ID of the first atom.
#        - id2 (int): ID of the second atom.
#
#        Returns:
#        - Bond: The bond object if found, otherwise None.
#        " ""
  
        for bond in self.bonds:
            if ((id1, id2) == (bond.atom1.id_num, bond.atom2.id_num) or
                (id2, id1) == (bond.atom1.id_num, bond.atom2.id_num)):
                return bond
        return None

    def draw_bonds(self, caps=True, radius=0.2, color='by_element',
                   units='nm', join=True, with_H=True, subsurf_level=1,
                   vertices=64, edge_split=False):

#       " ""
#        Draws bonds for the molecule.
#
#        Parameters:
#        - caps (bool): Whether to include caps on the bonds.
#        - radius (float): Radius of the bonds.
#        - color (str): Color scheme for the bonds.
#        - units (str): Units for bond dimensions.
#        - join (bool): Whether to join the bonds into a single object.
#        - with_H (bool): Whether to include hydrogen bonds.
#        - subsurf_level (int): Level of subdivision for the bond surfaces.
#        - vertices (int): Number of vertices for the bond cylinders.
#        - edge_split (bool): Whether to split edges for smoothing.
#
#        Returns:
#        - bpy.types.Object: The Blender object for the bonds if joined, otherwise None.
#       " ""

        created_objects = []

        # Draw each bond.
        for bond in self.bonds:
            if with_H or (bond.atom1.at_num != 1 and bond.atom2.at_num != 1):
                import numpy as np
                created_objects.append(bond.draw(radius=radius, color=color, units=units,
                                                 vertices=vertices, edge_split=edge_split))

        if caps:
            # Draw caps for each atom.
            for atom in self.atoms:
                if with_H or atom.at_num != 1:
                    created_objects.append(atom.draw(color=color, radius=radius, units=units,
                                                     subsurf_level=subsurf_level))

        if join:
            return _join(created_objects, f"{self.name}_bonds")

        return None

    def draw_atoms(self, color='by_element', radius=None, units='nm',
                   scale=1.0, join=True, with_H=True, subsurf_level=2,
                   segments=16):

#       " ""
#        Draws atoms for the molecule.
#
#        Parameters:
#        - color (str): Color scheme for the atoms.
#        - radius (float): Radius of the atoms.
#        - units (str): Units for atom dimensions.
#        - scale (float): Scaling factor for atom size.
#        - join (bool): Whether to join the atoms into a single object.
#        - with_H (bool): Whether to include hydrogen atoms.
#        - subsurf_level (int): Level of subdivision for atom surfaces.
#        - segments (int): Number of segments for atom spheres.
#
#        Returns:
#        - bpy.types.Object: The Blender object for the atoms if joined, otherwise None.
#       " ""
 
        start_time = time.time()  # Record start time for performance tracking.

        created_objects = []  # Store created objects for joining.

        # Progress bar initialization.
        bpy.context.window_manager.progress_begin(0, len(self.atoms))

        for idx, atom in enumerate(self.atoms):
            if with_H or atom.at_num != 1:
                created_objects.append(atom.draw(color=color, radius=radius, units=units,
                                                 scale=scale, subsurf_level=subsurf_level,
                                                 segments=segments))
            bpy.context.window_manager.progress_update(idx + 1)

        bpy.context.window_manager.progress_end()  # End progress bar.

        if join:
            _join(created_objects, f"{self.name}_atoms")

        print(f"{time.time() - start_time:.2f} seconds")

        # Remove the temporary file left by older blmol versions, if any.
        file_path = os.path.expanduser("~/bonds_info.csv")
        if os.path.exists(file_path):
            os.remove(file_path)

        return

    def read_pdb(self, filename):

#        " ""
#       Reads a PDB file and extracts atom and bond information to construct the molecule.
#       Bonds are also saved to a CSV file for further use.
#
#       Args:
#           filename (str): The path to the PDB file to be read.
#      " ""

        # Open the PDB file for reading
        with open(filename) as pdbfile:
            for line in pdbfile:
                # ATOM and HETATM lines: atom ID, atomic number and coordinates
                if line[0:6] in ("ATOM  ", "HETATM") or line[0:4] == "ATOM":
                    idnum = int(line[6:11])  # Atom ID
                    atnum = _atomic_number_from_pdb(line)  # Atomic number
                    coords = np.array((
                        float(line[30:38]),  # X-coordinate
                        float(line[38:46]),  # Y-coordinate
                        float(line[46:54])   # Z-coordinate
                    ))
                    self.add_atom(Atom(atnum, coords, idnum))

                # CONECT lines: the bond order is the number of times a partner is repeated
                elif line[0:6] == "CONECT":
                    text = line.rstrip()
                    fields = [text[k:k + 5] for k in range(6, len(text), 5)]  # fixed width (PDB)
                    ids = [int(f) for f in fields if f.strip()]
                    if len(ids) < 2:
                        continue
                    atom1_id = ids[0]

                    bond_order_dict = {}
                    for bonded_atom_id in ids[1:]:
                        bond_order_dict[bonded_atom_id] = bond_order_dict.get(bonded_atom_id, 0) + 1

                    for bonded_atom_id, count in bond_order_dict.items():
                        print(f"Bond between Atom {atom1_id} and Atom {bonded_atom_id}, Order: {count}")
                        self.add_bond(atom1_id, bonded_atom_id, count)


def _atomic_number_from_pdb(line):
    # Element symbol from columns 77-78; if empty, from the letters of the atom name.
    symbol = line[76:78].strip().upper()
    if symbol not in ATOMIC_NUMBERS:
        name = re.sub(r'[^A-Za-z]', '', line[12:16]).upper()
        symbol = name[:2] if name[:2] in ATOMIC_NUMBERS else name[:1]
    if symbol not in ATOMIC_NUMBERS:
        raise ValueError(f"Unknown element in PDB line: {line.rstrip()}")
    return ATOMIC_NUMBERS[symbol]
