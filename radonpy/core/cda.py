import os
import re
from rdkit import Chem
import numpy as np
from rdkit.Geometry import Point3D
from rdkit.Chem import rdDetermineBonds
from radonpy.core import utils


def preprocess(mol, metal_elem, ligand_charge, work_dir, chg_file):

    # delete dative bonds
    rw_mol = Chem.RWMol(mol)
    bonds_to_remove = []
    for bond in rw_mol.GetBonds():
        a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
        if a1.GetSymbol() == metal_elem or a2.GetSymbol() == metal_elem:
            bonds_to_remove.append((a1.GetIdx(), a2.GetIdx()))

    for idx1, idx2 in bonds_to_remove:
        rw_mol.RemoveBond(idx1, idx2)

    rw_mol = rw_mol.GetMol()

    # rebuild bonds
    frags_idx = Chem.GetMolFrags(rw_mol, asMols=False)
    frags = Chem.GetMolFrags(rw_mol, asMols=True, sanitizeFrags=False)

    rebuilt_mols = []
    for frag in frags:
        is_metal = any(atom.GetSymbol() == metal_elem for atom in frag.GetAtoms())
        if is_metal:
            rebuilt_mols.append(frag)
        else:
            rdDetermineBonds.DetermineBondOrders(frag, charge=ligand_charge)
            Chem.SanitizeMol(frag)
            rebuilt_mols.append(frag)

    combined_mol = rebuilt_mols[0]
    for m in rebuilt_mols[1:]:
        combined_mol = Chem.CombineMols(combined_mol, m)

    # restore idx
    flat_old_indices = [idx for frag_tuple in frags_idx for idx in frag_tuple]
    restore_order = [flat_old_indices.index(i) for i in range(len(flat_old_indices))]
    final_mol = Chem.RenumberAtoms(combined_mol, restore_order)

    ## assign charge
    # parse chg file
    chg_path = os.path.join(work_dir, chg_file)
    elems = []
    coords = []
    charges = []
    with open(chg_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                elems.append(parts[0])
                coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
                charges.append(float(parts[4]))

    charges = np.array(charges)

    # build top of ligand
    xyz_block = f"{len(elems)}\nligand_monomer\n"
    for el, (x, y, z) in zip(elems, coords):
        xyz_block += f"{el} {x:.6f} {y:.6f} {z:.6f}\n"

    mono_mol = Chem.MolFromXYZBlock(xyz_block)
    rdDetermineBonds.DetermineBonds(mono_mol, charge=ligand_charge)
    Chem.SanitizeMol(mono_mol)

    # 3. find ligand matches
    matches = final_mol.GetSubstructMatches(mono_mol, uniquify=True)
    if len(matches) == 0:
        utils.radon_print("Ligand from .chg file doesn't match that in mol!", level=3)

    # 4. assign charges
    for match_idx, atom_tuple in enumerate(matches):
        for mono_atom_idx, complex_atom_idx in enumerate(atom_tuple):
            q = float(charges[mono_atom_idx])
            final_mol.GetAtomWithIdx(complex_atom_idx).SetDoubleProp('AtomicCharge', q)
            final_mol.GetAtomWithIdx(complex_atom_idx).SetDoubleProp('RESP', q)

    return final_mol


def add_dummy_atom(mol, metal_elem=None, metal_charge=None, coord_elems=None, cutoff=2.6, dummy_dist=1.0,
                   dummy_charge=0.25, charge_scaler=1.0):

    coord_pairs = []
    conf = mol.GetConformer()
    metal_atoms = []
    coord_atoms = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == metal_elem:
            metal_atoms.append(atom)
            atom.SetProp('ff_type', metal_elem+metal_charge)
            atom.SetFormalCharge(int(metal_charge))
        if atom.GetSymbol() in coord_elems:
            coord_atoms.append(atom)


    # find coord atoms
    _mol = Chem.RWMol(mol)
    _conf = _mol.GetConformer()
    metal_idx = metal_atoms[0].GetIdx()
    metal_pos = np.array(conf.GetAtomPosition(metal_idx))
    for coord in coord_atoms:
        coord_idx = coord.GetIdx()
        coord_pos = np.array(conf.GetAtomPosition(coord_idx))
        dist = np.linalg.norm(metal_pos - coord_pos)
        if dist <= cutoff:
            coord_pairs.append((metal_idx, coord_idx, metal_pos, coord_pos, dist))


    # add dummy atoms
    dummy_count=0
    for metal, coord, metal_pos, coord_pos, dist in coord_pairs:
        vec = metal_pos - coord_pos
        unit_vec = vec / np.linalg.norm(vec)
        dummy_pos = metal_pos - dummy_dist * unit_vec
        dummy_atom = Chem.Atom(2)
        dummy_idx = _mol.AddAtom(dummy_atom)
        dummy_count += 1
        _conf.SetAtomPosition(dummy_idx, Point3D(*map(float, dummy_pos)))
        _mol.AddBond(metal, dummy_idx, Chem.BondType.ZERO)


    for atom in _mol.GetAtoms():
        if atom.GetSymbol() == metal_elem:
            atom.SetDoubleProp('AtomicCharge', (float(metal_charge) - dummy_charge * dummy_count)*charge_scaler)
            atom.SetDoubleProp('RESP', (float(metal_charge) - dummy_charge * dummy_count)*charge_scaler)

        if atom.GetSymbol() == 'He':
            atom.SetProp('ff_type', atom.GetSymbol())
            atom.SetDoubleProp('AtomicCharge', dummy_charge*charge_scaler)
            atom.SetDoubleProp('RESP', dummy_charge*charge_scaler)
            info = Chem.AtomPDBResidueInfo()
            info.SetIsHeteroAtom(True)
            atom.SetMonomerInfo(info)

    return _mol.GetMol(), dummy_count


def _param_check(**checks):
    for _, (value, msg) in checks.items():
        if _ == 'mol':
            if value is None:
                utils.radon_print(msg, level=3)
            if not isinstance(value, Chem.Mol):
                utils.radon_print('Mol object is not a Chem.Mol object', level=3)
        else:
            if value is None:
                utils.radon_print(msg, level=3)


def cda_apply(mol, ff, metal_cation=None, coord_elems=None, ligand_charge=0, work_dir=None, chg_file=None, cutoff=2.6,
              dummy_dist=1.0, dummy_charge=0.25, charge_scaler=1.0):

    # check parms
    _param_check(
        mol=(mol, "Mol object cannot be None."),
        ff=(ff, "Forcefield need to be assigned."),
        metal_elem=(metal_cation, "metal_elem need to be assigned, e.g. 'Cu1+', 'Zn2+'."),
        coord_elem=(coord_elems, "coord_elem need to be assigned, e.g. 'N', 'N,O'."),
        work_dir=(work_dir, "work_dir need to be assigned."),
        chg_file=(chg_file, "charge file name cannot be None."),
    )

    # parse metal elem
    _metal_elem = metal_cation.strip()
    _METAL_RE = re.compile(r'^([A-Za-z]{1,2})([1-9]*)([+-])$')
    m = _METAL_RE.match(metal_cation)
    if not m:
        utils.radon_print("Invalid metal element. Please use, for example, 'Zn2+'", level=3)
    else:
        metal = m.group(1)
        metal_charge = m.group(2)

    # parse to input coord_elem
    if isinstance(coord_elems, str):
        _coord_elem = coord_elems.split()
    _coord_elems = set()
    for item in _coord_elems:
        elem = str(item).strip().capitalize()
        if elem:
            _coord_elems.add(elem)


    _mol = preprocess(mol, metal_elem=metal, ligand_charge=ligand_charge, work_dir=work_dir, chg_file=chg_file)
    _mol, dummy_num = add_dummy_atom(_mol, metal_elem=metal, metal_charge=metal_charge, coord_elems=_coord_elems, cuttof=cutoff,
                                     dummy_dist=dummy_dist, dummy_charge=dummy_charge, charge_scaler=charge_scaler)

    # save to sdf to check bond order
    Chem.MolToMolFile(mol, os.path.join(work_dir, "cda_check.sdf"))

    # assign forcefield
    ff.ff_assign(_mol)

    # since apply the force field, the prop of dummy_mass is removed, dummy mass need to be assigned again
    for atom in _mol.GetAtoms():
        if atom.GetSymbol() == metal:
            atom.SetDoubleProp('dummy_mass', atom.GetMass() - 3.00 * dummy_num)

        elif atom.GetSymbol() == 'He':
            atom.SetDoubleProp('dummy_mass', 3.000)

    return  _mol