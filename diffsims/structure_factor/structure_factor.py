# -*- coding: utf-8 -*-
# Copyright 2017-2025 The diffsims developers
#
# This file is part of diffsims.
#
# diffsims is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# diffsims is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with diffsims.  If not, see <http://www.gnu.org/licenses/>.

from diffpy.structure import Lattice
from diffpy.structure.symmetryutilities import expandPosition, SymmetryConstraints
import numpy as np
from scipy.constants import c, e, h, physical_constants

from diffsims.structure_factor.atomic_scattering_factor import (
    get_kinematical_atomic_scattering_factor,
    get_doyleturner_atomic_scattering_factor,
)

rest_mass = physical_constants["atomic unit of mass"][0]
# rest_mass = 9.109383709e-31  # Used by EMsoft


def _get_structure_in_standard_basis(structure):
    """Return a structure with atom positions in the standard basis of
    :mod:`diffpy.structure`, which space group operations and Miller
    indices refer to.

    :class:`~orix.crystal_map.Phase` aligns the lattice with e1 || a and
    e3 || c*, but leaves the cartesian atom positions as they were. The
    fractional positions are therefore different from the ones given by
    the user, unless all lattice angles are 90 degrees.

    Parameters
    ----------
    structure : diffpy.structure.Structure
        Structure of a phase. It is not changed.

    Returns
    -------
    diffpy.structure.Structure
        The same structure if the bases are equal, otherwise a copy.
    """
    lattice = Lattice(*structure.lattice.abcABG())
    if np.allclose(structure.lattice.base, lattice.base):
        return structure
    new_structure = structure.copy()
    new_structure.placeInLattice(lattice)
    return new_structure


def find_asymmetric_positions(positions, space_group):
    """Return the asymmetric atom positions among a set of positions
    when considering symmetry operations defined by a space group.

    Parameters
    ----------
    positions : list
        A list of cartesian atom positions.
    space_group : diffpy.structure.spacegroupmod.SpaceGroup
        Space group describing the symmetry operations.

    Returns
    -------
    numpy.ndarray
        Asymmetric atom positions.
    """
    asymmetric_positions = SymmetryConstraints(space_group, positions).corepos
    return [
        np.array([np.allclose(xyz, asym_xyz) for xyz in positions])
        for asym_xyz in asymmetric_positions
    ][0]


def get_kinematical_structure_factor(phase, hkl, scattering_parameter):
    """Return the kinematical (X-ray) structure factor for a given family
    of Miller indices.

    Assumes structure's lattice parameters and Debye-Waller factors are
    expressed in Ångströms.

    This function is adapted from EMsoft.

    Parameters
    ----------
    phase : orix.crystal_map.phase_list.Phase
        A phase container with a crystal structure and a space and point
        group describing the allowed symmetry operations.
    hkl : numpy.ndarray or list
        Miller indices.
    scattering_parameter : float
        Scattering parameter for these Miller indices.

    Returns
    -------
    structure_factor : float
        Structure factor F.
    """
    # Initialize real and imaginary parts of the structure factor
    structure_factor = 0 + 0j

    structure = _get_structure_in_standard_basis(phase.structure)
    space_group = phase.space_group

    # Loop over asymmetric unit
    asymmetric_positions = find_asymmetric_positions(structure.xyz, space_group)
    for is_asymmetric, atom in zip(asymmetric_positions, structure):
        if not is_asymmetric:
            continue

        # Get atomic scattering factor for this atom
        f = get_kinematical_atomic_scattering_factor(atom, scattering_parameter)

        # Loop over all atoms in the orbit
        equiv_pos = expandPosition(spacegroup=space_group, xyz=atom.xyz)[0]
        for xyz in equiv_pos:
            arg = 2 * np.pi * np.sum(hkl * xyz)
            structure_factor += f * (np.cos(arg) - (np.sin(arg) * 1j))

    return structure_factor.real


def get_doyleturner_structure_factor(
    phase,
    hkl,
    scattering_parameter,
    voltage,
    return_parameters=False,
):
    """Return the structure factor for a given family of Miller indices
    using Doyle-Turner atomic scattering parameters [Doyle1968]_.

    Assumes structure's lattice parameters and Debye-Waller factors are
    expressed in Ångströms.

    This function is adapted from EMsoft.

    Parameters
    ----------
    phase : orix.crystal_map.phase_list.Phase
        A phase container with a crystal structure and a space and point
        group describing the allowed symmetry operations.
    hkl : numpy.ndarray or list
        Miller indices.
    scattering_parameter : float
        Scattering parameter for these Miller indices.
    voltage : float
        Beam energy in V.
    return_parameters : bool, optional
        Whether to return a set of parameters derived from the
        calculation as a dictionary. Default is False.

    Returns
    -------
    structure_factor : float
        Structure factor F.
    params : dict
        A dictionary with (key, item) (str, float) of parameters derived
        from the calculation. Only returned if `return_parameters=True`.
    """
    structure = _get_structure_in_standard_basis(phase.structure)
    space_group = phase.space_group

    # Initialize real and imaginary parts of the structure factor
    structure_factor = 0 + 0j

    # Get unit cell volume for the atomic scattering factor calculation
    unit_cell_volume = structure.lattice.volume

    # Loop over all atoms in the asymmetric unit
    asymmetric_positions = find_asymmetric_positions(structure.xyz, space_group)
    for is_asymmetric, atom in zip(asymmetric_positions, structure):
        if not is_asymmetric:
            continue

        # Get atomic scattering factor for this atom
        f = get_doyleturner_atomic_scattering_factor(
            atom, scattering_parameter, unit_cell_volume
        )

        # Loop over all atoms in the orbit
        equiv_pos = expandPosition(spacegroup=space_group, xyz=atom.xyz)[0]
        for xyz in equiv_pos:
            arg = 2 * np.pi * np.sum(hkl * xyz)
            structure_factor += f * np.exp(-arg * 1j)

    # Relativistic correction factor of wavelength
    gamma_relcor = 1 + (2 * e * 0.5 * voltage / rest_mass / (c**2))
    # Mean inner potential
    v_mod = abs(structure_factor) * gamma_relcor
    v_phase = np.arctan2(structure_factor.imag, structure_factor.real)
    v_g = v_mod * np.exp(v_phase * 1j)
    pre = 2 * (rest_mass * e / h**2) * 1e-18
    structure_factor = (pre * v_g).real

    if return_parameters:
        params = {
            "gamma_relcor": gamma_relcor,
            "v_mod": v_mod,
            "v_phase": v_phase,
            "v_g": v_g,
        }
        return structure_factor, params
    else:
        return structure_factor


def get_refraction_corrected_wavelength(phase, voltage):
    """Return the refraction corrected relativistic electron wavelength
    in Ångströms for a given crystal structure and beam energy in V.

    This function is adapted from EMsoft.

    Parameters
    ----------
    phase : orix.crystal_map.Phase
        A phase container with a crystal structure and a space and point
        group describing the allowed symmetry operations.
    voltage : float
        Beam energy in V.

    Returns
    -------
    wavelength : float
        Refraction corrected relativistic electron wavelength in
        Ångströms.
    """
    temp1 = 1e9 * h / np.sqrt(2 * rest_mass * e)
    temp2 = e * 0.5 * voltage / rest_mass / (c**2)

    # Relativistic correction factor (known as gamma). (This is used by
    # EMsoft but not here, for now.)
    # gamma_relcor = 1 + (2 * temp2)

    # Relativistic acceleration voltage
    psi_hat = voltage * (1 + temp2)

    # Compute the electron wavelength in nm
    hkl = np.zeros(3, dtype=int)
    scattering_parameter = 0
    _, params = get_doyleturner_structure_factor(
        phase, hkl, scattering_parameter, voltage, return_parameters=True
    )
    v_mod = params["v_mod"]
    psi_hat += v_mod
    wavelength = temp1 / np.sqrt(psi_hat)

    # Interaction constant sigma (this is used by EMsoft but not here,
    # for now)
    # sigma = 1e-18 * (2 * np.pi * rest_mass * gamma_relcor * e * wavelength) / h ** 2

    return wavelength
