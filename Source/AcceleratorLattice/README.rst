.. _accelerator_lattice:

Accelerator lattice
===================

The files in this directory handle the accelerator lattice. These are fields of various types and configurations.
The lattice is laid out along the z-axis.

The AcceleratorLattice has the instances of the accelerator element types and handles the input of the data.
There is one AcceleratorLattice, which is shared by all levels of refinement.

The LatticeElementFinder manages the application of the fields to the particles. It maintains index lookup tables
that allow rapidly determining which elements the particles are in. There is one finder per grid on each level of refinement.

The classes for each element type are in the subdirectory LatticeElements.

Element data on the host and device
-----------------------------------

Each element type is a struct derived from ``LatticeElementBase``, which holds the extent of the element in z.
The struct holds the parameters of one element, reads them from the inputs (``ReadInputs``),
and computes the field of the element at a particle position (``get_field``).
It must be trivially copyable, since it is copied to the device.

The extent of the element (``m_zs`` to ``m_ze``) sets the location of the next element and does not include fringe fields.
Elements with fringe fields define ``field_start`` and ``field_end``, which the LatticeElementFinder uses to find the element.

All elements of one type are stored in a ``LatticeElementTable``, in an ``amrex::Gpu::TrackedVector``, together with their names.
The host data is authoritative and does not need an AMReX session.
It is copied to the device when a device view is requested after a change on the host,
and the device memory is released with the WarpX instance.
A device view (``LatticeElementTableView``) only points to the elements on the device.
It is valid until the elements are next changed on the host, which can reallocate the device memory,
and must not be kept beyond that.

The LatticeElementFinder also has two classes: one that lives on the host and manages the index lookup tables,
and one that can be trivially copied to the device (``LatticeElementFinderDevice``).
The device class is made for each grid where the fields are applied to the particles, and holds the device views of the elements
and the pointers to the index lookup tables.

External fields
---------------

The lattice fields are applied to the particles from the GetExternalEBField
class. If a lattice is defined, the GetExternalEBField class gets the lattice
element finder device level instance associated with the grid being operated
on. The fields are applied from that instance, which calls the "get_field"
method of the element found for each particle, for each lattice element type that is defined.

Adding new element types
------------------------

To add a new element type:

* Add a struct for it in LatticeElements, derived from ``LatticeElementBase``, with its parameters, ``ReadInputs`` and ``get_field``.
* Add a ``LatticeElementTable`` of it to the AcceleratorLattice and read it in ``AcceleratorLattice::ReadLattice``.
* Add its index lookup table and device view to the LatticeElementFinder and LatticeElementFinderDevice,
  and add its field in ``LatticeElementFinderDevice::operator()``.

Follow the ``quad`` element as an example. Changes will only be needed
within the AcceleratorLattice directory.
