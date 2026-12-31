wrinklefe.elements
==================

The element library: the 8-node hexahedron the solver assembles for the
plies, its incompatible-mode variant (a standalone class no solver uses),
the 8-node zero-thickness cohesive element for the interfaces, and the
Gauss quadrature rules they integrate with.

Hexahedral elements
-------------------

.. automodule:: wrinklefe.elements.hex8
   :members: Hex8Element
   :show-inheritance:

.. automodule:: wrinklefe.elements.hex8i
   :members: Hex8IElement
   :show-inheritance:

Cohesive element
----------------

.. automodule:: wrinklefe.elements.cohesive8
   :members: CohesiveProperties, CohesiveState, make_initial_state, Cohesive8Element
   :show-inheritance:

Quadrature
----------

.. automodule:: wrinklefe.elements.gauss
   :members: gauss_points_1d, gauss_points_hex
