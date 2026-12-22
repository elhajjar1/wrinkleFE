wrinklefe.failure
=================

Evaluator
---------

.. automodule:: wrinklefe.failure.evaluator
   :members: FailureEvaluator, LaminateFailureReport
   :show-inheritance:

.. automodule:: wrinklefe.failure.load_factors
   :members: ply_load_factors

Criteria
--------

.. automodule:: wrinklefe.failure.base
   :members: FailureCriterion, FailureResult
   :show-inheritance:

.. automodule:: wrinklefe.failure.larc05
   :members:
   :show-inheritance:

The analysis evaluates LaRC05. The criteria below share the
:class:`~wrinklefe.failure.base.FailureCriterion` interface and can be
passed to :class:`~wrinklefe.failure.evaluator.FailureEvaluator` or used
on their own.

.. automodule:: wrinklefe.failure.hashin
   :members: HashinCriterion
   :show-inheritance:

.. automodule:: wrinklefe.failure.puck
   :members: PuckCriterion
   :show-inheritance:

.. automodule:: wrinklefe.failure.tsai_wu
   :members: TsaiWuCriterion
   :show-inheritance:

.. automodule:: wrinklefe.failure.tsai_hill
   :members: TsaiHillCriterion
   :show-inheritance:

.. automodule:: wrinklefe.failure.max_stress
   :members: MaxStressCriterion
   :show-inheritance:

.. automodule:: wrinklefe.failure.max_strain
   :members: MaxStrainCriterion
   :show-inheritance:

Kink band and interlaminar damage
---------------------------------

The analytical compression model behind ``analytical_knockdown``.

.. automodule:: wrinklefe.failure.kinkband
   :members: BudianskyFleckKinkBand, InterlaminarDamage
   :show-inheritance:

Delamination report
-------------------

.. automodule:: wrinklefe.failure.delamination
   :members: build_delamination_report

Post-failure degradation
------------------------

.. automodule:: wrinklefe.failure.progressive
   :members: ProgressiveDamageModel, PlyDiscount, ContinuumDamage
   :show-inheritance:
