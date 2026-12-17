wrinklefe.sweep
===============

Cross-product sweeps over the wrinkle geometry (amplitude, wavelength,
width and phase), with JSON output and plots. Each point is run for the
three named morphologies, or for the one custom configuration when the
phase is swept. For a sweep of any single ``AnalysisConfig`` field, see
:meth:`wrinklefe.analysis.WrinkleAnalysis.parametric_sweep`.

.. automodule:: wrinklefe.sweep.parametric_sweep
   :members: run_sweep, save_sweep_results, plot_sweep_results
