"""Simulator adapters.  ``base.EnvAdapter`` is the interface the harness uses (with the ground-truth guard
``forbid_sim_ground_truth``); ``sensor_model`` degrades camera depth (mode ``ideal`` leaves it exact);
``libero`` holds the LIBERO / LIBERO-PRO / LIBERO-Plus adapter and the judge-side scoring."""
