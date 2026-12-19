"""Algorithm helpers used by the RUPO orchestrator, dataset and trainer.

carry_over     carry-over buffer of completed groups, supply budget, suite counters
entropy_guard  entropy early warning with automatic LR decay, LR schedules
loss_opts      advantage centering / loss aggregation / score-centering options
turn_credit    judge-snapshot helpers for the material-disturbance penalty
gdpo_critic    GAE helpers of the (disabled) value-critic hook
"""
