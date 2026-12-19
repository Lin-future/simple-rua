"""RUPO rewards and advantages: where each term lives and the value each release stage used.

The terms share accumulators inside one pass over the batch, so they stay where the training run
computed them (``simple_rua.rl.dataset.build_training_batch``, numbered sections ``# 1.`` ... ``# 7b.``)
instead of being split into one function per term. This index maps them. Keys are the environment
variables of ``configs/rupo.yaml``; values are given as stage A / B / C. ``RUPO_VARIANT`` selects
the rule set: ``stage_ab`` (stages A and B) or ``stage_c`` (stage C).

Episode reward (orchestrator, after each episode; again in the trainer when loading the batch)
  progress reward              reward/progress.py (stage_c), reward/progress_stage_ab.py (stage_ab): compute_progress_trace
      strict win -> 1.0 (+ PROGRESS_ALPHA_E 0.05 turn-efficiency term over PROGRESS_TURN_BUDGET 45/45/50 turns);
      otherwise PROGRESS_ALPHA_P 0.45 x final physical progress p in [0, 1] from the judge snapshots
      (approach, grasp, lift, transport, release; libero_10 tasks average their sub-goals).
      stage_ab: a false `finish` (neither native nor strict success) gets FINISH_FP_PENALTY -0.10 flat;
           a native-only success gets max(0.55, 0.45 p).
      stage_c: a false `finish` gets max(FINISH_FP_PENALTY, 0.45 p + FINISH_FP_PENALTY) = 0.45 p (penalty 0.0);
           no native-only floor; `turn_truncated`, `context_budget` and `budget_exhausted` episodes get 0,
           except an episode stopped by its total completion budget with a short last turn (0.5 x 0.45 p).
  strict outcome               dataset.extract_episode_outcome, orchestrator.resolve_strict_outcome
                               (settled strict verdict first, then the frozen preview, then result.json)

Group admission (orchestrator AsyncGroupCollector + AsyncCarryBuffer; dataset section 1-2)
  stage_ab: a group is kept if its reward span >= 0.05 (graded_min_var_span); no cap on 0-win groups.
  stage_c: groups with a strict win use binary 1/0 rewards; 0-win groups need a span
      >= 0.25 x PROGRESS_ALPHA_P and at most 3 per step (highest span first, at most 6 buffered).
  both: the trainer drops groups that are not "active" by the rule above among their trainable
        (non-masked) episodes (require_both_signed_trainable, drop_zero_var_groups).

Episode advantage (dataset)
  group leave-one-out centering, group-balanced token sum       section 3, algo/loss_opts.py
      (adv_center group_loo, agg group_balanced_token_sum, agg_norm_tokens 16384)
  failure length cap           FAILURE_LEN_WEIGHT_CAP_RATIO 1.25, ZERO_WIN_LEN_CAP_TOKENS 24576     section 3
  concise-win bonus            CONCISE_WIN_BONUS 0.15 (wins shorter than the group median)       section 1
  clean-grasp win bonus        CLEAN_GRASP_WIN_BONUS 0 / 0 / 0.15                                section 1
  material disturbance         always on: 0.15 per disturbed non-goal object, bounded             section 4
                               (algo/turn_credit.py snapshots, algo/gdpo_critic.py helpers)

Turn credit (dataset; added to the episode advantage of the tokens of one turn)
  efficiency penalty           EFF_PENALTY_COEF 0.02 on non-winning turns longer than
                               EFF_TURN_MIN_TOKENS 4096 (turn 1) / EFF_T2_TURN_MIN_TOKENS 2048     section 6
  repeated / stalled turns     REPEAT_TURN_PENALTY 0.10                                          section 6b
  false finish, last turn      FINISH_FP_TURN_PENALTY 0.25 / 0.25 / 0.30                          section 6c
                               (stage_ab: `finish` without native success; stage_c: without strict success,
                               and the turn's advantage is capped at -0.20)
  grasp events (stage_c only)  EMPTY_GRASP_TURN_PENALTY 0.08, GRASP_SLIP_TURN_PENALTY 0.12,       section 6c
                               WRONG_GRASP_TURN_PENALTY 0.12, FIRST_GRASP_CLEAN_BONUS 0.10,
                               SHORT_CIRCUIT_TURN_PENALTY 0, CAUSAL_PREV_TURN_FRAC 0.50 (share given to
                               the preceding move turn); events from dataset.extract_causal_physics_events
                               (all 0 in stages A/B, where the extractor is never called)
  progress turn credit         section 6d
                               stage_ab: group z-score of the telescoping progress returns x PROGRESS_TURN_LAMBDA
                                    0.30, clipped to +-PROGRESS_TURN_CLIP 2.0
                               stage_c: clip(PROGRESS_TURN_LAMBDA 0.45 x dp_turn, +-min(0.30, PROGRESS_TURN_CLIP 0.30))
  clamp of the section-6c sum  per turn, stage_ab: max(-0.40, x); stage_c: max(-0.40, min(0.15, x))      section 6c
  critic / exploration terms   no value critic (the release ran without one; the code path is
                               removed), so EXPLORE_DV_* have no effect                         sections 5, 7

Per-token weighting and masks (dataset section 7-7b; trainer loss)
  action / think tokens        ACTION_TOKEN_WEIGHT 3.0 after </think>, THINK_TOKEN_WEIGHT 1.0,
                               mean-normalized to 1 per chain                                    section 7a
  zero-centering               STRICT_ZERO_CENTER_TOKENS 1 (token-weighted, batch level)         section 7b
  masks                        sequences over MAX_SEQ_LEN 92000/92000/96000 are masked; turns cut at
                               max_tokens stay trainable (NO_LOSS_MASK_TRUNCATED_TURNS 1)
  policy loss                  IcePop importance ratio in [0.5, ICEPOP_HIGH 2.0], no KL (KL_REF_COEF 0)
                               actor/fsdp2_actor.py
"""
