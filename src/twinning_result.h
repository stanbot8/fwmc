#ifndef FWMC_TWINNING_RESULT_H_
#define FWMC_TWINNING_RESULT_H_

// Results and success criteria for the neural twinning experiment.

namespace mechabrain {

// Results from the full twinning experiment.
struct TwinningResult {
  // Learning validation (pre-replacement)
  float pre_learning_index = 0.0f;     // CS+ response change from conditioning
  int pre_cs_plus_spikes = 0;          // MBON spikes to CS+ after training
  int pre_cs_minus_spikes = 0;         // MBON spikes to CS- after training
  int baseline_cs_plus_spikes = 0;     // MBON spikes to CS+ before training
  float pre_approach = 0.0f;           // motor approach drive to CS+

  // Bridge metrics
  float shadow_correlation = 0.0f;     // spike correlation during shadow phase
  int total_resyncs = 0;

  // Replacement progress
  float replacement_fraction = 0.0f;   // fraction of neurons in kReplaced state
  int neurons_monitored = 0;
  int neurons_bridged = 0;
  int neurons_replaced = 0;

  // Post-replacement behavioral test (THE key metric)
  int post_cs_plus_spikes = 0;         // MBON spikes to CS+ after replacement
  int post_cs_minus_spikes = 0;
  float post_approach = 0.0f;

  // Behavioral continuity: how well the replaced circuit preserves
  // the trained CS+ response. Measured as ratio of post-replacement
  // to pre-replacement MBON response to CS+.
  // >0.5 = substantial preservation, >0.8 = excellent continuity.
  float behavioral_continuity = 0.0f;

  // Ablation recovery
  int ablation_cs_plus_spikes = 0;
  float ablation_continuity = 0.0f;
  int neurons_ablated = 0;

  // Timing
  double elapsed_seconds = 0.0;

  // Success criteria:
  // 1. Learning happened (CS+ response increased from baseline)
  // 2. Behavioral continuity > 0.3 (digital twin preserves >30% of response)
  // 3. Bridge ran without crashing
  // Continuity is only evidence of anything if some neurons were actually replaced. The post-replacement
  // test reruns the same trained model, so with nothing replaced it is 1.0 by construction.
  bool passed() const {
    return pre_learning_index > 0.05f &&
           neurons_replaced > 0 &&
           behavioral_continuity > 0.3f &&
           elapsed_seconds > 0.0;
  }

  bool excellent() const {
    return passed() && behavioral_continuity > 0.7f && post_cs_plus_spikes > 100;
  }
};

}  // namespace mechabrain

#endif  // FWMC_TWINNING_RESULT_H_
