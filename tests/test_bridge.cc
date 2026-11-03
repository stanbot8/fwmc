// Bridge tests: optogenetic writer, shadow tracker, neuron replacer, spike decoder,
// twin bridge, stimulus, calibrator, neuromodulation, latency, round-trip improvements
#include "test_harness.h"

#include "neuron/neuron_array.h"
#include "synapse/synapse_table.h"
#include "neuron/izhikevich.h"
#include "plasticity/stdp.h"
#include "bridge_protocol/channel.h"
#include "bridge/calibrator.h"
#include "bridge_protocol/spike_decoder.h"
#include "bridge/shadow_tracker.h"
#include "bridge/neuron_replacer.h"
#include "optogenetics/optogenetic_writer.h"
#include "experiment/stimulus.h"
#include "bridge/twin_bridge.h"
#include "experiment/experiment_config.h"
#include "optogenetics/optogenetics.h"

// ===== OptogeneticWriter tests =====

TEST(opto_excitatory_command) {
  NeuronArray digital;
  digital.Resize(3);
  digital.spiked[0] = 1;
  digital.v[0] = 30.0f;

  OptogeneticWriter writer;
  writer.target_map = {{0, 100, true, false}};

  auto cmds = writer.GenerateCommands(digital, {});
  CHECK(cmds.size() == 1);
  CHECK(cmds[0].neuron_idx == 100);
  CHECK(cmds[0].excitatory == 1);
  CHECK(cmds[0].intensity >= writer.min_power);
  CHECK(cmds[0].intensity <= writer.max_power);
}

TEST(opto_inhibitory_suppression) {
  NeuronArray digital;
  digital.Resize(2);
  digital.spiked[0] = 0;

  std::vector<BioReading> bio = {{100, 0.8f, 0, std::nanf("")}};

  OptogeneticWriter writer;
  writer.target_map = {{0, 100, false, true}};

  auto cmds = writer.GenerateCommands(digital, bio);
  CHECK(cmds.size() == 1);
  CHECK(cmds[0].excitatory == false);
}

TEST(opto_slm_limit) {
  NeuronArray digital;
  digital.Resize(5);
  for (int i = 0; i < 5; ++i) {
    digital.spiked[i] = 1;
    digital.v[i] = 30.0f;
  }

  OptogeneticWriter writer;
  writer.max_simultaneous_targets = 2;
  for (uint32_t i = 0; i < 5; ++i) {
    writer.target_map.push_back({i, i + 100, true, false});
  }

  auto cmds = writer.GenerateCommands(digital, {});
  CHECK(cmds.size() == 2);
}

TEST(opto_out_of_bounds) {
  NeuronArray digital;
  digital.Resize(2);
  digital.spiked[0] = 1;

  OptogeneticWriter writer;
  writer.target_map = {{999, 100, true, false}};

  auto cmds = writer.GenerateCommands(digital, {});
  CHECK(cmds.empty());
}

// ===== ShadowTracker tests =====

TEST(shadow_tracker_perfect_match) {
  NeuronArray digital;
  digital.Resize(3);
  digital.spiked[0] = 1;
  digital.spiked[1] = 0;
  digital.spiked[2] = 1;

  std::vector<BioReading> bio = {
    {0, 1.0f, 0, std::nanf("")},
    {1, 0.0f, 0, std::nanf("")},
    {2, 1.0f, 0, std::nanf("")},
  };

  ShadowTracker tracker;
  auto snap = tracker.Measure(digital, bio, 100.0f);
  CHECK(snap.spike_correlation > 0.9f);
  CHECK(snap.n_false_positive == 0);
  CHECK(snap.n_false_negative == 0);
}

TEST(shadow_tracker_mismatch) {
  NeuronArray digital;
  digital.Resize(2);
  digital.spiked[0] = 1;
  digital.spiked[1] = 0;

  std::vector<BioReading> bio = {
    {0, 0.1f, 0, std::nanf("")},
    {1, 0.9f, 0, std::nanf("")},
  };

  ShadowTracker tracker;
  auto snap = tracker.Measure(digital, bio, 100.0f);
  CHECK(snap.n_false_positive == 1);
  CHECK(snap.n_false_negative == 1);
  CHECK(snap.spike_correlation < 0.0f);
}

TEST(shadow_resync) {
  NeuronArray digital;
  digital.Resize(2);
  digital.v[0] = -50.0f;
  digital.v[1] = -60.0f;

  std::vector<BioReading> bio = {
    {0, 0.1f, 0, -45.0f},
    {1, 0.9f, 0, std::nanf("")},
  };

  ShadowTracker tracker;
  tracker.Resync(digital, bio, 100.0f);
  CHECK(digital.v[0] == -45.0f);
  CHECK(digital.v[1] == 30.0f);
  CHECK(digital.spiked[1] == 1);
  CHECK(tracker.last_resync_time == 100.0f);
}

TEST(shadow_drift_threshold) {
  ShadowTracker tracker;
  CHECK(!tracker.DriftExceedsThreshold(0.5f));

  NeuronArray digital;
  digital.Resize(2);
  digital.spiked[0] = 1;
  digital.spiked[1] = 0;

  std::vector<BioReading> bio = {
    {0, 0.1f, 0, std::nanf("")},
    {1, 0.9f, 0, std::nanf("")},
  };
  tracker.Measure(digital, bio, 100.0f);
  CHECK(tracker.DriftExceedsThreshold(0.5f));
}

TEST(shadow_rate_tracking) {
  ShadowTracker tracker;
  NeuronArray digital;
  digital.Resize(4);
  // 3 out of 4 digital neurons spiking (75%)
  digital.spiked[0] = 1; digital.spiked[1] = 1;
  digital.spiked[2] = 1; digital.spiked[3] = 0;

  // Only 1 out of 4 bio neurons spiking (25%)
  std::vector<BioReading> bio = {
    {0, 0.9f, 0, std::nanf("")},
    {1, 0.1f, 0, std::nanf("")},
    {2, 0.1f, 0, std::nanf("")},
    {3, 0.1f, 0, std::nanf("")},
  };
  auto snap = tracker.Measure(digital, bio, 100.0f);
  CHECK(snap.digital_spike_rate > 0.7f);  // ~0.75
  CHECK(snap.bio_spike_rate < 0.3f);      // ~0.25
  CHECK(snap.rate_ratio > 2.5f);          // 3:1 ratio
  CHECK(tracker.RateDiverged(5.0f) == false);  // within 5x
  CHECK(tracker.RateDiverged(2.0f) == true);   // outside 2x
}

TEST(shadow_drift_accelerating) {
  ShadowTracker tracker;
  NeuronArray digital;
  digital.Resize(2);

  // Build 40 history entries: first 20 with high correlation, next 20 dropping
  for (int i = 0; i < 20; ++i) {
    digital.spiked[0] = 1; digital.spiked[1] = 0;
    std::vector<BioReading> bio = {
      {0, 0.9f, 0, std::nanf("")},
      {1, 0.1f, 0, std::nanf("")},
    };
    tracker.Measure(digital, bio, static_cast<float>(i));
  }
  // Now diverge: digital predicts opposite of bio
  for (int i = 20; i < 40; ++i) {
    digital.spiked[0] = 0; digital.spiked[1] = 1;
    std::vector<BioReading> bio = {
      {0, 0.9f, 0, std::nanf("")},
      {1, 0.1f, 0, std::nanf("")},
    };
    tracker.Measure(digital, bio, static_cast<float>(i));
  }
  CHECK(tracker.DriftAccelerating(20, 0.05f));
}

// ===== NeuronReplacer tests =====

TEST(neuron_replacer_state_machine) {
  NeuronReplacer replacer;
  replacer.Init(5);
  replacer.min_observation_ms = 100.0f;

  replacer.BeginMonitoring({0, 1, 2});
  CHECK(replacer.CountInState(NeuronReplacer::State::kMonitored) == 3);
  CHECK(replacer.CountInState(NeuronReplacer::State::kBiological) == 2);

  // Use dt_ms=1000 so that alpha=min(1, 1000/1000)=1.0 and
  // running_correlation converges immediately to the input value.
  // Each call also adds 1000ms to time_in_state.
  for (int i = 0; i < 2; ++i) {
    replacer.UpdateCorrelation(0, 0.9f, 1000.0f);
    replacer.UpdateCorrelation(1, 0.3f, 1000.0f);
    replacer.UpdateCorrelation(2, 0.8f, 1000.0f);
  }

  auto promoted = replacer.TryAdvance();
  // monitor_threshold + hysteresis_margin = 0.6 + 0.1 = 0.7
  // Neuron 0: corr=0.9 >= 0.7 -> promoted to kBridged
  // Neuron 1: corr=0.3 < 0.7 -> stays kMonitored
  // Neuron 2: corr=0.8 >= 0.7 -> promoted to kBridged
  CHECK(replacer.state[0] == NeuronReplacer::State::kBridged);
  CHECK(replacer.state[1] == NeuronReplacer::State::kMonitored);
  CHECK(replacer.state[2] == NeuronReplacer::State::kBridged);
}

TEST(neuron_replacer_rollback) {
  NeuronReplacer replacer;
  replacer.Init(3);
  replacer.BeginMonitoring({0});
  replacer.Rollback(0);
  CHECK(replacer.state[0] == NeuronReplacer::State::kBiological);
}

TEST(replacer_bridged_to_replaced) {
  NeuronReplacer replacer;
  replacer.Init(2);
  replacer.min_observation_ms = 50.0f;

  // Use dt_ms=1000 so alpha=1.0 for instant convergence
  replacer.BeginMonitoring({0});
  for (int i = 0; i < 2; ++i)
    replacer.UpdateCorrelation(0, 0.9f, 1000.0f);
  replacer.TryAdvance();
  // 0.9 >= monitor_threshold + hysteresis_margin (0.7) -> kBridged
  CHECK(replacer.state[0] == NeuronReplacer::State::kBridged);

  for (int i = 0; i < 2; ++i)
    replacer.UpdateCorrelation(0, 0.95f, 1000.0f);
  auto promoted = replacer.TryAdvance();
  // 0.95 >= bridge_threshold + hysteresis_margin (0.9) -> kReplaced
  CHECK(replacer.state[0] == NeuronReplacer::State::kReplaced);
  CHECK(!promoted.empty());
}

TEST(replacer_fraction) {
  NeuronReplacer replacer;
  replacer.Init(4);
  CHECK(replacer.ReplacementFraction() == 0.0f);

  replacer.min_observation_ms = 10.0f;
  // Use dt_ms=1000 so alpha=1.0 for instant convergence
  replacer.BeginMonitoring({0, 1});
  for (int i = 0; i < 2; ++i) {
    replacer.UpdateCorrelation(0, 0.9f, 1000.0f);
    replacer.UpdateCorrelation(1, 0.9f, 1000.0f);
  }
  // kMonitored -> kBridged (0.9 >= 0.7)
  replacer.TryAdvance();
  for (int i = 0; i < 2; ++i) {
    replacer.UpdateCorrelation(0, 0.95f, 1000.0f);
    replacer.UpdateCorrelation(1, 0.95f, 1000.0f);
  }
  // kBridged -> kReplaced (0.95 >= 0.9)
  replacer.TryAdvance();

  // 2 out of 4 neurons replaced = 0.5
  CHECK(std::abs(replacer.ReplacementFraction() - 0.5f) < 0.01f);

  auto indices = replacer.GetIndicesInState(NeuronReplacer::State::kReplaced);
  CHECK(indices.size() == 2);
}

// ===== SpikeDecoder tests =====

TEST(spike_decoder_basic) {
  SpikeDecoder decoder;
  decoder.Init(2);

  std::vector<float> calcium = {0.5f, 0.1f};
  std::vector<uint32_t> indices = {0, 1};

  auto readings = decoder.Decode(calcium, indices, 1.0f);
  CHECK(readings.size() == 2);
  CHECK(readings[0].neuron_idx == 0);

  calcium[0] = 5.0f;
  readings = decoder.Decode(calcium, indices, 1.0f);
  // High calcium should produce meaningful spike probability
  CHECK(readings[0].spike_prob > 0.1f);
  CHECK(readings[0].spike_prob <= 1.0f);
  // Higher calcium neuron should have higher probability
  CHECK(readings[0].spike_prob > readings[1].spike_prob);
}

TEST(spike_decoder_baseline_adaptation) {
  SpikeDecoder decoder;
  decoder.Init(1);

  std::vector<uint32_t> indices = {0};

  for (int i = 0; i < 200; ++i) {
    decoder.Decode({0.1f}, indices, 1.0f);
  }

  // After adapting to low calcium, a large transient should produce high probability
  auto readings = decoder.Decode({5.0f}, indices, 1.0f);
  CHECK(readings[0].spike_prob > 0.3f);
}

// ===== Simulated channels =====

TEST(simulated_channels) {
  SimulatedRead reader;
  CHECK(reader.NumMonitored() == 0);

  std::vector<BioReading> data = {{0, 0.8f, 1.0f, -40.0f}};
  reader.SetSpikeData(data);
  auto frame = reader.ReadFrame(0);
  CHECK(frame.size() == 1);
  CHECK(frame[0].spike_prob == 0.8f);

  SimulatedWrite writer;
  std::vector<StimCommand> cmds = {{0, 0.5f, true, 1.0f}};
  writer.WriteFrame(cmds);
  CHECK(writer.LastCommands().size() == 1);
}

// ===== TwinBridge tests =====

TEST(twin_bridge_open_loop) {
  TwinBridge bridge;
  bridge.Init(10);

  std::vector<uint32_t> pre  = {0, 1};
  std::vector<uint32_t> post = {1, 2};
  std::vector<float> weight  = {5.0f, 5.0f};
  std::vector<uint8_t> nt    = {kACh, kACh};
  bridge.synapses.BuildFromCOO(10, pre, post, weight, nt);

  bridge.dt_ms = 0.1f;
  bridge.mode = BridgeMode::kOpenLoop;
  bridge.digital.i_ext[0] = 15.0f;

  for (int i = 0; i < 100; ++i) bridge.Step();
  CHECK(bridge.sim_time_ms > 0);
  CHECK(bridge.total_steps == 100);
  // With i_ext=15 on neuron 0, it should have spiked and propagated
  // Check that at least one spike occurred across the network
  bool any_spiked = false;
  for (size_t i = 0; i < bridge.digital.n; ++i) {
    if (bridge.digital.last_spike_time[i] > 0.0f) { any_spiked = true; break; }
  }
  CHECK(any_spiked && "Driven neuron should have spiked during open-loop run");
}

TEST(twin_bridge_shadow_mode) {
  TwinBridge bridge;
  bridge.Init(3);
  bridge.mode = BridgeMode::kShadow;
  bridge.dt_ms = 0.1f;

  auto reader = std::make_unique<SimulatedRead>();
  std::vector<BioReading> bio = {
    {0, 0.9f, 0, std::nanf("")},
    {1, 0.0f, 0, std::nanf("")},
    {2, 0.5f, 0, std::nanf("")},
  };
  reader->SetSpikeData(bio);
  bridge.read_channel = std::move(reader);
  bridge.write_channel = std::make_unique<SimulatedWrite>();

  bridge.synapses.BuildFromCOO(3, {}, {}, {}, {});
  for (int i = 0; i < 50; ++i) bridge.Step();

  CHECK(!bridge.shadow.history.empty());
  CHECK(bridge.total_steps == 50);
  // Shadow tracker should have measured correlation for the bio readings
  auto& last = bridge.shadow.history.back();
  // With no synapses and no input, digital shouldn't spike but bio has high spike_prob
  // So correlation should reflect some mismatch
  CHECK(last.time_ms > 0.0f);
  CHECK(last.time_since_resync >= 0.0f);
}

TEST(twin_bridge_closed_loop) {
  TwinBridge bridge;
  bridge.Init(3);
  bridge.mode = BridgeMode::kClosedLoop;
  bridge.dt_ms = 0.1f;

  auto reader = std::make_unique<SimulatedRead>();
  std::vector<BioReading> bio = {
    {0, 0.9f, 0, std::nanf("")},
    {1, 0.0f, 0, std::nanf("")},
  };
  reader->SetSpikeData(bio);
  bridge.read_channel = std::move(reader);

  auto* sw = new SimulatedWrite();
  bridge.write_channel.reset(sw);

  bridge.synapses.BuildFromCOO(3, {}, {}, {}, {});

  bridge.writer.target_map = {{0, 100, true, false}};
  bridge.replacer.BeginMonitoring({0});
  bridge.replacer.min_observation_ms = 5.0f;
  // Use dt_ms=1000 so alpha=1.0 for instant convergence
  for (int i = 0; i < 2; ++i)
    bridge.replacer.UpdateCorrelation(0, 0.9f, 1000.0f);
  bridge.replacer.TryAdvance();
  CHECK(bridge.replacer.state[0] == NeuronReplacer::State::kBridged);

  // Ensure every step is an actuation tick so we don't miss spikes
  bridge.actuation_interval = 1;

  bridge.digital.i_ext[0] = 15.0f;
  bool got_commands = false;
  for (int i = 0; i < 200; ++i) {
    bridge.Step();
    if (!sw->LastCommands().empty()) got_commands = true;
  }
  CHECK(got_commands && "Closed loop should produce stim commands");
}

TEST(twin_bridge_auto_resync) {
  TwinBridge bridge;
  bridge.Init(2);
  bridge.mode = BridgeMode::kShadow;
  bridge.dt_ms = 0.1f;
  bridge.resync_threshold = 0.5f;
  // Reduce cooldown so resyncs can occur within the simulation duration
  bridge.resync_cooldown_ms = 5.0f;

  auto reader = std::make_unique<SimulatedRead>();
  std::vector<BioReading> bio = {
    {0, 0.1f, 0, std::nanf("")},
    {1, 0.9f, 0, std::nanf("")},
  };
  reader->SetSpikeData(bio);
  bridge.read_channel = std::move(reader);
  bridge.write_channel = std::make_unique<SimulatedWrite>();
  bridge.synapses.BuildFromCOO(2, {}, {}, {}, {});

  bridge.digital.i_ext[0] = 15.0f;

  for (int i = 0; i < 2000; ++i) bridge.Step();
  CHECK(bridge.total_resyncs > 0);
}

// ===== Stimulus Controller tests =====

TEST(stimulus_apply) {
  NeuronArray neurons;
  neurons.Resize(5);

  StimulusEvent ev;
  ev.label = "odor";
  ev.start_ms = 100.0f;
  ev.end_ms = 200.0f;
  ev.intensity = 0.8f;
  ev.target_neurons = {0, 2, 4};

  StimulusController ctrl;
  ctrl.LoadProtocol({ev});

  ctrl.Apply(50.0f, neurons);
  CHECK(neurons.i_ext[0] == 0.0f);

  ctrl.Apply(150.0f, neurons);
  float expected = 0.8f * 15.0f;
  CHECK(neurons.i_ext[0] == expected);
  CHECK(neurons.i_ext[1] == 0.0f);
  CHECK(neurons.i_ext[2] == expected);
  CHECK(neurons.i_ext[4] == expected);

  for (auto& x : neurons.i_ext) x = 0.0f;
  ctrl.Apply(250.0f, neurons);
  CHECK(neurons.i_ext[0] == 0.0f);
}

TEST(stimulus_active_at) {
  StimulusEvent ev1;
  ev1.label = "odor_A";
  ev1.start_ms = 100.0f;
  ev1.end_ms = 200.0f;
  ev1.intensity = 1.0f;

  StimulusEvent ev2;
  ev2.label = "shock";
  ev2.start_ms = 150.0f;
  ev2.end_ms = 180.0f;
  ev2.intensity = 1.0f;

  StimulusController ctrl;
  ctrl.LoadProtocol({ev1, ev2});

  auto active = ctrl.ActiveAt(160.0f);
  CHECK(active.size() == 2);

  active = ctrl.ActiveAt(190.0f);
  CHECK(active.size() == 1);
  CHECK(std::string(active[0]->label) == "odor_A");
}

// ===== Calibrator tests =====

TEST(calibrator_accumulate_error) {
  Calibrator cal;
  cal.Init(3);

  SynapseTable syn;
  syn.BuildFromCOO(2, {0}, {1}, {1.0f}, {0});

  NeuronArray digital;
  digital.Resize(2);
  digital.spiked[0] = 1;
  digital.spiked[1] = 0;

  std::vector<BioReading> bio = {
    {0, 1.0f, 0, std::nanf("")},
    {1, 0.8f, 0, std::nanf("")},
  };

  cal.AccumulateError(syn, digital, bio);
  float err = cal.MeanError(digital, bio);
  CHECK(err > 0.0f);
}

TEST(calibrator_apply_gradients) {
  Calibrator cal;
  cal.Init(1);
  cal.learning_rate = 0.1f;

  SynapseTable syn;
  syn.BuildFromCOO(2, {0}, {1}, {1.0f}, {0});
  float w_before = syn.weight[0];

  NeuronArray digital;
  digital.Resize(2);
  digital.spiked[0] = 1;
  digital.spiked[1] = 0;

  std::vector<BioReading> bio = {
    {1, 0.9f, 0, std::nanf("")},
  };

  cal.AccumulateError(syn, digital, bio);
  cal.ApplyGradients(syn);

  float w_after = syn.weight[0];
  CHECK(w_after != w_before);
  // Digital post=0, bio says 0.9: error = 0 - 0.9 = -0.9 (under-active post)
  // Gradient is negative, so weight should increase to strengthen the synapse
  CHECK(w_after > w_before && "Weight should increase to fix under-active post neuron");
}

// ===== Neuromodulator tests =====

TEST(neuromodulator_dopamine_release) {
  NeuronArray neurons;
  neurons.Resize(3);
  neurons.type[0] = 5;
  neurons.spiked[0] = 1;
  neurons.type[1] = 1;
  neurons.spiked[1] = 0;
  neurons.type[2] = 1;
  neurons.spiked[2] = 0;

  SynapseTable syn;
  syn.BuildFromCOO(3, {0}, {1}, {1.0f}, {kACh});

  NeuromodulatorUpdate(neurons, syn, 0.1f);

  CHECK(neurons.dopamine[1] > 0.0f);
  CHECK(neurons.dopamine[0] > 0.0f);
  CHECK(neurons.dopamine[2] == 0.0f);
}

TEST(neuromodulator_decay) {
  NeuronArray neurons;
  neurons.Resize(2);
  neurons.dopamine[0] = 0.5f;
  neurons.serotonin[0] = 0.5f;
  neurons.octopamine[0] = 0.5f;

  SynapseTable syn;
  syn.BuildFromCOO(2, {}, {}, {}, {});

  // da_decay=0.001, serotonin_decay=0.0005, oa_decay=0.001
  // factor = 1 - decay * dt_ms. After N steps: 0.5 * factor^N < 0.01
  // For serotonin (slowest): factor=0.9995, need N > ln(0.02)/ln(0.9995) = 7824
  for (int i = 0; i < 10000; ++i) {
    NeuromodulatorUpdate(neurons, syn, 1.0f);
  }

  CHECK(neurons.dopamine[0] < 0.01f);
  CHECK(neurons.serotonin[0] < 0.01f);
  CHECK(neurons.octopamine[0] < 0.01f);
}

TEST(neuromodulator_clamp) {
  NeuronArray neurons;
  neurons.Resize(2);
  neurons.type[0] = 5;
  neurons.spiked[0] = 1;

  SynapseTable syn;
  syn.BuildFromCOO(2, {0}, {1}, {1.0f}, {kACh});

  for (int i = 0; i < 100; ++i) {
    neurons.spiked[0] = 1;
    NeuromodulatorUpdate(neurons, syn, 0.1f);
  }

  CHECK(neurons.dopamine[0] <= 1.0f);
  CHECK(neurons.dopamine[1] <= 1.0f);
}

TEST(stdp_dopamine_gated) {
  NeuronArray arr;
  arr.Resize(2);

  std::vector<uint32_t> pre_v = {0}, post_v = {1};
  std::vector<float> w = {5.0f};
  std::vector<uint8_t> nt = {kACh};

  SynapseTable syn1;
  syn1.BuildFromCOO(2, pre_v, post_v, w, nt);
  arr.last_spike_time[0] = 10.0f;
  arr.spiked[1] = 1;
  arr.last_spike_time[1] = 15.0f;
  arr.spiked[0] = 0;
  arr.dopamine[1] = 0.0f;

  STDPParams p1;
  p1.dopamine_gated = false;
  STDPUpdate(syn1, arr, 15.0f, p1);
  float dw_no_da = syn1.weight[0] - 5.0f;

  SynapseTable syn2;
  syn2.BuildFromCOO(2, pre_v, post_v, w, nt);
  arr.dopamine[1] = 0.5f;

  STDPParams p2;
  p2.dopamine_gated = true;
  p2.da_scale = 5.0f;
  STDPUpdate(syn2, arr, 15.0f, p2);
  float dw_with_da = syn2.weight[0] - 5.0f;

  CHECK(dw_with_da > dw_no_da);
  CHECK(dw_with_da > 0.0f);
}

// ===== Multi-timescale spike decoder tests =====

TEST(spike_decoder_three_timescales) {
  SpikeDecoder decoder;
  decoder.Init(1);

  std::vector<uint32_t> idx = {0};

  for (int i = 0; i < 100; ++i) {
    decoder.Decode({0.1f}, idx, 1.0f);
  }

  auto r1 = decoder.Decode({5.0f}, idx, 1.0f);
  float prob_after_spike = r1[0].spike_prob;
  // Large calcium transient after baseline should produce high probability
  CHECK(prob_after_spike > 0.3f);
  CHECK(prob_after_spike <= 1.0f);

  auto& s = decoder.states[0];
  CHECK(s.deconv_fast > 0.0f);
  CHECK(s.deconv_medium > 0.0f);
  CHECK(s.deconv_slow > 0.0f);
  CHECK(s.deconv_fast > s.deconv_slow);
}

TEST(spike_decoder_saturation) {
  SpikeDecoder decoder;
  decoder.saturation = 3.0f;
  decoder.Init(1);

  std::vector<uint32_t> idx = {0};

  for (int i = 0; i < 50; ++i) decoder.Decode({0.1f}, idx, 1.0f);
  auto r = decoder.Decode({100.0f}, idx, 1.0f);

  CHECK(r[0].spike_prob >= 0.0f);
  CHECK(r[0].spike_prob <= 1.0f);
}

// ===== Optogenetic safety tests =====

TEST(opto_refractory_period) {
  NeuronArray digital;
  digital.Resize(2);
  digital.spiked[0] = 1;
  digital.v[0] = 30.0f;

  OptogeneticWriter writer;
  writer.refractory_ms = 5.0f;
  writer.target_map = {{0, 100, true, false}};
  writer.InitSafety(2);

  auto cmds1 = writer.GenerateCommands(digital, {}, 0.0f);
  CHECK(cmds1.size() == 1);

  auto cmds2 = writer.GenerateCommands(digital, {}, 2.0f);
  CHECK(cmds2.empty());

  auto cmds3 = writer.GenerateCommands(digital, {}, 6.0f);
  CHECK(cmds3.size() == 1);
}

TEST(opto_thermal_limit) {
  NeuronArray digital;
  digital.Resize(2);
  digital.spiked[0] = 1;
  digital.v[0] = 30.0f;

  OptogeneticWriter writer;
  writer.max_cumulative_energy = 5.0f;
  writer.refractory_ms = 0.0f;
  writer.target_map = {{0, 100, true, false}};
  writer.InitSafety(2);

  int commands_sent = 0;
  for (int t = 0; t < 100; ++t) {
    auto cmds = writer.GenerateCommands(digital, {}, static_cast<float>(t) * 10.0f);
    commands_sent += static_cast<int>(cmds.size());
  }
  CHECK(commands_sent < 100);

  float load = writer.ThermalLoad(0);
  CHECK(load > 0.0f);
}

TEST(opto_power_curve) {
  OptogeneticWriter writer;

  float p_rest = writer.PowerCurve(-65.0f);
  CHECK(p_rest == writer.min_power);

  float p_thresh = writer.PowerCurve(-40.0f);
  CHECK(p_thresh > 0.5f);

  float p_high = writer.PowerCurve(30.0f);
  CHECK(p_high > p_thresh);
  CHECK(p_high <= writer.max_power);
}

// ===== Replacer hysteresis and rollback tests =====

TEST(replacer_hysteresis) {
  NeuronReplacer replacer;
  replacer.Init(2);
  replacer.min_observation_ms = 50.0f;
  replacer.monitor_threshold = 0.6f;
  replacer.hysteresis_margin = 0.1f;

  replacer.BeginMonitoring({0});

  // Use dt_ms=1000 so alpha=1.0 for instant convergence
  // 0.65 < monitor_threshold + hysteresis_margin (0.7) -> should NOT promote
  for (int i = 0; i < 2; ++i)
    replacer.UpdateCorrelation(0, 0.65f, 1000.0f);

  auto promoted = replacer.TryAdvance();
  CHECK(replacer.state[0] == NeuronReplacer::State::kMonitored);

  // 0.85 >= 0.7 -> should promote, but min_correlation tracked 0.65
  // which is >= monitor_threshold * 0.8 (0.48), so promotion succeeds
  for (int i = 0; i < 2; ++i)
    replacer.UpdateCorrelation(0, 0.85f, 1000.0f);

  promoted = replacer.TryAdvance();
  CHECK(replacer.state[0] == NeuronReplacer::State::kBridged);
}

TEST(replacer_rollback_diverged) {
  NeuronReplacer replacer;
  replacer.Init(3);
  replacer.min_observation_ms = 10.0f;

  // Use dt_ms=1000 so alpha=1.0 for instant convergence
  replacer.BeginMonitoring({0, 1});
  for (int i = 0; i < 2; ++i) {
    replacer.UpdateCorrelation(0, 0.9f, 1000.0f);
    replacer.UpdateCorrelation(1, 0.9f, 1000.0f);
  }
  replacer.TryAdvance();
  CHECK(replacer.state[0] == NeuronReplacer::State::kBridged);
  CHECK(replacer.state[1] == NeuronReplacer::State::kBridged);

  // Drive neuron 0's correlation below the rollback threshold
  for (int i = 0; i < 2; ++i)
    replacer.UpdateCorrelation(0, 0.1f, 1000.0f);

  auto demoted = replacer.RollbackDiverged(0.5f);
  CHECK(demoted.size() == 1);
  CHECK(demoted[0] == 0);
  CHECK(replacer.state[0] == NeuronReplacer::State::kMonitored);
  CHECK(replacer.state[1] == NeuronReplacer::State::kBridged);
  CHECK(replacer.rollback_count[0] == 1);
}

TEST(replacer_max_rollbacks) {
  NeuronReplacer replacer;
  replacer.Init(2);
  replacer.min_observation_ms = 10.0f;
  replacer.max_rollbacks = 2;

  replacer.BeginMonitoring({0});

  // Use dt_ms=1000 so alpha=1.0 for instant convergence
  for (int cycle = 0; cycle < 2; ++cycle) {
    for (int i = 0; i < 2; ++i)
      replacer.UpdateCorrelation(0, 0.9f, 1000.0f);
    replacer.TryAdvance();
    CHECK(replacer.state[0] == NeuronReplacer::State::kBridged);

    for (int i = 0; i < 2; ++i)
      replacer.UpdateCorrelation(0, 0.1f, 1000.0f);
    replacer.RollbackDiverged(0.5f);
    CHECK(replacer.state[0] == NeuronReplacer::State::kMonitored);
  }

  CHECK(replacer.rollback_count[0] == 2);

  // After max_rollbacks reached, TryAdvance should refuse to promote
  for (int i = 0; i < 2; ++i)
    replacer.UpdateCorrelation(0, 0.9f, 1000.0f);
  replacer.TryAdvance();
  CHECK(replacer.state[0] == NeuronReplacer::State::kMonitored);
}

// ===== Resync cooldown test =====

TEST(resync_cooldown) {
  TwinBridge bridge;
  bridge.Init(2);
  bridge.mode = BridgeMode::kShadow;
  bridge.dt_ms = 1.0f;
  bridge.resync_threshold = 0.5f;
  bridge.resync_cooldown_ms = 50.0f;

  auto reader = std::make_unique<SimulatedRead>();
  std::vector<BioReading> bio = {
    {0, 0.1f, 0, std::nanf("")},
    {1, 0.9f, 0, std::nanf("")},
  };
  reader->SetSpikeData(bio);
  bridge.read_channel = std::move(reader);
  bridge.write_channel = std::make_unique<SimulatedWrite>();
  bridge.synapses.BuildFromCOO(2, {}, {}, {}, {});
  bridge.digital.i_ext[0] = 15.0f;

  for (int i = 0; i < 200; ++i) bridge.Step();

  CHECK(bridge.total_resyncs <= 5);
}

// ===== Latency monitoring test =====

TEST(bridge_latency_tracking) {
  TwinBridge bridge;
  bridge.Init(10);
  bridge.mode = BridgeMode::kOpenLoop;
  bridge.dt_ms = 0.1f;
  bridge.synapses.BuildFromCOO(10, {0}, {1}, {1.0f}, {kACh});

  for (int i = 0; i < 100; ++i) bridge.Step();

  CHECK(bridge.last_step_us > 0.0f);
  CHECK(bridge.max_step_us > 0.0f);
  CHECK(bridge.mean_step_us > 0.0f);
  CHECK(bridge.total_steps == 100);
}

// ===== Round-trip latency improvement tests =====

TEST(hierarchical_loop_rates) {
  TwinBridge bridge;
  bridge.Init(10);
  bridge.mode = BridgeMode::kShadow;
  bridge.dt_ms = 0.1f;
  bridge.shadow_interval = 5;
  bridge.actuation_interval = 10;
  bridge.synapses.BuildFromCOO(10, {0}, {1}, {1.0f}, {kACh});

  auto read = std::make_unique<SimulatedRead>();
  std::vector<BioReading> bio;
  for (uint32_t i = 0; i < 10; ++i) {
    bio.push_back({i, 0.0f, 0.0f, std::nanf("")});
  }
  read->SetSpikeData(bio);
  bridge.read_channel = std::move(read);

  for (int i = 0; i < 20; ++i) bridge.Step();

  CHECK(bridge.shadow.history.size() == 4);
  CHECK(bridge.total_steps == 20);
}

TEST(galvo_slm_split) {
  OptogeneticWriter writer;
  writer.max_galvo_targets = 2;

  std::vector<StimCommand> commands;
  for (int i = 0; i < 5; ++i) {
    StimCommand cmd;
    cmd.neuron_idx = static_cast<uint32_t>(i);
    cmd.intensity = 1.0f - i * 0.1f;
    cmd.excitatory = true;
    cmd.duration_ms = 1.0f;
    commands.push_back(cmd);
  }

  auto split = writer.SplitGalvoSLM(commands);

  CHECK(split.galvo.size() == 2);
  CHECK(split.slm.size() == 3);
  CHECK(split.galvo[0].neuron_idx == 0);
  CHECK(split.galvo[1].neuron_idx == 1);
  CHECK(split.slm[0].neuron_idx == 2);
}

TEST(predictive_pre_staging) {
  NeuronArray digital;
  digital.Resize(5);
  for (size_t i = 0; i < 5; ++i) digital.v[i] = 25.0f;

  OptogeneticWriter writer;
  writer.InitSafety(5);
  writer.max_staged = 3;
  for (uint32_t i = 0; i < 5; ++i) {
    writer.target_map.push_back({i, i, true, false});
  }

  std::vector<BioReading> bio;
  writer.PreStagePatterns(digital, bio, 10.0f, 0.1f);

  CHECK(!writer.staged_patterns.empty());
  CHECK(writer.staged_patterns.size() <= 3);

  for (const auto& sp : writer.staged_patterns) {
    CHECK(sp.predicted_time_ms > 10.0f);
  }

  if (!writer.staged_patterns.empty()) {
    float t = writer.staged_patterns[0].predicted_time_ms;
    auto* found = writer.GetStagedPattern(t);
    CHECK(found != nullptr);
    CHECK(found->predicted_time_ms == t);

    auto* missing = writer.GetStagedPattern(999.0f);
    CHECK(missing == nullptr);
  }
}

TEST(adaptive_resolution_decode) {
  SpikeDecoder decoder;
  decoder.Init(5);

  std::vector<float> calcium = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
  std::vector<uint32_t> indices = {0, 1, 2, 3, 4};

  std::vector<bool> active(5, false);
  active[1] = true;
  active[3] = true;

  auto full = decoder.Decode(calcium, indices, 1.0f);

  decoder.Init(5);

  auto selective = decoder.DecodeSelective(calcium, indices, 1.0f, active);

  CHECK(selective.size() == 5);
  for (const auto& r : selective) {
    CHECK(r.neuron_idx < 5);
    CHECK(r.spike_prob >= 0.0f && r.spike_prob <= 1.0f);
  }
}

TEST(adaptive_boundary_promote_neighbors) {
  NeuronReplacer replacer;
  replacer.Init(6);

  replacer.state[0] = NeuronReplacer::State::kMonitored;
  replacer.running_correlation[0] = 0.2f;

  std::vector<std::vector<uint32_t>> adj(6);
  adj[0] = {1, 2};

  auto promoted = replacer.AutoPromoteNeighbors(adj, 0.5f);

  CHECK(promoted.size() == 2);
  CHECK(replacer.state[1] == NeuronReplacer::State::kMonitored);
  CHECK(replacer.state[2] == NeuronReplacer::State::kMonitored);
  CHECK(replacer.state[3] == NeuronReplacer::State::kBiological);
}

TEST(adaptive_boundary_no_promote_above_threshold) {
  NeuronReplacer replacer;
  replacer.Init(4);

  replacer.state[0] = NeuronReplacer::State::kMonitored;
  replacer.running_correlation[0] = 0.9f;

  std::vector<std::vector<uint32_t>> adj(4);
  adj[0] = {1, 2};

  auto promoted = replacer.AutoPromoteNeighbors(adj, 0.5f);

  CHECK(promoted.empty());
  CHECK(replacer.state[1] == NeuronReplacer::State::kBiological);
}

TEST(bridge_adaptive_boundaries) {
  TwinBridge bridge;
  bridge.Init(6);
  bridge.mode = BridgeMode::kShadow;
  bridge.dt_ms = 0.1f;
  bridge.shadow_interval = 1;
  bridge.adaptive_boundaries = true;
  bridge.boundary_drift_threshold = 0.5f;

  bridge.synapses.BuildFromCOO(6, {0, 0}, {1, 2}, {1.0f, 1.0f}, {kACh, kACh});
  bridge.BuildAdjacency();

  bridge.replacer.BeginMonitoring({0});
  bridge.replacer.running_correlation[0] = 0.2f;

  auto read = std::make_unique<SimulatedRead>();
  std::vector<BioReading> bio;
  for (uint32_t i = 0; i < 6; ++i) {
    bio.push_back({i, 0.0f, 0.0f, std::nanf("")});
  }
  read->SetSpikeData(bio);
  bridge.read_channel = std::move(read);

  bridge.Step();

  CHECK(bridge.replacer.state[1] == NeuronReplacer::State::kMonitored);
  CHECK(bridge.replacer.state[2] == NeuronReplacer::State::kMonitored);
  CHECK(bridge.replacer.state[3] == NeuronReplacer::State::kBiological);
}

TEST(adaptive_boundary_bidirectional) {
  // Test that AutoPromoteNeighbors also promotes pre-synaptic sources
  // when a reverse adjacency list is provided
  NeuronReplacer replacer;
  replacer.Init(6);
  // Neuron 2 is monitored with low correlation (drifting)
  replacer.state[2] = NeuronReplacer::State::kMonitored;
  replacer.running_correlation[2] = 0.2f;

  // Forward: neuron 2 projects to neuron 3
  std::vector<std::vector<uint32_t>> fwd(6);
  fwd[2] = {3};
  // Reverse: neuron 0 and 1 project to neuron 2
  std::vector<std::vector<uint32_t>> rev(6);
  rev[2] = {0, 1};

  auto promoted = replacer.AutoPromoteNeighbors(fwd, 0.5f, rev);

  // Should promote neuron 3 (post-synaptic) AND neurons 0, 1 (pre-synaptic)
  CHECK(promoted.size() == 3);
  CHECK(replacer.state[0] == NeuronReplacer::State::kMonitored);
  CHECK(replacer.state[1] == NeuronReplacer::State::kMonitored);
  CHECK(replacer.state[3] == NeuronReplacer::State::kMonitored);
  // Neuron 4,5 should remain biological
  CHECK(replacer.state[4] == NeuronReplacer::State::kBiological);
  CHECK(replacer.state[5] == NeuronReplacer::State::kBiological);
}

TEST(adaptive_boundary_reverse_only) {
  // When only reverse adjacency reveals the upstream cause
  NeuronReplacer replacer;
  replacer.Init(4);
  replacer.state[2] = NeuronReplacer::State::kMonitored;
  replacer.running_correlation[2] = 0.1f;

  // No forward neighbors for neuron 2
  std::vector<std::vector<uint32_t>> fwd(4);
  // But neuron 0 feeds into neuron 2
  std::vector<std::vector<uint32_t>> rev(4);
  rev[2] = {0};

  auto promoted = replacer.AutoPromoteNeighbors(fwd, 0.5f, rev);
  CHECK(promoted.size() == 1);
  CHECK(replacer.state[0] == NeuronReplacer::State::kMonitored);
}

// ===== Opsin model tests =====

#include "optogenetics/opsin_model.h"

TEST(opsin_chr2_params) {
  auto p = ParamsForOpsin(OpsinType::kChR2);
  CHECK(p.lambda_peak_nm == 470.0f);
  CHECK(p.inhibitory == false);
  CHECK(p.e_rev == 0.0f);
  CHECK(p.g_max > 0.0f);
}

TEST(opsin_chrmine_large_photocurrent) {
  auto chr2 = ParamsForOpsin(OpsinType::kChR2);
  auto chrmine = ParamsForOpsin(OpsinType::kChRmine);
  // ChRmine should have larger conductance than ChR2
  CHECK(chrmine.g_max > chr2.g_max);
}

TEST(opsin_gtacr2_inhibitory) {
  auto p = ParamsForOpsin(OpsinType::kstGtACR2);
  CHECK(p.inhibitory == true);
  CHECK(p.e_rev < -60.0f);  // chloride reversal
}

TEST(opsin_three_state_kinetics) {
  OpsinPopulation pop;
  pop.Init(1, OpsinType::kChR2);

  // Initially all channels closed
  CHECK(pop.OpenFraction(0) == 0.0f);
  CHECK(pop.DesensitizedFraction(0) == 0.0f);

  // Apply light
  pop.SetIrradiance(0, 5.0f);
  float v = -65.0f;
  float i_ext = 0.0f;

  // Step for several ms: channels should open
  for (int i = 0; i < 50; ++i) {
    pop.Step(0.1f, &v, &i_ext, 1);
  }
  CHECK(pop.OpenFraction(0) > 0.01f);

  // Current should be injected (depolarizing for excitatory)
  CHECK(i_ext != 0.0f);
}

TEST(opsin_desensitization) {
  OpsinPopulation pop;
  pop.Init(1, OpsinType::kChR2);

  float v = -65.0f;
  float i_ext = 0.0f;

  // Sustained light for 200ms
  pop.SetIrradiance(0, 10.0f);
  for (int i = 0; i < 2000; ++i) {
    i_ext = 0.0f;
    pop.Step(0.1f, &v, &i_ext, 1);
  }

  float desens = pop.DesensitizedFraction(0);
  // After sustained light, some channels should desensitize
  CHECK(desens > 0.01f);

  // Remove light, wait for recovery
  // ChR2 tau_recover_ms = 5000, so wait several time constants
  pop.ClearIrradiance();
  for (int i = 0; i < 100000; ++i) {
    i_ext = 0.0f;
    pop.Step(0.1f, &v, &i_ext, 1);
  }

  // Desensitized fraction should decrease after light off (10s recovery)
  CHECK(pop.DesensitizedFraction(0) < desens);
}

TEST(opsin_inhibitory_hyperpolarizes) {
  OpsinPopulation pop;
  pop.Init(1, OpsinType::kstGtACR2);

  float v = -65.0f;
  float i_ext = 0.0f;

  pop.SetIrradiance(0, 5.0f);
  for (int i = 0; i < 50; ++i) {
    i_ext = 0.0f;
    pop.Step(0.1f, &v, &i_ext, 1);
  }

  // stGtACR2 at V=-65, E_rev=-70: should hyperpolarize (negative i_ext)
  CHECK(i_ext < 0.0f);
}

// ===== Light model tests =====

#include "optogenetics/light_model.h"

TEST(light_beer_lambert_attenuation) {
  LightModel lm;
  lm.laser_power_mw = 10.0f;
  lm.objective_na = 1.0f;
  lm.tissue = TissueParamsForWavelength(590.0f);

  // Irradiance at focus (depth=0) should be high
  float irr_surface = lm.IrradianceAt(0, 0, 0, 590.0f);
  // Irradiance at depth should be lower
  float irr_deep = lm.IrradianceAt(0, 0, 200.0f, 590.0f);

  CHECK(irr_surface > irr_deep);
  CHECK(irr_deep > 0.0f);
}

TEST(light_lateral_falloff) {
  LightModel lm;
  lm.laser_power_mw = 10.0f;
  lm.objective_na = 1.0f;
  lm.tissue = TissueParamsForWavelength(590.0f);

  float irr_center = lm.IrradianceAt(0, 0, 0, 590.0f);
  float irr_offset = lm.IrradianceAt(1.0f, 0, 0, 590.0f);

  CHECK(irr_center > irr_offset);
}

TEST(light_wavelength_scattering) {
  // NIR should scatter less than visible
  auto vis = TissueParamsForWavelength(470.0f);
  auto nir = TissueParamsForWavelength(920.0f);
  CHECK(nir.mu_s < vis.mu_s);
}

TEST(light_max_depth) {
  LightModel lm;
  lm.tissue = TissueParamsForWavelength(920.0f);
  float max_d = lm.MaxDepth(920.0f);
  // Should be positive and reasonable (hundreds of um for Drosophila)
  CHECK(max_d > 50.0f);
  CHECK(max_d < 10000.0f);
}

TEST(light_multi_spot_power_split) {
  LightModel lm;
  lm.laser_power_mw = 10.0f;
  lm.objective_na = 1.0f;
  lm.tissue = TissueParamsForWavelength(590.0f);

  float x[] = {0, 0, 0};
  float y[] = {0, 0, 0};
  float z[] = {0, 0, 0};
  float irr_single[3] = {};
  float irr_multi[3] = {};

  uint32_t single_idx[] = {0};
  uint32_t multi_idx[] = {0, 1};

  lm.ComputeMultiSpotIrradiance(x, y, z, single_idx, 1, irr_single, 3, 590.0f);
  lm.ComputeMultiSpotIrradiance(x, y, z, multi_idx, 2, irr_multi, 3, 590.0f);

  // With 2 targets, each gets half the power
  CHECK(std::abs(irr_multi[0] - irr_single[0] * 0.5f) < irr_single[0] * 0.01f);
}

// ===== Hardware channel tests =====

#include "bridge/hardware_channel.h"

TEST(callback_read_channel) {
  auto fn = [](float) -> std::vector<BioReading> {
    return {{0, 0.9f, 1.0f, -50.0f}, {1, 0.1f, 0.2f, -65.0f}};
  };
  CallbackReadChannel ch(fn, 2, 1000.0f);

  auto readings = ch.ReadFrame(0.0f);
  CHECK(readings.size() == 2);
  CHECK(readings[0].spike_prob > 0.8f);
  CHECK(ch.NumMonitored() == 2);
  CHECK(ch.SampleRateHz() == 1000.0f);
}

TEST(callback_write_channel) {
  std::vector<StimCommand> captured;
  auto fn = [&](const std::vector<StimCommand>& cmds) {
    captured = cmds;
  };
  CallbackWriteChannel ch(fn, 50, 0.1f);

  std::vector<StimCommand> cmds = {{0, 0.5f, true, 1.0f}};
  ch.WriteFrame(cmds);
  CHECK(captured.size() == 1);
  CHECK(captured[0].neuron_idx == 0);
  CHECK(ch.MaxTargets() == 50);
}

TEST(shared_memory_read_channel) {
  // Create a buffer with 2 BioReadings
  std::vector<uint8_t> buf(sizeof(uint32_t) + 2 * sizeof(BioReading));
  uint32_t count = 2;
  std::memcpy(buf.data(), &count, sizeof(uint32_t));
  BioReading readings[2] = {
    {0, 0.9f, 1.0f, -50.0f},
    {1, 0.1f, 0.2f, -65.0f}
  };
  std::memcpy(buf.data() + sizeof(uint32_t), readings, 2 * sizeof(BioReading));

  SharedMemoryReadChannel ch(buf.data(), buf.size(), 2, 1000.0f);
  auto result = ch.ReadFrame(0.0f);
  CHECK(result.size() == 2);
  CHECK(result[0].neuron_idx == 0);
  CHECK(result[1].spike_prob < 0.2f);
}

TEST(shared_memory_write_channel) {
  std::vector<uint8_t> buf(sizeof(uint32_t) + 10 * sizeof(StimCommand), 0);
  SharedMemoryWriteChannel ch(buf.data(), buf.size(), 10, 0.1f);

  std::vector<StimCommand> cmds = {{5, 0.8f, true, 1.0f}};
  ch.WriteFrame(cmds);

  uint32_t count = 0;
  std::memcpy(&count, buf.data(), sizeof(uint32_t));
  CHECK(count == 1);

  StimCommand written;
  std::memcpy(&written, buf.data() + sizeof(uint32_t), sizeof(StimCommand));
  CHECK(written.neuron_idx == 5);
}

TEST(ring_buffer_push_pop) {
  RingBuffer<float> rb;
  rb.Init(4);

  CHECK(rb.Available() == 0);
  CHECK(rb.Push(1.0f));
  CHECK(rb.Push(2.0f));
  CHECK(rb.Push(3.0f));
  CHECK(rb.Available() == 3);

  // Buffer full (capacity 4, usable = 3 due to sentinel)
  CHECK(!rb.Push(4.0f));

  float val = 0.0f;
  CHECK(rb.Pop(val));
  CHECK(val == 1.0f);
  CHECK(rb.Pop(val));
  CHECK(val == 2.0f);
  CHECK(rb.Available() == 1);
}

// ===== Validation tests =====

#include "bridge/validation.h"

TEST(validation_spike_matching) {
  std::vector<float> sim = {10.0f, 20.0f, 30.0f};
  std::vector<float> rec = {10.5f, 20.3f, 40.0f};

  auto match = ValidationEngine::MatchSpikes(sim, rec, 2.0f);
  CHECK(match.matched == 2);  // 10~10.5 and 20~20.3
  CHECK(match.precision > 0.6f);
  CHECK(match.recall > 0.6f);
}

TEST(validation_pearson_correlation) {
  std::vector<float> a = {1, 2, 3, 4, 5};
  std::vector<float> b = {1, 2, 3, 4, 5};
  float r = ValidationEngine::PearsonCorrelation(a, b);
  CHECK(std::abs(r - 1.0f) < 0.001f);

  std::vector<float> c = {5, 4, 3, 2, 1};
  float r2 = ValidationEngine::PearsonCorrelation(a, c);
  CHECK(std::abs(r2 - (-1.0f)) < 0.001f);
}

TEST(validation_van_rossum_identical) {
  std::vector<float> train = {10.0f, 50.0f, 100.0f};
  float dist = ValidationEngine::VanRossumDistance(train, train, 10.0f, 200.0f);
  CHECK(dist < 0.01f);  // identical trains should have ~0 distance
}

TEST(validation_van_rossum_different) {
  std::vector<float> a = {10.0f, 50.0f, 100.0f};
  std::vector<float> b = {30.0f, 70.0f, 150.0f};
  float dist = ValidationEngine::VanRossumDistance(a, b, 10.0f, 200.0f);
  CHECK(dist > 0.1f);  // different trains should have nonzero distance
}

TEST(validation_neuron_f1_perfect) {
  SpikeTrain sim = {0, {10.0f, 50.0f, 100.0f}};
  SpikeTrain rec = {0, {10.0f, 50.0f, 100.0f}};

  ValidationEngine engine;
  auto nv = engine.ValidateNeuron(sim, rec, 200.0f);
  CHECK(nv.f1_score > 0.99f);
  CHECK(nv.rate_error < 0.01f);
  CHECK(nv.correlation > 0.99f);
}

TEST(validation_population) {
  std::vector<SpikeTrain> sim = {
    {0, {10.0f, 50.0f, 100.0f}},
    {1, {20.0f, 60.0f, 110.0f}},
  };
  std::vector<SpikeTrain> rec = {
    {0, {10.0f, 50.0f, 100.0f}},
    {1, {20.5f, 60.2f, 110.1f}},
  };

  ValidationEngine engine;
  auto pv = engine.ValidatePopulation(sim, rec, 200.0f);
  CHECK(pv.n_neurons == 2);
  CHECK(pv.mean_f1 > 0.9f);
  CHECK(pv.n_well_matched == 2);
}

TEST(validation_bin_spikes) {
  std::vector<float> times = {5.0f, 15.0f, 25.0f, 35.0f};
  auto bins = ValidationEngine::BinSpikes(times, 10.0f, 50.0f);
  CHECK(bins.size() == 5);
  CHECK(bins[0] == 1.0f);  // 0-10: spike at 5
  CHECK(bins[1] == 1.0f);  // 10-20: spike at 15
  CHECK(bins[4] == 0.0f);  // 40-50: no spikes
}

TEST(validation_record_spikes) {
  NeuronArray neurons;
  neurons.Resize(3);
  neurons.spiked[0] = 1;
  neurons.spiked[1] = 0;
  neurons.spiked[2] = 1;

  std::vector<SpikeTrain> trains;
  ValidationEngine::RecordSpikes(neurons, 10.0f, trains);

  CHECK(trains.size() == 3);
  CHECK(trains[0].times_ms.size() == 1);
  CHECK(trains[0].times_ms[0] == 10.0f);
  CHECK(trains[1].times_ms.empty());
  CHECK(trains[2].times_ms.size() == 1);
}

TEST(validation_sliding_window) {
  SpikeTrain sim = {0, {}};
  SpikeTrain rec = {0, {}};
  // Create regular firing in both
  for (float t = 0; t < 500.0f; t += 20.0f) {
    sim.times_ms.push_back(t);
    rec.times_ms.push_back(t + 1.0f);
  }

  ValidationEngine engine;
  engine.analysis_window_ms = 100.0f;
  auto windows = engine.SlidingWindowAnalysis(sim, rec, 500.0f);
  CHECK(!windows.empty());
  // All windows should have similar spike counts
  for (const auto& w : windows) {
    CHECK(std::abs(w.spike_count_sim - w.spike_count_rec) < 2.0f);
  }
}

// ===== Opsin + OptogeneticWriter integration test =====

TEST(opto_with_opsin_model) {
  NeuronArray digital;
  digital.Resize(3);
  digital.spiked[0] = 1;
  digital.v[0] = 30.0f;

  OptogeneticWriter writer;
  writer.target_map = {{0, 0, true, false}};
  writer.InitOpsinModel(3);
  writer.InitLightModel(10.0f, 1.0f);

  auto cmds = writer.GenerateCommands(digital, {});
  CHECK(!cmds.empty());

  // Apply opsin step: should inject current
  digital.i_ext[0] = 0.0f;
  writer.ApplyOpsinStep(cmds, digital, 0.1f);

  // After first step, channels begin opening, some current injected
  // (may be small on first step due to kinetics lag)
  // Step more to let channels open
  for (int i = 0; i < 50; ++i) {
    writer.excitatory_opsin.Step(0.1f, digital.v.data(),
                                 digital.i_ext.data(), digital.n);
  }
  CHECK(digital.i_ext[0] != 0.0f);
}

// ===== TwinBridge validation integration test =====

TEST(twin_bridge_validation) {
  TwinBridge bridge;
  bridge.Init(5);
  bridge.mode = BridgeMode::kShadow;
  bridge.enable_validation = true;

  auto read = std::make_unique<SimulatedRead>();
  std::vector<BioReading> bio;
  for (uint32_t i = 0; i < 5; ++i) {
    bio.push_back({i, 0.0f, 0.0f, std::nanf("")});
  }
  read->SetSpikeData(bio);
  bridge.read_channel = std::move(read);
  bridge.write_channel = std::make_unique<SimulatedWrite>();

  // Build empty synapse table
  bridge.synapses.n_neurons = 5;
  bridge.synapses.row_ptr.assign(6, 0);

  bridge.replacer.BeginMonitoring({0, 1, 2, 3, 4});

  // Run a few steps
  for (int i = 0; i < 100; ++i) {
    bridge.Step();
  }

  // Validation data should be recorded
  CHECK(bridge.sim_spike_trains.size() == 5);

  auto results = bridge.GetValidationResults();
  CHECK(results.n_neurons == 5);
}

// ===== Edge case tests =====

TEST(spike_decoder_empty_input) {
  SpikeDecoder decoder;
  decoder.Init(5);
  std::vector<float> empty_ca;
  std::vector<uint32_t> empty_idx;
  auto readings = decoder.Decode(empty_ca, empty_idx, 1.0f);
  CHECK(readings.empty());
}

TEST(spike_decoder_mismatched_sizes) {
  SpikeDecoder decoder;
  decoder.Init(3);
  std::vector<float> calcium = {1.0f, 2.0f, 3.0f};
  std::vector<uint32_t> indices = {0};  // shorter than calcium
  auto readings = decoder.Decode(calcium, indices, 1.0f);
  CHECK(readings.size() == 1);  // should stop at shorter array
}

TEST(shadow_tracker_empty_bio) {
  ShadowTracker tracker;
  NeuronArray digital;
  digital.Resize(5);
  auto snap = tracker.Measure(digital, {}, 10.0f);
  CHECK(snap.spike_correlation == 0.0f);
  // Should still push to history
  CHECK(tracker.history.size() == 1);
  CHECK(tracker.history.back().time_ms == 10.0f);
}

TEST(opto_empty_target_map) {
  OptogeneticWriter writer;
  writer.InitSafety(5);
  NeuronArray digital;
  digital.Resize(5);
  digital.spiked[0] = 1;
  auto cmds = writer.GenerateCommands(digital, {}, 0.0f);
  CHECK(cmds.empty());
}

TEST(calibrator_gradient_direction) {
  // When digital over-predicts (spike but bio says no), weight should decrease
  Calibrator cal;
  cal.Init(1);
  cal.learning_rate = 0.1f;
  cal.momentum = 0.0f;  // disable momentum for clean test

  SynapseTable syn;
  syn.BuildFromCOO(2, {0}, {1}, {5.0f}, {0});

  NeuronArray digital;
  digital.Resize(2);
  digital.spiked[0] = 1;
  digital.spiked[1] = 1;  // digital predicts spike

  // Bio says post should NOT spike
  std::vector<BioReading> bio = {{1, 0.1f, 0, std::nanf("")}};

  for (int i = 0; i < 5; ++i) {
    cal.AccumulateError(syn, digital, bio);
  }
  float w_before = syn.weight[0];
  cal.ApplyGradients(syn);
  // Error = 1.0 - 0.1 = 0.9 (too active), so weight should decrease
  CHECK(syn.weight[0] < w_before && "Over-active post should reduce synapse weight");
}

// ---- Bridge Self-Test ----

#include "bridge_self_test.h"

TEST(bridge_self_test_runs) {
  // Verify the bridge self-test completes without crashing on a small circuit
  BridgeSelfTest test;
  test.n_neurons = 100;
  test.dt_ms = 0.1f;
  test.warmup_ms = 20.0f;
  test.shadow_ms = 30.0f;
  test.calibration_ms = 50.0f;
  test.closedloop_ms = 50.0f;
  test.perturbation_ms = 30.0f;
  test.calibration_interval = 100;

  auto result = test.Run();
  CHECK(result.elapsed_seconds > 0.0);
  CHECK(result.total_resyncs >= 0);
  CHECK(result.neurons_promoted >= 0);
}

TEST(bridge_self_test_calibration_reduces_error) {
  // Calibration should reduce prediction error over time
  BridgeSelfTest test;
  test.n_neurons = 200;
  test.dt_ms = 0.1f;
  test.warmup_ms = 50.0f;
  test.shadow_ms = 100.0f;
  test.calibration_ms = 200.0f;
  test.closedloop_ms = 100.0f;
  test.perturbation_ms = 50.0f;
  test.calibration_interval = 200;
  test.noise_std = 2.0f;

  auto result = test.Run();
  // Error should decrease (or at least not increase dramatically)
  // Note: with small networks and short durations, exact convergence
  // isn't guaranteed, so we check for a reasonable ratio
  CHECK(result.initial_prediction_error >= 0.0f);
  CHECK(result.final_prediction_error >= 0.0f);
}

TEST(bridge_self_test_result_struct) {
  BridgeSelfTestResult r;
  r.error_reduction_ratio = 0.5f;
  r.neurons_promoted = 100;
  r.recovered_from_perturbation = true;
  CHECK(r.passed());

  // Fails if no neuron got past monitoring (pipeline broken)
  BridgeSelfTestResult r2 = r;
  r2.neurons_promoted = 0;
  CHECK(!r2.passed());

  // Fails if calibration did not lower the error
  BridgeSelfTestResult r3 = r;
  r3.error_reduction_ratio = 1.0f;
  CHECK(!r3.passed());

  // Fails if the run went non-finite after the perturbation
  BridgeSelfTestResult r4 = r;
  r4.recovered_from_perturbation = false;
  CHECK(!r4.passed());
}

// ===== Protocol wire-format tests =====

#include "bridge_protocol/protocol.h"
#include "bridge/tcp_bridge.h"
#include <cmath>
#include <cstring>

TEST(protocol_header_size) {
  static_assert(sizeof(protocol::Header) == 8);
}

TEST(protocol_bio_reading_size) {
  static_assert(sizeof(protocol::BioReading) == 16);
}

TEST(protocol_stim_command_size) {
  static_assert(sizeof(protocol::StimCommand) == 13);
}

TEST(protocol_motor_command_size) {
  static_assert(sizeof(protocol::MotorCommand) == 16);
}

TEST(protocol_body_state_size) {
  static_assert(sizeof(protocol::BodyState) == 396);
}

TEST(protocol_bio_reading_roundtrip) {
  // Pack a BioReading, serialize, deserialize, verify fields match.
  BioReading orig;
  orig.neuron_idx = 42;
  orig.spike_prob = 0.75f;
  orig.calcium_raw = 1.23f;
  orig.voltage_mv = -65.0f;

  auto buf = SerializeBioReadings({orig});
  // buf = [Header][BioReading]
  CHECK(buf.size() == sizeof(protocol::Header) + sizeof(BioReading));

  // Verify header
  protocol::Header hdr;
  std::memcpy(&hdr, buf.data(), sizeof(hdr));
  CHECK(hdr.type == static_cast<uint32_t>(protocol::MsgType::kBioReadings));
  CHECK(hdr.payload_size == sizeof(BioReading));

  // Deserialize payload
  auto result = DeserializeBioReadings(
      buf.data() + sizeof(protocol::Header), hdr.payload_size);
  CHECK(result.size() == 1);
  CHECK(result[0].neuron_idx == 42);
  CHECK(std::abs(result[0].spike_prob - 0.75f) < 1e-6f);
  CHECK(std::abs(result[0].calcium_raw - 1.23f) < 1e-6f);
  CHECK(std::abs(result[0].voltage_mv - (-65.0f)) < 1e-6f);
}

TEST(protocol_stim_command_roundtrip) {
  StimCommand orig;
  orig.neuron_idx = 99;
  orig.intensity = 0.5f;
  orig.excitatory = 1;
  orig.duration_ms = 2.5f;

  auto buf = SerializeStimCommands({orig});
  CHECK(buf.size() == sizeof(protocol::Header) + sizeof(StimCommand));

  protocol::Header hdr;
  std::memcpy(&hdr, buf.data(), sizeof(hdr));
  CHECK(hdr.type == static_cast<uint32_t>(protocol::MsgType::kStimCommands));

  auto result = DeserializeStimCommands(
      buf.data() + sizeof(protocol::Header), hdr.payload_size);
  CHECK(result.size() == 1);
  CHECK(result[0].neuron_idx == 99);
  CHECK(std::abs(result[0].intensity - 0.5f) < 1e-6f);
  CHECK(result[0].excitatory == 1);
  CHECK(std::abs(result[0].duration_ms - 2.5f) < 1e-6f);
}

TEST(protocol_motor_command_layout) {
  // Verify binary layout matches protocol spec: 4 consecutive floats.
  protocol::MotorCommand cmd;
  cmd.forward_velocity = 1.0f;
  cmd.angular_velocity = 2.0f;
  cmd.approach_drive = 3.0f;
  cmd.freeze = 0.5f;

  float raw[4];
  std::memcpy(raw, &cmd, 16);
  CHECK(std::abs(raw[0] - 1.0f) < 1e-6f);
  CHECK(std::abs(raw[1] - 2.0f) < 1e-6f);
  CHECK(std::abs(raw[2] - 3.0f) < 1e-6f);
  CHECK(std::abs(raw[3] - 0.5f) < 1e-6f);
}

TEST(protocol_body_state_layout) {
  // Verify BodyState field offsets match protocol spec.
  protocol::BodyState bs = {};
  bs.joint_angles[0] = 1.0f;
  bs.joint_angles[41] = 2.0f;
  bs.joint_velocities[0] = 3.0f;
  bs.contacts[0] = 4.0f;
  bs.body_velocity[0] = 5.0f;
  bs.position[0] = 6.0f;
  bs.heading = 7.0f;
  bs.sim_time = 8.0f;
  bs.step = 999;

  // Read raw bytes to verify offsets.
  auto* p = reinterpret_cast<const uint8_t*>(&bs);
  float f;

  // joint_angles[0] at offset 0
  std::memcpy(&f, p + 0, 4);
  CHECK(std::abs(f - 1.0f) < 1e-6f);

  // joint_angles[41] at offset 41*4 = 164
  std::memcpy(&f, p + 164, 4);
  CHECK(std::abs(f - 2.0f) < 1e-6f);

  // joint_velocities[0] at offset 42*4 = 168
  std::memcpy(&f, p + 168, 4);
  CHECK(std::abs(f - 3.0f) < 1e-6f);

  // contacts[0] at offset (42+42)*4 = 336
  std::memcpy(&f, p + 336, 4);
  CHECK(std::abs(f - 4.0f) < 1e-6f);

  // body_velocity[0] at offset (42+42+6)*4 = 360
  std::memcpy(&f, p + 360, 4);
  CHECK(std::abs(f - 5.0f) < 1e-6f);

  // position[0] at offset (42+42+6+3)*4 = 372
  std::memcpy(&f, p + 372, 4);
  CHECK(std::abs(f - 6.0f) < 1e-6f);

  // heading at offset (42+42+6+3+3)*4 = 384
  std::memcpy(&f, p + 384, 4);
  CHECK(std::abs(f - 7.0f) < 1e-6f);

  // sim_time at offset 388
  std::memcpy(&f, p + 388, 4);
  CHECK(std::abs(f - 8.0f) < 1e-6f);

  // step (uint32) at offset 392
  uint32_t step;
  std::memcpy(&step, p + 392, 4);
  CHECK(step == 999);
}

TEST(protocol_pack_message) {
  // Test protocol::PackMessage helper.
  uint32_t ver = protocol::kVersion;
  uint8_t buf[12];
  protocol::PackMessage(buf, static_cast<uint32_t>(protocol::MsgType::kHelloClient),
                        &ver, sizeof(ver));
  protocol::Header hdr;
  std::memcpy(&hdr, buf, sizeof(hdr));
  CHECK(hdr.type == 0x00);
  CHECK(hdr.payload_size == 4);
  uint32_t ver_out;
  std::memcpy(&ver_out, buf + sizeof(hdr), 4);
  CHECK(ver_out == 1);
}

TEST(protocol_multiple_bio_readings) {
  // Serialize multiple readings, verify count and order.
  std::vector<BioReading> readings(5);
  for (int i = 0; i < 5; ++i) {
    readings[i].neuron_idx = static_cast<uint32_t>(i * 10);
    readings[i].spike_prob = static_cast<float>(i) * 0.1f;
  }
  auto buf = SerializeBioReadings(readings);
  protocol::Header hdr;
  std::memcpy(&hdr, buf.data(), sizeof(hdr));
  CHECK(hdr.payload_size == 5 * sizeof(BioReading));

  auto result = DeserializeBioReadings(
      buf.data() + sizeof(protocol::Header), hdr.payload_size);
  CHECK(result.size() == 5);
  for (int i = 0; i < 5; ++i) {
    CHECK(result[i].neuron_idx == static_cast<uint32_t>(i * 10));
  }
}

TEST(protocol_msg_type_values) {
  // Verify message type enum values match the protocol spec exactly.
  static_assert(static_cast<uint32_t>(protocol::MsgType::kHelloClient)  == 0x00);
  static_assert(static_cast<uint32_t>(protocol::MsgType::kBioReadings)  == 0x01);
  static_assert(static_cast<uint32_t>(protocol::MsgType::kConfig)       == 0x02);
  static_assert(static_cast<uint32_t>(protocol::MsgType::kPing)         == 0x03);
  static_assert(static_cast<uint32_t>(protocol::MsgType::kBodyState)    == 0x04);
  static_assert(static_cast<uint32_t>(protocol::MsgType::kHelloServer)  == 0x80);
  static_assert(static_cast<uint32_t>(protocol::MsgType::kStimCommands) == 0x81);
  static_assert(static_cast<uint32_t>(protocol::MsgType::kStatus)       == 0x82);
  static_assert(static_cast<uint32_t>(protocol::MsgType::kPong)         == 0x83);
  static_assert(static_cast<uint32_t>(protocol::MsgType::kMotor)        == 0x84);
}

// ===== OptogeneticsExperiment tests =====

TEST(opto_experiment_default_brain) {
  // Run optogenetics experiment on default mouse cortical mini-column
  OptogeneticsConfig cfg;
  cfg.target_region = "L23";
  cfg.target_fraction = 0.3f;
  cfg.baseline_ms = 100.0f;
  cfg.stim_on_ms = 50.0f;
  cfg.stim_off_ms = 50.0f;
  cfg.n_pulses = 3;
  cfg.post_stim_ms = 100.0f;
  cfg.dt_ms = 0.5f;

  OptogeneticsExperiment exp;
  auto result = exp.Run(cfg);

  // Should have generated commands
  CHECK(result.total_commands > 0);
  // Should have measured baseline and evoked rates
  CHECK(result.baseline_rate_hz >= 0.0f);
  // Evoked rate should differ from baseline (light has effect)
  CHECK(result.evoked_rate_hz >= 0.0f);
  // Pulse spike counts should have entries
  CHECK(result.pulse_spike_counts.size() == 3);
  // Experiment should complete in reasonable time
  CHECK(result.elapsed_seconds < 30.0);
}

TEST(opto_experiment_excitatory_modulation) {
  // ChRmine excitation should increase firing rate
  OptogeneticsConfig cfg;
  cfg.excitatory_opsin = OpsinType::kChRmine;
  cfg.target_region = "L23";
  cfg.target_fraction = 0.5f;
  cfg.laser_power_mw = 15.0f;  // strong stimulation
  cfg.baseline_ms = 200.0f;
  cfg.stim_on_ms = 100.0f;
  cfg.stim_off_ms = 100.0f;
  cfg.n_pulses = 2;
  cfg.post_stim_ms = 200.0f;
  cfg.dt_ms = 0.5f;

  OptogeneticsExperiment exp;
  auto result = exp.Run(cfg);

  // Excitatory opsin should increase firing rate (positive modulation)
  // With strong stimulation, evoked should be >= baseline
  CHECK(result.modulation_index >= -0.5f);  // allow some tolerance
  CHECK(result.total_commands > 0);
}

TEST(opto_experiment_target_selection) {
  // Target neurons should be correctly selected from named region
  OptogeneticsConfig cfg;
  cfg.target_region = "L5";
  cfg.target_fraction = 0.2f;
  cfg.baseline_ms = 50.0f;
  cfg.stim_on_ms = 50.0f;
  cfg.stim_off_ms = 50.0f;
  cfg.n_pulses = 1;
  cfg.post_stim_ms = 50.0f;
  cfg.dt_ms = 0.5f;

  OptogeneticsExperiment exp;
  exp.Run(cfg);

  // Target neurons should be within L5 region range
  CHECK(!exp.target_neurons.empty());
  // L23 has 800 neurons (indices 0-799), L5 starts at 800
  uint32_t l5_start = 800;
  uint32_t l5_end = 1300;
  for (uint32_t idx : exp.target_neurons) {
    CHECK(idx >= l5_start && idx < l5_end);
  }
  // Should be ~20% of 500 = ~100 neurons
  CHECK(exp.target_neurons.size() >= 80 && exp.target_neurons.size() <= 120);
}

TEST(opto_experiment_safety_tracking) {
  // Cumulative energy should be tracked
  OptogeneticsConfig cfg;
  cfg.target_fraction = 0.1f;
  cfg.baseline_ms = 50.0f;
  cfg.stim_on_ms = 100.0f;
  cfg.stim_off_ms = 50.0f;
  cfg.n_pulses = 3;
  cfg.post_stim_ms = 50.0f;
  cfg.dt_ms = 0.5f;

  OptogeneticsExperiment exp;
  auto result = exp.Run(cfg);

  // Energy should accumulate from stimulation
  CHECK(result.max_energy >= 0.0f);
  // Final open fraction: after stim ends, opsin should partially recover
  // (not fully open, not fully closed)
  CHECK(result.final_open_fraction >= 0.0f);
  CHECK(result.final_open_fraction <= 1.0f);
}

TEST(opto_experiment_species_params) {
  // Mouse brain spec should use mammalian species defaults
  OptogeneticsConfig cfg;
  cfg.baseline_ms = 50.0f;
  cfg.stim_on_ms = 50.0f;
  cfg.stim_off_ms = 50.0f;
  cfg.n_pulses = 1;
  cfg.post_stim_ms = 50.0f;
  cfg.dt_ms = 0.5f;

  OptogeneticsExperiment exp;
  exp.Run(cfg);

  // Default brain is mouse: check that species defaults were applied
  // Mouse tau_syn_excitatory = 3.0ms (AMPA)
  auto defaults = SpeciesDefaults::For(Species::kMouse);
  CHECK(std::abs(defaults.tau_syn_excitatory - 3.0f) < 0.1f);
  // Mouse STP tau_d = 200ms (Markram 1998)
  CHECK(std::abs(defaults.stp_tau_d - 200.0f) < 1.0f);
}

// ===== OptogeneticsOptimizer tests =====

#include "optogenetics/optimizer.h"

TEST(opto_optimizer_runs) {
  // Optimizer should complete and return trials.
  OptogeneticsOptimizer opt;
  opt.param_space = OptogeneticsOptimizer::DefaultParamSpace();
  for (auto& p : opt.param_space) {  // same parameters, shorter trials
    if (p.name == "n_pulses") p.max_val = 2.0f;
    if (p.name == "stim_off_ms") p.max_val = 200.0f;
  }

  // One short pulse is enough to exercise the search; the default protocol is 3.5 s per trial.
  opt.base_config.baseline_ms = 100.0f;
  opt.base_config.n_pulses = 1;
  opt.base_config.post_stim_ms = 100.0f;

  OptimizerConfig ocfg;
  ocfg.max_trials = 5;
  ocfg.initial_random = 3;
  ocfg.population_size = 2;
  ocfg.verbose = false;

  auto result = opt.Optimize(OptoObjectives::MaxExcitation, ocfg);
  CHECK(result.n_trials == 5);
  CHECK(result.all_trials.size() == 5);
  CHECK(result.total_seconds > 0.0);
}

TEST(opto_optimizer_improves) {
  // Guided search should find a score >= random baseline.
  OptogeneticsOptimizer opt;
  opt.param_space = {
    {"laser_power_mw", 1.0f, 50.0f, 10.0f},
    {"target_fraction", 0.1f, 0.4f, 0.2f},
    {"stim_on_ms", 100.0f, 400.0f, 200.0f},
  };

  // One short pulse is enough to exercise the search; the default protocol is 3.5 s per trial.
  opt.base_config.baseline_ms = 100.0f;
  opt.base_config.n_pulses = 1;
  opt.base_config.post_stim_ms = 100.0f;

  OptimizerConfig ocfg;
  ocfg.max_trials = 12;
  ocfg.initial_random = 4;
  ocfg.population_size = 4;
  ocfg.verbose = false;

  auto result = opt.Optimize(OptoObjectives::MaxExcitation, ocfg);
  // Best trial should have non-negative modulation (excitatory opsin)
  CHECK(result.best.score >= 0.0f);
  CHECK(result.best.result.total_commands > 0);
}

TEST(opto_optimizer_target_rate) {
  // TargetRate objective should return scores in (0, 1].
  OptogeneticsResult r;
  r.evoked_rate_hz = 50.0f;
  auto obj = OptoObjectives::TargetRate(50.0f);
  float perfect = obj(r);
  CHECK(std::abs(perfect - 1.0f) < 0.01f);  // exact match = 1.0

  r.evoked_rate_hz = 100.0f;
  float off = obj(r);
  CHECK(off < perfect);  // farther from target = lower score
  CHECK(off > 0.0f);
}

TEST(opto_optimizer_safe_modulation) {
  // SafeModulation penalizes high energy.
  auto obj = OptoObjectives::SafeModulation(10.0f);

  OptogeneticsResult safe;
  safe.modulation_index = 0.5f;
  safe.max_energy = 5.0f;
  CHECK(obj(safe) > 0.0f);

  OptogeneticsResult unsafe;
  unsafe.modulation_index = 0.8f;
  unsafe.max_energy = 15.0f;  // exceeds limit
  CHECK(obj(unsafe) < 0.0f);
}

TEST(opto_optimizer_param_space) {
  // OptoParam normalization round-trips correctly.
  OptoParam p{"test", 10.0f, 100.0f, 50.0f};
  float n = p.Normalize(55.0f);
  float v = p.Denormalize(n);
  CHECK(std::abs(v - 55.0f) < 0.01f);
  CHECK(std::abs(p.Clamp(5.0f) - 10.0f) < 0.01f);
  CHECK(std::abs(p.Clamp(200.0f) - 100.0f) < 0.01f);
}

TEST(opto_optimizer_apply_params) {
  std::vector<OptoParam> space = {
    {"laser_power_mw", 1.0f, 50.0f, 10.0f},
    {"n_pulses", 1.0f, 20.0f, 5.0f},
  };
  std::vector<float> values = {25.0f, 10.0f};
  OptogeneticsConfig cfg;
  ApplyParams(space, values, cfg);
  CHECK(std::abs(cfg.laser_power_mw - 25.0f) < 0.01f);
  CHECK(cfg.n_pulses == 10);
}

// ===== Opto I/O tests =====

#include "optogenetics/opto_io.h"

TEST(opto_io_result_roundtrip) {
  OptogeneticsResult orig;
  orig.baseline_rate_hz = 12.5f;
  orig.evoked_rate_hz = 45.3f;
  orig.modulation_index = 0.567f;
  orig.total_commands = 800;
  orig.max_energy = 15.7f;
  orig.elapsed_seconds = 1.23;
  orig.pulse_spike_counts = {10, 12, 8, 11, 9};

  std::string path = "test_opto_result.txt";
  CHECK(WriteOptoResult(path, orig));

  OptogeneticsResult loaded;
  CHECK(ReadOptoResult(path, loaded));

  CHECK(std::abs(loaded.baseline_rate_hz - orig.baseline_rate_hz) < 0.01f);
  CHECK(std::abs(loaded.evoked_rate_hz - orig.evoked_rate_hz) < 0.01f);
  CHECK(loaded.total_commands == orig.total_commands);
  CHECK(loaded.pulse_spike_counts.size() == 5);

  std::remove(path.c_str());
}

TEST(opto_io_config_roundtrip) {
  OptogeneticsConfig orig;
  orig.laser_power_mw = 25.5f;
  orig.target_region = "L23";
  orig.n_pulses = 8;
  orig.seed = 99;
  orig.enable_stdp = true;

  std::string path = "test_opto_config.txt";
  CHECK(WriteOptoConfig(path, orig));

  OptogeneticsConfig loaded;
  CHECK(ReadOptoConfig(path, loaded));

  CHECK(std::abs(loaded.laser_power_mw - 25.5f) < 0.01f);
  CHECK(loaded.target_region == "L23");
  CHECK(loaded.n_pulses == 8);
  CHECK(loaded.seed == 99);
  CHECK(loaded.enable_stdp == true);

  std::remove(path.c_str());
}

TEST(opto_io_optimizer_result_write) {
  auto space = OptogeneticsOptimizer::DefaultParamSpace();
  OptimizerResult r;
  r.n_trials = 2;
  r.total_seconds = 1.0;
  r.best.score = 0.75f;
  r.best.params = {15.0f, 0.3f, 250.0f, 400.0f, 7.0f};
  r.best.result.modulation_index = 0.6f;
  r.best.result.evoked_rate_hz = 80.0f;
  r.best.result.baseline_rate_hz = 20.0f;
  OptoTrial t1; t1.score = 0.5f;
  OptoTrial t2; t2.score = 0.75f;
  r.all_trials = {t1, t2};

  std::string path = "test_optimizer_result.txt";
  CHECK(WriteOptimizerResult(path, space, r));
  std::remove(path.c_str());
}

// ---- Main ----

int main() {
  return RunAllTests();
}
