#include "hardware/layer_impl.h"

#include <algorithm>
#include <cmath>

#include "common/assert.h"
#include "dram/dram_interface.h"
#include "hardware/device.h"
#include "module/tensor.h"

namespace llm_system {

// Memory time of one operation that reads hbm_bytes from HBM and hbf_bytes
// from HBF, where hbf_duration is the flash time of the HBF part (from
// hbfReadNs or, later, the read-ahead path).
time_ns h3MemoryDurationHbf(const SystemConfig& config, hw_metric hbm_bytes,
                            hw_metric hbf_bytes, time_ns hbf_duration,
                            time_ns hbm_device_ns) {
  bool cycle_level_hbm = hbm_device_ns >= 0;
  time_ns hbm_duration = cycle_level_hbm
      ? hbm_device_ns
      : hbm_bytes / config.memory_bandwidth * 1000 * 1000 * 1000;
  if (!config.use_hbf || hbf_bytes <= 0) {
    return hbm_duration;
  }
  // Topologies without independent paths: both tiers cross one link, so the
  // transfers serialize. HBF media time remains a second, separate cap.
  if ((config.link_topology == "cascaded" ||
       config.link_topology == "shared_base") &&
      config.shared_link_bandwidth > 0) {
    time_ns link_duration = (hbm_bytes + hbf_bytes) /
                            config.shared_link_bandwidth * 1000 * 1000 * 1000;
    time_ns t = std::max(link_duration, hbf_duration);
    // With cycle-level HBM the HBM dies can be slower than their share of
    // the link (refresh, row and bank timing), so they also bound the op.
    // Analytically hbm_bytes / bandwidth is already covered by the link.
    return cycle_level_hbm ? std::max(t, hbm_duration) : t;
  }
  // "independent": each stack has its own path to the GPU, so the transfers
  // overlap and the slower tier sets the duration.
  return std::max(hbm_duration, hbf_duration);
}

// Kept for callers that read striped data: same as before 28 Sep when
// hbf_read_latency = 0 (flash time = bytes / rated bandwidth).
time_ns h3MemoryDuration(SystemConfig config, hw_metric hbm_bytes, hw_metric hbf_bytes) {
  return h3MemoryDurationHbf(config, hbm_bytes, hbf_bytes,
                             hbfReadNs(config, hbf_bytes, "striped"));
}

// Dies, planes and bandwidth that one tensor is spread over.
HbfGeometry hbfGeometry(const SystemConfig& config, const std::string& layout) {
  HbfGeometry g;
  long dies = config.hbf_num_dies > 0 ? config.hbf_num_dies
                                      : (long)config.num_hbf_cube * 8;
  int sites = config.hbf_num_sites > 0 ? config.hbf_num_sites
                                       : std::max(1, config.num_hbf_cube);
  hw_metric bw = config.hbf_bandwidth * config.hbf_bandwidth_scale;
  if (layout == "die") {
    g.dies = 1;
    g.bandwidth = dies > 0 ? bw / dies : bw;
  } else if (layout == "site") {
    g.dies = std::max(1L, dies / sites);
    g.bandwidth = bw / sites;
  } else {  // "striped"
    g.dies = std::max(1L, dies);
    g.bandwidth = bw;
  }
  g.planes = g.dies * (long)config.hbf_planes_per_die;
  return g;
}

// Bytes one read round delivers when data is striped over every die.
hw_metric hbfRoundBytes(const SystemConfig& config) {
  HbfGeometry g = hbfGeometry(config, "striped");
  return (double)g.planes * std::max(1, config.hbf_multiplane) * config.hbf_page_bytes;
}

// Flash time of one read of `bytes` with the given layout.
time_ns hbfReadNs(const SystemConfig& config, hw_metric bytes,
                  const std::string& layout) {
  if (bytes <= 0) return 0;
  hw_metric t_r = config.hbf_read_latency;

  if (config.hbf_parallel_model != "plane") {
    // ---- "ideal": the rated bandwidth (H3's model) ----
    hw_metric bw = config.hbf_bandwidth * config.hbf_bandwidth_scale;
    if (config.use_lhb || t_r <= 0) {
      // The LHB hides t_R completely. An LHB smaller than Eq. 1 caps the rate
      // at capacity x sites / (2 t_R).
      int sites = config.hbf_num_sites > 0 ? config.hbf_num_sites : config.num_hbf_cube;
      if (config.use_lhb && config.lhb_capacity > 0 && t_r > 0 && sites > 0) {
        bw = std::min(bw, config.lhb_capacity * sites / (2.0 * t_r));
      }
      return bytes / bw * 1e9;
    }
    // No LHB: the GPU waits t_R once, then data streams; optionally capped by
    // what the dies can have in flight per t_R.
    long dies = config.hbf_num_dies > 0 ? config.hbf_num_dies
                                        : (long)config.num_hbf_cube * 8;
    if (config.hbf_inflight_per_die > 0 && dies > 0) {
      bw = std::min(bw, dies * config.hbf_inflight_per_die / t_r);
    }
    return t_r * 1e9 + bytes / bw * 1e9;
  }

  // ---- "plane": rounds of parallel page reads (SPLASH Sec. 2.4) ----
  // Each plane senses `multiplane` pages per t_R. A read of P pages spread
  // evenly over N planes needs ceil(P / (N x multiplane)) rounds. The
  // transfer over the layout's share of the link overlaps with sensing.
  // Two optional limits (both off by default): the GPU keeps only so many
  // reads in flight, so at most hbf_max_concurrent_senses pages are sensed
  // per round; and a page may be sensed more than once (hbf_senses_per_page)
  // when the page buffer evicts it early. Re-sensing adds rounds, not bytes.
  HbfGeometry g = hbfGeometry(config, layout);
  double pages = std::ceil(bytes / config.hbf_page_bytes) *
                 std::max(1.0, config.hbf_senses_per_page);
  double per_round = (double)g.planes * std::max(1, config.hbf_multiplane);
  if (config.hbf_max_concurrent_senses > 0)
    per_round = std::min(per_round, (double)config.hbf_max_concurrent_senses);
  double rounds = std::ceil(pages / per_round);
  double transfer_ns = bytes / g.bandwidth * 1e9;
  double tr_ns = t_r * 1e9;

  if (config.use_lhb) {
    // The LHB has the first round ready when the operation starts. It cannot
    // add parallelism: every later round still takes t_R. An LHB smaller than
    // Eq. 1 also caps the rate at capacity / (2 t_R).
    double ns = std::max(transfer_ns, (rounds - 1) * tr_ns);
    if (config.lhb_capacity > 0 && t_r > 0) {
      int sites = config.hbf_num_sites > 0 ? config.hbf_num_sites : config.num_hbf_cube;
      double cap_bw = config.lhb_capacity * std::max(1, sites) / (2.0 * t_r);
      ns = std::max(ns, bytes / cap_bw * 1e9);
    }
    return ns;
  }
  // No buffer: the GPU waits for the first round, then sensing and transfer
  // pipeline.
  return tr_ns + std::max(transfer_ns, (rounds - 1) * tr_ns);
}

// Flash time of one read by `device`, using the idle-aware LHB when it is
// on; otherwise the same as hbfReadNs. Updates the flash free time.
time_ns hbfReadNsDevice(Device_Ptr device, hw_metric bytes,
                        const std::string& layout) {
  const SystemConfig& c = device->config;
  if (bytes <= 0 || !c.use_hbf || !c.use_lhb || !c.lhb_idle_aware ||
      c.hbf_read_latency <= 0) {
    return hbfReadNs(c, bytes, layout);
  }
  SystemConfig no_lhb = c;
  no_lhb.use_lhb = false;
  time_ns t_lhb = hbfReadNs(c, bytes, layout);
  time_ns t_no = hbfReadNs(no_lhb, bytes, layout);
  time_ns now = device->get_time();
  time_ns free_at = device->status.flash_free_at;
  time_ns idle = std::max(0.0, now - free_at);
  time_ns hidden = std::min(idle, c.hbf_read_latency * 1e9);
  time_ns t = std::max(t_lhb, t_no - hidden);
  device->lhb_hidden_ns += t_no - t;
  device->lhb_aware_reads++;
  device->status.flash_free_at = std::max(now, free_at) + t;
  return t;
}

ExecStatus issueRamulator(Device_Ptr device, LayerType layer_type,
                          ProcessorType processor_type,
                          DRAMRequestType dram_request_type,
                          PIMOperandType pim_operand_type, Tensor_Ptr tensor) {
  assertFalse(tensor->in_hbf,
             "issueRamulator got an HBF tensor: Ramulator2 models HBM only. "
             "The caller must time HBF operands with hbfReadNs and combine "
             "them with h3MemoryDurationHbf (see LinearExecutionGPU).");
  CacheKey key = std::make_tuple(layer_type, processor_type, dram_request_type,
                                 tensor->getSize());
  ExecStatus exec_status;
  if (!device->checkExecutionCache(exec_status, key)) {
    DRAMRequest::Ptr dram_request = DRAMRequest::Create(dram_request_type);
    dram_request->AddOperand(tensor->getMemoryObject(), pim_operand_type);
    device->run_ramulator(dram_request);
    exec_status = device->dram_interface->getExecStatus();
    device->addExecutionCache(exec_status, key);
  }

  return exec_status;
};

ExecStatus getIdealMemoryStatus(Device_Ptr device, ProcessorType processor_type,
                          DRAMRequestType dram_request_type, Tensor_Ptr tensor) {

  ExecStatus exec_status;
  long total_size = tensor->getSize();
  device->run_ideal(dram_request_type, tensor);
  exec_status = device->dram_interface->getExecStatus();
  return exec_status;
};

}  // namespace llm_system
