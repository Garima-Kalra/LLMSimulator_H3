#include <memory>

#include "common/type.h"
#include "dram/dram_interface.h"
#include "dram/dram_request.h"
#include "hardware/layer_impl.h"
#include "common/mem_trace.h"
#include "module/tensor.h"

namespace llm_system {
class DRAMRequest;
class Tensor;

using Tensor_Ptr = std::shared_ptr<Tensor>;
using DRAMRequest_Ptr = std::shared_ptr<DRAMRequest>;

ExecStatus AttentionGenExecutionGPU(Device_Ptr device,
                                    std::vector<Tensor_Ptr> tensor,
                                    BatchedSequence::Ptr sequences_metadata,
                                    LayerInfo layer_info, bool use_ramulator) {
  Tensor_Ptr input = tensor.at(0);
  Tensor_Ptr k_cache = tensor.at(1);
  Tensor_Ptr v_cache = tensor.at(2);

  // H3/CAG: when present, tensor.at(3)/(4) are the shared pre-computed
  // KV cache tensors (one handle each, aggregating bytes across all
  // KV heads), read once per iteration by the whole batch instead of
  // once per sequence -- see attention.cpp's *Gen constructors.
  bool cag = tensor.size() > 3;
  Tensor_Ptr k_cache_shared = cag ? tensor.at(3) : nullptr;
  Tensor_Ptr v_cache_shared = cag ? tensor.at(4) : nullptr;
  // H3: this device only attends to its 1/context_parallel_degree slice of
  // the shared cache (see attention.cpp's SelfAttentionGen constructor,
  // which sizes k/v_cache_shared identically) -- the cross-device combine
  // of these partial results happens afterward in SelfAttentionParallel.
  // sigma scales the attended/fetched span. Applied here (the cost path)
  // only -- stored capacity is unaffected, which is the point of selection.
  int shared_kv_cache_len =
      cag ? (int)(1.0 * device->model_config.shared_kv_cache_len /
                  device->model_config.context_parallel_degree *
                  device->config.shared_kv_sparsity)
          : 0;
  // KV cache bytes (private + shared) can run at a different precision
  // than activation bytes (Q reads, score matrix) -- see model_config.h.
  int kv_precision = device->model_config.kv_cache_precision_byte;
  // H3/CAG: when on, the shared context's attention work (FLOPs + score
  // activation bytes) is charged once for the whole batch rather than once
  // per sequence, so batch size does not inflate shared-attention latency
  // (paper Sec. II-A). See model_config.h and ASSUMPTIONS.md.
  bool amortize_shared = cag && device->model_config.cag_amortize_shared_compute;

  auto config = device->config;
  // eta: achieved fraction of peak for attention (default 1.0 = unchanged).
  hw_metric compute_peak_flops =
      config.compute_peak_flops * config.attn_compute_efficiency;
  hw_metric memory_bandwidth = config.memory_bandwidth;

  int head_dim = layer_info.head_dim;
  int num_heads = layer_info.num_heads;
  int num_kv_heads = layer_info.num_kv_heads;
  int attention_group_size = layer_info.attention_group_size;

  time_ns time = 0;

  int m, n, k;
  double flops, memory_size;
  double total_flops = 0;
  double total_memory_size = 0;

  time_ns compute_duration;
  time_ns memory_duration;
  time_ns total_duration = 0;

  ExecStatus exec_status;
  if (sequences_metadata->get_gen_process_token() == 0) {
    return exec_status;
  }

  // Scoring //
  std::vector<Sequence::Ptr> seq_list = sequences_metadata->get_gen();
  Sequence::Ptr seq;

  std::vector<int> shape = {1, head_dim};

  int num_seq = seq_list.size();

  int accumul_len = 0;
  time_ns accumul_compute_duration = 0;
  time_ns accumul_memory_duration = 0;
  for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
    seq = seq_list.at(seq_idx);

    m = seq->num_process_token;
    k = head_dim;
    int n_private = seq->current_len + seq->num_process_token;
    n = n_private + shared_kv_cache_len; // full context attended to (compute doesn't shrink under CAG)
    // Under the amortized model this sequence is charged only for its
    // private context; the shared context is added once after the loop.
    int n_charged = amortize_shared ? n_private : n;
    device->status.attn_dbg_n_private += n_private;
    device->status.attn_dbg_calls += 1;

    for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
      flops = m * k * n_charged * 2.0 * attention_group_size;
      total_flops += flops;

      // Q read + attn-score-output bytes scale with the charged context (real
      // activation sizes, activation precision); K-cache read bytes here
      // are the private portion only (HBM, KV-cache precision) -- the
      // shared portion is charged once below (HBF).
      // Q read + private K read. The score matrix (m x n_charged) is NOT
      // charged to HBM under flash attention: it is produced and consumed
      // tile-by-tile in SRAM and never round-trips. Charging it per sequence
      // over the full context added ~B x context bytes/iteration, which
      // swamped every real term at large batch.
      memory_size = 1.0 * m * k * num_heads / num_kv_heads * input->precision_byte
                   + 1.0 * k * n_private * kv_precision;
      if (!config.use_flash_attention) {
        memory_size += 1.0 * m * n_charged * num_heads / num_kv_heads * input->precision_byte;
      }
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
      device->status.attn_m_score_priv += memory_duration;
      device->status.attn_c_score += compute_duration;
    }
    accumul_len += n_private;
  }

  // H3/CAG (amortized model): one query-token's worth of Q*K^T against the
  // shared context, charged once for the whole batch instead of per sequence.
  if (amortize_shared) {
    for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
      flops = 1.0 * head_dim * shared_kv_cache_len * 2.0 * attention_group_size;
      total_flops += flops;

      // score-matrix activation bytes for the shared span. With flash
      // attention these are tiled in on-chip SRAM and never reach HBM, so
      // they are not charged -- matching the guard on the per-sequence path.
      memory_size = 0.0;
      if (!config.use_flash_attention) {
        memory_size = 1.0 * shared_kv_cache_len * num_heads / num_kv_heads * input->precision_byte;
      }
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      accumul_memory_duration += memory_size / memory_bandwidth * 1000 * 1000 * 1000;
    }
  }

  // Memory trace: private part of the score phase (Q + private K, HBM). Its
  // time is set after the Ramulator2 block below, which replaces it in
  // use_ramulator mode; the parts are written there, private first.
  MemTracePart trace_private_k{"kv_private_k", "HBM", "-", "R", total_memory_size, 0};
  MemTracePart trace_shared_k;
  double trace_bytes_before_ctx = 0;
  time_ns shared_memory_duration = 0;
  if (cag) {
    hw_metric shared_memory_size = 1.0 * num_kv_heads * head_dim * shared_kv_cache_len * kv_precision;
    total_memory_size += shared_memory_size;
    // Cost functions must not permanently resize model state: when
    // shared_kv_sparsity < 1, shared_kv_cache_len is the READ length, not the
    // STORED length, and overwriting the shape here would shrink what
    // checkH3MemorySize() sees. Snapshot, borrow, restore.
    auto k_shared_orig_shape = k_cache_shared->shape;
    k_cache_shared->setShape({shared_kv_cache_len, head_dim * num_kv_heads});
    ExecStatus temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, k_cache_shared);
    // use_ramulator: a shared cache kept in HBM is timed by Ramulator2 like
    // every other HBM tensor (in HBF it is timed by the flash model below).
    time_ns shared_hbm_device_ns = -1;
    if (use_ramulator && !k_cache_shared->in_hbf) {
      shared_hbm_device_ns =
          issueRamulator(device, LayerType::ATTENTION_GEN, ProcessorType::GPU,
                         DRAMRequestType::kRead, PIMOperandType::kDRAM,
                         k_cache_shared).memory_duration;
    }
    k_cache_shared->setShape(k_shared_orig_shape);
    exec_status += temp;
    hw_metric shared_hbm_bytes = k_cache_shared->in_hbf ? 0 : shared_memory_size;
    hw_metric shared_hbf_bytes = k_cache_shared->in_hbf ? shared_memory_size : 0;
    time_ns shared_flash_ns =
        hbfReadNsDevice(device, shared_hbf_bytes, config.shared_kv_layout);
    shared_memory_duration = h3MemoryDurationHbf(
        config, shared_hbm_bytes, shared_hbf_bytes, shared_flash_ns,
        shared_hbm_device_ns);
    trace_shared_k = {"kv_shared_k", k_cache_shared->in_hbf ? "HBF" : "HBM",
                      k_cache_shared->in_hbf ? config.shared_kv_layout : "-", "R",
                      shared_memory_size,
                      k_cache_shared->in_hbf ? shared_flash_ns : shared_memory_duration};
  }

  if (use_ramulator) {
    k_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp =
        issueRamulator(device, LayerType::ATTENTION_GEN, ProcessorType::GPU,
                       DRAMRequestType::kRead, PIMOperandType::kDRAM, k_cache);
    exec_status += temp;
    accumul_memory_duration = temp.memory_duration;
  }
  else {
    k_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, k_cache);
    exec_status += temp;
  }
  trace_private_k.part_ns = accumul_memory_duration;
  MemTrace::get().addPart(device->device_total_rank, trace_private_k);
  if (cag) MemTrace::get().addPart(device->device_total_rank, trace_shared_k);

  device->status.attn_compute_time += accumul_compute_duration;
  device->status.attn_memory_time += accumul_memory_duration + shared_memory_duration;
  device->status.attn_m_score_shared += shared_memory_duration;
  exec_status.total_duration +=
      std::max(accumul_compute_duration, accumul_memory_duration + shared_memory_duration);

  // Softmax //
  for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
    time_ns compute_duration = 0;
    time_ns memory_duration = 0;

    seq = seq_list.at(seq_idx);

    m = seq->num_process_token;
    n = seq->current_len + seq->num_process_token + shared_kv_cache_len; // softmax over the full attended context
    if (amortize_shared) {
      n = seq->current_len + seq->num_process_token; // shared span charged once below
    }

    flops = 7.0 * m * n * num_heads; // scale + mask + softmax
    total_flops += flops;

    compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;

    device->status.attn_compute_time += compute_duration;
    device->status.attn_c_softmax += compute_duration;
    exec_status.total_duration += compute_duration;
  }

  // H3/CAG (amortized model): softmax over the shared span, once per batch.
  if (amortize_shared) {
    flops = 7.0 * shared_kv_cache_len * num_heads;
    total_flops += flops;
    exec_status.total_duration +=
        flops / compute_peak_flops * 1000 * 1000 * 1000;
  }

  // Context //
  accumul_len = 0;
  accumul_compute_duration = 0;
  accumul_memory_duration = 0;
  trace_bytes_before_ctx = total_memory_size;
  for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
    seq = seq_list.at(seq_idx);

    m = seq->num_process_token;
    int k_private = seq->current_len + seq->num_process_token;
    k = k_private + shared_kv_cache_len; // full context attended to
    n = head_dim;
    // Under the amortized model this sequence is charged only for its
    // private context; the shared context is added once after the loop.
    int k_charged = amortize_shared ? k_private : k;

    for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
      flops = m * k_charged * n * 2.0 * attention_group_size;
      total_flops += flops;

      // attn-score read bytes scale with the charged context (real activation
      // size, activation precision); V-cache read bytes here are the
      // private portion only (HBM, KV-cache precision).
      // context output write + private V read; the score-matrix read
      // (m x k_charged) stays in SRAM under flash attention -- see scoring.
      memory_size = 1.0 * m * n * num_heads / num_kv_heads * input->precision_byte
                   + 1.0 * k_private * n * kv_precision;
      if (!config.use_flash_attention) {
        memory_size += 1.0 * m * k_charged * num_heads / num_kv_heads * input->precision_byte;
      }
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
      device->status.attn_m_ctx_priv += memory_duration;
      device->status.attn_c_ctx += compute_duration;
    }
    accumul_len += k_private;
  }

  // H3/CAG (amortized model): one query-token's worth of scores*V against the
  // shared context, charged once for the whole batch instead of per sequence.
  if (amortize_shared) {
    for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
      flops = 1.0 * shared_kv_cache_len * head_dim * 2.0 * attention_group_size;
      total_flops += flops;

      // Softmax-output activation bytes for the shared span. Same reasoning
      // as the scoring block above: flash attention keeps these in SRAM.
      memory_size = 0.0;
      if (!config.use_flash_attention) {
        memory_size = 1.0 * shared_kv_cache_len * num_heads / num_kv_heads * input->precision_byte;
      }
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      accumul_memory_duration += memory_size / memory_bandwidth * 1000 * 1000 * 1000;
    }
  }

  // Memory trace: private part of the context phase (private V, HBM); written
  // after the Ramulator2 block below, as for K.
  MemTracePart trace_private_v{"kv_private_v", "HBM", "-", "R",
                               total_memory_size - trace_bytes_before_ctx, 0};
  MemTracePart trace_shared_v;
  shared_memory_duration = 0;
  if (cag) {
    hw_metric shared_memory_size = 1.0 * num_kv_heads * shared_kv_cache_len * head_dim * kv_precision;
    total_memory_size += shared_memory_size;
    // Cost functions must not permanently resize model state: when
    // shared_kv_sparsity < 1, shared_kv_cache_len is the READ length, not the
    // STORED length, and overwriting the shape here would shrink what
    // checkH3MemorySize() sees. Snapshot, borrow, restore.
    auto v_shared_orig_shape = v_cache_shared->shape;
    v_cache_shared->setShape({shared_kv_cache_len, head_dim * num_kv_heads});
    ExecStatus temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, v_cache_shared);
    // use_ramulator: a shared cache kept in HBM is timed by Ramulator2 like
    // every other HBM tensor (in HBF it is timed by the flash model below).
    time_ns shared_hbm_device_ns = -1;
    if (use_ramulator && !v_cache_shared->in_hbf) {
      shared_hbm_device_ns =
          issueRamulator(device, LayerType::ATTENTION_GEN, ProcessorType::GPU,
                         DRAMRequestType::kRead, PIMOperandType::kDRAM,
                         v_cache_shared).memory_duration;
    }
    v_cache_shared->setShape(v_shared_orig_shape);
    exec_status += temp;
    hw_metric shared_hbm_bytes = v_cache_shared->in_hbf ? 0 : shared_memory_size;
    hw_metric shared_hbf_bytes = v_cache_shared->in_hbf ? shared_memory_size : 0;
    time_ns shared_flash_ns =
        hbfReadNsDevice(device, shared_hbf_bytes, config.shared_kv_layout);
    shared_memory_duration = h3MemoryDurationHbf(
        config, shared_hbm_bytes, shared_hbf_bytes, shared_flash_ns,
        shared_hbm_device_ns);
    trace_shared_v = {"kv_shared_v", v_cache_shared->in_hbf ? "HBF" : "HBM",
                      v_cache_shared->in_hbf ? config.shared_kv_layout : "-", "R",
                      shared_memory_size,
                      v_cache_shared->in_hbf ? shared_flash_ns : shared_memory_duration};
  }

  if (use_ramulator) {
    v_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp =
        issueRamulator(device, LayerType::ATTENTION_GEN, ProcessorType::GPU,
                       DRAMRequestType::kRead, PIMOperandType::kDRAM, v_cache);
    exec_status += temp;
    accumul_memory_duration = temp.memory_duration;
  }
  else {
    v_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, v_cache);
    exec_status += temp;
  }
  trace_private_v.part_ns = accumul_memory_duration;
  MemTrace::get().addPart(device->device_total_rank, trace_private_v);
  if (cag) MemTrace::get().addPart(device->device_total_rank, trace_shared_v);

  device->status.attn_compute_time += accumul_compute_duration;
  device->status.attn_memory_time += accumul_memory_duration + shared_memory_duration;
  device->status.attn_m_ctx_shared += shared_memory_duration;
  exec_status.total_duration +=
      std::max(accumul_compute_duration, accumul_memory_duration + shared_memory_duration);

  exec_status.compute_util = 1000.0 * 1000.0 * 1000.0 * total_flops /
                             compute_peak_flops / exec_status.total_duration;
  exec_status.memory_util = 1000.0 * 1000.0 * 1000.0 * total_memory_size /
                            memory_bandwidth / exec_status.total_duration;

  exec_status.flops = total_flops;
  exec_status.memory_size = total_memory_size;

  return exec_status;
};

ExecStatus AttentionGenExecutionLogic(Device_Ptr device,
                                      std::vector<Tensor_Ptr> tensor,
                                      BatchedSequence::Ptr sequences_metadata,
                                      LayerInfo layer_info,
                                      bool use_ramulator) {
  Tensor_Ptr input = tensor.at(0);
  Tensor_Ptr k_cache = tensor.at(1);
  Tensor_Ptr v_cache = tensor.at(2);

  auto config = device->config;
  hw_metric compute_peak_flops =
      config.logic_memory_bandwidth * config.logic_op_b;
  hw_metric memory_bandwidth = config.logic_memory_bandwidth;
  if(input->precision_byte == 1){
    compute_peak_flops *= 2;
  }

  int head_dim = layer_info.head_dim;
  int num_heads = layer_info.num_heads;
  int num_kv_heads = layer_info.num_kv_heads;
  int attention_group_size = layer_info.attention_group_size;

  time_ns time = 0;

  int m, n, k;
  double flops = 0;
  double memory_size = 0;
  double total_flops = 0;
  double total_memory_size = 0;

  time_ns compute_duration;
  time_ns memory_duration;
  time_ns total_duration = 0;

  ExecStatus exec_status;
  if (sequences_metadata->get_gen_process_token() == 0) {
    return exec_status;
  }

  // Scoring //
  std::vector<Sequence::Ptr> seq_list = sequences_metadata->get_gen();
  Sequence::Ptr seq;

  std::vector<int> shape = {1, head_dim};

  int num_seq = seq_list.size();

  int accumul_len = 0;
  time_ns accumul_compute_duration = 0;
  time_ns accumul_memory_duration = 0;

  for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
    seq = seq_list.at(seq_idx);

    m = seq->num_process_token;
    k = head_dim;
    n = seq->current_len + seq->num_process_token;

    for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
      flops = m * k * n * 2.0 * attention_group_size;
      total_flops += flops;

      memory_size = (k * n) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
    }
    int _n = (n + 3) / 4 * 4;
    accumul_len += _n;
  }

  if (use_ramulator) {
    k_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp =
        issueRamulator(device, LayerType::ATTENTION_GEN, ProcessorType::LOGIC,
                       DRAMRequestType::kGEMV, PIMOperandType::kSrc, k_cache);
    exec_status += temp;
    accumul_memory_duration = temp.memory_duration;
  }
  else {
    k_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, k_cache);
    exec_status += temp;
  }

  exec_status.total_duration +=
      std::max(accumul_compute_duration, accumul_memory_duration);

  // Context //
  accumul_len = 0;
  accumul_compute_duration = 0;
  accumul_memory_duration = 0;
  for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
    seq = seq_list.at(seq_idx);

    m = seq->num_process_token;
    k = seq->current_len + seq->num_process_token;
    n = head_dim;

    for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
      flops = m * k * n * 2.0 * attention_group_size;
      total_flops += flops;

      memory_size = (k * n) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
    }
    int _k = (k + 3) / 4 * 4;
    accumul_len += _k;
  }

  if (use_ramulator) {
    v_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp =
        issueRamulator(device, LayerType::ATTENTION_GEN, ProcessorType::LOGIC,
                       DRAMRequestType::kGEMV, PIMOperandType::kSrc, v_cache);
    exec_status += temp;
    accumul_memory_duration = temp.memory_duration;
  }
  else {
    v_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, v_cache);
    exec_status += temp;
  }

  exec_status.total_duration +=
      std::max(accumul_compute_duration, accumul_memory_duration);

  exec_status.compute_util = 1000.0 * 1000.0 * 1000.0 * total_flops /
                             compute_peak_flops / exec_status.total_duration;
  exec_status.memory_util = 1000.0 * 1000.0 * 1000.0 * total_memory_size /
                            memory_bandwidth / exec_status.total_duration;

  exec_status.flops = total_flops;
  exec_status.memory_size = total_memory_size;

  return exec_status;
};

ExecStatus AttentionGenExecutionPIM(Device_Ptr device,
                                    std::vector<Tensor_Ptr> tensor,
                                    BatchedSequence::Ptr sequences_metadata,
                                    LayerInfo layer_info, bool use_ramulator) {
  Tensor_Ptr input = tensor.at(0);
  Tensor_Ptr k_cache = tensor.at(1);
  Tensor_Ptr v_cache = tensor.at(2);

  auto config = device->config;
  hw_metric compute_peak_flops = config.pim_memory_bandwidth * config.pim_op_b;
  hw_metric memory_bandwidth = config.pim_memory_bandwidth;
  if(input->precision_byte == 1){
    compute_peak_flops *= 2;
  }

  int head_dim = layer_info.head_dim;
  int num_heads = layer_info.num_heads;
  int num_kv_heads = layer_info.num_kv_heads;
  int attention_group_size = layer_info.attention_group_size;

  time_ns time = 0;

  int m, n, k;
  double flops = 0;
  double memory_size = 0;
  double total_flops = 0;
  double total_memory_size = 0;

  time_ns compute_duration;
  time_ns memory_duration;
  time_ns total_duration = 0;

  ExecStatus exec_status;
  if (sequences_metadata->get_gen_process_token() == 0) {
    return exec_status;
  }

  // Scoring //
  std::vector<Sequence::Ptr> seq_list = sequences_metadata->get_gen();
  Sequence::Ptr seq;

  std::vector<int> shape = {1, head_dim};

  int num_seq = seq_list.size();

  int accumul_len = 0;
  time_ns accumul_compute_duration = 0;
  time_ns accumul_memory_duration = 0;

  for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
    seq = seq_list.at(seq_idx);

    m = seq->num_process_token;
    k = head_dim;
    n = seq->current_len + seq->num_process_token;

    for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
      flops = m * k * n * 2.0 * attention_group_size;
      total_flops += flops;

      memory_size = (k * n) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
    }
    int _n = (n + 3) / 4 * 4;
    accumul_len += _n;
  }

  if (use_ramulator) {
    k_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp =
        issueRamulator(device, LayerType::ATTENTION_GEN, ProcessorType::PIM,
                       DRAMRequestType::kGEMV, PIMOperandType::kSrc, k_cache);
    exec_status += temp;
    accumul_memory_duration = temp.memory_duration;
  }
  else {
    k_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, k_cache);
    exec_status += temp;
  }

  double opb = total_flops / total_memory_size;
  exec_status.total_duration += accumul_memory_duration * opb;

  // Softmax //

  // Context //
  accumul_len = 0;
  accumul_compute_duration = 0;
  accumul_memory_duration = 0;
  for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
    seq = seq_list.at(seq_idx);

    m = seq->num_process_token;
    k = seq->current_len + seq->num_process_token;
    n = head_dim;

    for (int kv_idx = 0; kv_idx < num_kv_heads; kv_idx++) {
      flops = m * k * n * 2.0 * attention_group_size;
      total_flops += flops;

      memory_size = (k * n) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
    }
    int _k = (k + 3) / 4 * 4;
    accumul_len += _k;
  }

  if (use_ramulator) {
    v_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp =
        issueRamulator(device, LayerType::ATTENTION_GEN, ProcessorType::PIM,
                       DRAMRequestType::kGEMV, PIMOperandType::kSrc, v_cache);
    exec_status += temp;
    accumul_memory_duration = temp.memory_duration;
  }
  else{
    v_cache->setShape({accumul_len, head_dim * num_kv_heads});
    ExecStatus temp;
    temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, v_cache);
    exec_status += temp;
  }

  opb = total_flops / total_memory_size;
  exec_status.total_duration += accumul_memory_duration * opb;

  // exec_status.total_duration = total_duration;

  exec_status.compute_util = 1000.0 * 1000.0 * 1000.0 * total_flops /
                             compute_peak_flops / exec_status.total_duration;
  exec_status.memory_util = 1000.0 * 1000.0 * 1000.0 * total_memory_size /
                            memory_bandwidth / exec_status.total_duration;

  exec_status.flops = total_flops;
  exec_status.memory_size = total_memory_size;

  return exec_status;
};

ExecStatus MultiLatentAttentionGenExecutionGPU(Device_Ptr device,
  std::vector<Tensor_Ptr> tensor,
  BatchedSequence::Ptr sequences_metadata,
  LayerInfo layer_info, bool use_ramulator) {

  Tensor_Ptr input = tensor.at(0);
  Tensor_Ptr k_cache = tensor.at(0);
  Tensor_Ptr v_cache = tensor.at(0);
  bool compressed_kv = true;
  if(tensor.size() > 1){ // not use compressed_kv
    compressed_kv = false;
    k_cache = tensor.at(1);
    v_cache = tensor.at(2);
  }

  auto config = device->config;
  hw_metric compute_peak_flops = config.compute_peak_flops;
  hw_metric memory_bandwidth = config.memory_bandwidth;

  int head_dim = layer_info.head_dim;
  int num_heads = layer_info.num_heads;
  int num_kv_heads = layer_info.num_kv_heads;
  int qk_rope_head_dim = layer_info.qk_rope_head_dim;
  bool use_flash_mla = layer_info.use_flash_mla;

  time_ns time = 0;

  int m, n, k;
  double flops, memory_size;
  double total_flops = 0;
  double total_memory_size = 0;

  time_ns compute_duration;
  time_ns memory_duration;
  time_ns total_duration = 0;

  ExecStatus exec_status;
  if (sequences_metadata->get_gen_process_token() == 0) {
    return exec_status;
  }

  std::vector<int> orig_shape = input->shape;
  std::vector<Sequence::Ptr> seq_list = sequences_metadata->get_gen();
  Sequence::Ptr seq;

  std::vector<int> shape = {1, head_dim};

  int num_seq = seq_list.size();

  int accumul_len = 0;
  time_ns accumul_compute_duration = 0;
  time_ns accumul_memory_duration = 0;

  if(use_flash_mla){
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = head_dim + qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      accumul_len += n;

      flops = 2.0 * m * (head_dim + qk_rope_head_dim) * n * num_heads + // score
              2.0 * m * (head_dim) * n * num_heads; // context
      total_flops += flops;


      memory_size = 1.0 * (m * (head_dim + qk_rope_head_dim) + // query
                    1.0 * n * (head_dim + qk_rope_head_dim) + // key
                    1.0 * n * head_dim + // value
                    1.0 * m * head_dim) * // output 
                    num_heads * input->precision_byte;
      total_memory_size += memory_size;

      accumul_compute_duration += flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += accumul_compute_duration;

      accumul_memory_duration +=
          memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      exec_status.memory_duration += accumul_memory_duration;
    }

    if(use_ramulator) {
      ExecStatus temp;

      // read query
      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);

      // read key
      input->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);                        

      // read value
      input->setShape({accumul_len, head_dim * num_heads});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);                        

      // write output
      input->setShape({num_seq, num_heads * head_dim});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);                        

      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({accumul_len, head_dim * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({num_seq, num_heads * head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }
  else{

    // Score //
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = head_dim + qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      for (int head_idx = 0; head_idx < num_heads; head_idx++) {
        flops = m * k * n * 2.0;
        total_flops += flops;

        memory_size = (m * k + k * n + m * n) * input->precision_byte;
        total_memory_size += memory_size;

        compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
        exec_status.compute_duration += compute_duration;
        accumul_compute_duration += compute_duration;

        memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
        accumul_memory_duration += memory_duration;
      }
      accumul_len += n;
    }

    if(use_ramulator) {
      ExecStatus temp;
      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);

      k_cache->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, k_cache);                        

      input->setShape({num_heads, accumul_len});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);                        

      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      k_cache->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, k_cache);
      exec_status += temp;

      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);

    // Softmax //
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      time_ns compute_duration = 0;
      time_ns memory_duration = 0;

      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      n = seq->current_len + seq->num_process_token;

      flops = 7.0 * m * n * num_heads; // scale + mask + softmax
      total_flops += flops;

      memory_size = (2.0 * m * n * num_heads) *input->precision_byte;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;

      if(use_ramulator){
        memory_duration = 0;
        
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;

        // store output
        temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;
      }
      else{
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
        exec_status += temp;

        // store output
        temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kWrite, input);
        exec_status += temp;
      }

      exec_status.total_duration += std::max(compute_duration, memory_duration);;
    }

    // Context //
    accumul_len = 0;
    accumul_compute_duration = 0;
    accumul_memory_duration = 0;
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = seq->current_len + seq->num_process_token;
      n = head_dim;

      for (int head_idx = 0; head_idx < num_heads; head_idx++) {
        flops = m * k * n * 2.0; 
        total_flops += flops;

        memory_size = (m * k + k * n + m * n) * input->precision_byte;
        total_memory_size += memory_size;

        compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
        exec_status.compute_duration += compute_duration;
        accumul_compute_duration += compute_duration;

        memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
        accumul_memory_duration += memory_duration;
      }
      accumul_len += k;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;
      ExecStatus temp;

      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
      
      v_cache->setShape({accumul_len, head_dim * num_heads});
      temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, v_cache);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      input->setShape({num_seq, num_heads * head_dim});
      temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
    }
    else{
      ExecStatus temp;
      
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      v_cache->setShape({accumul_len, head_dim * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, v_cache);
      exec_status += temp;

      input->setShape({num_seq, num_heads * head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }
    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }

  exec_status.compute_util = 1000.0 * 1000.0 * 1000.0 * total_flops /
  compute_peak_flops / exec_status.total_duration;
  exec_status.memory_util = 1000.0 * 1000.0 * 1000.0 * total_memory_size /
  memory_bandwidth / exec_status.total_duration;

  exec_status.flops = total_flops;
  exec_status.memory_size = total_memory_size;
  input->setShape(orig_shape); // restore orig shape of input
  return exec_status;
};

ExecStatus MultiLatentAttentionGenExecutionLogic(Device_Ptr device,
  std::vector<Tensor_Ptr> tensor,
  BatchedSequence::Ptr sequences_metadata,
  LayerInfo layer_info, bool use_ramulator) {

  Tensor_Ptr input = tensor.at(0);
  Tensor_Ptr k_cache = tensor.at(0);
  Tensor_Ptr v_cache = tensor.at(0);
  bool compressed_kv = true;
  if(tensor.size() > 1){ // not use compressed_kv
    compressed_kv = false;
    k_cache = tensor.at(1);
    v_cache = tensor.at(2);
  }

  auto config = device->config;
  hw_metric compute_peak_flops =
    config.logic_memory_bandwidth * config.logic_op_b;
  hw_metric memory_bandwidth = config.logic_memory_bandwidth;
  if(input->precision_byte == 1){
    compute_peak_flops *= 2;
  }

  int head_dim = layer_info.head_dim;
  int num_heads = layer_info.num_heads;
  int num_kv_heads = layer_info.num_kv_heads;
  int qk_rope_head_dim = layer_info.qk_rope_head_dim;
  int use_flash_mla = layer_info.use_flash_mla;

  time_ns time = 0;

  int m, n, k;
  double flops, memory_size;
  double total_flops = 0;
  double total_memory_size = 0;

  time_ns compute_duration;
  time_ns memory_duration;
  time_ns total_duration = 0;

  ExecStatus exec_status;
  if (sequences_metadata->get_gen_process_token() == 0) {
    return exec_status;
  }

  // Scoring //
  std::vector<Sequence::Ptr> seq_list = sequences_metadata->get_gen();
  Sequence::Ptr seq;
  std::vector<int> orig_shape = input->shape;

  std::vector<int> shape = {1, head_dim};

  int num_seq = seq_list.size();

  int accumul_len = 0;
  time_ns accumul_compute_duration = 0;
  time_ns accumul_memory_duration = 0;

  if(use_flash_mla){
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = head_dim + qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      accumul_len += n;

      flops = 2.0 * m * (head_dim + qk_rope_head_dim) * n * num_heads + // score
              2.0 * m * (head_dim) * n * num_heads; // context
      total_flops += flops;


      memory_size = 1.0 * (m * (head_dim + qk_rope_head_dim) + // query
                    1.0 * n * (head_dim + qk_rope_head_dim) + // key
                    1.0 * n * head_dim + // value
                    1.0 * m * head_dim) * // output 
                    num_heads * input->precision_byte;
      total_memory_size += memory_size;

      accumul_compute_duration += flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += accumul_compute_duration;

      accumul_memory_duration +=
          memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      exec_status.memory_duration += accumul_memory_duration;
    }

    if(use_ramulator) {
      ExecStatus temp;

      // read query
      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);

      // read key
      input->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);                        

      // read value
      input->setShape({accumul_len, head_dim * num_heads});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);                        

      // write output
      input->setShape({num_seq, num_heads * head_dim});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);                        

      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({accumul_len, head_dim * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({num_seq, num_heads * head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }
  else{

    // Score //
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = head_dim + qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      for (int head_idx = 0; head_idx < num_heads; head_idx++) {
        flops = m * k * n * 2.0;
        total_flops += flops;

        memory_size = (m * k + k * n + m * n) * input->precision_byte;
        total_memory_size += memory_size;

        compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
        exec_status.compute_duration += compute_duration;
        accumul_compute_duration += compute_duration;

        memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
        accumul_memory_duration += memory_duration;
      }
      accumul_len += n;
    }

    if(use_ramulator) {
      ExecStatus temp;
      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);

      k_cache->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, k_cache);                        

      input->setShape({num_heads, accumul_len});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);                        

      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      k_cache->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, k_cache);
      exec_status += temp;

      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);

    // Softmax //
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      time_ns compute_duration = 0;
      time_ns memory_duration = 0;

      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      n = seq->current_len + seq->num_process_token;

      flops = 7.0 * m * n * num_heads; // scale + mask + softmax
      total_flops += flops;

      memory_size = (2.0 * m * n * num_heads) *input->precision_byte;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;

      if(use_ramulator){
        memory_duration = 0;
        
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;

        // store output
        temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;
      }
      else{
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
        exec_status += temp;

        // store output
        temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kWrite, input);
        exec_status += temp;
      }

      exec_status.total_duration += std::max(compute_duration, memory_duration);;
    }

    // Context //
    accumul_len = 0;
    accumul_compute_duration = 0;
    accumul_memory_duration = 0;
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = seq->current_len + seq->num_process_token;
      n = head_dim;

      for (int head_idx = 0; head_idx < num_heads; head_idx++) {
        flops = m * k * n * 2.0; 
        total_flops += flops;

        memory_size = (m * k + k * n + m * n) * input->precision_byte;
        total_memory_size += memory_size;

        compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
        exec_status.compute_duration += compute_duration;
        accumul_compute_duration += compute_duration;

        memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
        accumul_memory_duration += memory_duration;
      }
      accumul_len += k;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;
      ExecStatus temp;

      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
      
      v_cache->setShape({accumul_len, head_dim * num_heads});
      temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, v_cache);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      input->setShape({num_seq, num_heads * head_dim});
      temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
    }
    else{
      ExecStatus temp;
      
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      v_cache->setShape({accumul_len, head_dim * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, v_cache);
      exec_status += temp;

      input->setShape({num_seq, num_heads * head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }
    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }

  exec_status.compute_util = 1000.0 * 1000.0 * 1000.0 * total_flops /
  compute_peak_flops / exec_status.total_duration;
  exec_status.memory_util = 1000.0 * 1000.0 * 1000.0 * total_memory_size /
  memory_bandwidth / exec_status.total_duration;

  exec_status.flops = total_flops;
  exec_status.memory_size = total_memory_size;
  input->setShape(orig_shape); // restore orig shape of input
  return exec_status;
};

ExecStatus MultiLatentAttentionGenExecutionPIM(Device_Ptr device,
  std::vector<Tensor_Ptr> tensor,
  BatchedSequence::Ptr sequences_metadata,
  LayerInfo layer_info, bool use_ramulator) {

  Tensor_Ptr input = tensor.at(0);
  Tensor_Ptr k_cache = tensor.at(0);
  Tensor_Ptr v_cache = tensor.at(0);
  bool compressed_kv = true;
  if(tensor.size() > 1){ // not use compressed_kv
    compressed_kv = false;
    k_cache = tensor.at(1);
    v_cache = tensor.at(2);
  }

  auto config = device->config;
  hw_metric compute_peak_flops = config.pim_memory_bandwidth * config.pim_op_b;
  hw_metric memory_bandwidth = config.pim_memory_bandwidth;
  if(input->precision_byte == 1){
    compute_peak_flops *= 2;
  }

  int head_dim = layer_info.head_dim;
  int num_heads = layer_info.num_heads;
  int num_kv_heads = layer_info.num_kv_heads;
  int qk_rope_head_dim = layer_info.qk_rope_head_dim;
  int use_flash_mla = layer_info.use_flash_mla;

  time_ns time = 0;

  int m, n, k;
  double flops, memory_size;
  double total_flops = 0;
  double total_memory_size = 0;

  time_ns compute_duration;
  time_ns memory_duration;
  time_ns total_duration = 0;

  ExecStatus exec_status;
  if (sequences_metadata->get_gen_process_token() == 0) {
    return exec_status;
  }

  // Scoring //
  std::vector<Sequence::Ptr> seq_list = sequences_metadata->get_gen();
  Sequence::Ptr seq;
  std::vector<int> orig_shape = input->shape;

  std::vector<int> shape = {1, head_dim};

  int num_seq = seq_list.size();

  int accumul_len = 0;
  time_ns accumul_compute_duration = 0;
  time_ns accumul_memory_duration = 0;

  if(use_flash_mla){
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = head_dim + qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      accumul_len += n;

      flops = 2.0 * m * (head_dim + qk_rope_head_dim) * n * num_heads + // score
              2.0 * m * (head_dim) * n * num_heads; // context
      total_flops += flops;


      memory_size = 1.0 * (m * (head_dim + qk_rope_head_dim) + // query
                    1.0 * n * (head_dim + qk_rope_head_dim) + // key
                    1.0 * n * head_dim + // value
                    1.0 * m * head_dim) * // output 
                    num_heads * input->precision_byte;
      total_memory_size += memory_size;

      accumul_compute_duration += flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += accumul_compute_duration;

      accumul_memory_duration +=
          memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      exec_status.memory_duration += accumul_memory_duration;
    }

    if(use_ramulator) {
      ExecStatus temp;

      // read query
      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);

      // read key
      input->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);                        

      // read value
      input->setShape({accumul_len, head_dim * num_heads});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);                        

      // write output
      input->setShape({num_seq, num_heads * head_dim});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);                        

      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({accumul_len, head_dim * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({num_seq, num_heads * head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }
  else{
    // Score //
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = head_dim + qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      for (int head_idx = 0; head_idx < num_heads; head_idx++) {
        flops = m * k * n * 2.0;
        total_flops += flops;

        memory_size = (m * k + k * n + m * n) * input->precision_byte;
        total_memory_size += memory_size;

        compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
        exec_status.compute_duration += compute_duration;
        accumul_compute_duration += compute_duration;

        memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
        accumul_memory_duration += memory_duration;
      }
      accumul_len += n;
    }

    if(use_ramulator) {
      ExecStatus temp;
      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);

      k_cache->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, k_cache);                        

      input->setShape({num_heads, accumul_len});
      temp += issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);                        

      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      input->setShape({num_seq * num_heads, head_dim + qk_rope_head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      k_cache->setShape({accumul_len, (head_dim + qk_rope_head_dim) * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, k_cache);
      exec_status += temp;

      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);

    // Softmax //
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      time_ns compute_duration = 0;
      time_ns memory_duration = 0;

      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      n = seq->current_len + seq->num_process_token;

      flops = 7.0 * m * n * num_heads; // scale + mask + softmax
      total_flops += flops;

      memory_size = (2.0 * m * n * num_heads) *input->precision_byte;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;

      if(use_ramulator){
        memory_duration = 0;
        
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;

        // store output
        temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;
      }
      else{
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
        exec_status += temp;

        // store output
        temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kWrite, input);
        exec_status += temp;
      }

      exec_status.total_duration += std::max(compute_duration, memory_duration);;
    }

    // Context //
    accumul_len = 0;
    accumul_compute_duration = 0;
    accumul_memory_duration = 0;
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = seq->current_len + seq->num_process_token;
      n = head_dim;

      for (int head_idx = 0; head_idx < num_heads; head_idx++) {
        flops = m * k * n * 2.0; 
        total_flops += flops;

        memory_size = (m * k + k * n + m * n) * input->precision_byte;
        total_memory_size += memory_size;

        compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
        exec_status.compute_duration += compute_duration;
        accumul_compute_duration += compute_duration;

        memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
        accumul_memory_duration += memory_duration;
      }
      accumul_len += k;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;
      ExecStatus temp;

      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
      
      v_cache->setShape({accumul_len, head_dim * num_heads});
      temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, v_cache);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      input->setShape({num_seq, num_heads * head_dim});
      temp = issueRamulator(device, LayerType::MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
    }
    else{
      ExecStatus temp;
      
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      v_cache->setShape({accumul_len, head_dim * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, v_cache);
      exec_status += temp;

      input->setShape({num_seq, num_heads * head_dim});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }
    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }

  exec_status.compute_util = 1000.0 * 1000.0 * 1000.0 * total_flops /
  compute_peak_flops / exec_status.total_duration;
  exec_status.memory_util = 1000.0 * 1000.0 * 1000.0 * total_memory_size /
  memory_bandwidth / exec_status.total_duration;

  exec_status.flops = total_flops;
  exec_status.memory_size = total_memory_size;
  input->setShape(orig_shape); // restore orig shape of input
  return exec_status;
};

ExecStatus AbsorbMLAGenExecutionGPU(Device_Ptr device,
  std::vector<Tensor_Ptr> tensor,
  BatchedSequence::Ptr sequences_metadata,
  LayerInfo layer_info, bool use_ramulator) {

  Tensor_Ptr input = tensor.at(0);

  auto config = device->config;
  hw_metric compute_peak_flops = config.compute_peak_flops;
  hw_metric memory_bandwidth = config.memory_bandwidth;

  int head_dim = layer_info.head_dim;
  int num_heads = layer_info.num_heads;
  int num_kv_heads = layer_info.num_kv_heads;
  int qk_rope_head_dim = layer_info.qk_rope_head_dim;
  int kv_lora_rank = layer_info.kv_lora_rank;
  bool use_flash_mla = layer_info.use_flash_mla;

  time_ns time = 0;

  int m, n, k;
  double flops, memory_size;
  double total_flops = 0;
  double total_memory_size = 0;

  time_ns compute_duration;
  time_ns memory_duration;
  time_ns total_duration = 0;

  ExecStatus exec_status;
  if (sequences_metadata->get_gen_process_token() == 0) {
    return exec_status;
  }

  std::vector<Sequence::Ptr> seq_list = sequences_metadata->get_gen();
  Sequence::Ptr seq;

  std::vector<int> orig_shape = input->shape;

  int num_seq = seq_list.size();

  int accumul_len = 0; // num_seq x seqLen
  time_ns accumul_compute_duration = 0;
  time_ns accumul_memory_duration = 0;

  if(use_flash_mla){
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = kv_lora_rank + qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      accumul_len += n;

      flops = 2.0 * num_heads * (kv_lora_rank + qk_rope_head_dim) * n + // score
              2.0 * num_heads * (kv_lora_rank) * n; // context
      total_flops += flops;


      memory_size = 1.0 * (num_heads * (kv_lora_rank + qk_rope_head_dim) + // query
                    1.0 * n * (kv_lora_rank + qk_rope_head_dim) + // latent kv and pe cache
                    1.0 * num_heads * kv_lora_rank) * // output 
                    input->precision_byte;
      total_memory_size += memory_size;

      accumul_compute_duration += flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += accumul_compute_duration;

      accumul_memory_duration +=
          memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      exec_status.memory_duration += accumul_memory_duration;
    }

    if(use_ramulator) {
      ExecStatus temp;

      // read query
      input->setShape({num_seq * num_heads, (kv_lora_rank + qk_rope_head_dim)});
      temp += issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);

      // read latent kv and pe cache
      input->setShape({accumul_len, (kv_lora_rank + qk_rope_head_dim)});
      temp += issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);                                          

      // write output
      input->setShape({num_seq, num_heads * kv_lora_rank});
      temp += issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);                        

      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      input->setShape({num_seq * num_heads, (kv_lora_rank + qk_rope_head_dim)});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({accumul_len, (kv_lora_rank + qk_rope_head_dim)});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({num_seq, num_heads * kv_lora_rank});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }
  else{
    // Scoring for NoPE//
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = kv_lora_rank;
      n = seq->current_len + seq->num_process_token;

      flops = 1.0 * m * k * n * 2.0 * num_heads;
      total_flops += flops;

      memory_size = (1.0 * m * k * num_heads + 1.0 * k * n + 1.0 * m * n * num_heads) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
      accumul_len += n;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;

      ExecStatus temp;

      // read input
      input->setShape({num_seq, (1 * kv_lora_rank) * num_heads});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // read compressed_KV
      input->setShape({kv_lora_rank, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
              DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
    }
    else{
      ExecStatus temp;

      // read input
      input->setShape({num_seq, (1 * kv_lora_rank) * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      // read compressed_KV
      input->setShape({kv_lora_rank, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);

    // Scoring for RoPE//
    accumul_len = 0;
    accumul_compute_duration = 0;
    accumul_memory_duration = 0;
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      flops = 1.0 * m * k * n * 2.0 * num_heads;
      total_flops += flops;

      memory_size = (1.0 * m * k * num_heads + 1.0 * k * n + 1.0 * m * n * num_heads) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
      
      accumul_len += n;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;

      ExecStatus temp;

      // read input
      input->setShape({num_seq, qk_rope_head_dim * num_heads});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // read latent_PE
      input->setShape({qk_rope_head_dim, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
              DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      // read input
      input->setShape({num_seq, qk_rope_head_dim * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      // read latent_PE
      input->setShape({qk_rope_head_dim, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }
    
    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);


    // Scale + mask + Softmax //
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      time_ns compute_duration = 0;
      time_ns memory_duration = 0;

      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      n = seq->current_len + seq->num_process_token;

      flops = 7.0 * m * n * num_heads; // scale + mask + softmax
      total_flops += flops;

      memory_size = (2.0 * m * n * num_heads) * input->precision_byte;
      total_memory_size += memory_size;
      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;

      if(use_ramulator){
        memory_duration = 0;
        
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
                DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;

        // store output
        temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
                DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;
      }
      else{
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
        exec_status += temp;

        // store output
        temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kWrite, input);
        exec_status += temp;
      }

      exec_status.total_duration += std::max(compute_duration, memory_duration);;
    }

    // Context //
    accumul_len = 0;
    accumul_compute_duration = 0;
    accumul_memory_duration = 0;
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = seq->current_len + seq->num_process_token;
      n = kv_lora_rank;

      flops = 1.0 * m * k * n * 2.0 * num_heads;
      total_flops += flops;
      memory_size = (1.0 * m * k * num_heads + 1.0 * k * n +
        1.0 * m * n * num_heads) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
      accumul_len += k;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;

      ExecStatus temp;

      // read score output
      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // read compressed_kv
      input->setShape({accumul_len, kv_lora_rank});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;


      // store context out
      input->setShape({num_seq * kv_lora_rank, num_heads});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::GPU,
              DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
    }
    else{
      ExecStatus temp;

      // read score output
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      // read compressed_kv
      input->setShape({accumul_len, kv_lora_rank});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kRead, input);
      exec_status += temp;

      // store context out
      input->setShape({num_seq * kv_lora_rank, num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::GPU, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }

  // exec_status.total_duration = total_duration;

  exec_status.compute_util = 1000.0 * 1000.0 * 1000.0 * total_flops /
  compute_peak_flops / exec_status.total_duration;
  exec_status.memory_util = 1000.0 * 1000.0 * 1000.0 * total_memory_size /
  memory_bandwidth / exec_status.total_duration;

  exec_status.flops = total_flops;
  exec_status.memory_size = total_memory_size;

  input->setShape(orig_shape); // restore orig shape of input
  return exec_status;
};

ExecStatus AbsorbMLAGenExecutionLogic(Device_Ptr device,
  std::vector<Tensor_Ptr> tensor,
  BatchedSequence::Ptr sequences_metadata,
  LayerInfo layer_info, bool use_ramulator) {

  Tensor_Ptr input = tensor.at(0);

  auto config = device->config;
  hw_metric compute_peak_flops =
      config.logic_memory_bandwidth * config.logic_op_b;
  hw_metric memory_bandwidth = config.logic_memory_bandwidth;
  if(input->precision_byte == 1){
    compute_peak_flops *= 2;
  }

  int head_dim = layer_info.head_dim;
  int num_heads = layer_info.num_heads;
  int num_kv_heads = layer_info.num_kv_heads;
  int qk_rope_head_dim = layer_info.qk_rope_head_dim;
  int kv_lora_rank = layer_info.kv_lora_rank;
  bool use_flash_mla = layer_info.use_flash_mla;

  time_ns time = 0;

  int m, n, k;
  double flops, memory_size;
  double total_flops = 0;
  double total_memory_size = 0;

  time_ns compute_duration;
  time_ns memory_duration;
  time_ns total_duration = 0;

  ExecStatus exec_status;
  if (sequences_metadata->get_gen_process_token() == 0) {
    return exec_status;
  }

  std::vector<Sequence::Ptr> seq_list = sequences_metadata->get_gen();
  Sequence::Ptr seq;

  std::vector<int> orig_shape = input->shape;

  int num_seq = seq_list.size();

  int accumul_len = 0; // num_seq x seqLen
  time_ns accumul_compute_duration = 0;
  time_ns accumul_memory_duration = 0;

  if(use_flash_mla){
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = kv_lora_rank + qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      accumul_len += n;

      flops = 2.0 * num_heads * (kv_lora_rank + qk_rope_head_dim) * n + // score
              2.0 * num_heads * (kv_lora_rank) * n; // context
      total_flops += flops;


      memory_size = 1.0 * (num_heads * (kv_lora_rank + qk_rope_head_dim) + // query
                    1.0 * n * (kv_lora_rank + qk_rope_head_dim) + // latent kv and pe cache
                    1.0 * num_heads * kv_lora_rank) * // output 
                    input->precision_byte;
      total_memory_size += memory_size;

      accumul_compute_duration += flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += accumul_compute_duration;

      accumul_memory_duration +=
          memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      exec_status.memory_duration += accumul_memory_duration;
    }

    if(use_ramulator) {
      ExecStatus temp;

      // read query
      input->setShape({num_seq * num_heads, (kv_lora_rank + qk_rope_head_dim)});
      temp += issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);

      // read latent kv and pe cache
      input->setShape({accumul_len, (kv_lora_rank + qk_rope_head_dim)});
      temp += issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);                                          

      // write output
      input->setShape({num_seq, num_heads * kv_lora_rank});
      temp += issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);                        

      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      input->setShape({num_seq * num_heads, (kv_lora_rank + qk_rope_head_dim)});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({accumul_len, (kv_lora_rank + qk_rope_head_dim)});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({num_seq, num_heads * kv_lora_rank});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }
  else{
    
    // Scoring for NoPE//
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = kv_lora_rank;
      n = seq->current_len + seq->num_process_token;

      flops = 1.0 * m * k * n * 2.0 * num_heads;
      total_flops += flops;

      memory_size = (1.0 * m * k * num_heads + 1.0 * k * n + 1.0 * m * n * num_heads) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
      accumul_len += n;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;

      ExecStatus temp;

      // read input
      input->setShape({num_seq, (1 * kv_lora_rank) * num_heads});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // read compressed_KV
      input->setShape({kv_lora_rank, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
              DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
    }
    else{
      ExecStatus temp;

      // read input
      input->setShape({num_seq, (1 * kv_lora_rank) * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      // read compressed_KV
      input->setShape({kv_lora_rank, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);

    // Scoring for RoPE//
    accumul_len = 0;
    accumul_compute_duration = 0;
    accumul_memory_duration = 0;
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      flops = 1.0 * m * k * n * 2.0 * num_heads;
      total_flops += flops;

      memory_size = (1.0 * m * k * num_heads + 1.0 * k * n + 1.0 * m * n * num_heads) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
      
      accumul_len += n;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;

      ExecStatus temp;

      // read input
      input->setShape({num_seq, qk_rope_head_dim * num_heads});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // read latent_PE
      input->setShape({qk_rope_head_dim, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
              DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      // read input
      input->setShape({num_seq, qk_rope_head_dim * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      // read latent_PE
      input->setShape({qk_rope_head_dim, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }
    
    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);


    // Scale + mask + Softmax //
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      time_ns compute_duration = 0;
      time_ns memory_duration = 0;

      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      n = seq->current_len + seq->num_process_token;

      flops = 7.0 * m * n * num_heads; // scale + mask + softmax
      total_flops += flops;

      memory_size = (2.0 * m * n * num_heads) * input->precision_byte;
      total_memory_size += memory_size;
      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;

      if(use_ramulator){
        memory_duration = 0;
        
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
                DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;

        // store output
        temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
                DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;
      }
      else{
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
        exec_status += temp;

        // store output
        temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kWrite, input);
        exec_status += temp;
      }

      exec_status.total_duration += std::max(compute_duration, memory_duration);;
    }

    // Context //
    accumul_len = 0;
    accumul_compute_duration = 0;
    accumul_memory_duration = 0;
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = seq->current_len + seq->num_process_token;
      n = kv_lora_rank;

      flops = 1.0 * m * k * n * 2.0 * num_heads;
      total_flops += flops;
      memory_size = (1.0 * m * k * num_heads + 1.0 * k * n +
        1.0 * m * n * num_heads) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;

      // k_cache->setShape(shape);
      accumul_len += k;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;

      ExecStatus temp;

      // read score output
      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // read compressed_kv
      input->setShape({accumul_len, kv_lora_rank});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // store context out
      input->setShape({num_seq * kv_lora_rank, num_heads});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::LOGIC,
              DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
    }
    else{
      ExecStatus temp;

      // read score output
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;

      // read compressed_kv
      input->setShape({accumul_len, kv_lora_rank});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kRead, input);
      exec_status += temp;
      
      // store context out
      input->setShape({num_seq * kv_lora_rank, num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::LOGIC, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }

  exec_status.compute_util = 1000.0 * 1000.0 * 1000.0 * total_flops /
  compute_peak_flops / exec_status.total_duration;
  exec_status.memory_util = 1000.0 * 1000.0 * 1000.0 * total_memory_size /
  memory_bandwidth / exec_status.total_duration;

  exec_status.flops = total_flops;
  exec_status.memory_size = total_memory_size;

  input->setShape(orig_shape); // restore orig shape of input
  return exec_status;
};

ExecStatus AbsorbMLAGenExecutionPIM(Device_Ptr device,
  std::vector<Tensor_Ptr> tensor,
  BatchedSequence::Ptr sequences_metadata,
  LayerInfo layer_info, bool use_ramulator) {

  Tensor_Ptr input = tensor.at(0);

  auto config = device->config;
  hw_metric compute_peak_flops = config.pim_memory_bandwidth * config.pim_op_b;
  hw_metric memory_bandwidth = config.pim_memory_bandwidth;
  if(input->precision_byte == 1){
    compute_peak_flops *= 2;
  }

  int head_dim = layer_info.head_dim;
  int num_heads = layer_info.num_heads;
  int num_kv_heads = layer_info.num_kv_heads;
  int qk_rope_head_dim = layer_info.qk_rope_head_dim;
  int kv_lora_rank = layer_info.kv_lora_rank;
  bool use_flash_mla = layer_info.use_flash_mla;

  time_ns time = 0;

  int m, n, k;
  double flops, memory_size;
  double total_flops = 0;
  double total_memory_size = 0;

  time_ns compute_duration;
  time_ns memory_duration;
  time_ns total_duration = 0;

  ExecStatus exec_status;
  if (sequences_metadata->get_gen_process_token() == 0) {
    return exec_status;
  }

  std::vector<Sequence::Ptr> seq_list = sequences_metadata->get_gen();
  Sequence::Ptr seq;

  std::vector<int> orig_shape = input->shape;

  int num_seq = seq_list.size();

  int accumul_len = 0; // num_seq x seqLen
  time_ns accumul_compute_duration = 0;
  time_ns accumul_memory_duration = 0;
  if(use_flash_mla){
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = kv_lora_rank + qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      accumul_len += n;

      flops = 2.0 * num_heads * (kv_lora_rank + qk_rope_head_dim) * n + // score
              2.0 * num_heads * (kv_lora_rank) * n; // context
      total_flops += flops;


      memory_size = 1.0 * (num_heads * (kv_lora_rank + qk_rope_head_dim) + // query
                    1.0 * n * (kv_lora_rank + qk_rope_head_dim) + // latent kv and pe cache
                    1.0 * num_heads * kv_lora_rank) * // output 
                    input->precision_byte;
      total_memory_size += memory_size;

      accumul_compute_duration += flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += accumul_compute_duration;

      accumul_memory_duration +=
          memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      exec_status.memory_duration += accumul_memory_duration;
    }

    if(use_ramulator) {
      ExecStatus temp;

      // read query
      input->setShape({num_seq * num_heads, (kv_lora_rank + qk_rope_head_dim)});
      temp += issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);

      // read latent kv and pe cache
      input->setShape({accumul_len, (kv_lora_rank + qk_rope_head_dim)});
      temp += issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kRead, PIMOperandType::kDRAM, input);                                          

      // write output
      input->setShape({num_seq, num_heads * kv_lora_rank});
      temp += issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
                            DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);                        

      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      input->setShape({num_seq * num_heads, (kv_lora_rank + qk_rope_head_dim)});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({accumul_len, (kv_lora_rank + qk_rope_head_dim)});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      input->setShape({num_seq, num_heads * kv_lora_rank});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }
  else{  
    // Scoring for NoPE//
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = kv_lora_rank;
      n = seq->current_len + seq->num_process_token;

      flops = 1.0 * m * k * n * 2.0 * num_heads;
      total_flops += flops;

      memory_size = (1.0 * m * k * num_heads + 1.0 * k * n + 1.0 * m * n * num_heads) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
      accumul_len += n;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;

      ExecStatus temp;

      // read input
      input->setShape({num_seq, (1 * kv_lora_rank) * num_heads});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // read compressed_KV
      input->setShape({kv_lora_rank, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
              DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
    }
    else{
      ExecStatus temp;

      // read input
      input->setShape({num_seq, (1 * kv_lora_rank) * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      // read compressed_KV
      input->setShape({kv_lora_rank, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);

    // Scoring for RoPE//
    accumul_len = 0;
    accumul_compute_duration = 0;
    accumul_memory_duration = 0;
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = qk_rope_head_dim;
      n = seq->current_len + seq->num_process_token;

      flops = 1.0 * m * k * n * 2.0 * num_heads;
      total_flops += flops;

      memory_size = (1.0 * m * k * num_heads + 1.0 * k * n + 1.0 * m * n * num_heads) * input->precision_byte;
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
      
      accumul_len += n;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;

      ExecStatus temp;

      // read input
      input->setShape({num_seq, qk_rope_head_dim * num_heads});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // read latent_PE
      input->setShape({qk_rope_head_dim, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
              DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration = temp.memory_duration;
    }
    else{
      ExecStatus temp;

      // read input
      input->setShape({num_seq, qk_rope_head_dim * num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      // read latent_PE
      input->setShape({qk_rope_head_dim, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      // store intermediate value
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }
    
    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);


    // Scale + mask + Softmax //
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      time_ns compute_duration = 0;
      time_ns memory_duration = 0;

      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      n = seq->current_len + seq->num_process_token;

      flops = 7.0 * m * n * num_heads; // scale + mask + softmax
      total_flops += flops;

      memory_size = (2.0 * m * n * num_heads) * input->precision_byte;
      total_memory_size += memory_size;
      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;

      if(use_ramulator){
        memory_duration = 0;
        
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
                DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;

        // store output
        temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
                DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
        exec_status += temp;
        memory_duration += temp.memory_duration;
      }
      else{
        ExecStatus temp;

        // read input
        input->setShape({m, n * num_heads});
        temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
        exec_status += temp;

        // store output
        temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kWrite, input);
        exec_status += temp;
      }

      exec_status.total_duration += std::max(compute_duration, memory_duration);;
    }

    // Context //
    accumul_len = 0;
    accumul_compute_duration = 0;
    accumul_memory_duration = 0;
    for (int seq_idx = 0; seq_idx < num_seq; seq_idx++) {
      seq = seq_list.at(seq_idx);

      m = seq->num_process_token;
      k = seq->current_len + seq->num_process_token;
      n = kv_lora_rank;

      flops = 1.0 * m * k * n * 2.0 * num_heads;
      total_flops += flops;
      memory_size = (1.0 * m * k * num_heads + 1.0 * k * n +
        1.0 * m * n * num_heads) * input->precision_byte;
    
      total_memory_size += memory_size;

      compute_duration = flops / compute_peak_flops * 1000 * 1000 * 1000;
      exec_status.compute_duration += compute_duration;
      accumul_compute_duration += compute_duration;

      memory_duration = memory_size / memory_bandwidth * 1000 * 1000 * 1000;
      accumul_memory_duration += memory_duration;
      accumul_len += k;
    }

    if (use_ramulator) {
      accumul_memory_duration = 0;

      ExecStatus temp;

      // read score output
      input->setShape({num_heads, accumul_len});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;

      // read compressed_kv
      input->setShape({accumul_len, kv_lora_rank});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
              DRAMRequestType::kRead, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
    
      // store context out
      input->setShape({num_seq * kv_lora_rank, num_heads});
      temp = issueRamulator(device, LayerType::ABSORBED_MLA_GEN, ProcessorType::PIM,
              DRAMRequestType::kWrite, PIMOperandType::kDRAM, input);
      exec_status += temp;
      accumul_memory_duration += temp.memory_duration;
    }
    else{
      ExecStatus temp;

      // read score output
      input->setShape({num_heads, accumul_len});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      // read compressed_kv
      input->setShape({accumul_len, kv_lora_rank});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kRead, input);
      exec_status += temp;

      // store context out
      input->setShape({num_seq * kv_lora_rank, num_heads});
      temp = getIdealMemoryStatus(device, ProcessorType::PIM, DRAMRequestType::kWrite, input);
      exec_status += temp;
    }

    exec_status.total_duration += std::max(accumul_compute_duration, accumul_memory_duration);
  }

  exec_status.compute_util = 1000.0 * 1000.0 * 1000.0 * total_flops /
  compute_peak_flops / exec_status.total_duration;
  exec_status.memory_util = 1000.0 * 1000.0 * 1000.0 * total_memory_size /
  memory_bandwidth / exec_status.total_duration;

  exec_status.flops = total_flops;
  exec_status.memory_size = total_memory_size;

  input->setShape(orig_shape); // restore orig shape of input
  return exec_status;
};

}  // namespace llm_system