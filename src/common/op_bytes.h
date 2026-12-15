#pragma once
// Bytes per operation taken from a real GPU memory trace (simulation:
// op_bytes_file). Off by default. When set, every operation listed in the
// file is charged the file's bytes instead of the model's own byte count;
// the time is still computed by the simulator's memory models (HBM
// bandwidth, flash model, shared link). Operations not in the file keep the
// model's own time. Used to drive LLMSimulator and HBFSim with the same
// traffic (scripts/validation/real_trace_to_op_bytes.py writes the file).
//
// File: CSV with header module,weight_bytes,other_bytes,kernels. module is
// the LLMSimulator module name (e.g. ::LLM::decoder_0::attention::
// attn_qkv_proj::Linear); weight_bytes go to the weight tier (HBF when
// use_hbf, else HBM), other_bytes (activations, KV cache) to HBM.

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace llm_system {

struct OpBytesEntry {
  double weight_bytes = 0;
  double other_bytes = 0;
};

class OpBytes {
 public:
  static OpBytes& get() {
    static OpBytes instance;
    return instance;
  }

  void load(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("op_bytes_file not found: " + path);
    std::string line;
    std::getline(in, line);  // header
    if (line.rfind("module,weight_bytes,other_bytes", 0) != 0)
      throw std::runtime_error("op_bytes_file has an unexpected header: " + path);
    while (std::getline(in, line)) {
      if (line.empty()) continue;
      std::stringstream ss(line);
      std::string module, w, o;
      std::getline(ss, module, ',');
      std::getline(ss, w, ',');
      std::getline(ss, o, ',');
      table_[module] = {std::stod(w), std::stod(o)};
    }
    enabled_ = true;
  }

  bool enabled() const { return enabled_; }
  size_t size() const { return table_.size(); }

  const OpBytesEntry* find(const std::string& module) {
    auto it = table_.find(module);
    if (it == table_.end()) return nullptr;
    applied_++;
    return &it->second;
  }
  long applied() const { return applied_; }

 private:
  bool enabled_ = false;
  long applied_ = 0;
  std::unordered_map<std::string, OpBytesEntry> table_;
};

}  // namespace llm_system
