#pragma once
// Memory trace: one CSV record per memory part of every executed operation,
// written for the timed decode steps (never for the dry pass, which does not
// execute operations). Off by default; writing it does not change any time.
//
// Config (log:): mem_trace (bool), mem_trace_path (CSV file),
//   mem_trace_steps (first N timed steps, default 1),
//   mem_trace_device (device rank, default 0; -1 = all devices).
//
// Columns:
//   step, device, layer, op (module name), part, tier, layout, direction, bytes, pages,
//   start_ns, part_ns, compute_ns, memory_ns, op_ns
// part     : weight / q_act / kv_private / kv_shared / act / comm
// tier     : HBM, HBF or NET (all-reduce)
// layer    : decoder layer from the module name (-1 = outside decoders)
// pages    : ceil(bytes / hbf_page_bytes) for HBF parts, else 0
// part_ns  : this part's own memory time (flash time for HBF parts, HBM or
//            link time for the rest), as computed by the timing model
// start_ns : the device time when the operation starts
// op_ns    : the operation's duration, max(compute, memory) as charged

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace llm_system {

struct MemTracePart {
  std::string part;
  std::string tier;
  std::string layout;
  std::string direction;
  double bytes = 0;
  double part_ns = 0;
};

class MemTrace {
 public:
  static MemTrace& get() {
    static MemTrace instance;
    return instance;
  }

  void configure(bool on, const std::string& path, int steps, int device,
                 double page_bytes) {
    enabled_ = on;
    steps_ = steps;
    device_ = device;
    page_bytes_ = page_bytes;
    if (!on) return;
    out_.open(path);
    out_ << "step,device,layer,op,part,tier,layout,direction,bytes,pages,"
            "start_ns,part_ns,compute_ns,memory_ns,op_ns\n";
    out_.precision(12);
  }

  // Called once at the start of every timed decode step.
  void beginStep() { step_++; }

  bool active(int device) const {
    return enabled_ && step_ >= 0 && step_ < steps_ &&
           (device_ < 0 || device_ == device);
  }

  // Parts reported by the timing functions of the operation being executed.
  void addPart(int device, MemTracePart p) {
    if (active(device)) pending_.push_back(std::move(p));
  }
  void clearParts() { pending_.clear(); }

  // Name of the module whose forward() is running (innermost last).
  void pushModule(const std::string& name) { modules_.push_back(name); }
  void popModule() { if (!modules_.empty()) modules_.pop_back(); }
  const std::string& module() const {
    static const std::string none = "-";
    return modules_.empty() ? none : modules_.back();
  }
  // Decoder layer index from a module name such as "::LLM::decoder_55::...".
  static int layerOf(const std::string& name) {
    auto pos = name.find("decoder_");
    if (pos == std::string::npos) return -1;
    return std::atoi(name.c_str() + pos + 8);
  }
  std::vector<MemTracePart> takeParts() {
    std::vector<MemTracePart> parts;
    parts.swap(pending_);
    return parts;
  }

  void write(int device, int layer, const std::string& op,
             const std::vector<MemTracePart>& parts, double start_ns,
             double compute_ns, double memory_ns, double op_ns) {
    if (!active(device)) return;
    for (const auto& p : parts) {
      double pages = (p.tier == "HBF" && page_bytes_ > 0)
                         ? std::ceil(p.bytes / page_bytes_)
                         : 0;
      out_ << step_ << "," << device << "," << layer << "," << op << ","
           << p.part << "," << p.tier << "," << p.layout << ","
           << p.direction << "," << p.bytes << "," << pages << ","
           << start_ns << "," << p.part_ns << "," << compute_ns << ","
           << memory_ns << "," << op_ns << "\n";
    }
  }

  ~MemTrace() {
    if (out_.is_open()) out_.close();
  }

 private:
  MemTrace() = default;
  bool enabled_ = false;
  int steps_ = 1;
  int device_ = 0;
  int step_ = -1;
  double page_bytes_ = 4096;
  std::ofstream out_;
  std::vector<MemTracePart> pending_;
  std::vector<std::string> modules_;
};

}  // namespace llm_system
