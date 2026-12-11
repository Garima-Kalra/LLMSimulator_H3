
#include "lm_head.h"

#include "common/assert.h"
#include "hardware/hardware_config.h"
// LmHead //

namespace llm_system {

LmHead::LmHead(std::string& prefix, std::string& name,
                     ModelConfig model_config, std::vector<int> device_list,
                     Device::Ptr device)
    : Module(prefix, name, device, device_list, true),
      model_config(model_config) {
  int hidden_dimension = model_config.hidden_dim;
  int n_vocab = model_config.n_vocab;
  // With lm_head_compute, each device holds its vocab slice, as in
  // vocab-parallel serving (Megatron, vLLM).
  if (model_config.lm_head_compute && model_config.ne_tp_dg > 1) {
    n_vocab = (n_vocab + model_config.ne_tp_dg - 1) / model_config.ne_tp_dg;
  }
  std::vector<int> wgt_shape = {hidden_dimension, n_vocab};
  std::vector<int> act_shape = {1, hidden_dimension};

  Tensor::Ptr LmHead = Tensor::Create("lm_head_wgt", wgt_shape, "weight", device, device->model_config.precision_byte);
  Tensor::Ptr output = Tensor::Create("Hidden vector", act_shape, "act", device, device->model_config.precision_byte);
  add_tensor(LmHead);
  add_tensor(output);
}

Tensor::Ptr LmHead::forward(const Tensor::Ptr input,
                               BatchedSequence::Ptr sequences_metadata) {
  int m = sequences_metadata->get_process_token();
  int n = model_config.n_vocab;

  if (!model_config.lm_head_compute) {
    // Previous behaviour: logits produced at no cost.
    std::vector<int> shape = {m, n};
    Tensor::Ptr output = get_activation("Hidden vector", shape);
    return output;
  }

  // One GEMM per step over this device's vocab slice: compute plus the
  // weight read (from HBF when weights live there). The logits gather across
  // devices is not modelled (m x vocab values, small next to the weights).
  Tensor::Ptr W = tensor_list.at("lm_head_wgt");
  assertTrue(input->shape.size() == 2 && input->shape[1] == W->shape[0],
             "lm_head: input width does not match hidden dimension");
  std::vector<int> shape = {input->shape[0], W->shape[1]};
  Tensor::Ptr output = get_activation("Hidden vector", shape);
  std::vector<Tensor::Ptr> tensors = {input, W, output};
  LayerInfo info;
  info.processor_type = device->config.processor_type;  // as in Linear
  device->execution(LayerType::LINEAR, tensors, sequences_metadata, info);
  return output;
}

}  // namespace llm_system