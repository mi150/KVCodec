// SPDX-License-Identifier: Apache-2.0

#include <pybind11/pybind11.h>
#include "mem_kernels.cuh"
#include "cachegen_kernels.cuh"
#include "pos_kernels.cuh"
#include "mem_alloc.h"
#include "utils.h"
#include <torch/torch.h>
#include <iostream>

namespace py = pybind11;

// Jinghan: forward declaration
void decode_video_to_tensors_cpp(const std::string& video_file,
                                 at::Tensor output_buffer,
                                 int st, int end,
                                 int seq_len, int gpu_id,
                                 int headnum, int headdim);

void decode_video_to_paged_memory_cpp(
    const std::string& video_file,
    const at::Tensor& kv_cache_pointers,
    const at::Tensor& slot_mapping,
    int st, int end,
    int seq_len, int gpu_id,
    int headnum, int headdim,
    int page_buffer_size,
    const c10::optional<at::Tensor>& max_key_tensor,
    const c10::optional<at::Tensor>& max_value_tensor,
    const c10::optional<at::Tensor>& reshape_params);

std::string build_gst_decode_pipeline_desc(const std::string& video_file, int gpu_id);
std::pair<double, int64_t> run_gst_decode_profile(const std::string& video_file, int gpu_id);
void decode_video_to_tensor_simple_cpp(
    const std::string& video_file,
    at::Tensor output_buffer,
    int gpu_id);

PYBIND11_MODULE(c_ops, m) {
  m.def("multi_layer_kv_transfer", &multi_layer_kv_transfer);
  m.def("multi_layer_kv_transfer_unilateral",
        &multi_layer_kv_transfer_unilateral);
  m.def("single_layer_kv_transfer", &single_layer_kv_transfer);
  m.def("load_and_reshape_flash", &load_and_reshape_flash);
  m.def("reshape_and_cache_back_flash", &reshape_and_cache_back_flash);
  m.def("encode_fast_new", &encode_cuda_new);
  m.def("decode_fast_new", &decode_cuda_new);
  m.def("decode_fast_prefsum", &decode_cuda_prefsum);
  m.def("calculate_cdf", &calculate_cdf);
  m.def("rotary_embedding_k_fused", &rotary_embedding_k_fused);
  m.def("alloc_pinned_ptr", &alloc_pinned_ptr);
  m.def("free_pinned_ptr", &free_pinned_ptr);
  m.def("alloc_pinned_numa_ptr", &alloc_pinned_numa_ptr);
  m.def("free_pinned_numa_ptr", &free_pinned_numa_ptr);
  m.def("get_gpu_pci_bus_id", &get_gpu_pci_bus_id);
  m.def("decode_video_to_tensors_cpp", &decode_video_to_tensors_cpp, py::call_guard<py::gil_scoped_release>()); //Jinghan
  m.def("decode_video_to_paged_memory_cpp", &decode_video_to_paged_memory_cpp, 
        py::arg("video_file"),
        py::arg("kv_cache_pointers"),
        py::arg("slot_mapping"),
        py::arg("st"),
        py::arg("end"),
        py::arg("seq_len"),
        py::arg("gpu_id"),
        py::arg("headnum"),
        py::arg("headdim"),
        py::arg("page_buffer_size"),
        py::arg("max_key_tensor") = py::none(),
        py::arg("max_value_tensor") = py::none(),
        py::arg("reshape_params") = py::none(),
        py::call_guard<py::gil_scoped_release>());
  m.def("sparse_frame_kv_transfer", &sparse_frame_kv_transfer);
  m.def("build_gst_decode_pipeline_desc", &build_gst_decode_pipeline_desc,
        py::arg("video_file"), py::arg("gpu_id") = 0);
  m.def("run_gst_decode_profile", &run_gst_decode_profile,
        py::arg("video_file"), py::arg("gpu_id") = 0,
        py::call_guard<py::gil_scoped_release>());
  m.def("decode_video_to_tensor_simple_cpp", &decode_video_to_tensor_simple_cpp,
        py::arg("video_file"), py::arg("output_buffer"), py::arg("gpu_id"),
        py::call_guard<py::gil_scoped_release>());
}
