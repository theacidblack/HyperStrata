// src/hyper/arch/qwen4/attention/qwen4_attend_flash.cu - the one translation unit of qwen4_attend_flash.cuh, so the engine links the
// tiled QSA attention kernel and qwen4.cpp only includes the CUDA-free header.
#include "qwen4_attend_flash.cuh"
