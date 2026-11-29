// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// The caching allocator hook (c10d/CachingAllocatorHook.hpp) for the nccl2
// backend: it registers every CUDA caching allocator segment with every
// ProcessGroupNCCL (ncclCommRegister). Symmetric windows are collective, so
// they belong to NCCLMemAllocator.

#pragma once

#ifdef USE_C10D_NCCL

#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/csrc/distributed/c10d/CachingAllocatorHook.hpp>

namespace c10d::nccl2 {

class ProcessGroupNCCL;

struct CUDACachingAllocatorTraits {
  static constexpr c10::DeviceType kDeviceType = c10::DeviceType::CUDA;
  static c10::cuda::CUDACachingAllocator::SnapshotInfo snapshot() {
    return c10::cuda::CUDACachingAllocator::snapshot();
  }
  static void attachAllocatorTraceTracker(
      c10::CachingDeviceAllocator::AllocatorTraceTracker tracker) {
    c10::cuda::CUDACachingAllocator::attachAllocatorTraceTracker(
        std::move(tracker));
  }
};

using NCCLCachingAllocatorHook =
    ::c10d::CachingAllocatorHook<ProcessGroupNCCL, CUDACachingAllocatorTraits>;

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
