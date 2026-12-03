练习 2：把 T.alloc_shared 换成 T.alloc_shared(..., scope="shared")（去掉 .dyn）， 再对比 get_kernel_source()，观察生成的 CUDA 里 __shared__ 声明的差别。


``` bash
root@node2:/wksp/tl-learning/tilelang/tvm_tilelang_cookbook/docs/examples/ch03_dsl# python 02_shared_vs_shared_dyn.py 
============================================================
scope = 'shared.dyn'
============================================================
2026-11-27 08:47:20  [TileLang:tilelang.jit.kernel:INFO] (kernel.py:132): TileLang begins to compile kernel `matmul` with `out_idx=[-1]`
2026-11-27 08:47:25  [TileLang:tilelang.jit.kernel:INFO] (kernel.py:140): TileLang completes to compile kernel `matmul`
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/ldsm.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

extern "C" __global__ void __launch_bounds__(128) matmul_kernel(half_t* __restrict__ A, half_t* __restrict__ B, half_t* __restrict__ C) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  float C_local[128];
  half_t C_local_cast[4];
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    float broadcast_var = 0.000000e+00f;
    *(float4*)(C_local + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 8; ++i_1) {
    *(uint2*)(((half_t*)buf_dyn_shmem) + (((i_1 * 512) + ((((int)threadIdx.x) >> 3) * 32)) + (((((int)threadIdx.x) & 7) ^ (((int)threadIdx.x) >> 4)) * 4))) = *(uint2*)&(tl::amd_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(A), ((((((int)blockIdx.y) * 65536) + (i_1 * 8192)) + ((((int)threadIdx.x) >> 3) * 512)) + ((((int)threadIdx.x) & 7) * 4)), true, 262144).get());
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 8; ++i_2) {
    *(uint2*)(((half_t*)buf_dyn_shmem) + ((((i_2 * 512) + ((((int)threadIdx.x) >> 5) * 128)) + (((((int)threadIdx.x) & 31) ^ (((i_2 & 3) * 4) + (((int)threadIdx.x) >> 5))) * 4)) + 4096)) = *(uint2*)&(tl::amd_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(B), ((((i_2 * 2048) + ((((int)threadIdx.x) >> 5) * 512)) + (((int)blockIdx.x) * 128)) + ((((int)threadIdx.x) & 31) * 4)), true, 262144).get());
  }
  for (int ko = 0; ko < 15; ++ko) {
    {
      half_t A_local[16];
      half_t B_local[32];
      __syncthreads();
      for (int ki = 0; ki < 2; ++ki) {
        for (int i_3 = 0; i_3 < 4; ++i_3) {
          *(uint2*)(A_local + (i_3 * 4)) = *(uint2*)(((half_t*)buf_dyn_shmem) + (((((((int)threadIdx.x) >> 6) * 2048) + (i_3 * 512)) + ((((int)threadIdx.x) & 15) * 32)) + ((((ki * 4) + ((((int)threadIdx.x) & 63) >> 4)) ^ ((((int)threadIdx.x) & 15) >> 1)) * 4)));
        }
        for (int j = 0; j < 8; ++j) {
          for (int local_id = 0; local_id < 4; ++local_id) {
            B_local[((j * 4) + local_id)] = ((half_t*)buf_dyn_shmem)[((((((ki * 2048) + (((((int)threadIdx.x) & 63) >> 4) * 512)) + (local_id * 128)) + ((((j * 4) + ((((int)threadIdx.x) & 15) >> 2)) ^ ((((((int)threadIdx.x) & 63) >> 4) * 4) + local_id)) * 4)) + (((int)threadIdx.x) & 3)) + 4096)];
          }
        }
        for (int i_4 = 0; i_4 < 4; ++i_4) {
          for (int j_1 = 0; j_1 < 8; ++j_1) {
            *(((float32x4*)C_local) + ((i_4 * 8) + j_1)) = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(*(((float16x4*)A_local) + i_4), *(((float16x4*)B_local) + j_1), *(((float32x4*)C_local) + ((i_4 * 8) + j_1)), 1, 0);
          }
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int i_5 = 0; i_5 < 8; ++i_5) {
      *(uint2*)(((half_t*)buf_dyn_shmem) + (((i_5 * 512) + ((((int)threadIdx.x) >> 3) * 32)) + (((((int)threadIdx.x) & 7) ^ (((int)threadIdx.x) >> 4)) * 4))) = *(uint2*)&(tl::amd_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(A), ((((((((int)blockIdx.y) * 65536) + (i_5 * 8192)) + ((((int)threadIdx.x) >> 3) * 512)) + (ko * 32)) + ((((int)threadIdx.x) & 7) * 4)) + 32), true, 262144).get());
    }
    #pragma unroll
    for (int i_6 = 0; i_6 < 8; ++i_6) {
      *(uint2*)(((half_t*)buf_dyn_shmem) + ((((i_6 * 512) + ((((int)threadIdx.x) >> 5) * 128)) + (((((int)threadIdx.x) & 31) ^ (((i_6 & 3) * 4) + (((int)threadIdx.x) >> 5))) * 4)) + 4096)) = *(uint2*)&(tl::amd_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(B), ((((((ko * 16384) + (i_6 * 2048)) + ((((int)threadIdx.x) >> 5) * 512)) + (((int)blockIdx.x) * 128)) + ((((int)threadIdx.x) & 31) * 4)) + 16384), true, 262144).get());
    }
  }
  {
    half_t A_local_1[16];
    half_t B_local_1[32];
    __syncthreads();
    for (int ki_1 = 0; ki_1 < 2; ++ki_1) {
      for (int i_7 = 0; i_7 < 4; ++i_7) {
        *(uint2*)(A_local_1 + (i_7 * 4)) = *(uint2*)(((half_t*)buf_dyn_shmem) + (((((((int)threadIdx.x) >> 6) * 2048) + (i_7 * 512)) + ((((int)threadIdx.x) & 15) * 32)) + ((((ki_1 * 4) + ((((int)threadIdx.x) & 63) >> 4)) ^ ((((int)threadIdx.x) & 15) >> 1)) * 4)));
      }
      for (int j_2 = 0; j_2 < 8; ++j_2) {
        for (int local_id_1 = 0; local_id_1 < 4; ++local_id_1) {
          B_local_1[((j_2 * 4) + local_id_1)] = ((half_t*)buf_dyn_shmem)[((((((ki_1 * 2048) + (((((int)threadIdx.x) & 63) >> 4) * 512)) + (local_id_1 * 128)) + ((((j_2 * 4) + ((((int)threadIdx.x) & 15) >> 2)) ^ ((((((int)threadIdx.x) & 63) >> 4) * 4) + local_id_1)) * 4)) + (((int)threadIdx.x) & 3)) + 4096)];
        }
      }
      for (int i_8 = 0; i_8 < 4; ++i_8) {
        for (int j_3 = 0; j_3 < 8; ++j_3) {
          *(((float32x4*)C_local) + ((i_8 * 8) + j_3)) = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(*(((float16x4*)A_local_1) + i_8), *(((float16x4*)B_local_1) + j_3), *(((float32x4*)C_local) + ((i_8 * 8) + j_3)), 1, 0);
        }
      }
    }
  }
  #pragma unroll
  for (int i_9 = 0; i_9 < 32; ++i_9) {
    uint2 __1;
    float4 v_ = *(float4*)(C_local + (i_9 * 4));
    *((half_t*)(&(((half2*)(&(__1.x)))->x))) = (half_t)(v_.x);
    *((half_t*)(&(((half2*)(&(__1.x)))->y))) = (half_t)(v_.y);
    *((half_t*)(&(((half2*)(&(__1.y)))->x))) = (half_t)(v_.z);
    *((half_t*)(&(((half2*)(&(__1.y)))->y))) = (half_t)(v_.w);
    *(uint2*)(C_local_cast + 0) = __1;
    tl::amd_buffer_store<half_t, 4, false>(tl::bit_cast<tl::thread_buffer<half_t, 4>>(*(uint2*)(C_local_cast + 0)), reinterpret_cast<half_t*>(C), (((((((((int)blockIdx.y) * 65536) + ((((int)threadIdx.x) >> 6) * 32768)) + ((i_9 >> 3) * 8192)) + ((((int)threadIdx.x) & 15) * 512)) + (((int)blockIdx.x) * 128)) + ((i_9 & 7) * 16)) + (((((int)threadIdx.x) & 63) >> 4) * 4)), true, 262144);
  }
}


============================================================
scope = 'shared'
============================================================
2026-11-27 08:47:25  [TileLang:tilelang.jit.kernel:INFO] (kernel.py:132): TileLang begins to compile kernel `matmul` with `out_idx=[-1]`
2026-11-27 08:47:29  [TileLang:tilelang.jit.kernel:INFO] (kernel.py:140): TileLang completes to compile kernel `matmul`
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/ldsm.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

extern "C" __global__ void __launch_bounds__(128) matmul_kernel(half_t* __restrict__ A, half_t* __restrict__ B, half_t* __restrict__ C) {
  float C_local[128];
  __shared__ half_t A_shared[4096];
  __shared__ half_t B_shared[4096];
  half_t C_local_cast[4];
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    float broadcast_var = 0.000000e+00f;
    *(float4*)(C_local + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 8; ++i_1) {
    *(uint2*)(A_shared + (((i_1 * 512) + ((((int)threadIdx.x) >> 3) * 32)) + (((((int)threadIdx.x) & 7) ^ (((int)threadIdx.x) >> 4)) * 4))) = *(uint2*)&(tl::amd_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(A), ((((((int)blockIdx.y) * 65536) + (i_1 * 8192)) + ((((int)threadIdx.x) >> 3) * 512)) + ((((int)threadIdx.x) & 7) * 4)), true, 262144).get());
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 8; ++i_2) {
    *(uint2*)(B_shared + (((i_2 * 512) + ((((int)threadIdx.x) >> 5) * 128)) + (((((int)threadIdx.x) & 31) ^ (((i_2 & 3) * 4) + (((int)threadIdx.x) >> 5))) * 4))) = *(uint2*)&(tl::amd_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(B), ((((i_2 * 2048) + ((((int)threadIdx.x) >> 5) * 512)) + (((int)blockIdx.x) * 128)) + ((((int)threadIdx.x) & 31) * 4)), true, 262144).get());
  }
  for (int ko = 0; ko < 15; ++ko) {
    {
      half_t A_local[16];
      half_t B_local[32];
      __syncthreads();
      for (int ki = 0; ki < 2; ++ki) {
        for (int i_3 = 0; i_3 < 4; ++i_3) {
          *(uint2*)(A_local + (i_3 * 4)) = *(uint2*)(A_shared + (((((((int)threadIdx.x) >> 6) * 2048) + (i_3 * 512)) + ((((int)threadIdx.x) & 15) * 32)) + ((((ki * 4) + ((((int)threadIdx.x) & 63) >> 4)) ^ ((((int)threadIdx.x) & 15) >> 1)) * 4)));
        }
        for (int j = 0; j < 8; ++j) {
          for (int local_id = 0; local_id < 4; ++local_id) {
            B_local[((j * 4) + local_id)] = B_shared[(((((ki * 2048) + (((((int)threadIdx.x) & 63) >> 4) * 512)) + (local_id * 128)) + ((((j * 4) + ((((int)threadIdx.x) & 15) >> 2)) ^ ((((((int)threadIdx.x) & 63) >> 4) * 4) + local_id)) * 4)) + (((int)threadIdx.x) & 3))];
          }
        }
        for (int i_4 = 0; i_4 < 4; ++i_4) {
          for (int j_1 = 0; j_1 < 8; ++j_1) {
            *(((float32x4*)C_local) + ((i_4 * 8) + j_1)) = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(*(((float16x4*)A_local) + i_4), *(((float16x4*)B_local) + j_1), *(((float32x4*)C_local) + ((i_4 * 8) + j_1)), 1, 0);
          }
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int i_5 = 0; i_5 < 8; ++i_5) {
      *(uint2*)(A_shared + (((i_5 * 512) + ((((int)threadIdx.x) >> 3) * 32)) + (((((int)threadIdx.x) & 7) ^ (((int)threadIdx.x) >> 4)) * 4))) = *(uint2*)&(tl::amd_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(A), ((((((((int)blockIdx.y) * 65536) + (i_5 * 8192)) + ((((int)threadIdx.x) >> 3) * 512)) + (ko * 32)) + ((((int)threadIdx.x) & 7) * 4)) + 32), true, 262144).get());
    }
    #pragma unroll
    for (int i_6 = 0; i_6 < 8; ++i_6) {
      *(uint2*)(B_shared + (((i_6 * 512) + ((((int)threadIdx.x) >> 5) * 128)) + (((((int)threadIdx.x) & 31) ^ (((i_6 & 3) * 4) + (((int)threadIdx.x) >> 5))) * 4))) = *(uint2*)&(tl::amd_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(B), ((((((ko * 16384) + (i_6 * 2048)) + ((((int)threadIdx.x) >> 5) * 512)) + (((int)blockIdx.x) * 128)) + ((((int)threadIdx.x) & 31) * 4)) + 16384), true, 262144).get());
    }
  }
  {
    half_t A_local_1[16];
    half_t B_local_1[32];
    __syncthreads();
    for (int ki_1 = 0; ki_1 < 2; ++ki_1) {
      for (int i_7 = 0; i_7 < 4; ++i_7) {
        *(uint2*)(A_local_1 + (i_7 * 4)) = *(uint2*)(A_shared + (((((((int)threadIdx.x) >> 6) * 2048) + (i_7 * 512)) + ((((int)threadIdx.x) & 15) * 32)) + ((((ki_1 * 4) + ((((int)threadIdx.x) & 63) >> 4)) ^ ((((int)threadIdx.x) & 15) >> 1)) * 4)));
      }
      for (int j_2 = 0; j_2 < 8; ++j_2) {
        for (int local_id_1 = 0; local_id_1 < 4; ++local_id_1) {
          B_local_1[((j_2 * 4) + local_id_1)] = B_shared[(((((ki_1 * 2048) + (((((int)threadIdx.x) & 63) >> 4) * 512)) + (local_id_1 * 128)) + ((((j_2 * 4) + ((((int)threadIdx.x) & 15) >> 2)) ^ ((((((int)threadIdx.x) & 63) >> 4) * 4) + local_id_1)) * 4)) + (((int)threadIdx.x) & 3))];
        }
      }
      for (int i_8 = 0; i_8 < 4; ++i_8) {
        for (int j_3 = 0; j_3 < 8; ++j_3) {
          *(((float32x4*)C_local) + ((i_8 * 8) + j_3)) = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(*(((float16x4*)A_local_1) + i_8), *(((float16x4*)B_local_1) + j_3), *(((float32x4*)C_local) + ((i_8 * 8) + j_3)), 1, 0);
        }
      }
    }
  }
  #pragma unroll
  for (int i_9 = 0; i_9 < 32; ++i_9) {
    uint2 __1;
    float4 v_ = *(float4*)(C_local + (i_9 * 4));
    *((half_t*)(&(((half2*)(&(__1.x)))->x))) = (half_t)(v_.x);
    *((half_t*)(&(((half2*)(&(__1.x)))->y))) = (half_t)(v_.y);
    *((half_t*)(&(((half2*)(&(__1.y)))->x))) = (half_t)(v_.z);
    *((half_t*)(&(((half2*)(&(__1.y)))->y))) = (half_t)(v_.w);
    *(uint2*)(C_local_cast + 0) = __1;
    tl::amd_buffer_store<half_t, 4, false>(tl::bit_cast<tl::thread_buffer<half_t, 4>>(*(uint2*)(C_local_cast + 0)), reinterpret_cast<half_t*>(C), (((((((((int)blockIdx.y) * 65536) + ((((int)threadIdx.x) >> 6) * 32768)) + ((i_9 >> 3) * 8192)) + ((((int)threadIdx.x) & 15) * 512)) + (((int)blockIdx.x) * 128)) + ((i_9 & 7) * 16)) + (((((int)threadIdx.x) & 63) >> 4) * 4)), true, 262144);
  }
}
```

## 结论：本 log 里两者**除 shared 的声明与取址方式外，生成代码逐行等价**

同一个 kernel（M=N=K=512、block 128×128×32、`num_stages=1`、128 线程、目标 gfx938/HIP），两份 CUDA 的循环次数（16 = prologue 1 + 15 + epilogue 1）、swizzle 索引表达式、`__syncthreads()` 位置、mfma 调用全都一样。差别集中在 shared 的**分配方式**。

## 核心差异对照

| 维度 | `scope="shared.dyn"` | `scope="shared"` |
|---|---|---|
| CUDA 声明 | `extern __shared__ __align__(1024) uchar buf_dyn_shmem[];` 一个池子 | `__shared__ half_t A_shared[4096];` `__shared__ half_t B_shared[4096];` 两个独立数组 |
| 取址方式 | 手工偏移：A 在 `[0,4096)`，B 在 `+4096` | 直接符号名，偏移由编译器算 |
| 大小确定时机 | **launch 时**传入（TIR 里的 `dyn_shared_memory_buf` 属性 → host 侧 `shmem_size`） | **编译期**写死进 kernel |
| 对齐 | 显式 `__align__(1024)`，基址强对齐 | 编译器按类型对齐（half → 2B，通常会被提升） |
| 上限 | 可 opt-in 超过每 block 静态 LDS 上限（CUDA 48KB / 本例 HIP 64KB） | 受静态 LDS 上限约束，超了直接编译/launch 失败 |
| TileLang pass 可操作性 | 强：`MultiVersionBufferRewriter`（`num_stages>1` 时按 `version*size` 改偏移）、layout inference、buffer 复用/合并都在这块池子上做 | 弱：只能生成独立符号，pass 难以重排/扩版本/复用 |
| autotune | 同一份 cubin 可跑不同 tile 配置（大小只影响 launch 参数） | 换 tile 尺寸要重新编译 |
| 额外开销 | 基址是运行期值，寄存器里存一下，影响可忽略；host 端多一次 `FuncSetAttribute` | 无 |

## 日志里能直接看到的证据

动态版：一个基址 + 偏移切分

```22:22:.../02_result.md
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
```
```32:32:.../02_result.md
    *(uint2*)(((half_t*)buf_dyn_shmem) + (((i_1 * 512) + ...))) = ...
```
```36:36:.../02_result.md
    *(uint2*)(((half_t*)buf_dyn_shmem) + (... + 4096)) = ...
```
A 从 0 开始、B 从 4096（=8KB）开始，总 16KB 一个池。

静态版：两个符号，没有 +4096

```120:121:.../02_result.md
  __shared__ half_t A_shared[4096];
  __shared__ half_t B_shared[4096];
```
```130:130:.../02_result.md
    *(uint2*)(A_shared + (((i_1 * 512) + ...))) = ...
```
```134:134:.../02_result.md
    *(uint2*)(B_shared + (((i_2 * 512) + ...))) = ...
```

## 两个容易踩的点

1. **本例没有用 `cp.async`**，是同步 `amd_buffer_load` → 写 shared。这是目标后端（gfx938 / HCU）决定的，跟 scope 无关；换成 CUDA sm80+ 才会看到 `cp.async`。所以两份代码的"搬运方式"相同，不能拿来对比 pipeline 效果。
2. **`shared` 不等于"更快"**。它的优势只是编译期常量地址、无需 host 设置；但如果后续加 `num_stages=3`、换 tile 尺寸、或做 buffer 复用，`shared` 会限制 pass 优化，通常还是推荐默认的 `shared.dyn`。只有在明确要小的静态 tile、或需要把 shared 大小写死做占用率分析时才用 `shared`。