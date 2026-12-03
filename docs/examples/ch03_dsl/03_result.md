# LDS中A B两个tile的分布关系
> /home/users/yiting.yi/tl-learning/tilelang/tvm_tilelang_cookbook/docs/examples/ch03_dsl/03_elementwise_add.log
分析A_sh和B_sh在LDS分配上是连续的, 间隔128Byte还是128elment?

## 结论：间隔 128 个 **元素**（float），即 **512 字节**

关键在于偏移是在 `float*` 上做的，不是 `char*`：

```15:15:.../03_elementwise_add.log
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
```
```16:17:.../03_elementwise_add.log
  ((float*)buf_dyn_shmem)[((int)threadIdx.x)] = A[...];
  ((float*)buf_dyn_shmem)[(((int)threadIdx.x) + 128)] = B[...];
```

`buf_dyn_shmem` 虽然是 `uchar[]`，但两行都先 `(float*)` 强转再下标，所以 `+128` 是 **128 个 float 的步长**：

```
A_sh 基址 = pool + 0   字节      = pool + 0       元素
B_sh 基址 = pool + 128 元素      = pool + 512 字节
```

对应 TIR 侧的 `block_N = 128`、`dtype = float32`：

```26:27:.../03_elementwise_add.py
        A_sh = T.alloc_shared((block_N,), dtype)
        B_sh = T.alloc_shared((block_N,), dtype)
```

A_sh 占 `[0, 128)` 个 float，B_sh 紧接在 `[128, 256)`，总 LDS 1024 字节 = 1KB，和 `dyn_shared_memory_buf` 会是 1024 一致。

## 怎么一眼区分"元素"还是"字节"

| 写法 | 单位 |
|---|---|
| `((float*)base)[i + 128]` | 元素（本例） |
| `(uchar*)base + 512` / `((char*)base)[512]` | 字节 |
| `(half*)base + 128` | 元素，但字节 = 256 |

判据就是**下标前最近的一次类型转换**：谁做的 cast，下标就是谁的步长。

## 两个值得注意的延伸

1. **`__align__(1024)` 只作用于池子基址，不作用于每个 buffer**。所以 B_sh 的基址只是 **512 字节对齐**（不是 1024）。512 是 16 的倍数，`float4` 向量化访问没问题；但如果某个后端/指令要求每个 shared buffer 都 1024 字节对齐，这里就需要 padding 到 256 个 float。

2. **本例 A_sh/B_sh 没有 swizzle**（对比 ch03 练习 1 的 matmul，那里横竖都有 `T.bitwise_xor(...)`）。因为 elementwise 是"每个线程读自己那一格"，天生 bank 无冲突，layout inference 就不做重排了。这也是为什么这里能直接看清裸偏移——一旦有 swizzle，偏移表达式就变成 `i ^ (j/4)*4` 这种形式，不再好肉眼推算。

所以严格回答你的问题：**间隔是 128 element（512 Byte）**，不是 128 Byte；如果是 128 Byte，那 B_sh 只够放 32 个 float，会直接和 A_sh 重叠。