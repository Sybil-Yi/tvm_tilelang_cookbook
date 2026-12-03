练习 1：改 quickstart，把 num_stages=3 改成 num_stages=1，用 get_tir 打印 TIR， 看看 software_pipeline_stage 注解的值变化。

``` bash
root@node2:/wksp/tl-learning/tilelang/tvm_tilelang_cookbook/docs/examples/ch03_dsl# python 01_pipeline_annotations.py 
============================================================
num_stages = 1
============================================================
# from tvm.script import tir as T

@T.prim_func
def matmul(A: T.handle, B: T.handle, C_handle: T.handle):
    T.func_attr({"tilelang_out_idx": [-1]})
    A_1 = T.match_buffer(A, (1024, 1024), "float16", strides=(1024, 1))
    B_1 = T.match_buffer(B, (1024, 1024), "float16", strides=(1024, 1))
    C = T.match_buffer(C_handle, (1024, 1024), "float16", strides=(1024, 1))
    # with T.block("root"):
    bx = T.launch_thread("blockIdx.x", 8)
    by = T.launch_thread("blockIdx.y", 8)
    tx = T.launch_thread("threadIdx.x", 128)
    ty = T.launch_thread("threadIdx.y", 1)
    tz = T.launch_thread("threadIdx.z", 1)
    with T.block("tilelang_root"):
        T.reads(A_1[by * 128, 0:993], B_1[0:993, bx * 128], C[by * 128, bx * 128])
        T.writes()
        A_shared = T.alloc_buffer((128, 32), "float16", scope="shared.dyn")
        B_shared = T.alloc_buffer((32, 128), "float16", scope="shared.dyn")
        C_local = T.alloc_buffer((128, 128), scope="local.fragment")
        T.fill(T.region(C_local[0, 0], 2, 128, 128), 0)
        for ko in T.serial(32, annotations={"num_stages": 1}):
            T.copy(T.region(A_1[by * 128, ko * 32], 1, 128, 32), T.region(A_shared[0, 0], 2, 128, 32))
            T.copy(T.region(B_1[ko * 32, bx * 128], 1, 32, 128), T.region(B_shared[0, 0], 2, 32, 128))
            T.gemm(T.region(A_shared[0, 0], 1, 128, 32), T.region(B_shared[0, 0], 1, 32, 128), T.region(C_local[0, 0], 3, 128, 128), T.bool(False), T.bool(False), 128, 128, 32, 0, T.bool(False), 32, 128, 0, 0, 1, 0, 0, 0, 0)
        T.copy(T.region(C_local[0, 0], 1, 128, 128), T.region(C[by * 128, bx * 128], 2, 128, 128))
============================================================
num_stages = 3
============================================================
# from tvm.script import tir as T

@T.prim_func
def matmul(A: T.handle, B: T.handle, C_handle: T.handle):
    T.func_attr({"tilelang_out_idx": [-1]})
    A_1 = T.match_buffer(A, (1024, 1024), "float16", strides=(1024, 1))
    B_1 = T.match_buffer(B, (1024, 1024), "float16", strides=(1024, 1))
    C = T.match_buffer(C_handle, (1024, 1024), "float16", strides=(1024, 1))
    # with T.block("root"):
    bx = T.launch_thread("blockIdx.x", 8)
    by = T.launch_thread("blockIdx.y", 8)
    tx = T.launch_thread("threadIdx.x", 128)
    ty = T.launch_thread("threadIdx.y", 1)
    tz = T.launch_thread("threadIdx.z", 1)
    with T.block("tilelang_root"):
        T.reads(A_1[by * 128, 0:993], B_1[0:993, bx * 128], C[by * 128, bx * 128])
        T.writes()
        A_shared = T.alloc_buffer((128, 32), "float16", scope="shared.dyn")
        B_shared = T.alloc_buffer((32, 128), "float16", scope="shared.dyn")
        C_local = T.alloc_buffer((128, 128), scope="local.fragment")
        T.fill(T.region(C_local[0, 0], 2, 128, 128), 0)
        for ko in T.serial(32, annotations={"num_stages": 3}):
            T.copy(T.region(A_1[by * 128, ko * 32], 1, 128, 32), T.region(A_shared[0, 0], 2, 128, 32))
            T.copy(T.region(B_1[ko * 32, bx * 128], 1, 32, 128), T.region(B_shared[0, 0], 2, 32, 128))
            T.gemm(T.region(A_shared[0, 0], 1, 128, 32), T.region(B_shared[0, 0], 1, 32, 128), T.region(C_local[0, 0], 3, 128, 128), T.bool(False), T.bool(False), 128, 128, 32, 0, T.bool(False), 32, 128, 0, 0, 1, 0, 0, 0, 0)
        T.copy(T.region(C_local[0, 0], 1, 128, 128), T.region(C[by * 128, bx * 128], 2, 128, 128))
```

# num_stages=1和3的区别是什么?

## 一句话结论

在你这份 `result.md` 里，`num_stages=1` 和 `num_stages=3` 的 TIR **结构完全一样**，唯一差别就是那一个字面量：

```31:31:.../ch03_dsl/result.md
        for ko in T.serial(32, annotations={"num_stages": 1}):
```
```60:60:.../ch03_dsl/result.md
        for ko in T.serial(32, annotations={"num_stages": 3}):
```

`alloc_buffer` 的形状（`(128,32)`、`(32,128)`）、循环体顺序、`T.copy`/`T.gemm` 都没变。原因是：`num_stages` 只是 `T.Pipelined` 挂在 For 上的一条**提示注解**，`get_tir` 拿到的是 lower 之前的 frontend IR，此时软件流水还没发生。

## 为什么没看到 `software_pipeline_stage`（练习描述和实际输出不符）

`software_pipeline_stage`/`software_pipeline_order` 是 `PipelinePlanning` pass 才生成并写回的，不是 `T.Pipelined` 直接产出的：

- 读 `num_stages`：`pipeline_planning.cc:1081` → `num_stages_anno`
- 按 `num_stages` 排 stage/order 并写注解：`pipeline_planning.cc:1217`、`1288-1290`
- 同时把 `num_stages` 换成 `tl_pipelined_num_stages`（避免下游 pass 误判嵌套流水，`pipeline_planning.cc:1273-1278`）

所以 `01_pipeline_annotations.py` 的 docstring 里“期望输出能 diff 出 `software_pipeline_stage` 差异”这条，在当前版本跑不出来；`get_tir` 只会打印 `num_stages`。这本身就是这个练习的一个有价值的观察点。

## lower 之后的真实区别

| 维度 | `num_stages=1` | `num_stages=3` |
|---|---|---|
| 语义 | 关闭软件流水，等价单缓冲 | 3 级软件流水，多版本缓冲 |
| shared 缓冲 | `A_shared (128,32)` 8KB、`B_shared (32,128)` 8KB，共 16KB | 各开 3 份：`(3,128,32)` 24KB + `(3,32,128)` 24KB，共 48KB |
| 循环结构 | 一次 `for ko`：copy → barrier → gemm，严格串行 | 拆成 prologue（预取前 2 轮）+ steady-state 主体 + epilogue |
| 同步 | `__syncthreads()` 等待 copy 完成再算 | `cp.async`/TMA + `commit_group`/`wait_group`（或 mbarrier），边搬边算 |
| 迭代 k 的 gemm | 用刚搬来的第 k 块 | 用 2 轮之前预取的第 k 块（`k % 3` 选 slot） |
| 性能 | HBM 延迟完全暴露，gemm 严重等数据 | 访存与 tensor core 计算重叠，吞吐显著更高 |
| 代价 | 无额外开销 | shared 用量 ×3（48KB/SM）、prologue/epilogue 边界代码、迭代数 < stages 时收益为负 |

对应实现位置：
- `num_stages <= 1` 时只给 `shared.barrier` 做多版本，A/B shared 不扩：`multi_version_buffer_rewriter.cc:589-597`
- `num_stages <= 1` 时不做 pipeline barrier 扩展：`inject_pipeline.cc:796`
- prologue/body/epilogue 的切分：`inject_pipeline.cc:1249-1256`，`max_stage_` 由 stage 注解最大值决定

## 想真正看到差别

需要 dump lower 之后的 device module，而不是 `get_tir`：

```python
import tilelang
from tilelang.engine.lower import lower

pf = build(1).get_tir(**cfg)
art = lower(pf, target="cuda")
print(art.device_mod)      # 看 A_shared 是否变成 (3,128,32)、是否出现 cp.async / prologue
print(art.kernel_source)   # 或直接对比 num_stages=1 vs 3 的 CUDA
```

预期：`ns=1` 的 CUDA 里 `A_shared` 就是 `[128][32]`、循环里是 `cp.async → wait → __syncthreads → mma`；`ns=3` 里是 `[3][128][32]`、带 prologue 的两轮预取和 `k%3` 的 slot 索引。

代码修改在文件[01_pipeline_annotations_correct.md](./01_pipeline_annotations_correct.md)中.
运行结果将log文件[01_pipeline_annotations_correct_output.log](./01_pipeline_annotations_correct_output.log)

# num_stages=1时候, A_shared是分的2份?
> /home/users/yiting.yi/tl-learning/tilelang/tvm_tilelang_cookbook/docs/examples/ch03_dsl/01_pipeline_annotations_correct_output.log
分析这个log, 怎么看起来num_stages=1时候, A_shared是分的2份?

## 结论：没有分 2 份，`num_stages=1` 仍然是单份

`A_shared` 和 `A_shared_1` 是**同一个 `buf_dyn_shmem` 上的两个 Buffer 视图**（data 指针相同、偏移也相同），不是两块独立的内存。判断份数不能看 `decl_buffer` 的个数，要看这三处：

### 证据 1：`dyn_shared_memory_buf` 字节数

```12:12:.../01_pipeline_annotations_correct_output.log
"dyn_shared_memory_buf": 16384
```
```205:205:.../01_pipeline_annotations_correct_output.log
"dyn_shared_memory_buf": 49152
```

- ns=1：16384 B = 16KB = A(8KB) + B(8KB) → **各一份**
- ns=3：49152 B = 48KB = A(24KB) + B(24KB) → **各三份**

如果是两份 A_shared，ns=1 至少得是 8+8+8 = 24KB。

### 证据 2：四个 decl 全是同一 handle、同 shape

```19:30:.../01_pipeline_annotations_correct_output.log
B_shared   = T.decl_buffer((4096,), "float16", data=buf_dyn_shmem, scope="shared.dyn")
...
A_shared   = T.decl_buffer((4096,), "float16", data=buf_dyn_shmem, scope="shared.dyn")
...
B_shared_1 = T.decl_buffer((4096,), "float16", data=buf_dyn_shmem, scope="shared.dyn")
...
A_shared_1 = T.decl_buffer((4096,), "float16", data=buf_dyn_shmem, scope="shared.dyn")
```

`data=` 都是同一个 `buf_dyn_shmem`，shape 都是 4096。A 一直被访问在偏移 `[0, 4096)`，B 一直在 `+4096`：

```45:45:.../01_pipeline_annotations_correct_output.log
T.ptx_cp_async(... buf_dyn_shmem, i * 512 + ... )            # A 偏移 0
```
```48:48:.../01_pipeline_annotations_correct_output.log
T.ptx_cp_async(... buf_dyn_shmem, ... + 4096)                # B 偏移 4096
```

即总占用 `[0, 8192)` 个 half = 16KB，正好一份 A 一份 B。

### 证据 3：没有 slot 索引（对照 ns=3）

ns=3 里每次访问都带 `ko % 3 * 4096`，这才是"多版本"的可判定特征：

```271:271:.../01_pipeline_annotations_correct_output.log
... buf_dyn_shmem, (ko + 2) % 3 * 4096 + i * 512 + ...
```
```289:289:.../01_pipeline_annotations_correct_output.log
A_shared_3[ko % 3 * 4096 + ...]
```
```293:293:.../01_pipeline_annotations_correct_output.log
B_shared_3[ko % 3 * 4096 + ... + 12288]
```

A 占 `[0, 12288)`，B 占 `[12288, 24576)`，共 24576 个 half = 49152 B ✓。

ns=1 里完全没有 `% 3`、没有 `tl.pipeline_mvb_stage_expr` 属性，所有访问都是固定偏移，从头到尾只有一份。

## 为什么打印出两个名字

两种原因叠加，都只是**命名/视图层面**的产物：

1. **pipeline 拆分后多处重复发同一个 buffer 视图**：prologue / 循环体 / epilogue 三处都要发 copy 和 compute，每次发射都会新建一个 `Buffer` 对象（即使 shape、data、偏移完全相同）。script printer 遇到多个 Buffer 共享一个 `data` Var 时会自动加 `_1` 后缀区分。
2. **块内重新声明**：`lexical_alloc_scope` 块会把用到的 buffer 重新声明一遍（`inject_pipeline.cc` 里 `EmitImpl`/`ReplayScalarBindings` 路径），于是又生成一份同名视图。

注意日志里真正被使用的是**行内临时视图**，跟上面那些 decl 都不是同一个对象：

```59:59:.../01_pipeline_annotations_correct_output.log
A_shared_2 = T.Buffer((4096,), "float16", data=buf_dyn_shmem, scope="shared.dyn")
```

所以这些 `decl_buffer` 行基本可以当"符号表注释"读：**同 data、同 shape、同偏移 = 同一块内存**。

## 顺带一个容易误读的点

ns=1 的 CUDA 看起来也有 `cp_async` + `commit` + `wait` + prologue/epilogue，但它**没有任何重叠**：

```126:158:.../01_pipeline_annotations_correct_output.log
for (int ko = 0; ko < 31; ++ko) {
  tl::cp_async_wait<0>();   // 等上一轮 copy 全落地
  __syncthreads();
  ... mfma ...              // 算
  __syncthreads();          // 算完才能覆盖
  ... cp_async ...          // 再发下一轮 copy
  tl::cp_async_commit();
}
```

因为只有一份 buffer，必须先算完、`__syncthreads()` 之后才能往同一地址写下一轮，所以 `wait_group(0)` 永远是"立刻阻塞"。`num_stages=1` 的效果是**深度 1 的单缓冲串行**，只是结构上被规整成了 prologue/body/epilogue 三段。真正有重叠的是 ns=3 的 `cp_async_wait<2>()` + `ko+2` 预取。

## 以后数份数的速查方法

1. 看 `dyn_shared_memory_buf` 字节数，除以单份大小；
2. 看访问偏移里有没有 `% num_stages` 的 slot 项；
3. 同名 `_1/_2` 后缀只要 `data=` 相同、偏移相同，就不是新分配。

# swizzle
通过T.bitwise_xor(...)是规避bank冲突
