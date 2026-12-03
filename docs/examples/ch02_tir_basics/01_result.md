# 出错原因
## 报错原因

只错了一处：`loop_var` 上**没有 `name_hint` 这个属性**。

```38:38:.../ch02_tir_basics/01_primfunc_add_one.py
        print(f"{pad}For var={node.loop_var.name_hint} extent={node.extent}")
```
```
AttributeError: 'Var' object has no attribute 'name_hint'
```

在这一版 TVM（`tirx` 命名空间，旧名 `tir`）里，`VarNode` 把字段以 **`name`** 注册给 FFI，`name_hint` 只是 C++ 里的成员名：

```64:69:.../3rdparty/tvm/include/tvm/tirx/var.h
  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<VarNode>()
        .def_ro("name", &VarNode::name_hint, refl::AttachFieldFlag::SEqHashIgnore())
        .def_ro("type_annotation", &VarNode::type_annotation);
  }
```

所以 Python 侧只能 `v.name`，`v.name_hint` 会抛 `AttributeError`。

**容易误解的点**：`tvm/tirx/expr.py` 里确实写着 `name_hint: str`，但那只是**类型注解占位**，不是真实字段（没有注册到 FFI），IDE 会帮你补全、运行时却不存在：

```348:365:.../3rdparty/tvm/python/tvm/tirx/expr.py
@tvm_ffi.register_object("tirx.Var")
class Var(PrimExprWithOp):
    ...
    name_hint: str
    type_annotation: ir.Type
```

`name_hint` 是 TVM 老版本 `tir.Var` 的 API，被这次改造成了 `name`。

## 修复

```diff
-        print(f"{pad}For var={node.loop_var.name_hint} extent={node.extent}")
+        print(f"{pad}For var={node.loop_var.name} extent={node.extent}")
```

其余分支不用动，`buffer.name`、`seq`、`loop_var`、`indices`、`value` 这些字段名在当前版本都存在（`tirx/buffer.h:126`、`tirx/stmt.h:220/329/624`）。

如果你想同时兼容新旧版本：

```python
v = node.loop_var
vname = getattr(v, "name", None) or getattr(v, "name_hint", "?")
```

## 附带建议

`from tvm import tir` 在你环境里是兼容别名，实际对象是 `tvm.tirx`。写示例时直接用新名字更不容易踩这类 API 漂移：

```python
from tvm import tirx as tir
from tvm.script import tirx as T
```

顺带一提，脚本前半段（`add_one.script()`）输出正常，说明 PrimFunc 构建没问题，问题只在遍历器读取字段这一步——这也正好印证了"TIR 是一棵由 `Stmt`/`Expr` 节点组成的树，字段名就是树的边"这个练习意图。