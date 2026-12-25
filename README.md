# HyperInfer

HyperInfer 是一个基于 PyTorch 的单设备大模型推理引擎。首版面向稠密 Qwen3，提供离线批量生成、逐步提交请求和复用已有模型权重的接口。

引擎自行调度 prefill 与 decode，维护分页 KV 缓存，执行 Qwen3 前向并采样。Transformers 提供模型权重、分词器和基础模块。当前实现以数值正确性和可复现实验为目标。

## 安装与运行

使用 Python 3.10+，安装与设备匹配的 PyTorch。下列命令默认在 CPU 上以 FP32 运行。首次按模型名加载需要访问 Hugging Face，也可以把模型名替换为本地权重目录。

```bash
git clone https://github.com/lichentrue/HyperInfer.git
cd HyperInfer
python -m pip install -e '.[dev]'
hyper-infer Qwen/Qwen3-0.6B "The capital of France is" --max-new-tokens 8 --return-logprobs
```

命令行按输入顺序每行输出一条 JSON。输入按原始文本续写处理。对话场景请自行用分词器的 `apply_chat_template` 生成提示。

## Python 接口

```python
from hyper_infer import HyperInfer, SamplingParams

engine = HyperInfer.from_pretrained("Qwen/Qwen3-0.6B", device="cpu")
outputs = engine.generate(
    ["The capital of France is", "1 + 2 ="],
    max_new_tokens=16,
    return_logprobs=True,
)
for result in outputs:
    print(result.request_id, result.text, result.finish_reason, result.logprobs)
```

已有完整、未量化的单设备 `Qwen3ForCausalLM` 时，可用 `HyperInfer.from_model(model, tokenizer)` 直接复用权重。
省略分词器时，输入传入 token ID 序列的列表，如 `[[1, 2, 3]]`，输出的 `text` 为 `None`。
复用期间请保持权重固定。原地更新权重前先排空请求，更新后调用 `engine.clear_cache(weight_version="step-2")`，再提交新请求。
切换设备、模型结构或精度时需要新建引擎。

### 动态加入和取消请求

```python
first = engine.submit("Once upon a time", SamplingParams(max_new_tokens=32))
events = engine.step()
second = engine.submit("In a small village", SamplingParams(max_new_tokens=8))
engine.cancel(first)
while engine.pending:
    for event in engine.step():
        if event.token_id is not None:
            print(event.request_id, event.token_id)
        if event.result is not None:
            print(event.request_id, event.result.finish_reason)
```

- `step()` 推进一个批次。长提示的中间分块可能返回空列表。最后一个 token 和终态可在同一事件中返回。取消后继续驱动引擎以回收资源。
- `drain()` 排空尚未完成的请求，按提交顺序返回结果。同步 `generate()` 要求引擎空闲。每个引擎由单一调用方在同一设备流上驱动。
- `temperature=0` 使用贪心解码。随机采样支持 `temperature`、`top_k`、`top_p` 和每请求独立的 `seed`。同一提示生成多个随机候选时请分别提交并使用不同种子。
- `logprobs` 是采样前原始 logits 经 log-softmax 后对应生成 token 的值。停止条件包括模型 EOS、自定义 `stop_token_ids` 和长度上限。返回的 token ID 包含已生成的停止 token。
- 默认 KV 容量为 128 页 × 16 token。单请求的提示长度加输出上限须在容量和模型上下文上限之内。请求之间可用不同的 `namespace` 隔离前缀复用。

## 验证与性能回放

```bash
python -m pytest -q
ruff check .
ruff format --check .
python benchmarks/verify_qwen3.py Qwen/Qwen3-0.6B
python benchmarks/replay.py Qwen/Qwen3-0.6B --tokens 4 --runs 3
```

单元测试使用随机初始化的小型 Qwen3，无需下载权重。精度脚本比较 Hugging Face 全量重算与冷、暖缓存的逐步贪心 token 和 logprob，遇到差异时报告提示序号和生成位置。
回放脚本预热一次，然后输出每轮冷、暖缓存的吞吐、首 token 延迟、平均 token 间隔、请求完成时间和设备峰值分配字节数。CPU 的设备峰值为 `null`。计时包含分词与结果交付，排除模型加载。

首版在 CPU FP32 上验证了 Qwen3-0.6B。GPU、Ascend NPU 的设备兼容性和性能尚待实机验证。当前仅支持默认 RoPE、全注意力的稠密 Qwen3。分布式、HTTP 服务、专用分页注意力算子和自动优化仍在规划中。

详见[架构与实现范围](docs/design.zh.md)。代码采用 [Apache-2.0](LICENSE) 许可证，权重由使用者另行提供。
