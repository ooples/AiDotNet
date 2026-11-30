# Pretrained model catalog

`AiModelBuilder<T, TInput, TOutput>.SearchPretrainedModelsAsync` searches repository IDs and descriptions without regard to case. Pass an empty string to list every entry. Searches share a five-minute in-process cache of the [v1 index](index.json).

```csharp
using System.Linq;
using AiDotNet;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tensors.LinearAlgebra;

var checkpoint = (await AiModelBuilder<float, Tensor<float>, Tensor<float>>
    .SearchPretrainedModelsAsync("SmolLM2")).Single();
var source = PretrainedSource.HuggingFace(checkpoint.ModelId).WithRevision(checkpoint.Revision);
var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>().ConfigureModel(source);
```

Each entry pins the Hugging Face commit whose safetensors were checked with the CPU float loader. The table records the comparison with Hugging Face Transformers running PyTorch in float32 on token IDs `[1, 2, 3]`. Maximum absolute error covers every logit at all three positions. Both implementations selected the same highest-scoring token at each position.

| Checkpoint | Logits compared | Maximum absolute error |
| --- | ---: | ---: |
| [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49) | 147,456 | 0.0355 or less |
| [Tiny random Llama](https://huggingface.co/hf-internal-testing/tiny-random-LlamaForCausalLM/tree/9fb191250dd56d0ba7ec9785a025ed29c03d5998) | 96,000 | 0.000000075 or less |

The SmolLM2 loader also has a 16-token PyTorch comparison in the [RoPE regression tests](../../tests/AiDotNet.Tests/ModelLoading/LlamaRopePermuteTests.cs).
