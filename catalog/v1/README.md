# Pretrained model catalog

`AiModelBuilder<T, TInput, TOutput>.SearchPretrainedModelsAsync` searches repository IDs and descriptions without regard to case. Pass an empty string to list every entry. Searches share a five-minute in-process cache of the [v1 index](index.json). Each download times out after 10 seconds. When the index can't be downloaded or parsed, the search falls back to the copy embedded in the library and tries again after a minute. Cancelling the token you pass ends the search instead of falling back.

```csharp
using System.Linq;
using AiDotNet;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tensors.LinearAlgebra;

var checkpoint = (await AiModelBuilder<float, Tensor<float>, Tensor<float>>
    .SearchPretrainedModelsAsync("SmolLM2-360M-Instruct")).Single();
var source = PretrainedSource.HuggingFace(checkpoint.ModelId).WithRevision(checkpoint.Revision);
var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>().ConfigureModel(source);
```

Each entry pins the Hugging Face commit whose safetensors were checked with the CPU float loader. The table compares that loader with Hugging Face Transformers 5.24.1 running PyTorch 2.14.1 in float32 on token IDs `[1, 2, 3]`. The maximum absolute error covers every logit at all three positions, and both implementations chose the same highest-scoring token at each position.

| Checkpoint | Architecture | Logits compared | Maximum absolute error |
| --- | --- | ---: | ---: |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) | Llama | 147,456 | 0.00036 |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | Llama | 147,456 | 0.00059 |
| [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49) | Llama | 147,456 | 0.0012 |
| [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951) | Llama | 147,456 | 0.00058 |
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | Qwen2 | 455,808 | 0.00026 |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | Qwen2 | 455,808 | 0.00070 |
| [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6) | Llama | 96,000 | 0.000055 |
| [Tiny random Llama](https://huggingface.co/hf-internal-testing/tiny-random-LlamaForCausalLM/tree/9fb191250dd56d0ba7ec9785a025ed29c03d5998) | Llama | 96,000 | 0.00000006 |
| [Tiny random Gemma 2](https://huggingface.co/hf-internal-testing/tiny-random-Gemma2ForCausalLM/tree/de7c11b6c25d26ddd1bf4324fcf479b61d18e440) | Gemma 2 | 768,000 | 0.00000024 |
| [Tiny random StarCoder2](https://huggingface.co/hf-internal-testing/tiny-random-Starcoder2ForCausalLM/tree/86ab733369644233017c5c0b9303f0b22182fce5) | StarCoder2 | 3,072 | 0.00000012 |
| [Tiny random Cohere](https://huggingface.co/hf-internal-testing/tiny-random-CohereForCausalLM/tree/04f0cff1fcad846b71fb51932a4071286ca856de) | Cohere | 3,072 | 0.000000009 |
| [Tiny random Qwen2-MoE](https://huggingface.co/hf-internal-testing/tiny-random-Qwen2MoeForCausalLM/tree/f736f270816032b3c721f7422c62dea1381f49d7) | Qwen2-MoE (fused experts) | 455,808 | 0.0000003 |

The tiny random checkpoints are initialized with zero biases. The full-size Qwen2.5 entries cover biased attention projections.

## Reproducing the comparison

[`verify_catalog.py`](verify_catalog.py) downloads each pinned revision and writes the PyTorch reference logits. `ModelHubCatalogParityTests` then loads the same files and compares every logit:

```
python catalog/v1/verify_catalog.py --out D:/catalog-refs
set AIDOTNET_CATALOG_DIR=D:/catalog-refs
dotnet test tests/AiDotNet.Tests --filter FullyQualifiedName~ModelHubCatalogParityTests
```

The SmolLM2 loader also has a 16-token PyTorch comparison in the [RoPE regression tests](../../tests/AiDotNet.Tests/ModelLoading/LlamaRopePermuteTests.cs).
