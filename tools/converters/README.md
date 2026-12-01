# Converting a Hugging Face causal language model

Install PyTorch, Transformers 4.46 or newer, Hugging Face Hub and safetensors in a Python 3.10+ environment. Legacy PyTorch binary checkpoints require PyTorch 2.6 or newer. Run this command from the repository root with a Hub model ID or a local Hugging Face checkpoint directory.

```sh
python tools/converters/convert_hf_to_adn.py /path/to/checkpoint ./model-package
```

For a Hub model, use `--revision COMMIT` to select a reproducible snapshot. Choose a destination that does not yet exist. Transformers loads the checkpoint into PyTorch and writes the state dictionary as safetensors. Conversion requires memory for the model and disk space for the output weights.

| Package file | Contents |
| --- | --- |
| `model_weights.bin` | A single safetensors file with the source model’s named parameters. The safetensors header defines each tensor’s shape, dtype and byte range. |
| `model_config.json` | The Transformers model configuration, including the architecture and dimensions used by the AiDotNet model builder. |
| `preprocessor_config.json`, tokenizer files | Copied when available. A matching tokenizer is needed to turn text into token IDs. |
| `README.md`, license files | The model card and license files from the source, when supplied. A source reference is written when the checkpoint has no card. |

Load the package through the existing pretrained model API. The architecture must have a registered AiDotNet builder. A Hub-hosted package uses the same layout and the Hub loader verifies the downloads.

```csharp
using AiDotNet;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.ModelLoading.Pretrained;

var source = PretrainedSource.Safetensors("./model-package");
var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>().ConfigureModel(source);
```

After publishing the package in a Hugging Face repository, load it by ID with
`await AiModelBuilder<float, Tensor<float>, Tensor<float>>.FromPretrainedAsync("org/model-name")`.
