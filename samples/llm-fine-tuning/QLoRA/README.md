# QLoRA fine-tuning

QLoRA (Dettmers et al., 2023) freezes a model, rounds its weights to 4 bits and trains small LoRA matrices on top. The matrices learn the task and also make up for the rounding.

**No memory saving yet.** The library rounds the weights to 16 levels but still stores them at full precision. The sample shows what 4-bit weights do to a model's accuracy, not a smaller memory footprint.

## Run it

```bash
cd samples/llm-fine-tuning/QLoRA
dotnet run
```

It trains a small network through `AiModelBuilder` and prints how many weights were trainable.

## The important part

```csharp
var exampleLayer = new DenseLayer<double>(outputSize);
exampleLayer.ResolveFromShape(new[] { inputSize });

builder.ConfigureLoRA(new DefaultLoRAConfiguration<double>(
    rank: 8, alpha: 8,
    loraAdapter: new QLoRAAdapter<double>(exampleLayer, rank: 8)));
```

The adapter you pass in is an example. Every dense layer of the model gets one with the same rounding settings; other layers stay as they are.

| Setting of `QLoRAAdapter` | Default | Meaning |
|---|---|---|
| `quantizationType` | `NF4` | `NF4`: 16 levels, closer together near zero, where most weights are. `INT4`: 16 even steps |
| `quantizationBlockSize` | 64 | How many weights share one scale. Smaller blocks round more precisely |
| `useDoubleQuantization` | true | Rounds the scales to 8 bits as well |
| `freezeBaseLayer` | true | Trains only the LoRA matrices |

After training, `adapter.MergeToOriginalLayer()` gives a normal layer with the learned change added.

## See also

- [LoRA](../LoRA/): the same without rounding
