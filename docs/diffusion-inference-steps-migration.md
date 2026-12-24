# Migrating diffusion inference schedules

If your model overrides the protected four-argument `DiffusionModelBase<T>.Generate` method, rename the override and its `base.Generate` call to `GenerateCore`, then recompile. The arguments and return type stay the same.

```csharp
protected override Tensor<T> GenerateCore(
    int[] shape, int numInferenceSteps, int? seed, Vector<T>? initialSample)
{
    return base.GenerateCore(shape, numInferenceSteps, seed, initialSample);
}
```

`GenerateCore` receives the resolved step count. A call to public `Generate` passes a null initial sample to request fresh noise. `Predict` passes its input as the initial sample. The asynchronous hook remains `GenerateAsyncCore`.

The public `Generate` and `GenerateAsync` entry points now accept `int? numInferenceSteps = null`. Update any overrides and interface implementations to match. Recompile callers to pick up the new signatures. A supplied step count takes precedence over `DefaultInferenceSteps`, followed by the model's published schedule. The same omission rules apply to the variation, aspect-ratio and music helpers. AudioLDM and AudioLDM2 keep their 200-step music fallback.

The same nullable parameter applies to the `AiModelResult` extensions `Generate`, `GenerateAsync` and `GenerateBatch`. The batch helper processes samples in seed order on the shared scheduler. The default for `AudioLDMModel.GenerateAudio` is 100 steps. AudioLDM2 uses 150 steps for audio by default.
