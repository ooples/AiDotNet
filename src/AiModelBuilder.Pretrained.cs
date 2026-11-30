using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet;

/// <summary>
/// Pretrained-model loading partial of <see cref="AiModelBuilder{T, TInput, TOutput}"/>: the
/// <c>ConfigureModel(PretrainedSource)</c> facade entry that resolves a Hugging Face / safetensors
/// checkpoint to a ready model and configures it like any hand-built one.
/// </summary>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>Finds pretrained checkpoints by repository ID or description.</summary>
    /// <param name="query">Case-insensitive search text. An empty string lists all checkpoints.</param>
    /// <returns>Matching checkpoints and the exact Hugging Face revision to load for each.</returns>
    public static Task<IEnumerable<ModelInfo>> SearchPretrainedModelsAsync(string query) => ModelHub.SearchAsync(query);

    /// <inheritdoc/>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureModel(PretrainedSource source)
    {
        Guard.NotNull(source);

        // Resolve the descriptor to a concrete model (download + reconstruct + weight-load). Decoder
        // language models are Tensor<T> -> Tensor<T>; only then does the produced model satisfy the
        // builder's IFullModel<T, TInput, TOutput> — surface a clear error otherwise.
        IFullModel<T, Tensor<T>, Tensor<T>> model;
        if (source.Kind == PretrainedModelKind.Gguf && _tokenizer is null && string.IsNullOrWhiteSpace(source.TokenizerLocator))
        {
            var (ggufModel, ggufTokenizer) = PretrainedLoader<T>.LoadGgufWithTokenizer(source.Locator, source);
            model = ggufModel;
            _tokenizer = ggufTokenizer;
        }
        else
        {
            model = PretrainedLoader<T>.Load(source);
            if (_tokenizer is null)
            {
                _tokenizer = PretrainedLoader<T>.TryLoadTokenizer(source);
            }
        }

        if (model is not IFullModel<T, TInput, TOutput> typed)
            throw new InvalidOperationException(
                $"Pretrained source '{source}' produces a Tensor<{typeof(T).Name}> -> Tensor<{typeof(T).Name}> " +
                $"model, but this builder is configured for {typeof(TInput).Name} -> {typeof(TOutput).Name}. " +
                "Configure the builder as AiModelBuilder<T, Tensor<T>, Tensor<T>> to load decoder models.");

        return ConfigureModel(typed);
    }

    /// <inheritdoc/>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureModel(
        PretrainedSource source, AiDotNet.Tensors.DeviceInfo device)
    {
        Guard.NotNull(source);

        IFullModel<T, Tensor<T>, Tensor<T>> model;
        if (source.Kind == PretrainedModelKind.Gguf && _tokenizer is null && string.IsNullOrWhiteSpace(source.TokenizerLocator))
        {
            var (ggufModel, ggufTokenizer) = PretrainedLoader<T>.LoadGgufWithTokenizer(source.Locator, source);
            model = ggufModel;
            _tokenizer = ggufTokenizer;
        }
        else
        {
            model = PretrainedLoader<T>.Load(source);
            if (_tokenizer is null)
            {
                _tokenizer = PretrainedLoader<T>.TryLoadTokenizer(source);
            }
        }

        if (model is not IFullModel<T, TInput, TOutput> typed)
            throw new InvalidOperationException(
                $"Pretrained source '{source}' produces a Tensor<{typeof(T).Name}> -> Tensor<{typeof(T).Name}> " +
                $"model, but this builder is configured for {typeof(TInput).Name} -> {typeof(TOutput).Name}. " +
                "Configure the builder as AiModelBuilder<T, Tensor<T>, Tensor<T>> to load decoder models.");

        // Place the whole model (weights + buffers) on the requested device so its forward runs there.
        if (typed is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network)
            network.To(device);

        return ConfigureModel(typed);
    }
}
