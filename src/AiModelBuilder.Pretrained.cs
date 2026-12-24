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
    /// <summary>Finds pretrained checkpoints by repository ID or description, ignoring case.</summary>
    /// <param name="query">Text to find. An empty string lists all checkpoints.</param>
    /// <param name="cancellationToken">Cancels the search, including an in-progress catalog download.</param>
    /// <returns>Matching checkpoints in catalog order, each with the exact Hugging Face revision to load.</returns>
    /// <remarks>Search uses the catalog embedded in the library when the published index is unavailable.</remarks>
    public static Task<IReadOnlyList<ModelInfo>> SearchPretrainedModelsAsync(string query, CancellationToken cancellationToken = default)
        => ModelHub.SearchAsync(query, cancellationToken);

    /// <inheritdoc/>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureModel(PretrainedSource source)
    {
        Guard.NotNull(source);

        // Resolve the descriptor to a concrete model (download + reconstruct + weight-load). Decoder
        // language models are Tensor<T> -> Tensor<T>; only then does the produced model satisfy the
        // builder's IFullModel<T, TInput, TOutput> — surface a clear error otherwise.
        var (model, eosTokenIds) = LoadPretrainedModel(source);

        if (model is not IFullModel<T, TInput, TOutput> typed)
            throw new InvalidOperationException(
                $"Pretrained source '{source}' produces a Tensor<{typeof(T).Name}> -> Tensor<{typeof(T).Name}> " +
                $"model, but this builder is configured for {typeof(TInput).Name} -> {typeof(TOutput).Name}. " +
                "Configure the builder as AiModelBuilder<T, Tensor<T>, Tensor<T>> to load decoder models.");

        ConfigureModel(typed);
        _generationStopTokenIds = eosTokenIds;
        return this;
    }

    /// <inheritdoc/>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureModel(
        PretrainedSource source, AiDotNet.Tensors.DeviceInfo device)
    {
        Guard.NotNull(source);

        var (model, eosTokenIds) = LoadPretrainedModel(source);

        if (model is not IFullModel<T, TInput, TOutput> typed)
            throw new InvalidOperationException(
                $"Pretrained source '{source}' produces a Tensor<{typeof(T).Name}> -> Tensor<{typeof(T).Name}> " +
                $"model, but this builder is configured for {typeof(TInput).Name} -> {typeof(TOutput).Name}. " +
                "Configure the builder as AiModelBuilder<T, Tensor<T>, Tensor<T>> to load decoder models.");

        // Place the whole model (weights + buffers) on the requested device so its forward runs there.
        if (typed is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network)
            network.To(device);

        ConfigureModel(typed);
        _generationStopTokenIds = eosTokenIds;
        return this;
    }

    // Loads the checkpoint, keeps its companion tokenizer when none is configured, and returns every
    // eos_token_id its config declares so GenerateText stops on any of them (Llama 3 lists two).
    private (IFullModel<T, Tensor<T>, Tensor<T>> Model, IReadOnlyList<int> EosTokenIds) LoadPretrainedModel(PretrainedSource source)
    {
        IFullModel<T, Tensor<T>, Tensor<T>> model;
        IReadOnlyList<int> eosTokenIds;
        if (source.Kind == PretrainedModelKind.Gguf && _tokenizer is null && string.IsNullOrWhiteSpace(source.TokenizerLocator))
        {
            var (ggufModel, ggufTokenizer, ggufEosTokenIds) =
                PretrainedLoader<T>.LoadGgufWithTokenizerAndEosTokenIds(source.Locator, source);
            model = ggufModel;
            eosTokenIds = ggufEosTokenIds;
            _tokenizer = ggufTokenizer;
        }
        else
        {
            (model, eosTokenIds) = PretrainedLoader<T>.LoadWithEosTokenIdsAsync(source).GetAwaiter().GetResult();
            if (model is VisionLanguage.Document.MPLUGDocOwl<T> docOwl)
            {
                // A visual question is tokenized inside the network. Share the builder's
                // explicit tokenizer, or the one resolved next to the checkpoint.
                try
                {
                    var tokenizer = _tokenizer ?? PretrainedLoader<T>.TryLoadTokenizer(source);
                    if (tokenizer is not null) docOwl.AttachTokenizer(tokenizer);
                    _tokenizer = tokenizer;
                }
                catch
                {
                    docOwl.Dispose();
                    throw;
                }
            }
            else if (_tokenizer is null)
            {
                _tokenizer = PretrainedLoader<T>.TryLoadTokenizer(source);
            }
        }

        return (model, eosTokenIds);
    }

    /// <summary>Downloads a pretrained model by its Hugging Face repository ID and restores its verified weights.</summary>
    /// <param name="modelId">The Hugging Face repository ID.</param>
    /// <param name="hub">Optional caller-owned client for a custom cache or access token.</param>
    /// <param name="cancellationToken">Cancels the download.</param>
    public static async Task<IFullModel<T, TInput, TOutput>> FromPretrainedAsync(string modelId,
        ModelLoading.HuggingFaceModelLoader<T>? hub = null, CancellationToken cancellationToken = default)
    {
        if (typeof(TInput) != typeof(Tensor<T>) || typeof(TOutput) != typeof(Tensor<T>))
            throw new InvalidOperationException("Pretrained decoder models require Tensor<T> input and output.");

        var source = PretrainedSource.HuggingFace(modelId);
        var model = hub is null
            ? await PretrainedLoader<T>.LoadAsync(source, cancellationToken).ConfigureAwait(false)
            : await PretrainedLoader<T>.LoadFromHubAsync(source, hub, cancellationToken).ConfigureAwait(false);
        return (IFullModel<T, TInput, TOutput>)model;
    }
}
