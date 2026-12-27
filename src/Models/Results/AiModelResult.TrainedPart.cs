using AiDotNet.Interfaces;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Models.Results;

// A result whose network started from published weights and trained its last layer only is saved without those weights: the
// file refers to the published files by content, and is refused without exactly those.
public partial class AiModelResult<T, TInput, TOutput>
{
    private const string SavedInPart = "This result is saved without the published weights it was trained from.";

    // Returns null when the model has to be saved in full.
    private byte[]? SerializeTrainedPart(
        IFullModel<T, TInput, TOutput> model, ModelSaveOptions? options, out PublishedReference? reference)
    {
        reference = null;
        TrainingNotices = TrainingNotices.Where(notice => !notice.StartsWith(SavedInPart, StringComparison.Ordinal)).ToArray();
        if (options?.IncludePretrainedWeights == true || model is not NeuralNetworkBase<T> network) return null;

        bool publishedTokenizer = Tokenizer is not null && ReferenceEquals(network.PublishedOrigin?.Tokenizer, Tokenizer);
        if (network.TrySerializeTrainedPart(publishedTokenizer, out reference) is not { } data || reference is null) return null;

        reference.Tokenization = TokenizationConfig;
        TrainingNotices = TrainingNotices.Append(
            $"{SavedInPart} Opening the file needs {reference} with "
            + string.Join(", ", reference.Files.Select(file => $"{file.Name} (SHA-256 {file.Sha256})")) + ".").ToArray();
        return data;
    }

    /// <summary>
    /// Refuses postprocessing that could not be opened again, since <see cref="Predict(TInput)"/> would answer without it, and
    /// notes the parts no file holds. The methods that need those throw until they are configured again.
    /// </summary>
    private void CheckPartsBesideTheModel()
    {
        if (PostprocessingPipeline?.Transformers.FirstOrDefault(
            step => !AiDotNet.Serialization.SafeSerializationBinder.CanBeOpened(step.GetType())) is { } unknown)
        {
            throw new NotSupportedException(
                $"The postprocessing step {unknown.GetType().Name} cannot be restored from a file: only AiDotNet's own "
                + "transformers can. Leave it out of the build and apply it to what Predict returns.");
        }

        var notices = new List<string>();
        if (Tokenizer is not null && PublishedWeights is not { TokenizerFiles.Count: > 0 })
            notices.Add(NotSaved("tokenizer with its settings", "ConfigureTokenizer"));
        if (TextVectorizer is not null) notices.Add(NotSaved("fitted text vectorizer", "ConfigureTextVectorizer"));
        if (notices.Count > 0) TrainingNotices = TrainingNotices.Union(notices).ToArray();
    }

    private static string NotSaved(string part, string method)
        => $"The {part} is not in the saved file. Give it to {method} of the builder that opens the file.";

    private IFullModel<T, TInput, TOutput> OpenTrainedPart(PublishedReference reference, IFullModel<T, TInput, TOutput>? configured)
    {
        // A builder configured with the same source says where the files are now.
        string? directory = (configured as NeuralNetworkBase<T>)?.PublishedOrigin?.Directory;
        var network = NeuralNetworkBase<T>.OpenTrainedPart(reference, directory, SerializedModelData);
        AttachTokenizer(network.PublishedOrigin?.Tokenizer, reference.Tokenization, network.PublishedOrigin?.EosTokenIds);
        return network as IFullModel<T, TInput, TOutput>
            ?? throw new InvalidOperationException(
                $"The saved {reference.Network} does not take {typeof(TInput).Name} and return {typeof(TOutput).Name}.");
    }
}
