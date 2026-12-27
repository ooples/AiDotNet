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
        var notices = new List<string>
        {
            $"{SavedInPart} Opening the file needs {reference} with "
            + string.Join(", ", reference.Files.Select(file => $"{file.Name} (SHA-256 {file.Sha256})")) + ".",
        };
        // No saved result holds these. Without a word, the opened one would answer differently or not at all.
        if (Tokenizer is not null && !publishedTokenizer) notices.Add(NotSaved("tokenizer"));
        if (TextVectorizer is not null) notices.Add(NotSaved("text vectorizer"));
        if (PostprocessingPipeline is not null) notices.Add(NotSaved("postprocessing"));
        TrainingNotices = TrainingNotices.Union(notices).ToArray();
        return data;
    }

    private static string NotSaved(string part) => $"The {part} is not in the saved file and has to be configured again after opening it.";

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
