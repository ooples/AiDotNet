using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>Reads the published text encoder a conditioner's options name, through <see cref="PretrainedFiles"/>.</summary>
internal static class TextEncoderCheckpoint
{
    /// <summary>
    /// The options a conditioner builds itself from: a copy of <paramref name="options"/> of its own, holding the
    /// checkpoint's configuration when its <c>Pretrained</c> source names one.
    /// </summary>
    public static TOptions Prepare<TOptions>(TOptions? options) where TOptions : TextConditionerOptions, new()
    {
        var own = (options ?? new TOptions()).Snapshot<TOptions>();
        if (SourceOf(own) is not { } source)
            own.CheckpointConfig = null;
        else if (own.CheckpointConfig is null || !CloneEngine.IsRebuildingModel)
            own.CheckpointConfig = new PretrainedFiles(source).ReadConfig();
        return own;
    }

    /// <summary><paramref name="tokenizer"/>, or the one <paramref name="options"/>' checkpoint was published with.</summary>
    public static ITokenizer Tokenizer(ITokenizer? tokenizer, TextConditionerOptions options)
    {
        if (tokenizer is not null) return tokenizer;
        return SourceOf(options) is { } source
            ? PretrainedFiles.OpenTokenizer(source)
            : throw new ArgumentNullException(nameof(tokenizer),
                "Pass the encoder's tokenizer, or set the options' Pretrained source to load the published one with its weights.");
    }

    /// <summary>
    /// Opens the weights <paramref name="options"/> name, or returns null when there are none to read: no source is set, or
    /// the model is a copy that receives its original's weights.
    /// </summary>
    /// <param name="options">The conditioner's own options.</param>
    /// <param name="include">Whether a stored tensor belongs to the text encoder. The rest of the file (a decoder, an image
    /// tower) is not read.</param>
    public static PretrainedWeights? OpenWeights(TextConditionerOptions options, Func<string, bool> include) =>
        SourceOf(options) is { } source && !CloneEngine.IsRebuildingModel
            ? new PretrainedFiles(source).OpenWeights(PretrainedFiles.TransformersWeights, include)
            : null;

    private static PretrainedSource? SourceOf(TextConditionerOptions options) => (options as IPretrainedTextOptions)?.Pretrained;
}
