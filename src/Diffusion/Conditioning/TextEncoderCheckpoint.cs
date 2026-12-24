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

    // Published standalone text encoders can omit the text_model prefix used in a dual encoder.
    internal static bool IsClipTextTensor(string name) =>
        name.StartsWith("text_model.", StringComparison.Ordinal)
        || name.StartsWith("embeddings.", StringComparison.Ordinal)
        || name.StartsWith("encoder.", StringComparison.Ordinal)
        || name.StartsWith("final_layer_norm.", StringComparison.Ordinal)
        || name.StartsWith("head.", StringComparison.Ordinal);

    // Older transformers versions persist position indices that the encoder creates from the input length.
    internal static bool IsPositionBuffer(string name) =>
        name is "text_model.embeddings.position_ids" or "embeddings.position_ids";

    internal static void RequireT5WeightsUsed(PretrainedWeights checkpoint, int teacherDepth = 0, int[]? selected = null)
    {
        var weights = checkpoint.Weights;
        checkpoint.RequireAllUsed(name =>
        {
            // The encoder can also publish a tied copy of the token table under its own name.
            if (name == "encoder.embed_tokens.weight" && weights.Contains("shared.weight"))
                return weights.ShapeOf(name) is { } alias && weights.ShapeOf("shared.weight") is { } shared
                    && alias.SequenceEqual(shared);

            const string prefix = "encoder.block.";
            if (selected is null || !name.StartsWith(prefix, StringComparison.Ordinal)) return false;
            int end = name.IndexOf('.', prefix.Length);
            return end > prefix.Length
                && int.TryParse(name.Substring(prefix.Length, end - prefix.Length), System.Globalization.NumberStyles.None,
                    System.Globalization.CultureInfo.InvariantCulture, out int block)
                && block < teacherDepth && Array.IndexOf(selected, block) < 0;
        });
    }

    private static PretrainedSource? SourceOf(TextConditionerOptions options) => (options as IPretrainedTextOptions)?.Pretrained;
}
