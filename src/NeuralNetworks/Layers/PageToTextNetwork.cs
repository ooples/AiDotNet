using AiDotNet.ModelLoading;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>A network that encodes page images and writes text about them, one word piece at a time.</summary>
internal interface IPageToTextNetwork<T>
{
    /// <summary>Word pieces the decoder knows.</summary>
    int VocabularySize { get; }

    /// <summary>The encoder's output <c>[B, positions, hidden]</c> for prepared page images <c>[B, C, H, W]</c>.</summary>
    Tensor<T> Encode(Tensor<T> pages);

    /// <summary>Prepares the decoder to write about encoded pages.</summary>
    PageDecoderState<T> StartDecoding(Tensor<T> page);

    /// <summary>Reads tokens <c>[B, L]</c> (one at a time after the first call) and scores the token after each,
    /// <c>[B, L, vocabulary]</c>.</summary>
    Tensor<T> Step(Tensor<T> tokens, PageDecoderState<T> state);

    /// <summary>Loads a published network under the names of its Hugging Face class.</summary>
    void LoadTorchWeights(TorchTensorSource source);
}

/// <summary>What attention reads from: keys and values <c>[B, heads, positions, width]</c>.</summary>
internal sealed record AttentionMemory<T>(Tensor<T> Key, Tensor<T> Value);

/// <summary>What a decoder keeps between generated tokens, so each step computes only the new position.</summary>
internal sealed class PageDecoderState<T>
{
    /// <summary>Pages being written about.</summary>
    internal int Batch { get; init; }

    /// <summary>Tokens read so far.</summary>
    internal int Length { get; set; }

    /// <summary>Per block, the page.</summary>
    internal AttentionMemory<T>[] Page { get; init; } = Array.Empty<AttentionMemory<T>>();

    /// <summary>Per block, the tokens read so far.</summary>
    internal AttentionMemory<T>?[] Text { get; init; } = Array.Empty<AttentionMemory<T>?>();

    /// <summary>Checks the next tokens and returns how many each page gets.</summary>
    internal int Accept(Tensor<T> tokens)
    {
        if (tokens.Rank != 2 || tokens.Shape[0] != Batch || tokens.Shape[1] == 0)
            throw new ArgumentException($"Expected token ids [{Batch}, L]; got [{string.Join(", ", tokens.Shape.ToArray())}].", nameof(tokens));
        if (Length > 0 && tokens.Shape[1] != 1) throw new ArgumentException("After the first call the decoder reads one token at a time.", nameof(tokens));
        return tokens.Shape[1];
    }

    /// <summary>Adds the new tokens' keys and values to what block <paramref name="block"/> has read.</summary>
    internal AttentionMemory<T> Extend(AiDotNet.Tensors.Engines.IEngine engine, int block, Tensor<T> key, Tensor<T> value)
    {
        if (Text[block] is { } before)
        {
            key = engine.TensorConcatenate(new[] { before.Key, key }, 2);
            value = engine.TensorConcatenate(new[] { before.Value, value }, 2);
        }
        var text = new AttentionMemory<T>(key, value);
        Text[block] = text;
        return text;
    }
}

/// <summary>What every page-to-text network does the same way.</summary>
internal static class PageToTextNetworkExtensions
{
    /// <summary>The scores <c>[B, L, vocabulary]</c> of the token after each of the given ones <c>[B, L]</c>.</summary>
    internal static Tensor<T> Decode<T>(this IPageToTextNetwork<T> network, Tensor<T> tokens, Tensor<T> page) =>
        network.Step(tokens, network.StartDecoding(page));
}
