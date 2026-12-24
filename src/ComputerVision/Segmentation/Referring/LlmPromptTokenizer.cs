using AiDotNet.Helpers;
using System.IO;
using AiDotNet.Tokenization.Algorithms;

namespace AiDotNet.ComputerVision.Segmentation.Referring;

/// <summary>
/// Turns the prompts of the LLM-based referring segmenters (PixelLM, OMG-LLaVA) into token ids: with the released
/// SentencePiece model, its pieces; without it, the UTF-8 bytes of the text as the vocabulary's byte-fallback pieces
/// (<c>&lt;0x00&gt;</c> to <c>&lt;0xFF&gt;</c>), which every SentencePiece BPE vocabulary of these LLMs holds.
/// </summary>
internal sealed class LlmPromptTokenizer
{
    private readonly SentencePieceModel? _model;
    private readonly int _byteOffset;

    /// <param name="model">The SentencePiece model, or null for byte pieces.</param>
    /// <param name="bosId">The beginning-of-sequence id.</param>
    /// <param name="byteOffset">The id of <c>&lt;0x00&gt;</c> (3 in LLaMA's vocabulary).</param>
    internal LlmPromptTokenizer(SentencePieceModel? model, int bosId, int byteOffset)
    {
        _model = model;
        BosId = model?.BosId ?? bosId;
        _byteOffset = byteOffset;
    }

    /// <summary>Builds the tokenizer from a model file or its bytes, or the byte-piece tokenizer when neither is given.</summary>
    internal static LlmPromptTokenizer Create(string? path, byte[]? bytes, string pathOption, int bosId, int byteOffset)
    {
        var data = bytes ?? (path is { Length: > 0 } ? File.ReadAllBytes(OptionPath.RequireFile(path, pathOption)) : null);
        return new LlmPromptTokenizer(data is null ? null : new SentencePieceModel(data), bosId, byteOffset);
    }

    /// <summary>The beginning-of-sequence id.</summary>
    internal int BosId { get; }

    /// <summary>The ids of <paramref name="text"/>, after <see cref="BosId"/> when <paramref name="withBos"/> is set.</summary>
    internal int[] Encode(string text, bool withBos)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        var ids = new List<int>();
        if (withBos) ids.Add(BosId);
        if (_model is not null) ids.AddRange(_model.Encode(text));
        else ids.AddRange(System.Text.Encoding.UTF8.GetBytes(text).Select(b => _byteOffset + b));
        return ids.ToArray();
    }
}
