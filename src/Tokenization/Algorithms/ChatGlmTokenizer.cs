using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.Tokenization.Algorithms;

/// <summary>
/// ChatGLM3's tokenizer: a SentencePiece model whose every sequence starts with <c>[gMASK]</c> and <c>sop</c>. A type of its
/// own, so that nothing that stores or copies a plain SentencePiece tokenizer can drop those two tokens unnoticed.
/// </summary>
internal sealed class ChatGlmTokenizer : SentencePieceModelTokenizer
{
    private static readonly string[] Prefix = { "[gMASK]", "sop" };

    // The command tokens follow the model's pieces in this order.
    private static readonly string[] Commands =
    {
        "[MASK]", "[gMASK]", "[sMASK]", "sop", "eop", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
    };

    /// <summary>Creates the tokenizer over <paramref name="model"/>.</summary>
    /// <param name="model">The published <c>tokenizer.model</c>.</param>
    /// <param name="specialTokens">Its unknown, padding and end tokens.</param>
    /// <param name="addedTokens">The command tokens the repository matches in a text. The others are read as plain text.</param>
    public ChatGlmTokenizer(SentencePieceModel model, SpecialTokens specialTokens, IReadOnlyList<SentencePieceAddedToken> addedTokens)
        : base(model, specialTokens, addedTokens: WithPrefix(model, addedTokens))
    {
    }

    /// <inheritdoc />
    protected override int SpecialTokensAddedCount => Prefix.Length;

    /// <inheritdoc />
    protected override List<string> AddSpecialTokensToSequence(List<string> tokens) => Prefix.Concat(tokens).ToList();

    private static List<SentencePieceAddedToken> WithPrefix(SentencePieceModel model, IReadOnlyList<SentencePieceAddedToken> added)
    {
        var tokens = added.ToList();
        foreach (var token in Prefix)
            if (tokens.All(t => t.Content != token))
                tokens.Add(new SentencePieceAddedToken(token, model.Count + System.Array.IndexOf(Commands, token), special: false));
        return tokens;
    }
}
