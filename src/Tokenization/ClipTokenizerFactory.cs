using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Tokenization.Vocabulary;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Tokenization;

/// <summary>
/// Factory for creating CLIP-compatible tokenizers.
/// </summary>
/// <remarks>
/// <para>
/// CLIP uses a BPE tokenizer with a vocabulary of 49408 tokens. This factory
/// provides methods to create tokenizers from pretrained vocabulary files
/// or to use a default configuration for testing.
/// </para>
/// <para><b>For Beginners:</b> CLIP needs a special tokenizer to break text into pieces.
///
/// A tokenizer factory is like a tool shop that builds tokenizers:
/// 1. You can load a pretrained tokenizer (recommended for production)
/// 2. You can create a simple tokenizer for testing
/// 3. The factory handles all the configuration details
///
/// Example usage:
/// <code>
/// // Load from pretrained files (recommended)
/// var tokenizer = ClipTokenizerFactory.FromPretrained(
///     "path/to/vocab.json",
///     "path/to/merges.txt"
/// );
///
/// // Or create a simple one for testing
/// var tokenizer2 = ClipTokenizerFactory.CreateSimple();
/// </code>
/// </para>
/// </remarks>
public static class ClipTokenizerFactory
{
    /// <summary>
    /// The default vocabulary size for CLIP models.
    /// </summary>
    public const int DefaultVocabSize = 49408;

    /// <summary>
    /// The default maximum sequence length for CLIP text encoder.
    /// </summary>
    public const int DefaultMaxLength = 77;

    /// <summary>
    /// The CLIP-specific pre-tokenization pattern.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This pattern is similar to GPT-2 but handles lowercase conversion and
    /// special handling of punctuation that CLIP expects.
    /// </para>
    /// </remarks>
    public const string ClipPattern = @"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+";

    /// <summary>
    /// Creates a CLIP tokenizer from pretrained vocabulary and merge files.
    /// </summary>
    /// <param name="vocabPath">Path to the vocabulary JSON file (vocab.json).</param>
    /// <param name="mergesPath">Path to the merges text file (merges.txt).</param>
    /// <returns>A CLIP-compatible BPE tokenizer.</returns>
    /// <remarks>
    /// <para>
    /// The vocabulary file should be a JSON dictionary mapping tokens to IDs.
    /// The merges file should contain BPE merge rules, one per line.
    /// </para>
    /// <para><b>For Beginners:</b> To use CLIP's pretrained tokenizer:
    ///
    /// 1. Download the vocabulary files from HuggingFace:
    ///    - openai/clip-vit-base-patch32
    ///    - Files: vocab.json, merges.txt
    ///
    /// 2. Load them using this method:
    ///    <code>
    ///    var tokenizer = ClipTokenizerFactory.FromPretrained(
    ///        "vocab.json",
    ///        "merges.txt"
    ///    );
    ///    </code>
    ///
    /// 3. Use the tokenizer:
    ///    <code>
    ///    var result = tokenizer.Encode("a photo of a cat");
    ///    // result.TokenIds: [49406, 320, 1125, 539, 320, 2368, 49407, ...]
    ///    </code>
    /// </para>
    /// </remarks>
    public static BpeTokenizer FromPretrained(string vocabPath, string mergesPath)
    {
        if (string.IsNullOrWhiteSpace(vocabPath))
            throw new ArgumentException("Vocabulary path cannot be null or empty.", nameof(vocabPath));
        if (string.IsNullOrWhiteSpace(mergesPath))
            throw new ArgumentException("Merges path cannot be null or empty.", nameof(mergesPath));
        if (!File.Exists(vocabPath))
            throw new FileNotFoundException($"Vocabulary file not found: {vocabPath}");
        if (!File.Exists(mergesPath))
            throw new FileNotFoundException($"Merges file not found: {mergesPath}");

        return (BpeTokenizer)HuggingFace.HuggingFaceTokenizerLoader.Load(TokenizerFiles.FromClipPair(vocabPath, mergesPath));
    }

    /// <summary>
    /// Creates a simple CLIP tokenizer for testing without pretrained files.
    /// </summary>
    /// <param name="corpus">Optional corpus to train on. If null, uses a minimal configuration.</param>
    /// <param name="vocabSize">The vocabulary size to train. Default is 1000 for quick testing.</param>
    /// <returns>A CLIP-style BPE tokenizer.</returns>
    /// <remarks>
    /// <para>
    /// This creates a minimal tokenizer suitable for testing and development.
    /// For production use, always use <see cref="FromPretrained"/> with the
    /// actual CLIP vocabulary files.
    /// </para>
    /// <para><b>For Beginners:</b> Use this for quick testing only!
    ///
    /// This tokenizer won't produce the same results as the real CLIP tokenizer.
    /// It's only meant for:
    /// - Unit testing
    /// - Development and debugging
    /// - Understanding how the tokenizer works
    ///
    /// For real applications, always use the pretrained vocabulary files.
    /// </para>
    /// </remarks>
    public static BpeTokenizer CreateSimple(IEnumerable<string>? corpus = null, int vocabSize = 1000)
    {
        // Use a basic English corpus if none provided
        corpus ??= new[]
        {
            "a photo of a cat",
            "a photo of a dog",
            "a picture of a bird",
            "an image of a car",
            "a drawing of a house",
            "the quick brown fox jumps over the lazy dog",
            "hello world",
            "artificial intelligence",
            "machine learning",
            "neural network"
        };

        return BpeTokenizer.Train(
            corpus,
            vocabSize,
            SpecialTokens.Clip(),
            ClipPattern
        );
    }

    /// <summary>
    /// Creates an offline CLIP test tokenizer whose embedding-table shape is
    /// exactly <paramref name="vocabSize"/>.
    /// </summary>
    /// <param name="vocabSize">Required vocabulary-table size.</param>
    /// <param name="corpus">Optional small corpus used for functional tokens.</param>
    /// <returns>
    /// A functional test tokenizer padded with inert reserved tokens to the
    /// requested size. It is shape-compatible, but it is not a substitute for
    /// the released CLIP vocabulary and merge ranks when loading checkpoints.
    /// </returns>
    /// <remarks>
    /// Paper-fidelity and performance fixtures need the real embedding-table
    /// dimensions without downloading model assets during CI. Padding only the
    /// unused tail preserves deterministic tokenization of the supplied corpus
    /// while ensuring parameter counts and checkpoint layouts are not silently
    /// measured against a tiny test vocabulary.
    /// </remarks>
    public static BpeTokenizer CreateShapeCompatibleForTesting(
        int vocabSize = DefaultVocabSize,
        IEnumerable<string>? corpus = null)
    {
        if (vocabSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(vocabSize), vocabSize,
                "Vocabulary size must be positive.");

        var tokenizer = CreateSimple(corpus, vocabSize);
        if (tokenizer.VocabularySize > vocabSize)
            throw new ArgumentException(
                $"The trained test vocabulary contains {tokenizer.VocabularySize} tokens, " +
                $"which exceeds the requested shape of {vocabSize}.",
                nameof(vocabSize));

        for (int index = tokenizer.VocabularySize; index < vocabSize; index++)
            tokenizer.Vocabulary.AddToken($"<|reserved_clip_{index:D8}|>");

        return tokenizer;
    }

    /// <summary>
    /// Gets the default encoding options for CLIP text encoding.
    /// </summary>
    /// <param name="maxLength">The maximum sequence length. Default is 77.</param>
    /// <returns>Encoding options configured for CLIP.</returns>
    /// <remarks>
    /// <para>
    /// CLIP expects text to be:
    /// - Padded to exactly 77 tokens (or truncated if longer)
    /// - Starting with the BOS token
    /// - Ending with the EOS token
    /// </para>
    /// </remarks>
    public static EncodingOptions GetDefaultEncodingOptions(int maxLength = DefaultMaxLength)
    {
        return new EncodingOptions
        {
            MaxLength = maxLength,
            Padding = true,
            PaddingSide = "right",
            Truncation = true,
            TruncationSide = "right",
            AddSpecialTokens = true,
            ReturnAttentionMask = true
        };
    }

    /// <summary>
    /// Validates that a tokenizer is compatible with CLIP.
    /// </summary>
    /// <param name="tokenizer">The tokenizer to validate.</param>
    /// <returns>True if the tokenizer is compatible, false otherwise.</returns>
    /// <remarks>
    /// <para>
    /// A CLIP-compatible tokenizer must:
    /// - Have the correct special tokens
    /// - Support the expected vocabulary size (close to 49408)
    /// </para>
    /// </remarks>
    public static bool IsClipCompatible(ITokenizer tokenizer)
    {
        if (tokenizer == null)
            return false;

        // Check special tokens
        var specialTokens = tokenizer.SpecialTokens;
        if (specialTokens.BosToken != "<|startoftext|>" && specialTokens.ClsToken != "<|startoftext|>")
            return false;
        if (specialTokens.EosToken != "<|endoftext|>")
            return false;

        // Check vocabulary size is reasonable for CLIP
        if (tokenizer.VocabularySize < 1000 || tokenizer.VocabularySize > 100000)
            return false;

        return true;
    }
}

/// <summary>
/// Says, when a model saved by an earlier version is loaded, that text it reads through CLIP's vocabulary gets other token
/// ids than when it was saved.
/// </summary>
/// <remarks>
/// Earlier versions did not read the <c>&lt;/w&gt;</c> that ends a word in CLIP's vocabulary. A saved model does not hold its
/// tokenizer, so what decides is the tokenizer of the loading model and whether the file's header carries
/// <see cref="ModelFileMetadata.ReadsClipWordEnds"/>, which every file written since then does.
/// </remarks>
internal static class ClipTokenIdNotice
{
    internal const string Text =
        "[AiDotNet] This model was saved by a version that split words wrongly with CLIP's published vocabulary. It loads as " +
        "before, but its text now gets the token ids of the original CLIP tokenizer. Published CLIP weights become more " +
        "accurate. If you trained the text side with the earlier version, train it again; if you stored text embeddings, " +
        "compute them again. Saving the model with this version ends this notice.";

    /// <summary>Writes the notice when <paramref name="file"/> is an earlier version's and a tokenizer of
    /// <paramref name="model"/>, or <paramref name="attached"/>, reads CLIP's vocabulary.</summary>
    public static void AfterLoading(object model, ModelFileMetadata file, ITokenizer? attached = null)
    {
        if (file.ReadsClipWordEnds) return;
        if (IsAffected(attached) || HoldsAffected(model, new HashSet<object>(ReferenceComparer.Instance)))
            System.Diagnostics.Trace.TraceWarning(Text);
    }

    /// <inheritdoc cref="AfterLoading(object, ModelFileMetadata, ITokenizer?)"/>
    public static void AfterLoading(object model, string filePath)
    {
        using var file = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
        AfterLoading(model, ModelFileHeader.ReadHeaderFromStream(file).Metadata);
    }

    // Several text encoders in one, which are not a model themselves.
    private static bool IsConditioner(object part) => part.GetType().GetInterfaces()
        .Any(type => type.IsGenericType && type.GetGenericTypeDefinition() == typeof(IConditioningModule<>));

    private static bool IsAffected(ITokenizer? tokenizer) => tokenizer is BpeTokenizer { MarksWordEnds: true };

    // The tokenizers of a model are fields of the model, of its options, or of a text encoder it holds.
    private static bool HoldsAffected(object owner, HashSet<object> seen)
    {
        if (!seen.Add(owner)) return false;
        for (var type = owner.GetType(); type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var field in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                if (field.FieldType.IsValueType || field.FieldType == typeof(string)) continue;
                switch (field.GetValue(owner))
                {
                    case ITokenizer tokenizer when IsAffected(tokenizer):
                        return true;
                    case { } part when part is IModelSerializer or ModelOptions || IsConditioner(part):
                        if (HoldsAffected(part, seen)) return true;
                        break;
                }
            }
        }
        return false;
    }

    private sealed class ReferenceComparer : IEqualityComparer<object>
    {
        public static readonly ReferenceComparer Instance = new();

        bool IEqualityComparer<object>.Equals(object? x, object? y) => ReferenceEquals(x, y);

        int IEqualityComparer<object>.GetHashCode(object obj) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(obj);
    }
}
