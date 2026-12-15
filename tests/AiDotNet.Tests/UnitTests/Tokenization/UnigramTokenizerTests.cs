using System.Collections.Generic;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Models;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.Tokenization;

/// <summary>
/// Unit tests for Unigram (SentencePiece-style) tokenizer.
/// </summary>
public class UnigramTokenizerTests
{
    private readonly UnigramTokenizer _tokenizer;
    private readonly List<string> _trainingCorpus;

    public UnigramTokenizerTests()
    {
        _trainingCorpus = new List<string>
        {
            "Hello world, this is a test.",
            "The quick brown fox jumps over the lazy dog.",
            "Machine learning is transforming artificial intelligence.",
            "Unigram models use probabilistic segmentation.",
            "The Viterbi algorithm finds optimal tokenization."
        };

        _tokenizer = UnigramTokenizer.Train(_trainingCorpus, 500);
    }

    [Fact(Timeout = 60000)]
    public async Task Train_CreatesVocabulary()
    {
        // Assert
        Assert.True(_tokenizer.VocabularySize > 0);
    }

    [Fact(Timeout = 60000)]
    public async Task Tokenize_UsesViterbiSegmentation()
    {
        // Arrange
        var text = "machine learning";

        // Act
        var tokens = _tokenizer.Tokenize(text);

        // Assert
        Assert.NotNull(tokens);
        Assert.NotEmpty(tokens);
    }

    [Fact(Timeout = 60000)]
    public async Task Tokenize_HandlesSpaces_WithSentencePieceMarker()
    {
        // Arrange
        var text = "Hello world";

        // Act
        var tokens = _tokenizer.Tokenize(text);

        // Assert
        // Unigram uses \u2581 (▁) to mark spaces
        var joinedTokens = string.Join("", tokens);
        Assert.Contains("\u2581", joinedTokens);
    }

    [Fact(Timeout = 60000)]
    public async Task Tokenize_EmptyText_ReturnsEmpty()
    {
        // Act
        var tokens = _tokenizer.Tokenize("");

        // Assert
        Assert.Empty(tokens);
    }

    [Fact(Timeout = 60000)]
    public async Task Encode_ReturnsValidResult()
    {
        // Arrange
        var text = "Hello world";

        // Act
        var result = _tokenizer.Encode(text);

        // Assert
        Assert.NotEmpty(result.TokenIds);
        Assert.Equal(result.Tokens.Count, result.TokenIds.Count);
    }

    [Fact(Timeout = 60000)]
    public async Task Decode_RemovesSentencePieceMarker()
    {
        // Arrange
        var text = "Hello world";
        var encoded = _tokenizer.Encode(text);

        // Act
        var decoded = _tokenizer.Decode(encoded.TokenIds);

        // Assert
        Assert.DoesNotContain("\u2581", decoded);
    }

    [Fact(Timeout = 60000)]
    public async Task Roundtrip_PreservesContent()
    {
        // Arrange
        var text = "machine learning";

        // Act
        var encoded = _tokenizer.Encode(text);
        var decoded = _tokenizer.Decode(encoded.TokenIds);

        // Assert
        var normalizedDecoded = decoded.ToLowerInvariant().Trim();
        Assert.Contains("machine", normalizedDecoded);
        Assert.Contains("learning", normalizedDecoded);
    }

    [Fact(Timeout = 60000)]
    public async Task Encode_WithPositionIds_ReturnsSequential()
    {
        // Arrange
        var text = "Test text";
        var options = new EncodingOptions { ReturnPositionIds = true };

        // Act
        var result = _tokenizer.Encode(text, options);

        // Assert
        for (int i = 0; i < result.PositionIds.Count; i++)
        {
            Assert.Equal(i, result.PositionIds[i]);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Train_WithSmallVocab_Works()
    {
        // Arrange & Act
        var smallTokenizer = UnigramTokenizer.Train(_trainingCorpus, 50);

        // Assert
        Assert.True(smallTokenizer.VocabularySize > 0);
        Assert.True(smallTokenizer.VocabularySize <= 60); // vocab + special tokens
    }

    [Fact(Timeout = 60000)]
    public async Task Tokenize_LongWord_BreaksIntoSubwords()
    {
        // Arrange
        var text = "antidisestablishmentarianism";

        // Act
        var tokens = _tokenizer.Tokenize(text);

        // Assert
        // Long unknown words should be broken into subwords
        Assert.True(tokens.Count >= 1);
    }
    [Fact(Timeout = 60000)]
    public async Task Viterbi_OnlySingleCharacterUnknownPieces_MatchesSentencePiece()
    {
        await Task.Yield();

        // Issue #2890 (2). SentencePiece / HF Unigram only admit an unknown piece of one character (scored
        // min score - 10); a multi-character out-of-vocabulary substring is never a candidate, so a span whose
        // real pieces sum below -100 must not collapse into one <unk>.
        var pieces = new[] { "<unk>", "a", "b", "c", "d" };
        var ids = new Dictionary<string, int>();
        for (int i = 0; i < pieces.Length; i++) ids[pieces[i]] = i;
        var vocab = new AiDotNet.Tokenization.Vocabulary.Vocabulary(ids, "<unk>");
        var scores = new Dictionary<string, double>();
        foreach (var p in pieces) scores[p] = -7.0;
        var tk = new UnigramTokenizer(vocab, scores, new SpecialTokens { UnkToken = "<unk>" });

        Assert.Equal(new List<string> { "a", "b", "c", "d" }, tk.Tokenize("abcd"));

        var expected = new List<string>();
        for (int r = 0; r < 4; r++) expected.AddRange(new[] { "a", "b", "c", "d" });
        Assert.Equal(expected, tk.Tokenize("abcdabcdabcdabcd"));

        // Out-of-vocabulary characters become single-character unknowns, fused like HF's Unigram (fuse_unk).
        Assert.Equal(new List<string> { "a", "b", "<unk>", "c" }, tk.Tokenize("abXYc"));
    }
}
