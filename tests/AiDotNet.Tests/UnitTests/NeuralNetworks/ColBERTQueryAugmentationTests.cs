using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// ColBERT encodes every query as exactly N<sub>q</sub> tokens, padding with [MASK] (Khattab &amp; Zaharia 2020,
/// section 3.2) (#2396).
/// </summary>
public class ColBERTQueryAugmentationTests
{
    private const int QueryLength = 8, Pad = 0, Cls = 2, Sep = 3, Mask = 4, QueryMarker = 5, DocumentMarker = 6;

    private static readonly ITokenizer Words = TinyTextTokenizers.Words("a", "cat", "photo", "of", ".");

    private static ColBERT<double> Create(ITokenizer? tokenizer = null) =>
        new ColBERT<double>(
            new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                inputSize: 16, outputSize: 8),
            new ColBERTOptions
            {
                VocabSize = 40, EmbeddingDimension = 16, OutputDimension = 8, MaxSequenceLength = 32, MaxDocumentLength = 32,
                MaxQueryLength = QueryLength, NumLayers = 1, NumHeads = 2, FeedForwardDim = 32,
                MaskTokenId = Mask, QueryMarkerTokenId = QueryMarker, DocumentMarkerTokenId = DocumentMarker,
            },
            tokenizer: tokenizer ?? Words);

    [Fact]
    public void Default_IsThePapersQueryLength()
    {
        Assert.Equal(32, new ColBERTOptions().MaxQueryLength);
    }

    [Fact]
    public void ShortQuery_IsPaddedToTheQueryLength_WithMaskTokens()
    {
        var model = Create();

        // [CLS] [Q] a cat [SEP] and three [MASK]; the document has no filling.
        AssertRows(Encode(model, Cls, QueryMarker, 7, 8, Sep, Mask, Mask, Mask), model.EmbedQueryLateInteraction("a cat"));
        AssertRows(Encode(model, Cls, DocumentMarker, 7, 8, Sep), model.EmbedLateInteraction("a cat"));

        // Guards the comparison above: filling up with padding instead drops those rows.
        var padded = Encode(model, Cls, QueryMarker, 7, 8, Sep, Pad, Pad, Pad);
        Assert.All(Enumerable.Range(0, 8), d => Assert.Equal(0.0, padded[7, d]));
    }

    [Fact]
    public void Punctuation_IsLeftOutOfADocumentButNotOfAQuery()
    {
        var model = Create();
        Assert.Equal(5, model.EmbedLateInteraction("a cat .").Rows);
        Assert.Equal(QueryLength, model.EmbedQueryLateInteraction("a cat .").Rows);
    }

    [Fact]
    public void ATokenizerWithoutClsOrWithIdsTheModelLacks_IsRefused()
    {
        var gptStyle = LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.OPT, new[] { "a photo of a cat" }, 300);
        Assert.Throws<InvalidOperationException>(() => Create(gptStyle).EmbedQueryLateInteraction("a photo of a cat"));
    }

    [Fact]
    public void LongQuery_IsCutToTheQueryLength_AndKeepsItsTrailingSeparator()
    {
        var model = Create();
        string longQuery = string.Join(" ", Enumerable.Repeat("a photo of a cat", 5));

        Assert.True(model.EmbedLateInteraction(longQuery).Rows > QueryLength, "The fixture query is not long enough to cut.");
        AssertRows(Encode(model, Cls, QueryMarker, 7, 9, 10, 7, 8, Sep), model.EmbedQueryLateInteraction(longQuery));
    }

    private static Matrix<double> Encode(ColBERT<double> model, params int[] ids)
        => model.Predict(new Tensor<double>(ids.Select(id => (double)id).ToArray(), new[] { ids.Length })).ToMatrix();

    private static void AssertRows(Matrix<double> expected, Matrix<double> actual)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        for (int row = 0; row < expected.Rows; row++)
            for (int column = 0; column < expected.Columns; column++)
                Assert.Equal(expected[row, column], actual[row, column], 10);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(33)]
    public void Validate_RejectsAQueryLengthOutsideTheSequence(int queryLength)
    {
        var options = new ColBERTOptions { MaxSequenceLength = 32, MaxQueryLength = queryLength };
        Assert.Throws<ArgumentException>(() => options.Validate());
    }
}
