using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Bark's transformers against suno-ai/bark's own code with the same small weights
/// (<c>tools/reference-data/bark_reference.py</c>).</summary>
public class BarkReferenceTests
{
    private static readonly Lazy<JObject> Reference = new(() => JObject.Parse(File.ReadAllText(
        Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData", "bark_reference.json"))));

    private static JToken Entry(string name) => PrivateState.NotNull(Reference.Value[name], name);

    private static double[] Numbers(JToken token) => token.ToObject<double[]>() ?? [];

    private static TorchTensorSource Weights(string name)
    {
        var state = Assert.IsType<JObject>(Entry(name));
        return TorchTensorSource.From((string key) => state[key]?["values"] is { } values ? Numbers(values) : null);
    }

    private static void AssertClose(double[] expected, IReadOnlyList<double> actual)
    {
        Assert.Equal(expected.Length, actual.Count);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
    }

    private static BarkOptions Options()
    {
        var options = BarkOptions.TinyForTests();
        options.MaxTextLength = 256;
        options.SemanticHistoryLength = 256;
        options.SemanticVocabularySize = 10;
        options.TextEncodingOffset = 12;
        options.SemanticPadTokenId = 10;
        options.TextPadTokenId = 22;
        options.SemanticInferenceTokenId = 23;
        options.Semantic = new BarkStageOptions
        {
            InputVocabularySize = 24, OutputVocabularySize = 12, HiddenSize = 8, NumberOfLayers = 2, NumberOfHeads = 2, BlockSize = 264, IsCausal = true,
        };
        return options;
    }

    [Fact]
    public void SemanticPrompt_AddsTheTextsAndTheHistorysEmbeddings()
    {
        using var model = new BarkModel<double>(Options());
        var stage = Assert.IsType<BarkTransformerStageLayer<double>>(PrivateState.Required(typeof(BarkModel<double>), "_semantic", model));
        stage.LoadTorchWeights(Weights("semantic_weights"));

        var logits = model.FirstSemanticLogits([3, 7, 1], new BarkHistoryPrompt { SemanticTokens = [1, 4, 2, 9, 5] });

        AssertClose(Numbers(Entry("prompt_logits")), logits.ToArray());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATokenAfterThePrompt_FollowsAtPosition257(bool cached)
    {
        var stage = new BarkTransformerStageLayer<double>(Options().Semantic);
        stage.LoadTorchWeights(Weights("semantic_weights"));
        static Tensor<double> Row(IEnumerable<int> ids)
        {
            var values = ids.Select(i => (double)i).ToArray();
            return new Tensor<double>(values, [1, values.Length]);
        }
        var text = Row(new[] { 15, 19, 13 }.Concat(Enumerable.Repeat(22, 253)));
        var history = Row(new[] { 1, 4, 2, 9, 5 }.Concat(Enumerable.Repeat(10, 251)));

        Tensor<double> logits;
        if (cached)
        {
            var prompt = stage.LastTokenLogits(stage.ForwardMergedPrompt(text, history, Row([23]), useCache: true));
            AssertClose(Numbers(Entry("prompt_logits")), prompt.ToArray());
            Assert.Equal(257, stage.CachedTokenCount);
            logits = stage.AppendCachedToken(6);
        }
        else logits = stage.ForwardMergedPrompt(text, history, Row([23, 6]), useCache: false);

        AssertClose(Numbers(Entry("step_logits")), stage.LastTokenLogits(logits).ToArray());
    }

    [Fact]
    public void FineStage_PaddingRowsAreInputsOnly_AndHeadsFollowTheGivenCodebooks()
    {
        var stage = new BarkTransformerStageLayer<double>(new BarkStageOptions
        {
            InputVocabularySize = 12, OutputVocabularySize = 10, HiddenSize = 8, NumberOfLayers = 1, NumberOfHeads = 2, BlockSize = 8,
        }, inputStreams: 4, outputHeads: 2);
        var tables = stage.GetSubLayers().OfType<TiedEmbeddingLayer<double>>().ToArray();
        Assert.All(tables, table => Assert.Equal(12, table.Table.Shape[0]));
        // Head zero predicts codebook two, whose tied projection is now identically zero.
        tables[1].Table.AsWritableSpan().Clear();
        var codes = new int[,] { { 1, 2 }, { 3, 4 }, { 10, 10 }, { 10, 10 } };
        var logits = stage.ForwardCodebooks(codes, 0);
        Assert.Equal(10, logits.Shape[^1]);
        Assert.All(logits.ToArray(), value => Assert.Equal(0.0, value));
        Assert.Contains(stage.ForwardCodebooks(codes, 1).ToArray(), value => Math.Abs(value) > 1e-8);
    }

    [Fact]
    public void FineStage_SharesEachHeadWithAnEmbedding_AndGivesTheOfficialLogits()
    {
        var stage = new BarkTransformerStageLayer<double>(new BarkStageOptions
        {
            InputVocabularySize = 12, OutputVocabularySize = 12, HiddenSize = 8, NumberOfLayers = 2, NumberOfHeads = 2, BlockSize = 8,
        }, inputStreams: 4, outputHeads: 3);
        stage.LoadTorchWeights(Weights("fine_weights"));
        var codes = Entry("fine_codes").ToObject<int[,]>() ?? new int[0, 0];
        var expected = Assert.IsType<JArray>(Entry("fine_logits"));

        for (int head = 0; head < 3; head++)
            AssertClose(Numbers(expected[head]), stage.ForwardCodebooks(codes, head).ToArray());

        // The three heads are the embeddings of codebooks 1 to 3, not weights of their own.
        Assert.Equal(3, stage.GetSubLayers().Count(layer => layer is TiedEmbeddingLayer<double>));
        Assert.DoesNotContain(stage.GetSubLayers(), layer => layer is DenseLayer<double>);
    }
}
