using System;
using System.Collections.Generic;
using System.IO;
using AiDotNet.Enums;
using AiDotNet.NER;
using AiDotNet.NER.Options;
using AiDotNet.NER.SequenceLabeling;
using AiDotNet.NER.SpanBased;
using AiDotNet.NER.TransformerBased;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NER;

/// <summary>
/// The ModelPath option of the NER models: an options object that names an ONNX graph runs it, without the path argument.
/// </summary>
public sealed class NEROnnxModelPathTests : IDisposable
{
    // scores = embeddings x [[1,0,0],[0,1,0],[0,0,1],[0,0,2]]: opset 17, one MatMul, made with onnx.helper.
    private const string Graph = "CAg6pQEKHwoKZW1iZWRkaW5ncwoBdxIGc2NvcmVzIgZNYXRNdWwSAWcqOwgECAMQAUIBd0owAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAABAWiIKCmVtYmVkZGluZ3MSFAoSCAESDgoIEgZsZW5ndGgKAggEYh4KBnNjb3JlcxIUChIIARIOCggSBmxlbmd0aAoCCANCBAoAEBE=";

    private static readonly string[] Labels = ["O", "B-PER", "I-PER"];

    private readonly string _path = Path.Combine(Path.GetTempPath(), "aidn-ner-path-" + Guid.NewGuid().ToString("N") + ".onnx");

    public NEROnnxModelPathTests()
    {
        TestModuleInitializer.EnsureInitialized();
        File.WriteAllBytes(_path, Convert.FromBase64String(Graph));
    }

    public static IEnumerable<object[]> Models => [["BiLSTMCRF"], ["CNNBiLSTMCRF"], ["LSTMCRF"], ["Span"]];

    public void Dispose() => File.Delete(_path);

    [Theory]
    [MemberData(nameof(Models))]
    public void Path_RunsTheGraph(string name)
    {
        using var model = Create(name, _path);
        Assert.False(model.SupportsTraining);
        AssertRunsTheGraph(model);
        using var clone = Assert.IsAssignableFrom<NERNeuralNetworkBase<double>>(model.Clone());
        AssertRunsTheGraph(clone);
        Assert.Throws<NotSupportedException>(() => model.Train(Embeddings(), new Tensor<double>(new[] { 1.0, 2, 0 }, new[] { 3 })));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void MissingFile_NamesTheOption(string name)
    {
        var error = Assert.Throws<FileNotFoundException>(() => Create(name, _path + ".missing"));
        Assert.Contains("Options.ModelPath", error.Message);
        Assert.Contains(".missing", error.Message);
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void NoPath_BuildsANetworkThatTrains(string name)
    {
        using var model = Create(name, null);
        Assert.True(model.SupportsTraining);
    }

    [Fact]
    public void PathArgument_LeavesTheCallersOptionsAlone()
    {
        var options = new LSTMCRFOptions { EmbeddingDimension = 4, HiddenDimension = 4, NumLabels = 3, LabelNames = Labels };
        using var model = new LSTMCRF<double>(Architecture(), _path, options);
        AssertRunsTheGraph(model);
        Assert.Null(options.ModelPath);
    }

    [Fact]
    public void PathWithAnOptimizer_IsRefused()
    {
        var options = new LSTMCRFOptions { ModelPath = _path, EmbeddingDimension = 4, NumLabels = 3, LabelNames = Labels };
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null);
        Assert.Throws<ArgumentException>(() => new LSTMCRF<double>(Architecture(), options, optimizer));
    }

    [Fact]
    public void TransformerTagger_TakesOneOfTheTwoPaths()
    {
        var both = new TransformerNEROptions { ModelPath = _path, PretrainedModelPath = Path.GetTempPath() };
        Assert.Throws<ArgumentException>(() => new BERTNER<double>(Architecture(), both));
    }

    private static NERNeuralNetworkBase<double> Create(string name, string? path) => name switch
    {
        "BiLSTMCRF" => new BiLSTMCRF<double>(Architecture(), new BiLSTMCRFOptions
            { ModelPath = path, EmbeddingDimension = 4, HiddenDimension = 4, NumLabels = 3, LabelNames = Labels }),
        "CNNBiLSTMCRF" => new CNNBiLSTMCRF<double>(Architecture(), new CNNBiLSTMCRFOptions
            { ModelPath = path, EmbeddingDimension = 4, HiddenDimension = 4, NumLabels = 3, LabelNames = Labels }),
        "LSTMCRF" => new LSTMCRF<double>(Architecture(), new LSTMCRFOptions
            { ModelPath = path, EmbeddingDimension = 4, HiddenDimension = 4, NumLabels = 3, LabelNames = Labels }),
        "Span" => new BiaffineNER<double>(Architecture(), new SpanBasedNEROptions
            { ModelPath = path, HiddenDimension = 4, NumAttentionHeads = 2, NumLabels = 3, LabelNames = Labels }),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static void AssertRunsTheGraph(NERNeuralNetworkBase<double> model) =>
        Assert.Equal(new[] { 1.0, 0, 2 }, model.Predict(Embeddings()).ToArray());

    private static NeuralNetworkArchitecture<double> Architecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: 4, outputSize: 3);

    private static Tensor<double> Embeddings() =>
        new(new[] { 0.1, 0.9, 0, 0, 0.7, 0.2, 0, 0.1, 0.8, 0, 0, 0.5 }, new[] { 3, 4 });
}
