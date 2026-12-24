using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.NER.Options;
using AiDotNet.NER.TransformerBased;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NER;

/// <summary>
/// An exported Hugging Face token classifier against its PyTorch scores (tools/reference-data/onnx_ner_reference.py).
/// </summary>
public sealed class ONNXNERPaperTests : IDisposable
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "UnitTests", "NER", "ReferenceData", "onnx_ner_reference.json"))));

    private static readonly string[] Labels = ["O", "B-GENE", "I-GENE", "B-DRUG"];

    private readonly string _folder = Path.Combine(Path.GetTempPath(), "aidn-onnx-ner-" + Guid.NewGuid().ToString("N"));

    public ONNXNERPaperTests()
    {
        TestModuleInitializer.EnsureInitialized();
        Directory.CreateDirectory(_folder);
        File.WriteAllBytes(GraphPath, Convert.FromBase64String((string?)Value("graph") ?? ""));
    }

    private string GraphPath => Path.Combine(_folder, "model.onnx");

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    [Fact]
    public void Scores_MatchPyTorch()
    {
        WriteConfig();
        using var model = new ONNXNER<double>(Architecture(), GraphPath);
        double[] wanted = Value("logits").Select(v => (double)v).ToArray();
        AssertClose(wanted, model.PredictEmissions(Ids()));

        var labels = model.Predict(Ids());
        Assert.Equal(new[] { 2, 6 }, labels.Shape.ToArray());
        for (int token = 0; token < 12; token++)
            Assert.Equal(Best(wanted, token), (int)labels.GetFlat(token));
        Assert.False(model.SupportsTraining);
    }

    [Fact]
    public void OneText_ScoresAsInABatch()
    {
        WriteConfig();
        using var model = new ONNXNER<double>(Architecture(), GraphPath);
        var one = new Tensor<double>(Ids().ToArray().Take(6).ToArray(), new[] { 6 });
        var scores = model.PredictEmissions(one);
        Assert.Equal(new[] { 6, 4 }, scores.Shape.ToArray());
        AssertClose(Value("logits").Take(24).Select(v => (double)v).ToArray(), scores);
    }

    [Fact]
    public void LabelsAndVocabulary_ComeFromTheConfigUnlessSet()
    {
        WriteConfig();
        using var model = new ONNXNER<double>(Architecture(), GraphPath);
        var read = Assert.IsType<TransformerNEROptions>(model.GetOptions());
        Assert.Equal(Labels, read.LabelNames);
        Assert.Equal((4, 15, 10, 0), (read.NumLabels, read.VocabularySize, read.MaxPositionEmbeddings, read.PaddingTokenId));
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 1.0, 15 }, new[] { 2 })));

        string[] own = ["O", "X", "Y", "Z"];
        var set = new TransformerNEROptions { LabelNames = own };
        using var renamed = new ONNXNER<double>(Architecture(), GraphPath, set);
        var used = Assert.IsType<TransformerNEROptions>(renamed.GetOptions());
        Assert.Equal(own, used.LabelNames);
        Assert.Equal(own, new TransformerNEROptions(used).LabelNames);
    }

    [Fact]
    public void WrongNumberOfLabels_IsRefused()
    {
        // Without config.json the labels are CoNLL-2003's nine, and the graph has four.
        using var model = new ONNXNER<double>(Architecture(), GraphPath);
        var error = Assert.Throws<InvalidDataException>(() => model.Predict(Ids()));
        Assert.Contains("NumLabels", error.Message);

        using var set = new ONNXNER<double>(Architecture(), GraphPath, new TransformerNEROptions { NumLabels = 4, LabelNames = Labels, VocabularySize = 15 });
        AssertClose(Value("logits").Select(v => (double)v).ToArray(), set.PredictEmissions(Ids()));
    }

    [Fact]
    public void EveryTagger_RunsAnExportedGraph()
    {
        using var model = new BERTNER<double>(Architecture(), GraphPath, new TransformerNEROptions { NumLabels = 4, LabelNames = Labels, VocabularySize = 15 });
        AssertClose(Value("logits").Select(v => (double)v).ToArray(), model.PredictEmissions(Ids()));
    }

    [Fact]
    public async Task ThroughTheBuilder_PredictsAndClones()
    {
        WriteConfig();
        var model = new ONNXNER<double>(Architecture(), GraphPath);
        double[] labels = model.Predict(Ids()).ToArray();
        using var clone = Assert.IsType<ONNXNER<double>>(model.Clone());
        Assert.Equal(labels, clone.Predict(Ids()).ToArray());

        // A graph is for prediction only, and training says so.
        await Assert.ThrowsAnyAsync<Exception>(() => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(Ids(), new Tensor<double>(labels, new[] { 2, 6 })))
            .BuildAsync());
    }

    private void WriteConfig() => File.WriteAllText(Path.Combine(_folder, "config.json"), Value("config_json").ToString());

    private static NeuralNetworkArchitecture<double> Architecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: 8, outputSize: 4);

    private static Tensor<double> Ids() =>
        new(Value("ids").SelectMany(row => row).Select(v => (double)v).ToArray(), new[] { 2, 6 });

    private static int Best(double[] scores, int token) =>
        Enumerable.Range(0, 4).OrderByDescending(label => scores[(token * 4) + label]).First();

    // Both sides compute in single precision.
    private static void AssertClose(double[] wanted, Tensor<double> actual)
    {
        Assert.Equal(wanted.Length, actual.Length);
        for (int i = 0; i < wanted.Length; i++)
            Assert.True(Math.Abs(wanted[i] - actual.GetFlat(i)) < 1e-5 * Math.Max(1, Math.Abs(wanted[i])), $"score {i}: {wanted[i]} vs {actual.GetFlat(i)}");
    }

    private static JToken Value(string name) => Fixture.Value[name] ?? throw new InvalidDataException($"The fixture has no '{name}'.");
}
