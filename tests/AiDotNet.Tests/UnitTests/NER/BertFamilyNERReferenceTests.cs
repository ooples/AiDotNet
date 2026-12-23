using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NER.Options;
using AiDotNet.NER.TransformerBased;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NER;

/// <summary>
/// The BERT-like taggers against Hugging Face's token classifiers (tools/reference-data/bert_ner_reference.py).
/// </summary>
public sealed class BertFamilyNERReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "UnitTests", "NER", "ReferenceData", "bert_ner_reference.json"))));

    public BertFamilyNERReferenceTests() => TestModuleInitializer.EnsureInitialized();

    [Theory]
    [InlineData("bert")]
    [InlineData("roberta")]
    [InlineData("distilbert")]
    [InlineData("electra")]
    [InlineData("deberta")]
    public void LogitsAndOneTrainingStep_MatchTheOfficialCode(string family)
    {
        var expected = Case(family);
        double rate = (double)Value(Fixture.Value, "rate");
        using var model = Build(family, new GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = rate,
                EnableGradientClipping = false,
                UseAdaptiveLearningRate = false,
            }));
        Load(model, family, expected);
        var ids = Matrix(expected, "ids");
        var labels = Matrix(expected, "labels");
        bool[] real = ids.ToArray().Select(id => (int)id != (int)Value(expected, "padding")).ToArray();

        AssertLogits(Doubles(expected, "logits"), model.PredictEmissions(ids), real);
        model.Train(ids, labels);
        Assert.Equal((double)Value(expected, "loss"), model.GetLastLoss(), 5);
        AssertLogits(Doubles(expected, "logits_after_step"), model.PredictEmissions(ids), real);
    }

    [Theory]
    [InlineData("bert")]
    [InlineData("roberta")]
    [InlineData("deberta")]
    public void PaddingChangesNothing(string family)
    {
        using var model = Build(family, null);
        Load(model, family, Case(family));
        double pad = (double)Value(Case(family), "padding");
        var alone = model.PredictEmissions(new Tensor<double>(new[] { 2.0, 8, 11 }, new[] { 1, 3 }));
        var padded = model.PredictEmissions(new Tensor<double>(new[] { 2.0, 8, 11, pad, pad }, new[] { 1, 5 }));
        for (int i = 0; i < alone.Length; i++) Assert.Equal(alone.GetFlat(i), padded.GetFlat(i), 8);
    }

    [Fact]
    public void EachTagger_IsItsPublishedConfiguration()
    {
        // From each checkpoint's config.json: vocabulary, positions, width, layers, padding id.
        var published = new Dictionary<Type, (int Vocabulary, int Positions, int Hidden, int Layers, int Padding)>
        {
            [typeof(BERTNER<float>)] = (28996, 512, 768, 12, 0),
            [typeof(BioBERTNER<float>)] = (28996, 512, 768, 12, 0),
            [typeof(ClinicalBERTNER<float>)] = (28996, 512, 768, 12, 0),
            [typeof(SpanBERTNER<float>)] = (28996, 512, 768, 12, 0),
            [typeof(FinBERTNER<float>)] = (30873, 512, 768, 12, 0),
            [typeof(LegalBERTNER<float>)] = (30522, 512, 768, 12, 0),
            [typeof(PubMedBERTNER<float>)] = (30522, 512, 768, 12, 0),
            [typeof(SciBERTNER<float>)] = (31116, 512, 768, 12, 0),
            [typeof(SECBertNER<float>)] = (30000, 512, 768, 12, 0),
            [typeof(ELECTRANER<float>)] = (30522, 512, 768, 12, 0),
            [typeof(DistilBERTNER<float>)] = (28996, 512, 768, 6, 0),
            [typeof(TinyBERTNER<float>)] = (30522, 512, 312, 4, 0),
            [typeof(DeBERTaNER<float>)] = (50265, 512, 768, 12, 0),
            [typeof(RoBERTaNER<float>)] = (50265, 514, 768, 12, 1),
            [typeof(XLMRoBERTaNER<float>)] = (250002, 514, 768, 12, 1),
        };
        foreach (var (type, sizes) in published)
        {
            // The model is built small; what it reports for sizes left unset is the published value.
            var built = new TransformerNEROptions { HiddenDimension = 12, NumTransformerLayers = 1, IntermediateDimension = 8, VocabularySize = 20 };
            using var model = Assert.IsAssignableFrom<TransformerNERBase<float>>(Activator.CreateInstance(type, Architecture<float>(), built, null));
            Assert.Equal(sizes.Positions, built.MaxPositionEmbeddings);
            Assert.Equal(sizes.Padding, built.PaddingTokenId);
            var unset = new TransformerNEROptions();
            unset.UsePublished(PublishedOf(type));
            Assert.Equal((sizes.Vocabulary, sizes.Hidden, sizes.Layers), (unset.VocabularySize, unset.HiddenDimension, unset.NumTransformerLayers));
        }
    }

    [Fact]
    public void FreshWeights_StartLikeTheOfficialCode()
    {
        var model = new BERTNER<double>(Architecture<double>(), new TransformerNEROptions
        {
            VocabularySize = 500,
            HiddenDimension = 64,
            NumAttentionHeads = 4,
            NumTransformerLayers = 1,
            IntermediateDimension = 128,
        });
        var table = model.GetParameters().ToArray().Take(500 * 64).ToArray();
        Assert.All(table.Take(64), value => Assert.Equal(0.0, value));
        double[] drawn = table.Skip(64).ToArray();
        Assert.InRange(drawn.Average(), -5e-4, 5e-4);
        Assert.InRange(Math.Sqrt(drawn.Average(v => v * v)), 0.0195, 0.0205);
    }

    [Theory(Timeout = 300000)]
    [InlineData("bert")]
    [InlineData("deberta")]
    public async Task ThroughTheBuilder_LearnsSavesLoadsAndClones(string family)
    {
        await Task.Yield();
        // Ids 5 to 7 are names: the first of a run is B-X, the rest are I-X.
        const int sentences = 64, length = 6;
        var random = new Random(7);
        double[] ids = new double[sentences * length], labels = new double[sentences * length];
        for (int i = 0; i < ids.Length; i++)
        {
            ids[i] = random.Next(2, 13);
            bool name = ids[i] is >= 5 and <= 7, follows = i % length > 0 && ids[i - 1] is >= 5 and <= 7;
            labels[i] = !name ? 0 : follows ? 2 : 1;
        }
        var x = new Tensor<double>(ids, new[] { sentences, length });
        var y = new Tensor<double>(labels, new[] { sentences, length });
        var model = Build(family, null);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01, MaxIterations = 60, Seed = 5 }))
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(x, y))
            .BuildAsync();

        double[] predicted = result.Predict(x).ToArray();
        Assert.Equal(ids.Length, predicted.Length);
        Assert.InRange(predicted.Where((label, i) => label == labels[i]).Count() / (double)ids.Length, 0.9, 1.0);

        using var clone = Assert.IsAssignableFrom<TransformerNERBase<double>>(model.Clone());
        double[] emissions = model.PredictEmissions(x).ToArray();
        Assert.Equal(emissions, clone.PredictEmissions(x).ToArray());
        using var loaded = Build(family, null);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(emissions, loaded.PredictEmissions(x).ToArray());
    }

    [Fact]
    public void WrongInput_IsRefused()
    {
        using var model = Build("bert", null);
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 1, 4, 8 })));
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 1, 8 })));
        Assert.Throws<ArgumentException>(() => model.Train(new Tensor<double>(new[] { 4 }), new Tensor<double>(new[] { 3 })));
    }

    private static PublishedEncoder PublishedOf(Type type) => type.Name switch
    {
        "BERTNER`1" => PublishedEncoder.Bert,
        "BioBERTNER`1" => PublishedEncoder.BioBert,
        "ClinicalBERTNER`1" => PublishedEncoder.ClinicalBert,
        "SpanBERTNER`1" => PublishedEncoder.SpanBert,
        "FinBERTNER`1" => PublishedEncoder.FinBert,
        "LegalBERTNER`1" => PublishedEncoder.LegalBert,
        "PubMedBERTNER`1" => PublishedEncoder.PubMedBert,
        "SciBERTNER`1" => PublishedEncoder.SciBert,
        "SECBertNER`1" => PublishedEncoder.SecBert,
        "ELECTRANER`1" => PublishedEncoder.Electra,
        "DistilBERTNER`1" => PublishedEncoder.DistilBert,
        "TinyBERTNER`1" => PublishedEncoder.TinyBert,
        "DeBERTaNER`1" => PublishedEncoder.Deberta,
        "RoBERTaNER`1" => PublishedEncoder.Roberta,
        _ => PublishedEncoder.XlmRoberta,
    };

    private static NeuralNetworkArchitecture<T> Architecture<T>() => new(inputType: InputType.OneDimensional,
        taskType: NeuralNetworkTaskType.SequenceToSequence, inputSize: 7, outputSize: 9);

    private static TransformerNERBase<double> Build(string family, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer)
    {
        var options = new TransformerNEROptions
        {
            VocabularySize = 13,
            HiddenDimension = 8,
            NumAttentionHeads = 2,
            NumTransformerLayers = 2,
            IntermediateDimension = 12,
            MaxPositionEmbeddings = family == "deberta" ? 5 : 9,
            MaxSequenceLength = 7,
            MaxGradNorm = 0,
            DropoutRate = 0.0,
            NumLabels = 3,
            LabelNames = new[] { "O", "B-X", "I-X" },
        };
        if (family == "electra") options.EmbeddingDimension = 6;
        var architecture = Architecture<double>();
        return family switch
        {
            "bert" => new BERTNER<double>(architecture, options, optimizer),
            "roberta" => new RoBERTaNER<double>(architecture, options, optimizer),
            "distilbert" => new DistilBERTNER<double>(architecture, options, optimizer),
            "electra" => new ELECTRANER<double>(architecture, options, optimizer),
            _ => new DeBERTaNER<double>(architecture, options, optimizer),
        };
    }

    private static void Load(TransformerNERBase<double> model, string family, JToken expected)
    {
        var state = Assert.IsType<JObject>(expected["state"]);
        double[] Read(string name) => Doubles(Value(state, name), "values");
        string prefix = family + ".";
        var encoder = Assert.IsType<BertTextEncoderLayer<double>>(model.Layers[0]);
        encoder.LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From((name, _) => Read(prefix + name)),
            family == "distilbert" ? BertCheckpointNames.DistilBert : BertCheckpointNames.Bert);
        var classifier = Assert.Single(model.Layers.OfType<DenseLayer<double>>());
        TorchParameters.Linear(AiDotNetEngine.Current, classifier, 8, 3, Read("classifier.weight"), Read("classifier.bias"));
    }

    // Hidden positions are compared nowhere: their scores are not part of any result.
    private static void AssertLogits(double[] expected, Tensor<double> actual, bool[] real)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            if (real[i / 3]) Assert.Equal(expected[i], actual.GetFlat(i), 5);
    }

    private static JToken Case(string family) => Value(Value(Fixture.Value, "models"), family);

    private static JToken Value(JToken token, string name) =>
        token[name] ?? throw new InvalidDataException($"The fixture has no '{name}'.");

    private static double[] Doubles(JToken token, string name) => Value(token, name).Values<double>().ToArray();

    private static Tensor<double> Matrix(JToken token, string name)
    {
        var rows = Value(token, name).Select(row => row.Values<double>().ToArray()).ToArray();
        return new Tensor<double>(rows.SelectMany(row => row).ToArray(), new[] { rows.Length, rows[0].Length });
    }
}
