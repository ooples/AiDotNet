using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Risk;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.TabularReference;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// NeuralVaR, NeuralCVaR and NeuralStressTest against float64 PyTorch (tools/reference-data/risk_models_reference.py), and
/// the finance TabTransformer against the fixture of TabTransformerNetwork (tab_transformer_reference.py).
/// </summary>
/// <remarks>
/// NeuralVaR's network and value-at-risk loss are those of the code of Barrera et al. (2026); its shortfall output and the
/// other two models have no published code, so for those the fixture checks the arithmetic of the described model.
/// </remarks>
public sealed class RiskModelsReferenceTests
{
    private const double Tolerance = 1e-9;

    private static readonly Lazy<JsonElement> Fixture =
        Load(Path.Combine("..", "..", "UnitTests", "Finance", "ReferenceData", "risk_models_reference.json"));

    private static readonly Lazy<JsonElement> TabFixture = Load("tab_transformer_reference.json");

    private static int Features => Fixture.Value.GetProperty("features").GetInt32();
    private static int Rows => Fixture.Value.GetProperty("rows").GetInt32();
    private static double Level => Fixture.Value.GetProperty("level").GetDouble();

    private static NeuralNetworkArchitecture<double> Architecture(int inputs, int outputs,
        NeuralNetworkTaskType task = NeuralNetworkTaskType.Regression)
        => new(InputType.OneDimensional, task, inputSize: inputs, outputSize: outputs);

    // The model's own MaxGradNorm decides the clipping.
    private static AdamOptimizer<double, Tensor<double>, Tensor<double>> Adam() => new(null,
        new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = Fixture.Value.GetProperty("rate").GetDouble(),
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
        });

    private static RiskModelBase<double> Build(string name) => name switch
    {
        "neural_var" or "neural_var_clipped" => new NeuralVaR<double>(Architecture(Features, 1),
            new NeuralVaROptions<double> { NumFeatures = Features, ConfidenceLevel = Level, MaxGradNorm = Clip(name) }, Adam()),
        "neural_cvar" => new NeuralCVaR<double>(Architecture(Features, 1),
            new NeuralCVaROptions<double> { NumFeatures = Features, ConfidenceLevel = Level, HiddenDimension = 6, MaxGradNorm = Clip(name) }, Adam()),
        "neural_stress" => new NeuralStressTest<double>(Architecture(Features, 5),
            new NeuralStressTestOptions<double> { NumFeatures = Features, HiddenDimension = 6, NumScenarios = 5, DropoutRate = 0, MaxGradNorm = Clip(name) }, Adam()),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown case."),
    };

    private static double Clip(string name) => Fixture.Value.GetProperty(name).GetProperty("clip").GetDouble();

    private static Tensor<double> Input(JsonElement reference)
        => new(new[] { Rows, Features }, new Vector<double>(Values(reference.GetProperty("input"))));

    private static Tensor<double> Target(JsonElement reference)
    {
        double[] target = Values(reference.GetProperty("target"));
        return new Tensor<double>(new[] { Rows, target.Length / Rows }, new Vector<double>(target));
    }

    // Predict returns the value at risk of NeuralVaR and the expected shortfall of NeuralCVaR.
    private static double[] Predicted(string name, JsonElement output)
    {
        double[] all = Values(output);
        return name == "neural_stress" ? all : all.Where((_, i) => i % 2 == (name == "neural_cvar" ? 1 : 0)).ToArray();
    }

    [Theory]
    [InlineData("neural_var")]
    [InlineData("neural_var_clipped")]
    [InlineData("neural_cvar")]
    [InlineData("neural_stress")]
    public void OutputsLossesAndUpdates_MatchPyTorch(string name)
    {
        var reference = Fixture.Value.GetProperty(name);
        using var model = Build(name);
        var input = Input(reference);
        var target = Target(reference);
        model.Predict(input); // sizes the layers
        SetTrainedWeights(model, Values(reference.GetProperty("parameters"))); // also checks their number
        AssertClose(Predicted(name, reference.GetProperty("output")), model.Predict(input).ToArray(), Tolerance, "output");

        foreach (double loss in Values(reference.GetProperty("losses")))
        {
            model.Train(input, target);
            Assert.Equal(loss, model.GetLastLoss(), 8);
        }

        AssertClose(Values(reference.GetProperty("after")), TrainedWeights(model), Tolerance, "weights after three steps");
        double[] after = model.Predict(input).ToArray();
        AssertClose(Predicted(name, reference.GetProperty("output_after")), after, 1e-8, "output after three steps");

        using var loaded = Build(name);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(after, loaded.Predict(input).ToArray());
        using var copy = (RiskModelBase<double>)model.Clone();
        Assert.Equal(after, copy.Predict(input).ToArray());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void TabTransformer_ReproducesTheNetworksReference(int index)
    {
        var fixture = TabFixture.Value;
        var reference = fixture.GetProperty("cases")[index];
        int rows = fixture.GetProperty("rows").GetInt32();
        int columns = reference.GetProperty("columns").GetInt32(), outputs = reference.GetProperty("outputs").GetInt32();
        var task = reference.GetProperty("task").GetString() switch
        {
            "multiclass" => NeuralNetworkTaskType.MultiClassClassification,
            "multilabel" => NeuralNetworkTaskType.MultiLabelClassification,
            "binary" => NeuralNetworkTaskType.BinaryClassification,
            var other => throw new InvalidDataException(other),
        };
        using var model = new TabTransformer<double>(Architecture(columns, outputs, task), new TabTransformerOptions<double>
        {
            NumFeatures = columns,
            HiddenDimension = fixture.GetProperty("width").GetInt32(),
            NumHeads = fixture.GetProperty("heads").GetInt32(),
            NumLayers = reference.GetProperty("blocks").GetInt32(),
            LearningRate = fixture.GetProperty("rate").GetDouble(),
            WeightDecay = 0,
            MaxGradNorm = 0,
        });
        var x = new Tensor<double>(new[] { rows, columns }, new Vector<double>(Values(reference.GetProperty("x"))));
        var target = new Tensor<double>(new[] { rows, outputs }, new Vector<double>(Values(reference.GetProperty("target"))));
        model.Predict(x);
        SetTrainedWeights(model, Values(reference.GetProperty("weights")));

        AssertClose(Values(reference.GetProperty("output")), model.Predict(x).ToArray(), 1e-10, "output");
        foreach (double loss in Values(reference.GetProperty("losses")))
        {
            model.Train(x, target);
            Assert.Equal(loss, model.GetLastLoss(), 8);
        }

        AssertClose(Values(reference.GetProperty("after")), TrainedWeights(model), 1e-7, "weights after three steps");
    }

    // The options' loss was read by NeuralVaR alone.
    [Theory]
    [InlineData("cvar")]
    [InlineData("stress")]
    [InlineData("tab")]
    public void TheLossInTheOptions_IsTrainedOn(string kind)
    {
        double FirstLoss(ILossFunction<double>? loss)
        {
            var architecture = Architecture(Features, 1);
            architecture.RandomSeed = 3;
            using RiskModelBase<double> model = kind switch
            {
                "cvar" => new NeuralCVaR<double>(architecture, new NeuralCVaROptions<double> { NumFeatures = Features, LossFunction = loss }),
                "stress" => new NeuralStressTest<double>(architecture,
                    new NeuralStressTestOptions<double> { NumFeatures = Features, NumScenarios = 1, DropoutRate = 0, LossFunction = loss }),
                _ => new TabTransformer<double>(architecture,
                    new TabTransformerOptions<double> { NumFeatures = Features, DropoutRate = 0, LossFunction = loss }),
            };
            var reference = Fixture.Value.GetProperty("neural_cvar");
            model.Train(Input(reference), Target(reference));
            return model.GetLastLoss();
        }

        Assert.NotEqual(FirstLoss(null), FirstLoss(new MeanAbsoluteErrorLoss<double>()), 6);
    }

    [Fact]
    public void TabTransformerDefaults_AreThePapers()
    {
        var options = new TabTransformerOptions<double>();
        Assert.Equal((32, 32, 6, 8), (options.EmbeddingDimension, options.HiddenDimension, options.NumLayers, options.NumHeads));
    }

    // The width and the outputs come from the file: a model saved with the earlier default width of 128 opens in a new one.
    [Fact]
    public void TabTransformer_TakesItsSizesFromTheFile()
    {
        var input = new Tensor<double>(new[] { 2, 4 }, new Vector<double>(new[] { 0.1, -0.4, 0.7, 0.2, -0.3, 0.5, 0.9, -0.8 }));
        using var saved = new TabTransformer<double>(Architecture(4, 2),
            new TabTransformerOptions<double> { NumFeatures = 4, HiddenDimension = 128 });
        double[] expected = saved.Predict(input).ToArray();
        using var loaded = new TabTransformer<double>(Architecture(4, 1), new TabTransformerOptions<double> { NumFeatures = 4 });
        loaded.Deserialize(saved.Serialize());
        double[] actual = loaded.Predict(input).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }
}
