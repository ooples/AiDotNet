using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Tabular;

/// <summary>
/// The feature-token tabular networks predict one output vector per row (issue #3022): FT-Transformer and SAINT read
/// their [CLS] token (Gorishniy et al. 2021; Somepalli et al. 2021), AutoInt concatenates the field outputs (Song et
/// al. 2019) and Mambular / TabDPT pool the token sequence, so a regression network over 6 features returns
/// [batch, 1], not [batch, 6, 1].
/// </summary>
public class TabularTokenReadoutTests
{
    private static NeuralNetworkArchitecture<double> Arch() => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
        inputSize: 6, outputSize: 1);

    private static Tensor<double> Rows()
    {
        var x = new Tensor<double>(new[] { 8, 6 });
        var rng = new Random(3);
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() * 2 - 1;
        return x;
    }

    [Fact]
    public void FTTransformer_ReturnsOneOutputPerRow() => Assert.Equal(new[] { 8, 1 }, new FTTransformerNetwork<double>(Arch()).Predict(Rows()).Shape.ToArray());

    [Fact]
    public void AutoInt_ReturnsOneOutputPerRow() => Assert.Equal(new[] { 8, 1 }, new AutoIntNetwork<double>(Arch()).Predict(Rows()).Shape.ToArray());

    [Fact]
    public void SAINT_ReturnsOneOutputPerRow() => Assert.Equal(new[] { 8, 1 }, new SAINTNetwork<double>(Arch()).Predict(Rows()).Shape.ToArray());

    [Fact]
    public void Mambular_ReturnsOneOutputPerRow() => Assert.Equal(new[] { 8, 1 }, new MambularNetwork<double>(Arch()).Predict(Rows()).Shape.ToArray());

    [Fact]
    public void TabDPT_ReturnsOneOutputPerRow() => Assert.Equal(new[] { 8, 1 }, new TabDPTNetwork<double>(Arch()).Predict(Rows()).Shape.ToArray());

    private static MambularOptions<double> SmallMambular() => new()
    {
        EmbeddingDimension = 8, StateDimension = 4, NumLayers = 2, MLPHiddenDimensions = [5], DropoutRate = 0.0,
    };

    private static MambularNetwork<double> Mambular(Action<MambularOptions<double>>? change = null)
    {
        var options = SmallMambular();
        change?.Invoke(options);
        return new MambularNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 6, outputSize: 1) { RandomSeed = 3 }, options);
    }

    [Theory]
    [InlineData("ExpansionFactor")]
    [InlineData("ConvKernelSize")]
    [InlineData("MLPHiddenDimensions")]
    [InlineData("InitScale")]
    [InlineData("UseBidirectional")]
    [InlineData("HiddenActivation")]
    [InlineData("CategoricalCardinalities")]
    public void Mambular_BuildsWhatItsOptionsSay(string option)
    {
        // Whole numbers below 3 are also valid categories.
        var rows = new Tensor<double>(new[] { 4, 6 });
        for (int i = 0; i < rows.Length; i++) rows[i] = i * 7 % 3;
        using var plain = Mambular();
        using var changed = Mambular(options =>
        {
            switch (option)
            {
                case "ExpansionFactor": options.ExpansionFactor = 3; break;
                case "ConvKernelSize": options.ConvKernelSize = 2; break;
                case "MLPHiddenDimensions": options.MLPHiddenDimensions = [7, 3]; break;
                case "InitScale": options.InitScale = 0.5; break;
                case "UseBidirectional": options.UseBidirectional = false; break;
                case "HiddenActivation": options.HiddenActivation = new AiDotNet.ActivationFunctions.TanhActivation<double>(); break;
                case "CategoricalCardinalities": options.CategoricalCardinalities = [3, 3]; break;
                default: throw new ArgumentOutOfRangeException(nameof(option));
            }
        });

        var before = plain.Predict(rows).ToArray();
        Assert.Equal(before, Mambular().Predict(rows).ToArray());
        Assert.NotEqual(before, changed.Predict(rows).ToArray());
    }

    [Fact]
    public void Mambular_DropsUnitsAtTheConfiguredRate()
    {
        using var network = Mambular(options => options.DropoutRate = 0.3);
        var dropout = Assert.Single(network.Layers.OfType<AiDotNet.NeuralNetworks.Layers.DropoutLayer<double>>());

        // Inverted dropout at 0.3: in training every unit is 0 or 1 / 0.7, and about 30% are 0; in evaluation the input
        // passes unchanged. The layer's default rate of 0.5 would give 0 or 2, about half of them 0.
        const int Units = 20000;
        var ones = new Tensor<double>(new[] { 1, Units });
        for (int i = 0; i < Units; i++) ones[i] = 1.0;
        dropout.SetTrainingMode(true);
        double[] trained = dropout.Forward(ones).ToArray();
        Assert.All(trained, v => Assert.True(v == 0.0 || Math.Abs(v - (1.0 / 0.7)) < 1e-12, $"{v} is neither 0 nor 1/0.7"));
        double dropped = trained.Count(v => v == 0.0) / (double)Units;
        Assert.InRange(dropped, 0.28, 0.32);
        dropout.SetTrainingMode(false);
        Assert.Equal(ones.ToArray(), dropout.Forward(ones).ToArray());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Mambular_Reopened_PredictsTheSame(bool bidirectional)
    {
        void Change(MambularOptions<double> options)
        {
            options.UseBidirectional = bidirectional;
            options.ExpansionFactor = 3;
            options.ConvKernelSize = 2;
        }

        using var network = Mambular(Change);
        network.Predict(Rows());
        // Move the weights away from those a fresh network of the same seed starts with, so that reopening has to
        // restore them: a fresh network would otherwise already predict the same.
        var parameters = network.GetParameters();
        for (int i = 0; i < parameters.Length; i++) parameters[i] += 0.01 * ((i % 7) - 3);
        network.SetParameters(parameters);
        var expected = network.Predict(Rows()).ToArray();

        using var reopened = Mambular(Change);
        Assert.NotEqual(expected, reopened.Predict(Rows()).ToArray());
        reopened.Deserialize(network.Serialize());
        Assert.Equal(expected, reopened.Predict(Rows()).ToArray());

        var copy = network.DeepCopy();
        Assert.NotSame(network, copy);
        Assert.Equal(expected, copy.Predict(Rows()).ToArray());
    }
}
