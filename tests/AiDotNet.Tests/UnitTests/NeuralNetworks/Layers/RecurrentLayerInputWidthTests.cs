using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>
/// Recurrent layers must refuse inputs whose last-axis feature width does not match the initialized
/// weight width, naming both the expected width/shape and the actual shape, instead of silently
/// truncating surplus features or zero-padding missing ones.
/// </summary>
public class RecurrentLayerInputWidthTests
{
    private const int Steps = 11;
    private const int Width = 6;
    private const int Hidden = 4;

    public static IEnumerable<object[]> WrongShapes => new[]
    {
        new object[] { new[] { 1, 66 } },
        new object[] { new[] { 20, 66 } },
        new object[] { new[] { 20, Steps, 5 } },
        new object[] { new[] { 20, Steps, 7 } },
        new object[] { new[] { 5 } },
        new object[] { new[] { 7 } },
        new object[] { new[] { 2, 2, Steps, 5 } },
        new object[] { new[] { 2, 2, Steps, 7 } },
    };

    [Theory]
    [MemberData(nameof(WrongShapes))]
    public void GRULayer_RefusesWrongWidth_ForBothReturnSequenceModes(int[] wrongShape)
    {
        foreach (bool returnSequences in new[] { false, true })
        {
            var layer = new GRULayer<double>(Hidden, returnSequences: returnSequences) { RandomSeed = 11 };
            var valid = MakeTensor(1, 2, Steps, Width);
            var expected = layer.Forward(valid).ToArray();
            var weightsBefore = layer.GetParameters().ToArray();

            var ex = Assert.Throws<ArgumentException>(() => layer.Forward(MakeTensor(2, wrongShape)));
            AssertMessageNamesExpectedAndActual(ex.Message, Width, wrongShape);

            Assert.Equal(weightsBefore, layer.GetParameters().ToArray());
            Assert.Equal(expected, layer.Forward(valid).ToArray());
        }
    }

    [Theory]
    [MemberData(nameof(WrongShapes))]
    public void GRULayer_ResolvedFromShape_RefusesWrongWidth(int[] wrongShape)
    {
        var layer = new GRULayer<double>(Hidden, returnSequences: false) { RandomSeed = 13 };
        layer.ResolveFromShape(new[] { 2, Steps, Width });
        var weightsBefore = layer.GetParameters().ToArray();

        var ex = Assert.Throws<ArgumentException>(() => layer.Forward(MakeTensor(3, wrongShape)));
        AssertMessageNamesExpectedAndActual(ex.Message, Width, wrongShape);
        Assert.Equal(weightsBefore, layer.GetParameters().ToArray());
    }

    [Fact]
    public void GRULayer_AcceptsValidShapesAcrossRanks_AfterInitialization()
    {
        var layer = new GRULayer<double>(Hidden, returnSequences: true) { RandomSeed = 17 };
        var batch3d = layer.Forward(MakeTensor(1, 2, Steps, Width));
        Assert.Equal(new[] { 2, Steps, Hidden }, batch3d.Shape.ToArray());

        var seq2d = layer.Forward(MakeTensor(2, Steps, Width));
        Assert.Equal(new[] { 1, Steps, Hidden }, seq2d.Shape.ToArray());

        var step1d = layer.Forward(MakeTensor(3, Width));
        Assert.Equal(new[] { 1, 1, Hidden }, step1d.Shape.ToArray());

        var batch4d = layer.Forward(MakeTensor(4, 2, 3, Steps, Width));
        Assert.Equal(new[] { 2, 3, Steps, Hidden }, batch4d.Shape.ToArray());
    }

    [Theory]
    [MemberData(nameof(WrongShapes))]
    public void LSTMLayer_RefusesWrongWidth_AndPreservesAnswers(int[] wrongShape)
    {
        var layer = new LSTMLayer<double>(Hidden) { RandomSeed = 19 };
        var valid = MakeTensor(1, 2, Steps, Width);
        var expected = layer.Forward(valid).ToArray();
        var weightsBefore = layer.GetParameters().ToArray();

        var ex = Assert.Throws<ArgumentException>(() => layer.Forward(MakeTensor(2, wrongShape)));
        AssertMessageNamesExpectedAndActual(ex.Message, Width, wrongShape);

        Assert.Equal(weightsBefore, layer.GetParameters().ToArray());
        Assert.Equal(expected, layer.Forward(valid).ToArray());
    }

    [Theory]
    [MemberData(nameof(WrongShapes))]
    public void LSTMLayer_FloatEvalPath_RefusesWrongWidth(int[] wrongShape)
    {
        var layer = new LSTMLayer<float>(Hidden) { RandomSeed = 23 };
        layer.SetTrainingMode(false);
        var valid = MakeFloatTensor(1, 2, Steps, Width);
        var expected = layer.Forward(valid).ToArray();

        var ex = Assert.Throws<ArgumentException>(() => layer.Forward(MakeFloatTensor(2, wrongShape)));
        AssertMessageNamesExpectedAndActual(ex.Message, Width, wrongShape);
        Assert.Equal(expected, layer.Forward(valid).ToArray());
    }

    [Theory]
    [MemberData(nameof(WrongShapes))]
    public void RecurrentLayer_RefusesWrongWidth_AndPreservesAnswers(int[] wrongShape)
    {
        var layer = new RecurrentLayer<double>(Hidden) { RandomSeed = 29 };
        var valid = MakeTensor(1, 2, Steps, Width);
        var expected = layer.Forward(valid).ToArray();
        var weightsBefore = layer.GetParameters().ToArray();

        var ex = Assert.Throws<ArgumentException>(() => layer.Forward(MakeTensor(2, wrongShape)));
        AssertMessageNamesExpectedAndActual(ex.Message, Width, wrongShape);

        Assert.Equal(weightsBefore, layer.GetParameters().ToArray());
        Assert.Equal(expected, layer.Forward(valid).ToArray());
    }

    [Theory]
    [InlineData("GRU", true)]
    [InlineData("GRU", false)]
    [InlineData("LSTM", true)]
    [InlineData("LSTM", false)]
    [InlineData("Recurrent", true)]
    [InlineData("Recurrent", false)]
    public void BidirectionalLayer_RefusesWrongWidth_AcrossInnerRecurrentLayers(string innerKind, bool mergeMode)
    {
        LayerBase<double> inner = innerKind switch
        {
            "GRU" => new GRULayer<double>(Hidden, returnSequences: true) { RandomSeed = 31 },
            "LSTM" => new LSTMLayer<double>(Hidden) { RandomSeed = 31 },
            _ => new RecurrentLayer<double>(Hidden) { RandomSeed = 31 },
        };
        var layer = new BidirectionalLayer<double>(
            inner,
            mergeMode: mergeMode,
            activationFunction: (IActivationFunction<double>)new IdentityActivation<double>());

        var valid = MakeTensor(1, 2, Steps, Width);
        var expected = layer.Forward(valid).ToArray();
        var weightsBefore = layer.GetParameters().ToArray();

        foreach (int[] wrongShape in new[]
        {
            new[] { 1, 66 },
            new[] { 20, 66 },
            new[] { 20, Steps, 5 },
            new[] { 20, Steps, 7 },
        })
        {
            var ex = Assert.Throws<ArgumentException>(() => layer.Forward(MakeTensor(2, wrongShape)));
            AssertMessageNamesExpectedAndActual(ex.Message, Width, wrongShape);
        }

        Assert.Equal(weightsBefore, layer.GetParameters().ToArray());
        Assert.Equal(expected, layer.Forward(valid).ToArray());
    }

    [Fact]
    public void GRUNeuralNetwork_RefusesWrongWidthInputs_AfterInitialization()
    {
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputHeight: Steps,
            inputWidth: Width,
            outputSize: 1)
        {
            RandomSeed = 37,
        };
        using var network = new GRUNeuralNetwork<double>(
            arch,
            options: new GRUOptions { HiddenSize = Hidden, NumLayers = 1, DropoutRate = 0.0, Seed = 37 });
        network.SetTrainingMode(false);

        var valid = MakeTensor(1, 2, Steps, Width);
        var expected = network.Predict(valid).ToArray();

        foreach (int[] wrongShape in new[]
        {
            new[] { 1, 66 },
            new[] { 20, 66 },
            new[] { 20, Steps, 5 },
            new[] { 20, Steps, 7 },
        })
        {
            var ex = Assert.Throws<ArgumentException>(() => network.Predict(MakeTensor(2, wrongShape)));
            AssertMessageNamesExpectedAndActual(ex.Message, Width, wrongShape);
        }

        Assert.Equal(expected, network.Predict(valid).ToArray());
    }

    private static void AssertMessageNamesExpectedAndActual(string message, int expectedWidth, int[] actualShape)
    {
        Assert.Contains($"[..., {expectedWidth}]", message, StringComparison.Ordinal);
        Assert.Contains($"[{string.Join(", ", actualShape)}]", message, StringComparison.Ordinal);
    }

    private static Tensor<double> MakeTensor(int seed, params int[] shape)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        int length = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[length];
        for (int i = 0; i < length; i++) values[i] = (rng.NextDouble() * 2.0) - 1.0;
        return new Tensor<double>(shape, new Vector<double>(values));
    }

    private static Tensor<float> MakeFloatTensor(int seed, params int[] shape)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        int length = shape.Aggregate(1, (a, b) => a * b);
        var values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)((rng.NextDouble() * 2.0) - 1.0);
        return new Tensor<float>(shape, new Vector<float>(values));
    }
}
