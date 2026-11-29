using System;
using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

// PredictInBatches copies a releasing network's chunks through per-thread buffers it reuses between calls. A result
// must equal the unchunked Predict, must not change when later calls reuse the buffers, and a PredictInBatches nested
// inside a chunk's forward on the same thread must neither see nor overwrite the outer call's buffers.
public sealed class PredictInBatchesBufferReuseTests
{
    private const int Inputs = 6, Hidden = 5, Outputs = 3;

    private static NeuralNetwork<float> Network(ILayer<float> first, int seed)
    {
        var layers = new List<ILayer<float>>
        {
            first,
            new FullyConnectedLayer<float>(Hidden, Outputs, (IActivationFunction<float>?)null),
        };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: Inputs,
            outputSize: Outputs,
            layers: layers)
        {
            RandomSeed = seed,
        };
        return new NeuralNetwork<float>(architecture);
    }

    private static Tensor<float> Input(int rows, int seed)
    {
        var rng = new Random(seed);
        var t = new Tensor<float>(new[] { rows, Inputs });
        for (int i = 0; i < t.Length; i++) t[i] = (float)(rng.NextDouble() * 2 - 1);
        return t;
    }

    private static void AssertSame(Tensor<float> expected, Tensor<float> actual)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5f, $"element {i}: {expected[i]} vs {actual[i]}");
    }

    [Fact]
    public void RepeatedCalls_MatchPredict_AndEarlierResultsStayIntact()
    {
        var net = Network(new FullyConnectedLayer<float>(Inputs, Hidden, new ReLUActivation<float>()), 3);
        net.SetTrainingMode(false);
        var x1 = Input(11, 1);
        var x2 = Input(9, 2);
        var expected1 = net.Predict(x1).Clone();
        var expected2 = net.Predict(x2).Clone();
        Assert.True(net.ReleasesPredictResults);

        var first = net.PredictInBatches(x1, 4);   // chunks 4, 4, 3
        var firstCopy = first.Clone();
        var second = net.PredictInBatches(x2, 4);  // chunks 4, 4, 1: same full buffer, a differently sized tail
        var third = net.PredictInBatches(x1, 4);

        AssertSame(expected1, first);
        AssertSame(expected2, second);
        AssertSame(expected1, third);
        AssertSame(firstCopy, first);
        Assert.NotSame(first, third);
    }

    // A dense layer whose forward runs another network's PredictInBatches on the same thread. It keeps nothing
    // between calls, so the outer network still takes the buffer-reusing path.
    private sealed class NestingLayer : FullyConnectedLayer<float>
    {
        private readonly NeuralNetwork<float> _inner;
        private readonly Tensor<float> _innerInput;
        private readonly int _innerBatch;
        public readonly List<Tensor<float>> InnerResults = new();

        public NestingLayer(NeuralNetwork<float> inner, Tensor<float> innerInput, int innerBatch)
            : base(Inputs, Hidden, new ReLUActivation<float>())
        {
            _inner = inner;
            _innerInput = innerInput;
            _innerBatch = innerBatch;
        }

        protected internal override bool KeepsResultsBetweenCalls => false;

        protected override Tensor<float> ForwardTraced(Tensor<float> input)
        {
            if (!IsTrainingMode) InnerResults.Add(_inner.PredictInBatches(_innerInput, _innerBatch).Clone());
            return base.ForwardTraced(input);
        }
    }

    // 5 rows in batches of 2 gives the inner call buffers of other shapes than the outer call's. 10 rows in batches
    // of 4 gives it the same shapes (4 and 2), so only separate checkouts keep the two calls apart.
    [Theory]
    [InlineData(5, 2)]
    [InlineData(10, 4)]
    public void NestedCallOnTheSameThread_LeavesBothResultsCorrect(int innerRows, int innerBatch)
    {
        var inner = Network(new FullyConnectedLayer<float>(Inputs, Hidden, new ReLUActivation<float>()), 5);
        inner.SetTrainingMode(false);
        var innerInput = Input(innerRows, 7);
        var innerExpected = inner.Predict(innerInput).Clone();

        var nesting = new NestingLayer(inner, innerInput, innerBatch);
        var outer = Network(nesting, 9);
        outer.SetTrainingMode(false);
        var x = Input(10, 8);
        var outerExpected = outer.Predict(x).Clone();
        Assert.True(outer.ReleasesPredictResults);
        nesting.InnerResults.Clear();

        var outerResult = outer.PredictInBatches(x, 4);  // chunks 4, 4, 2, each running the inner call

        AssertSame(outerExpected, outerResult);
        Assert.Equal(3, nesting.InnerResults.Count);
        foreach (var innerResult in nesting.InnerResults)
            AssertSame(innerExpected, innerResult);
    }
}
