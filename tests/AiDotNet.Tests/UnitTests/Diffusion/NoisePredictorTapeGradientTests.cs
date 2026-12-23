using System;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// <see cref="NoisePredictorBase{T}.ComputeGradientsWithTape"/> takes its gradients through the shared tape helper:
/// they must be the exact gradients of the default MSE objective, also when the caller trains inside an arena and
/// keeps allocating after the call.
/// </summary>
public class NoisePredictorTapeGradientTests
{
    private const int N = 4096;

    private sealed class FixturePredictor : NoisePredictorBase<double>
    {
        public override int InputChannels => 1;
        public override int OutputChannels => 1;
        public override int BaseChannels => 1;
        public override int TimeEmbeddingDim => 1;
        public override bool SupportsCFG => false;
        public override bool SupportsCrossAttention => false;
        public override int ContextDimension => 0;
        public override Tensor<double> PredictNoise(Tensor<double> noisySample, int timestep, Tensor<double>? conditioning = null)
            => noisySample;
    }

    /// <summary>How a predictor of its own hands its loss over: with the tape helper, by reporting it, or not at all.</summary>
    public enum LossSource { Tape, Reported, None }

    private sealed class ScalingPredictor(LossSource source) : NoisePredictorBase<double>
    {
        private Vector<double> _scale = new(new[] { 0.5 });
        public override int InputChannels => 1;
        public override int OutputChannels => 1;
        public override int BaseChannels => 1;
        public override int TimeEmbeddingDim => 1;
        public override bool SupportsCFG => false;
        public override bool SupportsCrossAttention => false;
        public override int ContextDimension => 0;
        public override Vector<double> GetParameters() => _scale.Clone();
        public override void SetParameters(Vector<double> parameters) => _scale = parameters.Clone();
        public override Tensor<double> PredictNoise(Tensor<double> noisySample, int timestep, Tensor<double>? conditioning = null)
            => Engine.TensorMultiplyScalar(noisySample, _scale[0]);

        public override Vector<double> ComputeGradients(
            Tensor<double> input, Tensor<double> target, ILossFunction<double>? lossFunction = null)
        {
            if (source == LossSource.Tape)
            {
                var weight = new Tensor<double>(new[] { 1 }, _scale.Clone());
                return ComputeGradientsWithTape(input, target, new[] { weight },
                    forwardBuilder: x => Engine.TensorMultiply(x, Engine.TensorTile(weight, new[] { x.Length })))[weight].ToVector();
            }

            double loss = 0, gradient = 0;
            for (int i = 0; i < input.Length; i++)
            {
                double error = input[i] * _scale[0] - target[i];
                loss += error * error / input.Length;
                gradient += 2 * error * input[i] / input.Length;
            }

            if (source == LossSource.Reported) ReportTrainingLoss(loss);
            return new Vector<double>(new[] { gradient });
        }
    }

    [Theory]
    [InlineData(LossSource.Tape)]
    [InlineData(LossSource.Reported)]
    [InlineData(LossSource.None)]
    public void Train_ReportsTheStepsLoss(LossSource source)
    {
        var predictor = new ScalingPredictor(source);
        IOwnTrainingSetup<double> setup = predictor;
        Assert.Equal(0.0, setup.GetLastLoss());
        var x = new Tensor<double>(new[] { 3 }, new Vector<double>(new[] { 1.0, 2.0, -1.0 }));
        var target = new Tensor<double>(new[] { 3 }, new Vector<double>(new[] { 0.0, 3.0, 1.0 }));

        predictor.Train(x, target);

        // Errors 0.5, -2 and -1.5 from a scale of 0.5; a loss nobody reported is unknown, not zero.
        Assert.Equal(source == LossSource.None ? double.NaN : 6.5 / 3, setup.GetLastLoss(), 12);
        Assert.NotEqual(0.5, predictor.GetParameters()[0]);
    }

    private static Tensor<double> Wave(double phase)
    {
        var t = new Tensor<double>(new[] { N });
        for (int i = 0; i < N; i++) t[i] = Math.Sin(0.01 * i + phase);
        return t;
    }

    [Fact]
    public void Gradients_AreExact_UnderAnArena()
    {
        var x = Wave(0.0);
        var target = Wave(1.0);
        var w = Wave(2.0);
        var engine = AiDotNetEngine.Current;
        var predictor = new FixturePredictor();

        using var arena = TensorArena.Create();
        var gradients = predictor.ComputeGradientsWithTape(
            x, target, new[] { w }, forwardBuilder: input => engine.TensorMultiply(input, w));

        // Allocations after the tape closed, of the gradient's shape, with values unlike any gradient.
        for (int k = 0; k < 16; k++)
        {
            var filler = engine.TensorAdd(engine.TensorMultiplyScalar(x, 1000.0 + k), w);
            Assert.Equal(N, filler.Length);
        }

        // d/dw mean((x w - t)^2) = 2 / n * (x w - t) * x.
        var gradient = gradients[w];
        for (int i = 0; i < N; i++)
        {
            double expected = 2.0 / N * (x[i] * w[i] - target[i]) * x[i];
            Assert.True(Math.Abs(expected - gradient[i]) <= 1e-15, $"dL/dw[{i}]: {gradient[i]:G17} vs {expected:G17}.");
        }
    }
}