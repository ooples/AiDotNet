using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.PointCloud;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision.PointCloud;

public class PointTransformerV3ProjectionTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ProjectionMatchesPointceptBatchStatisticsAndDerivatives(bool compose)
    {
        // Pointcept PT-v3m1 uses Linear followed by BatchNorm1d(eps=1e-3, momentum=0.01).
        var context = new PtContext<double>(RandomHelper.CreateSeededRandom(11), truncatedNormalInit: false);
        var projection = new PtLinear<double>(context, 2, 2);
        var norm = new PtBatchNorm<double>(context, 2, "projection");
        var input = new Tensor<double>(new[] { 5, 2 });
        var upstream = new Tensor<double>(input.Shape.ToArray());
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = Math.Cos(0.17 * i) + 0.1 * i;
            upstream[i] = Math.Sin(0.41 * i);
        }

        var bias = Assert.IsType<Tensor<double>>(projection.Bias);
        var weight = projection.Weight;
        var engine = context.Engine;
        var shift = new Tensor<double>(new[] { 2 });
        shift[0] = compose ? 0.25 : 0;
        shift[1] = compose ? -0.52 : 0;
        using var tape = new GradientTape<double>();
        var output = norm.Project(projection, input, training: true, inputShift: compose ? shift : null);
        var loss = engine.ReduceSum(engine.TensorMultiply(output, upstream), new[] { 0, 1 }, false);
        var gradients = tape.ComputeGradients(loss, sources: compose ? new[] { weight, bias, shift } : new[] { weight, bias });
        var rows = Enumerable.Range(0, 5).ToArray();
        var runningMean = context.Buffers.Single(b => b.Name == "projection.running_mean").Tensor;
        var runningVariance = context.Buffers.Single(b => b.Name == "projection.running_var").Tensor;
        for (int c = 0; c < 2; c++)
        {
            var projected = rows.Select(r => (input[r, 0] + shift[0]) * weight[0, c]
                + (input[r, 1] + shift[1]) * weight[1, c] + bias[c]).ToArray();
            double mean = projected.Average();
            double variance = projected.Average(v => (v - mean) * (v - mean));
            double std = Math.Sqrt(variance + 0.001);
            var normalized = projected.Select(v => (v - mean) / std).ToArray();
            foreach (int r in rows) Assert.Equal(normalized[r], output[r, c], 12);
            Assert.Equal(0.01 * mean, runningMean[c], 12);
            Assert.Equal(0.99 + 0.01 * variance * 5 / 4, runningVariance[c], 12);
            Assert.Equal(0.0, gradients[bias][c]);
            if (compose) Assert.Equal(0.0, gradients[shift][c]);

            double average = rows.Average(r => upstream[r, c]);
            double correlation = rows.Average(r => upstream[r, c] * normalized[r]);
            for (int k = 0; k < 2; k++)
            {
                double expected = rows.Sum(r => (input[r, k] + shift[k]) *
                    (upstream[r, c] - average - normalized[r] * correlation) / std);
                Assert.Equal(expected, gradients[weight][k, c], 11);
            }
        }
    }

    [Theory]
    [InlineData(true, 1)]
    [InlineData(false, 1)]
    [InlineData(false, 4)]
    public void SingletonOrInferenceKeepsTheOffsetAndTheSavedStatistics(bool training, int rows)
    {
        var context = new PtContext<double>(RandomHelper.CreateSeededRandom(13), truncatedNormalInit: false);
        var projection = new PtLinear<double>(context, 2, 2);
        var norm = new PtBatchNorm<double>(context, 2, "projection");
        var bias = Assert.IsType<Tensor<double>>(projection.Bias);
        var mean = context.Buffers.Single(b => b.Name == "projection.running_mean").Tensor;
        var variance = context.Buffers.Single(b => b.Name == "projection.running_var").Tensor;
        mean.Fill(0.3);
        variance.Fill(0.7);
        var input = new Tensor<double>(new[] { rows, 2 });
        var shift = new Tensor<double>(new[] { 2 });
        shift.Fill(0.25);
        if (!training) input.Fill(0.25);
        var output = norm.Project(projection, input, training, inputShift: training ? shift : null);
        for (int i = 0; i < output.Length; i++)
        {
            int c = i % 2;
            double translated = 0.25 * (projection.Weight[0, c] + projection.Weight[1, c]) + bias[c];
            Assert.Equal((translated - 0.3) / Math.Sqrt(0.701), output[i], 12);
        }
        Assert.All(mean.ToArray(), value => Assert.Equal(0.3, value));
        Assert.All(variance.ToArray(), value => Assert.Equal(0.7, value));
    }
}
