using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.GaussianProcesses;
using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.GaussianProcesses;

/// <summary>
/// The deep process gave its last layer random inducing inputs with targets that did not belong to them, moved its hidden
/// layers by a made-up gradient that was thrown away afterwards, and computed its variance from the distance to the data.
/// </summary>
public class DeepGaussianProcessPosteriorTests
{
    private const double Noise = 0.01;

    private static (Matrix<double> X, Vector<double> Y) Observations(int rows)
    {
        var x = new Matrix<double>(rows, 1);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = 4.0 * i / (rows - 1) - 2.0;
            y[i] = x[i, 0] < 0.3 ? -1.0 : 1.0;
        }

        return (x, y);
    }

    private static DeepGaussianProcess<double> Deep(int iterations, double learningRate = 0.01)
        => new DeepGaussianProcess<double>(
            new IKernelFunction<double>[] { new GaussianKernel<double>(1.0), new GaussianKernel<double>(1.0) }, new[] { 2 },
            numInducingPoints: 12, learningRate: learningRate, maxIterations: iterations);

    /// <summary>One layer with every row an inducing point is the ordinary Gaussian process.</summary>
    [Fact]
    public void OneLayerIsTheOrdinaryProcess()
    {
        var kernel = new GaussianKernel<double>(1.0);
        var (x, y) = Observations(8);
        var deep = new DeepGaussianProcess<double>(kernel, numLayers: 1, numInducingPoints: 8);
        var exact = new StandardGaussianProcess<double>(kernel, noiseVariance: Noise);
        deep.Fit(x, y);
        double average = y.ToArray().Average();
        exact.Fit(x, new Vector<double>(y.ToArray().Select(value => value - average).ToArray()));
        foreach (double at in new[] { -2.0, 0.1, 1.3, 5.0 })
        {
            var point = new Vector<double>(new[] { at });
            var (mean, variance) = deep.Predict(point);
            var expected = exact.Predict(point);
            Assert.Equal(expected.mean + average, mean, 2);
            Assert.Equal(expected.variance, variance, 2);
        }
    }

    /// <summary>The gradient a layer hands to the layer below, against difference quotients of the expected log-likelihood.</summary>
    [Fact]
    public void TheGradientForTheLayerBelowIsTheOneOfTheBound()
    {
        var random = new Random(5);
        Tensor<double> Values(int rows, int columns) => new Tensor<double>(
            Enumerable.Range(0, rows * columns).Select(_ => random.NextDouble() * 2 - 1).ToArray(), new[] { rows, columns });
        var layer = new DGPLayer<double>(new GaussianKernel<double>(1.0), 1);
        layer.Start(Values(5, 2));
        double[] targets = Values(4, 1).ToArray();
        var known = Values(6, 2);
        layer.AddToOptimum(layer.Run(known).Projection, Values(6, 1), 10.0);
        layer.TakeOptimum();

        double Objective(double[] input)
        {
            var pass = layer.Run(new Tensor<double>(input, new[] { 4, 2 }));
            double[] mean = pass.Mean.ToArray(), variance = pass.Variance.ToArray();
            return -Enumerable.Range(0, 4).Sum(i => (targets[i] - mean[i]) * (targets[i] - mean[i]) + variance[i]) / 2;
        }

        double[] at = Values(4, 2).ToArray();
        var here = layer.Run(new Tensor<double>(at, new[] { 4, 2 }));
        double[] moments = here.Mean.ToArray();
        double[] gradient = layer.InputGradient(
            here,
            new Tensor<double>(targets.Select((target, i) => target - moments[i]).ToArray(), new[] { 4, 1 }),
            new Tensor<double>(Enumerable.Repeat(-0.5, 4).ToArray(), new[] { 4, 1 })).ToArray();
        for (int i = 0; i < at.Length; i++)
        {
            double[] up = (double[])at.Clone(), down = (double[])at.Clone();
            up[i] += 1e-4;
            down[i] -= 1e-4;
            Assert.Equal((Objective(up) - Objective(down)) / 2e-4, gradient[i], 1);
        }
    }

    /// <summary>The iterations and the learning rate used to change nothing: the trained layers were overwritten.</summary>
    [Fact]
    public void TrainingMovesTheHiddenLayer()
    {
        var (x, y) = Observations(20);
        double[] HiddenMean(int iterations)
        {
            var model = Deep(iterations);
            model.Fit(x, y);
            return Tensor<double>.FromMatrix(Layers(model)[0].VariationalMean).ToArray();
        }

        Assert.All(HiddenMean(0), value => Assert.Equal(0.0, value));
        Assert.Contains(HiddenMean(40), value => Math.Abs(value) > 1e-3);
    }

    [Fact]
    public void TheVarianceGrowsAwayFromTheDataUpToThePrior()
    {
        var (x, y) = Observations(20);
        var model = Deep(40);
        model.Fit(x, y);
        double near = model.Predict(x.GetRow(5)).variance, far = model.Predict(new Vector<double>(new[] { 40.0 })).variance;
        Assert.InRange(near, Noise, 0.5);
        Assert.InRange(far, 0.9, 1.2);
    }

    [Fact]
    public void AReopenedProcessGivesTheSameAnswers()
    {
        var (x, y) = Observations(20);
        var model = Deep(20);
        model.Fit(x, y);
        var reopened = Deep(20);
        reopened.Deserialize(model.Serialize());
        var point = new Vector<double>(new[] { 0.4 });
        Assert.Equal(model.Predict(point), reopened.Predict(point));
    }

    /// <summary>A file of an earlier version has identity covariances and hidden layers that mean something else.</summary>
    [Fact]
    public void AFileOfAnEarlierVersionIsFittedAgainFromItsRows()
    {
        var (x, y) = Observations(20);
        var model = Deep(20);
        model.Fit(x, y);
        foreach (var layer in Layers(model))
        {
            int m = layer.InducingInputs.Rows;
            layer.VariationalCovCholesky = Matrix<double>.CreateIdentity(m);
            layer.VariationalMean = new Matrix<double>(m, layer.OutputDim);
        }

        var reopened = Deep(20);
        reopened.Deserialize(model.Serialize());
        Assert.InRange(reopened.Predict(x.GetRow(2)).mean, -1.5, -0.5);
        Assert.InRange(reopened.Predict(x.GetRow(17)).mean, 0.5, 1.5);
    }

    private static List<DGPLayer<double>> Layers(DeepGaussianProcess<double> model)
        => Assert.IsType<List<DGPLayer<double>>>(typeof(DeepGaussianProcess<double>)
            .GetField("_layers", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model));
}
