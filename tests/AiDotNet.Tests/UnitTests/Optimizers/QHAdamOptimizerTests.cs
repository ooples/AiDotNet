using System;
using System.Collections.Generic;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Quasi-hyperbolic Adam (Ma and Yarats 2019) against the authors' package: the expected values are those of qhoptim 1.1.0 on
/// PyTorch in double precision, with the same start, gradients and settings.
/// </summary>
public class QHAdamOptimizerTests
{
    private static readonly double[][] Gradients = [[0.1, -0.4, 2.0], [-0.3, 0.2, 0.5], [0.2, 0.1, -1.0], [0.0, 0.6, 0.25]];

    private static double[] Run(GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer)
    {
        var parameter = new Tensor<double>(new[] { 0.5, -0.25, 3.0 }, new[] { 3 });
        foreach (var gradient in Gradients)
            optimizer.Step(new TapeStepContext<double>(new[] { parameter },
                new Dictionary<Tensor<double>, Tensor<double>> { [parameter] = new Tensor<double>((double[])gradient.Clone(), new[] { 3 }) }, 0.0));
        return parameter.ToArray();
    }

    private static double[] RunQuasiHyperbolic(double nu1, double nu2) => Run(new QHAdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
        new QHAdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
        { InitialLearningRate = 0.01, Beta1 = 0.95, Beta2 = 0.998, Nu1 = nu1, Nu2 = nu2, EnableGradientClipping = false }));

    [Theory]
    [InlineData(0.7, 1.0, 0.4944262207475754, -0.247756193402713, 2.9798969044478656)]
    [InlineData(0.4, 0.6, 0.492849555576883, -0.2540607130248123, 2.983332427851769)]
    public void Step_MatchesTheAuthorsPackage(double nu1, double nu2, double first, double second, double third)
    {
        var parameter = RunQuasiHyperbolic(nu1, nu2);
        Assert.Equal(first, parameter[0], 12);
        Assert.Equal(second, parameter[1], 12);
        Assert.Equal(third, parameter[2], 12);
    }

    [Fact]
    public void WithBothWeightsAtOne_ItIsAdam()
    {
        var adam = Run(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
        { InitialLearningRate = 0.01, Beta1 = 0.95, Beta2 = 0.998, UseAdaptiveBetas = false, UseAdaptiveLearningRate = false, EnableGradientClipping = false }));
        var parameter = RunQuasiHyperbolic(1, 1);
        for (int i = 0; i < adam.Length; i++) Assert.Equal(adam[i], parameter[i], 10);
    }

    [Theory]
    [InlineData("Beta1", 1.0)]
    [InlineData("Beta2", -0.1)]
    [InlineData("Nu1", 1.1)]
    [InlineData("Nu2", double.NaN)]
    [InlineData("Epsilon", -1e-8)]
    [InlineData("InitialLearningRate", -1.0)]
    public void InvalidSettings_AreRefused(string name, double value)
    {
        var options = new QHAdamOptimizerOptions<double, Tensor<double>, Tensor<double>>();
        typeof(QHAdamOptimizerOptions<double, Tensor<double>, Tensor<double>>).GetProperty(name)?.SetValue(options, value);
        Assert.Equal(name, Assert.Throws<ArgumentOutOfRangeException>(
            () => new QHAdamOptimizer<double, Tensor<double>, Tensor<double>>(null, options)).ParamName);
    }

    [Fact]
    public void Defaults_AreTheAuthorsRecommendation()
    {
        var options = new QHAdamOptimizerOptions<double, Tensor<double>, Tensor<double>>();
        Assert.Equal((1e-3, 0.995, 0.999, 0.7, 1.0, 1e-8),
            (options.InitialLearningRate, options.Beta1, options.Beta2, options.Nu1, options.Nu2, options.Epsilon));
    }
}
