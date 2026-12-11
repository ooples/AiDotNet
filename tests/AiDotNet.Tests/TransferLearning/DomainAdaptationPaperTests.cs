using System;
using System.Linq;
using AiDotNet.LinearAlgebra;
using AiDotNet.TransferLearning.DomainAdaptation;
using Xunit;

namespace AiDotNet.Tests.TransferLearning;

internal static class DomainAdaptationPaperTestData
{
    public static Tensor<double> Tensor(int rows, int columns, params double[] values)
        => new(new[] { rows, columns }, new Vector<double>(values));

    public static Tensor<double> Random(int rows, int columns, int seed)
    {
        var random = new Random(seed);
        return Tensor(rows, columns, Enumerable.Range(0, rows * columns).Select(_ => random.NextDouble() * 2.0 - 1.0).ToArray());
    }

    public static Tensor<double> WithElement(Tensor<double> tensor, int index, double delta)
    {
        var values = tensor.ToArray();
        values[index] += delta;
        return new Tensor<double>(tensor.Shape.ToArray(), new Vector<double>(values));
    }
}

/// <summary>Equation-level checks of the DANN schedules (Ganin et al. 2016, Sec. 5.2.2).</summary>
public class DomainAdversarialNeuralNetworkPaperTests
{
    [Fact]
    public void AdaptationFactor_FollowsTheSigmoidSchedule()
    {
        Assert.Equal(0.0, DomainAdversarialNeuralNetwork<double>.AdaptationFactor(0.0, 10.0), 12);
        Assert.Equal(2.0 / (1.0 + Math.Exp(-5.0)) - 1.0, DomainAdversarialNeuralNetwork<double>.AdaptationFactor(0.5, 10.0), 12);
        Assert.Equal(2.0 / (1.0 + Math.Exp(-10.0)) - 1.0, DomainAdversarialNeuralNetwork<double>.AdaptationFactor(1.0, 10.0), 12);
    }

    [Fact]
    public void LearningRate_FollowsTheAnnealingSchedule()
    {
        Assert.Equal(0.01, DomainAdversarialNeuralNetwork<double>.AnnealedLearningRate(0.01, 0.0, 10.0, 0.75), 12);
        Assert.Equal(0.01 / Math.Pow(11.0, 0.75), DomainAdversarialNeuralNetwork<double>.AnnealedLearningRate(0.01, 1.0, 10.0, 0.75), 12);
    }
}

/// <summary>Equation-level checks of the CORAL loss and its gradients (Sun and Saenko 2016, Eqs. 1, 3 and 4).</summary>
public class DeepCoralClassifierPaperTests
{
    [Fact]
    public void CoralLoss_MatchesHandComputedValue()
    {
        // D_S = [[0,0],[2,0]] -> C_S = [[2,0],[0,0]]; D_T = [[0,0],[0,2]] -> C_T = [[0,0],[0,2]].
        // ||C_S - C_T||_F^2 = 8 and d = 2, so the loss is 8 / (4 * 4) = 0.5.
        var source = DomainAdaptationPaperTestData.Tensor(2, 2, 0, 0, 2, 0);
        var target = DomainAdaptationPaperTestData.Tensor(2, 2, 0, 0, 0, 2);
        Assert.Equal(0.5, DeepCoralClassifier<double>.CoralLoss(source, target), 12);
        Assert.Equal(0.0, DeepCoralClassifier<double>.CoralLoss(source, source), 12);
    }

    [Fact]
    public void CoralGradients_MatchFiniteDifferencesOfTheLoss()
    {
        var source = DomainAdaptationPaperTestData.Random(5, 3, 1);
        var target = DomainAdaptationPaperTestData.Random(6, 3, 2);
        var (sourceGrad, targetGrad) = DeepCoralClassifier<double>.CoralGradients(source, target);
        const double h = 1e-6;
        for (int i = 0; i < source.Length; i++)
        {
            double numeric = (DeepCoralClassifier<double>.CoralLoss(DomainAdaptationPaperTestData.WithElement(source, i, h), target)
                - DeepCoralClassifier<double>.CoralLoss(DomainAdaptationPaperTestData.WithElement(source, i, -h), target)) / (2 * h);
            Assert.Equal(numeric, sourceGrad.ToArray()[i], 6);
        }
        for (int i = 0; i < target.Length; i++)
        {
            double numeric = (DeepCoralClassifier<double>.CoralLoss(source, DomainAdaptationPaperTestData.WithElement(target, i, h))
                - DeepCoralClassifier<double>.CoralLoss(source, DomainAdaptationPaperTestData.WithElement(target, i, -h))) / (2 * h);
            Assert.Equal(numeric, targetGrad.ToArray()[i], 6);
        }
    }
}

/// <summary>Equation-level checks of DAN's linear-time MK-MMD and its kernel-weight program (Long et al. 2015, Sec. 3).</summary>
public class DeepAdaptationNetworkPaperTests
{
    [Fact]
    public void LinearTimeMkMmd_MatchesHandComputedQuadTuple()
    {
        // One quad-tuple (s, s', t, t') = (0, 1, 2, 4), one Gaussian kernel exp(-||a - b||^2):
        // g = k(0,1) + k(2,4) - k(0,4) - k(1,2) = e^-1 + e^-4 - e^-16 - e^-1.
        var source = DomainAdaptationPaperTestData.Tensor(2, 1, 0, 1);
        var target = DomainAdaptationPaperTestData.Tensor(2, 1, 2, 4);
        var inverseBandwidths = DomainAdaptationPaperTestData.Tensor(1, 1, 1.0);
        var beta = DomainAdaptationPaperTestData.Tensor(1, 1, 1.0);
        var result = DeepAdaptationNetwork<double>.LinearTimeMkMmd(source, target, inverseBandwidths, beta);
        Assert.Equal(Math.Exp(-4) - Math.Exp(-16), result.Estimate, 12);
    }

    [Fact]
    public void LinearTimeMkMmd_GradientsMatchFiniteDifferences()
    {
        var source = DomainAdaptationPaperTestData.Random(6, 3, 3);
        var target = DomainAdaptationPaperTestData.Random(6, 3, 4);
        var inverseBandwidths = DomainAdaptationPaperTestData.Tensor(1, 3, 0.25, 1.0, 4.0);
        var beta = DomainAdaptationPaperTestData.Tensor(3, 1, 0.2, 0.5, 0.3);
        var result = DeepAdaptationNetwork<double>.LinearTimeMkMmd(source, target, inverseBandwidths, beta);
        const double h = 1e-6;
        double Estimate(Tensor<double> s, Tensor<double> t)
            => DeepAdaptationNetwork<double>.LinearTimeMkMmd(s, t, inverseBandwidths, beta).Estimate;
        for (int i = 0; i < source.Length; i++)
        {
            double numeric = (Estimate(DomainAdaptationPaperTestData.WithElement(source, i, h), target)
                - Estimate(DomainAdaptationPaperTestData.WithElement(source, i, -h), target)) / (2 * h);
            Assert.Equal(numeric, result.SourceGradient.ToArray()[i], 6);
        }
        for (int i = 0; i < target.Length; i++)
        {
            double numeric = (Estimate(source, DomainAdaptationPaperTestData.WithElement(target, i, h))
                - Estimate(source, DomainAdaptationPaperTestData.WithElement(target, i, -h))) / (2 * h);
            Assert.Equal(numeric, result.TargetGradient.ToArray()[i], 6);
        }
    }

    [Fact]
    public void KernelWeights_SolveTheQuadraticProgramForADiagonalCovariance()
    {
        // With Q = diag(q), min beta^T Q beta subject to d^T beta = 1, beta >= 0 has beta_u proportional to d_u / q_u.
        double[] d = { 0.2, 0.4, 0.1 };
        double[] q = { 1.0, 2.0, 4.0 };
        const double count = 50;
        var second = new double[9];
        for (int u = 0; u < 3; u++)
        {
            for (int v = 0; v < 3; v++)
            {
                second[u * 3 + v] = count * d[u] * d[v] + (u == v ? (count - 1) * q[u] : 0.0);
            }
        }

        var beta = DeepAdaptationNetwork<double>.SolveKernelWeights(d, second, count, 0.0);

        var weights = beta ?? throw new Xunit.Sdk.XunitException("The program reported no feasible kernel weights.");
        var expected = d.Select((value, u) => value / q[u]).ToArray();
        double total = expected.Sum();
        for (int u = 0; u < 3; u++)
        {
            Assert.Equal(expected[u] / total, weights[u], 6);
        }
    }
}
