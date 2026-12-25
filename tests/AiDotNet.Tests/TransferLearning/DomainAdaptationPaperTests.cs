using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.Tests.ModelFamilyTests;
using AiDotNet.Tests.ModelFamilyTests.Base;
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

    // Three full-batch epochs against the paper's equations written as plain loops, from the same starting weights:
    // Eq. 9 (one mean per domain), momentum 0.9 for every layer, the lambda schedule for the feature extractor only and
    // lambda = 1 for the domain classifier (Sec. 5.2.2). The network sees columns standardized over both domains.
    [Fact]
    public void Training_FollowsThePaperStepByStep()
    {
        const int n = 6, d = 2, h = 3, c = 2, epochs = 3;
        var random = new Random(5);
        var source = new Matrix<double>(n, d);
        var target = new Matrix<double>(n, d);
        var labels = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            labels[i] = i % 2;
            for (int j = 0; j < d; j++)
            {
                source[i, j] = random.NextDouble() + labels[i];
                target[i, j] = random.NextDouble() + labels[i] + 0.7;
            }
        }

        double[] Fit(int count, double rate)
        {
            var model = new DomainAdversarialNeuralNetwork<double>(new DomainAdversarialNeuralNetworkOptions<double>
            {
                HiddenUnits = h, Epochs = count, BatchSize = n, LearningRate = rate, Seed = 3
            });
            model.TrainWithTargetDomain(source, labels, target);
            return model.GetParameters().ToArray();
        }

        var scaledSource = new double[n, d];
        var scaledTarget = new double[n, d];
        for (int j = 0; j < d; j++)
        {
            var column = Enumerable.Range(0, n).SelectMany(i => new[] { source[i, j], target[i, j] }).ToArray();
            double mean = column.Average();
            double deviation = Math.Sqrt(column.Average(v => (v - mean) * (v - mean)));
            for (int i = 0; i < n; i++)
            {
                scaledSource[i, j] = (source[i, j] - mean) / deviation;
                scaledTarget[i, j] = (target[i, j] - mean) / deviation;
            }
        }

        // A step too small to change a double leaves the starting weights:
        // hidden bias, hidden weights [d, h], output bias, output weights [h, c], domain bias, domain weights [h].
        var w = Fit(1, 1e-300);
        const int hiddenBias = 0, hidden = h, outputBias = hidden + d * h, output = outputBias + c, domainBias = output + h * c, domain = domainBias + 1;
        Assert.Equal(domain + h, w.Length);
        var velocity = new double[w.Length];

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            double p = (double)epoch / epochs;
            double rate = 0.5 / Math.Pow(1 + 10 * p, 0.75);
            double lambda = 2 / (1 + Math.Exp(-10 * p)) - 1;
            var g = new double[w.Length];
            foreach (bool isTarget in new[] { false, true })
            {
                for (int i = 0; i < n; i++)
                {
                    var x = isTarget ? scaledTarget : scaledSource;
                    var f = new double[h];
                    double domainLogit = w[domainBias];
                    for (int k = 0; k < h; k++)
                    {
                        double sum = w[hiddenBias + k];
                        for (int j = 0; j < d; j++) sum += x[i, j] * w[hidden + j * h + k];
                        f[k] = 1 / (1 + Math.Exp(-sum));
                        domainLogit += f[k] * w[domain + k];
                    }

                    double domainError = (1 / (1 + Math.Exp(-domainLogit)) - (isTarget ? 1 : 0)) / n;
                    var toFeatures = new double[h];
                    g[domainBias] += domainError;
                    for (int k = 0; k < h; k++)
                    {
                        g[domain + k] += domainError * f[k];
                        toFeatures[k] = -lambda * domainError * w[domain + k];
                    }

                    if (!isTarget)
                    {
                        var e = new double[c];
                        for (int q = 0; q < c; q++)
                        {
                            double sum = w[outputBias + q];
                            for (int k = 0; k < h; k++) sum += f[k] * w[output + k * c + q];
                            e[q] = Math.Exp(sum);
                        }
                        double total = e.Sum();
                        for (int q = 0; q < c; q++)
                        {
                            double error = (e[q] / total - (q == (int)labels[i] ? 1 : 0)) / n;
                            g[outputBias + q] += error;
                            for (int k = 0; k < h; k++)
                            {
                                g[output + k * c + q] += error * f[k];
                                toFeatures[k] += error * w[output + k * c + q];
                            }
                        }
                    }

                    for (int k = 0; k < h; k++)
                    {
                        double error = toFeatures[k] * f[k] * (1 - f[k]);
                        g[hiddenBias + k] += error;
                        for (int j = 0; j < d; j++) g[hidden + j * h + k] += error * x[i, j];
                    }
                }
            }
            for (int i = 0; i < w.Length; i++)
            {
                velocity[i] = 0.9 * velocity[i] - rate * g[i];
                w[i] += velocity[i];
            }
        }

        var trained = Fit(epochs, 0.5);
        for (int i = 0; i < w.Length; i++) Assert.Equal(w[i], trained[i], 10);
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

/// <summary>Training-contract checks shared by the domain-adaptation classifiers.</summary>
public class DomainAdaptationTrainingContractTests
{
    private static (Matrix<double> X, Vector<double> Y, Matrix<double> Target) Data(int rows = 24)
    {
        var random = new Random(5);
        var x = new Matrix<double>(rows, 2);
        var y = new Vector<double>(rows);
        var target = new Matrix<double>(rows, 2);
        for (int i = 0; i < rows; i++)
        {
            y[i] = i % 2;
            x[i, 0] = random.NextDouble() + y[i];
            x[i, 1] = random.NextDouble() - y[i];
            target[i, 0] = x[i, 0] * 1.5 + 0.2;
            target[i, 1] = x[i, 1] * 0.7 - 0.1;
        }

        return (x, y, target);
    }

    [Theory]
    [InlineData("LearningRate")]
    [InlineData("WeightDecay")]
    [InlineData("Momentum")]
    [InlineData("AdaptationWeight")]
    public void NonFiniteTrainingOptions_AreRejectedBeforeTraining(string option)
    {
        static void Corrupt(DeepCoralClassifierOptions<double> options, string name)
        {
            switch (name)
            {
                case "LearningRate": options.LearningRate = double.NaN; break;
                case "WeightDecay": options.WeightDecay = double.NaN; break;
                case "Momentum": options.Momentum = double.NaN; break;
                default: options.AdaptationWeight = double.PositiveInfinity; break;
            }
        }

        // Rejected where the configuration is made...
        var invalid = new DeepCoralClassifierOptions<double> { Seed = 1, Epochs = 2 };
        Corrupt(invalid, option);
        Assert.Throws<ArgumentOutOfRangeException>(() => new DeepCoralClassifier<double>(invalid));

        // ...and, because options stay mutable, again before training when changed after construction.
        var options = new DeepCoralClassifierOptions<double> { Seed = 1, Epochs = 2 };
        var model = new DeepCoralClassifier<double>(options);
        Corrupt(options, option);
        var (x, y, target) = Data();
        Assert.Throws<InvalidOperationException>(() => model.TrainWithTargetDomain(x, y, target));
        Assert.False(model.IsDomainAdapted);
    }

    [Fact]
    public void PairwiseAlignment_RejectsBatchesOfOneRow()
    {
        var (x, y, target) = Data();
        Assert.Throws<ArgumentException>(() => new DeepCoralClassifier<double>(
            new DeepCoralClassifierOptions<double> { Seed = 1, Epochs = 2, BatchSize = 1 }).TrainWithTargetDomain(x, y, target));
        Assert.Throws<ArgumentException>(() => new DeepAdaptationNetwork<double>(
            new DeepAdaptationNetworkOptions<double> { Seed = 1, Epochs = 2, BatchSize = 1 }).TrainWithTargetDomain(x, y, target));

        // An adversarial discriminator scores single rows, so DANN still trains.
        var dann = new DomainAdversarialNeuralNetwork<double>(
            new DomainAdversarialNeuralNetworkOptions<double> { Seed = 1, Epochs = 2, BatchSize = 1 });
        dann.TrainWithTargetDomain(x, y, target);
        Assert.True(dann.IsDomainAdapted);
    }

    [Fact]
    public void ClassWeights_ChangeTheSourceObjective_AndUniformWeightsDoNot()
    {
        var (x, y, target) = Data();
        for (int i = 0; i < y.Length; i++) y[i] = i % 4 == 3 ? 1 : 0;
        Matrix<double> Train(Dictionary<double, double>? weights)
        {
            var model = new DeepCoralClassifier<double>(
                new DeepCoralClassifierOptions<double>
                {
                    Seed = 3,
                    Epochs = 5,
                    BatchSize = 8,
                    ClassWeightMode = weights is null ? ClassWeightMode.None : ClassWeightMode.Custom,
                    ClassWeights = weights,
                });
            model.TrainWithTargetDomain(x, y, target);
            return model.PredictProbabilities(x);
        }

        var unweighted = Train(null);
        var uniform = Train(new Dictionary<double, double> { [0.0] = 1.0, [1.0] = 1.0 });
        var weighted = Train(new Dictionary<double, double> { [1.0] = 3.0 });

        Assert.Equal(Flatten(unweighted), Flatten(uniform));
        Assert.True(Enumerable.Range(0, x.Rows).Average(r => weighted[r, 1]) > Enumerable.Range(0, x.Rows).Average(r => unweighted[r, 1]),
            "Up-weighting class 1 must raise its predicted probability.");
    }

    private static double[] Flatten(Matrix<double> m)
        => Enumerable.Range(0, m.Rows * m.Columns).Select(i => m[i / m.Columns, i % m.Columns]).ToArray();

    [Fact]
    public void Dann_DomainProbabilities_AreRefusedAfterASourceOnlyRetrain()
    {
        var (x, y, target) = Data();
        var model = new DomainAdversarialNeuralNetwork<double>(new DomainAdversarialNeuralNetworkOptions<double> { Seed = 1, Epochs = 2 });
        model.TrainWithTargetDomain(x, y, target);
        Assert.Equal(x.Rows, model.PredictDomainProbabilities(x).Length);

        model.Train(x, y);

        Assert.Throws<InvalidOperationException>(() => model.PredictDomainProbabilities(x));
    }

    [Fact]
    public void Dan_KernelWeights_SurviveLoadingIntoAFreshInstance()
    {
        var (x, y, target) = Data();
        var trained = new DeepAdaptationNetwork<double>(new DeepAdaptationNetworkOptions<double> { Seed = 1, Epochs = 3, BatchSize = 8 });
        trained.TrainWithTargetDomain(x, y, target);
        var expected = trained.GetKernelWeights(0);

        var fresh = new DeepAdaptationNetwork<double>(new DeepAdaptationNetworkOptions<double> { Seed = 1, Epochs = 3, BatchSize = 8 });
        fresh.Deserialize(trained.Serialize());

        Assert.Equal(expected.ToArray(), fresh.GetKernelWeights(0).ToArray());
    }

    [Fact]
    public void KernelWeights_KeepANegativeMeanKernelThatLowersTheObjective()
    {
        // Means and ridge covariance from two Gaussian kernels in which the second has a negative MMD estimate; its
        // covariance with the first still lowers beta^T Q beta, so the optimum uses both (beta proportional to Q^-1 d).
        double[] d = { 0.9128474320, -0.0206736996 };
        double[,] q = { { 0.0017056637, -0.0043551876 }, { -0.0043551876, 0.0278791774 } };
        const double count = 2;
        var second = new double[4];
        for (int u = 0; u < 2; u++)
            for (int v = 0; v < 2; v++)
                second[u * 2 + v] = q[u, v] * (count - 1) + count * d[u] * d[v];

        var beta = DeepAdaptationNetwork<double>.SolveKernelWeights(d, second, count, 0.0)
            ?? throw new Xunit.Sdk.XunitException("The program reported no feasible kernel weights.");

        Assert.Equal(0.865516, beta[0], 4);
        Assert.Equal(0.134484, beta[1], 4);
    }

    private static DomainAdaptationClassifierBase<double> Default(string name) => name switch
    {
        "DAN" => new DeepAdaptationNetwork<double>(new DeepAdaptationNetworkOptions<double> { Seed = 1 }),
        "CORAL" => new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double> { Seed = 1 }),
        "DANN" => new DomainAdversarialNeuralNetwork<double>(new DomainAdversarialNeuralNetworkOptions<double> { Seed = 1 }),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    // Columns as tables have them: one in the hundreds, one in the thousandths, one constant. Seven rows in ten belong to
    // class 0. The classes are far apart in the first two columns, so anything above 0.95 is easy, and 0.7 is the score of
    // a model that names the most common class for every row.
    private static (Matrix<double> X, Vector<double> Y, Matrix<double> Target) RawColumns()
    {
        const int rows = 200;
        var random = new Random(9);
        var x = new Matrix<double>(rows, 3);
        var y = new Vector<double>(rows);
        var target = new Matrix<double>(rows, 3);
        for (int i = 0; i < rows; i++)
        {
            y[i] = i % 10 < 7 ? 0 : 1;
            x[i, 0] = 600 + 500 * y[i] + 200 * random.NextDouble();
            x[i, 1] = 0.002 + 0.004 * y[i] + 0.002 * random.NextDouble();
            x[i, 2] = 1000;
            target[i, 0] = x[i, 0] + 60;
            target[i, 1] = x[i, 1] + 0.0004;
            target[i, 2] = 1000;
        }

        return (x, y, target);
    }

    [Theory]
    [InlineData("DAN", false)]
    [InlineData("DAN", true)]
    [InlineData("CORAL", false)]
    [InlineData("CORAL", true)]
    [InlineData("DANN", false)]
    [InlineData("DANN", true)]
    public void DefaultSettings_LearnFromColumnsOfAnySize(string name, bool withTarget)
    {
        var (x, y, target) = RawColumns();
        var model = Default(name);
        if (withTarget) model.TrainWithTargetDomain(x, y, target);
        else model.Train(x, y);

        double Accuracy(Matrix<double> rows)
        {
            var predicted = model.Predict(rows);
            return Enumerable.Range(0, y.Length).Average(i => predicted[i] == y[i] ? 1.0 : 0.0);
        }

        Assert.True(Accuracy(x) > 0.95, $"{name}: {Accuracy(x):F3} of the source rows right; the most common class alone gives 0.700.");
        if (withTarget) Assert.True(Accuracy(target) > 0.95, $"{name}: {Accuracy(target):F3} of the target rows right.");
    }

    // Multiplying a column by a power of two and training again must give the same answers, and so must a reloaded model.
    [Theory]
    [InlineData("DAN")]
    [InlineData("CORAL")]
    [InlineData("DANN")]
    public void Predictions_DoNotDependOnTheUnitOfAColumn_AndSurviveLoading(string name)
    {
        var (x, y, target) = Data();
        Matrix<double> InOtherUnits(Matrix<double> rows)
        {
            var changed = new Matrix<double>(rows.Rows, 2);
            for (int i = 0; i < rows.Rows; i++)
            {
                changed[i, 0] = rows[i, 0] * 1024;
                changed[i, 1] = rows[i, 1] / 1024;
            }
            return changed;
        }

        var model = Default(name);
        model.TrainWithTargetDomain(x, y, target);
        var other = Default(name);
        other.TrainWithTargetDomain(InOtherUnits(x), y, InOtherUnits(target));

        var expected = Flatten(model.PredictProbabilities(target));
        var actual = Flatten(other.PredictProbabilities(InOtherUnits(target)));
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);

        var loaded = Default(name);
        loaded.Deserialize(other.Serialize());
        Assert.Equal(actual, Flatten(loaded.PredictProbabilities(InOtherUnits(target))));
    }

    [Fact]
    public void Train_ThatDiverges_SaysSoAndLeavesNoModel()
    {
        var (x, y, target) = Data();
        var model = new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double> { Seed = 1, LearningRate = 1e200 });

        var error = Assert.Throws<InvalidOperationException>(() => model.TrainWithTargetDomain(x, y, target));

        Assert.Contains("diverged", error.Message);
        Assert.False(model.IsDomainAdapted);
        Assert.Throws<InvalidOperationException>(() => model.Predict(x));
    }
}

// Model-family tests for the three deep domain-adaptation classifiers. Each one, given no target-domain data, trains only
// its source classifier, so ClassificationModelTestBase checks it against scikit-learn's MLPClassifier from the same starting weights
// (fixtures from scripts/reference-fixtures/classification.py). They take the generated scaffold's place.
public class DeepCoralClassifierTests : ClassificationModelTestBase
{
    // Without target-domain data Deep CORAL is its ReLU source network: sklearn's MLPClassifier with alpha = WeightDecay x BatchSize.
    protected override string Reference => "GlorotMLPClassifier(hidden_layer_sizes=(32,), activation='relu', solver='sgd', learning_rate='constant', learning_rate_init=0.01, momentum=0.9, nesterovs_momentum=False, alpha=0.016, batch_size=32, max_iter=100, shuffle=True, tol=0.0, n_iter_no_change=101)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double>
        {
            HiddenUnits = 32,
            Epochs = 100,
            BatchSize = 32,
            LearningRate = 0.01,
            Momentum = 0.9,
            WeightDecay = 5e-4,
            Seed = 0,
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DeepCoralClassifier<double>();

    [ScaledSkippableTheory(BaseTimeoutMilliseconds = 120000)]
    [Trait("Category", "PaperFidelity")]
    [Trait("Category", "ModelDone")]
    [InlineData("AdaptationWeight")]
    [InlineData("BatchSize")]
    [InlineData("ClassWeights")]
    [InlineData("Epochs")]
    [InlineData("HiddenUnits")]
    [InlineData("LearningRate")]
    [InlineData("Momentum")]
    [InlineData("Seed")]
    [InlineData("ClassWeightMode")]
    [InlineData("WeightDecay")]
    public async Task Options_EachShouldChangeObservableBehaviour(string option)
    {
        await Task.Yield();
        AssertOptionChangesObservableBehaviour(option);
    }
}

public class DeepAdaptationNetworkTests : ClassificationModelTestBase
{
    // Without target-domain data DAN is its ReLU source network: sklearn's MLPClassifier with alpha = WeightDecay x BatchSize.
    protected override string Reference => "GlorotMLPClassifier(hidden_layer_sizes=(32,), activation='relu', solver='sgd', learning_rate='constant', learning_rate_init=0.01, momentum=0.9, nesterovs_momentum=False, alpha=0.016, batch_size=32, max_iter=100, shuffle=True, tol=0.0, n_iter_no_change=101)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new DeepAdaptationNetwork<double>(new DeepAdaptationNetworkOptions<double>
        {
            HiddenUnits = 32,
            Epochs = 100,
            BatchSize = 32,
            LearningRate = 0.01,
            Momentum = 0.9,
            WeightDecay = 5e-4,
            Seed = 0,
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DeepAdaptationNetwork<double>();
}

public class DomainAdversarialNeuralNetworkTests : ClassificationModelTestBase
{
    // Without target-domain data DANN is its sigmoid source network; LearningRateDecayAlpha 0 makes its annealed rate constant.
    protected override string Reference => "GlorotMLPClassifier(hidden_layer_sizes=(32,), activation='logistic', solver='sgd', learning_rate='constant', learning_rate_init=0.01, momentum=0.9, nesterovs_momentum=False, alpha=0.0, batch_size=32, max_iter=100, shuffle=True, tol=0.0, n_iter_no_change=101)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new DomainAdversarialNeuralNetwork<double>(new DomainAdversarialNeuralNetworkOptions<double>
        {
            HiddenUnits = 32,
            Epochs = 100,
            BatchSize = 32,
            LearningRate = 0.01,
            Momentum = 0.9,
            WeightDecay = 0.0,
            LearningRateDecayAlpha = 0.0,
            Seed = 0,
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DomainAdversarialNeuralNetwork<double>();
}
