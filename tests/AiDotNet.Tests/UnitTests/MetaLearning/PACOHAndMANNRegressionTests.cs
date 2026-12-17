using System;
using AiDotNet.Data.Structures;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>Regression tests for issue #3000 items 7 (PACOH prior variance) and MANN's memory defaults.</summary>
public class PACOHAndMANNRegressionTests
{
    private static MetaLearningTask<double, Matrix<double>, Vector<double>> LinearTask(Random rng)
    {
        // y = a x0 + b x1 + c with large coefficients, so the Gibbs risk is in the thousands as in the issue's repro.
        double a = 40 * rng.NextDouble() - 20, b = 40 * rng.NextDouble() - 20, c = 60 * rng.NextDouble() - 30;
        Matrix<double> X(int n)
        {
            var m = new Matrix<double>(n, 2);
            for (int i = 0; i < n; i++) { m[i, 0] = 4 * rng.NextDouble() - 2; m[i, 1] = 4 * rng.NextDouble() - 2; }
            return m;
        }
        Vector<double> Y(Matrix<double> x)
        {
            var y = new Vector<double>(x.Rows);
            for (int i = 0; i < x.Rows; i++) y[i] = a * x[i, 0] + b * x[i, 1] + c;
            return y;
        }
        var xs = X(10);
        var xq = X(10);
        return new MetaLearningTask<double, Matrix<double>, Vector<double>>
        {
            SupportSetX = xs, SupportSetY = Y(xs), QuerySetX = xq, QuerySetY = Y(xq),
            NumWays = 1, NumShots = 10, NumQueryPerClass = 10, Name = "linear"
        };
    }

    [Fact]
    [Trait("category", "unit")]
    public void PACOH_unit_variance_prior_stays_finite()
    {
        var options = new PACOHOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(2))
        {
            InitialLogVariance = 0.0,
            InnerLearningRate = 0.01,
            OuterLearningRate = 1e-3,
            AdaptationSteps = 5,
            LossFunction = new MeanSquaredErrorLoss<double>(),
            Seed = 3
        };
        var algorithm = new PACOHAlgorithm<double, Matrix<double>, Vector<double>>(options);
        var rng = new Random(11);

        for (int iteration = 0; iteration < 40; iteration++)
        {
            var batch = new TaskBatch<double, Matrix<double>, Vector<double>>(
                new[] { LinearTask(rng), LinearTask(rng), LinearTask(rng), LinearTask(rng) });
            double loss = algorithm.MetaTrain(batch);
            Assert.False(double.IsNaN(loss) || double.IsInfinity(loss), $"loss {loss} at iteration {iteration}");
        }

        foreach (var logVariance in algorithm.PriorLogVariance.ToArray())
        {
            Assert.False(double.IsNaN(logVariance));
            Assert.InRange(logVariance, -20.0, 10.0);
        }

        foreach (var parameter in algorithm.GetMetaModel().GetParameters().ToArray())
            Assert.False(double.IsNaN(parameter) || double.IsInfinity(parameter));
    }

    [Fact]
    [Trait("category", "unit")]
    public void MANN_defaults_wipe_memory_between_episodes()
    {
        // Santoro et al. (2016, Sec. 3) clear the memory per episode: labels are reshuffled, so kept bindings point
        // to classes that mean something else in the next task.
        var options = new MANNOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(2));
        Assert.True(options.ClearMemoryBetweenTasks);
        Assert.Equal(0.0, options.MemoryRetentionRatio);
    }
}
