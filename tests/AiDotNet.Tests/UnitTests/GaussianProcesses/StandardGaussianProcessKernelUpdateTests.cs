using System;
using System.Linq;
using AiDotNet.GaussianProcesses;
using AiDotNet.Enums;
using AiDotNet.Kernels;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.GaussianProcesses;

public sealed class StandardGaussianProcessKernelUpdateTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void KernelUpdate_BeforeOrAfterFit_MatchesFreshUpdatedModel(bool fitFirst)
    {
        var features = new Matrix<double>(3, 1);
        features[0, 0] = 0.0;
        features[1, 0] = 1.0;
        features[2, 0] = 2.0;
        var targets = new Vector<double>(new[] { 0.5, -1.0, 2.0 });
        var model = new StandardGaussianProcess<double>(new GaussianKernel<double>(sigma: 0.5));
        if (fitFirst) model.Fit(features, targets);

        // Before fitting, a kernel update must not try to factor a zero-sized covariance.
        // After fitting, changing sigma changes the off-diagonal covariance and requires a refit.
        var updatedKernel = new GaussianKernel<double>(sigma: 2.0);
        model.UpdateKernel(updatedKernel);
        if (!fitFirst) model.Fit(features, targets);

        var reference = new StandardGaussianProcess<double>(updatedKernel);
        reference.Fit(features, targets);
        var query = new Vector<double>(new[] { 0.75 });

        Assert.Equal(reference.Predict(query), model.Predict(query));
    }

    private static GaussianProcessBase<double> Create(string name)
    {
        var kernel = new GaussianKernel<double>(sigma: 1.0);
        return name switch
        {
            "standard" => new StandardGaussianProcess<double>(kernel),
            "variational" => new VariationalGaussianProcess<double>(kernel, noiseVariance: 0.01),
            "variational, counts" => new VariationalGaussianProcess<double>(
                new GaussianKernel<double>(sigma: 0.3), VGPLikelihood.Poisson, maxIterations: 20),
            "heteroscedastic" => new HeteroscedasticGaussianProcess<double>(kernel),
            "student-t" => new StudentTGaussianProcess<double>(kernel),
            _ => throw new ArgumentOutOfRangeException(nameof(name)),
        };
    }

    private static (Matrix<double> X, Vector<double> Y) Observations(double amplitude = 1.0)
    {
        const int n = 10;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = i * 0.5;
            y[i] = amplitude * Math.Sin(x[i, 0]);
        }

        return (x, y);
    }

    private static Matrix<double> Queries()
    {
        var queries = new Matrix<double>(7, 1);
        for (int i = 0; i < queries.Rows; i++) queries[i, 0] = -0.5 + (i * 0.9);
        return queries;
    }

    private static void AssertClose(double expected, double actual)
        => Assert.True(Math.Abs(expected - actual) <= 1e-7 * Math.Max(1.0, Math.Abs(expected)), $"Expected {expected:R}, got {actual:R}.");

    [Theory]
    [InlineData("standard")]
    [InlineData("variational")]
    [InlineData("variational, counts")]
    [InlineData("heteroscedastic")]
    [InlineData("student-t")]
    public void ABatch_EqualsItsRows_AndAReopenedOrCopiedModelPredictsTheSame(string name)
    {
        var (x, y) = Observations();
        var queries = Queries();
        var model = Create(name);
        model.Fit(x, y);

        var batch = model.Predict(queries);
        Assert.Equal(queries.Rows, batch.Length);
        for (int i = 0; i < queries.Rows; i++) AssertClose(model.Predict(queries.GetRow(i)).mean, batch[i]);

        var reopened = Create(name);
        reopened.Deserialize(model.Serialize());
        var copy = Assert.IsAssignableFrom<GaussianProcessBase<double>>(model.DeepCopy());
        foreach (var other in new[] { reopened, copy })
        {
            var again = other.Predict(queries);
            for (int i = 0; i < queries.Rows; i++)
            {
                AssertClose(batch[i], again[i]);
                AssertClose(model.Predict(queries.GetRow(i)).variance, other.Predict(queries.GetRow(i)).variance);
            }
        }
    }

    [Theory]
    [InlineData("standard")]
    [InlineData("variational")]
    [InlineData("variational, counts")]
    [InlineData("heteroscedastic")]
    [InlineData("student-t")]
    public void AModelThatHasPredicted_ForgetsTheFactorOfItsEarlierFit(string name)
    {
        var (x, y) = Observations();
        var (_, weaker) = Observations(amplitude: 0.5);
        var queries = Queries();
        var fresh = Create(name);
        fresh.Fit(x, weaker);
        var expected = fresh.Predict(queries);

        var refitted = Create(name);
        refitted.Fit(x, y);
        Assert.NotEqual(expected, refitted.Predict(queries));
        refitted.Fit(x, weaker);

        var reloaded = Create(name);
        reloaded.Fit(x, y);
        reloaded.Predict(queries);
        reloaded.Deserialize(fresh.Serialize());

        foreach (var model in new[] { refitted, reloaded })
        {
            var actual = model.Predict(queries);
            for (int i = 0; i < queries.Rows; i++)
            {
                AssertClose(expected[i], actual[i]);
                AssertClose(fresh.Predict(queries.GetRow(i)).variance, model.Predict(queries.GetRow(i)).variance);
            }
        }
    }

    [Fact]
    public void TwoObservations_MatchTheHandCalculation()
    {
        // K = [[a, b], [b, a]] with a = 1 + noise + jitter and b = exp(-1/2). The query halfway has the same kernel value
        // c = exp(-1/8) with both points, and K^-1 (1, 1) = (1, 1) / (a + b), so its mean is c (y0 + y1) / (a + b) and its
        // variance 1 - 2 c^2 / (a + b) + noise.
        var x = new Matrix<double>(2, 1);
        x[1, 0] = 1.0;
        var model = new StandardGaussianProcess<double>(new GaussianKernel<double>(sigma: 1.0), noiseVariance: 0.01);
        model.Fit(x, new Vector<double>(new[] { 1.0, 2.0 }));

        double a = 1.0 + 0.01 + 1e-6, b = Math.Exp(-0.5), c = Math.Exp(-0.125);
        var query = new Vector<double>(new[] { 0.5 });
        var (mean, variance) = model.Predict(query);
        AssertClose(c * 3.0 / (a + b), mean);
        AssertClose(1.0 - (2.0 * c * c / (a + b)) + 0.01, variance);

        var one = new Matrix<double>(1, 1);
        one[0, 0] = 0.5;
        AssertClose(mean, model.Predict(one)[0]);
    }

    [Theory]
    [InlineData(MatrixDecompositionType.Lu)]
    [InlineData(MatrixDecompositionType.Qr)]
    [InlineData(MatrixDecompositionType.Svd)]
    [InlineData(MatrixDecompositionType.Normal)]
    [InlineData(MatrixDecompositionType.Cramer)]
    public void EveryWayToFactor_GivesTheSamePredictions(MatrixDecompositionType decomposition)
    {
        var (x, y) = Observations();
        var kernel = new GaussianKernel<double>(sigma: 1.0);
        var reference = new StandardGaussianProcess<double>(kernel);
        var model = new StandardGaussianProcess<double>(kernel, decomposition);
        reference.Fit(x, y);
        model.Fit(x, y);

        var expected = reference.Predict(Queries()).ToArray();
        var actual = model.Predict(Queries()).ToArray();
        Assert.All(Enumerable.Range(0, expected.Length), i => Assert.Equal(expected[i], actual[i], 5));
    }

    [Theory]
    [InlineData("sparse")]
    [InlineData("sparse variational")]
    [InlineData("deep")]
    public void TheSameSeed_GivesTheSameModelTwice_AndIsSavedWithIt(string name)
    {
        var (x, y) = Observations();
        var queries = Queries();
        GaussianProcessBase<double> New()
        {
            var kernel = new GaussianKernel<double>(sigma: 1.0);
            return name switch
            {
                "sparse" => new SparseGaussianProcess<double>(kernel),
                "sparse variational" => new SparseVariationalGaussianProcess<double>(kernel, numInducingPoints: 4, maxIterations: 20),
                "deep" => new DeepGaussianProcess<double>(kernel, numLayers: 2, hiddenWidth: 2, numInducingPoints: 4),
                _ => throw new ArgumentOutOfRangeException(nameof(name)),
            };
        }

        GaussianProcessBase<double> Fitted(int seed)
        {
            var previous = LayerInitializationSeedScope.AmbientFallbackSeed;
            LayerInitializationSeedScope.AmbientFallbackSeed = seed;
            try
            {
                var model = New();
                model.Fit(x, y);
                return model;
            }
            finally
            {
                LayerInitializationSeedScope.AmbientFallbackSeed = previous;
            }
        }

        var first = Fitted(7);
        var second = Fitted(7);
        Assert.Equal(7, first.UsedSeed);
        Assert.Equal(first.Predict(queries).ToArray(), second.Predict(queries).ToArray());

        var reopened = New();
        reopened.Deserialize(first.Serialize());
        Assert.Equal(7, reopened.UsedSeed);

        // With no seed a random one is drawn and recorded, and it repeats the fit.
        var unseeded = New();
        unseeded.Fit(x, y);
        var repeated = Fitted(Assert.IsType<int>(unseeded.UsedSeed));
        Assert.Equal(unseeded.Predict(queries).ToArray(), repeated.Predict(queries).ToArray());
    }
}
