using System;
using System.Linq;
using System.Reflection;
using AiDotNet.GaussianProcesses;
using AiDotNet.Kernels;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.GaussianProcesses;

/// <summary>
/// The sparse process fitted with a noise of its own instead of the declared one and left the uncertainty of the inducing
/// values out of its variance; the variational process left the variance of the latent function out of its bound.
/// </summary>
public class SparsePosteriorTests
{
    private const double Noise = 0.2;

    private static (Matrix<double> X, Vector<double> Y) Observations()
    {
        var x = new Matrix<double>(9, 1);
        var y = new Vector<double>(9);
        for (int i = 0; i < 9; i++)
        {
            x[i, 0] = i;
            y[i] = Math.Sin(0.8 * i) + (i % 2 == 0 ? 0.2 : -0.2);
        }

        return (x, y);
    }

    /// <summary>With every row an inducing point, FITC is the exact process, whose mean and variance are known.</summary>
    [Fact]
    public void WithEveryRowAnInducingPointTheSparseProcessIsTheExactOne()
    {
        var kernel = new GaussianKernel<double>(1.0);
        var (x, y) = Observations();
        var model = new SparseGaussianProcess<double>(kernel, noiseVariance: Noise);
        model.Fit(x, y);

        double[,] factor = Cholesky(Covariance(kernel, x, Noise));
        foreach (double at in new[] { 0.0, 2.5, 4.0, 12.0 })
        {
            var point = new Vector<double>(new[] { at });
            double[] cross = Enumerable.Range(0, x.Rows).Select(i => kernel.Calculate(x.GetRow(i), point)).ToArray();
            double[] a = Forward(factor, cross), b = Forward(factor, y.ToArray());
            var (mean, variance) = model.Predict(point);
            Assert.Equal(a.Zip(b, (p, q) => p * q).Sum(), mean, 2);
            Assert.Equal(kernel.Calculate(point, point) - a.Sum(v => v * v) + Noise, variance, 2);
        }
    }

    [Fact]
    public void TheDeclaredNoiseReachesTheMean()
    {
        var kernel = new GaussianKernel<double>(1.0);
        var (x, y) = Observations();
        double Distance(double noise)
        {
            var model = new SparseGaussianProcess<double>(kernel, noiseVariance: noise);
            model.Fit(x, y);
            return Enumerable.Range(0, x.Rows).Sum(i => Math.Abs(model.Predict(x.GetRow(i)).mean - y[i]));
        }

        Assert.True(Distance(1.0) > 2 * Distance(0.001));
    }

    [Fact]
    public void AReopenedSparseProcessHasTheSameVariance()
    {
        var kernel = new GaussianKernel<double>(1.0);
        var (x, y) = Observations();
        var model = new SparseGaussianProcess<double>(kernel, noiseVariance: Noise);
        model.Fit(x, y);
        var reopened = new SparseGaussianProcess<double>(kernel, noiseVariance: Noise);
        reopened.Deserialize(model.Serialize());
        var point = new Vector<double>(new[] { 2.5 });
        Assert.Equal(model.Predict(point), reopened.Predict(point));
    }

    /// <summary>
    /// At the optimal q the bound is log N(y | 0, Qff + σ²I) − tr(Kff − Qff) / (2σ²) (Titsias 2009, eq. 9).
    /// </summary>
    [Fact]
    public void TheVariationalBoundIsTheOneOfTitsias()
    {
        var kernel = new GaussianKernel<double>(1.0);
        var (x, y) = Observations();
        var model = new SparseVariationalGaussianProcess<double>(kernel, numInducingPoints: 3, noiseVariance: Noise, maxIterations: 1);
        model.Fit(x, y);
        var inducing = Assert.IsType<Matrix<double>>(typeof(SparseVariationalGaussianProcess<double>)
            .GetField("_inducingPoints", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model));

        int n = x.Rows;
        double[,] kuu = Cholesky(Covariance(kernel, inducing, 1e-6));
        double[][] whitened = Enumerable.Range(0, n).Select(i => Forward(kuu, Enumerable.Range(0, inducing.Rows)
            .Select(z => kernel.Calculate(inducing.GetRow(z), x.GetRow(i))).ToArray())).ToArray();
        var covariance = new double[n, n];
        double missing = 0;
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
                covariance[i, j] = whitened[i].Zip(whitened[j], (p, q) => p * q).Sum() + (i == j ? Noise : 0);
            missing += kernel.Calculate(x.GetRow(i), x.GetRow(i)) - whitened[i].Sum(v => v * v);
        }

        double[,] factor = Cholesky(covariance);
        double fit = Forward(factor, y.ToArray()).Sum(v => v * v);
        double logDeterminant = 2 * Enumerable.Range(0, n).Sum(i => Math.Log(factor[i, i]));
        double bound = -0.5 * (fit + logDeterminant + n * Math.Log(2 * Math.PI)) - missing / (2 * Noise);
        Assert.Equal(bound, model.ComputeELBO(), 2);
    }

    private static double[,] Covariance(GaussianKernel<double> kernel, Matrix<double> x, double diagonal)
    {
        var k = new double[x.Rows, x.Rows];
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Rows; j++) k[i, j] = kernel.Calculate(x.GetRow(i), x.GetRow(j)) + (i == j ? diagonal : 0);
        return k;
    }

    private static double[,] Cholesky(double[,] a)
    {
        int n = a.GetLength(0);
        var l = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double sum = a[i, j];
                for (int k = 0; k < j; k++) sum -= l[i, k] * l[j, k];
                l[i, j] = i == j ? Math.Sqrt(sum) : sum / l[j, j];
            }
        }

        return l;
    }

    private static double[] Forward(double[,] l, double[] b)
    {
        var x = new double[b.Length];
        for (int i = 0; i < b.Length; i++)
        {
            double sum = b[i];
            for (int k = 0; k < i; k++) sum -= l[i, k] * x[k];
            x[i] = sum / l[i, i];
        }

        return x;
    }
}
