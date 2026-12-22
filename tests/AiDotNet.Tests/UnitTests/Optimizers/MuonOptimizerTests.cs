using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.UnitTests.Optimizers;

/// <summary>
/// Math checks for <see cref="MuonOptimizer{T, TInput, TOutput}"/>: the Newton-Schulz orthogonalization, the shape
/// routing between the orthogonalized and AdamW steps, the matrix step itself and option validation.
/// </summary>
public class MuonOptimizerTests
{
    /// <summary>One tape step on a copy of the matrix <paramref name="w"/>.</summary>
    private static Tensor<double> StepOn(
        MuonOptimizer<double, Tensor<double>, Tensor<double>> optimizer, Tensor<double> w, Tensor<double> gradient)
    {
        var parameter = w.Clone();
        optimizer.Step(new TapeStepContext<double>(
            new[] { parameter }, new Dictionary<Tensor<double>, Tensor<double>> { [parameter] = gradient }, 0.0));
        return parameter;
    }

    private static Tensor<double> RandomMatrix(int rows, int cols, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(new[] { rows, cols });
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                t[i, j] = rng.NextDouble() * 2.0 - 1.0;
        return t;
    }

    // Gram matrix of the wide orientation: X X^T for a wide X, X^T X for a tall one, so it is the identity for a
    // matrix with orthonormal rows (wide) or columns (tall).
    private static double[,] SmallGram(Tensor<double> x)
    {
        int m = x.Shape[0], n = x.Shape[1];
        int k = Math.Min(m, n);
        var gram = new double[k, k];
        for (int a = 0; a < k; a++)
            for (int b = 0; b < k; b++)
            {
                double s = 0;
                if (m <= n) for (int j = 0; j < n; j++) s += x[a, j] * x[b, j];
                else for (int i = 0; i < m; i++) s += x[i, a] * x[i, b];
                gram[a, b] = s;
            }
        return gram;
    }

    [Theory]
    [InlineData(6, 6)]
    [InlineData(4, 9)]
    [InlineData(9, 4)]
    public void NewtonSchulz_CubicIteration_ConvergesToOrthogonalPolarFactor(int rows, int cols)
    {
        // The cubic iteration (a, b, c) = (1.5, -0.5, 0) converges to the exact polar factor U V^T, so after enough
        // steps the small Gram matrix is the identity.
        var g = RandomMatrix(rows, cols, seed: 17 + rows * 31 + cols);
        var x = MuonOptimizer<double, Tensor<double>, Tensor<double>>.OrthogonalizeNewtonSchulz(
            AiDotNetEngine.Current, g, steps: 60, a: 1.5, b: -0.5, c: 0.0, epsilon: 1e-12);

        Assert.Equal(new[] { rows, cols }, x.Shape.ToArray());
        var gram = SmallGram(x);
        for (int a = 0; a < gram.GetLength(0); a++)
            for (int b = 0; b < gram.GetLength(1); b++)
                Assert.True(Math.Abs(gram[a, b] - (a == b ? 1.0 : 0.0)) < 1e-6,
                    $"Gram[{a},{b}] = {gram[a, b]} is not the identity after cubic Newton-Schulz.");

        // The polar factor keeps the input's singular vectors: <G, X> = sum of singular values > 0, and X G^T is
        // symmetric positive semi-definite for a wide G (G^T X for a tall one).
        double inner = 0;
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                inner += g[i, j] * x[i, j];
        Assert.True(inner > 0);
    }

    [Fact]
    public void NewtonSchulz_DefaultQuinticCoefficients_BoundSingularValuesNearOne()
    {
        // The tuned quintic coefficients trade exactness for speed: singular values land in roughly [0.68, 1.13]
        // rather than exactly 1 (Jordan et al.), so the Gram matrix's diagonal sits in [0.4, 1.4] and its
        // off-diagonal stays small relative to it.
        var opts = new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>>();
        var g = RandomMatrix(8, 16, seed: 5);
        var x = MuonOptimizer<double, Tensor<double>, Tensor<double>>.OrthogonalizeNewtonSchulz(
            AiDotNetEngine.Current, g, opts.NewtonSchulzSteps, opts.NewtonSchulzA, opts.NewtonSchulzB, opts.NewtonSchulzC,
            opts.Epsilon);
        var gram = SmallGram(x);

        // Eigenvalues of the Gram matrix are the squared singular values. Power iteration gives the largest, and
        // power iteration on (2 I - Gram) gives the smallest.
        double maxEig = LargestEigenvalue(gram, shift: 0.0);
        double minEig = 2.0 - LargestEigenvalue(gram, shift: 2.0);
        Assert.InRange(maxEig, 0.4, 1.4);
        Assert.InRange(minEig, 0.4, 1.4);
    }

    private static double LargestEigenvalue(double[,] symmetric, double shift)
    {
        int k = symmetric.GetLength(0);
        var v = new double[k];
        for (int i = 0; i < k; i++) v[i] = 1.0 + 0.1 * i;
        double lambda = 0;
        for (int iter = 0; iter < 2000; iter++)
        {
            var w = new double[k];
            for (int a = 0; a < k; a++)
            {
                double s = 0;
                for (int b = 0; b < k; b++)
                    s += (shift == 0.0 ? symmetric[a, b] : (a == b ? shift : 0.0) - symmetric[a, b]) * v[b];
                w[a] = s;
            }
            double norm = Math.Sqrt(w.Sum(x => x * x));
            double dot = 0;
            for (int a = 0; a < k; a++) dot += v[a] * w[a];
            double vv = v.Sum(x => x * x);
            lambda = dot / vv;
            for (int a = 0; a < k; a++) v[a] = w[a] / norm;
        }
        return lambda;
    }

    [Fact]
    public void NewtonSchulz_IsScaleInvariant()
    {
        var g = RandomMatrix(5, 7, seed: 3);
        var scaled = AiDotNetEngine.Current.TensorMultiplyScalar(g, 1000.0);
        var a = MuonOptimizer<double, Tensor<double>, Tensor<double>>.OrthogonalizeNewtonSchulz(
            AiDotNetEngine.Current, g, 5, 3.4445, -4.7750, 2.0315, 1e-12);
        var b = MuonOptimizer<double, Tensor<double>, Tensor<double>>.OrthogonalizeNewtonSchulz(
            AiDotNetEngine.Current, scaled, 5, 3.4445, -4.7750, 2.0315, 1e-12);
        for (int i = 0; i < a.Length; i++)
            Assert.Equal(a.GetFlat(i), b.GetFlat(i), 9);
    }

    [Fact]
    public void ShouldOrthogonalizeShape_RoutesVectorsAndOversizedMatricesToAdamW()
    {
        var opt = new MuonOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxOrthogonalizedVocabDim = 64 });

        Assert.False(opt.ShouldOrthogonalizeShape(new[] { 16 }));
        Assert.False(opt.ShouldOrthogonalizeShape(new[] { 1, 16 }));
        Assert.True(opt.ShouldOrthogonalizeShape(new[] { 8, 16 }));
        Assert.True(opt.ShouldOrthogonalizeShape(new[] { 4, 2, 3, 3 }));
        Assert.False(opt.ShouldOrthogonalizeShape(new[] { 65, 8 }));
        Assert.False(opt.ShouldOrthogonalizeShape(new[] { 2, 8, 3, 3 }));
    }

    [Fact]
    public void MatrixStep_FirstStepEqualsRmsScaledOrthogonalizedGradient()
    {
        const double lr = 0.01;
        var options = new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = lr,
            WeightDecay = 0.0,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
        };
        var opt = new MuonOptimizer<double, Tensor<double>, Tensor<double>>(null, options);

        var w = RandomMatrix(4, 6, seed: 11);
        var g = RandomMatrix(4, 6, seed: 12);
        var updated = StepOn(opt, w, g);

        // First step from zero momentum: M = G and the Nesterov look-ahead G + mu M = (1 + mu) G, which normalizes to
        // the same direction as G, so the step is lr * 0.2 * sqrt(max(m, n)) * NS(G).
        var ns = MuonOptimizer<double, Tensor<double>, Tensor<double>>.OrthogonalizeNewtonSchulz(
            AiDotNetEngine.Current, g, options.NewtonSchulzSteps, options.NewtonSchulzA, options.NewtonSchulzB,
            options.NewtonSchulzC, options.Epsilon);
        double scale = lr * 0.2 * Math.Sqrt(6);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 6; j++)
                Assert.Equal(w[i, j] - scale * ns[i, j], updated[i, j], 6);
    }

    [Fact]
    public void MatrixStep_AppliesDecoupledWeightDecay()
    {
        var w = RandomMatrix(3, 3, seed: 21);
        var zeroGrad = new Tensor<double>(new[] { 3, 3 });
        var opt = new MuonOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.1,
                WeightDecay = 0.5,
                UseAdaptiveLearningRate = false,
            });

        var updated = StepOn(opt, w, zeroGrad);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                Assert.Equal(w[i, j] * (1.0 - 0.1 * 0.5), updated[i, j], 9);
    }

    [Fact]
    public void Options_Validate_RejectsOutOfRangeValues()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>> { Momentum = 1.0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>> { NewtonSchulzSteps = 0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>> { WeightDecay = double.NaN }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new MuonOptimizer<double, Tensor<double>, Tensor<double>>(
                null, new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>> { RmsScaleFactor = 0.0 }));

        var copy = new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>>(
            new MuonOptimizerOptions<double, Tensor<double>, Tensor<double>> { Momentum = 0.9, NewtonSchulzSteps = 3 });
        Assert.Equal(0.9, copy.Momentum);
        Assert.Equal(3, copy.NewtonSchulzSteps);
    }

    /// <summary>
    /// The batched Newton-Schulz the step uses for same-shape matrices is the per-matrix iteration on every slice: each
    /// slice normalized by its own norm (the slices here differ in scale by 100x), the same polynomial steps.
    /// </summary>
    [Fact]
    public void BatchedNewtonSchulz_MatchesPerMatrix()
    {
        var engine = new CpuEngine();
        const double a = 3.4445, b = -4.7750, c = 2.0315, eps = 1e-7;
        var slices = new[] { RandomMatrix(6, 10, 1), RandomMatrix(6, 10, 2), RandomMatrix(6, 10, 3) };
        for (int i = 0; i < slices[1].Length; i++) slices[1].SetFlat(i, slices[1].GetFlat(i) * 100.0);

        var batched = MuonOptimizer<double, Tensor<double>, Tensor<double>>.OrthogonalizeNewtonSchulzBatched(
            engine, engine.TensorStack(slices, 0), 5, a, b, c, eps);
        Assert.Equal(new[] { 3, 6, 10 }, batched.Shape.ToArray());
        var unstacked = engine.TensorUnstack(batched, 0);
        for (int k = 0; k < slices.Length; k++)
        {
            var single = MuonOptimizer<double, Tensor<double>, Tensor<double>>.OrthogonalizeNewtonSchulz(
                engine, slices[k], 5, a, b, c, eps);
            for (int i = 0; i < single.Length; i++)
                Assert.Equal(single.GetFlat(i), unstacked[k].GetFlat(i), 10);
        }
    }
}
