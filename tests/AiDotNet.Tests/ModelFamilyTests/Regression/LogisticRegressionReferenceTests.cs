using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Newtonsoft.Json.Linq;
using Xunit;
using RowData = AiDotNet.Models.Inputs.TrainingRowData<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Logistic regression against scikit-learn 1.10 (scripts/reference-fixtures/logistic.py), and what it does on its own:
/// solvers, bounds, a decision threshold, progress reports, saving and the builder.
/// </summary>
public class LogisticRegressionReferenceTests
{
    private static readonly Lazy<JsonElement> Reference = new(() =>
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            "ModelFamilyTests/Regression/ReferenceData/logistic.json")));
        return document.RootElement.Clone();
    });

    public static IEnumerable<object[]> Cases()
        => Enumerable.Range(0, Reference.Value.GetProperty("cases").GetArrayLength()).Select(i => new object[] { i });

    private static double[] Numbers(JsonElement array) => array.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double[][] Rows(JsonElement array) => array.EnumerateArray().Select(Numbers).ToArray();

    private static Matrix<double> ToMatrix(double[][] rows)
    {
        var x = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++) x[i, j] = rows[i][j];
        }

        return x;
    }

    private static void Close(double expected, double actual, double tolerance, string what)
        => Assert.True(
            Math.Abs(expected - actual) <= tolerance * Math.Max(1.0, Math.Abs(expected)),
            $"{what}: expected {expected:R}, got {actual:R}.");

    private static (Matrix<double> X, Vector<double> Y) Data(string name)
    {
        var data = Reference.Value.GetProperty("datasets").GetProperty(name);
        return (ToMatrix(Rows(data.GetProperty("x"))), new Vector<double>(Numbers(data.GetProperty("y"))));
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Fit_MatchesScikitLearn(int index)
    {
        var expected = Reference.Value.GetProperty("cases")[index];
        string name = expected.GetProperty("dataset").GetString() ?? string.Empty;
        var data = Reference.Value.GetProperty("datasets").GetProperty(name);
        var (x, y) = Data(name);
        var options = new LogisticRegressionOptions<double>
        {
            Alpha = expected.GetProperty("alpha").GetDouble(),
            L1Ratio = expected.GetProperty("l1Ratio").GetDouble(),
            UseIntercept = expected.GetProperty("intercept").GetBoolean(),
            Tolerance = 1e-11,
            MaxIterations = 5000,
        };
        string classWeight = expected.GetProperty("classWeight").GetString() ?? string.Empty;
        if (classWeight == "balanced") options.ClassWeightMode = ClassWeightMode.Balanced;
        if (classWeight == "custom")
        {
            options.ClassWeightMode = ClassWeightMode.Custom;
            double[] given = Numbers(data.GetProperty("classWeights"));
            double[] labels = y.Distinct().OrderBy(v => v).ToArray();
            options.ClassWeights = labels.Select((label, c) => (label, c)).ToDictionary(p => p.label, p => given[p.c]);
        }

        var model = new LogisticRegression<double>(options);
        if (expected.GetProperty("weighted").GetBoolean())
            model.Train(x, y, new Vector<double>(Numbers(data.GetProperty("weights"))));
        else
            model.Train(x, y);

        Assert.True(model.Converged);
        double[][] coefficients = Rows(expected.GetProperty("coefficients"));
        double[] intercepts = Numbers(expected.GetProperty("intercepts"));
        Assert.Equal(coefficients.Length, model.ClassCoefficients.Rows);

        // Where several solutions are equally good, only what they predict can be compared.
        if (expected.GetProperty("unique").GetBoolean())
        {
            for (int c = 0; c < coefficients.Length; c++)
            {
                for (int j = 0; j < x.Columns; j++)
                    Close(coefficients[c][j], model.ClassCoefficients[c, j], 1e-7, $"Coefficient {c},{j}");
            }

            // Adding one number to every class's intercept changes nothing; this model reports them with mean zero.
            double shift = intercepts.Length > 1 ? intercepts.Average() : 0.0;
            for (int c = 0; c < intercepts.Length; c++)
                Close(intercepts[c] - shift, model.ClassIntercepts[c], 1e-7, $"Intercept {c}");
        }

        double[][] probabilities = Rows(expected.GetProperty("probabilities"));
        double[] predicted = Numbers(expected.GetProperty("labels"));
        var ownProbabilities = model.PredictProbabilities(x);
        var ownLabels = model.Predict(x);
        for (int i = 0; i < probabilities.Length; i++)
        {
            for (int c = 0; c < probabilities[i].Length; c++)
                Close(probabilities[i][c], ownProbabilities[i, c], 1e-7, $"Probability {i},{c}");
            Assert.Equal(predicted[i], ownLabels[i]);
        }
    }

    [Theory]
    [InlineData(LogisticSolverType.Lbfgs, 0.0)]
    [InlineData(LogisticSolverType.NewtonCholesky, 0.0)]
    [InlineData(LogisticSolverType.CoordinateDescent, 0.0)]
    [InlineData(LogisticSolverType.CoordinateDescent, 0.5)]
    [InlineData(LogisticSolverType.Sag, 0.0)]
    [InlineData(LogisticSolverType.Saga, 0.0)]
    [InlineData(LogisticSolverType.Saga, 0.5)]
    public void EverySolver_ReachesTheSameMinimum_AndReportsTheSearch(LogisticSolverType solver, double l1Ratio)
    {
        foreach (string name in new[] { "uncentred", "threeClass" })
        {
            var (x, y) = Data(name);
            var exact = new LogisticRegression<double>(
                new LogisticRegressionOptions<double> { L1Ratio = l1Ratio, Tolerance = 1e-11, MaxIterations = 1000 });
            exact.Train(x, y);
            var options = new LogisticRegressionOptions<double>
            {
                L1Ratio = l1Ratio, SolverType = solver, Tolerance = 1e-8, MaxIterations = 20000,
            };
            var model = new LogisticRegression<double>(options);
            Assert.Null(model.IterationCount);
            Assert.Null(model.StopReason);
            Assert.Null(model.ObjectiveHistory);

            model.Train(x, y);

            Assert.Equal(solver, model.SolverUsed);
            Assert.True(model.Converged);
            Assert.Equal(SolverStopReason.Converged, model.StopReason);
            Assert.Null(model.StopMessage);
            var history = model.ObjectiveHistory ?? throw new InvalidOperationException("No history was kept.");
            Assert.Equal(model.IterationCount + 1, history.Length);
            Assert.True(history[history.Length - 1] < history[0]);
            Assert.Equal(solver is LogisticSolverType.Sag or LogisticSolverType.Saga, model.UsedSeed.HasValue);
            Assert.Null(options.Seed);
            for (int c = 0; c < exact.ClassCoefficients.Rows; c++)
            {
                for (int j = 0; j < x.Columns; j++)
                    Close(exact.ClassCoefficients[c, j], model.ClassCoefficients[c, j], 1e-4, $"{name} coefficient {c},{j}");
            }
        }
    }

    [Theory]
    [InlineData(LogisticSolverType.Sag)]
    [InlineData(LogisticSolverType.Saga)]
    public void WithoutASeed_EveryFitDrawsOne_AndTheModelRecordsIt(LogisticSolverType solver)
    {
        // A few passes only, so that the order of the rows still shows in the coefficients.
        LogisticRegressionOptions<double> New(int? seed) => new() { SolverType = solver, MaxIterations = 3, Tolerance = 1e-12, Seed = seed };
        static string Values(ModelOptions options) => string.Join("; ", options.GetType().GetProperties()
            .Where(property => property.CanRead && property.GetIndexParameters().Length == 0)
            .OrderBy(property => property.Name, StringComparer.Ordinal)
            .Select(property => $"{property.Name}={property.GetValue(options)}"));

        var (x, y) = Data("threeClass");
        var options = New(null);
        string before = Values(options);
        var model = new LogisticRegression<double>(options);
        Assert.Null(model.UsedSeed);
        model.Train(x, y);
        int? first = model.UsedSeed;
        Assert.NotNull(first);
        var again = new LogisticRegression<double>(New(first));
        again.Train(x, y);
        Assert.Equal(first, again.UsedSeed);
        Assert.Equal(model.PredictProbabilities(x).ToArray(), again.PredictProbabilities(x).ToArray());
        var loaded = new LogisticRegression<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(first, loaded.UsedSeed);

        model.Train(x, y);
        Assert.NotNull(model.UsedSeed);
        Assert.NotEqual(first, model.UsedSeed);
        Assert.NotEqual(again.PredictProbabilities(x).ToArray(), model.PredictProbabilities(x).ToArray());
        Assert.Equal(before, Values(options));
    }

    [Fact]
    public void CopyingOptions_PreservesSettingsAndSeparatesMutableContainers()
    {
        Assert.Throws<ArgumentNullException>(() => new LogisticRegressionOptions<double>(null!));
        var original = new LogisticRegressionOptions<double>
        {
            Seed = 17, UseIntercept = false,
            DecompositionMethod = new AiDotNet.DecompositionMethods.MatrixDecomposition.LuDecomposition<double>(
                new Matrix<double>(new double[,] { { 1.0 } })),
            Alpha = 3, L1Ratio = 0.25, PenaltyFactors = new[] { 2.0 },
            LowerBounds = new[] { -1.0 }, UpperBounds = new[] { 1.0 }, DecisionThreshold = 0.75,
            ClassWeightMode = ClassWeightMode.Custom, ClassWeights = new Dictionary<double, double> { [1] = 3 },
            MaxIterations = 5, LearningRate = 0.2, Tolerance = 0.01, SolverType = LogisticSolverType.Custom, Solver = new OwnSolver(),
        };
        var copy = new LogisticRegressionOptions<double>(original);
        Assert.Equal(original.Seed, copy.Seed);
        Assert.False(copy.UseIntercept);
        Assert.Same(original.DecompositionMethod, copy.DecompositionMethod);
        Assert.Equal(original.Alpha, copy.Alpha);
        Assert.Equal(original.L1Ratio, copy.L1Ratio);
        Assert.Equal(original.DecisionThreshold, copy.DecisionThreshold);
        Assert.Equal(original.MaxIterations, copy.MaxIterations);
        Assert.Equal(original.LearningRate, copy.LearningRate);
        Assert.Equal(original.Tolerance, copy.Tolerance);
        Assert.Equal(original.SolverType, copy.SolverType);
        Assert.Same(original.Solver, copy.Solver);
        Assert.Equal(original.ClassWeightMode, copy.ClassWeightMode);
        Assert.Equal(original.ClassWeights, copy.ClassWeights);
        Assert.Equal(original.PenaltyFactors, copy.PenaltyFactors);
        Assert.Equal(original.LowerBounds, copy.LowerBounds);
        Assert.Equal(original.UpperBounds, copy.UpperBounds);
        copy.ClassWeights![1] = 4;
        copy.PenaltyFactors![0] = 7;
        copy.LowerBounds![0] = -2;
        copy.UpperBounds![0] = 2;
        Assert.Equal(3.0, original.ClassWeights[1]);
        Assert.Equal(2.0, original.PenaltyFactors[0]);
        Assert.Equal(-1.0, original.LowerBounds[0]);
        Assert.Equal(1.0, original.UpperBounds[0]);
    }

    [Theory]
    [InlineData(0.0, 1.0)]
    [InlineData(1.0, 1e160)]
    public void NonFiniteScaledPenalty_IsRejectedBeforeOptimization(double l1Ratio, double strength)
    {
        var model = new LogisticRegression<double>(new LogisticRegressionOptions<double> { Alpha = strength, L1Ratio = l1Ratio });
        var x = new Matrix<double>(new double[,] { { -1e-160 }, { 1e-160 } });
        var error = Assert.Throws<ArgumentException>(() => model.Train(x, new Vector<double>(new[] { 0.0, 1.0 })));
        Assert.Contains("scaled penalty", error.Message);
        Assert.Null(model.IterationCount);
    }

    [Theory]
    [InlineData(0.0, 1e-8, 1e-8)]
    [InlineData(-1e-8, 0.0, 0.0)]
    public void Lbfgs_UsesTheGradientAtANarrowBound(double lower, double upper, double expected)
    {
        var model = new LogisticRegression<double>(new LogisticRegressionOptions<double>
        {
            SolverType = LogisticSolverType.Lbfgs, LowerBounds = new[] { lower }, UpperBounds = new[] { upper },
        });
        model.Train(new Matrix<double>(new double[,] { { -1 }, { 1 } }), new Vector<double>(new[] { 0.0, 1.0 }));
        Assert.True(model.Converged);
        Assert.Equal(SolverStopReason.Converged, model.StopReason);
        Assert.Equal(expected, model.ClassCoefficients[0, 0]);
        Assert.Equal(expected == 0.0 ? 0 : 1, model.IterationCount);
    }

    [Theory]
    [InlineData(LogisticSolverType.Sag)]
    [InlineData(LogisticSolverType.Saga)]
    public void UsedSeed_DescribesOnlyTheLastFitsRandomDraws(LogisticSolverType solver)
    {
        var options = new LogisticRegressionOptions<double> { SolverType = solver, Seed = 17 };
        var model = new LogisticRegression<double>(options);
        var report = (IRecordsUsedSeed)model;
        var x = new Matrix<double>(new double[,] { { -1 }, { 1 } });
        var y = new Vector<double>(new[] { 0.0, 1.0 });
        model.Train(x, y);
        Assert.True(model.IterationCount > 0);
        Assert.Equal(17, report.UsedSeed);

        // At the balanced, zero-feature optimum there is no first stochastic pass.
        model.Train(new Matrix<double>(2, 1), y);
        Assert.Equal(0, model.IterationCount);
        Assert.Null(report.UsedSeed);

        model.Train(x, y);
        Assert.Equal(17, report.UsedSeed);
        options.SolverType = LogisticSolverType.Lbfgs;
        model.Train(x, y);
        Assert.Null(report.UsedSeed);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void OverflowedScores_KeepProbabilitiesNormalized(int classes)
    {
        var model = new LogisticRegression<double>(new LogisticRegressionOptions<double>
        {
            UseIntercept = false, DecisionThreshold = classes == 2 ? 0.8 : 0.5,
            LowerBounds = new[] { 2.0 }, UpperBounds = new[] { 2.0 },
        });
        model.Train(new Matrix<double>(classes, 1), new Vector<double>(Enumerable.Range(0, classes).Select(i => (double)i).ToArray()));
        var x = new Matrix<double>(new double[,] { { double.MaxValue }, { -double.MaxValue } });
        var scores = model.DecisionFunction(x);
        Assert.Equal(double.PositiveInfinity, scores[0, 0]);
        Assert.Equal(double.NegativeInfinity, scores[1, 0]);
        var probabilities = model.PredictProbabilities(x);
        if (classes == 2)
        {
            Assert.Equal(1.0, probabilities[0, 1]);
            Assert.Equal(0.0, probabilities[1, 1]);
            Assert.Equal(new[] { 1.0, 0.0 }, model.Predict(x).ToArray());
        }
        for (int row = 0; row < x.Rows; row++)
        {
            double total = 0;
            for (int c = 0; c < classes; c++)
            {
                if (classes == 3) Assert.Equal(1.0 / 3, probabilities[row, c]);
                total += probabilities[row, c];
            }
            Assert.Equal(1.0, total, 14);
        }
    }

    [Fact]
    public void OverflowedScores_ConcentrateOnTheOnlyInfiniteMaximum()
    {
        var model = new LogisticRegression<double>(new LogisticRegressionOptions<double> { Alpha = 0.01 });
        model.Train(new Matrix<double>(new double[,] { { -1 }, { 0 }, { 1 } }), new Vector<double>(new[] { 0.0, 1.0, 2.0 }));
        var x = new Matrix<double>(new double[,] { { double.MaxValue } });
        var scores = model.DecisionFunction(x);
        Assert.Equal(double.NegativeInfinity, scores[0, 0]);
        Assert.Equal(double.PositiveInfinity, scores[0, 2]);
        var probabilities = model.PredictProbabilities(x);
        Assert.Equal(0.0, probabilities[0, 0]);
        Assert.Equal(0.0, probabilities[0, 1]);
        Assert.Equal(1.0, probabilities[0, 2]);
    }

    [Fact]
    public void AnEarlyStop_IsReported()
    {
        var (x, y) = Data("threeClass");
        var model = new LogisticRegression<double>(
            new LogisticRegressionOptions<double> { MaxIterations = 1, Tolerance = 1e-12 });
        model.Train(x, y);
        Assert.False(model.Converged);
        Assert.Equal(1, model.IterationCount);
        Assert.Equal(SolverStopReason.IterationLimit, model.StopReason);
    }

    [Theory]
    [InlineData(LogisticSolverType.Lbfgs, true, false)]
    [InlineData(LogisticSolverType.NewtonCholesky, true, false)]
    [InlineData(LogisticSolverType.NewtonCholesky, false, true)]
    [InlineData(LogisticSolverType.Sag, true, false)]
    [InlineData(LogisticSolverType.Sag, false, true)]
    public void ASolverThatCannotDoIt_NamesTheOnesThatCan(LogisticSolverType solver, bool l1, bool bounds)
    {
        var (x, y) = Data("uncentred");
        var options = new LogisticRegressionOptions<double> { SolverType = solver, L1Ratio = l1 ? 1.0 : 0.0 };
        if (bounds) options.LowerBounds = new double[x.Columns];
        var error = Assert.Throws<NotSupportedException>(() => new LogisticRegression<double>(options).Train(x, y));
        Assert.Contains("CoordinateDescent", error.Message, StringComparison.Ordinal);
        Assert.Contains("Saga", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(LogisticSolverType.Auto)]
    [InlineData(LogisticSolverType.Lbfgs)]
    [InlineData(LogisticSolverType.CoordinateDescent)]
    [InlineData(LogisticSolverType.Saga)]
    public void Bounds_HoldAndTheFreeCoefficientsAreOptimal(LogisticSolverType solver)
    {
        var (x, y) = Data("threeClass");
        var free = new LogisticRegression<double>();
        free.Train(x, y);
        var options = new LogisticRegressionOptions<double>
        {
            SolverType = solver, Tolerance = 1e-8, MaxIterations = 20000,
            LowerBounds = Enumerable.Repeat(-0.1, x.Columns).ToArray(),
            UpperBounds = Enumerable.Repeat(0.2, x.Columns).ToArray(),
        };
        var model = new LogisticRegression<double>(options);
        model.Train(x, y);

        Assert.True(model.Converged);
        Assert.Contains(DoubleArrays.From(free.ClassCoefficients), v => v < -0.1 || v > 0.2);
        Assert.All(DoubleArrays.From(model.ClassCoefficients), v => Assert.InRange(v, -0.1, 0.2));
        var other = new LogisticRegression<double>(new LogisticRegressionOptions<double>
        {
            SolverType = LogisticSolverType.CoordinateDescent, Tolerance = 1e-10, MaxIterations = 1000,
            LowerBounds = options.LowerBounds, UpperBounds = options.UpperBounds,
        });
        other.Train(x, y);
        double[] expected = DoubleArrays.From(other.ClassCoefficients), actual = DoubleArrays.From(model.ClassCoefficients);
        for (int u = 0; u < expected.Length; u++) Close(expected[u], actual[u], 1e-4, $"Coefficient {u}");
    }

    [Fact]
    public void PenaltyFactors_ScaleThePenaltyOfTheirFeature()
    {
        // A factor f on a column acts like dividing the column by sqrt(f) under the plain penalty.
        var (x, y) = Data("uncentred");
        var factors = new[] { 1.0, 4.0, 0.25 };
        var scaled = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++) scaled[i, j] = x[i, j] / Math.Sqrt(factors[j]);
        }

        var own = new LogisticRegression<double>(
            new LogisticRegressionOptions<double> { PenaltyFactors = factors, Tolerance = 1e-11 });
        own.Train(x, y);
        var plain = new LogisticRegression<double>(new LogisticRegressionOptions<double> { Tolerance = 1e-11 });
        plain.Train(scaled, y);

        for (int j = 0; j < x.Columns; j++)
            Close(plain.Coefficients[j] / Math.Sqrt(factors[j]), own.Coefficients[j], 1e-8, $"Coefficient {j}");
    }

    [Fact]
    public void DecisionThreshold_MovesTheBoundary_AndNeedsTwoClasses()
    {
        var (x, y) = Data("uncentred");
        double[] labels = y.Distinct().OrderBy(v => v).ToArray();
        foreach (double threshold in new[] { 0.2, 0.8 })
        {
            var model = new LogisticRegression<double>(
                new LogisticRegressionOptions<double> { DecisionThreshold = threshold });
            model.Train(x, y);
            var probabilities = model.PredictProbabilities(x);
            var predicted = model.Predict(x);
            for (int i = 0; i < x.Rows; i++)
                Assert.Equal(labels[probabilities[i, 1] >= threshold ? 1 : 0], predicted[i]);
            Assert.Contains(
                Enumerable.Range(0, x.Rows), i => probabilities[i, 1] >= threshold != probabilities[i, 1] > 0.5);
        }

        var (x3, y3) = Data("threeClass");
        Assert.Throws<InvalidOperationException>(() => new LogisticRegression<double>(
            new LogisticRegressionOptions<double> { DecisionThreshold = 0.3 }).Train(x3, y3));
    }

    // Proximal gradient descent, which handles an L1 penalty and bounds and reports what it is told to.
    private class OwnSolver : IFunctionOptimizer<double>
    {
        public Vector<double> Minimize(
            Vector<double> initialParameters, Func<Vector<double>, (double objective, Vector<double> gradient)> objectiveAndGradient,
            int maxIterations, double tolerance)
            => Descend(initialParameters, objectiveAndGradient, new Vector<double>(initialParameters.Length), null, null, maxIterations);

        protected static Vector<double> Descend(
            Vector<double> start, Func<Vector<double>, (double objective, Vector<double> gradient)> smooth,
            Vector<double> l1, Vector<double>? lower, Vector<double>? upper, int steps,
            Func<int, double, bool>? onIteration = null)
        {
            var point = start.Clone();
            for (int step = 0; step < steps; step++)
            {
                var gradient = smooth(point).gradient;
                for (int u = 0; u < point.Length; u++)
                {
                    double moved = point[u] - 0.5 * gradient[u];
                    double shrunk = Math.Sign(moved) * Math.Max(0.0, Math.Abs(moved) - 0.5 * l1[u]);
                    point[u] = Math.Min(upper?[u] ?? double.MaxValue, Math.Max(lower?[u] ?? double.MinValue, shrunk));
                }

                if (onIteration is null) continue;
                double penalty = Enumerable.Range(0, point.Length).Sum(u => l1[u] * Math.Abs(point[u]));
                if (!onIteration(step, smooth(point).objective + penalty)) break;
            }

            return point;
        }
    }

    private sealed class OwnConstrainedSolver : OwnSolver, IConstrainedFunctionOptimizer<double>
    {
        public bool SupportsL1Penalty { get; set; } = true;

        public bool SupportsBounds { get; set; } = true;

        public bool? Claim { get; set; } = true;

        public FunctionMinimizationResult<double> Minimize(
            Vector<double> initialParameters,
            Func<Vector<double>, (double objective, Vector<double> gradient)> smoothObjectiveAndGradient,
            Vector<double> l1Penalties, Vector<double>? lowerBounds, Vector<double>? upperBounds, int maxIterations, double tolerance,
            Func<int, double, bool>? onIteration = null)
        {
            int stoppedAfter = 0;
            bool Watch(int iteration, double objective)
            {
                if (onIteration is null || onIteration(iteration, objective)) return true;
                stoppedAfter = iteration + 1;
                return false;
            }

            var found = Descend(
                initialParameters, smoothObjectiveAndGradient, l1Penalties, lowerBounds, upperBounds, maxIterations,
                onIteration is null ? null : Watch);
            return stoppedAfter > 0
                ? new(found, stoppedAfter, stopReason: SolverStopReason.StoppedByCallback)
                : new(
                    found, iterations: 42, converged: Claim, stopReason: SolverStopReason.SolverSpecific,
                    stopMessage: "Took every step.", objectiveHistory: new Vector<double>(new[] { 3.0, 2.0 }));
        }
    }

    [Fact]
    public void AnOwnSolver_HandlesWhatItDeclares_AndItsReportIsKept()
    {
        var (x, y) = Data("uncentred");
        LogisticRegressionOptions<double> Options(IFunctionOptimizer<double>? solver) => new()
        {
            Solver = solver, L1Ratio = 0.5, UpperBounds = new[] { 0.05, 0.5, 0.5 }, MaxIterations = solver is null ? 1000 : 50_000, Tolerance = 1e-7,
        };
        var builtIn = new LogisticRegression<double>(Options(null));
        builtIn.Train(x, y);
        var own = new LogisticRegression<double>(Options(new OwnConstrainedSolver()));
        own.Train(x, y);

        Assert.Equal(LogisticSolverType.Custom, own.SolverUsed);
        Assert.True(own.Converged);
        Assert.Equal(42, own.IterationCount);
        Assert.Equal(SolverStopReason.SolverSpecific, own.StopReason);
        Assert.Equal("Took every step.", own.StopMessage);
        Assert.Equal(new[] { 3.0, 2.0 }, own.ObjectiveHistory?.ToArray());
        for (int j = 0; j < x.Columns; j++) Close(builtIn.Coefficients[j], own.Coefficients[j], 1e-4, $"Coefficient {j}");

        foreach (IFunctionOptimizer<double> unable in new IFunctionOptimizer<double>[]
                 {
                     new OwnSolver(), new OwnConstrainedSolver { SupportsL1Penalty = false },
                     new OwnConstrainedSolver { SupportsBounds = false },
                 })
        {
            var error = Assert.Throws<NotSupportedException>(() => new LogisticRegression<double>(Options(unable)).Train(x, y));
            Assert.Contains("IConstrainedFunctionOptimizer", error.Message, StringComparison.Ordinal);
        }
    }

    [Theory]
    [InlineData(LogisticSolverType.Lbfgs)]
    [InlineData(LogisticSolverType.NewtonCholesky)]
    [InlineData(LogisticSolverType.CoordinateDescent)]
    [InlineData(LogisticSolverType.Sag)]
    [InlineData(LogisticSolverType.Saga)]
    [InlineData(LogisticSolverType.Custom)]
    public void ACallback_SeesEveryIteration_AndCanStopTheSolver(LogisticSolverType solver)
    {
        var (x, y) = Data("threeClass");
        var seen = new List<double>();
        LogisticRegression<double> Fit(Func<TrainingProgress<double>, bool>? callback)
        {
            var model = new LogisticRegression<double>(new LogisticRegressionOptions<double>
            {
                SolverType = solver, Solver = solver == LogisticSolverType.Custom ? new OwnConstrainedSolver() : null,
                Tolerance = 1e-9, MaxIterations = 50, Seed = 1,
            })
            {
                TrainingEpochCallback = callback,
            };
            model.Train(x, y);
            return model;
        }

        var stopped = Fit(progress =>
        {
            Assert.Equal(seen.Count, progress.Epoch);
            Assert.Equal(50, progress.TotalEpochs);
            seen.Add(progress.Loss);
            return seen.Count < 2;
        });
        Assert.Equal(2, seen.Count);
        Assert.Equal(2, stopped.IterationCount);
        Assert.Equal(SolverStopReason.StoppedByCallback, stopped.StopReason);
        Assert.False(stopped.Converged);
        Assert.Equal(x.Rows, stopped.Predict(x).Length);

        // Watching without stopping changes nothing.
        var watched = Fit(_ => true);
        var plain = Fit(null);
        Assert.Equal(DoubleArrays.From(plain.ClassCoefficients), DoubleArrays.From(watched.ClassCoefficients));
        if (solver != LogisticSolverType.Custom)
        {
            var history = plain.ObjectiveHistory;
            Assert.NotNull(history);
            Assert.Equal(seen, history.ToArray().Skip(1).Take(2));
        }
    }

    [Fact]
    public void ZeroWeightOutlier_DoesNotSetTheScale()
    {
        var clean = new LogisticRegression<double>();
        clean.Train(new Matrix<double>(new[,] { { -1.0 }, { 1.0 } }), new Vector<double>(new[] { 0.0, 1.0 }));
        var weighted = new LogisticRegression<double>();
        weighted.Train(new Matrix<double>(new[,] { { 1e6 }, { -1.0 }, { 1.0 } }),
            new Vector<double>(new[] { 0.0, 0.0, 1.0 }), new Vector<double>(new[] { 0.0, 1.0, 1.0 }));
        Assert.True(clean.Coefficients[0] > 0);
        Assert.Equal(clean.Coefficients[0], weighted.Coefficients[0], 12);
    }

    // Files written by the published package that still had MultinomialLogisticRegression.
    [Fact]
    public void FilesOfTheOtherFit_AreRefusedAndNameTheReplacement()
    {
        var files = JObject.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            "ModelFamilyTests/Regression/ReferenceData/logistic-0.236.1.json")));
        byte[] Bytes(string name) => Convert.FromBase64String((string?)files[name] ?? string.Empty);

        Assert.Throws<InvalidDataException>(() => new LogisticRegression<double>().Deserialize(Bytes("multinomialSerialize")));
        Assert.Throws<InvalidDataException>(() => new LogisticRegression<double>().Deserialize(Bytes("logisticSerialize")));

        const string Replacement = "Train a new model with LogisticRegression";
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".aidn");
        try
        {
            File.WriteAllBytes(path, Bytes("multinomialSaveModel"));
            Assert.Throws<InvalidDataException>(() => new LogisticRegression<double>().LoadModel(path));
            var unknown = Assert.Throws<InvalidDataException>(() => ModelLoader.Load<double>(path));
            Assert.Contains(Replacement, unknown.Message, StringComparison.Ordinal);
        }
        finally
        {
            File.Delete(path);
        }

        using var unzipped = new MemoryStream();
        using (var zipped = new System.IO.Compression.GZipStream(
                   new MemoryStream(Bytes("multinomialResult")), System.IO.Compression.CompressionMode.Decompress))
        {
            zipped.CopyTo(unzipped);
        }

        var result = new AiModelResult<double, Matrix<double>, Vector<double>>();
        // A result reports every failed load as InvalidOperationException, as it documents, with the model's reason inside.
        var error = Assert.Throws<InvalidOperationException>(() => result.Deserialize(unzipped.ToArray()));
        Assert.Contains(Replacement, error.Message, StringComparison.Ordinal);
        Assert.IsType<InvalidDataException>(error.InnerException);
    }

    // Files between those releases and this model: the same fit under other entry names. Built from a new file.
    [Theory]
    [InlineData(2, false)]
    [InlineData(2, true)]
    [InlineData(3, true)]
    public void EarlierFilesOfTheSameFit_GiveTheSameAnswers(int classes, bool multinomial)
    {
        var x = new Matrix<double>(60, 2);
        var y = new Vector<double>(60);
        for (int i = 0; i < 60; i++)
        {
            y[i] = i % classes;
            x[i, 0] = Math.Sin(1.3 * i) + y[i];
            x[i, 1] = Math.Cos(2.1 * i) - y[i];
        }

        var model = new LogisticRegression<double>();
        model.Train(x, y);
        byte[] file = WithEarlierState(model.Serialize(), entries =>
        {
            byte[] labels = entries["LogisticRegression._classLabels"];
            foreach (string name in entries.Keys.Where(name => name.StartsWith("LogisticRegression.", StringComparison.Ordinal)).ToList())
                entries.Remove(name);
            if (!multinomial)
            {
                entries["LogisticRegression._classLabels"] = labels;
                return;
            }

            entries["MultinomialLogisticRegression._classLabels"] = labels;
            entries["MultinomialLogisticRegression._numClasses"] = BitConverter.GetBytes(classes);
            entries["MultinomialLogisticRegression._coefficients"] = ClassWeights(model, classes);
        });

        // Loaded over another fit, whose state must not show through.
        var loaded = new LogisticRegression<double>();
        loaded.Train(x, new Vector<double>(Enumerable.Range(0, 60).Select(i => (double)(i % 4)).ToArray()));
        loaded.Deserialize(file);
        Assert.Equal(model.Predict(x).ToArray(), loaded.Predict(x).ToArray());
        var expected = model.PredictProbabilities(x);
        var actual = loaded.PredictProbabilities(x);
        for (int i = 0; i < 60; i++)
            for (int c = 0; c < classes; c++) Assert.Equal(expected[i, c], actual[i, c], 12);
        if (!multinomial)
        {
            // What Predict of those builds returned: the sigmoid of w'x + b, now the second column.
            for (int i = 0; i < 60; i++)
            {
                double score = model.Coefficients[0] * x[i, 0] + model.Coefficients[1] * x[i, 1] + model.Intercept;
                Assert.Equal(1 / (1 + Math.Exp(-score)), actual[i, 1], 12);
            }
        }

        Assert.Null(loaded.Converged);

        var again = new LogisticRegression<double>();
        again.Deserialize(loaded.Serialize());
        Assert.Equal(model.Predict(x).ToArray(), again.Predict(x).ToArray());

        byte[] withoutSeed = WithEarlierState(file, entries => entries.Remove("UsedSeed"));
        Assert.Throws<InvalidDataException>(() => new LogisticRegression<double>().Deserialize(withoutSeed));
        Assert.Throws<InvalidDataException>(() => loaded.Deserialize(withoutSeed));
        Assert.Equal(model.Predict(x).ToArray(), loaded.Predict(x).ToArray());
    }

    // [classes, 3] with the intercept last; two classes as the scores 0 and w'x + b.
    private static byte[] ClassWeights(LogisticRegression<double> model, int classes)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        writer.Write(classes);
        writer.Write(3);
        for (int c = 0; c < classes; c++)
        {
            for (int j = 0; j < 2; j++)
                writer.Write(classes > 2 ? model.ClassCoefficients[c, j] : c * model.Coefficients[j]);
            writer.Write(classes > 2 ? model.ClassIntercepts[c] : c * model.Intercept);
        }

        writer.Flush();
        return stream.ToArray();
    }

    private static byte[] WithEarlierState(byte[] file, Action<Dictionary<string, byte[]>> change)
    {
        var outer = JObject.Parse(System.Text.Encoding.UTF8.GetString(file));
        var inner = JObject.Parse(System.Text.Encoding.UTF8.GetString(Convert.FromBase64String((string?)outer["ModelData"] ?? string.Empty)));
        var entries = new Dictionary<string, byte[]>();
        using (var reader = new BinaryReader(new MemoryStream(Convert.FromBase64String((string?)inner["DeclaredState"] ?? string.Empty))))
        {
            for (int left = reader.ReadInt32(); left > 0; left--)
            {
                string name = reader.ReadString();
                entries[name] = reader.ReadBytes(reader.ReadInt32());
            }
        }

        change(entries);
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        writer.Write(entries.Count);
        foreach (var entry in entries)
        {
            writer.Write(entry.Key);
            writer.Write(entry.Value.Length);
            writer.Write(entry.Value);
        }

        writer.Flush();
        inner["DeclaredState"] = Convert.ToBase64String(stream.ToArray());
        outer["ModelData"] = Convert.ToBase64String(System.Text.Encoding.UTF8.GetBytes(inner.ToString()));
        return System.Text.Encoding.UTF8.GetBytes(outer.ToString());
    }

    [Fact]
    public void Converged_IsCheckedByTheModel_NotAssumed()
    {
        var (x, y) = Data("uncentred");
        LogisticRegression<double> Fit(IFunctionOptimizer<double> solver, int steps)
        {
            var model = new LogisticRegression<double>(
                new LogisticRegressionOptions<double> { Solver = solver, MaxIterations = steps, Tolerance = 1e-6 });
            model.Train(x, y);
            return model;
        }

        var silent = Fit(new OwnSolver(), 50_000);
        Assert.True(silent.Converged);
        Assert.Null(silent.IterationCount);
        Assert.Null(silent.StopReason);
        Assert.Null(silent.ObjectiveHistory);
        Assert.False(Fit(new OwnSolver(), 1).Converged);
        Assert.False(Fit(new OwnConstrainedSolver { Claim = true }, 1).Converged);
        Assert.False(Fit(new OwnConstrainedSolver { Claim = false }, 50_000).Converged);
    }

    [Theory]
    [InlineData("uncentred", 0.0)]
    [InlineData("threeClass", 0.0)]
    [InlineData("threeClass", 0.5)]
    public void SaveLoadCloneAndWithParameters_PredictTheSame(string name, double l1Ratio)
    {
        var (x, y) = Data(name);
        var model = new LogisticRegression<double>(new LogisticRegressionOptions<double> { L1Ratio = l1Ratio });
        model.Train(x, y);

        // Reading the parameters initializes the writer's registry. Every copy needs
        // its own accessors for the conditional class matrix, even after this read.
        var parameters = model.GetParameters().ToArray();
        if (name == "threeClass") Assert.Equal(4 * (x.Columns + 1), parameters.Length);
        var loaded = new LogisticRegression<double>();
        loaded.Deserialize(model.Serialize());
        var copies = new[]
        {
            loaded, (LogisticRegression<double>)model.Clone(), (LogisticRegression<double>)model.DeepCopy(),
            (LogisticRegression<double>)model.WithParameters(model.GetParameters()),
        };
        foreach (var copy in copies)
        {
            Assert.Equal(parameters, copy.GetParameters().ToArray());
            copy.SetParameters(new Vector<double>(parameters));
            Assert.Equal(model.Predict(x).ToArray(), copy.Predict(x).ToArray());
            Assert.Equal(DoubleArrays.From(model.PredictProbabilities(x)), DoubleArrays.From(copy.PredictProbabilities(x)));
            Assert.Equal(model.ClassLabels, copy.ClassLabels);
            Assert.Equal(model.IterationCount, copy.IterationCount);
            Assert.Equal(model.StopReason, copy.StopReason);
            Assert.Equal(model.ObjectiveHistory?.ToArray(), copy.ObjectiveHistory?.ToArray());
        }
    }

    // A file with only a coefficient vector and an intercept, which is what older versions wrote for two classes, and
    // one with a state block that lacks the class count.
    [Theory]
    [InlineData(true, "uncentred")]
    [InlineData(false, "uncentred")]
    [InlineData(false, "threeClass")]
    public void AFileOfAnOlderVersion_IsRejected(bool dropWholeState, string data)
    {
        var (x, y) = Data(data);
        var model = new LogisticRegression<double>();
        model.Train(x, y);
        var file = JObject.Parse(Encoding.UTF8.GetString(model.Serialize()));
        var inner = JObject.Parse(Encoding.UTF8.GetString(Convert.FromBase64String((string?)file["ModelData"] ?? string.Empty)));
        if (dropWholeState)
        {
            inner.Remove("DeclaredState");
        }
        else
        {
            byte[] state = Convert.FromBase64String((string?)inner["DeclaredState"] ?? string.Empty);
            byte[] entry = Encoding.UTF8.GetBytes("_fittedClasses");
            int at = Enumerable.Range(0, state.Length - entry.Length)
                .First(i => state.Skip(i).Take(entry.Length).SequenceEqual(entry));
            state[at] = (byte)'x';
            inner["DeclaredState"] = Convert.ToBase64String(state);
        }

        file["ModelData"] = Convert.ToBase64String(Encoding.UTF8.GetBytes(inner.ToString()));

        Assert.Throws<InvalidDataException>(
            () => new LogisticRegression<double>().Deserialize(Encoding.UTF8.GetBytes(file.ToString())));
    }

    [Theory]
    [InlineData("uncentred")]
    [InlineData("threeClass")]
    public void TheBuilder_TrainsSavesAndLoadsTheSameModel(string name)
    {
        var (x, y) = Data(name);
        var weights = new Vector<double>(Enumerable.Range(0, x.Rows).Select(i => 1.0 + i % 3).ToArray());
        var direct = new LogisticRegression<double>();
        // Fit the direct model on the builder's default training rows, with the same weights in the same order.
        var (train, _, _) = DataSplitter.SplitRows(x.Rows, 0.7, 0.15, shuffle: true, randomSeed: 42, embargo: 0);
        direct.Train(x.GetRows(train), y.GetElements(train), weights.GetElements(train));

        var data = new RowData { SampleWeights = weights };
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new LogisticRegression<double>())
            .Build(x, y, data);
        var restored = new AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());

        var predicted = result.Predict(x).ToArray();
        Assert.Equal(predicted, restored.Predict(x).ToArray());
        Assert.All(predicted, label => Assert.Contains(label, y.ToArray()));

        Assert.Equal(direct.Predict(x).ToArray(), predicted);
    }

    [Fact]
    public void Float_AgreesWithDouble()
    {
        var (x, y) = Data("threeClass");
        var single = new Matrix<float>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++) single[i, j] = (float)x[i, j];
        }

        var model = new LogisticRegression<double>();
        model.Train(x, y);
        var floats = new LogisticRegression<float>();
        floats.Train(single, new Vector<float>(y.Select(v => (float)v).ToArray()));

        Assert.Equal(model.Predict(x).Select(v => (float)v), floats.Predict(single));
        double[] expected = DoubleArrays.From(model.ClassCoefficients);
        double[] actual = DoubleArrays.From(floats.ClassCoefficients);
        for (int u = 0; u < expected.Length; u++) Close(expected[u], actual[u], 1e-4, $"Coefficient {u}");
    }

    [Fact]
    public void WrongSettingsAndData_AreRejected()
    {
        var (x, y) = Data("uncentred");
        void Rejects<TError>(LogisticRegressionOptions<double> options)
            where TError : Exception
            => Assert.Throws<TError>(() => new LogisticRegression<double>(options).Train(x, y));

        Rejects<InvalidOperationException>(new LogisticRegressionOptions<double> { Alpha = -1.0 });
        Rejects<InvalidOperationException>(new LogisticRegressionOptions<double> { L1Ratio = 1.5 });
        Rejects<InvalidOperationException>(new LogisticRegressionOptions<double> { DecisionThreshold = 2.0 });
        Rejects<InvalidOperationException>(new LogisticRegressionOptions<double> { PenaltyFactors = new[] { 1.0, -1.0, 1.0 } });
        Rejects<InvalidOperationException>(new LogisticRegressionOptions<double> { SolverType = LogisticSolverType.Custom });
        Rejects<InvalidOperationException>(
            new LogisticRegressionOptions<double> { SolverType = LogisticSolverType.Sag, Solver = new OwnSolver() });
        Rejects<InvalidOperationException>(
            new LogisticRegressionOptions<double> { LowerBounds = new[] { 1.0, 0, 0 }, UpperBounds = new[] { 0.0, 1, 1 } });
        Rejects<ArgumentException>(new LogisticRegressionOptions<double> { UpperBounds = new[] { 1.0 } });
        Assert.ThrowsAny<ArgumentException>(
            () => new LogisticRegression<double>().Train(x, new Vector<double>(Enumerable.Repeat(1.0, x.Rows).ToArray())));
        Assert.Throws<InvalidOperationException>(() => new LogisticRegression<double>().Predict(x));
    }
}
