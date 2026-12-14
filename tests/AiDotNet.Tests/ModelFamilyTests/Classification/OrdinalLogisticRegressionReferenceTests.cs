using System.Reflection;
using AiDotNet.Classification.Ordinal;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// Issue #2886 part 2: OrdinalLogisticRegression reaches the cumulative-logit maximum-likelihood estimate of statsmodels
/// OrderedModel(distr="logit") on the issue's reproduction (x1 ~ N(50, 10), so the cut points sit far from zero), and
/// shifting every feature by 1000 changes only the cut points. Reference: ReferenceData/ordinal_logit_reference.json
/// (scripts/reference-fixtures/ordinal_logit.py).
/// </summary>
public class OrdinalLogisticRegressionReferenceTests
{
    // The reference converges to a score of 0 (statsmodels Newton, tol 1e-14); the bound leaves room only for rounding
    private const double Tolerance = 1e-6;

    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "ModelFamilyTests", "Classification", "ReferenceData", "ordinal_logit_reference.json"))));

    [Fact(Timeout = 60000)]
    public async Task Default_MatchesStatsmodelsOrderedModel()
    {
        await Task.Yield();
        var model = new OrdinalLogisticRegression<double>();
        model.Train(Matrix("trainX", 0), Labels());

        AssertClose(Doubles("coefficients"), Coefficients(model), "coefficient");
        AssertClose(Doubles("cutPoints"), CutPoints(model), "cut point");
        var testX = Matrix("testX", 0);
        AssertProbabilities((JArray)Fixture.Value["probabilities"]!, model.PredictProbabilities(testX));
        Assert.Equal(Ints("predicted"), Ints(model.Predict(testX)));
    }

    [Fact(Timeout = 60000)]
    public async Task ShiftedFeatures_OnlyMoveTheCutPoints()
    {
        await Task.Yield();
        double shift = (double)Fixture.Value["shift"]!;
        var model = new OrdinalLogisticRegression<double>();
        model.Train(Matrix("trainX", 0), Labels());
        var shifted = new OrdinalLogisticRegression<double>();
        shifted.Train(Matrix("trainX", shift), Labels());

        // Same slopes; each cut point moves by beta . shift
        var coefficients = Coefficients(shifted);
        AssertClose(Doubles("coefficients"), coefficients, "shifted coefficient");
        double moved = coefficients.Sum() * shift;
        AssertClose(Doubles("cutPoints").Select(c => c + moved).ToArray(), CutPoints(shifted), "shifted cut point");

        var testX = Matrix("testX", 0);
        var shiftedTestX = Matrix("testX", shift);
        AssertProbabilities((JArray)Fixture.Value["probabilities"]!, shifted.PredictProbabilities(shiftedTestX));
        var unshifted = model.PredictProbabilities(testX);
        var probabilities = shifted.PredictProbabilities(shiftedTestX);
        for (int i = 0; i < unshifted.Rows; i++)
        {
            for (int c = 0; c < unshifted.Columns; c++)
            {
                Assert.True(Math.Abs(unshifted[i, c] - probabilities[i, c]) <= Tolerance,
                    $"Row {i}, class {c}: {probabilities[i, c]:R} after the shift, {unshifted[i, c]:R} before.");
            }
        }

        Assert.Equal(Ints(model.Predict(testX)), Ints(shifted.Predict(shiftedTestX)));
    }

    [Fact(Timeout = 60000)]
    public async Task Regularization_PenalizesOnlyTheCoefficients()
    {
        await Task.Yield();
        var model = new OrdinalLogisticRegression<double>(
            new OrdinalLogisticRegressionOptions<double> { Regularization = (double)Fixture.Value["penalty"]! });
        model.Train(Matrix("trainX", 0), Labels());

        // The penalized reference is a BFGS fit (gradient 2e-6 on the summed objective), a little looser than Newton
        AssertClose(Doubles("penalizedCoefficients"), Coefficients(model), "penalized coefficient", 1e-5);
        AssertClose(Doubles("penalizedCutPoints"), CutPoints(model), "penalized cut point", 1e-5);
        AssertProbabilities((JArray)Fixture.Value["penalizedProbabilities"]!, model.PredictProbabilities(Matrix("testX", 0)), 1e-5);
    }

    [Fact(Timeout = 60000)]
    public async Task Default_ReachesTheMaximumLikelihoodEstimate()
    {
        // PR #2889 review: (1, 1000) once meant learningRate 1 and maxIterations 1000; settings now come only through
        // the options type, so that call no longer compiles, and the default fit reaches the MLE log(9)
        await Task.Yield();
        Assert.All(typeof(OrdinalLogisticRegression<double>).GetConstructors(), constructor =>
            Assert.Equal(new[] { typeof(OrdinalLogisticRegressionOptions<double>) },
                constructor.GetParameters().Select(p => p.ParameterType).ToArray()));
        var model = new OrdinalLogisticRegression<double>();
        model.Train(Column(0, 0, 0, 0, 1, 1, 1, 1), new Vector<double>(new double[] { 0, 0, 0, 1, 0, 1, 1, 1 }));
        Assert.True(Math.Abs(Coefficients(model)[0] - Math.Log(9)) <= 1e-6, $"coefficient {Coefficients(model)[0]:R}, MLE {Math.Log(9):R}.");
    }

    [Fact(Timeout = 60000)]
    public async Task HugeFeatureMagnitudes_FitInsteadOfKeepingTheStart()
    {
        // PR #2889 review: at +-1e155 the unscaled Hessian overflowed, the solve failed and the starting point
        // (probability 0.5 for both groups) was published as the fit
        await Task.Yield();
        var model = new OrdinalLogisticRegression<double>();
        model.Train(Column(-1e155, -1e155, -1e155, 1e155, 1e155, 1e155), new Vector<double>(new double[] { 0, 0, 1, 0, 1, 1 }));
        var probabilities = model.PredictProbabilities(Column(-1e155, 1e155));
        AssertNear(1.0 / 3, probabilities[0, 1], "P(1 | x = -1e155)");
        AssertNear(2.0 / 3, probabilities[1, 1], "P(1 | x = 1e155)");
    }

    [Fact(Timeout = 60000)]
    public async Task ConstantColumnBesideLargeNuisance_ConvergesToTheOptimum()
    {
        // PR #2889 review: a constant column forced damping and a 1e10 nuisance column made the damped step tiny, and
        // its decrement passed the convergence test with both probabilities still near 0.5
        await Task.Yield();
        var rows = new List<double[]>();
        var labels = new List<double>();
        foreach (double z in new[] { -1e10, 1e10 })
        {
            foreach (var (x, ys) in new[] { (-1.0, new double[] { 0, 0, 1 }), (1.0, new double[] { 0, 1, 1 }) })
            {
                foreach (double label in ys)
                {
                    rows.Add(new[] { z, x, 0 });
                    labels.Add(label);
                }
            }
        }

        var model = new OrdinalLogisticRegression<double>();
        model.Train(Rows(rows), new Vector<double>(labels.ToArray()));
        var probabilities = model.PredictProbabilities(Rows(new List<double[]> { new[] { 1e10, -1, 0 }, new[] { -1e10, 1, 0 } }));
        AssertNear(1.0 / 3, probabilities[0, 1], "P(1 | x = -1)");
        AssertNear(2.0 / 3, probabilities[1, 1], "P(1 | x = 1)");
    }

    [Fact(Timeout = 60000)]
    public async Task FeaturesAt2Pow53_KeepDistinctCutPoints()
    {
        // PR #2889 review: folding the centre into the cut points (theta + beta * 2^53) rounded both cut points to
        // one double and gave the middle class probability 0; the model now keeps the centre
        await Task.Yield();
        double offset = Math.Pow(2, 53);
        var values = new List<double>();
        var labels = new List<double>();
        foreach (var (x, counts) in new[] { (offset - 2, new[] { 104, 8, 16 }), (offset + 2, new[] { 16, 8, 104 }) })
        {
            for (int label = 0; label < 3; label++)
            {
                for (int i = 0; i < counts[label]; i++)
                {
                    values.Add(x);
                    labels.Add(label);
                }
            }
        }

        var model = new OrdinalLogisticRegression<double>();
        model.Train(Column(values.ToArray()), new Vector<double>(labels.ToArray()));
        var probe = Column(offset - 2, offset + 2);
        var restored = new OrdinalLogisticRegression<double>();
        restored.Deserialize(model.Serialize());
        foreach (var probabilities in new[] { model.PredictProbabilities(probe), restored.PredictProbabilities(probe) })
        {
            AssertNear(104.0 / 128, probabilities[0, 0], "P(0 | low)");
            AssertNear(8.0 / 128, probabilities[0, 1], "P(1 | low)");
            AssertNear(8.0 / 128, probabilities[1, 1], "P(1 | high)");
            AssertNear(104.0 / 128, probabilities[1, 2], "P(2 | high)");
        }
    }

    [Fact(Timeout = 30000)]
    public async Task SqrtMaxValueFeature_FinishesWithTheOptimum()
    {
        // PR #2889 review: every damping overflowed the first Cholesky pivot, the damping reached infinity and the
        // retry loop never ended
        await Task.Yield();
        double a = Math.Sqrt(double.MaxValue);
        var model = new OrdinalLogisticRegression<double>();
        model.Train(Rows(new List<double[]> { new[] { -a, 0 }, new[] { a, 0 }, new[] { -a, 0 }, new[] { a, 0 } }),
            new Vector<double>(new double[] { 0, 0, 1, 1 }));
        var probabilities = model.PredictProbabilities(Rows(new List<double[]> { new[] { -a, 0 }, new[] { a, 0 } }));
        AssertNear(0.5, probabilities[0, 1], "P(1 | -a)");
        AssertNear(0.5, probabilities[1, 1], "P(1 | a)");
    }

    [Fact(Timeout = 120000)]
    public async Task WideInput_FitsInBoundedMemoryToAStationaryPoint()
    {
        // PR #2889 review: 46,341 parameters overflowed the int size of the dense m x m Hessian (and narrower inputs
        // needed gigabytes); past the dense budget the same objective is minimized by L-BFGS
        await Task.Yield();
        const int n = 6, p = 46340;
        const double lambda = 1.0;
        var random = new Random(2889);
        var x = new Matrix<double>(n, p);
        for (int i = 0; i < n; i++)
        {
            for (int c = 0; c < p; c++) x[i, c] = random.NextDouble() * 2 - 1;
        }

        var y = new Vector<double>(new double[] { 0, 1, 0, 1, 1, 0 });
        var model = new OrdinalLogisticRegression<double>(new OrdinalLogisticRegressionOptions<double> { Regularization = lambda });
        model.Train(x, y);

        // Stationarity of the penalized mean objective: mean score + lambda * beta / n = 0
        var gradient = model.ComputeGradients(x, y);
        var coefficients = Coefficients(model);
        double largest = 0;
        for (int j = 0; j < gradient.Length; j++)
            largest = Math.Max(largest, Math.Abs(gradient[j] + (j < p ? lambda * coefficients[j] / n : 0)));
        Assert.True(largest <= 1e-5, $"Largest penalized score {largest:R}.");
    }

    [Fact(Timeout = 60000)]
    public async Task RejectedRefit_KeepsThePreviousModel()
    {
        // PR #2889 review: class and feature metadata are committed only with a successful fit
        await Task.Yield();
        var model = new OrdinalLogisticRegression<double>();
        model.Train(Column(0, 0, 0, 0, 1, 1, 1, 1), new Vector<double>(new double[] { 0, 0, 0, 1, 0, 1, 1, 1 }));
        var before = model.PredictProbabilities(Column(0, 1));
        var bad = Rows(new List<double[]> { new[] { 1.0, double.NaN }, new[] { 2.0, 3.0 }, new[] { 4.0, 5.0 } });
        Assert.Throws<ArgumentException>(() => model.Train(bad, new Vector<double>(new double[] { 0, 1, 2 })));
        Assert.Equal(1, model.NumFeatures);
        Assert.Equal(2, model.NumClasses);
        var after = model.PredictProbabilities(Column(0, 1));
        for (int i = 0; i < 2; i++)
        {
            for (int c = 0; c < 2; c++) Assert.Equal(before[i, c], after[i, c]);
        }
    }

    private static void AssertNear(double expected, double actual, string what)
        => Assert.True(Math.Abs(expected - actual) <= Tolerance, $"{what}: {actual:R}, expected {expected:R}.");

    private static Matrix<double> Column(params double[] values)
        => Rows(values.Select(v => new[] { v }).ToList());

    private static Matrix<double> Rows(List<double[]> rows)
    {
        var matrix = new Matrix<double>(rows.Count, rows[0].Length);
        for (int i = 0; i < rows.Count; i++)
        {
            for (int j = 0; j < rows[i].Length; j++) matrix[i, j] = rows[i][j];
        }

        return matrix;
    }

    private static void AssertClose(double[] expected, double[] actual, string what, double tolerance = Tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int j = 0; j < expected.Length; j++)
        {
            Assert.True(Math.Abs(expected[j] - actual[j]) <= tolerance * Math.Max(1.0, Math.Abs(expected[j])),
                $"{what} {j}: {actual[j]:R}, statsmodels {expected[j]:R}.");
        }
    }

    private static void AssertProbabilities(JArray expected, Matrix<double> actual, double tolerance = Tolerance)
    {
        Assert.Equal(expected.Count, actual.Rows);
        for (int i = 0; i < actual.Rows; i++)
        {
            Assert.Equal(((JArray)expected[i]).Count, actual.Columns);
            for (int c = 0; c < actual.Columns; c++)
            {
                double want = (double)expected[i][c]!;
                Assert.True(Math.Abs(actual[i, c] - want) <= tolerance,
                    $"Row {i}, class {c}: probability {actual[i, c]:R}, statsmodels {want:R}.");
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task PayloadWithoutFeatureMeans_IsRejected()
    {
        // The coefficients and cut points are in centred coordinates, so a payload without the means cannot be
        // used; reading it as raw coordinates would shift every cut point by β·mean.
        await Task.Yield();
        var model = new OrdinalLogisticRegression<double>();
        model.Train(Column(0, 0, 0, 0, 1, 1, 1, 1), new Vector<double>(new double[] { 0, 0, 0, 1, 0, 1, 1, 1 }));
        var payload = model.Serialize();

        // A payload without the means entry, as an earlier version wrote: renaming the entry in place (same length,
        // so every offset stays valid) leaves a state block this model has no means entry in.
        var entryName = System.Text.Encoding.UTF8.GetBytes("OrdinalLogisticRegression._featureMeans");
        int at = IndexOf(payload, entryName);
        Assert.True(at >= 0, "the payload carries the means entry by name");
        Assert.Equal(-1, IndexOf(payload, entryName, at + 1));
        payload[at + entryName.Length - 1] = (byte)'X';

        var restored = new OrdinalLogisticRegression<double>();
        var error = Assert.Throws<System.IO.InvalidDataException>(() => restored.Deserialize(payload));
        Assert.Contains("_featureMeans", error.Message);
        Assert.Contains("Refit", error.Message);
    }

    private static int IndexOf(byte[] haystack, byte[] needle, int start = 0)
    {
        for (int i = start; i <= haystack.Length - needle.Length; i++)
        {
            int j = 0;
            while (j < needle.Length && haystack[i + j] == needle[j]) j++;
            if (j == needle.Length) return i;
        }

        return -1;
    }

    private static double[] Coefficients(OrdinalLogisticRegression<double> model) => Field(model, "_coefficients");

    // The model keeps its cut points at the training feature means; statsmodels reports them at x = 0
    private static double[] CutPoints(OrdinalLogisticRegression<double> model)
    {
        var coefficients = Coefficients(model);
        var means = Field(model, "_featureMeans");
        double shift = 0;
        for (int c = 0; c < coefficients.Length; c++) shift += coefficients[c] * means[c];
        return Field(model, "_thresholds").Select(t => t + shift).ToArray();
    }

    private static double[] Field(object target, string name)
    {
        for (var type = target.GetType(); type is not null; type = type.BaseType)
        {
            var field = type.GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.DeclaredOnly);
            if (field is not null)
            {
                return ((Vector<double>)field.GetValue(target)!).ToArray();
            }
        }

        throw new InvalidOperationException($"Field {name} not found on {target.GetType().Name}.");
    }

    private static Matrix<double> Matrix(string key, double shift)
    {
        var rows = (JArray)Fixture.Value[key]!;
        int columns = ((JArray)rows[0]).Count;
        var matrix = new Matrix<double>(rows.Count, columns);
        for (int i = 0; i < rows.Count; i++)
        {
            for (int j = 0; j < columns; j++) matrix[i, j] = (double)rows[i][j]! + shift;
        }

        return matrix;
    }

    private static Vector<double> Labels() => new(Doubles("trainY"));

    private static double[] Doubles(string key) => ((JArray)Fixture.Value[key]!).Select(v => (double)v).ToArray();

    private static int[] Ints(string key) => ((JArray)Fixture.Value[key]!).Select(v => (int)v).ToArray();

    private static int[] Ints(Vector<double> values)
        => Enumerable.Range(0, values.Length).Select(i => (int)Math.Round(values[i])).ToArray();
}
