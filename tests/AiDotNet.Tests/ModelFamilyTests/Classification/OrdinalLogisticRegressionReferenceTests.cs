using System.Reflection;
using AiDotNet.Classification.Ordinal;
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
        var model = new OrdinalLogisticRegression<double>(regularization: (double)Fixture.Value["penalty"]!);
        model.Train(Matrix("trainX", 0), Labels());

        // The penalized reference is a BFGS fit (gradient 2e-6 on the summed objective), a little looser than Newton
        AssertClose(Doubles("penalizedCoefficients"), Coefficients(model), "penalized coefficient", 1e-5);
        AssertClose(Doubles("penalizedCutPoints"), CutPoints(model), "penalized cut point", 1e-5);
        AssertProbabilities((JArray)Fixture.Value["penalizedProbabilities"]!, model.PredictProbabilities(Matrix("testX", 0)), 1e-5);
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

    private static double[] Coefficients(OrdinalLogisticRegression<double> model) => Field(model, "_coefficients");

    private static double[] CutPoints(OrdinalLogisticRegression<double> model) => Field(model, "_thresholds");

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
