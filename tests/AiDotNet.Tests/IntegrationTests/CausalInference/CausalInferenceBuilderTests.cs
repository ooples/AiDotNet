using System;
using System.Threading.Tasks;
using AiDotNet.CausalInference;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalInference;

/// <summary>
/// Every treatment effect model through <see cref="AiModelBuilder{T, TInput, TOutput}"/>: it finds the effect that the data were
/// made with, equals a direct fit, and gives identical results after saving, loading and cloning.
/// </summary>
public class CausalInferenceBuilderTests
{
    private const double Effect = 2;

    private static CausalModelBase<double> Create(string model) => model switch
    {
        "SLearner" => new SLearner<double>(randomSeed: 3),
        "TLearner" => new TLearner<double>(randomSeed: 3),
        "XLearner" => new XLearner<double>(randomSeed: 3),
        "DoublyRobustEstimator" => new DoublyRobustEstimator<double>(randomSeed: 3),
        "InverseProbabilityWeighting" => new InverseProbabilityWeighting<double>(randomSeed: 3),
        "PropensityScoreMatching" => new PropensityScoreMatching<double>(seed: 3),
        "CausalForest" => new CausalForest<double>(numTrees: 40, seed: 3),
        _ => throw new ArgumentOutOfRangeException(nameof(model)),
    };

    /// <summary>The first covariate raises both the chance of treatment and the outcome.</summary>
    private static (Matrix<double> X, Vector<int> Treatment, Vector<double> Outcome) Data()
    {
        const int rows = 600;
        var rng = new Random(29);
        double Noise() => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());
        var x = new Matrix<double>(rows, 2);
        var treatment = new Vector<int>(rows);
        var outcome = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = Noise();
            x[i, 1] = Noise();
            treatment[i] = rng.NextDouble() < 1 / (1 + Math.Exp(-0.8 * x[i, 0])) ? 1 : 0;
            outcome[i] = 1 + Effect * treatment[i] + x[i, 0] - 0.5 * x[i, 1] + 0.5 * Noise();
        }

        return (x, treatment, outcome);
    }

    private static void AssertSame(Vector<double> expected, Vector<double> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i]);
    }

    [Theory(Timeout = 300000)]
    [InlineData("SLearner")]
    [InlineData("TLearner")]
    [InlineData("XLearner")]
    [InlineData("DoublyRobustEstimator")]
    [InlineData("InverseProbabilityWeighting")]
    [InlineData("PropensityScoreMatching")]
    [InlineData("CausalForest")]
    public async Task Model_FindsTheEffect_AndSurvivesSaveLoadAndClone(string model)
    {
        await Task.Yield();
        var (x, treatment, outcome) = Data();
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(Create(model))
            .Build(x, treatment, outcome);

        var average = result.EstimateATE(x, treatment, outcome);
        Assert.InRange(average.estimate, Effect - 0.35, Effect + 0.35);
        Assert.InRange(average.standardError, 1e-6, 0.5);
        var treated = result.EstimateATT(x, treatment, outcome);
        Assert.InRange(treated.estimate, Effect - 0.35, Effect + 0.35);

        var direct = Create(model);
        var assignment = new Vector<double>(treatment.Length);
        for (int i = 0; i < treatment.Length; i++) assignment[i] = treatment[i];
        direct.Fit(x, assignment, outcome);
        var effects = result.EstimateTreatmentEffect(x);
        AssertSame(direct.EstimateTreatmentEffect(x), effects);

        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        var clone = (AiModelResult<double, Matrix<double>, Vector<double>>)result.Clone();
        foreach (var copy in new[] { loaded, clone })
        {
            AssertSame(effects, copy.EstimateTreatmentEffect(x));
            Assert.Equal(average, copy.EstimateATE(x, treatment, outcome));
            Assert.Equal(treated, copy.EstimateATT(x, treatment, outcome));
        }
    }
}
