using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>
/// The confidence limits, the tie method, the penalties and the forest settings of the survival models.
/// </summary>
/// <remarks>
/// References: R 4.6.2 with survival 3.8.12 for the limits of the curve (survfit with every conf.type) and the L2 penalties
/// (survreg with ridge), glmnet 5.0 and scikit-survival 0.28.0 for the Cox penalties, lifelines 0.30.3 for the log-log
/// limits of the curve and the log limits of the hazard. The plain and arcsine limits of the hazard come from their formulas
/// and the L1 penalties of the Weibull and log-normal models from scipy, because none of these programs has them.
/// </remarks>
public class SurvivalSettingsTests
{
    private static readonly double[] StepTimes = { 1, 2, 3, 4, 6, 7 };

    private static readonly double[] Ages = { 45, 52, 38, 61, 47, 55, 41, 58, 49, 63 };
    private static readonly double[] Arms = { 1, 0, 1, 0, 0, 1, 1, 0, 1, 0 };

    private static Vector<double> Times() => new(new double[] { 5, 12, 3, 18, 9, 21, 7, 15, 11, 14 });

    private static Vector<int> Events() => new(new[] { 1, 0, 1, 1, 1, 0, 1, 0, 1, 1 });

    private static Matrix<double> Covariates()
    {
        double mean = Ages.Average();
        double spread = Math.Sqrt(Ages.Average(age => (age - mean) * (age - mean)));
        var x = new Matrix<double>(Ages.Length, 2);
        for (int i = 0; i < Ages.Length; i++)
        {
            x[i, 0] = (Ages[i] - mean) / spread;
            x[i, 1] = Arms[i];
        }

        return x;
    }

    private static TModel FitTied<TModel>(TModel model) where TModel : SurvivalModelBase<double>
    {
        model.FitSurvival(new Matrix<double>(10, 1), new Vector<double>(new double[] { 1, 2, 2, 3, 4, 4, 4, 5, 6, 7 }),
            new Vector<int>(new[] { 1, 1, 0, 1, 1, 1, 0, 0, 1, 1 }));
        return model;
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - tolerance, expected[i] + tolerance);
    }

    [Theory]
    [InlineData(SurvivalIntervalType.LogLog,
        new[] { 0.57914092514, 0.48883022797, 0.37213492405, 0.18632742984, 0.02787610814 },
        new[] { 0.97988171864, 0.93279612507, 0.86588151921, 0.69443590049, 0.54418489916 })]
    [InlineData(SurvivalIntervalType.Log,
        new[] { 0.75673412315, 0.61679550446, 0.47678494983, 0.2514056193, 0.06181018819 },
        new[] { 1.0, 1.0, 0.98619740788, 0.83124471291, 0.84524735305 })]
    [InlineData(SurvivalIntervalType.Logit,
        new[] { 0.61381963832, 0.52146764182, 0.40706791066, 0.21869336365, 0.05157985485 },
        new[] { 0.98075464403, 0.93623519509, 0.87395798061, 0.71699343648, 0.61748236677 })]
    [InlineData(SurvivalIntervalType.ArcSine,
        new[] { 0.69799550379, 0.56152006925, 0.42220557661, 0.20360601552, 0.02018257422 },
        new[] { 0.99620084752, 0.95912719423, 0.89698694961, 0.7232621229, 0.5687961158 })]
    [InlineData(SurvivalIntervalType.Plain,
        new[] { 0.74395548364, 0.59194064485, 0.43652880168, 0.18380420946, 0.0 },
        new[] { 1.0, 1.0, 0.93489976975, 0.73048150483, 0.52749269734 })]
    public void SurvivalLimits_MatchTheReference(SurvivalIntervalType type, double[] lower, double[] upper)
    {
        var model = FitTied(new KaplanMeierEstimator<double>(
            new KaplanMeierEstimatorOptions { ConfidenceLevel = 0.9, ConfidenceIntervalType = type }));

        var limits = model.GetSurvivalConfidenceInterval(new Vector<double>(new[] { 0.5 }.Concat(StepTimes).ToArray()));

        // Before the first event nothing is uncertain; at the last one the curve is 0 and the upper limit can't rise.
        AssertClose(new[] { 1.0 }.Concat(lower).Append(0.0).ToArray(), limits.Lower.ToArray(), 1e-9);
        AssertClose(new[] { 1.0 }.Concat(upper).Append(upper[upper.Length - 1]).ToArray(), limits.Upper.ToArray(), 1e-9);
    }

    [Fact]
    public void MedianLimits_AreWhereTheLimitsComeDownToHalf()
    {
        var model = FitTied(new KaplanMeierEstimator<double>(new KaplanMeierEstimatorOptions { ConfidenceLevel = 0.9 }));

        // As R, which gives NA for infinity. lifelines gives 7 for it: it takes the upper limit to be 0 once the curve is.
        Assert.Equal((2.0, double.PositiveInfinity), model.GetSurvivalTimeConfidenceInterval());
        Assert.Equal((4.0, double.PositiveInfinity), model.GetSurvivalTimeConfidenceInterval(0.2));
        Assert.Equal((1.0, 4.0), model.GetSurvivalTimeConfidenceInterval(0.7));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.GetSurvivalTimeConfidenceInterval(1.0));
    }

    [Theory]
    [InlineData(NelsonAalenTieMethod.OneAfterAnother, HazardIntervalType.Log,
        new[] { 0.01930408167, 0.06587029783, 0.13541829386, 0.33740497362, 0.54348713601, 0.93595462456 },
        new[] { 0.51802516022, 0.67660087628, 0.92523337317, 1.53914354985, 2.74146251262, 5.26865226301 })]
    [InlineData(NelsonAalenTieMethod.AllAtOnce, HazardIntervalType.Log,
        new[] { 0.01930408167, 0.06587029783, 0.13541829386, 0.32453707809, 0.52417391279, 0.91344633735 },
        new[] { 0.51802516022, 0.67660087628, 0.92523337317, 1.45556087053, 2.68934608309, 5.23762375322 })]
    [InlineData(NelsonAalenTieMethod.AllAtOnce, HazardIntervalType.Plain,
        new[] { 0.0, 0.0, 0.01386183222, 0.17156876133, 0.21654610248, 0.27735141376 },
        new[] { 0.2644853627, 0.45699158122, 0.69407467571, 1.20303441327, 2.15805707212, 4.09725176084 })]
    [InlineData(NelsonAalenTieMethod.AllAtOnce, HazardIntervalType.ArcSine,
        new[] { 0.00360205818, 0.03940259066, 0.10197527057, 0.28708815629, 0.4778434389, 0.92513530719 },
        new[] { 0.34060654578, 0.54465241373, 0.80521591469, 1.36788172943, 2.69019554433, 12.36015316141 })]
    public void HazardLimits_MatchTheReference(
        NelsonAalenTieMethod ties, HazardIntervalType type, double[] lower, double[] upper)
    {
        var model = FitTied(new NelsonAalenEstimator<double>(
            new NelsonAalenEstimatorOptions { Ties = ties, ConfidenceLevel = 0.9, ConfidenceIntervalType = type }));

        var limits = model.GetCumulativeHazardConfidenceInterval(new Vector<double>(new[] { 0.5 }.Concat(StepTimes).ToArray()));

        AssertClose(new[] { 0.0 }.Concat(lower).ToArray(), limits.Lower.ToArray(), 1e-9);
        AssertClose(new[] { 0.0 }.Concat(upper).ToArray(), limits.Upper.ToArray(), 1e-9);
    }

    [Theory]
    [InlineData("Weibull", 0, 2, new[] { 2.43346364, 0.61415249, 0.17332119, 0.27582256 })]
    [InlineData("Weibull", 1.5, 0, new[] { 2.47126933, 0.59704597, 0.10689679, 0.28220617 })]
    [InlineData("Weibull", 1.5, 2, new[] { 2.48333564, 0.57117318, 0.08252624, 0.28597607 })]
    [InlineData("LogNormal", 0, 2, new[] { 2.34171280, 0.55154578, 0.07901345, 0.36051488 })]
    [InlineData("LogNormal", 1.5, 0, new[] { 2.38295951, 0.52030771, 0.0, 0.36470165 })]
    [InlineData("LogNormal", 1.5, 2, new[] { 2.38214870, 0.50620363, 0.0, 0.36486765 })]
    public void PenalizedTimes_MatchTheReference(string name, double l1, double l2, double[] expected)
    {
        double[] fitted;
        if (name == "Weibull")
        {
            var model = new WeibullAFT<double>(new WeibullAFTOptions { L1Penalty = l1, L2Penalty = l2, Tolerance = 1e-10 });
            model.FitSurvival(Covariates(), Times(), Events());
            fitted = new[] { model.Intercept, Coefficient(model.Coefficients, 0), Coefficient(model.Coefficients, 1), model.Scale };
        }
        else
        {
            var model = new LogNormalAFT<double>(new LogNormalAFTOptions { L1Penalty = l1, L2Penalty = l2, Tolerance = 1e-10 });
            model.FitSurvival(Covariates(), Times(), Events());
            fitted = new[] { model.Intercept, Coefficient(model.Coefficients, 0), Coefficient(model.Coefficients, 1), model.Scale };
        }

        AssertClose(expected, fitted, 1e-6);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i] == 0.0, fitted[i] == 0.0);
    }

    private static double Coefficient(Vector<double>? coefficients, int index)
        => coefficients is null ? double.NaN : coefficients[index];

    [Theory]
    [InlineData(0.8, 0, -1.41348175)]
    [InlineData(0.8, 1, -0.99616705)]
    [InlineData(2.5, 0, -0.75451693)]
    public void PenalizedCox_MatchesGlmnetAndScikitSurvival(double l1, double l2, double age)
    {
        var model = new CoxProportionalHazards<double>(
            new CoxProportionalHazardsOptions { L1Penalty = l1, L2Penalty = l2, Tolerance = 1e-10 });
        model.FitSurvival(Covariates(), Times(), Events());

        Assert.Equal(age, Coefficient(model.GetCoefficients(), 0), 6);
        Assert.Equal(0.0, Coefficient(model.GetCoefficients(), 1));
    }

    [Fact]
    public void SolverForManyFeatures_FindsTheSameMaximum()
    {
        const int Rows = 40, Columns = 6;
        var random = new Random(3);
        var design = Enumerable.Range(0, Rows * Columns).Select(_ => (2 * random.NextDouble()) - 1).ToArray();
        var logTimes = Enumerable.Range(0, Rows).Select(i => design[i * Columns] + (0.3 * random.NextDouble())).ToArray();
        var events = Enumerable.Range(0, Rows).Select(i => i % 4 == 0 ? 0 : 1).ToArray();
        var likelihood = new AftLogLikelihood(design, Rows, Columns, logTimes, events, AftErrorDistribution.Normal, 0.5);
        double[] l1 = { 0, 20, 20, 20, 20, 20, 20, 0 };

        double[] newton = SurvivalMaximumLikelihood.MaximizeWithL1(likelihood.Evaluate, likelihood.Start(), 200, 1e-10, l1);
        double[] gradient = SurvivalMaximumLikelihood.MaximizeWithL1(
            likelihood.Evaluate, likelihood.Start(), 200, 1e-10, l1, denseLimit: 1);

        AssertClose(newton, gradient, 1e-6);
        Assert.Contains(0.0, newton);
        Assert.Equal(newton.Select(value => value == 0.0), gradient.Select(value => value == 0.0));
    }

    private static RandomSurvivalForest<double> Forest(RandomSurvivalForestOptions options)
    {
        var forest = new RandomSurvivalForest<double>(options);
        forest.FitSurvival(Covariates(), Times(), Events());
        return forest;
    }

    [Fact]
    public void Forest_DrawsTheShareOfRowsWithoutRepeats()
    {
        var forest = Forest(new RandomSurvivalForestOptions
        {
            NumTrees = 1, MinSamplesLeaf = 1, Bootstrap = false, SampleFraction = 0.6, ComputeOutOfBagScore = true, Seed = 4
        });

        // One tree on 6 different rows of 10 leaves exactly 4 to predict.
        var risks = forest.OutOfBagRiskScores ?? Array.Empty<double>();
        Assert.Equal(10, risks.Count);
        Assert.Equal(6, risks.Count(double.IsNaN));

        // That tree is the whole forest, so its risk for an unseen row is the forest's.
        double[] predicted = forest.PredictHazardRatio(Covariates()).ToArray();
        for (int i = 0; i < 10; i++)
            if (!double.IsNaN(risks[i])) Assert.Equal(predicted[i], risks[i], 10);
    }

    [Fact]
    public void Forest_OutOfBagScoreIsTheConcordanceOfItsRisksAndIsSaved()
    {
        var options = new RandomSurvivalForestOptions
        {
            NumTrees = 60, MinSamplesLeaf = 2, ComputeOutOfBagScore = true, Seed = 4
        };
        var forest = Forest(options);
        var risks = forest.OutOfBagRiskScores ?? Array.Empty<double>();
        Assert.DoesNotContain(risks, double.IsNaN);

        double comparable = 0, concordant = 0;
        var times = Times();
        var events = Events();
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < 10; j++)
                if (events[i] == 1 && times[i] < times[j])
                {
                    comparable++;
                    concordant += Math.Abs(risks[i] - risks[j]) < 1e-10 ? 0.5 : risks[i] > risks[j] ? 1 : 0;
                }

        Assert.Equal(concordant / comparable, forest.OutOfBagScore ?? double.NaN, 12);

        var loaded = new RandomSurvivalForest<double>();
        loaded.Deserialize(forest.Serialize());
        Assert.Equal(forest.OutOfBagScore, loaded.OutOfBagScore);
        Assert.Equal(risks, loaded.OutOfBagRiskScores);

        options.ComputeOutOfBagScore = false;
        Assert.Null(Forest(options).OutOfBagScore);
        Assert.Null(Forest(options).OutOfBagRiskScores);
    }

    [Fact]
    public void Forest_DoesNotSplitSmallNodes()
    {
        double[] Risks(int fewest) => Forest(new RandomSurvivalForestOptions
        {
            NumTrees = 3, MinSamplesLeaf = 1, MinSamplesSplit = fewest, Bootstrap = false, Seed = 4
        }).PredictHazardRatio(Covariates()).ToArray();

        Assert.Single(Risks(11).Distinct());
        Assert.True(Risks(10).Distinct().Count() > 1);
        Assert.True(Risks(2).Distinct().Count() > Risks(10).Distinct().Count());
    }

    [Fact]
    public void ValuesOutOfRange_AreRefusedByName()
    {
        void Refused(string setting, SurvivalModelOptions options)
            => Assert.Contains(setting, Assert.ThrowsAny<ArgumentException>(options.Validate).Message);

        foreach (double level in new[] { 0.0, 1.0, 95.0, double.NaN })
        {
            Refused("ConfidenceLevel", new KaplanMeierEstimatorOptions { ConfidenceLevel = level });
            Refused("ConfidenceLevel", new NelsonAalenEstimatorOptions { ConfidenceLevel = level });
        }

        foreach (double penalty in new[] { -0.1, double.NaN, double.PositiveInfinity })
        {
            Refused("L1Penalty", new WeibullAFTOptions { L1Penalty = penalty });
            Refused("L2Penalty", new WeibullAFTOptions { L2Penalty = penalty });
            Refused("L1Penalty", new LogNormalAFTOptions { L1Penalty = penalty });
            Refused("L2Penalty", new LogNormalAFTOptions { L2Penalty = penalty });
            Refused("L1Penalty", new CoxProportionalHazardsOptions { L1Penalty = penalty });
        }

        Refused("ConfidenceIntervalType", new KaplanMeierEstimatorOptions { ConfidenceIntervalType = (SurvivalIntervalType)9 });
        Refused("ConfidenceIntervalType", new NelsonAalenEstimatorOptions { ConfidenceIntervalType = (HazardIntervalType)9 });
        Refused("Ties", new NelsonAalenEstimatorOptions { Ties = (NelsonAalenTieMethod)9 });
        Refused("MinSamplesSplit", new RandomSurvivalForestOptions { MinSamplesSplit = 1 });
        Refused("SampleFraction", new RandomSurvivalForestOptions { SampleFraction = 0 });
        Refused("SampleFraction", new RandomSurvivalForestOptions { SampleFraction = 1.1 });
        Refused("ComputeOutOfBagScore", new RandomSurvivalForestOptions { ComputeOutOfBagScore = true, Bootstrap = false });
    }
}
