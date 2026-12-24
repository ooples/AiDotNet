using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Classification.Boosting;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// The penalties of both explainable boosting models against InterpretML 0.7.8. The answers come from
/// scripts/reference-fixtures/explainable_boosting_penalties.py.
/// </summary>
public class ExplainableBoostingPenaltyTests
{
    // Per level of the one feature: how many rows of class 0 and of class 1.
    private static readonly (int Zeros, int Ones)[] Counts =
        { (9, 1), (7, 4), (8, 6), (3, 9), (5, 5), (2, 12), (10, 3), (1, 8) };

    /// <summary>L1, L2, and the probability of class 1 at each level.</summary>
    public static TheoryData<double, double, double[]> ClassifierCases() => new()
    {
        { 0.0, 0.0, new[] { 0.21818990009004113, 0.4154747829319223, 0.456504195445253, 0.6124470927498044, 0.6124470927498044, 0.6124470927498044, 0.46401795591109524, 0.7529434316419664 } },
        { 0.5, 0.0, new[] { 0.24609328761848176, 0.40629060937342043, 0.4476244642555514, 0.6045567402407069, 0.6045567402407069, 0.6045567402407069, 0.4991177161530267, 0.7278394402750042 } },
        { 2.0, 0.0, new[] { 0.32510944959179544, 0.37244823944616173, 0.4327522213201368, 0.5901274766101446, 0.5901274766101446, 0.5901274766101446, 0.585430246780409, 0.6375846006202014 } },
        { 0.0, 1.0, new[] { 0.25145629907282663, 0.3980072587323187, 0.4433671094904969, 0.6050877176885757, 0.6050877176885757, 0.6050877176885757, 0.5024075656636333, 0.7317512711036992 } },
        { 0.0, 10.0, new[] { 0.324948974361014, 0.3695051736425038, 0.43408957586134295, 0.590496080063826, 0.590496080063826, 0.590496080063826, 0.578425740394169, 0.6479228640935216 } },
        { 1.0, 5.0, new[] { 0.32487747747183915, 0.3726188724109424, 0.4334825454701292, 0.590146580277174, 0.590146580277174, 0.590146580277174, 0.5802887473822106, 0.6438479318036084 } },
        { 100.0, 0.0, new[] { 0.5161290322580646, 0.5161290322580646, 0.5161290322580646, 0.5161290322580646, 0.5161290322580646, 0.5161290322580646, 0.5161290322580646, 0.5161290322580646 } },
    };

    /// <summary>L1, L2, and the prediction at each level.</summary>
    public static TheoryData<double, double, double[]> RegressorCases() => new()
    {
        { 0.0, 0.0, new[] { 1.577761140333386, 3.811562146680948, 4.383264463722012, 6.487580482382334, 6.232120077497627, 7.543052614172791, 3.106894514750308, 8.307218959703349 } },
        { 0.5, 0.0, new[] { 1.6227855345162316, 3.813697521541618, 4.3810148596676655, 6.47456227192474, 6.225511630371948, 7.513357745479322, 3.1462504896286703, 8.272126168203666 } },
        { 2.0, 0.0, new[] { 1.7456634776144697, 3.8074717115305154, 4.361952301518255, 6.404171647888001, 6.283458811034, 7.47782337652159, 3.238977689646921, 8.12366211711731 } },
        { 0.0, 1.0, new[] { 1.6833129929477173, 3.7998396403346137, 4.386597917190655, 6.46588581084503, 6.226132128037842, 7.478174764815124, 3.19917211964059, 8.202291990323856 } },
        { 0.0, 10.0, new[] { 2.186617252953085, 3.802118795879159, 4.411395008051528, 6.366472159958191, 6.366472159958191, 6.937549222199665, 3.8430095464112695, 7.489309985539446 } },
        { 1.0, 5.0, new[] { 1.9358344022939709, 3.813370109318142, 4.37068392658442, 6.382464890720544, 6.382464890720544, 7.167955698414103, 3.608958632808987, 7.758104466912512 } },
        { 100.0, 0.0, new[] { 5.161290322580645, 5.161290322580645, 5.161290322580645, 5.161290322580645, 5.161290322580645, 5.161290322580645, 5.161290322580645, 5.161290322580645 } },
    };

    private static (Matrix<double> X, Vector<double> Y, Matrix<double> Levels) Data(double one)
    {
        var x = new List<double>();
        var y = new List<double>();
        for (int level = 0; level < Counts.Length; level++)
        {
            int total = Counts[level].Zeros + Counts[level].Ones;
            x.AddRange(Enumerable.Repeat((double)level, total));
            y.AddRange(Enumerable.Range(0, total).Select(i => i < Counts[level].Zeros ? 0.0 : one));
        }

        return (Column(x), new Vector<double>(y.ToArray()), Column(Enumerable.Range(0, Counts.Length).Select(i => (double)i)));
    }

    private static Matrix<double> Column(IEnumerable<double> values)
        => Matrix<double>.FromRows(values.Select(v => new Vector<double>(new[] { v })).ToArray());

    private static ExplainableBoostingClassifierOptions<double> ClassifierOptions() => new()
    {
        MaxInteractions = 0, OuterBags = 1, InnerBags = 0, ValidationSize = 0, EarlyStoppingRounds = 0, SmoothingRounds = 0,
        GreedyRatio = 0, LearningRate = 0.1, MaxRounds = 40, MinSamplesLeaf = 2, MinHessian = 1e-4, Seed = 1,
    };

    private static ExplainableBoostingMachineOptions RegressorOptions() => new()
    {
        DetectInteractions = false, OuterBags = 1, EarlyStoppingRounds = null, LearningRate = 0.1,
        NumberOfOuterIterations = 40, MinSamplesPerBin = 2, SubsampleRatio = 1, CyclicTraining = true, Seed = 1,
    };

    // InterpretML sums in single precision, which leaves about 1e-8 (classifier) and 1e-6 (regressor).
    [Theory]
    [MemberData(nameof(ClassifierCases))]
    public void Classifier_penalties_match_interpret(double l1, double l2, double[] expected)
    {
        var (x, y, levels) = Data(1);
        var options = ClassifierOptions();
        options.L1Regularization = l1;
        options.L2Regularization = l2;
        var model = new ExplainableBoostingClassifier<double>(options);
        model.Train(x, y);
        Matrix<double> actual = model.PredictProbabilities(levels);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i, 1], 7);
    }

    [Theory]
    [MemberData(nameof(RegressorCases))]
    public void Regressor_penalties_match_interpret(double l1, double l2, double[] expected)
    {
        var (x, y, levels) = Data(10);
        var options = RegressorOptions();
        options.L1Regularization = l1;
        options.L2Regularization = l2;
        var model = new ExplainableBoostingMachineRegression<double>(options);
        model.Train(x, y);
        Vector<double> actual = model.Predict(levels);
        // InterpretML accumulates in single precision. Check the absolute error directly because
        // close predictions can fall on opposite sides of a five-decimal rounding boundary.
        for (int i = 0; i < expected.Length; i++) Assert.InRange(Math.Abs(expected[i] - actual[i]), 0.0, 1e-6);
    }

    /// <summary>Each bin becomes (own + s * left + s * right) / (1 + 2 s), an end bin standing in for a missing neighbour.</summary>
    [Fact]
    public void Shape_smoothing_averages_neighbouring_bins_and_is_off_by_default()
    {
        const double strength = 0.5;
        var (x, y, _) = Data(1);
        var plain = new ExplainableBoostingClassifier<double>(ClassifierOptions());
        plain.Train(x, y);
        var options = ClassifierOptions();
        Assert.Equal(0, options.ShapeSmoothing);
        options.ShapeSmoothing = strength;
        var smooth = new ExplainableBoostingClassifier<double>(options);
        smooth.Train(x, y);
        CheckSmoothed(plain.ShapeFunctions[0].ToArray(), smooth.ShapeFunctions[0].ToArray(), strength);

        var plainRegressor = new ExplainableBoostingMachineRegression<double>(RegressorOptions());
        plainRegressor.Train(x, y);
        var regressorOptions = RegressorOptions();
        Assert.Equal(0, regressorOptions.ShapeSmoothing);
        regressorOptions.ShapeSmoothing = strength;
        var smoothRegressor = new ExplainableBoostingMachineRegression<double>(regressorOptions);
        smoothRegressor.Train(x, y);
        CheckSmoothed(plainRegressor.GetShapeFunctionForPlot(0).ShapeValues.ToArray(),
            smoothRegressor.GetShapeFunctionForPlot(0).ShapeValues.ToArray(), strength);
    }

    // Only differences between bins are compared: the classifier centers its curves.
    private static void CheckSmoothed(double[] plain, double[] smooth, double strength)
    {
        double[] expected = plain.Select((own, b) => (own + strength * (plain[Math.Max(0, b - 1)]
            + plain[Math.Min(plain.Length - 1, b + 1)])) / (1 + 2 * strength)).ToArray();
        Assert.Equal(plain.Length, smooth.Length);
        for (int b = 1; b < plain.Length; b++) Assert.Equal(expected[b] - expected[0], smooth[b] - smooth[0], 9);
    }

    [Theory]
    [InlineData(-1.0)]
    [InlineData(double.NaN)]
    public void Unusable_strengths_are_refused(double value)
    {
        var (x, y, _) = Data(1);
        foreach (var set in new Action<ExplainableBoostingClassifierOptions<double>>[]
                 { o => o.L1Regularization = value, o => o.L2Regularization = value, o => o.ShapeSmoothing = value })
        {
            var options = ClassifierOptions();
            set(options);
            Assert.Throws<ArgumentOutOfRangeException>(() => new ExplainableBoostingClassifier<double>(options).Train(x, y));
        }

        foreach (var set in new Action<ExplainableBoostingMachineOptions>[]
                 { o => o.L1Regularization = value, o => o.L2Regularization = value, o => o.ShapeSmoothing = value })
        {
            var options = RegressorOptions();
            set(options);
            Assert.Throws<ArgumentOutOfRangeException>(() => new ExplainableBoostingMachineRegression<double>(options).Train(x, y));
        }
    }
}
