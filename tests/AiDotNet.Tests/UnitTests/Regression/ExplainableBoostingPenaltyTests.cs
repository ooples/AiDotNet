using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Classification.Boosting;
using AiDotNet.Models;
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
        NumberOfOuterIterations = 40, MinSamplesLeaf = 2, MaxLeaves = 3, SmoothingRounds = 0, GreedyRatio = 0, SubsampleRatio = 1, CyclicTraining = true, Seed = 1,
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

    // MaxInteractions, GreedyRatio, rounds, MinSamplesLeaf, then InterpretML's answers for the first 12 rows.
    public static TheoryData<int, double, int, int, double[]> RegressorPairCases() => new()
    {
        { 1, 0, 1, 2, new[] { 5.805760760794782, 6.34579559977589, 8.384834973543443, 6.1150825044876465, 8.384834973543443, 6.34579559977589, 6.34579559977589, 8.384834973543443, 6.34579559977589, 8.384834973543443, 6.34579559977589, 5.805760760794782 } },
        { 1, 0, 30, 2, new[] { 3.8733241568108863, 6.619487142202793, 15.917002872015908, 1.0557137873596956, 7.203336052753141, 3.154965030246223, 6.107420922702816, 14.431289731572537, -0.8559302640850848, 11.214231347084448, 3.770909419756558, -0.053826545812517335 } },
        { 0, 3, 30, 2, new[] { -0.14112386814518896, 5.294017416578365, 16.559799835305096, 1.5299925050755059, 10.946987294143064, 2.2580109087778126, 4.4308314367357315, 15.99949780974858, 2.4171221983414712, 11.173478359878988, 1.3948249289351793, 3.1213737053912873 } },
        { 1, 3, 30, 2, new[] { 3.6118425380145274, 6.497658790328692, 16.58232118815918, 0.47623434654313646, 7.43431555428297, 2.3296350188490633, 6.221927810497368, 14.94573965121621, -1.095549541518622, 11.245102469950238, 3.185921302696815, -0.0310892057194323 } },
        { 3, 3, 60, 4, new[] { 6.6767159340324405, 7.256196597827304, 17.04307074079384, 0.08714628336581483, 5.128636742673896, 2.395396236473284, 7.067758860843627, 15.140641130506515, -3.4213651428702603, 11.369321476317829, 3.7311048080905653, -1.322027481008642 } },
    };

    public static TheoryData<int, double, int, int, double[]> ClassifierPairCases() => new()
    {
        { 1, 0, 1, 2, new[] { 0.4447610226737468, 0.4690848577021675, 0.5984499857535498, 0.4447610226737468, 0.6040642644130275, 0.4505512460116007, 0.4447610226737468, 0.5984499857535498, 0.4690848577021675, 0.6040642644130275, 0.4447610226737468, 0.4489275460964382 } },
        { 1, 0, 30, 2, new[] { 0.5009344863255316, 0.3719431560834675, 0.8751405904668212, 0.16384239636810446, 0.8028853265852856, 0.10023416746275099, 0.3189065646021388, 0.9265704639819844, 0.059488002429927786, 0.9231229361608638, 0.16085771165415488, 0.15039229102807256 } },
        { 0, 3, 30, 2, new[] { 0.09095101650170521, 0.3550896594491734, 0.9846796549079099, 0.18864462031711213, 0.9659169444790183, 0.07186046827629326, 0.21581234254439033, 0.9889776698196244, 0.24993538156016518, 0.9445011146593765, 0.06054174036019091, 0.3730738866512953 } },
        { 1, 3, 30, 2, new[] { 0.42901950073561607, 0.39826426903556705, 0.9680215729809832, 0.13306137196676202, 0.7165166732956232, 0.06070099537688948, 0.34786668491469475, 0.9833970412200728, 0.02886078049939701, 0.9342310505011663, 0.11104008039137503, 0.14813140802479835 } },
        { 3, 3, 60, 4, new[] { 0.5113481463986871, 0.7338422874918307, 0.9969496150164301, 0.009326258238268211, 0.37154188752290773, 0.0017059172951026024, 0.5299743310398919, 0.9991978065522016, 0.0017946228938106852, 0.99537476954961, 0.013495483667433583, 0.030328981963531735 } },
    };

    // Three features with 7, 6 and 5 levels, as pair_rows in the generator makes them.
    private static (Matrix<double> X, double[] Y) PairData()
    {
        var x = new Matrix<double>(150, 3);
        var y = new double[150];
        for (int i = 0; i < 150; i++)
        {
            x[i, 0] = (i * 5 + i / 7) % 7;
            x[i, 1] = (i * 3 + i / 11) % 6;
            x[i, 2] = (i * 2 + i / 13) % 5;
            y[i] = (x[i, 0] - 3) * (x[i, 1] - 2) + x[i, 2] * x[i, 2] + i * 37 % 11 / 4.0;
        }

        return (x, y);
    }

    /// <summary>The searched pair steps, the pair ranking and the greedy rounds follow InterpretML step for step.</summary>
    [Theory]
    [MemberData(nameof(RegressorPairCases))]
    public void Regressor_pairs_and_greedy_rounds_match_interpret(int pairs, double greedyRatio, int rounds, int minSamplesLeaf,
        double[] expected)
    {
        var (x, y) = PairData();
        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
        {
            MaxInteractions = pairs, OuterBags = 1, EarlyStoppingRounds = null, SmoothingRounds = 0,
            InteractionSmoothingRounds = 0, GreedyRatio = greedyRatio, LearningRate = 0.1, NumberOfOuterIterations = rounds,
            MinSamplesLeaf = minSamplesLeaf,
        });
        model.Train(x, new Vector<double>(y));

        Vector<double> actual = model.Predict(x);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 5);
    }

    private static ExplainableBoostingClassifier<double> PairClassifier(int pairs, double greedyRatio, int rounds,
        int minSamplesLeaf, int pairBins = 64)
    {
        var (x, y) = PairData();
        var model = new ExplainableBoostingClassifier<double>(new ExplainableBoostingClassifierOptions<double>
        {
            MaxInteractions = pairs, OuterBags = 1, ValidationSize = 0, EarlyStoppingRounds = 0, SmoothingRounds = 0,
            InteractionSmoothingRounds = 0, GreedyRatio = greedyRatio, LearningRate = 0.1, MaxRounds = rounds,
            MinSamplesLeaf = minSamplesLeaf, MaxInteractionBins = pairBins, Seed = 1,
        });
        model.Train(x, new Vector<double>(y.Select(v => v > 6 ? 1.0 : 0.0).ToArray()));
        return model;
    }

    /// <summary>The pair grids used to be boosted for InnerBags rounds, which is 0 by default, so they stayed zero.</summary>
    [Theory]
    [MemberData(nameof(ClassifierPairCases))]
    public void Classifier_pairs_and_greedy_rounds_match_interpret(int pairs, double greedyRatio, int rounds, int minSamplesLeaf,
        double[] expected)
    {
        Matrix<double> actual = PairClassifier(pairs, greedyRatio, rounds, minSamplesLeaf).PredictProbabilities(PairData().X);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i, 1], 6);
    }

    [Theory]
    [InlineData(null, 1)]
    [InlineData(0, 0)]
    [InlineData(2, 2)]
    [InlineData(int.MaxValue, 3)]
    public void ClassifierPreservesAutomaticAndExplicitInteractionCounts(int? count, int expectedPairs)
    {
        var options = new ExplainableBoostingClassifierOptions<double>
        {
            OuterBags = 1, ValidationSize = 0, EarlyStoppingRounds = 0, MaxRounds = 2,
            SmoothingRounds = 0, InteractionSmoothingRounds = 0, Seed = 1
        };
        Assert.Equal(3d, options.InteractionsPerFeature);
        Assert.Equal(int.MaxValue, options.MaxInteractions);
        Assert.Null(options.ConfiguredMaxInteractions);
        // Three features at a quarter of a pair each yield one automatic pair.
        // Asking for MaxValue explicitly must still fit all three pairs.
        options.InteractionsPerFeature = 0.25;
        if (count.HasValue) options.MaxInteractions = count.Value;
        var json = Newtonsoft.Json.JsonConvert.SerializeObject(options);
        var restored = Newtonsoft.Json.JsonConvert.DeserializeObject<ExplainableBoostingClassifierOptions<double>>(json);
        Assert.NotNull(restored);
        var (x, y) = PairData();
        var labels = new Vector<double>(y.Select(v => v > 6 ? 1.0 : 0.0).ToArray());
        foreach (var copy in new[] { options.Clone(), restored })
        {
            Assert.Equal(count, copy.ConfiguredMaxInteractions);
            Assert.Equal(count ?? int.MaxValue, copy.MaxInteractions);
            var model = new ExplainableBoostingClassifier<double>(copy);
            model.Train(x, labels);
            Assert.Equal(expectedPairs, model.InteractionTerms.Count);
        }
    }

    [Theory]
    [InlineData(null)]
    [InlineData(int.MaxValue)]
    [InlineData(0)]
    [InlineData(2)]
    public void SavedClassifierRetainsItsInteractionSettingForRetraining(int? count)
    {
        var (x, y) = PairData();
        var labels = new Vector<double>(y.Select(v => v > 6 ? 1.0 : 0.0).ToArray());
        var options = new ExplainableBoostingClassifierOptions<double>
        {
            InteractionsPerFeature = 0.25, OuterBags = 1, ValidationSize = 0, EarlyStoppingRounds = 0,
            MaxRounds = 2, SmoothingRounds = 0, InteractionSmoothingRounds = 0, Seed = 1
        };
        if (count.HasValue) options.MaxInteractions = count.Value;
        var model = new ExplainableBoostingClassifier<double>(options);
        model.Train(x, labels);
        var loaded = new ExplainableBoostingClassifier<double>();
        loaded.Deserialize(model.Serialize());
        var saved = Assert.IsType<ExplainableBoostingClassifierOptions<double>>(loaded.GetOptions());
        Assert.Equal(count, saved.ConfiguredMaxInteractions);
        Assert.Equal(model.PredictProbabilities(x).ToArray(), loaded.PredictProbabilities(x).ToArray());
        loaded.Train(x, labels);
        Assert.Equal(model.InteractionTerms.Count, loaded.InteractionTerms.Count);
    }

    /// <summary>The pairs were left out of saved classifiers, which then predicted without them.</summary>
    [Fact]
    public void Classifier_pairs_are_saved_with_the_model()
    {
        var model = PairClassifier(pairs: 1, greedyRatio: 0, rounds: 30, minSamplesLeaf: 2, pairBins: 3);
        var loaded = new ExplainableBoostingClassifier<double>();
        loaded.Deserialize(model.Serialize());

        var (pair, grid) = (model.InteractionTerms.Keys.Single(), model.InteractionTerms.Values.Single());
        Assert.Contains(grid.ToArray(), value => value != 0);
        Assert.Equal(grid.ToArray(), loaded.InteractionTerms[pair].ToArray());
        var (x, _) = PairData();
        Assert.Equal(model.PredictProbabilities(x).ToArray(), loaded.PredictProbabilities(x).ToArray());
        Assert.Equal(model.ExplainPrediction(x.GetRow(0)), loaded.ExplainPrediction(x.GetRow(0)));
    }

    /// <summary>A setting the boosting cannot use is refused instead of quietly changing the fit.</summary>
    [Fact]
    public void Unusable_boosting_settings_are_refused()
    {
        var (x, y, _) = Data(1);
        foreach (var set in new Action<ExplainableBoostingMachineOptions>[]
                 {
                     o => o.SmoothingRounds = -1, o => o.InteractionSmoothingRounds = -1, o => o.GreedyRatio = -1,
                     o => o.GreedyRatio = double.NaN, o => o.CyclicProgress = 1.5, o => o.MaxLeaves = 1,
                     o => o.MaxInteractionBins = 1, o => o.MaxInteractions = -1, o => o.InteractionsPerFeature = double.NaN,
                     o => o.EarlyStoppingTolerance = double.NaN,
                 })
        {
            var options = RegressorOptions();
            set(options);
            Assert.Throws<ArgumentOutOfRangeException>(() => new ExplainableBoostingMachineRegression<double>(options).Train(x, y));
        }

        foreach (var set in new Action<ExplainableBoostingClassifierOptions<double>>[]
                 {
                     o => o.SmoothingRounds = -1, o => o.InteractionSmoothingRounds = -1, o => o.GreedyRatio = -1,
                     o => o.CyclicProgress = 1.5, o => o.MaxLeaves = 1, o => o.MaxInteractionBins = 1,
                     o => o.MaxInteractions = -1, o => o.InteractionsPerFeature = double.NaN, o => o.InnerBags = -1,
                 })
        {
            var options = ClassifierOptions();
            set(options);
            Assert.Throws<ArgumentOutOfRangeException>(() => new ExplainableBoostingClassifier<double>(options).Train(x, y));
        }
    }
}
