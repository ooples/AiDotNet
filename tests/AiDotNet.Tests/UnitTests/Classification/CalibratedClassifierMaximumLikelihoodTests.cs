using System;
using AiDotNet.Classification;
using AiDotNet.Classification.Calibration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

/// <summary>
/// Issue #2972 bug 3: Platt and beta calibration ran 1,000 fixed-size gradient-descent steps from zero and stopped short
/// of the maximum-likelihood fit (Platt intercept 0.146 where the MLE is 0.320). They are 2- and 3-parameter logistic
/// regressions, now solved by Newton's method to convergence as scikit-learn's _sigmoid_calibration does. The references
/// are statsmodels 0.15's Logit MLEs (Newton, tol 1e-14) on the designs [logit(p), 1] and [log p, -log(1 - p), 1]. For
/// Platt scaling the labels are Platt's targets, (n1 + 1) / (n1 + 2) and 1 / (n0 + 2) (Platt 1999, section 2.2), and
/// scikit-learn 1.10.0's _sigmoid_calibration agrees to 1e-7.
/// </summary>
public class CalibratedClassifierMaximumLikelihoodTests
{
    // 400 rows: score s ~ N(0, 1), uncalibrated p = sigmoid(s), label 1 with probability sigmoid(1.5 s + 0.4).
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var rng = new ReferenceLcg(2024);
        var x = new Matrix<double>(400, 1);
        var y = new Vector<double>(400);
        for (int i = 0; i < 400; i++)
        {
            double s = rng.Normal();
            double u = rng.Uniform();
            x[i, 0] = 1 / (1 + Math.Exp(-s));
            y[i] = u < 1 / (1 + Math.Exp(-(1.5 * s + 0.4))) ? 1 : 0;
        }

        return (x, y);
    }

    private static double Info(CalibratedClassifier<double> model, string key)
        => Convert.ToDouble(model.GetModelMetadata().AdditionalInfo[key]);

    [Fact]
    [Trait("category", "unit")]
    public void PlattScaling_ReachesTheMaximumLikelihoodFit()
    {
        var (x, y) = Data();
        var model = new CalibratedClassifier<double>(new FixedScoreClassifier(),
            new CalibratedClassifierOptions<double> { CalibrationMethod = ProbabilityCalibrationMethod.PlattScaling, Seed = 1 });
        model.Train(x, y);

        Assert.Equal(1.5913308591502626, Info(model, "PlattA"), 6);
        Assert.Equal(0.6629184604761483, Info(model, "PlattB"), 6);
    }

    [Fact]
    [Trait("category", "unit")]
    public void BetaCalibration_ReachesTheMaximumLikelihoodFit()
    {
        var (x, y) = Data();
        var model = new CalibratedClassifier<double>(new FixedScoreClassifier(),
            new CalibratedClassifierOptions<double> { CalibrationMethod = ProbabilityCalibrationMethod.BetaCalibration, Seed = 1 });
        model.Train(x, y);

        Assert.Equal(1.0608757139125435, Info(model, "BetaA"), 5);
        Assert.Equal(2.349439599906088, Info(model, "BetaB"), 5);
        Assert.Equal(-0.28761846608626973, Info(model, "BetaC"), 5);
    }

    // The weighted mean of Platt's targets, whose counts are sums of weights as in scikit-learn: 3/4 and 3/5 for large
    // weights, 1/2 for tiny ones.
    [Theory]
    [InlineData(1e-14, 1.0, 0.5)]
    [InlineData(1.0, 1.0, 0.7318181818181818)]
    [InlineData(1e-14, 2.0, 0.5)]
    [InlineData(1e100, 2.0, 0.6)]
    public void WeightedPlattScaling_FitsTheWeightedMeanOfPlattsTargets(double scale, double negativeWeight, double expected)
    {
        var model = new CalibratedClassifier<double>(new FixedScoreClassifier(),
            new CalibratedClassifierOptions<double>
            {
                CalibrationMethod = ProbabilityCalibrationMethod.PlattScaling,
                Ensemble = CalibrationEnsemble.Off,
                CrossValidationFolds = 3,
                Seed = 1,
            });
        var x = new Matrix<double>(12, 1);
        var y = new Vector<double>(12);
        var weights = new Vector<double>(12);
        for (int i = 0; i < 12; i++)
        {
            x[i, 0] = 0.75;
            y[i] = i < 9 ? 1.0 : 0.0;
            weights[i] = scale * (i < 9 ? 1.0 : negativeWeight);
        }

        var original = weights.ToArray();
        model.Train(x, y, weights);
        Assert.Equal(original, weights.ToArray());
        Assert.Equal(expected, model.PredictProbabilities(x)[0, 1], 6);
    }

    [Fact]
    public void FailedRefitKeepsTheEnsembleUntilAnotherFitSucceeds()
    {
        var options = new CalibratedClassifierOptions<double>
        {
            CalibrationMethod = ProbabilityCalibrationMethod.IsotonicRegression,
            Ensemble = CalibrationEnsemble.On,
            CrossValidationFolds = 3,
            Seed = 7,
        };
        var classifier = new CalibratedClassifier<double>(new FixedScoreClassifier(), options);
        var x = new Matrix<double>(new double[,] { { 0.05 }, { 0.15 }, { 0.2 }, { 0.75 }, { 0.85 }, { 0.95 } });
        var y = new Vector<double>(new[] { 0.0, 0, 0, 1, 1, 1 });
        classifier.Train(x, y);
        var before = classifier.PredictProbabilities(x);
        var parameters = classifier.GetParameters().ToArray();

        void CheckFit()
        {
            Assert.True(classifier.IsTrained);
            Assert.Equal(true, classifier.GetModelMetadata().AdditionalInfo["Ensemble"]);
            Assert.Equal(ProbabilityCalibrationMethod.IsotonicRegression, classifier.CalibrationMethod);
            Assert.Equal(1, classifier.NumFeatures);
            Assert.Equal(new[] { 0.0, 1.0 }, classifier.ClassLabels!.ToArray());
            Assert.Equal(parameters, classifier.GetParameters().ToArray());
            var after = classifier.PredictProbabilities(x);
            for (int i = 0; i < x.Rows; i++)
                Assert.Equal(before[i, 1], after[i, 1]);
        }

        options.CalibrationMethod = ProbabilityCalibrationMethod.PlattScaling;
        var rare = new Vector<double>(new[] { 3.0, 3, 3, 3, 3, 12 });
        Assert.Throws<ArgumentException>(() => classifier.Train(new Matrix<double>(6, 2), rare));
        CheckFit();

        // With seed 7 the last held-out pair is rows 2 and 4. Both earlier folds succeed.
        options.CalibrationMethod = ProbabilityCalibrationMethod.IsotonicRegression;
        var weights = new Vector<double>(new[] { 1.0, 1, 0, 1, 0, 1 });
        var error = Assert.Throws<ArgumentException>("weights", () => classifier.Train(x, y, weights));
        Assert.Contains("positive-weight", error.Message);
        CheckFit();

        options.Ensemble = CalibrationEnsemble.Off;
        classifier.Train(x, y);
        Assert.Equal(false, classifier.GetModelMetadata().AdditionalInfo["Ensemble"]);
    }

    /// <summary>
    /// A base classifier whose positive-class probability is the first feature, whatever it was trained on, so every
    /// cross-validation fold yields exactly the probabilities the reference calibrates.
    /// </summary>
    private sealed class FixedScoreClassifier : ProbabilisticClassifierBase<double>
    {
        public override bool SupportsSampleWeights => true;

        protected override void TrainWeighted(Matrix<double> x, Vector<double> y, Vector<double>? sampleWeights)
            => Train(x, y);

        public override void Train(Matrix<double> x, Vector<double> y)
        {
            NumFeatures = x.Columns;
            ClassLabels = ExtractClassLabels(y);
            NumClasses = ClassLabels.Length;
        }

        public override Matrix<double> PredictProbabilities(Matrix<double> input)
        {
            var probabilities = new Matrix<double>(input.Rows, 2);
            for (int i = 0; i < input.Rows; i++)
            {
                probabilities[i, 1] = input[i, 0];
                probabilities[i, 0] = 1 - input[i, 0];
            }

            return probabilities;
        }

        public override Vector<double> Predict(Matrix<double> input)
        {
            var labels = new Vector<double>(input.Rows);
            for (int i = 0; i < input.Rows; i++) labels[i] = input[i, 0] >= 0.5 ? 1 : 0;
            return labels;
        }

        public override IFullModel<double, Matrix<double>, Vector<double>> Clone() => new FixedScoreClassifier();
    }

    [Fact(Timeout = 60000)]
    public async System.Threading.Tasks.Task TooFewRowsForAModelPerFold_GiveATrainingNotice()
    {
        await System.Threading.Tasks.Task.Yield();
        var x = new Matrix<double>(23, 1);
        var y = new Vector<double>(23);
        for (int i = 0; i < 23; i++)
        {
            x[i, 0] = i * 0.37 % 1.0 + (i % 2);
            y[i] = i % 2;
        }

        var options = new CalibratedClassifierOptions<double>
        {
            CalibrationMethod = ProbabilityCalibrationMethod.IsotonicRegression,
            CrossValidationFolds = 12,
        };
        var model = new CalibratedClassifier<double>(new AiDotNet.Classification.NaiveBayes.GaussianNaiveBayes<double>(), options);
        model.Train(x, y);
        var notices = ((AiDotNet.Interfaces.ITrainingNoticeSource)model).TrainingNotices;
        Assert.Contains("fewer than the 12 folds", Assert.Single(notices));

        options.CrossValidationFolds = 3;
        model.Train(x, y);
        Assert.Empty(((AiDotNet.Interfaces.ITrainingNoticeSource)model).TrainingNotices);
    }
}
