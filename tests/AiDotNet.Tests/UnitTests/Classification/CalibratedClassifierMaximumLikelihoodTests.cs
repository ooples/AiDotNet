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
/// are statsmodels 0.15's Logit MLEs (Newton, tol 1e-14) on the designs [logit(p), 1] and [log p, -log(1 - p), 1].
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

        Assert.Equal(1.6264830005023534, Info(model, "PlattA"), 6);
        Assert.Equal(0.6722553094773646, Info(model, "PlattB"), 6);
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

    /// <summary>
    /// A base classifier whose positive-class probability is the first feature, whatever it was trained on, so every
    /// cross-validation fold yields exactly the probabilities the reference calibrates.
    /// </summary>
    private sealed class FixedScoreClassifier : ProbabilisticClassifierBase<double>
    {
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
    public async System.Threading.Tasks.Task TooFewRowsForAModelPerFold_CalibratesOneModel_AndGivesATrainingNotice()
    {
        await System.Threading.Tasks.Task.Yield();

        // Six rows of the second class: too few for ten folds, enough for three.
        var x = new Matrix<double>(40, 1);
        var y = new Vector<double>(40);
        for (int i = 0; i < 40; i++)
        {
            y[i] = i % 7 == 6 || i == 0 ? 1.0 : 0.0;
            x[i, 0] = i * 0.37 % 1.0 + 0.5 * y[i];
        }

        var (automatic, notices) = Fit(CalibrationEnsemble.Automatic, 10);
        Assert.Contains("fewer than the 10 folds", Assert.Single(notices));
        var (off, none) = Fit(CalibrationEnsemble.Off, 10);
        Assert.Empty(none);
        Assert.Equal(off, automatic);
        Assert.Empty(Fit(CalibrationEnsemble.Automatic, 3).Notices);

        (double[] Probabilities, System.Collections.Generic.IReadOnlyList<string> Notices) Fit(CalibrationEnsemble ensemble, int folds)
        {
            var model = new CalibratedClassifier<double>(
                new AiDotNet.Classification.NaiveBayes.GaussianNaiveBayes<double>(),
                new CalibratedClassifierOptions<double>
                {
                    CalibrationMethod = ProbabilityCalibrationMethod.IsotonicRegression,
                    CrossValidationFolds = folds,
                    Ensemble = ensemble,
                    Seed = 1,
                });
            model.Train(x, y);
            return (model.PredictProbabilities(x).GetColumn(1).ToArray(), ((ITrainingNoticeSource)model).TrainingNotices);
        }
    }
}
