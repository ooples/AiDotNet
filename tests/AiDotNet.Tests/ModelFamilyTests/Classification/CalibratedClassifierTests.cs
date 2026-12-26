using AiDotNet.Models.Options;
using AiDotNet.Enums;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Calibration;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class CalibratedClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.calibration.CalibratedClassifierCV(estimator=sklearn.naive_bayes.GaussianNB(var_smoothing=1e-09), method='isotonic', cv=5, ensemble=False)";

    // Isotonic calibration of out-of-fold probabilities over five folds, then the base refitted on everything:
    // scikit-learn's ensemble=False mode.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new CalibratedClassifier<double>(
            new GaussianNaiveBayes<double>(),
            new CalibratedClassifierOptions<double>
            {
                CalibrationMethod = ProbabilityCalibrationMethod.IsotonicRegression,
                CrossValidationFolds = 5,
                Ensemble = CalibrationEnsemble.Off,
                Seed = 0,
            });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new CalibratedClassifier<double>();
}
