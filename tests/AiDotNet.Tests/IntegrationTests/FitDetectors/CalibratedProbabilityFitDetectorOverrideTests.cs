using AiDotNet.Enums;
using AiDotNet.FitDetectors;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Tests.Helpers;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.FitDetectors;

// DetectFit computes the calibration once for the fit type and the confidence level. A subclass that overrides either
// protected method must still have its override used.
public class CalibratedProbabilityFitDetectorOverrideTests
{
    private sealed class OverridingDetector : CalibratedProbabilityFitDetector<double, Matrix<double>, Vector<double>>
    {
        protected override FitType DetermineFitType(ModelEvaluationData<double, Matrix<double>, Vector<double>> evaluationData)
            => FitType.Unstable;

        protected override double CalculateConfidenceLevel(ModelEvaluationData<double, Matrix<double>, Vector<double>> evaluationData)
            => 0.25;
    }

    [Fact]
    public void DetectFit_UsesASubclassesOverrides()
    {
        var (trainActual, trainPredicted) = FitDetectorTestHelper.CreateVectorsWithTargetMse(0.01);
        var (validActual, validPredicted) = FitDetectorTestHelper.CreateVectorsWithTargetMse(0.012);
        var (testActual, testPredicted) = FitDetectorTestHelper.CreateVectorsWithTargetMse(0.011);
        var data = FitDetectorTestHelper.CreateEvaluationData(
            trainActual, trainPredicted, validActual, validPredicted, testActual, testPredicted,
            features: FitDetectorTestHelper.CreateFeatureMatrix(trainActual.Length, 3));

        var result = new OverridingDetector().DetectFit(data);

        Assert.Equal(FitType.Unstable, result.FitType);
        Assert.Equal(0.25, result.ConfidenceLevel);
    }
}
