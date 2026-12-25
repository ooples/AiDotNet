using System;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.AngleBased;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// The settings that a detector's scores depend on are part of its file: loaded into a detector with other settings, it
/// scores as it did when it was saved.
/// </summary>
public class SavedDetectorSettingsTests
{
    private static Matrix<double> Rows()
    {
        var x = new Matrix<double>(30, 3);
        for (int i = 0; i < 30; i++)
        {
            x[i, 0] = i * 7 % 20 / 10.0;
            x[i, 1] = i * i * 3 % 17 / 8.0;
            x[i, 2] = i * 11 % 13 / 6.0;
        }

        return x;
    }

    private static Matrix<double> Queries() => new(new[,] { { 0.5, 0.5, 0.5 }, { 3.0, 3.0, 3.0 }, { 1.0, 2.0, 0.0 }, { 0.25, 1.75, 1.5 } });

    private static (AnomalyDetectorBase<double> Set, AnomalyDetectorBase<double> Default) Create(string name) => name switch
    {
        "OneClassSVM" => (new OneClassSVM<double>(nu: 0.2, gamma: 0.7, tolerance: 1e-12), new OneClassSVM<double>()),
        "OCSVM" => (new OCSVMDetector<double>(nu: 0.2, gamma: 0.7), new OCSVMDetector<double>()),
        "INFLO" => (new INFLODetector<double>(k: 4), new INFLODetector<double>()),
        "LoOP" => (new LoOPDetector<double>(k: 4, lambda: 2.0), new LoOPDetector<double>()),
        "COF" => (new COFDetector<double>(k: 4), new COFDetector<double>()),
        "PCA" => (new PCADetector<double>(standardize: false, projectionDistance: false), new PCADetector<double>()),
        "ABOD" => (new ABODDetector<double>(distanceWeighted: true), new ABODDetector<double>()),
        "FastABOD" => (new FastABODDetector<double>(k: 9, distanceWeighted: true), new FastABODDetector<double>()),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown detector."),
    };

    [Theory]
    [InlineData("OneClassSVM")]
    [InlineData("OCSVM")]
    [InlineData("INFLO")]
    [InlineData("LoOP")]
    [InlineData("COF")]
    [InlineData("PCA")]
    [InlineData("ABOD")]
    [InlineData("FastABOD")]
    public void LoadedDetector_ScoresWithTheSavedSettings(string name)
    {
        var (detector, loaded) = Create(name);
        var (_, other) = Create(name);
        detector.Fit(Rows());
        other.Fit(Rows());
        var expected = detector.ScoreAnomalies(Queries()).ToArray();
        Assert.NotEqual(expected, other.ScoreAnomalies(Queries()).ToArray());

        loaded.Deserialize(detector.Serialize());
        Assert.Equal(expected, loaded.ScoreAnomalies(Queries()).ToArray());
        Assert.Equal(detector.Predict(Queries()).ToArray(), loaded.Predict(Queries()).ToArray());

        // Fitting it again uses the saved settings too.
        loaded.Fit(Rows());
        Assert.Equal(expected, loaded.ScoreAnomalies(Queries()).ToArray());
    }

    [Fact]
    public void LoadedOneClassSvm_MatchesScikitLearn()
    {
        // scikit-learn 1.10.0: m = OneClassSVM(nu=0.2, gamma=0.7, tol=1e-12).fit(rows); -m.decision_function(queries) / (0.2 * 30)
        // gives -0.027683020748855, 0.239130593420353, 0.038109481269579 and 0.019416285560316. LIBSVM trains on a kernel rounded to
        // single precision. These are the same algorithm's answers with the kernel in double precision; with the rounded
        // kernel it gives scikit-learn's numbers to 13 decimals.
        double[] expected = { -0.027683026127615, 0.239130591817848, 0.038109481407181, 0.019416282337314 };
        var (detector, loaded) = Create("OneClassSVM");
        detector.Fit(Rows());
        loaded.Deserialize(detector.Serialize());

        Assert.Equal(0.7, ((OneClassSVM<double>)loaded).Gamma);
        var actual = loaded.ScoreAnomalies(Queries());
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }
}
