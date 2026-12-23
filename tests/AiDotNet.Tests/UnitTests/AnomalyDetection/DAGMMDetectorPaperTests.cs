using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using System.Threading.Tasks;
using static AiDotNet.Tests.UnitTests.AnomalyDetection.NeuralDetectorReferenceTests;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Zong et al. 2018, equations 1 to 7. The expected values are the paper's equations with PyTorch's gradients
/// (scripts/reference-fixtures/anomaly_neural.py); the authors published no code. The comparison of whole detectors is in
/// <see cref="NeuralDetectorReferenceTests"/>.
/// </summary>
public class DAGMMDetectorPaperTests
{
    /// <summary>Ten joint steps give the reference's objective, weights and energies.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task Objective_TrainsAllPartsTogether(int index)
    {
        await Task.Yield();
        var expected = Child(Child(Fixture.Value, "mixture"), index);
        int mixtures = Child(expected, "mixtures").Value<int>();
        double ridge = Child(expected, "ridge").Value<double>();
        var blocks = MixtureNetwork<double>.Blocks(5, new[] { 6, 4 }, 2, new[] { 7 }, mixtures, ActivationFunction.Tanh, 0.0);
        var network = MixtureNetwork<double>.Restore(blocks, new Vector<double>(Values(expected, "weights")));
        double[] rows = Values(expected, "rows");
        double[] losses = Values(expected, "losses");
        for (int step = 0; step < losses.Length; step++)
        {
            var batch = AnomalyTensorOps.FromDoubles<double>(rows.Skip(60 * (step % 2)).Take(60).ToArray(), 12, 5);
            double loss = network.Train(batch, new Random(0), Child(expected, "energyWeight").Value<double>(),
                Child(expected, "penalty").Value<double>(), ridge, 0.01, 1e-3);
            Assert.Equal(losses[step], loss, 1e-8 * Math.Max(1.0, Math.Abs(losses[step])));
        }

        AssertClose(Values(expected, "trainedWeights"), network.Parameters.ToArray(), 1e-7);
        double[] features = network.Features(AnomalyTensorOps.FromDoubles<double>(rows, 24, 5));
        AssertClose(Values(expected, "energies"),
            MixtureEnergy.Fit(features, network.Memberships(features), mixtures, ridge).Energies(features), 1e-6);
    }

    [Fact(Timeout = 120000)]
    public async Task Detector_ChecksItsOptionsAndInput()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => new DAGMMDetector<double>(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DAGMMDetector<double>(hiddenSizes: new[] { 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DAGMMDetector<double>(estimationSizes: Array.Empty<int>()));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DAGMMDetector<double>(numMixtures: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DAGMMDetector<double>(energyWeight: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DAGMMDetector<double>(covariancePenalty: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DAGMMDetector<double>(covarianceRegularization: 0));

        var detector = new DAGMMDetector<double>(epochs: 2);
        Assert.Equal(new[] { 60, 30, 10 }, detector.HiddenSizes);
        Assert.Equal(new[] { 10 }, detector.EstimationSizes);
        Assert.Equal((1, 4, 0.1, 0.005), (detector.LatentDim, detector.NumMixtures, detector.EnergyWeight, detector.CovariancePenalty));

        // Equal rows standardize to zero, whose length nothing can be divided by
        detector.Fit(new Matrix<double>(3, 4));
        Assert.All(detector.ScoreAnomalies(new Matrix<double>(3, 4)).ToArray(), s => Assert.True(Math.Abs(s) < double.PositiveInfinity));
        detector.Fit(new Matrix<double>(1, 4));
        Assert.Throws<ArgumentException>(() => detector.ScoreAnomalies(new Matrix<double>(1, 2)));
        var missing = new Matrix<double>(2, 4);
        missing[0, 0] = double.NaN;
        Assert.Throws<ArgumentException>(() => detector.Fit(missing));
        Assert.Throws<ArgumentException>(() => detector.ScoreAnomalies(missing));
    }

    /// <summary>Saved, loaded and copied detectors score and label like the original, in double and in float.</summary>
    [Fact(Timeout = 120000)]
    public async Task Detector_SurvivesSavingAndCopying()
    {
        await Task.Yield();
        var (train, query) = NeuralDetectorReferenceTests.Data();
        CheckCopies<double>(train, query);
        CheckCopies<float>(Single(train), Single(query));
    }

    private static void CheckCopies<T>(Matrix<T> train, Matrix<T> query)
    {
        DAGMMDetector<T> New() => new(2, new[] { 8 }, new[] { 6 }, 2, 5, 0.01, 64);
        var detector = New();
        detector.Fit(train);
        var loaded = New();
        loaded.Deserialize(detector.Serialize());
        foreach (var copy in new[] { loaded, (DAGMMDetector<T>)detector.DeepCopy() })
        {
            Assert.Equal(detector.ScoreAnomalies(query).ToArray(), copy.ScoreAnomalies(query).ToArray());
            Assert.Equal(detector.Predict(query).ToArray(), copy.Predict(query).ToArray());
        }
    }
}
