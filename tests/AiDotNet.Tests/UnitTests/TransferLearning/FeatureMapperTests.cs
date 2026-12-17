using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TransferLearning.FeatureMapping;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.TransferLearning;

public class FeatureMapperTests
{
    [Fact(Timeout = 60000)]
    public async Task LinearFeatureMapper_InitializesCorrectly()
    {
        // Arrange & Act
        var mapper = new LinearFeatureMapper<double>();

        // Assert
        Assert.False(mapper.IsTrained);
    }

    [Fact(Timeout = 60000)]
    public async Task LinearFeatureMapper_TrainsSuccessfully()
    {
        // Arrange
        var mapper = new LinearFeatureMapper<double>();
        var sourceData = new Matrix<double>(10, 5);
        var targetData = new Matrix<double>(10, 3);

        // Fill with some data
        for (int i = 0; i < 10; i++)
        {
            for (int j = 0; j < 5; j++)
            {
                sourceData[i, j] = i + j * 0.1;
            }
            for (int j = 0; j < 3; j++)
            {
                targetData[i, j] = i * 0.5 + j;
            }
        }

        // Act
        mapper.Train(sourceData, targetData);

        // Assert
        Assert.True(mapper.IsTrained);
        Assert.True(mapper.GetMappingConfidence() >= 0.0);
        Assert.True(mapper.GetMappingConfidence() <= 1.0);
    }

    [Fact(Timeout = 60000)]
    public async Task LinearFeatureMapper_MapToTarget_WorksAfterTraining()
    {
        // Arrange
        var mapper = new LinearFeatureMapper<double>();
        var sourceData = new Matrix<double>(10, 5);
        var targetData = new Matrix<double>(10, 3);

        for (int i = 0; i < 10; i++)
        {
            for (int j = 0; j < 5; j++)
            {
                sourceData[i, j] = i + j * 0.1;
            }
            for (int j = 0; j < 3; j++)
            {
                targetData[i, j] = i * 0.5 + j;
            }
        }

        mapper.Train(sourceData, targetData);

        var testData = new Matrix<double>(5, 5);
        for (int i = 0; i < 5; i++)
        {
            for (int j = 0; j < 5; j++)
            {
                testData[i, j] = i + j;
            }
        }

        // Act
        var mapped = mapper.MapToTarget(testData, 3);

        // Assert
        Assert.Equal(5, mapped.Rows);
        Assert.Equal(3, mapped.Columns);
    }

    [Fact(Timeout = 60000)]
    public async Task LinearFeatureMapper_ThrowsWhenNotTrained()
    {
        // Arrange
        var mapper = new LinearFeatureMapper<double>();
        var testData = new Matrix<double>(5, 5);

        // Act & Assert
        Assert.Throws<InvalidOperationException>(() =>
        {
            mapper.MapToTarget(testData, 3);
        });
    }

    private static (Matrix<double> Source, Matrix<double> Target) SpectralData()
    {
        var source = new Matrix<double>(12, 3);
        for (int i = 0; i < 12; i++)
        {
            source[i, 0] = Math.Sin(0.9 * i) * 3 + i * 0.2;
            source[i, 1] = Math.Cos(0.5 * i) + 0.3 * i;
            source[i, 2] = Math.Sin(1.7 * i + 0.4) * 0.5;
        }

        var target = new Matrix<double>(10, 2);
        for (int j = 0; j < 10; j++)
        {
            target[j, 0] = 2 * Math.Cos(0.8 * j) + 5;
            target[j, 1] = Math.Sin(1.1 * j) * 0.7 - 0.1 * j;
        }

        return (source, target);
    }

    // Expected values: scikit-learn 1.10.0 PCA(n_components=2, svd_solver="full") of each domain,
    // A = Vs^T diag(sqrt(var_t / var_s)) Vt, MapToTarget = (x - mean_s) A + mean_t,
    // MapToSource = (z - mean_t) numpy.linalg.pinv(A) + mean_s, confidence = sum_i sqrt(p_s,i p_t,i) over the two
    // aligned components with p = explained_variance_ / sum over all components (scratchpad lfm_ref.py, issue #3012).
    [Fact(Timeout = 60000)]
    public async Task LinearFeatureMapper_MatchesPcaSubspaceAlignmentReference()
    {
        await Task.Yield();
        var (source, target) = SpectralData();
        var mapper = new LinearFeatureMapper<double>();
        mapper.Train(source, target);

        var toTarget = mapper.MapToTarget(source.GetSubMatrix(0, 0, 3, 3), 2);
        double[,] expectedTarget =
        {
            { 4.239185278490533, -0.6890494481527141 },
            { 6.019744737391352, -0.612557485771694 },
            { 6.557049333231176, -0.6216544434232292 },
        };
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 2; j++)
                Assert.Equal(expectedTarget[i, j], toTarget[i, j], 8);

        var toSource = mapper.MapToSource(target.GetSubMatrix(0, 0, 2, 2), 3);
        double[,] expectedSource =
        {
            { 3.839252326556256, 2.2762648499924447, -0.02699592051727859 },
            { 2.8633036609552285, 3.205788700075075, -0.05988248704856743 },
        };
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 3; j++)
                Assert.Equal(expectedSource[i, j], toSource[i, j], 8);

        Assert.Equal(0.9857829074812192, mapper.GetMappingConfidence(), 8);
    }

    [Fact(Timeout = 60000)]
    public async Task LinearFeatureMapper_IsLearnedFromData_AndMapToSourceInvertsMapToTarget()
    {
        await Task.Yield();
        var (source, _) = SpectralData();
        var target = new Matrix<double>(9, 3);
        for (int j = 0; j < 9; j++)
        {
            target[j, 0] = Math.Cos(0.8 * j) + 1;
            target[j, 1] = Math.Sin(1.1 * j) * 2 - 0.4 * j;
            target[j, 2] = Math.Cos(2.3 * j + 0.1) * 0.6;
        }

        var mapper = new LinearFeatureMapper<double>();
        mapper.Train(source, target);

        // Equal dimensions and full rank: the map is invertible, so the round trip is the identity.
        var rows = source.GetSubMatrix(0, 0, 4, 3);
        var roundTrip = mapper.MapToSource(mapper.MapToTarget(rows, 3), 3);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 3; j++)
                Assert.Equal(rows[i, j], roundTrip[i, j], 9);

        // The source mean maps onto the target mean.
        var sourceMean = new Matrix<double>(1, 3);
        var targetMean = new double[3];
        for (int j = 0; j < 3; j++)
        {
            double sum = 0;
            for (int i = 0; i < source.Rows; i++) sum += source[i, j];
            sourceMean[0, j] = sum / source.Rows;
            sum = 0;
            for (int i = 0; i < target.Rows; i++) sum += target[i, j];
            targetMean[j] = sum / target.Rows;
        }

        var mappedMean = mapper.MapToTarget(sourceMean, 3);
        for (int j = 0; j < 3; j++) Assert.Equal(targetMean[j], mappedMean[0, j], 9);

        // A rescaled, shifted source gives a different map.
        var scaled = new Matrix<double>(source.Rows, 3);
        for (int i = 0; i < source.Rows; i++)
            for (int j = 0; j < 3; j++)
                scaled[i, j] = 100 * source[i, j] + 7;
        var other = new LinearFeatureMapper<double>();
        other.Train(scaled, target);
        var a = mapper.MapToTarget(rows, 3);
        var b = other.MapToTarget(rows, 3);
        double maxDiff = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 3; j++)
                maxDiff = Math.Max(maxDiff, Math.Abs(a[i, j] - b[i, j]));
        Assert.True(maxDiff > 1.0, $"maps trained on different data agree (max diff {maxDiff})");
    }
}
