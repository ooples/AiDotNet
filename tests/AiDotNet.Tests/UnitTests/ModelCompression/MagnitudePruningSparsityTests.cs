using System.Linq;
using AiDotNet.ModelCompression;
using AiDotNet.Pruning;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ModelCompression;

/// <summary>
/// Magnitude pruning must prune exactly <c>round(sparsity * n)</c> weights, the budget of
/// <c>torch.nn.utils.prune.l1_unstructured</c> (issue #2912).
/// </summary>
public class MagnitudePruningSparsityTests
{
    private static double[] Distinct(int n) => Enumerable.Range(1, n).Select(i => 0.01 * i).ToArray();

    [Theory]
    [InlineData(0.29, 29)] // 0.29 * 100 = 28.999999999999996: a truncating cast pruned 28
    [InlineData(0.57, 57)] // 56.99999999999999: truncation pruned 56
    [InlineData(0.5, 50)]
    public void MatrixAndTensor_PruneRoundOfSparsityTimesCount(double sparsity, int expected)
    {
        var mp = new MagnitudePruningStrategy<double>();
        var values = Distinct(100);
        var matrix = new Matrix<double>(10, 10);
        for (int i = 0; i < 100; i++) matrix[i / 10, i % 10] = values[i];
        var tensor = new Tensor<double>(new[] { 10, 10 }, new Vector<double>(values));

        var matrixMask = mp.CreateMask(mp.ComputeImportanceScores(matrix), sparsity);
        var tensorMask = mp.CreateMask(mp.ComputeImportanceScores(tensor), sparsity);

        Assert.Equal(expected, matrixMask.GetPrunedIndices().Length);
        Assert.Equal(expected, tensorMask.GetPrunedIndices().Length);
        Assert.Equal(expected / 100.0, matrixMask.GetSparsity(), 12);
    }

    [Fact]
    public void Vector_CountsExistingZerosInsideTheBudget()
    {
        var mp = new MagnitudePruningStrategy<double>();
        var v = new Vector<double>(new[] { 0.0, 0, 2, 3, 4, 5, 6, 7, 8, 9 });

        var half = mp.CreateMask(mp.ComputeImportanceScores(v), 0.5);
        var none = mp.CreateMask(mp.ComputeImportanceScores(v), 0.0);

        // torch l1_unstructured(amount=0.5) prunes 5: the two zeros and 2, 3, 4 (was 6, sparsity 0.6).
        Assert.Equal(5, half.GetPrunedIndices().Length);
        Assert.Equal(0.5, half.GetSparsity(), 12);
        Assert.Equal(new[] { 0, 1, 2, 3, 4 }, half.GetPrunedIndices().OrderBy(i => i).ToArray());
        // Sparsity 0 prunes nothing (was 2).
        Assert.Empty(none.GetPrunedIndices());
    }

    [Fact]
    public void Vector_PrunesRoundOfSparsityTimesCount()
    {
        var mp = new MagnitudePruningStrategy<double>();
        var mask = mp.CreateMask(mp.ComputeImportanceScores(new Vector<double>(Distinct(100))), 0.29);
        Assert.Equal(29, mask.GetPrunedIndices().Length);
    }

    [Fact]
    public void SparsePruningCompression_KeepsExactlyTheRequestedShare()
    {
        var compression = new SparsePruningCompression<double>(sparsityTarget: 0.29);
        var (compressed, _) = compression.Compress(new Vector<double>(Distinct(100)));

        // round(0.29 * 100) = 29 pruned, 71 kept (truncation pruned 28).
        Assert.Equal(71, compressed.Length);
        Assert.Equal(0.30, compressed.ToArray().Min(), 12);
    }
}
