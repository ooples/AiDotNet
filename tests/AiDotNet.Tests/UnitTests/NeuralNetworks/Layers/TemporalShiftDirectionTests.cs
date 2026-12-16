using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>
/// Regression tests for issue #2986: the shift directions must match the reference
/// Temporal Shift Module (mit-han-lab temporal_shift.py, <c>TemporalShift.shift</c>):
/// <c>out[:, :-1, :fold] = x[:, 1:, :fold]</c> and <c>out[:, 1:, fold:2*fold] = x[:, :-1, fold:2*fold]</c>.
/// </summary>
public class TemporalShiftDirectionTests
{
    [Fact]
    public void Forward_MatchesReferenceShiftDirections()
    {
        var tsm = new TemporalShiftLayer<double>(shiftedChannelRatio: 4);
        var x = new Tensor<double>(new[] { 1, 3, 8, 1, 1 });
        for (int i = 0; i < x.Length; i++) x.SetFlat(i, i + 1);

        var y = tsm.Forward(x);

        // Reference outputs (torch replay of TemporalShift.shift, fold = 8 / 4 = 2), all 8 channels per frame.
        double[][] expected =
        {
            new double[] { 9, 10, 0, 0, 5, 6, 7, 8 },
            new double[] { 17, 18, 3, 4, 13, 14, 15, 16 },
            new double[] { 0, 0, 11, 12, 21, 22, 23, 24 },
        };

        Assert.Equal(new[] { 1, 3, 8, 1, 1 }, y.Shape.ToArray());
        for (int t = 0; t < 3; t++)
            for (int c = 0; c < 8; c++)
                Assert.Equal(expected[t][c], y.GetFlat(t * 8 + c), 12);
    }

    [Fact]
    public void Forward_Unbatched_MatchesReferenceShiftDirections()
    {
        var tsm = new TemporalShiftLayer<double>(shiftedChannelRatio: 4);
        var x = new Tensor<double>(new[] { 3, 8, 1, 1 });
        for (int i = 0; i < x.Length; i++) x.SetFlat(i, i + 1);

        var y = tsm.Forward(x);

        // Frame 0, group 1 gets frame 1; frame 2, group 2 gets frame 1.
        Assert.Equal(9, y.GetFlat(0), 12);
        Assert.Equal(10, y.GetFlat(1), 12);
        Assert.Equal(0, y.GetFlat(2), 12);
        Assert.Equal(11, y.GetFlat(2 * 8 + 2), 12);
        Assert.Equal(12, y.GetFlat(2 * 8 + 3), 12);
        Assert.Equal(0, y.GetFlat(2 * 8 + 0), 12);
    }
}
