using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Layers;

/// <summary>Unit tests for <see cref="ValueResidualLayer{T}"/> (ResFormer, arXiv:2410.17897).</summary>
public class ValueResidualLayerTests
{
    private static Tensor<double> R(int[] shape, int seed) => LayerGradientCheck.Random(shape, seed);

    [Fact(Timeout = 30000)]
    public void Forward_TwoInputs_ProducesValueShape()
    {
        var layer = new ValueResidualLayer<double>(featureSize: 6);
        var output = layer.Forward(R(new[] { 2, 5, 6 }, 1), R(new[] { 2, 5, 6 }, 2));
        Assert.Equal(new[] { 2, 5, 6 }, output.Shape.ToArray());
    }

    [Fact(Timeout = 30000)]
    public void Forward_PackedSingleInput_MatchesTwoInputForm()
    {
        var layer = new ValueResidualLayer<double>(featureSize: 3, initialFirstValueWeight: 0.3, initialCurrentValueWeight: 1.7);
        var current = R(new[] { 2, 4, 3 }, 3);
        var first = R(new[] { 2, 4, 3 }, 4);
        var packed = new Tensor<double>(new[] { 2, 4, 6 });
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < 4; t++)
                for (int d = 0; d < 3; d++)
                {
                    packed[b, t, d] = current[b, t, d];
                    packed[b, t, 3 + d] = first[b, t, d];
                }

        var a = layer.Forward(current, first);
        var p = layer.Forward(packed);
        Assert.Equal(new[] { 2, 4, 3 }, p.Shape.ToArray());
        for (int i = 0; i < a.Length; i++) Assert.Equal(a[i], p[i], 12);
    }

    [Fact(Timeout = 30000)]
    public void Initialization_FollowsPaper_HalfAndHalf()
    {
        var layer = new ValueResidualLayer<double>(featureSize: 4);
        Assert.Equal((0.5, 0.5), layer.BlendWeights);
        var current = R(new[] { 1, 3, 4 }, 5);
        var first = R(new[] { 1, 3, 4 }, 6);
        var output = layer.Forward(current, first);
        for (int i = 0; i < output.Length; i++)
            Assert.Equal(0.5 * current[i] + 0.5 * first[i], output[i], 12);
    }

    [Fact(Timeout = 30000)]
    public void Initialization_IdentityOnCurrentValue_WhenFirstWeightZero()
    {
        var layer = new ValueResidualLayer<double>(featureSize: 4, initialFirstValueWeight: 0.0, initialCurrentValueWeight: 1.0);
        var current = R(new[] { 2, 3, 4 }, 7);
        var output = layer.Forward(current, R(new[] { 2, 3, 4 }, 8));
        for (int i = 0; i < output.Length; i++) Assert.Equal(current[i], output[i], 12);
    }

    [Fact(Timeout = 30000)]
    public void Forward_RejectsMismatchedShapes()
    {
        var layer = new ValueResidualLayer<double>(featureSize: 4);
        Assert.Throws<ArgumentException>(() => layer.Forward(R(new[] { 1, 3, 4 }, 1), R(new[] { 1, 2, 4 }, 2)));
        Assert.Throws<ArgumentException>(() => layer.Forward(R(new[] { 1, 3, 5 }, 1)));
    }

    [Fact(Timeout = 60000)]
    public void Gradients_MatchFiniteDifferences_ForBothScalarsAndBothInputs()
    {
        var layer = new ValueResidualLayer<double>(featureSize: 3, initialFirstValueWeight: 0.8, initialCurrentValueWeight: -0.4);
        var inputs = new[] { R(new[] { 2, 3, 3 }, 11), R(new[] { 2, 3, 3 }, 12) };
        LayerGradientCheck.Check(layer, x => layer.Forward(x[0], x[1]), inputs, new[] { 0, 1 });
    }

    [Fact(Timeout = 60000)]
    public void Gradients_MatchFiniteDifferences_PackedForm()
    {
        var layer = new ValueResidualLayer<double>(featureSize: 3);
        var inputs = new[] { R(new[] { 2, 3, 6 }, 13) };
        LayerGradientCheck.Check(layer, x => layer.Forward(x[0]), inputs, new[] { 0 });
    }
}
