using System.Linq;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.NeuralNetworks.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>
/// A layer's own parameter chunks must be complete the first time they are read. A predictor streams its weights
/// layer by layer through that per-layer read, but restores them through slots collected after the whole graph has
/// been brought up. A layer that allocates only on the composite-wide hook reads as empty on the first walk, so its
/// weights came out of the stream later than they go back in: cloning CogVideoX failed with "chunk 14 length 4096
/// does not match parameter length 3072".
/// </summary>
public class OwnParameterMaterializationTests
{
    [Fact]
    public void TemporalConv3D_FirstOwnChunkRead_CoversEveryParameter()
    {
        var layer = new TemporalConv3DLayer<float>(4, 6, kernelDepth: 3);

        long read = layer.GetOwnParameterStateChunks("layer").Sum(chunk => (long)chunk.Tensor.Length);

        Assert.Equal(6 * 4 * 3 + 6, read);
        Assert.Equal(layer.ParameterCount, read);
    }

    [Fact]
    public void DiffusionAttention_FirstOwnChunkRead_CoversEveryParameter()
    {
        var layer = new DiffusionAttentionLayer<float>(queryDimension: 8, contextDimension: 12, headCount: 2);

        long read = layer.GetOwnParameterStateChunks("layer").Sum(chunk => (long)chunk.Tensor.Length);

        Assert.Equal(8 * 8 + 12 * 8 + 12 * 8 + 8 * 8 + 8, read);
        Assert.Equal(layer.ParameterCount, read);
    }
}
