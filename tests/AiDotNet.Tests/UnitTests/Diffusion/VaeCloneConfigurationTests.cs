using AiDotNet.Diffusion.VAE;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// A clone is rebuilt by calling the constructor with the configuration the instance still holds. AudioVAE and
/// Causal3DVAE kept their stage widths but not their residual depth or GroupNorm grouping, so a clone of a VAE built
/// with one residual block per stage came back with the default two and a different parameter count.
/// </summary>
public class VaeCloneConfigurationTests
{
    [Fact]
    public void AudioVae_Clone_KeepsDepthAndGrouping()
    {
        using var vae = new AudioVAE<float>(blockOutChannels: [16, 32, 64], layersPerBlock: 1, normGroups: 16, seed: 3);
        var clone = (AudioVAE<float>)vae.Clone();

        using var defaultDepth = new AudioVAE<float>(blockOutChannels: [16, 32, 64], normGroups: 16);
        Assert.NotEqual(defaultDepth.ParameterCount, vae.ParameterCount);
        Assert.Equal(vae.ParameterCount, clone.ParameterCount);
    }

    [Fact]
    public void Causal3DVae_Clone_KeepsDepthAndGrouping()
    {
        using var vae = new Causal3DVAE<float>(blockOutChannels: [16, 32, 32, 64], layersPerBlock: 1, normGroups: 16, seed: 3);
        var clone = (Causal3DVAE<float>)vae.Clone();

        Assert.Equal(vae.ParameterCount, clone.ParameterCount);
    }

    [Fact]
    public void AudioVae_BaseChannels_BuildsAudioLdmProportions()
    {
        using var fromBase = new AudioVAE<float>(baseChannels: 32);
        using var explicitWidths = new AudioVAE<float>(blockOutChannels: [32, 64, 128]);

        Assert.Equal(explicitWidths.ParameterCount, fromBase.ParameterCount);
    }

    [Fact]
    public void AudioVae_BuiltFromBaseChannels_ClonesToTheSameNetwork()
    {
        // The base width is a constructor argument like any other: a clone must replay it, not match it to the seed.
        using var vae = new AudioVAE<float>(baseChannels: 32, seed: 5);
        var clone = (AudioVAE<float>)vae.Clone();

        Assert.Equal(vae.ParameterCount, clone.ParameterCount);
    }

    [Fact]
    public void Causal3DVae_BaseChannels_BuildsCogVideoXProportions()
    {
        using var fromBase = new Causal3DVAE<float>(baseChannels: 32);
        using var explicitWidths = new Causal3DVAE<float>(blockOutChannels: [32, 64, 64, 128]);

        Assert.Equal(explicitWidths.ParameterCount, fromBase.ParameterCount);
    }
}
