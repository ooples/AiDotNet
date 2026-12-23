namespace AiDotNet.Enums;

/// <summary>The distribution a GAN draws its noise from.</summary>
public enum GanLatentDistribution
{
    /// <summary>Every value between -1 and 1 is equally likely, as in the DCGAN paper.</summary>
    Uniform = 0,

    /// <summary>The standard normal distribution, as in most later GANs.</summary>
    Normal = 1,
}
