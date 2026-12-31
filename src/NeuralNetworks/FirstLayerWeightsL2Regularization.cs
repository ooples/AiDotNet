using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Regularization;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// L2 on the first graph convolution's weights only, as Kipf and Welling 2017 (Sec. 5.2) state it.
/// </summary>
/// <remarks>
/// It is plain L2; <see cref="NeuralNetworkBase{T}.DecayExcludedParameters"/> exempts every other parameter, on the
/// uncompiled and the compiled step alike. An optimizer the caller supplies with ordinary L2 decays every parameter.
/// </remarks>
internal sealed class FirstLayerWeightsL2Regularization<T> : L2Regularization<T, Tensor<T>, Tensor<T>>
{
    public FirstLayerWeightsL2Regularization(double strength)
        : base(new RegularizationOptions { Type = RegularizationType.L2, Strength = strength, L1Ratio = 0.0 })
    {
        // 1 - strength multiplies weights where L2 is applied as shrinkage, so outside [0, 1] it would flip or grow them.
        if (strength < 0.0 || strength > 1.0 || double.IsNaN(strength))
            throw new ArgumentOutOfRangeException(nameof(strength), strength, "L2 strength must be in [0, 1].");
    }
}
