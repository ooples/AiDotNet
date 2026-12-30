using System;
using AiDotNet.Interfaces;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Reverse diffusion over a strided subset of the training timesteps (DDPM respacing, Nichol and Dhariwal 2021,
/// section 4; the coefficients diffusers' DDPMScheduler uses for a custom timestep subset).
/// </summary>
/// <remarks>
/// <para>
/// A jump from timestep <c>t</c> to <c>t' = t - stride</c> uses the respaced coefficients
/// <c>alpha~ = alphaBar_t / alphaBar_t'</c> and <c>beta~ = 1 - alpha~</c>, with <c>alphaBar_t' = 1</c> when the jump
/// goes past timestep 0. The posterior mean is <c>(x_t - beta~ / sqrt(1 - alphaBar_t) eps) / sqrt(alpha~)</c>, and noise
/// is added only when another jump follows. Using the single-step <c>beta_t</c> and <c>alpha_t</c> for a jump of
/// several steps leaves most of the starting noise in the sample, and adding noise after the last jump puts more back.
/// </para>
/// </remarks>
internal static class RespacedDiffusion<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    /// <summary>The visited timesteps, from <paramref name="totalSteps"/> - 1 down by the stride, ending at or above 0.</summary>
    internal static int Stride(int totalSteps, int samplingSteps) => Math.Max(1, totalSteps / Math.Max(samplingSteps, 1));

    /// <summary>
    /// One respaced reverse jump from <paramref name="t"/> to <paramref name="t"/> - <paramref name="stride"/>.
    /// </summary>
    /// <param name="xt">The current sample.</param>
    /// <param name="predictedNoise">The denoiser's noise estimate at <paramref name="t"/>.</param>
    /// <param name="alphasCumprod">alphaBar for every training timestep.</param>
    /// <param name="t">The current timestep.</param>
    /// <param name="stride">The jump length.</param>
    /// <param name="posteriorVariance">
    /// True for the posterior variance <c>beta~ (1 - alphaBar_t') / (1 - alphaBar_t)</c> (DDPM "fixed small"); false for
    /// <c>beta~</c> ("fixed large").
    /// </param>
    /// <param name="sampleNoise">Draws standard-normal noise of the sample's length; called only when noise is added.</param>
    internal static Vector<T> Step(Vector<T> xt, Vector<T> predictedNoise, Vector<T> alphasCumprod, int t, int stride,
        bool posteriorVariance, Func<int, Vector<T>> sampleNoise)
    {
        var engine = AiDotNetEngine.Current;
        int previous = t - stride;
        double alphaBar = Ops.ToDouble(alphasCumprod[t]);
        double alphaBarPrevious = previous >= 0 ? Ops.ToDouble(alphasCumprod[previous]) : 1.0;
        double alpha = Math.Max(alphaBar / Math.Max(alphaBarPrevious, 1e-12), 1e-12);
        double beta = Math.Max(0.0, 1.0 - alpha);

        T noiseScale = Ops.FromDouble(beta / Math.Sqrt(Math.Max(1.0 - alphaBar, 1e-20)));
        var mean = engine.Divide(engine.Subtract(xt, engine.Multiply(predictedNoise, noiseScale)), Ops.FromDouble(Math.Sqrt(alpha)));
        const double MaxStateMagnitude = 10.0;
        var bound = Ops.FromDouble(MaxStateMagnitude);
        var negBound = Ops.FromDouble(-MaxStateMagnitude);
        mean = engine.TensorClamp(Tensor<T>.FromVector(mean), negBound, bound).ToVector();
        if (previous < 0) return mean;

        double variance = posteriorVariance ? beta * (1.0 - alphaBarPrevious) / Math.Max(1.0 - alphaBar, 1e-20) : beta;
        var next = engine.Add(mean, engine.Multiply(sampleNoise(xt.Length), Ops.FromDouble(Math.Sqrt(Math.Max(variance, 0.0)))));
        return engine.TensorClamp(Tensor<T>.FromVector(next), negBound, bound).ToVector();
    }
}
