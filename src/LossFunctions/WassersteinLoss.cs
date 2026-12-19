using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.LossFunctions;

/// <summary>
/// Implements the Wasserstein loss function used in Wasserstein Generative Adversarial Networks (WGAN).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Wasserstein loss (also known as Earth Mover's Distance loss) measures the distance between
/// two probability distributions. In the context of GANs, it provides a meaningful gradient signal
/// even when the discriminator (critic) is well-trained.
/// </para>
/// <para>
/// <b>Mathematical Formula:</b>
/// <list type="bullet">
/// <item><description>Loss = mean(predicted * label)</description></item>
/// <item><description>Where label is +1 for real samples, -1 for fake samples</description></item>
/// <item><description>The critic aims to maximize E[critic(real)] - E[critic(fake)]</description></item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> Wasserstein loss is a special way to measure how different two groups of data are.
///
/// Why use Wasserstein loss instead of regular binary cross-entropy?
/// <list type="bullet">
/// <item><description>More stable training - gradients don't vanish when the critic is confident</description></item>
/// <item><description>The loss value correlates with image quality - lower loss means better images</description></item>
/// <item><description>No mode collapse - the generator doesn't get stuck producing the same output</description></item>
/// <item><description>Can train the critic to convergence without breaking training</description></item>
/// </list>
///
/// How it works:
/// <list type="bullet">
/// <item><description>For real images, we want the critic to output high scores (label = +1)</description></item>
/// <item><description>For fake images, we want the critic to output low scores (label = -1)</description></item>
/// <item><description>The loss is simply the average of (score * label)</description></item>
/// <item><description>A well-trained critic gives positive scores to real images and negative scores to fakes</description></item>
/// </list>
///
/// Reference: Arjovsky et al., "Wasserstein GAN" (2017)
/// </para>
/// </remarks>
[LossCategory(LossCategory.Adversarial)]
[LossTask(LossTask.ImageGeneration)]
[LossProperty(IsNonNegative = false, ZeroForIdentical = false, TestInputFormat = LossTestInputFormat.CriticScores, ExpectedOutput = OutputType.Logits)]
public class WassersteinLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Calculates the Wasserstein loss between predicted critic scores and labels.
    /// </summary>
    /// <param name="predicted">The critic's output scores for each sample.</param>
    /// <param name="actual">The labels: +1 for real samples, -1 for fake samples.</param>
    /// <returns>The mean Wasserstein loss across all samples.</returns>
    /// <remarks>
    /// <para>
    /// The loss is computed as the negative mean of (predicted * actual), which means:
    /// <list type="bullet">
    /// <item><description>For real samples (label=+1): we want high predicted scores</description></item>
    /// <item><description>For fake samples (label=-1): we want low predicted scores</description></item>
    /// </list>
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This computes how well the critic is doing at telling real from fake.
    ///
    /// Example:
    /// <list type="bullet">
    /// <item><description>Real image, critic outputs +5, label is +1: contributes +5 (good!)</description></item>
    /// <item><description>Fake image, critic outputs -3, label is -1: contributes +3 (good!)</description></item>
    /// <item><description>Real image, critic outputs -2, label is +1: contributes -2 (bad!)</description></item>
    /// </list>
    ///
    /// The loss is negated so that minimizing the loss = maximizing the Wasserstein distance.
    /// </para>
    /// </remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        // Wasserstein loss: -mean(predicted * actual)
        // We negate because we want to minimize loss (which maximizes the Wasserstein distance)
        T sum = NumOps.Zero;
        sum = NumOps.Add(sum, Engine.DotProduct(predicted, actual));

        // Return negative mean (minimizing this maximizes expected score for real, minimizes for fake)
        T mean = NumOps.Divide(sum, NumOps.FromDouble(predicted.Length));
        return NumOps.Negate(mean);
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        bool isSingletonTrailing = target._shape.Length == predicted._shape.Length - 1
            && predicted._shape.Length > 0
            && predicted._shape[predicted._shape.Length - 1] == 1;

        if (CanUseDirectCpu()
            && predicted.Length > 0
            && predicted.Length == target.Length
            && predicted is not SparseTensor<T>
            && target is not SparseTensor<T>
            && predicted.IsContiguous
            && target.IsContiguous
            && !predicted.HasPendingGpuData
            && !target.HasPendingGpuData
            && (isSingletonTrailing || predicted._shape.AsSpan().SequenceEqual(target._shape.AsSpan())))
        {
            T val = ComputeNegMeanDotDirectCpu(predicted.AsSpan(), target.AsSpan());
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Wasserstein targets are signed critic labels (-1/+1), not class indices.
        // Do NOT one-hot encode — just align singleton dimensions if needed.
        if (target.Shape.Length == predicted.Shape.Length - 1
            && predicted.Shape[predicted.Shape.Length - 1] == 1
            && target.Length == predicted.Length)
        {
            target = Engine.Reshape(target, predicted.Shape.ToArray());
        }
        // Wasserstein = -mean(target * predicted)
        var product = Engine.TensorMultiply(target, predicted);
        var allAxes = Enumerable.Range(0, product.Shape.Length).ToArray();
        var mean = Engine.ReduceMean(product, allAxes, keepDims: false);
        return Engine.TensorNegate(mean);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeNegMeanDotDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> tSpan)
    {
        int n = pSpan.Length;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tSpan));
            for (int i = 0; i < n; i++)
            {
                sum += Unsafe.Add(ref pRef, i) * Unsafe.Add(ref tRef, i);
            }

            double res = -(sum / n);
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tSpan));
            for (int i = 0; i < n; i++)
            {
                sum += (double)Unsafe.Add(ref pRef, i) * Unsafe.Add(ref tRef, i);
            }

            float res = (float)(-(sum / n));
            return Unsafe.As<float, T>(ref res);
        }
    }
}
