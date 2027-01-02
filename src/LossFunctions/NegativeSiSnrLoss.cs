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
/// Negative scale-invariant signal-to-noise ratio, with utterance-level permutation-invariant training
/// (Luo &amp; Mesgarani 2019, Sec. III-D; Le Roux et al. 2019).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// For an estimate <c>ŝ</c> and a reference <c>s</c>, both made zero-mean over time:
/// <c>s_target = (⟨ŝ, s⟩ / ‖s‖²) s</c>, <c>e_noise = ŝ − s_target</c>, and
/// <c>SI-SNR = 10 log10(‖s_target‖² / ‖e_noise‖²)</c>. Rescaling the estimate does not change it, so a
/// separator is not rewarded for matching loudness. The loss is its negative, so it can be below zero.
/// </para>
/// <para>
/// A separator's output channels have no fixed order, so for <c>[batch, sources, samples]</c> each example
/// takes the assignment of estimates to references with the highest mean SI-SNR, found exactly by the
/// Hungarian method on the pairwise SI-SNR matrix; the gradient flows only through that assignment, which is
/// permutation-invariant training. Rank 1 or 2 inputs are a single source.
/// </para>
/// <para>
/// <b>For Beginners:</b> SI-SNR asks "how much of the estimate is the right signal, and how much is
/// leftover noise", ignoring overall volume. Higher is better, so training minimizes its negative.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Reconstruction)]
[LossTask(LossTask.Denoising)]
[LossProperty(IsNonNegative = false, ZeroForIdentical = false, ZeroDerivativeForIdentical = false,
    HasStandardGradientSign = false, ExpectedOutput = OutputType.Continuous)]
public class NegativeSiSnrLoss<T> : LossFunctionBase<T>
{
    // Keeps both energies away from zero, as the reference implementations do.
    private const double Epsilon = 1e-8;
    private static readonly double DecibelsPerNeper = 10.0 / Math.Log(10.0);

    /// <summary>
    /// Negative SI-SNR of ONE estimated signal against ONE reference.
    /// </summary>
    /// <remarks>
    /// A flat vector carries no source axis, so it is scored as a single signal with no permutation
    /// search. For several sources keep the [batch, sources, samples] layout and use
    /// <see cref="ComputeTapeLoss"/>, which scores every source assignment and keeps the best; flattening
    /// separated sources into this overload would score them as one concatenated waveform.
    /// </remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        int n = predicted.Length;
        T epsilon = NumOps.FromDouble(Epsilon);
        T minusTenOverLn10 = NumOps.FromDouble(-10.0 / Math.Log(10.0));
        if (n == 0)
        {
            // No samples: every energy is zero, so only the epsilons remain.
            return NumOps.Multiply(minusTenOverLn10, NumOps.Log(NumOps.Divide(epsilon, epsilon)));
        }

        if (CanUseDirectCpu())
        {
            return ComputeBatchedNegSiSnrDirectCpu(predicted.AsSpan(), actual.AsSpan(), batch: 1, samples: n);
        }

        // Zero-mean both signals.
        var estimate = predicted.AsTensor();
        var reference = actual.AsTensor();
        var p = Engine.TensorSubtractScalar(estimate, Engine.TensorMean(estimate));
        var a = Engine.TensorSubtractScalar(reference, Engine.TensorMean(reference));

        // Project the estimate onto the reference: target = (<p, a> / (||a||² + eps)) · a.
        T dot = Engine.TensorSum(Engine.TensorMultiply(p, a));
        T refEnergy = Engine.TensorSum(Engine.TensorMultiply(a, a));
        T scale = NumOps.Divide(dot, NumOps.Add(refEnergy, epsilon));
        var target = Engine.TensorMultiplyScalar(a, scale);
        var noise = Engine.TensorSubtract(p, target);
        T targetEnergy = Engine.TensorSum(Engine.TensorMultiply(target, target));
        T noiseEnergy = Engine.TensorSum(Engine.TensorMultiply(noise, noise));

        // -10·log10((target + eps) / (noise + eps)) = (-10 / ln 10)·ln(...)
        return NumOps.Multiply(
            minusTenOverLn10,
            NumOps.Log(NumOps.Divide(NumOps.Add(targetEnergy, epsilon), NumOps.Add(noiseEnergy, epsilon))));
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (!predicted.Shape.ToArray().SequenceEqual(target.Shape.ToArray()))
            throw new ArgumentException(
                $"SI-SNR needs matching shapes; got [{string.Join(", ", predicted.Shape.ToArray())}] and " +
                $"[{string.Join(", ", target.Shape.ToArray())}].", nameof(target));

        int rank = predicted._shape.Length;
        bool isSingleSource = rank == 1 || rank == 2 || (rank == 3 && predicted._shape[1] == 1);
        if (isSingleSource
            && CanUseDirectCpu()
            && predicted.Length > 0
            && predicted is not SparseTensor<T>
            && target is not SparseTensor<T>
            && predicted.IsContiguous
            && target.IsContiguous
            && !predicted.HasPendingGpuData
            && !target.HasPendingGpuData)
        {
            int batchDirect = rank == 1 ? 1 : predicted._shape[0];
            int samplesDirect = rank == 1 ? predicted._shape[0] : (rank == 2 ? predicted._shape[1] : predicted._shape[2]);
            if (samplesDirect > 0)
            {
                T val = ComputeBatchedNegSiSnrDirectCpu(predicted.AsSpan(), target.AsSpan(), batchDirect, samplesDirect);
                var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
                MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
                return scalar;
            }
        }

        var estimate = AsBatchSourcesSamples(predicted);
        var reference = AsBatchSourcesSamples(target);
        int batch = estimate.Shape[0], sources = estimate.Shape[1], samples = estimate.Shape[2];

        if (sources == 1)
        {
            return Engine.ReduceMean(Engine.TensorNegate(SiSnr(estimate, reference, axis: 2)), new[] { 0, 1 }, keepDims: false);
        }

        // Every estimate against every reference at once: pairs[b, i, j] = SI-SNR(estimate i, reference j).
        // That is S^2 scores, where scoring each permutation separately was S! * S and stopped being usable
        // past a handful of sources.
        var pairShape = new[] { batch, sources, sources, samples };
        var pairs = SiSnr(
            Engine.TensorBroadcastTo(Engine.Reshape(estimate, new[] { batch, sources, 1, samples }), pairShape),
            Engine.TensorBroadcastTo(Engine.Reshape(reference, new[] { batch, 1, sources, samples }), pairShape),
            axis: 3);

        // Each example's best assignment (utterance-level PIT, Kolbaek et al. 2017), chosen on the values by the
        // Hungarian method. The mask is a constant, so the gradient flows only through the chosen pairs.
        var choice = new Tensor<T>(new[] { batch, sources, sources });
        var cost = new double[sources, sources];
        var pairDoubles = pairs.Cast<double>().AsSpan();
        var choiceSpan = choice.AsWritableSpan();
        var one = NumOps.One;
        int stride = sources * sources;
        for (int b = 0; b < batch; b++)
        {
            int batchOffset = b * stride;
            for (int i = 0; i < sources; i++)
            {
                int rowOffset = batchOffset + i * sources;
                for (int j = 0; j < sources; j++)
                {
                    double score = pairDoubles[rowOffset + j];
                    // A NaN score must not stall the assignment; it can only be chosen as a last resort.
                    cost[i, j] = double.IsNaN(score) ? double.MaxValue / 4 : -score;
                }
            }

            int[] assignment = MinimumCostAssignment(cost, sources);
            for (int i = 0; i < sources; i++) choiceSpan[batchOffset + i * sources + assignment[i]] = one;
        }

        var chosen = Engine.ReduceSum(Engine.TensorMultiply(pairs, choice), new[] { 1, 2 }, keepDims: false);
        var perExample = Engine.TensorMultiplyScalar(chosen, NumOps.FromDouble(-1.0 / sources));
        return Engine.ReduceMean(perExample, new[] { 0 }, keepDims: false);
    }

    /// <summary>SI-SNR in dB of two equally shaped tensors, measured along <paramref name="axis"/> (the samples).</summary>
    private Tensor<T> SiSnr(Tensor<T> estimate, Tensor<T> reference, int axis)
    {
        var axes = new[] { axis };
        var est = Engine.TensorSubtract(estimate, Engine.ReduceMean(estimate, axes, keepDims: true));
        var refc = Engine.TensorSubtract(reference, Engine.ReduceMean(reference, axes, keepDims: true));
        var eps = NumOps.FromDouble(Epsilon);

        var dot = Engine.ReduceSum(Engine.TensorMultiply(est, refc), axes, keepDims: true);
        var refEnergy = Engine.TensorAddScalar(Engine.ReduceSum(Engine.TensorMultiply(refc, refc), axes, keepDims: true), eps);
        var projected = Engine.TensorMultiply(Engine.TensorDivide(dot, refEnergy), refc);
        var noise = Engine.TensorSubtract(est, projected);

        var targetEnergy = Engine.TensorAddScalar(Engine.ReduceSum(Engine.TensorMultiply(projected, projected), axes, keepDims: false), eps);
        var noiseEnergy = Engine.TensorAddScalar(Engine.ReduceSum(Engine.TensorMultiply(noise, noise), axes, keepDims: false), eps);
        return Engine.TensorMultiplyScalar(Engine.TensorLog(Engine.TensorDivide(targetEnergy, noiseEnergy)),
            NumOps.FromDouble(DecibelsPerNeper));
    }

    private Tensor<T> AsBatchSourcesSamples(Tensor<T> tensor) => tensor.Shape.Length switch
    {
        1 => Engine.Reshape(tensor, new[] { 1, 1, tensor.Shape[0] }),
        2 => Engine.Reshape(tensor, new[] { tensor.Shape[0], 1, tensor.Shape[1] }),
        3 => tensor,
        _ => throw new ArgumentException(
            $"SI-SNR expects [samples], [batch, samples] or [batch, sources, samples]; got rank {tensor.Shape.Length}.")
    };

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeBatchedNegSiSnrDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> aSpan, int batch, int samples)
    {
        double totalNegSiSnr = 0.0;
        double invSamples = 1.0 / samples;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(aSpan));
            for (int b = 0; b < batch; b++)
            {
                int off = b * samples;
                double sumP = 0.0;
                double sumA = 0.0;
                for (int i = 0; i < samples; i++)
                {
                    sumP += Unsafe.Add(ref pRef, off + i);
                    sumA += Unsafe.Add(ref aRef, off + i);
                }

                double meanP = sumP * invSamples;
                double meanA = sumA * invSamples;
                double dot = 0.0;
                double refEnergy = 0.0;
                for (int i = 0; i < samples; i++)
                {
                    double p = Unsafe.Add(ref pRef, off + i) - meanP;
                    double a = Unsafe.Add(ref aRef, off + i) - meanA;
                    dot += p * a;
                    refEnergy += a * a;
                }

                double scale = dot / (refEnergy + Epsilon);
                double targetEnergy = 0.0;
                double noiseEnergy = 0.0;
                for (int i = 0; i < samples; i++)
                {
                    double p = Unsafe.Add(ref pRef, off + i) - meanP;
                    double a = Unsafe.Add(ref aRef, off + i) - meanA;
                    double proj = scale * a;
                    double noise = p - proj;
                    targetEnergy += proj * proj;
                    noiseEnergy += noise * noise;
                }

                totalNegSiSnr += -DecibelsPerNeper * Math.Log((targetEnergy + Epsilon) / (noiseEnergy + Epsilon));
            }

            double res = totalNegSiSnr / batch;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(aSpan));
            for (int b = 0; b < batch; b++)
            {
                int off = b * samples;
                double sumP = 0.0;
                double sumA = 0.0;
                for (int i = 0; i < samples; i++)
                {
                    sumP += Unsafe.Add(ref pRef, off + i);
                    sumA += Unsafe.Add(ref aRef, off + i);
                }

                double meanP = sumP * invSamples;
                double meanA = sumA * invSamples;
                double dot = 0.0;
                double refEnergy = 0.0;
                for (int i = 0; i < samples; i++)
                {
                    double p = Unsafe.Add(ref pRef, off + i) - meanP;
                    double a = Unsafe.Add(ref aRef, off + i) - meanA;
                    dot += p * a;
                    refEnergy += a * a;
                }

                double scale = dot / (refEnergy + Epsilon);
                double targetEnergy = 0.0;
                double noiseEnergy = 0.0;
                for (int i = 0; i < samples; i++)
                {
                    double p = Unsafe.Add(ref pRef, off + i) - meanP;
                    double a = Unsafe.Add(ref aRef, off + i) - meanA;
                    double proj = scale * a;
                    double noise = p - proj;
                    targetEnergy += proj * proj;
                    noiseEnergy += noise * noise;
                }

                totalNegSiSnr += -DecibelsPerNeper * Math.Log((targetEnergy + Epsilon) / (noiseEnergy + Epsilon));
            }

            float res = (float)(totalNegSiSnr / batch);
            return Unsafe.As<float, T>(ref res);
        }
    }

    /// <summary>
    /// Minimum-cost perfect matching of rows to columns (the Hungarian method with potentials, O(n^3)).
    /// </summary>
    /// <returns>For each row, the column it is matched to.</returns>
    private static int[] MinimumCostAssignment(double[,] cost, int n)
    {
        // 1-based potentials u (rows) and v (columns); match[j] is the row holding column j, way[] the
        // augmenting path back to the free column 0.
        var u = new double[n + 1];
        var v = new double[n + 1];
        var match = new int[n + 1];
        var way = new int[n + 1];
        for (int row = 1; row <= n; row++)
        {
            match[0] = row;
            int column = 0;
            var minimum = Enumerable.Repeat(double.PositiveInfinity, n + 1).ToArray();
            var used = new bool[n + 1];
            do
            {
                used[column] = true;
                int current = match[column], next = 0;
                double delta = double.PositiveInfinity;
                for (int j = 1; j <= n; j++)
                {
                    if (used[j]) continue;
                    double reduced = cost[current - 1, j - 1] - u[current] - v[j];
                    if (reduced < minimum[j])
                    {
                        minimum[j] = reduced;
                        way[j] = column;
                    }

                    if (minimum[j] < delta)
                    {
                        delta = minimum[j];
                        next = j;
                    }
                }

                for (int j = 0; j <= n; j++)
                {
                    if (used[j])
                    {
                        u[match[j]] += delta;
                        v[j] -= delta;
                    }
                    else
                    {
                        minimum[j] -= delta;
                    }
                }

                column = next;
            }
            while (match[column] != 0);

            do
            {
                int previous = way[column];
                match[column] = match[previous];
                column = previous;
            }
            while (column != 0);
        }

        var assignment = new int[n];
        for (int j = 1; j <= n; j++) assignment[match[j] - 1] = j - 1;
        return assignment;
    }
}