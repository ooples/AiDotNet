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
/// Implements the Weighted Cross Entropy loss function for classification problems with uneven class importance.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Weighted Cross Entropy is a variation of the standard cross-entropy loss that applies
/// different weights to different samples or classes.
/// 
/// The regular cross-entropy penalizes all misclassifications equally, but in some cases:
/// - Some classes might be more important to classify correctly
/// - Some classes might be rare in the training data but important in practice
/// - Some samples might be more reliable or representative than others
/// 
/// Weighted Cross Entropy lets you control the importance of different samples by applying weights
/// to them. Higher weights mean the model will focus more on getting those specific samples right.
/// 
/// This loss function is particularly useful for:
/// - Imbalanced datasets where some classes are underrepresented
/// - Problems where misclassifying certain classes is more costly than others
/// - Situations where you have varying confidence in your training data
/// </para>
/// </remarks>
[LossCategory(LossCategory.Classification)]
[LossTask(LossTask.BinaryClassification)]
[LossTask(LossTask.MultiLabel)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, SupportsClassWeights = true, HandlesImbalancedData = true, RequiresProbabilityInputs = true, ExpectedOutput = OutputType.Probabilities)]
public partial class WeightedCrossEntropyLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// The weights to apply to each sample.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Vector<T> _weights;

    /// <summary>
    /// Initializes a new instance of the WeightedCrossEntropyLoss class.
    /// </summary>
    /// <param name="weights">The weights vector for each sample. If null, all samples will have weight 1.</param>
    public WeightedCrossEntropyLoss(Vector<T>? weights = null)
    {
        if (weights != null)
        {
            _weights = weights;
        }
        else
        {
            // Create a default single-element vector with weight 1
            // Note: The actual weights will be recreated in CalculateLoss if the length doesn't match
            _weights = Vector<T>.FromArray(new[] { NumOps.One });
        }
    }

    /// <summary>
    /// Calculates the Weighted Cross Entropy loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values (probabilities between 0 and 1).</param>
    /// <param name="actual">The actual (target) values (typically 0 or 1).</param>
    /// <returns>The weighted cross entropy loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            Vector<T> w = _weights;
            ReadOnlySpan<T> wSpan = w != null && w.Length == predicted.Length ? w.AsSpan() : ReadOnlySpan<T>.Empty;
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan(), wSpan, NumericalStabilityHelper.SmallEpsilon, clampBothEnds: false);
        }

        // y*log(p) + (1-y)*log(1-p), with SafeLog's floor on both logs
        var p = predicted.AsTensor();
        var y = actual.AsTensor();
        var logP = SafeLogTensor(p, NumericalStabilityHelper.SmallEpsilon);
        var logOneMinusP = SafeLogTensor(Engine.ScalarMinusTensor(NumOps.One, p), NumericalStabilityHelper.SmallEpsilon);
        var logLikelihood = Engine.TensorAdd(
            Engine.TensorMultiply(y, logP),
            Engine.TensorMultiply(Engine.ScalarMinusTensor(NumOps.One, y), logOneMinusP));

        // -weight * [...]; weights that are missing or do not match the length are uniform (1)
        Vector<T> weights = _weights;
        T loss = weights == null || weights.Length != predicted.Length
            ? Engine.TensorSum(logLikelihood)
            : Engine.TensorSum(Engine.TensorMultiply(weights.AsTensor(), logLikelihood));

        // Return the average loss (consistent with BinaryCrossEntropyLoss)
        return NumOps.Negate(NumOps.Divide(loss, NumOps.FromDouble(predicted.Length)));
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        // Only one-hot encode for multi-class (numClasses > 1).
        // For binary (predicted=[B,1], target=[B]), just reshape.
        if (target.Shape.Length < predicted.Shape.Length)
        {
            if (predicted.Shape[predicted.Shape.Length - 1] > 1)
            {
                target = EnsureTargetMatchesPredicted(predicted, target);
            }
            else if (target.Shape.Length == predicted.Shape.Length - 1
                     && predicted.Shape[predicted.Shape.Length - 1] == 1
                     && target.Length == predicted.Length)
            {
                target = Engine.Reshape(target, predicted.Shape.ToArray());
            }
        }

        // Full weighted BCE: -mean(weights * (target * log(p) + (1-target) * log(1-p)))
        if (CanUseDirectCpu()
            && predicted.Length > 0
            && predicted.Length == target.Length
            && predicted is not SparseTensor<T>
            && target is not SparseTensor<T>
            && predicted.IsContiguous
            && target.IsContiguous
            && !predicted.HasPendingGpuData
            && !target.HasPendingGpuData
            && predicted._shape.AsSpan().SequenceEqual(target._shape.AsSpan()))
        {
            Vector<T>? w = _weights;
            if (w is not null && w.Length > 1 && w.Length == predicted.Length)
            {
                if (predicted._shape.Length == 1)
                {
                    T val = ComputeMeanDirectCpu(predicted.AsSpan(), target.AsSpan(), w.AsSpan(), 1e-7, clampBothEnds: true);
                    var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
                    MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
                    return scalar;
                }
            }
            else
            {
                T val = ComputeMeanDirectCpu(predicted.AsSpan(), target.AsSpan(), ReadOnlySpan<T>.Empty, 1e-7, clampBothEnds: true);
                var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
                MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
                return scalar;
            }
        }

        var eps = NumOps.FromDouble(1e-7);
        var oneMinusEps = NumOps.FromDouble(1.0 - 1e-7);
        var clamped = Engine.TensorClamp(predicted, eps, oneMinusEps);

        var logP = Engine.TensorLog(clamped);
        var oneMinusP = Engine.ScalarMinusTensor(NumOps.One, clamped);
        var logOneMinusP = Engine.TensorLog(oneMinusP);
        var oneMinusTarget = Engine.ScalarMinusTensor(NumOps.One, target);

        // target * log(p) + (1-target) * log(1-p)
        var positiveTerm = Engine.TensorMultiply(target, logP);
        var negativeTerm = Engine.TensorMultiply(oneMinusTarget, logOneMinusP);
        var bce = Engine.TensorAdd(positiveTerm, negativeTerm);

        if (_weights.Length > 1 && _weights.Length == bce.Length)
        {
            var weightTensor = Tensor<T>.FromVector(_weights);
            bce = Engine.TensorMultiply(bce, weightTensor);
        }
        var allAxes = Enumerable.Range(0, bce.Shape.Length).ToArray();
        var mean = Engine.ReduceMean(bce, allAxes, keepDims: false);
        return Engine.TensorNegate(mean);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeMeanDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, ReadOnlySpan<T> wSpan, double eps, bool clampBothEnds)
    {
        int n = pSpan.Length;
        bool hasWeights = wSpan.Length == n;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            double oneMinusEps = 1.0 - eps;
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            if (hasWeights)
            {
                ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wSpan));
                for (int i = 0; i < n; i++)
                {
                    double p = Unsafe.Add(ref pRef, i);
                    double y = Unsafe.Add(ref yRef, i);
                    double pSafe;
                    double ompSafe;
                    if (clampBothEnds)
                    {
                        pSafe = p < eps ? eps : (p > oneMinusEps ? oneMinusEps : p);
                        ompSafe = 1.0 - pSafe;
                    }
                    else
                    {
                        pSafe = p < eps ? eps : p;
                        double omp = 1.0 - p;
                        ompSafe = omp < eps ? eps : omp;
                    }

                    sum += Unsafe.Add(ref wRef, i) * (y * Math.Log(pSafe) + (1.0 - y) * Math.Log(ompSafe));
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    double p = Unsafe.Add(ref pRef, i);
                    double y = Unsafe.Add(ref yRef, i);
                    double pSafe;
                    double ompSafe;
                    if (clampBothEnds)
                    {
                        pSafe = p < eps ? eps : (p > oneMinusEps ? oneMinusEps : p);
                        ompSafe = 1.0 - pSafe;
                    }
                    else
                    {
                        pSafe = p < eps ? eps : p;
                        double omp = 1.0 - p;
                        ompSafe = omp < eps ? eps : omp;
                    }

                    sum += y * Math.Log(pSafe) + (1.0 - y) * Math.Log(ompSafe);
                }
            }

            double res = -(sum / n);
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            float epsF = (float)eps;
            float oneMinusEpsF = (float)(1.0 - eps);
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            if (hasWeights)
            {
                ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wSpan));
                for (int i = 0; i < n; i++)
                {
                    float p = Unsafe.Add(ref pRef, i);
                    double y = Unsafe.Add(ref yRef, i);
                    double pSafe;
                    double ompSafe;
                    if (clampBothEnds)
                    {
                        float pc = p < epsF ? epsF : (p > oneMinusEpsF ? oneMinusEpsF : p);
                        pSafe = pc;
                        ompSafe = 1.0f - pc;
                    }
                    else
                    {
                        pSafe = p < epsF ? epsF : p;
                        float omp = 1.0f - p;
                        ompSafe = omp < epsF ? epsF : omp;
                    }

                    sum += Unsafe.Add(ref wRef, i) * (y * Math.Log(pSafe) + (1.0 - y) * Math.Log(ompSafe));
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    float p = Unsafe.Add(ref pRef, i);
                    double y = Unsafe.Add(ref yRef, i);
                    double pSafe;
                    double ompSafe;
                    if (clampBothEnds)
                    {
                        float pc = p < epsF ? epsF : (p > oneMinusEpsF ? oneMinusEpsF : p);
                        pSafe = pc;
                        ompSafe = 1.0f - pc;
                    }
                    else
                    {
                        pSafe = p < epsF ? epsF : p;
                        float omp = 1.0f - p;
                        ompSafe = omp < epsF ? epsF : omp;
                    }

                    sum += y * Math.Log(pSafe) + (1.0 - y) * Math.Log(ompSafe);
                }
            }

            float res = (float)(-(sum / n));
            return Unsafe.As<float, T>(ref res);
        }
    }
}
