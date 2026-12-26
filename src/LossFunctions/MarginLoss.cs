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
/// Implements the Margin loss function, specifically designed for Capsule Networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Margin loss is a special loss function used in Capsule Networks.
/// 
/// The formula is:
/// T_c * max(0, m+ - ||v_c||)^2 + lambda * (1 - T_c) * max(0, ||v_c|| - m-)^2
/// 
/// Where:
/// - T_c is 1 if class c is present, 0 otherwise
/// - ||v_c|| is the length of the output vector of the capsule for class c
/// - m+ is the upper bound (usually 0.9)
/// - m- is the lower bound (usually 0.1)
/// - lambda is a down-weighting factor (usually 0.5)
/// 
/// Key properties:
/// - Encourages the network to output high values for correct classes
/// - Discourages high outputs for incorrect classes
/// - Helps in learning to represent different aspects of the input
/// 
/// Margin loss is ideal for Capsule Networks because:
/// - It allows multiple classes to be present in the same image
/// - It encourages the network to learn to represent different viewpoints and transformations
/// - It helps in achieving equivariance, a key property of Capsule Networks
/// </para>
/// </remarks>
[LossCategory(LossCategory.Classification)]
[LossCategory(LossCategory.Ranking)]
[LossTask(LossTask.BinaryClassification)]
[LossTask(LossTask.Ranking)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, TestInputFormat = LossTestInputFormat.MarginBased, ExpectedOutput = OutputType.Logits)]
public class MarginLoss<T> : LossFunctionBase<T>
{
    private readonly T _mPlus;
    private readonly T _mMinus;
    private readonly T _lambda;

    /// <summary>
    /// Initializes a new instance of the MarginLoss class with the specified parameters.
    /// </summary>
    /// <param name="mPlus">The upper bound. Default is 0.9.</param>
    /// <param name="mMinus">The lower bound. Default is 0.1.</param>
    /// <param name="lambda">The down-weighting factor. Default is 0.5.</param>
    public MarginLoss(double mPlus = 0.9, double mMinus = 0.1, double lambda = 0.5)
    {
        _mPlus = NumOps.FromDouble(mPlus);
        _mMinus = NumOps.FromDouble(mMinus);
        _lambda = NumOps.FromDouble(lambda);
    }

    /// <summary>
    /// Calculates the Margin loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values from the model.</param>
    /// <param name="actual">The actual (target) values.</param>
    /// <returns>The Margin loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(
                predicted.AsSpan(),
                actual.AsSpan(),
                NumOps.ToDouble(_mPlus),
                NumOps.ToDouble(_mMinus),
                NumOps.ToDouble(_lambda),
                nameof(actual));
        }

        var v = predicted.AsTensor();
        var y = actual.AsTensor();
        ValidateTargets(y, nameof(actual));

        // Sabour et al. (2017): y * max(0, m+ - v)² + λ * (1 - y) * max(0, v - m-)². The label weights the squared
        // hinge (it is not squared itself), matching ComputeTapeLoss for fractional labels as well as 0/1 labels.
        var hinge1 = Engine.TensorMax(Engine.ScalarMinusTensor(_mPlus, v), NumOps.Zero);
        var term1 = Engine.TensorMultiply(y, Engine.TensorMultiply(hinge1, hinge1));

        var hinge2 = Engine.TensorMax(Engine.TensorSubtractScalar(v, _mMinus), NumOps.Zero);
        var term2 = Engine.TensorMultiply(Engine.ScalarMinusTensor(NumOps.One, y), Engine.TensorMultiply(hinge2, hinge2));

        T loss = Engine.TensorSum(Engine.TensorAdd(term1, Engine.TensorMultiplyScalar(term2, _lambda)));

        return NumOps.Divide(loss, NumOps.FromDouble(predicted.Length));
    }

    internal override void ValidateIndexTargetOutsidePlan(Tensor<T> target)
    {
        if (target is not null)
            ValidateTargets(target, nameof(target));
    }

    /// <summary>
    /// Rejects targets outside [0, 1] (including NaN and infinities): the label weights y and 1 - y must be
    /// nonnegative, or the loss can turn negative and push training the wrong way.
    /// </summary>
    private void ValidateTargets(Tensor<T> targets, string paramName)
    {
        targets = AiDotNet.Training.CompiledStepInput<T>.ForCheck(targets);
        if (targets.Length == 0)
        {
            return;
        }

        void ValidateCore()
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var invalid = Engine.TensorMax(
                Engine.TensorMax(
                    Engine.TensorLessThan(targets, NumOps.Zero),
                    Engine.TensorGreaterThan(targets, NumOps.One)),
                Engine.TensorNotEquals(targets, targets));
            if (NumOps.GreaterThan(Engine.TensorMaxValue(invalid), NumOps.Zero))
            {
                int position = Engine.TensorNonzero(invalid).GetFlat(0);
                throw new ArgumentOutOfRangeException(paramName,
                    $"Margin loss targets must be finite values in [0, 1]; position {position} is {targets.GetFlat(position)}.");
            }
        }

        if (targets.LazySource is null)
        {
            using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
                ValidateCore();
            return;
        }

        ValidateCore();
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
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
            T val = ComputeMeanDirectCpu(
                predicted.AsSpan(),
                target.AsSpan(),
                NumOps.ToDouble(_mPlus),
                NumOps.ToDouble(_mMinus),
                NumOps.ToDouble(_lambda),
                nameof(target));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        ValidateTargets(target, nameof(target));

        // Margin (capsule): mean(t * max(0, m+ - p)² + λ * (1-t) * max(0, p - m-)²)
        var posDiff = Engine.ScalarMinusTensor(_mPlus, predicted);
        var posHinged = Engine.ReLU(posDiff);
        var posSq = Engine.TensorMultiply(posHinged, posHinged);
        var negDiff = Engine.TensorSubtractScalar(predicted, _mMinus);
        var negHinged = Engine.ReLU(negDiff);
        var negSq = Engine.TensorMultiply(negHinged, negHinged);
        var oneMinusT = Engine.ScalarMinusTensor(NumOps.One, target);
        var posLoss = Engine.TensorMultiply(target, posSq);
        var negLoss = Engine.TensorMultiplyScalar(Engine.TensorMultiply(oneMinusT, negSq), _lambda);
        var result = Engine.TensorAdd(posLoss, negLoss);
        var allAxes = Enumerable.Range(0, result.Shape.Length).ToArray();
        return Engine.ReduceMean(result, allAxes, keepDims: false);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeMeanDirectCpu(
        ReadOnlySpan<T> pSpan,
        ReadOnlySpan<T> ySpan,
        double mPlus,
        double mMinus,
        double lambda,
        string paramName)
    {
        int n = pSpan.Length;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double y = Unsafe.Add(ref yRef, i);
                if (!(y >= 0.0 && y <= 1.0))
                {
                    throw new ArgumentOutOfRangeException(
                        paramName,
                        $"Margin loss targets must be finite values in [0, 1]; position {i} is {y}.");
                }

                double p = Unsafe.Add(ref pRef, i);
                double h1 = mPlus - p;
                double t1 = h1 > 0.0 ? y * h1 * h1 : 0.0;
                double h2 = p - mMinus;
                double t2 = h2 > 0.0 ? lambda * (1.0 - y) * h2 * h2 : 0.0;
                sum += t1 + t2;
            }

            double res = sum / n;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                float yF = Unsafe.Add(ref yRef, i);
                if (!(yF >= 0.0f && yF <= 1.0f))
                {
                    throw new ArgumentOutOfRangeException(
                        paramName,
                        $"Margin loss targets must be finite values in [0, 1]; position {i} is {yF}.");
                }

                double y = yF;
                double p = Unsafe.Add(ref pRef, i);
                double h1 = mPlus - p;
                double t1 = h1 > 0.0 ? y * h1 * h1 : 0.0;
                double h2 = p - mMinus;
                double t2 = h2 > 0.0 ? lambda * (1.0 - y) * h2 * h2 : 0.0;
                sum += t1 + t2;
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
