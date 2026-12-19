using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.KnowledgeDistillation.Strategies;

/// <summary>
/// Abstract base class for adaptive distillation strategies with performance tracking.
/// </summary>
/// <typeparam name="T">The numeric type for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> This base class provides common functionality for all adaptive
/// strategies, including performance tracking with exponential moving average and temperature
/// range management.</para>
///
/// <para><b>For Implementers:</b> Derive from this class and implement
/// <see cref="ComputeAdaptiveTemperature"/> to define your specific adaptation logic.</para>
///
/// <para><b>Shared Features:</b>
/// - Exponential moving average (EMA) for performance tracking
/// - Temperature range validation and enforcement
/// - Performance history management
/// - Helper methods for confidence, entropy, and accuracy calculations</para>
/// </remarks>
public abstract class AdaptiveDistillationStrategyBase<T>
    : DistillationStrategyBase<T>, IAdaptiveDistillationStrategy<T>
{
    private readonly Dictionary<int, double> _studentPerformance;

    /// <summary>
    /// Gets the minimum temperature for adaptation.
    /// </summary>
    public double MinTemperature { get; }

    /// <summary>
    /// Gets the maximum temperature for adaptation.
    /// </summary>
    public double MaxTemperature { get; }

    /// <summary>
    /// Gets the adaptation rate for exponential moving average.
    /// </summary>
    public double AdaptationRate { get; }

    /// <summary>
    /// Initializes a new instance of the AdaptiveDistillationStrategyBase class.
    /// </summary>
    /// <param name="baseTemperature">Base temperature for distillation (default: 3.0).</param>
    /// <param name="alpha">Balance between hard and soft loss (default: 0.3).</param>
    /// <param name="minTemperature">Minimum temperature for adaptation (default: 1.0).</param>
    /// <param name="maxTemperature">Maximum temperature for adaptation (default: 5.0).</param>
    /// <param name="adaptationRate">Rate for EMA performance tracking (default: 0.1).</param>
    protected AdaptiveDistillationStrategyBase(
        double baseTemperature = 3.0,
        double alpha = 0.3,
        double minTemperature = 1.0,
        double maxTemperature = 5.0,
        double adaptationRate = 0.1)
        : base(baseTemperature, alpha)
    {
        if (minTemperature <= 0)
            throw new ArgumentException("Minimum temperature must be positive", nameof(minTemperature));
        if (maxTemperature <= minTemperature)
            throw new ArgumentException("Maximum temperature must be greater than minimum", nameof(maxTemperature));
        if (adaptationRate <= 0 || adaptationRate > 1)
            throw new ArgumentException("Adaptation rate must be in (0, 1]", nameof(adaptationRate));

        MinTemperature = minTemperature;
        MaxTemperature = maxTemperature;
        AdaptationRate = adaptationRate;
        _studentPerformance = new Dictionary<int, double>();
    }

    /// <summary>
    /// Updates the performance metric for a specific sample using exponential moving average.
    /// </summary>
    public virtual void UpdatePerformance(int sampleIndex, Vector<T> studentOutput, Vector<T>? trueLabel = null)
    {
        double performance = ComputePerformance(studentOutput, trueLabel);

        // Exponential moving average: new = α * current + (1-α) * old
        if (_studentPerformance.TryGetValue(sampleIndex, out double existingPerf))
        {
            _studentPerformance[sampleIndex] =
                AdaptationRate * performance + (1 - AdaptationRate) * existingPerf;
        }
        else
        {
            _studentPerformance[sampleIndex] = performance;
        }
    }

    /// <summary>
    /// Gets the current performance metric for a sample.
    /// </summary>
    public virtual double GetPerformance(int sampleIndex)
    {
        return _studentPerformance.TryGetValue(sampleIndex, out double perf) ? perf : 0.5;
    }

    /// <summary>
    /// Computes the adaptive temperature for a specific sample.
    /// </summary>
    /// <remarks>
    /// <para><b>For Implementers:</b> Override this to define strategy-specific temperature adaptation.</para>
    /// </remarks>
    public abstract double ComputeAdaptiveTemperature(Vector<T> studentOutput, Vector<T> teacherOutput);

    /// <summary>
    /// Computes distillation loss with adaptive temperature.
    /// </summary>
    public override T ComputeLoss(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
    {
        ValidateOutputDimensions(studentBatchOutput, teacherBatchOutput);
        ValidateLabelDimensions(studentBatchOutput, trueLabelsBatch);

        int batchSize = studentBatchOutput.Rows;

        // Each sample has its own (virtual, possibly stateful) temperature, so rows are visited in order
        var sampleLosses = new List<T>(batchSize);
        for (int r = 0; r < batchSize; r++)
        {
            sampleLosses.Add(ComputeSampleLoss(
                studentBatchOutput.GetRow(r), teacherBatchOutput.GetRow(r), trueLabelsBatch?.GetRow(r)));
        }

        T totalLoss = Engine.Sum(new Vector<T>(sampleLosses));
        return NumOps.Divide(totalLoss, NumOps.FromDouble(batchSize));
    }

    /// <summary>
    /// Loss of one sample with its adaptive temperature: T² KL(teacher || student), blended with the
    /// hard cross-entropy when labels are provided.
    /// </summary>
    private T ComputeSampleLoss(Vector<T> studentOutput, Vector<T> teacherOutput, Vector<T>? trueLabels)
    {
        // Compute adaptive temperature for this sample
        double adaptiveTemp = ComputeAdaptiveTemperature(studentOutput, teacherOutput);

        // Compute soft loss with adaptive temperature
        var studentSoft = DistillationHelper<T>.Softmax(studentOutput, adaptiveTemp);
        var teacherSoft = DistillationHelper<T>.Softmax(teacherOutput, adaptiveTemp);

        var softLoss = DistillationHelper<T>.KLDivergence(teacherSoft, studentSoft);
        softLoss = NumOps.Multiply(softLoss, NumOps.FromDouble(adaptiveTemp * adaptiveTemp));

        T sampleLoss = softLoss;

        // Add hard loss if labels provided
        if (trueLabels != null)
        {
            var studentProbs = DistillationHelper<T>.Softmax(studentOutput, temperature: 1.0);
            var hardLoss = DistillationHelper<T>.CrossEntropy(trueLabels, studentProbs);

            var alphaT = NumOps.FromDouble(Alpha);
            var oneMinusAlpha = NumOps.FromDouble(1.0 - Alpha);

            sampleLoss = NumOps.Add(
                NumOps.Multiply(alphaT, hardLoss),
                NumOps.Multiply(oneMinusAlpha, softLoss));
        }

        return sampleLoss;
    }

    /// <summary>
    /// Computes gradient with adaptive temperature.
    /// </summary>
    public override Matrix<T> ComputeGradient(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
    {
        ValidateOutputDimensions(studentBatchOutput, teacherBatchOutput);
        ValidateLabelDimensions(studentBatchOutput, trueLabelsBatch);

        int batchSize = studentBatchOutput.Rows;
        int outputDim = studentBatchOutput.Columns;
        var batchGradient = new Matrix<T>(batchSize, outputDim);

        for (int r = 0; r < batchSize; r++)
        {
            Vector<T> studentOutput = studentBatchOutput.GetRow(r);
            Vector<T> teacherOutput = teacherBatchOutput.GetRow(r);
            Vector<T>? trueLabels = trueLabelsBatch?.GetRow(r);

            int n = studentOutput.Length;
            var gradient = new Vector<T>(n);

            // Compute adaptive temperature for this sample
            double adaptiveTemp = ComputeAdaptiveTemperature(studentOutput, teacherOutput);

            // Soft gradient with adaptive temperature (∂L/∂z at constant T)
            var studentSoft = DistillationHelper<T>.Softmax(studentOutput, adaptiveTemp);
            var teacherSoft = DistillationHelper<T>.Softmax(teacherOutput, adaptiveTemp);

            for (int i = 0; i < n; i++)
            {
                var diff = NumOps.Subtract(studentSoft[i], teacherSoft[i]);
                gradient[i] = NumOps.Multiply(diff, NumOps.FromDouble(adaptiveTemp));
            }

            // Chain rule through adaptive temperature: ∂L/∂T × ∂T/∂z_k
            // Both ∂L/∂T and ∂T/∂z_k are computed numerically so this works
            // correctly for ALL subclass temperature mappings (accuracy, entropy,
            // confidence) without assuming any specific formula.
            // A 1e-5 step is below the useful resolution of the float-valued loss and
            // produces a noisy temperature-chain derivative. Keep the tighter step for
            // double while using a representable central difference for float.
            double eps = typeof(T) == typeof(float) ? 1e-3 : 1e-5;

            // ∂L/∂T: perturb temperature
            var studentSoftPlus = DistillationHelper<T>.Softmax(studentOutput, adaptiveTemp + eps);
            var teacherSoftPlus = DistillationHelper<T>.Softmax(teacherOutput, adaptiveTemp + eps);
            var studentSoftMinus = DistillationHelper<T>.Softmax(studentOutput, adaptiveTemp - eps);
            var teacherSoftMinus = DistillationHelper<T>.Softmax(teacherOutput, adaptiveTemp - eps);

            T lossPlus = NumOps.Multiply(
                DistillationHelper<T>.KLDivergence(teacherSoftPlus, studentSoftPlus),
                NumOps.FromDouble((adaptiveTemp + eps) * (adaptiveTemp + eps)));
            T lossMinus = NumOps.Multiply(
                DistillationHelper<T>.KLDivergence(teacherSoftMinus, studentSoftMinus),
                NumOps.FromDouble((adaptiveTemp - eps) * (adaptiveTemp - eps)));
            double dLdT = (NumOps.ToDouble(lossPlus) - NumOps.ToDouble(lossMinus)) / (2 * eps);

            // ∂T/∂z_k: perturb each logit and measure temperature change
            for (int k = 0; k < n; k++)
            {
                var perturbedPlus = new Vector<T>(n);
                var perturbedMinus = new Vector<T>(n);
                for (int i = 0; i < n; i++)
                {
                    perturbedPlus[i] = studentOutput[i];
                    perturbedMinus[i] = studentOutput[i];
                }
                perturbedPlus[k] = NumOps.Add(perturbedPlus[k], NumOps.FromDouble(eps));
                perturbedMinus[k] = NumOps.Subtract(perturbedMinus[k], NumOps.FromDouble(eps));

                double tPlus = ComputeAdaptiveTemperature(perturbedPlus, teacherOutput);
                double tMinus = ComputeAdaptiveTemperature(perturbedMinus, teacherOutput);
                double dTdzk = (tPlus - tMinus) / (2 * eps);

                double tempGrad = dLdT * dTdzk;
                gradient[k] = NumOps.Add(gradient[k], NumOps.FromDouble(tempGrad));
            }

            // Add hard gradient if labels provided
            if (trueLabels != null)
            {
                var studentProbs = DistillationHelper<T>.Softmax(studentOutput, 1.0);
                T alphaT = NumOps.FromDouble(Alpha);
                T oneMinusAlpha = NumOps.FromDouble(1.0 - Alpha);

                for (int i = 0; i < n; i++)
                {
                    T hardGrad = NumOps.Subtract(studentProbs[i], trueLabels[i]);
                    gradient[i] = NumOps.Add(
                        NumOps.Multiply(alphaT, hardGrad),
                        NumOps.Multiply(oneMinusAlpha, gradient[i]));
                }
            }

            // Store in batch gradient matrix
            for (int c = 0; c < outputDim; c++)
            {
                batchGradient[r, c] = gradient[c];
            }
        }

        // Average gradients over the batch
        T oneOverBatch = NumOps.Divide(NumOps.One, NumOps.FromDouble(batchSize));
        for (int r2 = 0; r2 < batchSize; r2++)
            for (int c = 0; c < outputDim; c++)
                batchGradient[r2, c] = NumOps.Multiply(batchGradient[r2, c], oneOverBatch);

        return batchGradient;
    }

    /// <summary>
    /// Computes a performance metric for the student output.
    /// </summary>
    /// <remarks>
    /// <para><b>For Implementers:</b> Override to define strategy-specific performance metrics.</para>
    /// <para>Default: Returns max confidence (highest probability).</para>
    /// </remarks>
    protected virtual double ComputePerformance(Vector<T> studentOutput, Vector<T>? trueLabel)
    {
        if (studentOutput.Length > 0 && CanUseDirectCpu())
        {
            return MaxSoftmaxDirectCpu(studentOutput.AsSpan());
        }

        var probs = DistillationHelper<T>.Softmax(studentOutput, 1.0);
        return GetMaxConfidence(probs);
    }

    /// <summary>
    /// Gets the maximum confidence (highest probability) from a probability distribution.
    /// </summary>
    protected double GetMaxConfidence(Vector<T> probabilities)
    {
        // Largest probability, never below 0 (an empty distribution has confidence 0)
        if (probabilities.Length == 0)
        {
            return 0.0;
        }

        if (CanUseDirectCpu())
        {
            return MaxNonNegativeDirectCpu(probabilities.AsSpan());
        }

        double max = Convert.ToDouble(Engine.TensorMaxValue(Tensor<T>.FromVector(probabilities)));
        return max > 0.0 ? max : 0.0;
    }

    /// <summary>
    /// Computes the entropy of a probability distribution.
    /// </summary>
    /// <remarks>
    /// <para>Entropy measures uncertainty. Higher entropy = more uncertain = harder sample.</para>
    /// </remarks>
    protected double ComputeEntropy(Vector<T> probabilities)
    {
        if (probabilities.Length > 0 && CanUseDirectCpu())
        {
            return ComputeEntropyDirectCpu(probabilities.AsSpan());
        }

        // -sum(p * log p) over entries with p > 1e-10 (avoids log(0))
        Tensor<T> probs = Tensor<T>.FromVector(probabilities);
        Tensor<T> terms = Engine.TensorWhere(
            Engine.TensorGreaterThan(probs, NumOps.FromDouble(1e-10)),
            Engine.TensorMultiply(probs, Engine.TensorLog(probs)),
            new Tensor<T>(probs.Shape.ToArray()));
        double entropy = -Convert.ToDouble(Engine.TensorSum(terms));
        // Normalize to [0, 1] range
        return entropy / Math.Log(probabilities.Length);
    }

    /// <summary>
    /// Checks if the student prediction is correct.
    /// </summary>
    protected bool IsCorrect(Vector<T> studentOutput, Vector<T> trueLabel)
    {
        return ArgMax(studentOutput) == ArgMax(trueLabel);
    }

    /// <summary>
    /// Finds the index of the maximum value in a vector.
    /// </summary>
    protected int ArgMax(Vector<T> vector)
    {
        // First index of the maximum (strictly-greater scan semantics, NaN never wins)
        int maxIndex = DistillationHelper<T>.ArgMax(vector);

        return maxIndex;
    }

    /// <summary>
    /// Clamps a value to the temperature range [MinTemperature, MaxTemperature].
    /// </summary>
    protected double ClampTemperature(double temperature)
    {
        return Math.Max(MinTemperature, Math.Min(MaxTemperature, temperature));
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static double MaxNonNegativeDirectCpu(ReadOnlySpan<T> span)
    {
        int n = span.Length;
        double max = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < n; i++)
            {
                double v = Unsafe.Add(ref sRef, i);
                if (v > max) max = v;
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < n; i++)
            {
                double v = Unsafe.Add(ref sRef, i);
                if (v > max) max = v;
            }
        }

        return max;
    }

    private static double MaxSoftmaxDirectCpu(ReadOnlySpan<T> span)
    {
        int n = span.Length;
        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            double max = sRef;
            for (int i = 1; i < n; i++)
            {
                double v = Unsafe.Add(ref sRef, i);
                if (v > max) max = v;
            }

            double sumExp = 0.0;
            for (int i = 0; i < n; i++) sumExp += Math.Exp(Unsafe.Add(ref sRef, i) - max);
            double res = 1.0 / sumExp;
            return res > 0.0 ? res : 0.0;
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            float max = sRef;
            for (int i = 1; i < n; i++)
            {
                float v = Unsafe.Add(ref sRef, i);
                if (v > max) max = v;
            }

            double sumExp = 0.0;
            for (int i = 0; i < n; i++) sumExp += Math.Exp(Unsafe.Add(ref sRef, i) - max);
            double res = 1.0 / sumExp;
            return res > 0.0 ? res : 0.0;
        }
    }

    private static double ComputeEntropyDirectCpu(ReadOnlySpan<T> span)
    {
        int n = span.Length;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref sRef, i);
                if (p > 1e-10) sum += p * Math.Log(p);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref sRef, i);
                if (p > 1e-10) sum += p * Math.Log(p);
            }
        }

        return -sum / Math.Log(n);
    }
}
