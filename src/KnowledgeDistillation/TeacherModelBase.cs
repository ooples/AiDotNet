using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Interfaces;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// Abstract base class for teacher models used in knowledge distillation.
/// Provides common functionality and utilities for teacher model implementations.
/// </summary>
/// <typeparam name="TInput">The input data type (e.g., Vector, Matrix, Tensor).</typeparam>
/// <typeparam name="TOutput">The output data type (typically logits as Vector or Matrix).</typeparam>
/// <typeparam name="T">The numeric type for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> This base class provides common functionality that all teacher models need,
/// such as numeric operations and input validation. It's a lightweight foundation that derived classes
/// build upon.</para>
///
/// <para><b>Why use a base class?</b>
/// - **Code Reuse**: Common utilities like numeric operations are available to all implementations
/// - **Consistency**: All teachers have access to the same helper methods
/// - **Extensibility**: New teacher types inherit core functionality automatically
/// - **Maintainability**: Updates to common utilities benefit all implementations</para>
///
/// <para><b>Architecture Note:</b> This base class is intentionally minimal. Complex operations like
/// temperature scaling are handled by distillation strategies, not teachers. Teachers are responsible
/// only for providing raw logits.</para>
/// </remarks>
public abstract class TeacherModelBase<TInput, TOutput, T> : ITeacherModel<TInput, TOutput>
{
    /// <summary>
    /// Numeric operations for the specified type T.
    /// </summary>
    /// <remarks>
    /// <para>Provides type-specific arithmetic operations (add, multiply, etc.) that work
    /// with any numeric type (double, float, decimal, etc.).</para>
    /// </remarks>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// Gets the number of output dimensions (e.g., number of classes for classification).
    /// </summary>
    /// <remarks>
    /// <para><b>For Implementers:</b> Return the size of the output vector. For example,
    /// a 10-class classifier should return 10.</para>
    /// </remarks>
    public abstract int OutputDimension { get; }

    /// <summary>
    /// Initializes the base teacher model and sets up numeric operations.
    /// </summary>
    protected TeacherModelBase()
    {
        NumOps = MathHelper.GetNumericOperations<T>();
    }

    /// <summary>
    /// Gets the teacher's raw logits (pre-softmax outputs) for the given input.
    /// </summary>
    /// <param name="input">The input data to process.</param>
    /// <returns>Raw logits before applying softmax.</returns>
    /// <remarks>
    /// <para><b>For Implementers:</b> Override this method to extract logits from your specific model type.
    /// Ensure you return pre-activation outputs, not probabilities.</para>
    ///
    /// <para><b>Important:</b> Temperature scaling and softmax conversion are handled by the
    /// distillation strategy, not by the teacher. Just return raw logits here.</para>
    /// </remarks>
    public abstract TOutput GetLogits(TInput input);


    /// <summary>
    /// Validates that the input is not null.
    /// </summary>
    /// <param name="input">Input to validate.</param>
    /// <param name="paramName">Parameter name for exception message.</param>
    /// <remarks>
    /// <para>Helper method for derived classes to validate inputs before processing.</para>
    /// </remarks>
    protected void ValidateInput(TInput? input, string paramName = "input")
    {
        if (input == null) throw new ArgumentNullException(paramName);
    }

    /// <summary>
    /// Applies temperature-scaled softmax to logits.
    /// </summary>
    /// <param name="logits">Raw logits to convert to probabilities.</param>
    /// <param name="temperature">Temperature parameter for softening (default: 1.0).</param>
    /// <returns>Probability distribution over classes.</returns>
    /// <remarks>
    /// <para><b>Temperature Effects:</b>
    /// - temperature = 1.0: Standard softmax (sharp distribution)
    /// - temperature > 1.0: Softened distribution (more uniform, better for distillation)
    /// - temperature &lt; 1.0: Sharpened distribution (more peaked)</para>
    ///
    /// <para><b>Stability:</b> Uses LogSumExp trick to prevent numerical overflow/underflow.</para>
    /// </remarks>
    protected virtual Vector<T> Softmax(Vector<T> logits, double temperature = 1.0)
    {
        if (logits == null) throw new ArgumentNullException(nameof(logits));
        if (temperature <= 0) throw new ArgumentOutOfRangeException(nameof(temperature), "Temperature must be positive");

        return SoftmaxCore(logits, temperature);
    }
    /// <summary>
    /// Applies temperature-scaled softmax to logits. Must be implemented by subclasses
    /// based on their output type (Vector, Matrix, etc.).
    /// </summary>
    /// <param name="logits">Raw model outputs.</param>
    /// <param name="temperature">Temperature for scaling.</param>
    /// <returns>Probability distribution.</returns>
    protected virtual TOutput ApplyTemperatureSoftmax(TOutput logits, double temperature)
    {
        // Default implementation for Vector<T>
        if (logits is not Vector<T> vectorLogits)
            throw new NotSupportedException(
                $"Default softmax implementation only supports Vector<T>. Override ApplyTemperatureSoftmax for {typeof(TOutput).Name}.");

        return (TOutput)(object)SoftmaxCore(vectorLogits, temperature);
    }

    [AiDotNet.Attributes.ScalarKernel("single-allocation numerically stable softmax over contiguous spans eliminates intermediate arrays and Convert.ToDouble boxing")]
    private Vector<T> SoftmaxCore(Vector<T> logits, double temperature)
    {
        int n = logits.Length;
        if (n == 0)
            return new Vector<T>(0);

        var result = new Vector<T>(n);
        var src = logits.AsSpan();
        var dst = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst));
            double max = sRef;
            for (int i = 1; i < n; i++)
            {
                double v = Unsafe.Add(ref sRef, i);
                if (v >= max) max = v;
            }

            // Each logit is divided by the temperature before the max is subtracted: a reciprocal of a tiny
            // temperature overflows (1 / double.Epsilon), and a difference of opposite extreme logits overflows
            // before it is scaled back into range.
            double scaledMax = max / temperature;
            double sum = 0.0;
            for (int i = 0; i < n; i++)
            {
                double e = Math.Exp(Unsafe.Add(ref sRef, i) / temperature - scaledMax);
                Unsafe.Add(ref dRef, i) = e;
                sum += e;
            }

            double invSum = 1.0 / sum;
            for (int i = 0; i < n; i++)
            {
                Unsafe.Add(ref dRef, i) *= invSum;
            }

            return result;
        }

        if (typeof(T) == typeof(float))
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst));
            float max = sRef;
            for (int i = 1; i < n; i++)
            {
                float v = Unsafe.Add(ref sRef, i);
                if (v >= max) max = v;
            }

            // Widened and scaled before the max is subtracted (see the double branch).
            double scaledMax = max / temperature;
            double sum = 0.0;
            for (int i = 0; i < n; i++)
            {
                double e = Math.Exp((double)Unsafe.Add(ref sRef, i) / temperature - scaledMax);
                Unsafe.Add(ref dRef, i) = (float)e;
                sum += e;
            }

            double invSum = 1.0 / sum;
            for (int i = 0; i < n; i++)
            {
                Unsafe.Add(ref dRef, i) = (float)(Unsafe.Add(ref dRef, i) * invSum);
            }

            return result;
        }

        T tempValue = NumOps.FromDouble(temperature);
        T maxLogit = NumOps.Divide(src[0], tempValue);
        dst[0] = maxLogit;
        for (int i = 1; i < n; i++)
        {
            T scaled = NumOps.Divide(src[i], tempValue);
            dst[i] = scaled;
            if (NumOps.GreaterThanOrEquals(scaled, maxLogit))
            {
                maxLogit = scaled;
            }
        }

        T sumExp = NumOps.Zero;
        for (int i = 0; i < n; i++)
        {
            T e = NumOps.Exp(NumOps.Subtract(dst[i], maxLogit));
            dst[i] = e;
            sumExp = NumOps.Add(sumExp, e);
        }

        for (int i = 0; i < n; i++)
        {
            dst[i] = NumOps.Divide(dst[i], sumExp);
        }

        return result;
    }

}
