using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Linear;

/// <summary>
/// Classic Perceptron classifier - the original neural network building block.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Perceptron is a linear classifier that updates weights only on mistakes.
/// It's historically significant as the foundation of neural networks.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// The Perceptron is the simplest possible neural network:
///
/// How it works:
/// 1. Start with zero weights
/// 2. For each training sample:
///    - If correct: do nothing
///    - If wrong: adjust weights in the direction of the correct class
/// 3. Repeat until no mistakes (or max iterations)
///
/// Properties:
/// - Only works for linearly separable data
/// - Guaranteed to converge if data IS linearly separable
/// - Never converges if data is NOT linearly separable
/// - No notion of margin (unlike SVM)
///
/// Historical note: The Perceptron was invented in 1958 by Frank Rosenblatt
/// and was one of the first machine learning algorithms ever created!
/// </para>
/// </remarks>
/// <para><b>Recommended:</b> Use <c>AiModelBuilder</c> for the simplest entry point.</para>
/// <example>
/// <code>
/// // Create the classic Perceptron classifier
/// var options = new LinearClassifierOptions&lt;double&gt;();
///
/// // Prepare linearly separable training data: 6 samples with 2 features
/// var features = new Matrix&lt;double&gt;(6, 2);
/// features[0, 0] = 1.0; features[0, 1] = 1.1;
/// features[1, 0] = 1.2; features[1, 1] = 0.9;
/// features[2, 0] = 0.8; features[2, 1] = 1.0;
/// features[3, 0] = 5.0; features[3, 1] = 5.1;
/// features[4, 0] = 5.2; features[4, 1] = 4.9;
/// features[5, 0] = 4.8; features[5, 1] = 5.0;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train by updating weights only on misclassified samples
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new PerceptronClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict using learned linear boundary
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 1.1; newSample[0, 1] = 1.0;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain", "https://doi.org/10.1037/h0042519", Year = 1958, Authors = "Frank Rosenblatt")]
public class PerceptronClassifier<T> : LinearClassifierBase<T>
{
    /// <summary>
    /// Initializes a new instance of the PerceptronClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for the classifier. When omitted, no penalty is applied
    /// (<see cref="LinearPenalty.None"/>), matching scikit-learn's <c>Perceptron(penalty=None)</c> default.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public PerceptronClassifier(LinearClassifierOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        // scikit-learn's Perceptron: eta0=1.0, penalty=None, tol=1e-3.
        Options.UseDefaults(1.0, LinearPenalty.None, 1e-3);
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>

    /// <summary>
    /// Trains the Perceptron classifier on the provided data.
    /// </summary>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        ClearClassMachines();
        if (NumClasses < 2)
        {
            throw new ArgumentException(
                $"PerceptronClassifier needs at least two classes to separate; the labels hold {NumClasses}.", nameof(y));
        }

        // More than two classes: one perceptron per class against the rest, as scikit-learn's Perceptron.
        if (NumClasses > 2)
        {
            FitOneVsRest(y, signed => FitBinary(x, signed.ToArray()));
            return;
        }

        FitBinary(x, SignedBinaryTargets(y).ToArray());
    }

    // Fits one perceptron on +1/-1 targets, leaving it in Weights and Intercept.
    private void FitBinary(Matrix<T> x, T[] yBinary)
    {
        InitializeWeights();
        if (Weights is null)
        {
            throw new InvalidOperationException("Failed to initialize weights.");
        }

        BeginPenalizedFit();

        if (typeof(T) == typeof(double))
        {
            FitBinaryDouble(x, yBinary);
            return;
        }

        if (typeof(T) == typeof(float))
        {
            FitBinaryFloat(x, yBinary);
            return;
        }

        T eta = NumOps.FromDouble(Options.LearningRate);
        T alpha = NumOps.FromDouble(Options.Alpha);

        // Training loop
        for (int epoch = 0; epoch < Options.MaxIterations; epoch++)
        {
            int[] indices = ShuffleIndices(x.Rows);
            int numErrors = 0;
            double objective = 0.0;

            foreach (int i in indices)
            {
                // Misclassification (margin <= 0) updates w = w + eta * y * x, with the penalty applied per sample in
                // scikit-learn's order (Perceptron is SGD with the perceptron loss)
                if (!KeepsEarlierStopping) objective += PenaltyTerm();
                if (PerceptronStep(GetSample(x, i), yBinary[i], eta, alpha, out double loss))
                {
                    numErrors++;
                    objective += loss;
                }
            }

            // Without errors only a penalty can still move the weights.
            if (numErrors == 0 && (KeepsEarlierStopping || Options.Penalty == LinearPenalty.None))
            {
                break;
            }

            if (!KeepsEarlierStopping && StopsAfter(objective, x.Rows))
            {
                break;
            }
        }
    }

    private void FitBinaryDouble(Matrix<T> x, T[] yBinary)
    {
        int n = x.Rows;
        int cols = x.Columns;
        int numFeatures = NumFeatures;
        double eta = Options.LearningRate;
        double alpha = Options.Alpha;
        var penalty = Options.Penalty;
        double l1Share = penalty switch
        {
            LinearPenalty.L1 => 1.0,
            LinearPenalty.ElasticNet => Options.L1Ratio,
            _ => 0.0
        };
        bool hasL2 = penalty == LinearPenalty.L2 || penalty == LinearPenalty.ElasticNet;
        bool hasL1 = l1Share > 0.0;
        bool hasPenaltyObj = !KeepsEarlierStopping && penalty != LinearPenalty.None && alpha != 0.0;
        double l2Shrink = hasL2 ? Math.Max(0.0, 1.0 - (1.0 - l1Share) * eta * alpha) : 1.0;
        double l1Step = l1Share * eta * alpha;
        bool fitIntercept = Options.FitIntercept;
        bool shuffle = Options.Shuffle && Random is not null;

        ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
        ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference<T>(yBinary));
        ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(Weights!.AsWritableSpan()));

        T interceptT = Intercept;
        double intercept = Unsafe.As<T, double>(ref interceptT);
        double[]? receivedL1 = hasL1 && numFeatures > 0 ? new double[numFeatures] : null;
        double totalL1Penalty = 0.0;
        int[] indices = new int[n];
        int simdWidth = System.Numerics.Vector<double>.Count;

        for (int epoch = 0; epoch < Options.MaxIterations; epoch++)
        {
            for (int k = 0; k < n; k++) indices[k] = k;
            if (shuffle)
            {
                var rng = Random!;
                for (int k = n - 1; k > 0; k--)
                {
                    int j = rng.Next(k + 1);
                    (indices[k], indices[j]) = (indices[j], indices[k]);
                }
            }

            int numErrors = 0;
            double objective = 0.0;

            for (int idx = 0; idx < n; idx++)
            {
                int i = indices[idx];
                if (hasPenaltyObj)
                {
                    double term = 0.0;
                    if (l1Share < 1.0)
                    {
                        term += (1.0 - l1Share) * 0.5 * SimdDotDouble(ref wRef, ref wRef, numFeatures, simdWidth);
                    }
                    if (l1Share > 0.0)
                    {
                        term += l1Share * SimdSumAbsDouble(ref wRef, numFeatures, simdWidth);
                    }
                    objective += alpha * term;
                }

                ref double rowRef = ref Unsafe.Add(ref xRef, i * cols);
                double target = Unsafe.Add(ref yRef, i);
                double margin = target * (intercept + SimdDotDouble(ref wRef, ref rowRef, numFeatures, simdWidth));
                bool misclassified = margin <= 0.0;

                if (hasL2 && numFeatures > 0)
                {
                    SimdScaleInPlaceDouble(ref wRef, l2Shrink, numFeatures, simdWidth);
                }

                if (misclassified)
                {
                    numErrors++;
                    objective += -margin;
                    double scale = eta * target;
                    if (numFeatures > 0)
                    {
                        SimdAxpyInPlaceDouble(ref wRef, ref rowRef, scale, numFeatures, simdWidth);
                    }
                    if (fitIntercept)
                    {
                        intercept += scale;
                    }
                }

                if (receivedL1 is not null)
                {
                    totalL1Penalty += l1Step;
                    ref double qRef = ref MemoryMarshal.GetReference<double>(receivedL1);
                    for (int f = 0; f < numFeatures; f++)
                    {
                        double w = Unsafe.Add(ref wRef, f);
                        if (w > 0.0)
                        {
                            double q = Unsafe.Add(ref qRef, f);
                            double updated = w - (totalL1Penalty + q);
                            if (updated < 0.0) updated = 0.0;
                            Unsafe.Add(ref qRef, f) = q + (updated - w);
                            Unsafe.Add(ref wRef, f) = updated;
                        }
                        else if (w < 0.0)
                        {
                            double q = Unsafe.Add(ref qRef, f);
                            double updated = w + (totalL1Penalty - q);
                            if (updated > 0.0) updated = 0.0;
                            Unsafe.Add(ref qRef, f) = q + (updated - w);
                            Unsafe.Add(ref wRef, f) = updated;
                        }
                    }
                }
            }

            if (numErrors == 0 && (KeepsEarlierStopping || penalty == LinearPenalty.None))
            {
                break;
            }

            if (!KeepsEarlierStopping && StopsAfter(objective, n))
            {
                break;
            }
        }

        Intercept = Unsafe.As<double, T>(ref intercept);
    }

    private void FitBinaryFloat(Matrix<T> x, T[] yBinary)
    {
        int n = x.Rows;
        int cols = x.Columns;
        int numFeatures = NumFeatures;
        float eta = (float)Options.LearningRate;
        float alpha = (float)Options.Alpha;
        var penalty = Options.Penalty;
        double l1Share = penalty switch
        {
            LinearPenalty.L1 => 1.0,
            LinearPenalty.ElasticNet => Options.L1Ratio,
            _ => 0.0
        };
        bool hasL2 = penalty == LinearPenalty.L2 || penalty == LinearPenalty.ElasticNet;
        bool hasL1 = l1Share > 0.0;
        bool hasPenaltyObj = !KeepsEarlierStopping && penalty != LinearPenalty.None && Options.Alpha != 0.0;
        float l2Shrink = hasL2 ? Math.Max(0f, 1f - (float)(1.0 - l1Share) * eta * alpha) : 1f;
        double l1Step = l1Share * Options.LearningRate * Options.Alpha;
        bool fitIntercept = Options.FitIntercept;
        bool shuffle = Options.Shuffle && Random is not null;

        ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
        ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference<T>(yBinary));
        ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(Weights!.AsWritableSpan()));

        T interceptT = Intercept;
        float intercept = Unsafe.As<T, float>(ref interceptT);
        float[]? receivedL1 = hasL1 && numFeatures > 0 ? new float[numFeatures] : null;
        double totalL1Penalty = 0.0;
        int[] indices = new int[n];
        int simdWidth = System.Numerics.Vector<float>.Count;

        for (int epoch = 0; epoch < Options.MaxIterations; epoch++)
        {
            for (int k = 0; k < n; k++) indices[k] = k;
            if (shuffle)
            {
                var rng = Random!;
                for (int k = n - 1; k > 0; k--)
                {
                    int j = rng.Next(k + 1);
                    (indices[k], indices[j]) = (indices[j], indices[k]);
                }
            }

            int numErrors = 0;
            double objective = 0.0;

            for (int idx = 0; idx < n; idx++)
            {
                int i = indices[idx];
                if (hasPenaltyObj)
                {
                    double term = 0.0;
                    if (l1Share < 1.0)
                    {
                        term += (1.0 - l1Share) * 0.5 * SimdDotFloat(ref wRef, ref wRef, numFeatures, simdWidth);
                    }
                    if (l1Share > 0.0)
                    {
                        term += l1Share * SimdSumAbsFloat(ref wRef, numFeatures, simdWidth);
                    }
                    objective += Options.Alpha * term;
                }

                ref float rowRef = ref Unsafe.Add(ref xRef, i * cols);
                float target = Unsafe.Add(ref yRef, i);
                float margin = target * (intercept + SimdDotFloat(ref wRef, ref rowRef, numFeatures, simdWidth));
                bool misclassified = margin <= 0f;

                if (hasL2 && numFeatures > 0)
                {
                    SimdScaleInPlaceFloat(ref wRef, l2Shrink, numFeatures, simdWidth);
                }

                if (misclassified)
                {
                    numErrors++;
                    objective += -margin;
                    float scale = eta * target;
                    if (numFeatures > 0)
                    {
                        SimdAxpyInPlaceFloat(ref wRef, ref rowRef, scale, numFeatures, simdWidth);
                    }
                    if (fitIntercept)
                    {
                        intercept += scale;
                    }
                }

                if (receivedL1 is not null)
                {
                    totalL1Penalty += l1Step;
                    float totalF = (float)totalL1Penalty;
                    ref float qRef = ref MemoryMarshal.GetReference<float>(receivedL1);
                    for (int f = 0; f < numFeatures; f++)
                    {
                        float w = Unsafe.Add(ref wRef, f);
                        if (w > 0f)
                        {
                            float q = Unsafe.Add(ref qRef, f);
                            float updated = w - (totalF + q);
                            if (updated < 0f) updated = 0f;
                            Unsafe.Add(ref qRef, f) = q + (updated - w);
                            Unsafe.Add(ref wRef, f) = updated;
                        }
                        else if (w < 0f)
                        {
                            float q = Unsafe.Add(ref qRef, f);
                            float updated = w + (totalF - q);
                            if (updated > 0f) updated = 0f;
                            Unsafe.Add(ref qRef, f) = q + (updated - w);
                            Unsafe.Add(ref wRef, f) = updated;
                        }
                    }
                }
            }

            if (numErrors == 0 && (KeepsEarlierStopping || penalty == LinearPenalty.None))
            {
                break;
            }

            if (!KeepsEarlierStopping && StopsAfter(objective, n))
            {
                break;
            }
        }

        Intercept = Unsafe.As<float, T>(ref intercept);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SimdDotDouble(ref double a, ref double b, int length, int simdWidth)
    {
        var acc = System.Numerics.Vector<double>.Zero;
        int i = 0;
        for (; i <= length - simdWidth; i += simdWidth)
        {
            var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref a, i)));
            var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref b, i)));
            acc += va * vb;
        }
        double sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
        for (; i < length; i++)
        {
            sum += Unsafe.Add(ref a, i) * Unsafe.Add(ref b, i);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SimdSumAbsDouble(ref double a, int length, int simdWidth)
    {
        var acc = System.Numerics.Vector<double>.Zero;
        int i = 0;
        for (; i <= length - simdWidth; i += simdWidth)
        {
            var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref a, i)));
            acc += System.Numerics.Vector.Abs(va);
        }
        double sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
        for (; i < length; i++)
        {
            sum += Math.Abs(Unsafe.Add(ref a, i));
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SimdScaleInPlaceDouble(ref double a, double scale, int length, int simdWidth)
    {
        var sv = new System.Numerics.Vector<double>(scale);
        int i = 0;
        for (; i <= length - simdWidth; i += simdWidth)
        {
            var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref a, i)));
            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref a, i)), va * sv);
        }
        for (; i < length; i++)
        {
            Unsafe.Add(ref a, i) *= scale;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SimdAxpyInPlaceDouble(ref double w, ref double x, double scale, int length, int simdWidth)
    {
        var sv = new System.Numerics.Vector<double>(scale);
        int i = 0;
        for (; i <= length - simdWidth; i += simdWidth)
        {
            var vw = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref w, i)));
            var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref x, i)));
            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref w, i)), vw + vx * sv);
        }
        for (; i < length; i++)
        {
            Unsafe.Add(ref w, i) += Unsafe.Add(ref x, i) * scale;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SimdDotFloat(ref float a, ref float b, int length, int simdWidth)
    {
        var acc = System.Numerics.Vector<float>.Zero;
        int i = 0;
        for (; i <= length - simdWidth; i += simdWidth)
        {
            var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref a, i)));
            var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref b, i)));
            acc += va * vb;
        }
        float sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
        for (; i < length; i++)
        {
            sum += Unsafe.Add(ref a, i) * Unsafe.Add(ref b, i);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SimdSumAbsFloat(ref float a, int length, int simdWidth)
    {
        var acc = System.Numerics.Vector<float>.Zero;
        int i = 0;
        for (; i <= length - simdWidth; i += simdWidth)
        {
            var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref a, i)));
            acc += System.Numerics.Vector.Abs(va);
        }
        float sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
        for (; i < length; i++)
        {
            sum += Math.Abs(Unsafe.Add(ref a, i));
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SimdScaleInPlaceFloat(ref float a, float scale, int length, int simdWidth)
    {
        var sv = new System.Numerics.Vector<float>(scale);
        int i = 0;
        for (; i <= length - simdWidth; i += simdWidth)
        {
            var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref a, i)));
            Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref a, i)), va * sv);
        }
        for (; i < length; i++)
        {
            Unsafe.Add(ref a, i) *= scale;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SimdAxpyInPlaceFloat(ref float w, ref float x, float scale, int length, int simdWidth)
    {
        var sv = new System.Numerics.Vector<float>(scale);
        int i = 0;
        for (; i <= length - simdWidth; i += simdWidth)
        {
            var vw = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref w, i)));
            var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref x, i)));
            Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref w, i)), vw + vx * sv);
        }
        for (; i < length; i++)
        {
            Unsafe.Add(ref w, i) += Unsafe.Add(ref x, i) * scale;
        }
    }

    /// <summary>
    /// One perceptron update on a single sample; returns true when the sample was misclassified.
    /// </summary>
    private bool PerceptronStep(Vector<T> sample, T target, T eta, T alpha, out double loss)
    {
        T margin = NumOps.Multiply(target, DecisionFunction(sample));
        bool misclassified = NumOps.Compare(margin, NumOps.Zero) <= 0;
        loss = misclassified ? -NumOps.ToDouble(margin) : 0.0;

        // scikit-learn's order: the margin at the current weights, the L2 shrink, the data step, the L1 penalty.
        ApplyL2PenaltyPart(eta, alpha);
        if (misclassified)
        {
            T scale = NumOps.Multiply(eta, target);
            AddScaledSample(sample, scale);
            if (Options.FitIntercept)
            {
                Intercept = NumOps.Add(Intercept, scale);
            }
        }

        ApplyL1PenaltyPart(eta, alpha);
        return misclassified;
    }
}
