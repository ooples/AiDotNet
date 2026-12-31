using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Classification.NaiveBayes;

/// <summary>
/// Complement Naive Bayes classifier designed for imbalanced datasets.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Complement Naive Bayes (CNB) addresses some of the drawbacks of the standard
/// Multinomial Naive Bayes, particularly on imbalanced datasets. Instead of
/// computing P(feature|class), it computes P(feature|NOT class).
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Think of it this way: instead of asking "how likely is this word in spam?",
/// CNB asks "how unlikely is this word in NOT-spam?"
///
/// This helps when:
/// - One class has many more examples than others
/// - Features are not uniformly distributed across classes
/// - Standard Multinomial NB is biased toward the majority class
///
/// Example: In text classification with 95% non-spam and 5% spam,
/// standard NB might always predict non-spam. CNB corrects this.
///
/// CNB is particularly effective for:
/// - Text classification with imbalanced classes
/// - Sentiment analysis
/// - Topic categorization
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create Complement NB for imbalanced text classification
/// var options = new NaiveBayesOptions&lt;double&gt;();
///
/// // Prepare word count features (term-frequency vectors)
/// var features = new Matrix&lt;double&gt;(4, 3);
/// features[0, 0] = 3; features[0, 1] = 0; features[0, 2] = 1; // Class 0
/// features[1, 0] = 2; features[1, 1] = 0; features[1, 2] = 2; // Class 0
/// features[2, 0] = 0; features[2, 1] = 3; features[2, 2] = 1; // Class 1
/// features[3, 0] = 0; features[3, 1] = 2; features[3, 2] = 2; // Class 1
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 1, 1 });
///
/// // Train using complement class statistics to handle imbalance
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ComplementNaiveBayes&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class using complement likelihood ratio
/// var newSample = new Matrix&lt;double&gt;(1, 3);
/// newSample[0, 0] = 3; newSample[0, 1] = 0; newSample[0, 2] = 1;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Tackling the Poor Assumptions of Naive Bayes Text Classifiers", "https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf", Year = 2003, Authors = "Jason D. Rennie, Lawrence Shih, Jaime Teevan, David R. Karger")]
public partial class ComplementNaiveBayes<T> : NaiveBayesBase<T>
{
    /// <summary>
    /// Complement feature log-probabilities: log P(feature|NOT class).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _complementLogProbs;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _featureMinShift;

    /// <summary>
    /// Whether to normalize feature weights.
    /// </summary>
    private bool _normalize;

    /// <summary>
    /// Initializes a new instance of the ComplementNaiveBayes class.
    /// </summary>
    /// <param name="options">Configuration options for the classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    /// <param name="normalize">Whether to normalize feature weights (default false, as scikit-learn's
    /// <c>ComplementNB(norm=False)</c>; true is the weight normalization of step 7 in Table 4 of Rennie et al. 2003).</param>
    public ComplementNaiveBayes(NaiveBayesOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null,
        bool normalize = false)
        : base(options, regularization)
    {
        _normalize = normalize;
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>

    /// <summary>
    /// Computes class-specific parameters for Complement Naive Bayes.
    /// </summary>
    protected override void ComputeClassParameters(Matrix<T> x, Vector<T> y)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("ClassLabels must be set before computing class parameters.");
        }

        if (x.Rows == 0)
        {
            throw new ArgumentException("Training data must contain at least one sample.", nameof(x));
        }

        if (typeof(T) == typeof(double))
        {
            ComputeClassParametersDouble(x, y);
            return;
        }

        if (typeof(T) == typeof(float))
        {
            ComputeClassParametersFloat(x, y);
            return;
        }

        // Shift features to non-negative if any negatives are present: shift_f = max(0, -min_i x[i, f])
        var engine = Engine;
        var features = Tensor<T>.FromMatrix(x);
        var shift = engine.TensorClampMin(engine.ReduceMax(engine.TensorNegate(features), new[] { 0 }, false), NumOps.Zero);
        _featureMinShift = shift.ToVector();

        // CNB expects non-negative counts per Rennie et al. (2003)
        features = engine.TensorClampMin(engine.TensorAdd(features, shift.Reshape(1, x.Columns)), NumOps.Zero);
        if (x.Columns != NumFeatures)
        {
            features = features.Slice(1, 0, NumFeatures);
        }

        T alpha = NumOps.FromDouble(Options.Alpha);

        // For CNB, feature counts over all OTHER classes = all counts - this class's counts
        // Summed directly over the samples outside the class, as the scalar loop did. total - class cancels when
        // one class holds most of a feature's mass (float: 16777216 + 1 - 16777216 = 0 instead of 1) and can even
        // go negative, which turns the log below into NaN for a small alpha.
        var membership = ClassMembership(y);
        var complementCounts = engine.TensorMatMul(
            engine.TensorTranspose(engine.ScalarMinusTensor(NumOps.One, membership)), features);
        var complementTotals = engine.ReduceSum(complementCounts, new[] { 1 }, true);

        // Compute log probabilities with smoothing
        // log P(feature|NOT class) = log((count + alpha) / (total + alpha * n_features))
        var denominators = engine.TensorAddScalar(complementTotals, NumOps.Multiply(alpha, NumOps.FromDouble(NumFeatures)));
        var logProbs = engine.TensorLog(engine.TensorDivide(engine.TensorAddScalar(complementCounts, alpha), denominators));

        // If normalizing, divide by sum of absolute values (rows whose sum is zero are left as is)
        if (_normalize)
        {
            var sumAbs = engine.ReduceSum(engine.TensorAbs(logProbs), new[] { 1 }, true);
            var positive = engine.TensorGreaterThan(sumAbs, NumOps.Zero);
            var ones = engine.TensorAddScalar(engine.TensorMultiplyScalar(sumAbs, NumOps.Zero), NumOps.One);
            logProbs = engine.TensorDivide(logProbs, engine.TensorWhere(positive, sumAbs, ones));
        }

        _complementLogProbs = logProbs.ToMatrix();
    }

    private void ComputeClassParametersDouble(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int cols = x.Columns;
        int numFeatures = NumFeatures;
        int numClasses = NumClasses;
        double alpha = Options.Alpha;
        double alphaTimesNumFeatures = alpha * numFeatures;
        int simdWidth = System.Numerics.Vector<double>.Count;

        ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
        var shiftVec = new Vector<T>(cols);
        ref double shiftRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(shiftVec.AsWritableSpan()));

        for (int f = 0; f < cols; f++)
        {
            Unsafe.Add(ref shiftRef, f) = -Unsafe.Add(ref xRef, f);
        }

        for (int i = 1; i < n; i++)
        {
            ref double rowRef = ref Unsafe.Add(ref xRef, i * cols);
            int f = 0;
            for (; f <= cols - simdWidth; f += simdWidth)
            {
                var negV = -Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rowRef, f)));
                var curV = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref shiftRef, f)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref shiftRef, f)), System.Numerics.Vector.Max(curV, negV));
            }
            for (; f < cols; f++)
            {
                double neg = -Unsafe.Add(ref rowRef, f);
                if (neg > Unsafe.Add(ref shiftRef, f))
                {
                    Unsafe.Add(ref shiftRef, f) = neg;
                }
            }
        }

        for (int f = 0; f < cols; f++)
        {
            if (Unsafe.Add(ref shiftRef, f) < 0.0)
            {
                Unsafe.Add(ref shiftRef, f) = 0.0;
            }
        }

        _featureMinShift = shiftVec;

        var logProbsMatrix = new Matrix<T>(numClasses, numFeatures);
        if (numClasses == 0 || numFeatures == 0)
        {
            _complementLogProbs = logProbsMatrix;
            return;
        }

        ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logProbsMatrix.AsWritableSpan()));
        ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
        ref double labelRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ClassLabels!.AsSpan()));
        int labelCount = ClassLabels!.Length;

        var rowBuf = new double[numFeatures];
        ref double bufRef = ref MemoryMarshal.GetReference<double>(rowBuf);
        var zeroVec = System.Numerics.Vector<double>.Zero;

        for (int i = 0; i < n; i++)
        {
            ref double rowRef = ref Unsafe.Add(ref xRef, i * cols);
            int f = 0;
            for (; f <= numFeatures - simdWidth; f += simdWidth)
            {
                var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rowRef, f)));
                var sv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref shiftRef, f)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bufRef, f)), System.Numerics.Vector.Max(xv + sv, zeroVec));
            }
            for (; f < numFeatures; f++)
            {
                double v = Unsafe.Add(ref rowRef, f) + Unsafe.Add(ref shiftRef, f);
                Unsafe.Add(ref bufRef, f) = v > 0.0 ? v : 0.0;
            }

            int ci = FindLabelIndexDouble(ref labelRef, labelCount, Unsafe.Add(ref yRef, i));
            for (int c = 0; c < numClasses; c++)
            {
                if (c == ci) continue;
                ref double accRef = ref Unsafe.Add(ref outRef, c * numFeatures);
                int j = 0;
                for (; j <= numFeatures - simdWidth; j += simdWidth)
                {
                    var bv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bufRef, j)));
                    var av = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref accRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref accRef, j)), av + bv);
                }
                for (; j < numFeatures; j++)
                {
                    Unsafe.Add(ref accRef, j) += Unsafe.Add(ref bufRef, j);
                }
            }
        }

        for (int c = 0; c < numClasses; c++)
        {
            ref double rowRef = ref Unsafe.Add(ref outRef, c * numFeatures);
            double total = 0.0;
            for (int f = 0; f < numFeatures; f++)
            {
                total += Unsafe.Add(ref rowRef, f);
            }

            double invDenom = 1.0 / (total + alphaTimesNumFeatures);
            double sumAbs = 0.0;
            for (int f = 0; f < numFeatures; f++)
            {
                double lp = Math.Log((Unsafe.Add(ref rowRef, f) + alpha) * invDenom);
                Unsafe.Add(ref rowRef, f) = lp;
                if (_normalize) sumAbs += Math.Abs(lp);
            }

            if (_normalize && sumAbs > 0.0)
            {
                double invSumAbs = 1.0 / sumAbs;
                for (int f = 0; f < numFeatures; f++)
                {
                    Unsafe.Add(ref rowRef, f) *= invSumAbs;
                }
            }
        }

        _complementLogProbs = logProbsMatrix;
    }

    private void ComputeClassParametersFloat(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int cols = x.Columns;
        int numFeatures = NumFeatures;
        int numClasses = NumClasses;
        float alpha = (float)Options.Alpha;
        float alphaTimesNumFeatures = (float)(Options.Alpha * numFeatures);
        int simdWidth = System.Numerics.Vector<float>.Count;

        ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
        var shiftVec = new Vector<T>(cols);
        ref float shiftRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(shiftVec.AsWritableSpan()));

        for (int f = 0; f < cols; f++)
        {
            Unsafe.Add(ref shiftRef, f) = -Unsafe.Add(ref xRef, f);
        }

        for (int i = 1; i < n; i++)
        {
            ref float rowRef = ref Unsafe.Add(ref xRef, i * cols);
            int f = 0;
            for (; f <= cols - simdWidth; f += simdWidth)
            {
                var negV = -Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rowRef, f)));
                var curV = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref shiftRef, f)));
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref shiftRef, f)), System.Numerics.Vector.Max(curV, negV));
            }
            for (; f < cols; f++)
            {
                float neg = -Unsafe.Add(ref rowRef, f);
                if (neg > Unsafe.Add(ref shiftRef, f))
                {
                    Unsafe.Add(ref shiftRef, f) = neg;
                }
            }
        }

        for (int f = 0; f < cols; f++)
        {
            if (Unsafe.Add(ref shiftRef, f) < 0f)
            {
                Unsafe.Add(ref shiftRef, f) = 0f;
            }
        }

        _featureMinShift = shiftVec;

        var logProbsMatrix = new Matrix<T>(numClasses, numFeatures);
        if (numClasses == 0 || numFeatures == 0)
        {
            _complementLogProbs = logProbsMatrix;
            return;
        }

        ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logProbsMatrix.AsWritableSpan()));
        ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
        ref float labelRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ClassLabels!.AsSpan()));
        int labelCount = ClassLabels!.Length;

        var rowBuf = new float[numFeatures];
        ref float bufRef = ref MemoryMarshal.GetReference<float>(rowBuf);
        var zeroVec = System.Numerics.Vector<float>.Zero;

        for (int i = 0; i < n; i++)
        {
            ref float rowRef = ref Unsafe.Add(ref xRef, i * cols);
            int f = 0;
            for (; f <= numFeatures - simdWidth; f += simdWidth)
            {
                var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rowRef, f)));
                var sv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref shiftRef, f)));
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bufRef, f)), System.Numerics.Vector.Max(xv + sv, zeroVec));
            }
            for (; f < numFeatures; f++)
            {
                float v = Unsafe.Add(ref rowRef, f) + Unsafe.Add(ref shiftRef, f);
                Unsafe.Add(ref bufRef, f) = v > 0f ? v : 0f;
            }

            int ci = FindLabelIndexFloat(ref labelRef, labelCount, Unsafe.Add(ref yRef, i));
            for (int c = 0; c < numClasses; c++)
            {
                if (c == ci) continue;
                ref float accRef = ref Unsafe.Add(ref outRef, c * numFeatures);
                int j = 0;
                for (; j <= numFeatures - simdWidth; j += simdWidth)
                {
                    var bv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bufRef, j)));
                    var av = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref accRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref accRef, j)), av + bv);
                }
                for (; j < numFeatures; j++)
                {
                    Unsafe.Add(ref accRef, j) += Unsafe.Add(ref bufRef, j);
                }
            }
        }

        for (int c = 0; c < numClasses; c++)
        {
            ref float rowRef = ref Unsafe.Add(ref outRef, c * numFeatures);
            float total = 0f;
            for (int f = 0; f < numFeatures; f++)
            {
                total += Unsafe.Add(ref rowRef, f);
            }

            float invDenom = 1f / (total + alphaTimesNumFeatures);
            float sumAbs = 0f;
            for (int f = 0; f < numFeatures; f++)
            {
                float lp = (float)Math.Log((Unsafe.Add(ref rowRef, f) + alpha) * invDenom);
                Unsafe.Add(ref rowRef, f) = lp;
                if (_normalize) sumAbs += Math.Abs(lp);
            }

            if (_normalize && sumAbs > 0f)
            {
                float invSumAbs = 1f / sumAbs;
                for (int f = 0; f < numFeatures; f++)
                {
                    Unsafe.Add(ref rowRef, f) *= invSumAbs;
                }
            }
        }

        _complementLogProbs = logProbsMatrix;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FindLabelIndexDouble(ref double labels, int count, double target)
    {
        for (int i = 0; i < count; i++)
        {
            if (Unsafe.Add(ref labels, i) == target) return i;
        }
        return -1;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FindLabelIndexFloat(ref float labels, int count, float target)
    {
        for (int i = 0; i < count; i++)
        {
            if (Unsafe.Add(ref labels, i) == target) return i;
        }
        return -1;
    }

    /// <summary>
    /// Computes the log-likelihood for a sample given a class.
    /// </summary>
    protected override T ComputeLogLikelihood(Vector<T> sample, int classIndex)
    {
        return SingleSampleLogLikelihood(sample, classIndex);
    }

    /// <inheritdoc/>
    private protected override Tensor<T> ComputeLogLikelihoods(Matrix<T> input)
    {
        if (_complementLogProbs is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (input.Rows == 0 || NumClasses == 0)
        {
            return new Tensor<T>(new[] { input.Rows, NumClasses });
        }

        if (typeof(T) == typeof(double))
        {
            return ComputeLogLikelihoodsDouble(input);
        }

        if (typeof(T) == typeof(float))
        {
            return ComputeLogLikelihoodsFloat(input);
        }

        // For CNB, we compute NEGATIVE sum of (feature * complement_weight)
        // because we want to minimize the complement probability.
        var engine = Engine;
        var features = Tensor<T>.FromMatrix(input);
        if (input.Columns != NumFeatures)
        {
            features = features.Slice(1, 0, NumFeatures);
        }

        // Apply the same shift used during training, clamped at zero
        if (_featureMinShift is not null)
        {
            features = engine.TensorAdd(features, FitToLength(_featureMinShift, NumFeatures).AsTensor().Reshape(1, NumFeatures));
        }

        features = engine.TensorClampMin(features, NumOps.Zero);
        var weighted = engine.TensorMatMul(features, engine.TensorTranspose(Tensor<T>.FromMatrix(_complementLogProbs)));
        return engine.TensorNegate(weighted);
    }

    private Tensor<T> ComputeLogLikelihoodsDouble(Matrix<T> input)
    {
        int n = input.Rows;
        int cols = input.Columns;
        int numFeatures = NumFeatures;
        int numClasses = NumClasses;
        int simdWidth = System.Numerics.Vector<double>.Count;

        var result = new Tensor<T>(new[] { n, numClasses });
        if (numFeatures == 0) return result;

        ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref double logPRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(_complementLogProbs!.AsSpan()));
        ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        int shiftLen = _featureMinShift?.Length ?? 0;
        ref double shiftRef = ref (shiftLen > 0
            ? ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(_featureMinShift!.AsSpan()))
            : ref Unsafe.NullRef<double>());

        var rowBuf = new double[numFeatures];
        ref double bufRef = ref MemoryMarshal.GetReference<double>(rowBuf);
        var zeroVec = System.Numerics.Vector<double>.Zero;

        for (int i = 0; i < n; i++)
        {
            ref double rowRef = ref Unsafe.Add(ref xRef, i * cols);
            int f = 0;
            if (shiftLen >= numFeatures)
            {
                for (; f <= numFeatures - simdWidth; f += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rowRef, f)));
                    var sv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref shiftRef, f)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bufRef, f)), System.Numerics.Vector.Max(xv + sv, zeroVec));
                }
                for (; f < numFeatures; f++)
                {
                    double v = Unsafe.Add(ref rowRef, f) + Unsafe.Add(ref shiftRef, f);
                    Unsafe.Add(ref bufRef, f) = v > 0.0 ? v : 0.0;
                }
            }
            else if (shiftLen > 0)
            {
                for (; f < numFeatures; f++)
                {
                    double s = f < shiftLen ? Unsafe.Add(ref shiftRef, f) : 0.0;
                    double v = Unsafe.Add(ref rowRef, f) + s;
                    Unsafe.Add(ref bufRef, f) = v > 0.0 ? v : 0.0;
                }
            }
            else
            {
                for (; f <= numFeatures - simdWidth; f += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rowRef, f)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bufRef, f)), System.Numerics.Vector.Max(xv, zeroVec));
                }
                for (; f < numFeatures; f++)
                {
                    double v = Unsafe.Add(ref rowRef, f);
                    Unsafe.Add(ref bufRef, f) = v > 0.0 ? v : 0.0;
                }
            }

            ref double outRowRef = ref Unsafe.Add(ref outRef, i * numClasses);
            for (int c = 0; c < numClasses; c++)
            {
                ref double pRowRef = ref Unsafe.Add(ref logPRef, c * numFeatures);
                var acc = System.Numerics.Vector<double>.Zero;
                int j = 0;
                for (; j <= numFeatures - simdWidth; j += simdWidth)
                {
                    var bv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bufRef, j)));
                    var pv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRowRef, j)));
                    acc += bv * pv;
                }
                double sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
                for (; j < numFeatures; j++)
                {
                    sum += Unsafe.Add(ref bufRef, j) * Unsafe.Add(ref pRowRef, j);
                }
                Unsafe.Add(ref outRowRef, c) = -sum;
            }
        }

        return result;
    }

    private Tensor<T> ComputeLogLikelihoodsFloat(Matrix<T> input)
    {
        int n = input.Rows;
        int cols = input.Columns;
        int numFeatures = NumFeatures;
        int numClasses = NumClasses;
        int simdWidth = System.Numerics.Vector<float>.Count;

        var result = new Tensor<T>(new[] { n, numClasses });
        if (numFeatures == 0) return result;

        ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref float logPRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(_complementLogProbs!.AsSpan()));
        ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        int shiftLen = _featureMinShift?.Length ?? 0;
        ref float shiftRef = ref (shiftLen > 0
            ? ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(_featureMinShift!.AsSpan()))
            : ref Unsafe.NullRef<float>());

        var rowBuf = new float[numFeatures];
        ref float bufRef = ref MemoryMarshal.GetReference<float>(rowBuf);
        var zeroVec = System.Numerics.Vector<float>.Zero;

        for (int i = 0; i < n; i++)
        {
            ref float rowRef = ref Unsafe.Add(ref xRef, i * cols);
            int f = 0;
            if (shiftLen >= numFeatures)
            {
                for (; f <= numFeatures - simdWidth; f += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rowRef, f)));
                    var sv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref shiftRef, f)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bufRef, f)), System.Numerics.Vector.Max(xv + sv, zeroVec));
                }
                for (; f < numFeatures; f++)
                {
                    float v = Unsafe.Add(ref rowRef, f) + Unsafe.Add(ref shiftRef, f);
                    Unsafe.Add(ref bufRef, f) = v > 0f ? v : 0f;
                }
            }
            else if (shiftLen > 0)
            {
                for (; f < numFeatures; f++)
                {
                    float s = f < shiftLen ? Unsafe.Add(ref shiftRef, f) : 0f;
                    float v = Unsafe.Add(ref rowRef, f) + s;
                    Unsafe.Add(ref bufRef, f) = v > 0f ? v : 0f;
                }
            }
            else
            {
                for (; f <= numFeatures - simdWidth; f += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rowRef, f)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bufRef, f)), System.Numerics.Vector.Max(xv, zeroVec));
                }
                for (; f < numFeatures; f++)
                {
                    float v = Unsafe.Add(ref rowRef, f);
                    Unsafe.Add(ref bufRef, f) = v > 0f ? v : 0f;
                }
            }

            ref float outRowRef = ref Unsafe.Add(ref outRef, i * numClasses);
            for (int c = 0; c < numClasses; c++)
            {
                ref float pRowRef = ref Unsafe.Add(ref logPRef, c * numFeatures);
                var acc = System.Numerics.Vector<float>.Zero;
                int j = 0;
                for (; j <= numFeatures - simdWidth; j += simdWidth)
                {
                    var bv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bufRef, j)));
                    var pv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRowRef, j)));
                    acc += bv * pv;
                }
                float sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
                for (; j < numFeatures; j++)
                {
                    sum += Unsafe.Add(ref bufRef, j) * Unsafe.Add(ref pRowRef, j);
                }
                Unsafe.Add(ref outRowRef, c) = -sum;
            }
        }

        return result;
    }

    /// <inheritdoc/>
    /// <summary>
    /// Complement naive Bayes decides by the complement weights alone (Rennie et al. 2003, Table 4): the class
    /// priors are left out unless the options give them explicitly, as scikit-learn's ComplementNB does. Uniform
    /// log priors shift every class by the same amount, so they change neither the decision nor the probabilities.
    /// </summary>
    protected override void ComputeLogPriors(int totalSamples)
    {
        base.ComputeLogPriors(totalSamples);
        bool explicitPriors = Options.ClassPriors != null && Options.ClassPriors.Length == NumClasses;
        if (NumClasses > 1 && !explicitPriors)
        {
            LogPriors = FilledVector(NumClasses, NumOps.Log(NumOps.FromDouble(1.0 / NumClasses)));
        }
    }

    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Normalize"] = _normalize;
        return metadata;
    }

    private void SerializeMatrix(Dictionary<string, object> data, string name, Matrix<T>? matrix)
    {
        SerializeMatrixValues(data, name, matrix);
    }

    private Matrix<T>? DeserializeMatrix(JObject obj, string name)
    {
        return DeserializeMatrixValues(obj, name);
    }
}
