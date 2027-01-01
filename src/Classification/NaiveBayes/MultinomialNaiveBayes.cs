using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Classification.NaiveBayes;

/// <summary>
/// Multinomial Naive Bayes classifier for discrete count data.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Multinomial Naive Bayes is suitable for classification with discrete features
/// representing counts or frequencies (e.g., word counts in text classification).
/// It models each feature as a multinomial distribution.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// This classifier works best with count data - things you can count, like:
/// - Number of times each word appears in a document (text classification)
/// - Number of each type of event
/// - Frequency of features in categorical data
///
/// It's the go-to algorithm for spam detection and sentiment analysis!
///
/// During training, it learns how often each feature occurs in each class.
/// During prediction, it calculates which class is most likely given the
/// observed feature counts.
///
/// Example use cases:
/// - Spam detection (word counts in emails)
/// - Topic classification of documents
/// - Sentiment analysis (positive/negative word counts)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create Multinomial Naive Bayes for text classification with word counts
/// var options = new NaiveBayesOptions&lt;double&gt;();
///
/// // Prepare word count features (bag-of-words representation)
/// var features = new Matrix&lt;double&gt;(4, 3);
/// features[0, 0] = 5; features[0, 1] = 1; features[0, 2] = 0; // Class 0: high word1
/// features[1, 0] = 3; features[1, 1] = 2; features[1, 2] = 0; // Class 0
/// features[2, 0] = 0; features[2, 1] = 1; features[2, 2] = 4; // Class 1: high word3
/// features[3, 0] = 0; features[3, 1] = 2; features[3, 2] = 3; // Class 1
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 1, 1 });
///
/// // Train by learning word frequency distributions per class
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new MultinomialNaiveBayes&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class based on word count likelihoods
/// var newSample = new Matrix&lt;double&gt;(1, 3);
/// newSample[0, 0] = 4; newSample[0, 1] = 1; newSample[0, 2] = 0;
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
[ResearchPaper("A Comparison of Event Models for Naive Bayes Text Classification", "https://www.cs.cmu.edu/~knigam/papers/multinomial-aaaiws98.pdf")]
public partial class MultinomialNaiveBayes<T> : NaiveBayesBase<T>
{
    /// <summary>
    /// Log of feature probabilities for each class.
    /// Shape: [NumClasses, NumFeatures]
    /// Contains log P(feature | class) with Laplace smoothing.
    /// </summary>
    [Buffer]
    private Matrix<T>? _logFeatureProbs;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _featureMinShift;

    /// <summary>
    /// Initializes a new instance of the MultinomialNaiveBayes class.
    /// </summary>
    /// <param name="options">Configuration options for the Naive Bayes classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public MultinomialNaiveBayes(NaiveBayesOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>
    /// <returns>ModelType.MultinomialNaiveBayes</returns>

    /// <summary>
    /// Computes the log feature probabilities for each class using Laplace smoothing.
    /// </summary>
    /// <param name="x">The input features matrix (should contain non-negative counts).</param>
    /// <param name="y">The target class labels vector.</param>
    /// <remarks>
    /// <para>
    /// For multinomial Naive Bayes, the probability of feature f given class c is:
    /// P(f|c) = (count(f,c) + alpha) / (sum of all feature counts for c + alpha * n_features)
    ///
    /// where alpha is the smoothing parameter (Laplace smoothing when alpha=1).
    /// </para>
    /// </remarks>
    protected override void ComputeClassParameters(Matrix<T> x, Vector<T> y)
    {
        // Multinomial Naive Bayes requires non-negative feature values (counts/frequencies).
        // Negative values cause Log(negative) = NaN, silently corrupting the model.
        // Shift features to non-negative if any negatives are present.
        // Per scikit-learn: MultinomialNB handles this by shifting each feature by its minimum.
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

        var engine = Engine;

        // shift_f = max(0, -min_i x[i, f]); adding a zero shift leaves the features unchanged
        var features = Tensor<T>.FromMatrix(x);
        var shift = engine.TensorClampMin(engine.ReduceMax(engine.TensorNegate(features), new[] { 0 }, false), NumOps.Zero);
        _featureMinShift = shift.ToVector();
        features = engine.TensorAdd(features, shift.Reshape(1, x.Columns));

        T alpha = NumOps.FromDouble(Options.Alpha);
        T alphaTimesNumFeatures = NumOps.FromDouble(Options.Alpha * NumFeatures);

        // Sum of all feature values per class via the one-hot membership matrix
        var featureSums = new Tensor<T>(new[] { NumClasses, NumFeatures });
        if (y.Length > 0 && NumClasses > 0)
        {
            featureSums = engine.TensorMatMul(engine.TensorTranspose(ClassMembership(y)), features);
        }

        var totalSums = engine.ReduceSum(featureSums, new[] { 1 }, true);

        // Compute log probabilities with Laplace smoothing
        // P(f|c) = (count(f,c) + alpha) / (total_count(c) + alpha * n_features)
        var probs = engine.TensorDivide(engine.TensorAddScalar(featureSums, alpha),
            engine.TensorAddScalar(totalSums, alphaTimesNumFeatures));
        _logFeatureProbs = engine.TensorLog(probs).ToMatrix();
    }

    private void ComputeClassParametersDouble(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int cols = x.Columns;
        int numFeatures = NumFeatures;
        int numClasses = NumClasses;
        double alpha = Options.Alpha;
        double alphaTimesNumFeatures = alpha * numFeatures;

        ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
        var shiftVec = new Vector<T>(cols);
        ref double shiftRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(shiftVec.AsWritableSpan()));

        int simdWidth = System.Numerics.Vector<double>.Count;
        // Initialize shiftRef with first row's negated values, then reduce max(-x) across rows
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
            _logFeatureProbs = logProbsMatrix;
            return;
        }

        ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logProbsMatrix.AsWritableSpan()));

        if (y.Length > 0 && ClassLabels is not null)
        {
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
            ref double labelRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ClassLabels.AsSpan()));
            int labelCount = ClassLabels.Length;

            for (int i = 0; i < n; i++)
            {
                double yi = Unsafe.Add(ref yRef, i);
                int c = FindLabelIndexDouble(ref labelRef, labelCount, yi);
                if (c < 0) continue;

                ref double rowRef = ref Unsafe.Add(ref xRef, i * cols);
                ref double accRef = ref Unsafe.Add(ref outRef, c * numFeatures);
                int f = 0;
                for (; f <= numFeatures - simdWidth; f += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rowRef, f)));
                    var sv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref shiftRef, f)));
                    var av = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref accRef, f)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref accRef, f)), av + (xv + sv));
                }
                for (; f < numFeatures; f++)
                {
                    Unsafe.Add(ref accRef, f) += Unsafe.Add(ref rowRef, f) + Unsafe.Add(ref shiftRef, f);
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
            for (int f = 0; f < numFeatures; f++)
            {
                Unsafe.Add(ref rowRef, f) = Math.Log((Unsafe.Add(ref rowRef, f) + alpha) * invDenom);
            }
        }

        _logFeatureProbs = logProbsMatrix;
    }

    private void ComputeClassParametersFloat(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int cols = x.Columns;
        int numFeatures = NumFeatures;
        int numClasses = NumClasses;
        float alpha = (float)Options.Alpha;
        float alphaTimesNumFeatures = (float)(Options.Alpha * numFeatures);

        ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
        var shiftVec = new Vector<T>(cols);
        ref float shiftRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(shiftVec.AsWritableSpan()));

        int simdWidth = System.Numerics.Vector<float>.Count;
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
            _logFeatureProbs = logProbsMatrix;
            return;
        }

        ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logProbsMatrix.AsWritableSpan()));

        if (y.Length > 0 && ClassLabels is not null)
        {
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
            ref float labelRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ClassLabels.AsSpan()));
            int labelCount = ClassLabels.Length;

            for (int i = 0; i < n; i++)
            {
                float yi = Unsafe.Add(ref yRef, i);
                int c = FindLabelIndexFloat(ref labelRef, labelCount, yi);
                if (c < 0) continue;

                ref float rowRef = ref Unsafe.Add(ref xRef, i * cols);
                ref float accRef = ref Unsafe.Add(ref outRef, c * numFeatures);
                int f = 0;
                for (; f <= numFeatures - simdWidth; f += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rowRef, f)));
                    var sv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref shiftRef, f)));
                    var av = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref accRef, f)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref accRef, f)), av + (xv + sv));
                }
                for (; f < numFeatures; f++)
                {
                    Unsafe.Add(ref accRef, f) += Unsafe.Add(ref rowRef, f) + Unsafe.Add(ref shiftRef, f);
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
            for (int f = 0; f < numFeatures; f++)
            {
                Unsafe.Add(ref rowRef, f) = (float)Math.Log((Unsafe.Add(ref rowRef, f) + alpha) * invDenom);
            }
        }

        _logFeatureProbs = logProbsMatrix;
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
    /// Computes the log-likelihood of a sample given a class using multinomial distribution.
    /// </summary>
    /// <param name="sample">The feature vector for a single sample (should be non-negative counts).</param>
    /// <param name="classIndex">The class index.</param>
    /// <returns>The log-likelihood log P(sample|class).</returns>
    /// <remarks>
    /// <para>
    /// For multinomial Naive Bayes, the log-likelihood is:
    /// log P(x|c) = sum over all features of: x_f * log P(f|c)
    ///
    /// where x_f is the count for feature f in the sample.
    /// </para>
    /// </remarks>
    protected override T ComputeLogLikelihood(Vector<T> sample, int classIndex)
    {
        return SingleSampleLogLikelihood(sample, classIndex);
    }

    /// <inheritdoc/>
    private protected override Tensor<T> ComputeLogLikelihoods(Matrix<T> input)
    {
        if (_logFeatureProbs == null)
        {
            throw new InvalidOperationException("Model must be trained before computing log-likelihood.");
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

        // Apply the same shift used during training (clamped at zero), then sum x_f * log P(f|c)
        var engine = Engine;
        var features = Tensor<T>.FromMatrix(input);
        if (input.Columns != NumFeatures)
        {
            features = features.Slice(1, 0, NumFeatures);
        }

        if (_featureMinShift is not null)
        {
            var shift = FitToLength(_featureMinShift, NumFeatures).AsTensor().Reshape(1, NumFeatures);
            features = engine.TensorAdd(features, shift);
        }

        features = engine.TensorClampMin(features, NumOps.Zero);
        return engine.TensorMatMul(features, engine.TensorTranspose(Tensor<T>.FromMatrix(_logFeatureProbs)));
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
        ref double logPRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(_logFeatureProbs!.AsSpan()));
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
                Unsafe.Add(ref outRowRef, c) = sum;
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
        ref float logPRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(_logFeatureProbs!.AsSpan()));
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
                Unsafe.Add(ref outRowRef, c) = sum;
            }
        }

        return result;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["DistributionType"] = "Multinomial";
        return metadata;
    }
}
