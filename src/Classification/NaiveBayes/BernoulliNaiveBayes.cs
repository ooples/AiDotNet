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
/// Bernoulli Naive Bayes classifier for binary/boolean features.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Bernoulli Naive Bayes is suitable for classification with binary features
/// (features that are either 0 or 1, present or absent). It models each feature
/// as a Bernoulli distribution.
/// </para>
/// <para>
/// Unlike Multinomial Naive Bayes, Bernoulli NB explicitly models the absence of
/// features, making it suitable for problems where "not having" a feature is
/// informative.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// This classifier works best with yes/no, true/false, or present/absent data:
/// - Does the document contain this word? (yes/no)
/// - Is this feature present? (0 or 1)
/// - Does the user have this attribute?
///
/// The key difference from Multinomial NB is that Bernoulli NB cares about
/// absence - it penalizes when a feature that's usually present for a class
/// is absent in the sample.
///
/// Example use cases:
/// - Document classification with binary word presence (not counts)
/// - Spam detection with binary features
/// - Any classification with boolean attributes
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create Bernoulli Naive Bayes for binary feature classification
/// var options = new NaiveBayesOptions&lt;double&gt;();
///
/// // Prepare binary feature data (0 = absent, 1 = present)
/// var features = new Matrix&lt;double&gt;(4, 3);
/// features[0, 0] = 1; features[0, 1] = 1; features[0, 2] = 0; // Class 0
/// features[1, 0] = 1; features[1, 1] = 0; features[1, 2] = 0; // Class 0
/// features[2, 0] = 0; features[2, 1] = 1; features[2, 2] = 1; // Class 1
/// features[3, 0] = 0; features[3, 1] = 0; features[3, 2] = 1; // Class 1
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 1, 1 });
///
/// // Train by learning feature presence/absence probabilities per class
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new BernoulliNaiveBayes&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict using Bernoulli likelihood with absence penalty
/// var newSample = new Matrix&lt;double&gt;(1, 3);
/// newSample[0, 0] = 1; newSample[0, 1] = 1; newSample[0, 2] = 0;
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
public partial class BernoulliNaiveBayes<T> : NaiveBayesBase<T>
{
    /// <summary>
    /// Log of feature probabilities for presence (P(f=1|c)) for each class.
    /// Shape: [NumClasses, NumFeatures]
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _logFeatureProbsPresent;

    /// <summary>
    /// Log of feature probabilities for absence (P(f=0|c) = 1 - P(f=1|c)) for each class.
    /// Shape: [NumClasses, NumFeatures]
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _logFeatureProbsAbsent;

    /// <summary>
    /// Binarization threshold for converting continuous features to binary.
    /// </summary>
    private T _binarizeThreshold;

    /// <summary>
    /// Initializes a new instance of the BernoulliNaiveBayes class.
    /// </summary>
    /// <param name="options">Configuration options for the Naive Bayes classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    /// <param name="binarizeThreshold">Threshold for binarizing features. Default is 0.0.</param>
    public BernoulliNaiveBayes(NaiveBayesOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null,
        double binarizeThreshold = 0.0)
        : base(options, regularization)
    {
        _binarizeThreshold = NumOps.FromDouble(binarizeThreshold);
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>
    /// <returns>ModelType.BernoulliNaiveBayes</returns>

    /// <summary>
    /// Computes the log feature probabilities for presence and absence for each class.
    /// </summary>
    /// <param name="x">The input features matrix (will be binarized internally).</param>
    /// <param name="y">The target class labels vector.</param>
    /// <remarks>
    /// <para>
    /// For Bernoulli Naive Bayes, the probability of feature f being present given class c is:
    /// P(f=1|c) = (count of samples with f=1 in class c + alpha) / (count of samples in class c + 2*alpha)
    ///
    /// where alpha is the smoothing parameter.
    /// </para>
    /// </remarks>
    protected override void ComputeClassParameters(Matrix<T> x, Vector<T> y)
    {
        if (ClassCounts is null)
        {
            throw new InvalidOperationException("ClassCounts has not been initialized.");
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
        T alpha = NumOps.FromDouble(Options.Alpha);
        T twoAlpha = NumOps.FromDouble(2.0 * Options.Alpha);

        // Count features present (value > threshold) for each class with one bin count over
        // class * NumFeatures + feature (in int: a sum of ones in T stops at 2048 for Half); absent entries and
        // unknown labels go to a dropped last bin
        var presenceCounts = new Tensor<T>(new[] { NumClasses, NumFeatures });
        if (y.Length > 0 && NumClasses > 0 && NumFeatures > 0)
        {
            int n = x.Rows;
            int bins = NumClasses * NumFeatures;
            var features = Tensor<T>.FromMatrix(x);
            if (x.Columns != NumFeatures)
            {
                features = features.Slice(1, 0, NumFeatures);
            }

            var present = ZeroOneToInt(engine.TensorGreaterThan(features, _binarizeThreshold));
            var classIndex = GetClassIndexTensor(y).Reshape(n, 1);
            var known = engine.TensorGreaterEqual(classIndex, new Tensor<int>(new[] { n, 1 }));
            var codes = engine.TensorAdd(engine.TensorMultiplyScalar(classIndex, NumFeatures),
                engine.TensorArange<int>(0, NumFeatures).Reshape(1, NumFeatures));
            var dropped = new Tensor<int>(new[] { n, NumFeatures });
            engine.TensorFill(dropped, bins);
            var counted = engine.TensorMultiply(present, engine.TensorBroadcastTo(known, new[] { n, NumFeatures }));
            var binned = engine.TensorWhere(counted, codes, dropped).Reshape(n * NumFeatures);
            presenceCounts = CountsToValues(engine.TensorBinCount(binned, bins + 1).Slice(0, 0, bins))
                .Reshape(NumClasses, NumFeatures);
        }

        // Compute log probabilities with Laplace smoothing
        // P(f=1|c) = (count + alpha) / (class_count + 2*alpha)
        var classCounts = CountsToValues(new Tensor<int>(ClassCounts, new[] { ClassCounts.Length })).ToVector();
        var denominators = classCounts.Length == 0
            ? new Tensor<T>(new[] { 0, 1 })
            : engine.TensorAddScalar(classCounts.AsTensor(), twoAlpha).Reshape(NumClasses, 1);
        var probPresent = engine.TensorDivide(engine.TensorAddScalar(presenceCounts, alpha), denominators);
        var probAbsent = engine.ScalarMinusTensor(NumOps.One, probPresent);

        _logFeatureProbsPresent = engine.TensorLog(probPresent).ToMatrix();
        _logFeatureProbsAbsent = engine.TensorLog(probAbsent).ToMatrix();
    }

    private void ComputeClassParametersDouble(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int cols = x.Columns;
        int numFeatures = NumFeatures;
        int numClasses = NumClasses;
        double alpha = Options.Alpha;
        double twoAlpha = 2.0 * alpha;
        double threshold = Unsafe.As<T, double>(ref _binarizeThreshold);

        var presentMatrix = new Matrix<T>(numClasses, numFeatures);
        var absentMatrix = new Matrix<T>(numClasses, numFeatures);
        if (numClasses == 0 || numFeatures == 0)
        {
            _logFeatureProbsPresent = presentMatrix;
            _logFeatureProbsAbsent = absentMatrix;
            return;
        }

        var counts = new int[numClasses * numFeatures];
        if (y.Length > 0 && ClassLabels is not null)
        {
            ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
            ref double labelRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ClassLabels.AsSpan()));
            int labelCount = ClassLabels.Length;

            for (int i = 0; i < n; i++)
            {
                int c = FindLabelIndexDouble(ref labelRef, labelCount, Unsafe.Add(ref yRef, i));
                if (c < 0) continue;

                ref double rowRef = ref Unsafe.Add(ref xRef, i * cols);
                int rowBase = c * numFeatures;
                for (int f = 0; f < numFeatures; f++)
                {
                    if (Unsafe.Add(ref rowRef, f) > threshold)
                    {
                        counts[rowBase + f]++;
                    }
                }
            }
        }

        ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(presentMatrix.AsWritableSpan()));
        ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(absentMatrix.AsWritableSpan()));
        int[] classCounts = ClassCounts!;

        for (int c = 0; c < numClasses; c++)
        {
            double invDenom = 1.0 / (classCounts[c] + twoAlpha);
            int rowBase = c * numFeatures;
            for (int f = 0; f < numFeatures; f++)
            {
                double probPresent = (counts[rowBase + f] + alpha) * invDenom;
                double probAbsent = 1.0 - probPresent;
                Unsafe.Add(ref pRef, rowBase + f) = Math.Log(probPresent);
                Unsafe.Add(ref aRef, rowBase + f) = Math.Log(probAbsent);
            }
        }

        _logFeatureProbsPresent = presentMatrix;
        _logFeatureProbsAbsent = absentMatrix;
    }

    private void ComputeClassParametersFloat(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int cols = x.Columns;
        int numFeatures = NumFeatures;
        int numClasses = NumClasses;
        float alpha = (float)Options.Alpha;
        float twoAlpha = (float)(2.0 * Options.Alpha);
        float threshold = Unsafe.As<T, float>(ref _binarizeThreshold);

        var presentMatrix = new Matrix<T>(numClasses, numFeatures);
        var absentMatrix = new Matrix<T>(numClasses, numFeatures);
        if (numClasses == 0 || numFeatures == 0)
        {
            _logFeatureProbsPresent = presentMatrix;
            _logFeatureProbsAbsent = absentMatrix;
            return;
        }

        var counts = new int[numClasses * numFeatures];
        if (y.Length > 0 && ClassLabels is not null)
        {
            ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
            ref float labelRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ClassLabels.AsSpan()));
            int labelCount = ClassLabels.Length;

            for (int i = 0; i < n; i++)
            {
                int c = FindLabelIndexFloat(ref labelRef, labelCount, Unsafe.Add(ref yRef, i));
                if (c < 0) continue;

                ref float rowRef = ref Unsafe.Add(ref xRef, i * cols);
                int rowBase = c * numFeatures;
                for (int f = 0; f < numFeatures; f++)
                {
                    if (Unsafe.Add(ref rowRef, f) > threshold)
                    {
                        counts[rowBase + f]++;
                    }
                }
            }
        }

        ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(presentMatrix.AsWritableSpan()));
        ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(absentMatrix.AsWritableSpan()));
        int[] classCounts = ClassCounts!;

        for (int c = 0; c < numClasses; c++)
        {
            float invDenom = 1f / (classCounts[c] + twoAlpha);
            int rowBase = c * numFeatures;
            for (int f = 0; f < numFeatures; f++)
            {
                float probPresent = (counts[rowBase + f] + alpha) * invDenom;
                float probAbsent = 1f - probPresent;
                Unsafe.Add(ref pRef, rowBase + f) = (float)Math.Log(probPresent);
                Unsafe.Add(ref aRef, rowBase + f) = (float)Math.Log(probAbsent);
            }
        }

        _logFeatureProbsPresent = presentMatrix;
        _logFeatureProbsAbsent = absentMatrix;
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
    /// Computes the log-likelihood of a sample given a class using Bernoulli distribution.
    /// </summary>
    /// <param name="sample">The feature vector for a single sample.</param>
    /// <param name="classIndex">The class index.</param>
    /// <returns>The log-likelihood log P(sample|class).</returns>
    /// <remarks>
    /// <para>
    /// For Bernoulli Naive Bayes, the log-likelihood accounts for both presence and absence:
    /// log P(x|c) = sum over all features of:
    ///   if feature is present: log P(f=1|c)
    ///   if feature is absent: log P(f=0|c)
    /// </para>
    /// </remarks>
    protected override T ComputeLogLikelihood(Vector<T> sample, int classIndex)
    {
        return SingleSampleLogLikelihood(sample, classIndex);
    }

    /// <inheritdoc/>
    private protected override Tensor<T> ComputeLogLikelihoods(Matrix<T> input)
    {
        if (_logFeatureProbsPresent == null || _logFeatureProbsAbsent == null)
        {
            throw new InvalidOperationException("Model must be trained before computing log-likelihood.");
        }

        if (input.Rows == 0 || NumClasses == 0 || NumFeatures == 0)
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

        // Add log P(f=1|c) where the feature is present (value > threshold), log P(f=0|c) otherwise
        var engine = Engine;
        var features = Tensor<T>.FromMatrix(input);
        if (input.Columns != NumFeatures)
        {
            features = features.Slice(1, 0, NumFeatures);
        }

        var presence = ZeroOneToInt(engine.TensorGreaterThan(features, _binarizeThreshold));
        var table = engine.TensorStack(new[]
        {
            Tensor<T>.FromMatrix(_logFeatureProbsAbsent),
            Tensor<T>.FromMatrix(_logFeatureProbsPresent)
        }, 2);
        return SumSelectedLogProbabilities(presence, table, 2);
    }

    private Tensor<T> ComputeLogLikelihoodsDouble(Matrix<T> input)
    {
        int n = input.Rows;
        int cols = input.Columns;
        int numFeatures = NumFeatures;
        int numClasses = NumClasses;
        int simdWidth = System.Numerics.Vector<double>.Count;
        double threshold = Unsafe.As<T, double>(ref _binarizeThreshold);
        var threshVec = new System.Numerics.Vector<double>(threshold);

        var result = new Tensor<T>(new[] { n, numClasses });
        ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(_logFeatureProbsPresent!.AsSpan()));
        ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(_logFeatureProbsAbsent!.AsSpan()));
        ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        for (int i = 0; i < n; i++)
        {
            ref double rowRef = ref Unsafe.Add(ref xRef, i * cols);
            ref double outRowRef = ref Unsafe.Add(ref outRef, i * numClasses);

            for (int c = 0; c < numClasses; c++)
            {
                ref double pRowRef = ref Unsafe.Add(ref pRef, c * numFeatures);
                ref double aRowRef = ref Unsafe.Add(ref aRef, c * numFeatures);
                var acc = System.Numerics.Vector<double>.Zero;
                int f = 0;
                for (; f <= numFeatures - simdWidth; f += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rowRef, f)));
                    var pv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRowRef, f)));
                    var av = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref aRowRef, f)));
                    var mask = System.Numerics.Vector.GreaterThan(xv, threshVec);
                    acc += System.Numerics.Vector.ConditionalSelect(mask, pv, av);
                }
                double sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
                for (; f < numFeatures; f++)
                {
                    sum += Unsafe.Add(ref rowRef, f) > threshold
                        ? Unsafe.Add(ref pRowRef, f)
                        : Unsafe.Add(ref aRowRef, f);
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
        float threshold = Unsafe.As<T, float>(ref _binarizeThreshold);
        var threshVec = new System.Numerics.Vector<float>(threshold);

        var result = new Tensor<T>(new[] { n, numClasses });
        ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(_logFeatureProbsPresent!.AsSpan()));
        ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(_logFeatureProbsAbsent!.AsSpan()));
        ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        for (int i = 0; i < n; i++)
        {
            ref float rowRef = ref Unsafe.Add(ref xRef, i * cols);
            ref float outRowRef = ref Unsafe.Add(ref outRef, i * numClasses);

            for (int c = 0; c < numClasses; c++)
            {
                ref float pRowRef = ref Unsafe.Add(ref pRef, c * numFeatures);
                ref float aRowRef = ref Unsafe.Add(ref aRef, c * numFeatures);
                var acc = System.Numerics.Vector<float>.Zero;
                int f = 0;
                for (; f <= numFeatures - simdWidth; f += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rowRef, f)));
                    var pv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRowRef, f)));
                    var av = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref aRowRef, f)));
                    var mask = System.Numerics.Vector.GreaterThan(xv, threshVec);
                    acc += System.Numerics.Vector.ConditionalSelect(mask, pv, av);
                }
                float sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
                for (; f < numFeatures; f++)
                {
                    sum += Unsafe.Add(ref rowRef, f) > threshold
                        ? Unsafe.Add(ref pRowRef, f)
                        : Unsafe.Add(ref aRowRef, f);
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
        metadata.AdditionalInfo["DistributionType"] = "Bernoulli";
        metadata.AdditionalInfo["BinarizeThreshold"] = NumOps.ToDouble(_binarizeThreshold);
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
