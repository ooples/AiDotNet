using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.NaiveBayes;

/// <summary>
/// Gaussian Naive Bayes classifier for continuous features.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Gaussian Naive Bayes assumes that the continuous features follow a Gaussian (normal)
/// distribution within each class. It estimates the mean and variance of each feature
/// for each class during training, then uses these to compute the probability density
/// during prediction.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// This classifier works well with continuous data (like measurements: height, weight, temperature).
/// It assumes each feature follows a bell-shaped curve (normal distribution) for each class.
///
/// During training, it learns:
/// - The average value of each feature for each class
/// - How spread out (variance) each feature is for each class
///
/// During prediction, it calculates how likely a new data point is under each class's
/// distribution and picks the most likely class.
///
/// Example use cases:
/// - Classifying iris flowers based on petal/sepal measurements
/// - Medical diagnosis based on patient vitals
/// - Weather prediction based on sensor readings
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create Gaussian Naive Bayes for continuous feature classification
/// var options = new NaiveBayesOptions&lt;double&gt;();
///
/// // Prepare continuous measurement data: 6 samples with 2 features
/// var features = new Matrix&lt;double&gt;(6, 2);
/// features[0, 0] = 1.0; features[0, 1] = 1.1;
/// features[1, 0] = 1.2; features[1, 1] = 0.9;
/// features[2, 0] = 0.8; features[2, 1] = 1.0;
/// features[3, 0] = 5.0; features[3, 1] = 5.1;
/// features[4, 0] = 5.2; features[4, 1] = 4.9;
/// features[5, 0] = 4.8; features[5, 1] = 5.0;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train by estimating per-class Gaussian parameters (mean, variance)
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GaussianNaiveBayes&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict using Gaussian probability density function
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 1.1; newSample[0, 1] = 1.0;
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
public partial class GaussianNaiveBayes<T> : NaiveBayesBase<T>
{
    /// <summary>
    /// Mean values for each feature in each class.
    /// Shape: [NumClasses, NumFeatures]
    /// </summary>
    [Buffer]
    private Matrix<T>? _means;

    /// <summary>
    /// Variance values for each feature in each class.
    /// Shape: [NumClasses, NumFeatures]
    /// </summary>
    [Buffer]
    private Matrix<T>? _variances;

    /// <summary>
    /// Precomputed log(2 * pi) for efficiency in log-likelihood calculation.
    /// </summary>
    private readonly T _log2Pi;

    /// <summary>
    /// Cached per-(class, feature) 1/sqrt(variance) for fast prediction without recomputing sqrt on every call.
    /// </summary>
    [NonSerialized]
    private double[]? _cachedInvStd;

    /// <summary>
    /// Cached per-class constant term -0.5 * sum_f (log(2*pi) + log(variance_cf)).
    /// </summary>
    [NonSerialized]
    private double[]? _cachedConstTerms;

    /// <summary>
    /// Reference to the _variances matrix that _cachedInvStd and _cachedConstTerms were built from.
    /// </summary>
    [NonSerialized]
    private Matrix<T>? _cachedVariancesRef;

    /// <summary>
    /// Initializes a new instance of the GaussianNaiveBayes class.
    /// </summary>
    /// <param name="options">Configuration options for the Naive Bayes classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public GaussianNaiveBayes(NaiveBayesOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _log2Pi = NumOps.FromDouble(Math.Log(2.0 * Math.PI));
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>
    /// <returns>ModelType.GaussianNaiveBayes</returns>

    /// <summary>
    /// Computes the mean and variance of each feature for each class.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target class labels vector.</param>
    protected override void ComputeClassParameters(Matrix<T> x, Vector<T> y)
    {
        _cachedVariancesRef = null;
        _cachedInvStd = null;
        _cachedConstTerms = null;

        var engine = Engine;
        T minVar = NumOps.FromDouble(Options.MinVariance);
        if (NumClasses == 0 || NumFeatures == 0 || y.Length == 0)
        {
            // Zero mean and minimum variance for classes with no samples
            _means = new Matrix<T>(NumClasses, NumFeatures);
            var empty = new Tensor<T>(new[] { NumClasses, NumFeatures });
            engine.TensorFill(empty, minVar);
            _variances = empty.ToMatrix();
            return;
        }

        // Fast path for double: avoids ~15 intermediate Tensor<T> allocations and DoubleArrays.From(x) copy.
        if (x is Matrix<double> xD && y is Vector<double> yD && ClassLabels is Vector<double> labelsD)
        {
            int n = xD.Rows;
            int stride = xD.Columns;
            int numFeatures = NumFeatures;
            int numClasses = NumClasses;
            var xSpan = xD.AsSpan();
            var ySpan = yD.AsSpan();
            var lSpan = labelsD.AsSpan();

            var classIdx = new int[n];
            var counts = new int[numClasses];
            for (int i = 0; i < n; i++)
            {
                double yi = ySpan[i];
                int ci = -1;
                for (int c = 0; c < numClasses; c++)
                {
                    if (lSpan[c] == yi)
                    {
                        ci = c;
                        break;
                    }
                }
                classIdx[i] = ci;
                if (ci >= 0) counts[ci]++;
            }

            var meansMat = new Matrix<double>(numClasses, numFeatures);
            var varsMat = new Matrix<double>(numClasses, numFeatures);
            var meansSpan = meansMat.AsWritableSpan();
            var varsSpan = varsMat.AsWritableSpan();

            // Pass 1: accumulate per-class sums and overall per-feature max magnitude
            var magnitudes = new double[numFeatures];
            var invCounts = new double[numClasses];
            var invSqrtCounts = new double[numClasses];
            for (int c = 0; c < numClasses; c++)
            {
                if (counts[c] > 0)
                {
                    invCounts[c] = 1.0 / counts[c];
                    invSqrtCounts[c] = 1.0 / Math.Sqrt(counts[c]);
                }
            }

            for (int i = 0; i < n; i++)
            {
                int ci = classIdx[i];
                int rowOff = i * stride;
                if (ci >= 0)
                {
                    double w = invCounts[ci];
                    int mOff = ci * numFeatures;
                    for (int f = 0; f < numFeatures; f++)
                    {
                        double v = xSpan[rowOff + f];
                        meansSpan[mOff + f] += v * w;
                        double abs = Math.Abs(v);
                        if (abs > magnitudes[f]) magnitudes[f] = abs;
                    }
                }
                else
                {
                    for (int f = 0; f < numFeatures; f++)
                    {
                        double abs = Math.Abs(xSpan[rowOff + f]);
                        if (abs > magnitudes[f]) magnitudes[f] = abs;
                    }
                }
            }

            // Prepare scales for LargestFeatureVariance (same power-of-two scaling as LargestFeatureVariance)
            var scales = new double[numFeatures];
            var invScales = new double[numFeatures];
            if (!_floorsVariances)
            {
                for (int f = 0; f < numFeatures; f++)
                {
                    if (magnitudes[f] == 0.0) continue;
                    double colScale = Math.Pow(2.0, Math.Floor(Math.Log(magnitudes[f], 2.0)));
                    scales[f] = colScale;
                    invScales[f] = 1.0 / colScale;
                }
            }

            var overallMeans = _floorsVariances ? null : new double[numFeatures];
            var overallSquares = _floorsVariances ? null : new double[numFeatures];

            // Pass 2: per-class variance (scaled before squaring to prevent overflow) + Welford overall feature variance
            for (int i = 0; i < n; i++)
            {
                int ci = classIdx[i];
                int rowOff = i * stride;
                if (ci >= 0)
                {
                    double invSqrt = invSqrtCounts[ci];
                    int mOff = ci * numFeatures;
                    for (int f = 0; f < numFeatures; f++)
                    {
                        double diff = (xSpan[rowOff + f] - meansSpan[mOff + f]) * invSqrt;
                        varsSpan[mOff + f] += diff * diff;
                    }
                }

                if (overallMeans is not null && overallSquares is not null)
                {
                    double invRowCount = 1.0 / (i + 1);
                    for (int f = 0; f < numFeatures; f++)
                    {
                        double invScale = invScales[f];
                        if (invScale == 0.0) continue;
                        double val = xSpan[rowOff + f] * invScale;
                        double delta = val - overallMeans[f];
                        overallMeans[f] += delta * invRowCount;
                        overallSquares[f] += delta * (val - overallMeans[f]);
                    }
                }
            }

            double smoothingD = 0.0;
            if (overallSquares is not null)
            {
                double share = Options.MinVariance;
                for (int f = 0; f < numFeatures; f++)
                {
                    double colScale = scales[f];
                    if (colScale == 0.0) continue;
                    double v = share * (overallSquares[f] / n) * colScale * colScale;
                    if (v > smoothingD) smoothingD = v;
                }
            }

            double minVarD = Options.MinVariance;
            for (int c = 0; c < numClasses; c++)
            {
                int mOff = c * numFeatures;
                if (smoothingD > 0.0)
                {
                    for (int f = 0; f < numFeatures; f++)
                        varsSpan[mOff + f] += smoothingD;
                }
                else
                {
                    for (int f = 0; f < numFeatures; f++)
                    {
                        double v = varsSpan[mOff + f];
                        varsSpan[mOff + f] = v < minVarD ? minVarD : v;
                    }
                }
            }

            _means = (Matrix<T>)(object)meansMat;
            _variances = (Matrix<T>)(object)varsMat;
            return;
        }

        // Per-class sample counts (in int: a sum of one-hot rows in T stops at 2048 for Half) and feature sums
        // via the one-hot membership matrix
        // Each membership entry is divided by its class count (in double) before the sums, which then
        // cannot overflow Half
        var features = Tensor<T>.FromMatrix(x);
        var weightsT = engine.TensorTranspose(ClassMeanWeights(y));

        // Mean of each feature (zero for classes with no samples)
        var means = engine.TensorMatMul(weightsT, features);

        // Variance of each feature around its class mean (using n, not n-1, for sklearn compatibility).
        // The deviations are divided by their largest magnitude per feature before squaring (a Half
        // square overflows past 255) and the scale is multiplied back twice afterwards.
        var sampleMeans = engine.TensorGather(means, GetClassIndexTensor(y), 0);
        var centered = engine.TensorSubtract(features, sampleMeans);
        var scale = engine.ReduceMax(engine.TensorAbs(centered), new[] { 0 }, true);
        var ones = new Tensor<T>(scale.Shape.ToArray());
        engine.TensorFill(ones, NumOps.One);
        var safeScale = engine.TensorWhere(engine.TensorGreaterThan(scale, NumOps.Zero), scale, ones);
        var unit = engine.TensorDivide(centered, engine.TensorBroadcastTo(safeScale, centered.Shape.ToArray()));
        var wideScale = engine.TensorBroadcastTo(safeScale, new[] { NumClasses, safeScale.Shape[1] });
        var variances = engine.TensorMultiply(engine.TensorMultiply(
            engine.TensorMatMul(weightsT, engine.TensorMultiply(unit, unit)), wideScale), wideScale);

        // scikit-learn's GaussianNB: epsilon_ = var_smoothing * (largest variance of a feature over all rows) is added to
        // every variance, so the smoothing follows the scale of the data. When it is zero (constant features, or below
        // the smallest number of T) the minimum itself keeps the variances positive.
        _means = means.ToMatrix();
        T smoothing = _floorsVariances ? NumOps.Zero : NumOps.FromDouble(LargestFeatureVariance(x, Options.MinVariance));
        _variances = NumOps.GreaterThan(smoothing, NumOps.Zero)
            ? engine.TensorAddScalar(variances, smoothing).ToMatrix()
            : engine.TensorClampMin(variances, minVar).ToMatrix();
    }

    /// <summary>
    /// Computes the log-likelihood of a sample given a class using Gaussian distribution.
    /// </summary>
    /// <param name="sample">The feature vector for a single sample.</param>
    /// <param name="classIndex">The class index.</param>
    /// <returns>The log-likelihood log P(sample|class).</returns>
    /// <remarks>
    /// <para>
    /// The Gaussian log-likelihood for a feature x given class c is:
    /// log P(x|c) = -0.5 * [log(2*pi) + log(variance) + (x - mean)^2 / variance]
    /// </para>
    /// <para>
    /// The total log-likelihood is the sum over all features (assuming independence).
    /// </para>
    /// </remarks>
    protected override T ComputeLogLikelihood(Vector<T> sample, int classIndex)
    {
        return SingleSampleLogLikelihood(sample, classIndex);
    }

    /// <summary>
    /// True for a model from a file that was saved when MinVariance was the smallest allowed variance. It keeps that rule
    /// when it is trained again.
    /// </summary>
    private bool _floorsVariances;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("GaussianNaiveBayes._floorsVariances", () => _floorsVariances = true);
    }

    /// <summary>A share of the largest variance (over n) of a feature over all rows, in double.</summary>
    private double LargestFeatureVariance(Matrix<T> x, double share)
    {
        int rows = x.Rows;
        int stride = x.Columns;
        int cols = Math.Min(stride, NumFeatures);
        if (rows == 0 || cols == 0) return 0.0;

        double[] values = DoubleArrays.From(x);

        // Pass 1 (row-major for cache locality): find max magnitude per column.
        var magnitudes = new double[cols];
        for (int row = 0; row < rows; row++)
        {
            int rowOffset = row * stride;
            for (int col = 0; col < cols; col++)
            {
                double abs = Math.Abs(values[rowOffset + col]);
                if (abs > magnitudes[col]) magnitudes[col] = abs;
            }
        }

        var scales = new double[cols];
        var invScales = new double[cols];
        for (int col = 0; col < cols; col++)
        {
            if (magnitudes[col] == 0.0) continue;
            // The variance itself can overflow where the share of it doesn't, so it is taken of values divided by their
            // magnitude. That is a power of two, which divides without rounding.
            double scale = Math.Pow(2.0, Math.Floor(Math.Log(magnitudes[col], 2.0)));
            scales[col] = scale;
            invScales[col] = 1.0 / scale;
        }

        // Pass 2 (row-major): Welford online mean and sum of squared deviations per column.
        var means = new double[cols];
        var squares = new double[cols];
        for (int row = 0; row < rows; row++)
        {
            int rowOffset = row * stride;
            double invCount = 1.0 / (row + 1);
            for (int col = 0; col < cols; col++)
            {
                double invScale = invScales[col];
                if (invScale == 0.0) continue;
                double value = values[rowOffset + col] * invScale;
                double delta = value - means[col];
                means[col] += delta * invCount;
                squares[col] += delta * (value - means[col]);
            }
        }

        double largest = 0.0;
        for (int col = 0; col < cols; col++)
        {
            double scale = scales[col];
            if (scale == 0.0) continue;
            double v = share * (squares[col] / rows) * scale * scale;
            if (v > largest) largest = v;
        }

        return largest;
    }

    /// <inheritdoc/>
    private protected override Tensor<T> ComputeLogLikelihoods(Matrix<T> input)
    {
        if (_means == null || _variances == null)
        {
            throw new InvalidOperationException("Model must be trained before computing log-likelihood.");
        }

        int n = input.Rows;
        int numClasses = NumClasses;
        int numFeatures = NumFeatures;
        if (n == 0 || numClasses == 0)
        {
            return new Tensor<T>(new[] { n, numClasses });
        }

        // Fast path for double: avoids allocating 4x 3D [rows, NumClasses, NumFeatures] tensors
        // and caches 1/sqrt(variance) + log normalizer terms across predictions.
        if (input is Matrix<double> inputD && _means is Matrix<double> meansD && _variances is Matrix<double> variancesD)
        {
            var meansSpan = meansD.AsSpan();
            var inputSpan = inputD.AsSpan();
            int inputStride = inputD.Columns;

            if (!ReferenceEquals(_cachedVariancesRef, _variances) || _cachedInvStd is null || _cachedConstTerms is null)
            {
                double log2Pi = Math.Log(2.0 * Math.PI);
                var variancesSpan = variancesD.AsSpan();
                var invStd = new double[numClasses * numFeatures];
                var constT = new double[numClasses];
                for (int c = 0; c < numClasses; c++)
                {
                    double constSum = 0.0;
                    int offset = c * numFeatures;
                    for (int f = 0; f < numFeatures; f++)
                    {
                        double variance = variancesSpan[offset + f];
                        invStd[offset + f] = 1.0 / Math.Sqrt(variance);
                        constSum += log2Pi + Math.Log(variance);
                    }

                    constT[c] = -0.5 * constSum;
                }

                _cachedInvStd = invStd;
                _cachedConstTerms = constT;
                _cachedVariancesRef = _variances;
            }

            var invStdArr = _cachedInvStd;
            var constTerms = _cachedConstTerms;

            var outputTensor = new Tensor<double>(new[] { n, numClasses });
            var outputSpan = outputTensor.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int inRow = i * inputStride;
                int outRow = i * numClasses;
                for (int c = 0; c < numClasses; c++)
                {
                    int cOffset = c * numFeatures;
                    double sqSum = 0.0;
                    for (int f = 0; f < numFeatures; f++)
                    {
                        double z = (inputSpan[inRow + f] - meansSpan[cOffset + f]) * invStdArr[cOffset + f];
                        sqSum += z * z;
                    }

                    outputSpan[outRow + c] = constTerms[c] - 0.5 * sqSum;
                }
            }

            return (Tensor<T>)(object)outputTensor;
        }

        // Fast path for float: avoids allocating 4x 3D [rows, NumClasses, NumFeatures] tensors.
        if (input is Matrix<float> inputF && _means is Matrix<float> meansF && _variances is Matrix<float> variancesF)
        {
            double log2Pi = Math.Log(2.0 * Math.PI);
            var meansSpan = meansF.AsSpan();
            var variancesSpan = variancesF.AsSpan();
            var inputSpan = inputF.AsSpan();
            int inputStride = inputF.Columns;

            var invStdArr = new double[numClasses * numFeatures];
            var constTerms = new double[numClasses];
            for (int c = 0; c < numClasses; c++)
            {
                double constSum = 0.0;
                int offset = c * numFeatures;
                for (int f = 0; f < numFeatures; f++)
                {
                    double variance = variancesSpan[offset + f];
                    invStdArr[offset + f] = 1.0 / Math.Sqrt(variance);
                    constSum += log2Pi + Math.Log(variance);
                }

                constTerms[c] = -0.5 * constSum;
            }

            var outputTensor = new Tensor<float>(new[] { n, numClasses });
            var outputSpan = outputTensor.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int inRow = i * inputStride;
                int outRow = i * numClasses;
                for (int c = 0; c < numClasses; c++)
                {
                    int cOffset = c * numFeatures;
                    double sqSum = 0.0;
                    for (int f = 0; f < numFeatures; f++)
                    {
                        double z = (inputSpan[inRow + f] - meansSpan[cOffset + f]) * invStdArr[cOffset + f];
                        sqSum += z * z;
                    }

                    outputSpan[outRow + c] = (float)(constTerms[c] - 0.5 * sqSum);
                }
            }

            return (Tensor<T>)(object)outputTensor;
        }

        var engine = Engine;

        // log P(x|c) per feature: -0.5 * (log(2*pi) + log(variance) + (x-mean)^2/variance), summed over features
        var means = Tensor<T>.FromMatrix(_means).Reshape(1, numClasses, numFeatures);
        var variances = Tensor<T>.FromMatrix(_variances).Reshape(1, numClasses, numFeatures);
        var logNormalizer = engine.TensorAddScalar(engine.TensorLog(variances), _log2Pi);
        var standardDeviations = engine.TensorSqrt(variances);
        var features = Tensor<T>.FromMatrix(input);
        if (input.Columns != numFeatures)
        {
            features = features.Slice(1, 0, numFeatures);
        }

        T negHalf = NumOps.Negate(NumOps.FromDouble(0.5));
        int batch = Math.Max(1, (1 << 22) / Math.Max(1, numClasses * numFeatures));
        var blocks = new List<Tensor<T>>();
        for (int start = 0; start < n; start += batch)
        {
            int rows = Math.Min(batch, n - start);
            var block = features.Slice(0, start, start + rows).Reshape(rows, 1, numFeatures);
            var diff = engine.TensorSubtract(block, means);
            // ((x - mean) / sd)^2: dividing before squaring keeps (x - mean)^2 from overflowing Half
            var z = engine.TensorDivide(diff, standardDeviations);
            var terms = engine.TensorAdd(engine.TensorMultiply(z, z), logNormalizer);
            blocks.Add(engine.TensorMultiplyScalar(engine.ReduceSum(terms, new[] { 2 }, false), negHalf));
        }

        return blocks.Count == 1 ? blocks[0] : engine.TensorConcatenate(blocks.ToArray(), 0);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["MinVariance"] = Options.MinVariance;
        return metadata;
    }
}
