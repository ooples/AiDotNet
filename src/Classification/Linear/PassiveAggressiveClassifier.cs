using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Linear;

/// <summary>
/// Passive-Aggressive classifier for online learning.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Passive-Aggressive algorithm is an online learning algorithm that:
/// - Is "passive" when the prediction is correct (no update)
/// - Is "aggressive" when wrong (makes the minimal update to correct the mistake)
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Unlike regular gradient descent, Passive-Aggressive:
/// 1. Only updates when it makes a mistake
/// 2. When it updates, it does the minimum needed to fix the mistake
///
/// It's great for:
/// - Online learning (data arrives one sample at a time)
/// - Streaming data
/// - When you want a balance between learning and stability
///
/// The regularization parameter C controls the aggressiveness:
/// - Higher C: More aggressive updates (may overfit to noise)
/// - Lower C: More passive (may underfit)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create passive-aggressive classifier for online learning
/// var options = new PassiveAggressiveOptions&lt;double&gt;();
///
/// // Prepare training data
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train with minimal weight updates on correct predictions
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new PassiveAggressiveClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class for new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.1, 1.0 } });
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Online Passive-Aggressive Algorithms", "https://jmlr.org/papers/v7/crammer06a.html", Year = 2006, Authors = "Koby Crammer, Ofer Dekel, Joseph Keshet, Shai Shalev-Shwartz, Yoram Singer")]
public class PassiveAggressiveClassifier<T> : LinearClassifierBase<T>
{
    /// <summary>
    /// Gets the PA classifier specific options.
    /// </summary>
    protected new PassiveAggressiveOptions<T> Options => (PassiveAggressiveOptions<T>)base.Options;

    /// <summary>
    /// Initializes a new instance of the PassiveAggressiveClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for the classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public PassiveAggressiveClassifier(PassiveAggressiveOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new PassiveAggressiveOptions<T>(), regularization)
    {
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>

    /// <summary>
    /// Trains the Passive-Aggressive classifier on the provided data.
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

        // More than two classes: one machine per class against the rest. Two: the last class against the first.
        if (NumClasses > 2)
        {
            FitOneVsRest(y, signed => FitBinary(x, signed.ToArray()));
            return;
        }

        FitBinary(x, SignedBinaryTargets(y).ToArray());
    }

    // Fits one machine on +1/-1 targets, leaving it in Weights and Intercept.
    [AiDotNet.Attributes.ScalarKernel("Zero-allocation in-place PA loop for generic T; double dispatches to SIMD FitBinaryDouble.")]
    private void FitBinary(Matrix<T> x, T[] yBinary)
    {
        InitializeWeights();

        if (Weights is null)
        {
            throw new InvalidOperationException("Failed to initialize weights.");
        }

        // scikit-learn's stopping rule (PassiveAggressiveClassifier, tol and n_iter_no_change = 5): an epoch whose
        // summed loss is not below the best epoch's by more than Tolerance * n counts as no improvement, and five in a
        // row end the fit. Stopping only after an epoch without a single update never happens on overlapping classes,
        // so every fit used to run to MaxIterations.
        BeginPenalizedFit();
        int rows = x.Rows;
        int xCols = x.Columns;
        int features = NumFeatures;
        var indices = new int[rows];

        if (x is Matrix<double> xd && Weights is Vector<double> wd && yBinary is double[] yd)
        {
            FitBinaryDouble(xd, wd, yd, indices, xCols, features);
            return;
        }

        T c = NumOps.FromDouble(Options.C);
        ReadOnlySpan<T> xSpan = x.AsSpan();
        Span<T> wSpan = Weights.AsWritableSpan();

        for (int epoch = 0; epoch < Options.MaxIterations; epoch++)
        {
            ShuffleIndicesInPlace(indices);
            bool anyUpdate = false;
            double epochLoss = 0.0;

            for (int idx = 0; idx < rows; idx++)
            {
                int i = indices[idx];
                ReadOnlySpan<T> row = xSpan.Slice(i * xCols, features);
                T target = yBinary[i];

                // Hinge loss: max(0, 1 - margin)
                T pred = NumOps.Add(Intercept, DotSpan(wSpan, row));
                T margin = NumOps.Multiply(target, pred);
                T loss = NumOps.Subtract(NumOps.One, margin);
                if (NumOps.Compare(loss, NumOps.Zero) <= 0)
                {
                    continue;
                }

                // Include bias in norm if fitting intercept
                T squaredNorm = DotSpan(row, row);
                if (Options.FitIntercept)
                {
                    squaredNorm = NumOps.Add(squaredNorm, NumOps.One);
                }

                T tau = ComputeTau(loss, squaredNorm, c);
                T scale = NumOps.Multiply(tau, target);
                AddScaledInPlace(wSpan, row, scale);
                if (Options.FitIntercept)
                {
                    Intercept = NumOps.Add(Intercept, scale);
                }

                double lossVal = NumOps.ToDouble(loss);
                if (lossVal > 0.0)
                {
                    anyUpdate = true;
                    epochLoss += lossVal;
                }
            }

            // No update: the weights can no longer change
            if (!anyUpdate)
            {
                break;
            }

            if (StopsAfter(epochLoss, rows))
            {
                break;
            }
        }
    }

    private void FitBinaryDouble(
        Matrix<double> xd, Vector<double> wd, double[] yd, int[] indices, int xCols, int features)
    {
        int rows = xd.Rows;
        double c = Options.C;
        PassiveAggressiveType paType = Options.PAType;
        bool fitIntercept = Options.FitIntercept;
        double intercept = NumOps.ToDouble(Intercept);
        double pa2Term = 1.0 / (2.0 * c);

        ReadOnlySpan<double> xSpan = xd.AsSpan();
        Span<double> wSpan = wd.AsWritableSpan();

        // Precompute ||x_i||^2 (+ 1 if fitting intercept) once across all epochs
        var rowNormSq = new double[rows];
        double biasNorm = fitIntercept ? 1.0 : 0.0;
        for (int i = 0; i < rows; i++)
        {
            ReadOnlySpan<double> row = xSpan.Slice(i * xCols, features);
            double normSq = DotDouble(row, row) + biasNorm;
            rowNormSq[i] = normSq < 1e-12 ? 1e-12 : normSq;
        }

        for (int epoch = 0; epoch < Options.MaxIterations; epoch++)
        {
            ShuffleIndicesInPlace(indices);
            bool anyUpdate = false;
            double epochLoss = 0.0;

            for (int idx = 0; idx < rows; idx++)
            {
                int i = indices[idx];
                ReadOnlySpan<double> row = xSpan.Slice(i * xCols, features);
                double target = yd[i];
                double pred = intercept + DotDouble(wSpan, row);
                double loss = 1.0 - target * pred;
                if (loss <= 0.0)
                {
                    continue;
                }

                double squaredNorm = rowNormSq[i];
                double tau = paType switch
                {
                    PassiveAggressiveType.PA_I => Math.Min(c, loss / squaredNorm),
                    PassiveAggressiveType.PA_II => loss / (squaredNorm + pa2Term),
                    _ => loss / squaredNorm
                };

                double scale = tau * target;
                AddScaledDouble(wSpan, row, scale);
                if (fitIntercept)
                {
                    intercept += scale;
                }

                anyUpdate = true;
                epochLoss += loss;
            }

            if (!anyUpdate)
            {
                break;
            }

            if (StopsAfter(epochLoss, rows))
            {
                break;
            }
        }

        Intercept = NumOps.FromDouble(intercept);
    }

    /// <summary>
    /// Consecutive epochs without enough improvement of the summed loss that end the fit (scikit-learn's
    /// <c>n_iter_no_change</c> default).
    /// </summary>
    /// <summary>
    /// Computes the update step tau based on the PA variant.
    /// </summary>
    private T ComputeTau(T loss, T squaredNorm, T c)
    {
        // Avoid division by zero
        if (NumOps.Compare(squaredNorm, Tolerance(1e-12)) < 0)
        {
            squaredNorm = Tolerance(1e-12);
        }

        T tau;

        switch (Options.PAType)
        {
            case PassiveAggressiveType.PA:
                // Original PA: tau = loss / ||x||^2
                tau = NumOps.Divide(loss, squaredNorm);
                break;

            case PassiveAggressiveType.PA_I:
                // PA-I: tau = min(C, loss / ||x||^2)
                T tauI = NumOps.Divide(loss, squaredNorm);
                tau = NumOps.Compare(tauI, c) < 0 ? tauI : c;
                break;

            case PassiveAggressiveType.PA_II:
                // PA-II: tau = loss / (||x||^2 + 1/(2C))
                T denominator = NumOps.Add(squaredNorm, NumOps.Divide(NumOps.One, NumOps.Multiply(NumOps.FromDouble(2.0), c)));
                tau = NumOps.Divide(loss, denominator);
                break;

            default:
                tau = NumOps.Divide(loss, squaredNorm);
                break;
        }

        return tau;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["C"] = Options.C;
        metadata.AdditionalInfo["PAType"] = Options.PAType.ToString();
        return metadata;
    }

    /// <summary>
    /// One passive-aggressive update on a single sample; returns the sample's hinge loss before the update (the loss
    /// scikit-learn sums for its stopping rule for every PA variant), zero when the weights did not change.
    /// </summary>
    private double PassiveAggressiveStep(Vector<T> sample, T target, T c)
    {
        // Include bias in norm if fitting intercept
        T squaredNorm = Engine.DotProduct(sample, sample);
        if (Options.FitIntercept)
        {
            squaredNorm = NumOps.Add(squaredNorm, NumOps.One);
        }

        // Hinge loss: max(0, 1 - margin)
        T margin = NumOps.Multiply(target, DecisionFunction(sample));
        T loss = NumOps.Subtract(NumOps.One, margin);
        if (NumOps.Compare(loss, NumOps.Zero) <= 0)
        {
            // Correct classification with sufficient margin
            return 0.0;
        }

        // Compute update step (depends on PA variant)
        T tau = ComputeTau(loss, squaredNorm, c);
        T scale = NumOps.Multiply(tau, target);
        AddScaledSample(sample, scale);
        if (Options.FitIntercept)
        {
            Intercept = NumOps.Add(Intercept, scale);
        }

        return NumOps.ToDouble(loss);
    }
}

/// <summary>
/// Configuration options for Passive-Aggressive classifier.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
public class PassiveAggressiveOptions<T> : LinearClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the regularization parameter C.
    /// </summary>
    /// <value>
    /// Maximum step size for regularized updates. Default is 1.0.
    /// </value>
    public double C { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the Passive-Aggressive variant type.
    /// </summary>
    /// <value>
    /// The PA variant. Default is PA-I.
    /// </value>
    public PassiveAggressiveType PAType { get; set; } = PassiveAggressiveType.PA_I;
}

/// <summary>
/// Passive-Aggressive algorithm variants.
/// </summary>
public enum PassiveAggressiveType
{
    /// <summary>
    /// Original PA algorithm - no regularization.
    /// </summary>
    PA,

    /// <summary>
    /// PA-I: Limits step size by C.
    /// </summary>
    PA_I,

    /// <summary>
    /// PA-II: Soft margin with C as regularization.
    /// </summary>
    PA_II
}
