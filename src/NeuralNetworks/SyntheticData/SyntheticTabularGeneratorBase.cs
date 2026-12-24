using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// Shared base of the generators for tables that fit a distribution or resample rows instead of training a network: it
/// takes the caller's table apart before the fit and puts the generated rows together again.
/// </summary>
/// <remarks>
/// <para>
/// A generator implements <see cref="FitInternal"/> and <see cref="GenerateInternal"/>. Both work on category numbers (0, 1,
/// 2, ...), whatever values the caller's categories have.
/// </para>
/// <para>
/// <b>For Beginners:</b> A generator studies a whole table and then writes new rows that look like it. Give it the table with
/// <see cref="Fit"/>, or let the model builder do it:
/// <c>new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Matrix&lt;double&gt;&gt;().ConfigureModel(generator).Build(table)</c>.
/// The builder gives the generator every row; it holds none back for validation or testing.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
public abstract partial class SyntheticTabularGeneratorBase<T> : ModelBase<T, Matrix<T>, Matrix<T>>, ISyntheticTabularGenerator<T>,
    IConfigurableModel<T>, IFitsTable<T>
{
    /// <summary>
    /// Random number generator for stochastic operations.
    /// </summary>
    protected Random Random;

    /// <summary>
    /// The stored column metadata after fitting.
    /// </summary>
    private List<ColumnMetadata> _columns = new();

    /// <summary>
    /// The columns the generator was fitted on, with the types it used: those of the caller, or the detected ones when the
    /// caller gave none. Empty before a fit.
    /// </summary>
    public IReadOnlyList<ColumnMetadata> Columns => _columns.AsReadOnly();

    /// <inheritdoc />
    public bool IsFitted { get; protected set; }

    /// <summary>
    /// Initializes a new instance of the base class.
    /// </summary>
    /// <param name="seed">Optional random seed for reproducibility. If null, uses cryptographically secure random.</param>
    protected SyntheticTabularGeneratorBase(int? seed = null)
    {
        Random = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <summary>The generator's own options.</summary>
    protected abstract SyntheticDataGeneratorOptions<T> GeneratorOptions { get; }

    /// <summary>
    /// Number of epochs used when a caller does not supply one.
    /// </summary>
    /// <remarks>
    /// The four generators on this base (AIM, BayesianNetworkSynth, CopulaSynth, SMOTENC) are not
    /// iterative learners -- they fit a distribution or resample in a single pass and ignore the
    /// epoch count entirely -- so 1 is the honest default rather than an invented training budget.
    /// A subclass that does train by epochs overrides this with its published value.
    /// </remarks>
    protected virtual int DefaultEpochs => 1;

    /// <inheritdoc />
    public virtual ModelOptions GetOptions() => GeneratorOptions;

    /// <inheritdoc />
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null)
        => FitCore(data, columns, epochs, CancellationToken.None);

    /// <inheritdoc />
    public Task FitAsync(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null, CancellationToken ct = default)
        => Task.Run(() => FitCore(data, columns, epochs, ct), ct);

    void IFitsTable<T>.FitTable(Matrix<T> table, CancellationToken cancellationToken)
        => FitCore(table, GeneratorOptions.Columns ?? GeneratorTable<T>.DetectColumns(table), null, cancellationToken);

    bool IFitsTable<T>.ReadsStreams => false;

    void IFitsTable<T>.FitStream(StreamedTable<T> table, CancellationToken cancellationToken)
        => throw new NotSupportedException($"{GetType().Name.Split('`')[0]} needs the whole table in memory.");

    /// <inheritdoc />
    public Matrix<T> Generate(int numSamples, Vector<T>? conditionColumn = null, Vector<T>? conditionValue = null)
    {
        if (!IsFitted)
            throw new InvalidOperationException("The generator is not fitted. It must be fitted to a table before it can generate rows.");
        if (numSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(numSamples), "Number of samples must be positive.");
        // None of these methods has conditions.
        GeneratorTable<T>.CheckConditions(numSamples, conditionColumn, conditionValue, _columns, supported: false,
            GetType().Name.Split('`')[0]);
        return GeneratorTable<T>.Decode(SyntheticTensorOps<T>.RoundAndClipDiscreteColumns(
            GenerateInternal(numSamples, conditionColumn, conditionValue), _columns), _columns);
    }

    /// <summary>
    /// Subclass-specific training implementation.
    /// </summary>
    /// <param name="data">The table, with category numbers in the categorical columns.</param>
    /// <param name="columns">Prepared column metadata with computed statistics.</param>
    /// <param name="epochs">Number of training epochs.</param>
    protected abstract void FitInternal(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int epochs);

    /// <summary>
    /// Subclass-specific generation implementation.
    /// </summary>
    /// <param name="numSamples">Number of rows to generate.</param>
    /// <param name="conditionColumn">Always null: none of these methods has conditions.</param>
    /// <param name="conditionValue">Always null: none of these methods has conditions.</param>
    /// <returns>New rows, with category numbers in the categorical columns.</returns>
    protected abstract Matrix<T> GenerateInternal(int numSamples, Vector<T>? conditionColumn, Vector<T>? conditionValue);

    /// <summary>Whether a fitted generator can be written to a file.</summary>
    private protected virtual bool CanBeSaved => true;

    private void FitCore(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int epochCount = epochs ?? DefaultEpochs;
        GeneratorTable<T>.Validate(data, columns, epochCount, minimumEpochs: 1);
        var prepared = GeneratorTable<T>.Prepare(data, columns);
        var table = GeneratorTable<T>.Encode(data, prepared, allowMissing: false);

        IsFitted = false;
        _columns = prepared;
        try
        {
            FitInternal(table, _columns, epochCount);
            IsFitted = true;
        }
        finally
        {
            if (!IsFitted) _columns = new List<ColumnMetadata>();
        }
    }

    #region Model members

    /// <inheritdoc />
    /// <remarks>Used by nothing here: these generators are fitted in one pass, without a loss.</remarks>
    public override ILossFunction<T> DefaultLossFunction => new MeanSquaredErrorLoss<T>();

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">Always: a generator writes new rows, it doesn't change given ones.</exception>
    public override Matrix<T> Predict(Matrix<T> input)
        => throw new NotSupportedException(
            $"{GetType().Name.Split('`')[0]} writes new rows and has nothing to predict for given ones. Call Generate(numSamples), "
            + "or GenerateSamples(numSamples) on a built model.");

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">Always: a generator learns from a whole table.</exception>
    public override void Train(Matrix<T> input, Matrix<T> expectedOutput)
        => throw new NotSupportedException(
            $"{GetType().Name.Split('`')[0]} learns from a whole table, not from an input and a target. Call Fit(table, columns), "
            + "or give the table to AiModelBuilder: ConfigureModel(generator).Build(table). A target is just another column of "
            + "the table.");

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        Name = GetType().Name.Split('`')[0],
        FeatureCount = _columns.Count,
        AdditionalInfo = new Dictionary<string, object> { ["Columns"] = _columns.Count, ["IsFitted"] = IsFitted },
    };

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">This generator can't be saved to a file.</exception>
    public override byte[] Serialize()
    {
        // A copy in memory goes the same way as a file, with its training rows included.
        if (!CanBeSaved && !SavedTrainingRows.Included)
            throw new NotSupportedException(
                $"{GetType().Name.Split('`')[0]} can't be saved to a file. Fit it where its rows are needed, or save the rows it "
                + "generates.");
        return base.Serialize();
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Matrix<T>> WithParameters(Vector<T> parameters) => CopyWithParameters(parameters);

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">Always: a generator predicts no target.</exception>
    public override Dictionary<string, T> GetFeatureImportance()
        => throw new NotSupportedException(
            $"{GetType().Name.Split('`')[0]} predicts no target, so no column is more important than another for it. For feature "
            + "importances, train a prediction model on the real or the generated rows.");

    #endregion

    #region Gradient Safety Utilities

    /// <summary>
    /// The L2 norm of <paramref name="x"/>, computed as m * sqrt(sum((x / m)^2)) with m = max |x| (as LAPACK's
    /// nrm2 scales), so squares that would overflow T (e.g. a float entry of 1e20) do not make the norm infinite or
    /// zero. A NaN entry gives a NaN norm and an infinite entry an infinite one.
    /// </summary>
    internal static T ScaledL2Norm(Tensor<T> x)
    {
        if (x.Length == 0) return NumOps.Zero;

        var engine = AiDotNetEngine.Current;
        T scale = engine.TensorMaxValue(engine.TensorAbs(x));
        if (!NumOps.GreaterThan(scale, NumOps.Zero) || NumOps.IsInfinity(scale))
        {
            // All zeros (norm 0), a NaN maximum or an infinite entry: the plain sum already gives the answer.
            return NumOps.Sqrt(TensorReductionHelper.SumOfSquares(engine, x));
        }

        // Each scaled square is at most 1, but their sum is up to x.Length, past Half's 65504 for a large gradient:
        // take it in double, which also rescales it when it overflows T.
        double scaledSumOfSquares = TensorReductionHelper.SumOfSquaresAsDouble(engine, engine.TensorDivideScalar(x, scale));
        return NumOps.FromDouble(NumOps.ToDouble(scale) * Math.Sqrt(scaledSumOfSquares));
    }

    /// <summary>
    /// Clips a gradient tensor to a maximum L2 norm, preventing exploding gradients.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> During training, gradients can sometimes become very large (explode),
    /// causing the model to diverge. Gradient clipping rescales the gradient if its magnitude
    /// exceeds a threshold, keeping training stable.
    /// </para>
    /// </remarks>
    /// <param name="grad">The gradient tensor to clip.</param>
    /// <param name="maxNorm">The maximum allowed L2 norm. Typical values: 1.0 to 10.0.</param>
    /// <returns>The clipped gradient tensor.</returns>
    protected static Tensor<T> ClipGradientNorm(Tensor<T> grad, double maxNorm)
    {
        if (maxNorm <= 0) return grad;

        var engine = AiDotNetEngine.Current;
        T norm = ScaledL2Norm(grad);
        T max = NumOps.FromDouble(maxNorm);
        if (NumOps.LessThanOrEquals(norm, max)) return grad;

        // A NaN norm falls through, as before, and yields a NaN-scaled copy.
        return engine.TensorMultiplyScalar(grad, NumOps.Divide(max, norm));
    }

    /// <summary>
    /// Checks whether a tensor contains any NaN or Infinity values.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> NaN (Not a Number) values can appear during training when computations
    /// go wrong (e.g., dividing by zero, taking log of negative numbers). Once a NaN appears,
    /// it propagates through all subsequent computations, ruining the model. Detecting NaN early
    /// allows corrective action.
    /// </para>
    /// </remarks>
    /// <param name="tensor">The tensor to check.</param>
    /// <returns>True if the tensor contains NaN or Infinity; false otherwise.</returns>
    protected static bool HasNaN(Tensor<T> tensor)
    {
        if (tensor.Length == 0) return false;

        var engine = AiDotNetEngine.Current;
        var nonFinite = engine.TensorWhere(engine.TensorIsFinite(tensor),
            new Tensor<T>(tensor._shape), Tensor<T>.CreateDefault(tensor._shape, NumOps.One));
        return NumOps.GreaterThan(engine.TensorSum(nonFinite), NumOps.Zero);
    }

    /// <summary>
    /// Replaces NaN and Infinity values in a tensor with zero, in-place.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When NaN values are detected in gradients, replacing them with zero
    /// effectively skips that gradient update. This is safer than letting NaN propagate through
    /// the entire model and corrupt all parameters.
    /// </para>
    /// </remarks>
    /// <param name="tensor">The tensor to sanitize in-place.</param>
    protected static void SanitizeTensor(Tensor<T> tensor)
    {
        AiDotNet.Helpers.NanToNumHelper.ApplyInPlace(AiDotNetEngine.Current, tensor, 0.0, 0.0, 0.0);
    }

    /// <summary>
    /// Applies NaN sanitization and gradient norm clipping in a single operation.
    /// This is the recommended method to call on all gradients before using them for backward passes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This combines two safety checks into one convenient call:
    /// 1. Replace any NaN/Infinity values with zero
    /// 2. If the gradient is too large, scale it down to a safe magnitude
    ///
    /// Call this on every gradient tensor before passing it to a backward pass for maximum training stability.
    /// </para>
    /// </remarks>
    /// <param name="grad">The gradient tensor to sanitize and clip.</param>
    /// <param name="maxNorm">The maximum allowed L2 norm. Default is 1.0.</param>
    /// <returns>A safe, clipped gradient tensor.</returns>
    protected static Tensor<T> SafeGradient(Tensor<T> grad, double maxNorm = 1.0)
    {
        SanitizeTensor(grad);
        return ClipGradientNorm(grad, maxNorm);
    }

    /// <summary>
    /// Checks a vector for NaN/Infinity values, returning true if any are found.
    /// </summary>
    /// <param name="vector">The vector to check.</param>
    /// <returns>True if NaN or Infinity is found.</returns>
    protected static bool HasNaN(Vector<T> vector)
    {
        return HasNaN(vector.AsTensor());
    }

    /// <summary>
    /// Replaces NaN and Infinity values in a vector with zero, in-place.
    /// </summary>
    /// <param name="vector">The vector to sanitize.</param>
    protected static void SanitizeTensor(Vector<T> vector)
    {
        // AsTensor shares the vector's memory, so the in-place op writes through.
        SanitizeTensor(vector.AsTensor());
    }

    /// <summary>
    /// Clips a gradient vector to a maximum L2 norm, preventing exploding gradients.
    /// </summary>
    /// <param name="grad">The gradient vector to clip.</param>
    /// <param name="maxNorm">The maximum allowed L2 norm.</param>
    /// <returns>The clipped gradient vector.</returns>
    protected static Vector<T> ClipGradientNorm(Vector<T> grad, double maxNorm)
    {
        if (maxNorm <= 0) return grad;

        var engine = AiDotNetEngine.Current;
        var gradTensor = grad.AsTensor();
        T norm = ScaledL2Norm(gradTensor);
        T max = NumOps.FromDouble(maxNorm);
        if (NumOps.LessThanOrEquals(norm, max)) return grad;

        return engine.TensorMultiplyScalar(gradTensor, NumOps.Divide(max, norm)).ToVector();
    }

    /// <summary>
    /// Applies NaN sanitization and gradient norm clipping to a vector in a single operation.
    /// This is the recommended method to call on all gradient vectors before using them for backward passes.
    /// </summary>
    /// <param name="grad">The gradient vector to sanitize and clip.</param>
    /// <param name="maxNorm">The maximum allowed L2 norm. Default is 1.0.</param>
    /// <returns>A safe, clipped gradient vector.</returns>
    protected static Vector<T> SafeGradient(Vector<T> grad, double maxNorm = 1.0)
    {
        SanitizeTensor(grad);
        return ClipGradientNorm(grad, maxNorm);
    }

    /// <summary>
    /// Checks whether a loss value is valid (not NaN or Infinity).
    /// Returns true if the loss is finite, false otherwise.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> During training, the loss value should always be a finite number.
    /// If it becomes NaN (Not a Number) or Infinity, something has gone wrong — typically
    /// due to numerical instability like dividing by zero or taking log of a negative number.
    /// Use this method to detect divergence early and skip or reset problematic training steps.
    /// </para>
    /// </remarks>
    /// <param name="loss">The loss value to check.</param>
    /// <returns>True if the loss is a valid finite number; false if NaN or Infinity.</returns>
    protected static bool IsFiniteLoss(double loss)
    {
        return !double.IsNaN(loss) && !double.IsInfinity(loss);
    }

    #endregion

    /// <summary>
    /// Samples a standard normal random value as type T.
    /// </summary>
    /// <returns>A random value drawn from N(0, 1).</returns>
    protected T SampleStandardNormal()
    {
        // Box-Muller transform
        double u1 = 1.0 - Random.NextDouble(); // Avoid log(0)
        double u2 = Random.NextDouble();
        double z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        return NumOps.FromDouble(z);
    }

    /// <summary>
    /// Fills a vector with standard normal random values.
    /// </summary>
    /// <param name="vector">The vector to fill.</param>
    protected void FillStandardNormal(Vector<T> vector)
    {
        // Drawn in element order from the generator stream, straight into the vector's storage.
        SeededNoiseTensors.WriteStandardNormal(vector.AsWritableSpan(), Random);
    }

    /// <summary>
    /// Creates a vector filled with standard normal random values.
    /// </summary>
    /// <param name="length">The vector length.</param>
    /// <returns>A new vector of standard normal random values.</returns>
    protected Vector<T> CreateStandardNormalVector(int length)
    {
        var v = new Vector<T>(length);
        FillStandardNormal(v);
        return v;
    }

}
