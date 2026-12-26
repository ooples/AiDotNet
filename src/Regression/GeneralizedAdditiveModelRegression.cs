using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements a Generalized Additive Model (GAM) for regression, which models the target as a sum of smooth functions
/// of individual features, allowing for flexible nonlinear relationships while maintaining interpretability.
/// </summary>
/// <remarks>
/// <para>
/// Generalized Additive Models extend linear regression by allowing nonlinear relationships between features and the target
/// variable, while maintaining additivity. Each feature is transformed using basis functions (typically splines), and
/// the model is expressed as a sum of these transformations. This approach balances flexibility and interpretability,
/// as the effect of each feature can be visualized independently.
/// </para>
/// <para>
/// Each effect is a sum of B-splines on equally spaced knots, and the squared differences of neighbouring coefficients are
/// penalized, which makes the curve smooth (P-splines, Eilers and Marx 1996). How smooth is either set or chosen by
/// generalized cross-validation. The target can be normal, a count, a positive amount or a probability. With the default
/// options the model is pyGAM's <c>LinearGAM</c>.
/// </para>
/// <para><b>For Beginners:</b> A Generalized Additive Model is like a more flexible version of linear regression.
/// 
/// Instead of assuming that each feature has a straight-line relationship with the target (like y = mx + b),
/// GAMs allow each feature to have its own curved relationship with the target. The model then adds up
/// all these individual curves to make a prediction.
/// 
/// Think of it this way:
/// - Linear regression: House price = a × Size + b × Age + c × Location + ...
/// - GAM: House price = f1(Size) + f2(Age) + f3(Location) + ...
///   Where f1, f2, f3 are curves rather than straight lines
/// 
/// The benefit is that you can:
/// - Capture more complex patterns in your data
/// - Still understand how each feature individually affects the prediction
/// - Visualize the shape of the relationship for each feature
/// 
/// GAMs are a good middle ground between simple linear models and complex "black box" models
/// like neural networks.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a GAM with smooth spline functions per feature
/// var options = new GeneralizedAdditiveModelOptions&lt;double&gt;();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with smooth nonlinear functions for each feature
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GeneralizedAdditiveModel&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample (sum of smooth feature functions)
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Interpretable)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Flexible smoothing with B-splines and penalties", "https://doi.org/10.1214/ss/1038425655", Year = 1996, Authors = "Paul H. C. Eilers, Brian D. Marx")]
[ResearchPaper("Generalized Additive Models", "https://doi.org/10.1214/ss/1177013604", Year = 1986, Authors = "Trevor Hastie, Robert Tibshirani")]
public partial class GeneralizedAdditiveModel<T> : RegressionBase<T>
{
    private readonly GeneralizedAdditiveModelOptions<T> _options;

    // The columns the model uses, or null for all, and the columns of the full data, or 0 when that is not known. Everything
    // else the fit stores has one block per used column, in this order.
    private int[]? _activeFeatures;
    private int _inputFeatures;

    // The range of each feature in training, over which its splines are laid out.
    [Buffer]
    private Vector<T> _lowest = new(0);

    [Buffer]
    private Vector<T> _highest = new(0);

    // What PredictMeanInterval needs: the splines' weighted means, and the covariance of the coefficients.
    [Buffer]
    private Vector<T> _basisMeans = new(0);

    [Buffer]
    private Matrix<T> _covariance = new(0, 0);

    // The standard deviation of each feature's effect over the training rows.
    [Buffer]
    private Vector<T> _effectSpreads = new(0);

    private T _interceptVariance;
    private T _intervalFreedom;
    private T _dispersion;
    private T _smoothing;
    private T _effectiveDegreesOfFreedom;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Gets the estimated dispersion: the residual variance for the normal distribution, 1 for the Poisson and binomial.
    /// </summary>
    public T Dispersion => _dispersion;

    /// <summary>Gets the smoothing the fit used: the one from the options, or the one training chose.</summary>
    public T Smoothing => _smoothing;

    /// <summary>
    /// Gets how many free coefficients the smoothed curves amount to, including the intercept. A straight line counts 1 and
    /// an unpenalized curve one less than its number of splines.
    /// </summary>
    public T EffectiveDegreesOfFreedom => _effectiveDegreesOfFreedom;

    /// <summary>
    /// Initializes a new instance of the <see cref="GeneralizedAdditiveModel{T}"/> class.
    /// </summary>
    /// <param name="options">The options, or null for the defaults.</param>
    /// <param name="regularization">
    /// An L2 penalty on the spline coefficients in addition to the smoothing, or null for none. Smoothness itself is set in
    /// the options.
    /// </param>
    public GeneralizedAdditiveModel(
        GeneralizedAdditiveModelOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new GeneralizedAdditiveModelOptions<T>(), regularization)
    {
        _options = options;
        _interceptVariance = NumOps.Zero;
        _intervalFreedom = NumOps.Zero;
        _dispersion = NumOps.One;
        _smoothing = NumOps.Zero;
        _effectiveDegreesOfFreedom = NumOps.Zero;
    }

    /// <summary>
    /// Gets whether initial parameters can be set before training. They can't: the splines are laid out over the training data.
    /// </summary>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <summary>Fits all curves together by penalized iteratively reweighted least squares.</summary>
    /// <remarks>
    /// The objective is half the weighted deviance plus, for every feature, half the smoothing times the sum of the squared
    /// differences of neighbouring spline coefficients. A weight of 2 counts a row twice.
    /// </remarks>
    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The targets, in the range of the configured distribution.</param>
    /// <param name="sampleWeights">One weight per row, or null for 1 each.</param>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        _options.Validate();
        int width = InputFeatureSelection.InputWidth(_activeFeatures, x.Columns, IsReleasedModel ? 0 : InputFeatures);
        x = InputFeatureSelection.Cut(x, _activeFeatures, width);
        var (l1, l2) = GetPenalty();
        if (l1 > 0.0)
        {
            throw new NotSupportedException(
                "GeneralizedAdditiveModel supports the L2 regularizer only: an L1 penalty would remove single splines and " +
                $"tear holes into the curves. Use {nameof(_options.Smoothing)} for simpler curves.");
        }

        if (_options.DecompositionMethod is not null)
        {
            throw new NotSupportedException(
                $"GeneralizedAdditiveModel cannot use {nameof(_options.DecompositionMethod)}: the smoothing changes the matrix " +
                "that would have to be factorized.");
        }

        var family = Family;
        var link = Link;
        var (lowest, highest) = Ranges(x, sampleWeights);
        double[] design = Design(x, lowest, highest);
        int columns = x.Columns * _options.NumSplines;
        var weights = sampleWeights?.AsTensor().Cast<double>().ToVector();
        var problem = GeneralizedLinearFit.Create(
            RegressionEngineOps2.FromRowMajor(new Vector<double>(design), x.Rows, columns), y.AsTensor().Cast<double>().ToVector(),
            _options.UseIntercept, 0.0, l2, weights, MatrixDecompositionType.Qr, family, GetType().Name);

        SmoothedFit? best = null;
        SmoothedFit? last = null;
        foreach (double smoothing in _options.Smoothing is { } given ? new[] { given } : _options.SmoothingCandidates)
        {
            BuildCancellation.ThrowIfRequested();
            last = FitSmoothed(problem, family, link, smoothing, l2, x.Columns, last?.Fit);
            // A fixed smoothing does not depend on the selection criterion, even for a saturated fit.
            if (_options.Smoothing.HasValue || (!double.IsNaN(last.Score) && !double.IsInfinity(last.Score)
                && (best is null || last.Score < best.Score)))
                best = last;
        }

        if (best is null)
            throw new InvalidOperationException("No smoothing candidate has a finite selection score. " +
                "Set Smoothing explicitly, reduce SelectionPenalty or supply more observations.");
        TrainingFeatureCount = x.Columns;
        _inputFeatures = width;
        _lowest = ToVector(lowest);
        _highest = ToVector(highest);
        Store(best, problem, family, design, x.Rows, x.Columns);
        ClearReleasedModel();
    }

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
        => IsReleasedModel ? PredictReleased(input) : GeneralizedLinearFit.Invert(base.Predict(Basis(input)), Link);

    /// <summary>
    /// Returns the curve of one feature: what each of its values adds to the prediction, before the link is undone. Over the
    /// training rows a curve averages to 0 when the model has an intercept.
    /// </summary>
    /// <param name="featureIndex">The feature's column.</param>
    /// <param name="values">The feature values to evaluate the curve at.</param>
    /// <returns>One effect per value.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Plot the values against the result to see how this one feature moves the prediction.
    /// </para>
    /// </remarks>
    public Vector<T> PartialEffect(int featureIndex, Vector<T> values)
    {
        RequireTrained();
        RequireFeature(featureIndex);
        if (!RegressionEngineOps2.AllFinite(values))
            throw new ArgumentException("Feature values must be finite.", nameof(values));
        int position = PositionOf(featureIndex);
        if (position < 0) return new Vector<T>(values.Length);
        int splines = _options.NumSplines;
        double low = NumOps.ToDouble(_lowest[position]);
        double high = NumOps.ToDouble(_highest[position]);
        double[] at = values.AsTensor().Cast<double>().ToArray();
        var rows = new double[at.Length * splines];
        for (int i = 0; i < at.Length; i++)
        {
            PenalizedSplineBasis.Evaluate(at[i], low, high, _options.Degree, rows, i * splines, splines);
        }

        return ToMatrix(rows, at.Length, splines).Multiply(Coefficients.GetSubVector(position * splines, splines));
    }

    /// <summary>
    /// Predicts the mean together with a confidence interval for it.
    /// </summary>
    /// <param name="input">The features, one row per sample.</param>
    /// <param name="confidenceLevel">The probability the interval is meant to have, between 0 and 1.</param>
    /// <returns>The lower and upper ends, one per row.</returns>
    /// <remarks>
    /// <para>
    /// The interval is the Bayesian one of Wahba (1983) and Wood (2017, Sec. 6.10), as R's mgcv gives it: it counts the
    /// uncertainty that comes from smoothing. It takes the smoothing as given, and it covers the mean, not single targets.
    /// </para>
    /// <para><b>For Beginners:</b> A wide interval means that the training data say little about this input. Single
    /// observations scatter more widely than the interval, because it is about their average.
    /// </para>
    /// </remarks>
    public (Vector<T> Lower, Vector<T> Upper) PredictMeanInterval(Matrix<T> input, double confidenceLevel = 0.95)
    {
        if (!(confidenceLevel > 0.0 && confidenceLevel < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(confidenceLevel), confidenceLevel, "The level must lie between 0 and 1.");
        }

        var basis = Basis(input);
        var predictor = base.Predict(basis);
        var centred = Engine.TensorSubtract(
            Tensor<T>.FromMatrix(basis),
            Engine.TensorBroadcastTo(new Tensor<T>(new[] { 1, basis.Columns }, _basisMeans), new[] { basis.Rows, basis.Columns }));
        var products = Engine.TensorMultiply(Tensor<T>.FromMatrix(centred.ToMatrix().Multiply(_covariance)), centred);
        var variance = RegressionEngineOps2.AddScalar(
            Engine.ReduceSum(products, new[] { 1 }, keepDims: false).ToVector(), _interceptVariance);

        double upperTail = 0.5 + confidenceLevel / 2.0;
        double freedom = NumOps.ToDouble(_intervalFreedom);
        double quantile = freedom > 0.0
            ? StatisticalSpecialFunctions.InverseStudentT(upperTail, freedom)
            : StatisticalSpecialFunctions.InverseNormal(upperTail);
        var margin = Engine.Multiply(
            Engine.Sqrt(RegressionEngineOps2.ClampMin(variance, NumOps.Zero)), NumOps.FromDouble(quantile));
        var first = GeneralizedLinearFit.Invert(Engine.Subtract(predictor, margin), Link);
        var second = GeneralizedLinearFit.Invert(Engine.Add(predictor, margin), Link);

        // The inverse link falls, so it swaps the ends.
        return _options.Link == AdditiveModelLink.Inverse ? (second, first) : (first, second);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        FeatureCount = FeatureCount,
        Complexity = Coefficients.Length,
        Description = $"Generalized additive model with {FeatureCount} smooth effects",
        AdditionalInfo = new Dictionary<string, object>
        {
            { "Coefficients", Coefficients },
            { "FeatureImportance", CalculateFeatureImportances() },
            { "NumSplines", _options.NumSplines },
            { "Degree", _options.Degree },
            { "Smoothing", NumOps.ToDouble(_smoothing) },
            { "EffectiveDegreesOfFreedom", NumOps.ToDouble(_effectiveDegreesOfFreedom) },
        },
    };

    /// <summary>
    /// The importance of a feature is the standard deviation of its effect over the training rows, so it doesn't depend on
    /// the feature's units.
    /// </summary>
    protected override Vector<T> CalculateFeatureImportances()
    {
        if (IsReleasedModel) return ReleasedImportances();
        if (_activeFeatures is not { } active || _effectSpreads.Length == 0) return _effectSpreads.Clone();
        int width = Math.Max(InputFeatures, active.Max() + 1);
        return new Vector<T>(InputFeatureSelection.Spread(_effectSpreads.ToArray(), active, width));
    }

    /// <inheritdoc/>
    public override int[] GetInputShape() => new[] { FeatureCount };

    /// <inheritdoc/>
    public override bool IsFeatureUsed(int featureIndex)
    {
        if (!IsReleasedModel && _lowest.Length == 0 && _activeFeatures is { } selected) return selected.Contains(featureIndex);
        RequireFeature(featureIndex);
        if (IsReleasedModel) return NumOps.GreaterThan(ReleasedImportances()[featureIndex], NumOps.Zero);
        int position = PositionOf(featureIndex);
        if (position < 0) return false;
        var block = Coefficients.GetSubVector(position * _options.NumSplines, _options.NumSplines);
        return NumOps.GreaterThan(RegressionEngineOps2.MaxAbs(block), NumOps.Zero);
    }

    /// <inheritdoc/>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        int[] active = IsReleasedModel
            ? Enumerable.Range(0, FeatureCount).ToArray()
            : InputFeatureSelection.Active(_activeFeatures, _lowest.Length);
        return active.Where(IsFeatureUsed).ToArray();
    }

    /// <summary>Makes the model use only the named features, in this fit and in later ones.</summary>
    /// <param name="featureIndices">The features to use, as columns of the full data.</param>
    /// <remarks>
    /// A trained model that already uses these features keeps their effects and drops the others. A feature it was not fitted
    /// on has no effect to keep, so naming one discards the fit and the model must be trained again. Data may have all
    /// columns, or only the selected ones in the order given here. The selection is saved and copied with the model.
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown when no feature is named, or one is named twice.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the data has no such column.</exception>
    public override void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        if (featureIndices is null) throw new ArgumentNullException(nameof(featureIndices));
        if (IsReleasedModel) RequireTrained();
        int[] selection = InputFeatureSelection.Validate(featureIndices, InputFeatures);
        if (InputFeatureSelection.IsCurrent(selection, _activeFeatures, InputFeatures)) return;
        if (_lowest.Length > 0) KeepOnly(selection.Select(PositionOf).ToArray());
        _activeFeatures = selection;
    }

    // Keeps the fitted blocks at these positions, or none when a feature has no block (-1).
    private void KeepOnly(int[] positions)
    {
        _inputFeatures = InputFeatures;
        if (positions.Contains(-1)) positions = Array.Empty<int>();
        int splines = _options.NumSplines;
        int[] columns = positions.SelectMany(position => Enumerable.Range(position * splines, splines)).ToArray();
        TrainingFeatureCount = positions.Length;
        Coefficients = Coefficients.GetElements(columns);
        _basisMeans = _basisMeans.GetElements(columns);
        _covariance = columns.Length == 0 ? new Matrix<T>(0, 0) : _covariance.GetRows(columns).GetColumns(columns);
        _lowest = _lowest.GetElements(positions);
        _highest = _highest.GetElements(positions);
        _effectSpreads = _effectSpreads.GetElements(positions);
    }

    // Where a column's block is in the fit, or -1.
    private int PositionOf(int feature)
        => _activeFeatures is { } active ? Array.IndexOf(active, feature) : feature < _lowest.Length ? feature : -1;

    /// <summary>The gradient of the prediction loss with respect to every coefficient and the intercept.</summary>
    /// <param name="input">The features.</param>
    /// <param name="target">The targets.</param>
    /// <param name="lossFunction">The prediction loss. The default is half the mean squared error.</param>
    /// <returns>The gradient in the order of the parameters.</returns>
    public override Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        var basis = Basis(input);
        var link = Link;
        var means = GeneralizedLinearFit.Invert(base.Predict(basis), link);
        double[] slopes = means.AsTensor().Cast<double>().ToArray().Select(mean => 1.0 / link.Derivative(mean)).ToArray();
        // The supplied loss differentiates its own reduction. Only the default needs a division here.
        var outer = lossFunction is null
            ? Engine.Divide(Engine.Subtract(means, target), NumOps.FromDouble(input.Rows))
            : lossFunction.ComputeGradient(means, target);
        var errors = Engine.Multiply(outer, ToVector(slopes));
        var gradient = basis.Transpose().Multiply(errors);
        return _options.UseIntercept ? RegressionEngineOps2.Append(gradient, Engine.Sum(errors)) : gradient;
    }

    // The base class's count is not saved with the model.
    private int FeatureCount => IsReleasedModel && _trainingKnots is { } knots ? knots.Count
        : _lowest.Length == 0 ? 0 : InputFeatures > 0 ? InputFeatures : _lowest.Length;

    // The columns of the full data, or 0 when not known. Files from before selections were saved have no count of their own.
    private int InputFeatures => _inputFeatures > 0 ? _inputFeatures : _activeFeatures is null ? _lowest.Length : 0;

    private GeneralizedLinearFamily Family => _options.Distribution switch
    {
        AdditiveModelDistribution.Normal => GeneralizedLinearFamily.Tweedie(0.0),
        AdditiveModelDistribution.Poisson => GeneralizedLinearFamily.Tweedie(1.0),
        AdditiveModelDistribution.Gamma => GeneralizedLinearFamily.Tweedie(2.0),
        AdditiveModelDistribution.InverseGaussian => GeneralizedLinearFamily.Tweedie(3.0),
        AdditiveModelDistribution.Binomial => GeneralizedLinearFamily.Binomial,
        _ => throw new NotSupportedException($"Unknown distribution {_options.Distribution}."),
    };

    private GeneralizedLinearLink Link => _options.Link switch
    {
        AdditiveModelLink.Automatic => _options.Distribution switch
        {
            AdditiveModelDistribution.Normal => GeneralizedLinearLink.Identity,
            AdditiveModelDistribution.Binomial => GeneralizedLinearLink.Logit,
            _ => GeneralizedLinearLink.Log,
        },
        AdditiveModelLink.Identity => GeneralizedLinearLink.Identity,
        AdditiveModelLink.Log => GeneralizedLinearLink.Log,
        AdditiveModelLink.Logit => GeneralizedLinearLink.Logit,
        AdditiveModelLink.Inverse => GeneralizedLinearLink.OfPower(-1.0),
        _ => throw new NotSupportedException($"Unknown link {_options.Link}."),
    };

    private sealed class SmoothedFit
    {
        public SmoothedFit(
            GeneralizedLinearFitResult fit, double smoothing, double freedom, double score,
            double[] means, double totalWeight, Matrix<double> inverse)
        {
            Fit = fit;
            Smoothing = smoothing;
            Freedom = freedom;
            Score = score;
            Means = means;
            TotalWeight = totalWeight;
            Inverse = inverse;
        }

        public GeneralizedLinearFitResult Fit { get; }

        public double Smoothing { get; }

        /// <summary>The effective degrees of freedom.</summary>
        public double Freedom { get; }

        /// <summary>The generalized cross-validation score, or its counterpart for a known dispersion. Lower is better.</summary>
        public double Score { get; }

        public double[] Means { get; }

        public double TotalWeight { get; }

        /// <summary>(X'WX + penalty)^-1 of the centred splines.</summary>
        public Matrix<double> Inverse { get; }
    }

    private SmoothedFit FitSmoothed(
        GeneralizedLinearFit problem, GeneralizedLinearFamily family, GeneralizedLinearLink link, double smoothing, double l2,
        int features, GeneralizedLinearFitResult? start)
    {
        int splines = _options.NumSplines;
        int columns = features * splines;
        var differences = PenalizedSplineBasis.Differences(splines, _options.PenaltyOrder);
        double root = Math.Sqrt(smoothing);
        var penalty = new double[features * differences.Length * columns];
        for (int f = 0; f < features; f++)
        {
            for (int r = 0; r < differences.Length; r++)
            {
                int offset = (f * differences.Length + r) * columns + f * splines;
                for (int k = 0; k < splines; k++) penalty[offset + k] = root * differences[r][k];
            }
        }

        problem.SetQuadraticPenalty(penalty);
        var fit = problem.Fit(family, link, _options.MaxIterations, _options.Tolerance, start);
        var (means, totalWeight, gram) = problem.Information(family, link, fit);
        var rows = RegressionEngineOps2.FromRowMajor(new Vector<double>(penalty), features * differences.Length, columns);
        var system = RegressionEngineOps2.AddDiagonal(gram.Add(rows.Transpose().Multiply(rows)), l2);

        // Each feature's splines sum to one. With an intercept their constant direction is absent
        // from the centred data. Without one, only differences between those constants are absent.
        // Pin just those directions, at the scale of the data rather than the smoothing penalty.
        double[] right = Tensor<double>.FromMatrix(gram).ToArray();
        double size = right.Where((_, i) => i % (columns + 1) == 0).Sum() / columns;
        if (!(size > 0.0)) size = 1.0;
        if (_options.UseIntercept || features > 1)
        {
            var pins = _options.UseIntercept ? new double[columns * columns]
                : Enumerable.Repeat(-size / columns, columns * columns).ToArray();
            for (int col = 0; col < columns; col++)
            {
                int startColumn = col / splines * splines;
                for (int k = 0; k < splines; k++) pins[col * columns + startColumn + k] += size / splines;
            }

            system = system.Add(RegressionEngineOps2.FromRowMajor(new Vector<double>(pins), columns, columns));
        }

        // An unpenalized basis may have more columns than rows. Invert only identifiable directions.
        var inverse = smoothing == 0.0 && l2 == 0.0
            ? new SvdDecomposition<double>(system, relativeTolerance: 1e-12).Invert()
            : new CholeskyDecomposition<double>(RegressionEngineOps2.AddDiagonal(system, 1e-10 * size)).Invert();
        double[] left = Tensor<double>.FromMatrix(inverse).ToArray();
        double freedom = _options.UseIntercept ? 1.0 : 0.0;
        for (int i = 0; i < left.Length; i++) freedom += left[i] * right[i];

        double count = problem.RowCount;
        double deviance = problem.Deviance(family, link, fit);
        double used = _options.SelectionPenalty * freedom;
        double score = family.HasKnownDispersion
            ? (deviance + 2.0 * used) / count
            : used < count ? count * deviance / ((count - used) * (count - used)) : double.PositiveInfinity;
        return new SmoothedFit(fit, smoothing, freedom, score, means, totalWeight, inverse);
    }

    /// <summary>Keeps a fit, with every curve moved so that it averages to 0 over the training rows.</summary>
    private void Store(SmoothedFit best, GeneralizedLinearFit problem, GeneralizedLinearFamily family, double[] design, int rows, int features)
    {
        int splines = _options.NumSplines;
        double[] coefficients = (double[])best.Fit.Coefficients.Clone();
        double intercept = best.Fit.Intercept;
        var spreads = new double[features];
        double total = problem.RowCount;
        for (int f = 0; f < features; f++)
        {
            double sum = 0.0;
            double squares = 0.0;
            for (int i = 0; i < rows; i++)
            {
                double weight = problem.Weights is null ? 1.0 : problem.Weights[i];
                double effect = 0.0;
                int offset = i * features * splines + f * splines;
                for (int k = 0; k < splines; k++) effect += design[offset + k] * coefficients[f * splines + k];
                sum += weight * effect;
                squares += weight * effect * effect;
            }

            double mean = sum / total;
            spreads[f] = Math.Sqrt(Math.Max(0.0, squares / total - mean * mean));
            if (!_options.UseIntercept) continue;

            // The splines add up to 1, so lowering all coefficients lowers the curve by the same amount everywhere.
            for (int k = 0; k < splines; k++) coefficients[f * splines + k] -= mean;
            intercept += mean;
        }

        SetLeastSquaresFit(new PenalizedLeastSquaresResult(coefficients, intercept, best.Fit.Iterations, best.Fit.Converged));
        double dispersion = family.HasKnownDispersion ? 1.0 : problem.PearsonDispersion(family, best.Fit, best.Freedom);
        _dispersion = NumOps.FromDouble(dispersion);
        _smoothing = NumOps.FromDouble(best.Smoothing);
        _effectiveDegreesOfFreedom = NumOps.FromDouble(best.Freedom);
        _effectSpreads = ToVector(spreads);
        _basisMeans = ToVector(best.Means);
        _covariance = ToMatrix(
            Tensor<double>.FromMatrix(best.Inverse).ToArray().Select(v => v * dispersion).ToArray(),
            features * splines, features * splines);
        _interceptVariance = NumOps.FromDouble(_options.UseIntercept ? dispersion / best.TotalWeight : 0.0);
        _intervalFreedom = NumOps.FromDouble(family.HasKnownDispersion ? 0.0 : Math.Max(0.0, total - best.Freedom));
    }

    /// <summary>The smallest and largest value of every feature over the rows that count.</summary>
    private (double[] Lowest, double[] Highest) Ranges(Matrix<T> x, Vector<T>? sampleWeights)
    {
        double[] values = Tensor<T>.FromMatrix(x).Cast<double>().ToArray();
        double[]? weights = sampleWeights?.AsTensor().Cast<double>().ToArray();
        var lowest = Enumerable.Repeat(double.PositiveInfinity, x.Columns).ToArray();
        var highest = Enumerable.Repeat(double.NegativeInfinity, x.Columns).ToArray();
        for (int i = 0; i < x.Rows; i++)
        {
            if (weights is not null && weights[i] == 0.0) continue;
            for (int j = 0; j < x.Columns; j++)
            {
                lowest[j] = Math.Min(lowest[j], values[i * x.Columns + j]);
                highest[j] = Math.Max(highest[j], values[i * x.Columns + j]);
            }
        }

        return (lowest, highest);
    }

    /// <summary>The values of all splines of all features, row by row.</summary>
    private double[] Design(Matrix<T> x, double[] lowest, double[] highest)
        => Design(x, lowest, highest, _options.NumSplines);

    private double[] Design(Matrix<T> x, double[] lowest, double[] highest, int splines)
    {
        if (highest.Length != lowest.Length)
            throw new InvalidDataException("The saved GAM has a different number of lower and upper range ends.");
        double[] values = Tensor<T>.FromMatrix(x).Cast<double>().ToArray();
        if (values.Any(value => double.IsNaN(value) || double.IsInfinity(value)))
            throw new ArgumentException("Feature values must be finite.", nameof(x));
        int features = x.Columns;
        var design = new double[x.Rows * features * splines];
        for (int i = 0; i < x.Rows; i++)
        {
            for (int f = 0; f < features; f++)
            {
                PenalizedSplineBasis.Evaluate(
                    values[i * features + f], lowest[f], highest[f], _options.Degree, design, (i * features + f) * splines, splines);
            }
        }

        return design;
    }

    private Matrix<T> Basis(Matrix<T> input)
    {
        RequireTrained();
        input = InputFeatureSelection.Cut(input, _activeFeatures, InputFeatures);
        RequireColumns(input, _lowest.Length);
        double[] design = Design(input, _lowest.AsTensor().Cast<double>().ToArray(), _highest.AsTensor().Cast<double>().ToArray());
        return ToMatrix(design, input.Rows, input.Columns * _options.NumSplines);
    }

    private static void RequireColumns(Matrix<T> input, int expected)
    {
        if (input.Columns != expected)
        {
            throw new ArgumentException(
                $"The model was trained on {expected} features, but the input has {input.Columns}.", nameof(input));
        }
    }

    private void RequireTrained()
    {
        if (IsReleasedModel)
        {
            throw new InvalidOperationException(
                "The model was saved by an earlier version, which kept only what its predictions need. Train it again.");
        }

        if (_lowest.Length == 0) throw new InvalidOperationException("GeneralizedAdditiveModel must be trained before it is used.");
    }

    private void RequireFeature(int featureIndex)
    {
        // With a selection of data that was already cut, the number of columns is not known.
        bool unknownWidth = !IsReleasedModel && _lowest.Length > 0 && InputFeatures == 0;
        if (featureIndex < 0 || (!unknownWidth && featureIndex >= FeatureCount))
        {
            throw new ArgumentOutOfRangeException(
                nameof(featureIndex), featureIndex, $"The model has {FeatureCount} features.");
        }
    }

    private Vector<T> ToVector(double[] values) => new(values.Select(NumOps.FromDouble).ToArray());

    private Matrix<T> ToMatrix(double[] rowMajor, int rows, int columns)
        => RegressionEngineOps2.FromRowMajor(ToVector(rowMajor), rows, columns);
}
