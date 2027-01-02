using AiDotNet.Attributes;
using AiDotNet.Distributions;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Scoring;

namespace AiDotNet.Regression;

/// <summary>
/// NGBoost (Natural Gradient Boosting) for probabilistic regression.
/// </summary>
/// <remarks>
/// <para>
/// NGBoost is an algorithm for probabilistic prediction that uses natural gradients
/// to efficiently and directly optimize a proper scoring rule. Instead of predicting
/// a single value, NGBoost predicts a full probability distribution.
/// </para>
/// <para>
/// <b>For Beginners:</b> Traditional regression gives you a point prediction like
/// "the house price is $300,000." But NGBoost tells you "the house price follows a
/// normal distribution with mean $300,000 and standard deviation $50,000."
///
/// This uncertainty information is valuable because it tells you how confident the
/// model is. A prediction with small uncertainty means the model is confident.
/// A prediction with large uncertainty means you should be more cautious.
///
/// Key benefits:
/// - Quantifies prediction uncertainty
/// - Can use different distributions for different types of data
/// - Uses natural gradients for stable, efficient learning
/// </para>
/// <para>
/// Reference: Duan, T., et al. "NGBoost: Natural Gradient Boosting for Probabilistic
/// Prediction" (2019). https://arxiv.org/abs/1910.03225
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an NGBoost model for probabilistic regression
/// var options = new NGBoostRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train to predict full probability distributions
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new NGBoostRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict distribution parameters (mean and uncertainty)
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("NGBoost: Natural Gradient Boosting for Probabilistic Prediction", "https://arxiv.org/abs/1910.03225", Year = 2019, Authors = "Tony Duan, Anand Avati, Daisy Yi Ding, Khanh K. Thai, Sanjay Basu, Andrew Y. Ng, Alejandro Schuler")]
public partial class NGBoostRegression<T> : AsyncDecisionTreeRegressionBase<T>
{
    private const double MinVariance = 1e-6;
    private const double MaxStdDevMultiplier = 4.0;

    /// <summary>The reference implementation's tolerance on the mean norm of a fitted gradient step.</summary>
    private const double GradientTolerance = 1e-4;

    /// <summary>
    /// Base learners for each distribution parameter.
    /// </summary>
    private List<DecisionTreeRegression<T>[]> _trees;

    /// <summary>
    /// Initial parameter values (e.g., mean of y for location, initial scale).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _initialParameters;

    /// <summary>
    /// The scoring rule used for optimization.
    /// </summary>
    private readonly IScoringRule<T> _scoringRule;

    /// <summary>
    /// Configuration options.
    /// </summary>
    private readonly NGBoostRegressionOptions<T> _options;

    /// <summary>
    /// Number of parameters in the distribution.
    /// </summary>
    private int _numParams;

    /// <summary>
    /// The line-search scaling factor rho of every boosting iteration.
    /// </summary>
    private Vector<T> _scalings;


    /// <inheritdoc/>
    public override int NumberOfTrees => _trees.Count * _numParams;

    private protected override bool AcceptsMissingFeatures => true;

    /// <summary>Member trees are DecisionTreeRegression built from these options, so they predict as soft trees when
    /// UseSoftTree is set.</summary>
    private protected override bool SupportsSoftTree => true;

    /// <summary>
    /// True for a model saved by 0.236.1 or earlier: its trees were fitted on standardized targets and added to the
    /// distribution parameters themselves, without a line search.
    /// </summary>
    private bool _standardizedTargets;

    // The mean and standard deviation of the targets of such a model.
    private T _yMean;
    private T _yStd;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("NGBoostRegression._scalings", () => _scalings = new Vector<T>(0));
        state.ResetWhenAbsent("NGBoostRegression._standardizedTargets", () => _standardizedTargets = false);
    }

    /// <inheritdoc/>
    private protected override void RestoreEarlierVersion()
    {
        // Files from after 0.236.1 can lack the header too, but have the scalings: they need no change.
        _standardizedTargets = _scalings.Length == 0;
        if (!_standardizedTargets) return;

        // This version subtracts every round's trees; that one added them.
        _scalings = new Vector<T>(Enumerable.Repeat(NumOps.FromDouble(-1.0), _trees.Count));
    }

    /// <inheritdoc/>
    private protected override IEnumerable<DecisionTreeRegression<T>> FittedMemberTrees => _trees.SelectMany(parameterTrees => parameterTrees);

    /// <summary>
    /// Gets the distribution type used by this model.
    /// </summary>
    public NGBoostDistributionType DistributionType => _options.DistributionType;

    /// <summary>
    /// Initializes a new instance of NGBoostRegression.
    /// </summary>
    /// <param name="options">Configuration options for the algorithm.</param>
    public NGBoostRegression(NGBoostRegressionOptions<T>? options = null)
        : base(options ??= new NGBoostRegressionOptions<T>())
    {
        _scalings = new Vector<T>(0);
        _yMean = NumOps.Zero;
        _yStd = NumOps.One;
        _options = options;
        _trees = [];
        _initialParameters = new Vector<T>(0);
        _numParams = 0;

        // Null means the standard rule. NGBoost optimizes the log score by default in the reference
        // implementation, so that is the default here.
        _scoringRule = _options.ScoringRule ?? new LogScore<T>();
    }

    /// <summary>
    /// Trains the NGBoost model using natural gradient boosting.
    /// </summary>
    public override async Task TrainAsync(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException(
                $"Target count ({y.Length}) must match the number of feature rows ({x.Rows}).", nameof(y));
        }

        RestartRandom();
        int n = x.Rows;
        _standardizedTargets = false;
        BuildCancellation.ThrowIfRequested();
        var targets = DecisionTreeRegression<T>.ToDoubles(y);

        // theta^(0): the marginal fit of the distribution to all targets (Algorithm 1, line 1).
        var initialDist = CreateDistribution(y);
        int numParams = initialDist.NumParameters;
        _numParams = numParams;
        var initialParameters = initialDist.Parameters.GetSubVector(0, numParams);
        var start = ToUnconstrained(DecisionTreeRegression<T>.ToDoubles(initialParameters));
        var current = new double[numParams][];
        for (int p = 0; p < numParams; p++)
        {
            current[p] = new double[n];
            current[p].AsSpan().Fill(start[p]);
        }

        var columns = DecisionTreeRegression<T>.ToColumns(x);
        var allRows = new int[n];
        for (int i = 0; i < n; i++) allRows[i] = i;
        bool canUseFastPredict = typeof(T) == typeof(double) || typeof(T) == typeof(float);
        var gradBuf = new double[n];
        var fullFits = new double[numParams][];
        for (int p = 0; p < numParams; p++) fullFits[p] = new double[n];

        var trees = new List<DecisionTreeRegression<T>[]>();
        var scalings = new List<double>();

        double bestScore = double.MaxValue;
        int roundsWithoutImprovement = 0;

        for (int iter = 0; iter < _options.NumberOfIterations; iter++)
        {
            BuildCancellation.ThrowIfRequested();
            int[] batch = _options.SubsampleRatio >= 1.0 ? allRows : GetSampleIndices(n);
            int[] features = _options.ColumnSubsampleRatio >= 1.0 ? Array.Empty<int>() : GetFeatureIndices(x.Columns);
            bool subFeatures = features.Length > 0 && features.Length < x.Columns;
            double[][] trainColumns = columns;
            if (subFeatures)
            {
                trainColumns = new double[features.Length][];
                for (int f = 0; f < features.Length; f++) trainColumns[f] = columns[features[f]];
            }

            // Lines 3-4: the (natural) gradient of the score at every batch row, in the unconstrained parameters.
            var gradients = Gradients(current, batch, targets);

            // Line 5: one base learner per parameter, fitted to that parameter's gradient component.
            var iterTrees = new DecisionTreeRegression<T>[numParams];
            var batchFit = new double[numParams][];
            bool fullBatch = ReferenceEquals(batch, allRows);
            for (int p = 0; p < numParams; p++)
            {
                var tree = new DecisionTreeRegression<T>(_options.CreateMemberTreeOptions(Random.Next()));
                double[] gradTarget;
                if (fullBatch)
                {
                    gradTarget = gradients[p];
                }
                else
                {
                    for (int i = 0; i < batch.Length; i++) gradBuf[batch[i]] = gradients[p][i];
                    gradTarget = gradBuf;
                }

                for (int i = 0; i < batch.Length; i++)
                {
                    double g = gradients[p][i];
                    if (double.IsNaN(g) || double.IsInfinity(g))
                    {
                        throw new ArgumentException("Gradient targets must be finite.", nameof(y));
                    }
                }

                tree.TrainOnColumns(trainColumns, gradTarget, batch);
                if (subFeatures) tree.RenumberFeatures(features, x.Columns);
                iterTrees[p] = tree;

                var fullFit = fullFits[p];
                if (canUseFastPredict)
                {
                    Array.Clear(fullFit, 0, n);
                    tree.AddPredictionsFromColumns(columns, 1.0, fullFit);
                }
                else
                {
                    var preds = DecisionTreeRegression<T>.ToDoubles(tree.PredictHard(x));
                    Array.Copy(preds, fullFit, n);
                }

                if (fullBatch)
                {
                    batchFit[p] = fullFit;
                }
                else
                {
                    var bf = new double[batch.Length];
                    for (int i = 0; i < batch.Length; i++) bf[i] = fullFit[batch[i]];
                    batchFit[p] = bf;
                }
            }

            // Line 6: the scaling factor rho by line search on the batch; line 7: the shrunken update on every row.
            double scale = LineSearch(batchFit, current, batch, targets);
            double step = _options.LearningRate * scale;
            for (int p = 0; p < numParams; p++)
            {
                var cur = current[p];
                var fit = fullFits[p];
                for (int i = 0; i < n; i++) cur[i] -= step * fit[i];
            }

            trees.Add(iterTrees);
            scalings.Add(scale);

            if (_options.EarlyStoppingRounds.HasValue)
            {
                double score = TotalScore(current, allRows, targets);
                if (score < bestScore)
                {
                    bestScore = score;
                    roundsWithoutImprovement = 0;
                }
                else if (++roundsWithoutImprovement >= _options.EarlyStoppingRounds.Value)
                {
                    break;
                }
            }

            // The reference implementation stops once the fitted gradient step has vanished.
            if (MeanRowNorm(batchFit, 1.0) < GradientTolerance)
            {
                break;
            }
        }

        _initialParameters = initialParameters;
        _trees = trees;
        _scalings = scalings.Count == 0
            ? new Vector<T>(0)
            : new Vector<double>(scalings.ToArray()).AsTensor().Cast<T>().ToVector();
        FeatureImportances = new Vector<T>(x.Columns);
        RecordColumnSpreads(columns);
        await CalculateFeatureImportancesAsync(x.Columns).ConfigureAwait(false);
    }

    /// <summary>
    /// Predicts the mean of the distribution for each input sample.
    /// </summary>
    public override async Task<Vector<T>> PredictAsync(Matrix<T> input)
    {
        var distributions = await FittedDistributionsAsync(input).ConfigureAwait(false);
        var means = new Vector<T>(distributions.Select(distribution => distribution.Mean));
        return _standardizedTargets
            ? Engine.Add(Engine.Multiply(means, _yStd), Engine.Fill(means.Length, _yMean))
            : means;
    }

    /// <summary>
    /// Predicts full probability distributions for each input sample.
    /// </summary>
    /// <param name="input">Input feature matrix.</param>
    /// <returns>Array of predicted distributions.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the full predictive distribution for each sample,
    /// allowing you to obtain prediction intervals, quantiles, and other
    /// probabilistic information.
    /// </para>
    /// <para><b>For Beginners:</b> This gives you the full probability distribution
    /// for each prediction. You can then:
    /// - Get the mean (point prediction)
    /// - Get prediction intervals (e.g., 95% confidence interval)
    /// - Sample possible outcomes
    /// - Compute the probability of outcomes in any range
    /// </para>
    /// </remarks>
    public async Task<IParametricDistribution<T>[]> PredictDistributionsAsync(Matrix<T> input)
    {
        if (_standardizedTargets && _options.DistributionType is not (NGBoostDistributionType.Normal
            or NGBoostDistributionType.Laplace or NGBoostDistributionType.StudentT))
        {
            throw new InvalidOperationException(
                "This NGBoostRegression was saved by an earlier AiDotNet version, whose distributions were those of the " +
                $"standardized targets. A {_options.DistributionType} distribution cannot be turned back into one of the targets. " +
                "Its point predictions still work. Train the model again for distributions, quantiles and intervals.");
        }

        var distributions = await FittedDistributionsAsync(input).ConfigureAwait(false);
        return _standardizedTargets ? distributions.Select(InTargetUnits).ToArray() : distributions;
    }

    /// <summary>
    /// The distribution of <c>mean + std z</c> for a distribution of the standardized target z. Only the location and
    /// scale of a location-scale family change.
    /// </summary>
    private IParametricDistribution<T> InTargetUnits(IParametricDistribution<T> standardized)
    {
        var parameters = new Vector<T>(standardized.Parameters);
        parameters[0] = NumOps.Add(NumOps.Multiply(parameters[0], _yStd), _yMean);

        // The second parameter is a variance for the Normal distribution and a scale for the other two.
        T factor = _options.DistributionType == NGBoostDistributionType.Normal ? NumOps.Multiply(_yStd, _yStd) : _yStd;
        parameters[1] = NumOps.Multiply(parameters[1], factor);
        return CreateDistributionWithParams(parameters);
    }

    private async Task<IParametricDistribution<T>[]> FittedDistributionsAsync(Matrix<T> input)
    {
        int n = input.Rows;
        if (n == 0 || _numParams == 0)
        {
            return new IParametricDistribution<T>[0];
        }

        var start = ToUnconstrained(DecisionTreeRegression<T>.ToDoubles(_initialParameters).Take(_numParams).ToArray());
        var current = new double[_numParams][];
        for (int p = 0; p < _numParams; p++)
        {
            current[p] = new double[n];
            current[p].AsSpan().Fill(start[p]);
        }

        var scalings = DecisionTreeRegression<T>.ToDoubles(_scalings);
        if (!UseSoftTree && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && _trees.Count > 0)
        {
            if (input.Columns != FeatureImportances.Length)
            {
                throw new ArgumentException(
                    $"Input feature count ({input.Columns}) must match trained feature count ({FeatureImportances.Length}).",
                    nameof(input));
            }
            var columns = DecisionTreeRegression<T>.ToColumns(input);
            for (int m = 0; m < _trees.Count; m++)
            {
                double step = _options.LearningRate * (m < scalings.Length ? scalings[m] : 1.0);
                var iterTrees = _trees[m];
                for (int p = 0; p < _numParams; p++)
                {
                    iterTrees[p].AddPredictionsFromColumns(columns, -step, current[p]);
                }
            }
        }
        else
        {
            var treePredictionTasks = _trees.Select(iterTrees =>
                ParallelProcessingHelper.Run(() => iterTrees.Select(tree => DecisionTreeRegression<T>.ToDoubles(tree.Predict(input))).ToArray()));
            var allTreePredictions = await ParallelProcessingHelper.ProcessTasksInParallel(treePredictionTasks).ConfigureAwait(false);

            for (int m = 0; m < allTreePredictions.Count; m++)
            {
                double step = _options.LearningRate * (m < scalings.Length ? scalings[m] : 1.0);
                for (int p = 0; p < _numParams; p++)
                {
                    var cur = current[p];
                    var pred = allTreePredictions[m][p];
                    for (int i = 0; i < n; i++) cur[i] -= step * pred[i];
                }
            }
        }

        var distributions = new IParametricDistribution<T>[n];
        for (int i = 0; i < n; i++) distributions[i] = Distribution(current, i);
        return distributions;
    }

    /// <summary>
    /// Predicts quantiles for each input sample.
    /// </summary>
    /// <param name="input">Input feature matrix.</param>
    /// <param name="quantiles">Array of quantile levels (e.g., [0.1, 0.5, 0.9]).</param>
    /// <returns>Matrix where each row is a sample and each column is a quantile.</returns>
    public async Task<Matrix<T>> PredictQuantilesAsync(Matrix<T> input, Vector<double> quantiles)
    {
        var distributions = await PredictDistributionsAsync(input).ConfigureAwait(false);
        var quantilesT = Array.ConvertAll(quantiles.ToArray(), NumOps.FromDouble);
        int rows = input.Rows;
        int cols = quantilesT.Length;
        var flat = new T[rows * cols];

        for (int i = 0; i < rows; i++)
        {
            int rowOffset = i * cols;
            for (int q = 0; q < cols; q++)
            {
                flat[rowOffset + q] = distributions[i].InverseCdf(quantilesT[q]);
            }
        }

        return RegressionEngineOps2.FromRowMajor(Vector<T>.Wrap(flat), rows, cols);
    }

    /// <summary>
    /// Gets prediction intervals for each input sample.
    /// </summary>
    /// <param name="input">Input feature matrix.</param>
    /// <param name="confidenceLevel">Confidence level (e.g., 0.95 for 95% CI).</param>
    /// <returns>Tuple of (lower bounds, upper bounds) vectors.</returns>
    public async Task<(Vector<T> Lower, Vector<T> Upper)> PredictIntervalAsync(Matrix<T> input, double confidenceLevel = 0.95)
    {
        double alpha = 1 - confidenceLevel;
        var quantiles = new Vector<double>(new[] { alpha / 2, 1 - alpha / 2 });

        var quantileMatrix = await PredictQuantilesAsync(input, quantiles).ConfigureAwait(false);

        if (input.Rows == 0)
        {
            return (new Vector<T>(0), new Vector<T>(0));
        }

        return (quantileMatrix.GetColumn(0), quantileMatrix.GetColumn(1));
    }

    /// <summary>
    /// Creates a distribution initialized from the target values.
    /// </summary>
    private IParametricDistribution<T> CreateDistribution(Vector<T> y)
    {
        T mean = Engine.Mean(y);

        var centered = new Vector<T>(y);
        centered.SubtractInPlace(Vector<T>.CreateDefault(y.Length, mean));
        T variance = NumOps.Divide(Engine.DotProduct(centered, centered), NumOps.FromDouble(y.Length));
        T minVariance = NumOps.FromDouble(MinVariance);
        if (NumOps.LessThan(variance, minVariance))
        {
            variance = minVariance;
        }

        // Distribution construction using NumOps for all math
        T minVar = NumOps.FromDouble(MinVariance);

        return _options.DistributionType switch
        {
            NGBoostDistributionType.Normal => new NormalDistribution<T>(mean, variance),
            NGBoostDistributionType.Laplace => new LaplaceDistribution<T>(
                mean, NumOps.Sqrt(NumOps.Divide(variance, NumOps.FromDouble(2)))),
            NGBoostDistributionType.StudentT => new StudentTDistribution<T>(
                mean, NumOps.Sqrt(variance), NumOps.FromDouble(MaxStdDevMultiplier)),
            NGBoostDistributionType.LogNormal => new LogNormalDistribution<T>(
                NumOps.Log(NumOps.GreaterThan(mean, minVar) ? mean : minVar),
                NumOps.Sqrt(NumOps.Log(NumOps.Add(NumOps.One,
                    NumOps.Divide(variance, NumOps.Add(NumOps.Multiply(mean, mean), minVar)))))),
            NGBoostDistributionType.Exponential => new ExponentialDistribution<T>(
                NumOps.Divide(NumOps.One, EnsurePositive(mean))),
            NGBoostDistributionType.Gamma => new GammaDistribution<T>(
                NumOps.Divide(NumOps.Multiply(mean, mean), variance),
                NumOps.Divide(mean, variance)),
            NGBoostDistributionType.Poisson => new PoissonDistribution<T>(EnsurePositive(mean)),
            _ => new NormalDistribution<T>(mean, variance)
        };
    }

    /// <summary>
    /// Per parameter, the factor c of the unconstrained coordinate <c>u = c log(theta)</c>, or 0 for a parameter that is
    /// boosted as it is.
    /// </summary>
    /// <remarks>
    /// Boosting works in unconstrained coordinates, as the reference implementation does: a location stays as it is and a
    /// scale, rate, shape or count parameter is replaced by its logarithm. The Normal distribution is parameterized by its
    /// variance, so its second coordinate is <c>log(sigma) = log(variance) / 2</c>; the line search measures step norms in
    /// these coordinates, so the scale of each one matters.
    /// </remarks>
    private double[] LogFactors()
    {
        var factors = new double[_numParams];
        if (_standardizedTargets) return factors;

        for (int p = 0; p < _numParams; p++)
        {
            factors[p] = _options.DistributionType switch
            {
                NGBoostDistributionType.Exponential or NGBoostDistributionType.Gamma or NGBoostDistributionType.Poisson => 1.0,
                NGBoostDistributionType.Normal => p > 0 ? 0.5 : 0.0,
                _ => p > 0 ? 1.0 : 0.0
            };
        }

        return factors;
    }

    private double[] ToUnconstrained(double[] parameters)
    {
        var factors = LogFactors();
        return parameters.Select((value, p) => factors[p] > 0 ? factors[p] * Math.Log(value) : value).ToArray();
    }

    /// <summary>The distribution of row <paramref name="row"/> from its unconstrained parameters.</summary>
    private IParametricDistribution<T> Distribution(double[][] unconstrained, int row)
    {
        var factors = LogFactors();
        var parameters = new double[_numParams];
        for (int p = 0; p < _numParams; p++)
        {
            parameters[p] = factors[p] > 0 ? Math.Exp(unconstrained[p][row] / factors[p]) : unconstrained[p][row];
        }

        return CreateDistributionWithParams(new Vector<T>(parameters.Select(NumOps.FromDouble)));
    }

    /// <summary>
    /// Per parameter, the gradient of the score at every batch row with respect to the unconstrained parameters; with
    /// <see cref="NGBoostRegressionOptions{T}.UseNaturalGradient"/> the natural gradient
    /// <c>I(theta_i)^-1 grad S(theta_i, y_i)</c> of every row under its own Riemannian metric (Duan et al. 2019, eq. 4).
    /// </summary>
    /// <remarks>
    /// With <c>u = c log(theta)</c> for a positive parameter the chain rule gives <c>grad_u = J grad_theta</c> and
    /// <c>I_u = J I_theta J</c> for <c>J = diag(dtheta/du) = diag(theta / c)</c>, so the natural gradient in u is
    /// <c>J^-1 I_theta^-1 grad_theta</c>: the native natural gradient times c / theta on the positive coordinates.
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("Every row has its own distribution object, score gradient and Fisher information; the per-row metric solve has no batched form.")]
    private double[][] Gradients(double[][] unconstrained, int[] rows, double[] targets)
    {
        var factors = LogFactors();
        var result = Enumerable.Range(0, _numParams).Select(_ => new double[rows.Length]).ToArray();
        for (int k = 0; k < rows.Length; k++)
        {
            int row = rows[k];
            var dist = Distribution(unconstrained, row);
            var parameters = DecisionTreeRegression<T>.ToDoubles(dist.Parameters);
            var gradient = DecisionTreeRegression<T>.ToDoubles(_scoringRule.ScoreGradient(dist, NumOps.FromDouble(targets[row])));
            double[] direction;
            if (_options.UseNaturalGradient)
            {
                var fisher = dist.FisherInformation();
                var metric = new double[_numParams, _numParams];
                for (int a = 0; a < _numParams; a++)
                    for (int b = 0; b < _numParams; b++)
                        metric[a, b] = NumOps.ToDouble(fisher[a, b]);
                direction = Solve(metric, gradient.Take(_numParams).ToArray());
                for (int p = 0; p < _numParams; p++)
                    if (factors[p] > 0) direction[p] *= factors[p] / parameters[p];
            }
            else
            {
                direction = gradient.Take(_numParams).ToArray();
                for (int p = 0; p < _numParams; p++)
                    if (factors[p] > 0) direction[p] *= parameters[p] / factors[p];
            }

            for (int p = 0; p < _numParams; p++)
            {
                result[p][k] = direction[p];
            }
        }

        return result;
    }

    /// <summary>Solves the small dense system <c>A z = b</c> by Gaussian elimination with partial pivoting.</summary>
    private static double[] Solve(double[,] a, double[] b)
    {
        int n = b.Length;
        var m = (double[,])a.Clone();
        var z = (double[])b.Clone();
        for (int col = 0; col < n; col++)
        {
            int pivot = col;
            for (int r = col + 1; r < n; r++)
                if (Math.Abs(m[r, col]) > Math.Abs(m[pivot, col])) pivot = r;
            if (pivot != col)
            {
                for (int c = 0; c < n; c++) (m[col, c], m[pivot, c]) = (m[pivot, c], m[col, c]);
                (z[col], z[pivot]) = (z[pivot], z[col]);
            }

            for (int r = col + 1; r < n; r++)
            {
                double factor = m[r, col] / m[col, col];
                for (int c = col; c < n; c++) m[r, c] -= factor * m[col, c];
                z[r] -= factor * z[col];
            }
        }

        for (int r = n - 1; r >= 0; r--)
        {
            double sum = z[r];
            for (int c = r + 1; c < n; c++) sum -= m[r, c] * z[c];
            z[r] = sum / m[r, r];
        }

        return z;
    }

    /// <summary>The mean score of the given rows at their unconstrained parameters.</summary>
    [AiDotNet.Attributes.ScalarKernel("Every row has its own distribution object whose score is evaluated once.")]
    private double TotalScore(double[][] unconstrained, int[] rows, double[] targets)
    {
        double sum = 0.0;
        foreach (int row in rows)
        {
            sum += NumOps.ToDouble(_scoringRule.Score(Distribution(unconstrained, row), NumOps.FromDouble(targets[row])));
        }

        return rows.Length == 0 ? 0.0 : sum / rows.Length;
    }

    /// <summary>The mean over rows of the Euclidean norm of <c>scale * fit</c> across the parameters.</summary>
    private double MeanRowNorm(double[][] fit, double scale)
    {
        int rows = fit.Length == 0 ? 0 : fit[0].Length;
        double total = 0.0;
        for (int k = 0; k < rows; k++)
        {
            double squares = 0.0;
            for (int p = 0; p < fit.Length; p++) squares += fit[p][k] * scale * (fit[p][k] * scale);
            total += Math.Sqrt(squares);
        }

        return rows == 0 ? 0.0 : total / rows;
    }

    /// <summary>
    /// The scaling factor rho of Algorithm 1, line 6, by the line search of the NGBoost reference implementation.
    /// </summary>
    /// <param name="fit">Per parameter, the base learners' outputs on the batch rows.</param>
    /// <param name="current">The unconstrained parameters of every training row.</param>
    /// <param name="rows">The batch rows.</param>
    /// <param name="targets">The training targets.</param>
    /// <returns>The scaling factor.</returns>
    /// <remarks>
    /// Starting from 1, the scale doubles while the batch's mean score at <c>theta - scale * fit</c> is finite and not
    /// above the score at <c>theta</c> (stopping once it exceeds 256); it then halves until that score is finite, below
    /// the starting score (or the step's mean row norm is below 1e-4), and the step's mean row norm is below 5.
    /// </remarks>
    private double LineSearch(double[][] fit, double[][] current, int[] rows, double[] targets)
    {
        double initial = TotalScore(current, rows, targets);
        double ScoreAt(double scale)
        {
            var moved = new double[_numParams][];
            for (int p = 0; p < _numParams; p++)
            {
                moved[p] = (double[])current[p].Clone();
                for (int k = 0; k < rows.Length; k++) moved[p][rows[k]] -= scale * fit[p][k];
            }

            return TotalScore(moved, rows, targets);
        }

        double s = 1.0;
        while (true)
        {
            double loss = ScoreAt(s);
            if (double.IsNaN(loss) || double.IsInfinity(loss) || loss > initial || s > 256)
            {
                break;
            }

            s *= 2;
        }

        while (true)
        {
            double loss = ScoreAt(s);
            double norm = MeanRowNorm(fit, s);
            if (!double.IsNaN(loss) && !double.IsInfinity(loss) && (loss < initial || norm < GradientTolerance))
            {
                break;
            }

            s *= 0.5;
            if (s == 0.0)
            {
                break;
            }
        }

        return s;
    }

    /// <summary>
    /// Creates a distribution with the specified parameters.
    /// </summary>
    private IParametricDistribution<T> CreateDistributionWithParams(Vector<T> parameters)
    {
        return _options.DistributionType switch
        {
            NGBoostDistributionType.Normal => new NormalDistribution<T>(parameters[0], EnsurePositive(parameters[1])),
            NGBoostDistributionType.Laplace => new LaplaceDistribution<T>(parameters[0], EnsurePositive(parameters[1])),
            NGBoostDistributionType.StudentT => new StudentTDistribution<T>(parameters[0], EnsurePositive(parameters[1]), EnsurePositive(parameters[2])),
            NGBoostDistributionType.LogNormal => new LogNormalDistribution<T>(parameters[0], EnsurePositive(parameters[1])),
            NGBoostDistributionType.Exponential => new ExponentialDistribution<T>(EnsurePositive(parameters[0])),
            NGBoostDistributionType.Gamma => new GammaDistribution<T>(EnsurePositive(parameters[0]), EnsurePositive(parameters[1])),
            NGBoostDistributionType.Poisson => new PoissonDistribution<T>(EnsurePositive(parameters[0])),
            _ => new NormalDistribution<T>(parameters[0], EnsurePositive(parameters[1]))
        };
    }

    /// <summary>
    /// Ensures a parameter value is positive.
    /// </summary>
    private T EnsurePositive(T value)
    {
        T minVal = NumOps.FromDouble(MinVariance);
        return NumOps.LessThan(value, minVal) ? minVal : value;
    }

    /// <summary>
    /// Gets sample indices for subsampling.
    /// </summary>
    private int[] GetSampleIndices(int n)
    {
        if (_options.SubsampleRatio >= 1.0)
        {
            return Enumerable.Range(0, n).ToArray();
        }

        int sampleSize = Math.Max(1, (int)(n * _options.SubsampleRatio));
        return Draw(n, sampleSize);
    }

    // The columns one iteration's trees may use: ngboost's col_sample, max(1, int(col_sample * columns)) without replacement.
    private int[] GetFeatureIndices(int columns) => _options.ColumnSubsampleRatio >= 1.0
        ? Enumerable.Range(0, columns).ToArray()
        : Draw(columns, Math.Max(1, (int)(columns * _options.ColumnSubsampleRatio)));

    // The first draws of a Fisher-Yates shuffle from the model's own generator, so Seed decides them.
    private int[] Draw(int count, int size)
    {
        int[] pool = Enumerable.Range(0, count).ToArray();
        for (int i = 0; i < size; i++)
        {
            int j = i + Random.Next(count - i);
            (pool[i], pool[j]) = (pool[j], pool[i]);
        }

        return pool.Take(size).ToArray();
    }

    /// <inheritdoc/>
    protected override async Task CalculateFeatureImportancesAsync(int featureCount)
    {
        var importances = new Vector<T>(featureCount);

        // Aggregate importances from all trees
        var importanceTasks = _trees.SelectMany(iterTrees =>
            iterTrees.Select(tree => ParallelProcessingHelper.Run(() =>
            {
                var fi = tree.FeatureImportances;
                int copyCount = Math.Min(featureCount, fi.Length);
                if (copyCount == featureCount)
                {
                    return fi.GetSubVector(0, featureCount);
                }

                // Pad a shorter importance vector with zeros
                return Vector<T>.Concatenate(new[] { fi.GetSubVector(0, copyCount), new Vector<T>(featureCount - copyCount) });
            })));

        var allImportances = await ParallelProcessingHelper.ProcessTasksInParallel(importanceTasks).ConfigureAwait(false);

        foreach (var ti in allImportances)
        {
            importances = Engine.Add(importances, ti);
        }

        // Normalize
        T sum = featureCount == 0 ? NumOps.Zero : Engine.Sum(importances);
        if (NumOps.GreaterThan(sum, NumOps.Zero))
        {
            importances = Engine.Divide(importances, sum);
        }

        FeatureImportances = importances;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumberOfIterations", _trees.Count },
                { "NumberOfParameters", _numParams },
                { "DistributionType", _options.DistributionType.ToString() },
                { "ScoringRule", _scoringRule.Name },
                { "LearningRate", _options.LearningRate },
                { "MaxDepth", _options.MaxDepth },
                { "UseNaturalGradient", _options.UseNaturalGradient }
            }
        };
    }

}
