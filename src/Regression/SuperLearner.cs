using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;

namespace AiDotNet.Regression;

/// <summary>
/// Super Learner (Stacking) ensemble for optimal model combination.
/// </summary>
/// <remarks>
/// <para>
/// Super Learner combines multiple base models using cross-validated predictions to train
/// an optimal meta-learner. It's proven to perform at least as well as the best single
/// base learner (oracle inequality).
/// </para>
/// <para>
/// <b>For Beginners:</b> Super Learner is an ensemble technique that:
///
/// 1. Takes multiple different models (your "library" of algorithms)
/// 2. Uses cross-validation to see how well each model predicts
/// 3. Learns the best way to combine their predictions
/// 4. Creates a final model that's at least as good as the best individual model
///
/// <b>Key advantage:</b> You don't have to choose which model is best - Super Learner
/// figures that out automatically and combines them optimally.
///
/// <b>Example usage:</b>
/// - Add a linear model (handles linear relationships)
/// - Add a random forest (handles interactions)
/// - Add a neural network (handles complex patterns)
/// - Super Learner learns to use each when appropriate
/// </para>
/// <para><b>Privacy:</b> a saved file contains the base models and what each of them saves. The default ones include
/// <see cref="RandomForestRegression{T}"/>, whose split points and leaf values can be single training values. Choose other
/// base models if the file must not contain them.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Super Learner ensemble combining multiple base models
/// var baseModels = new IFullModel&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;[]
/// {
///     new RidgeRegression&lt;double&gt;(),
///     new MultipleRegression&lt;double&gt;()
/// };
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with cross-validated optimal meta-learner
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SuperLearner&lt;double&gt;(baseModels))
///     .Build(features, targets);
///
/// // Predict using the optimally weighted combination
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Super Learner", "https://doi.org/10.2202/1544-6115.1309", Year = 2007, Authors = "Mark J. van der Laan, Eric C. Polley, Alan E. Hubbard")]
public partial class SuperLearner<T> : NonLinearRegressionBase<T>
{
    /// <summary>
    /// Initializes a new instance with three different kinds of base models: ridge regression, a random forest and
    /// histogram gradient boosting.
    /// </summary>
    public SuperLearner()
        : this(new IFullModel<T, Matrix<T>, Vector<T>>[]
        {
            new RidgeRegression<T>(), new RandomForestRegression<T>(), new HistGradientBoostingRegression<T>()
        })
    {
        _defaultModels = true;
    }

    // True when the base models are this model's own, which then follow its seed.
    [Scratch]
    private readonly bool _defaultModels;

    /// <summary>
    /// Base models in the library.
    /// </summary>
    private List<IFullModel<T, Matrix<T>, Vector<T>>> _baseModels;

    /// <summary>
    /// Meta-learner weights or coefficients.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _metaWeights;

    /// <summary>
    /// Meta-learner intercept.
    /// </summary>
    private T _metaIntercept;

    /// <summary>
    /// Cross-validation performance of each base model.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _cvPerformance;

    /// <summary>
    /// Means of base model predictions (for normalization).
    /// </summary>
    private Vector<T>? _predMeans;

    /// <summary>
    /// Standard deviations of base model predictions (for normalization).
    /// </summary>
    private Vector<T>? _predStds;

    /// <summary>
    /// Number of features.
    /// </summary>
    private int _numFeatures;

    /// <summary>
    /// Number of original feature columns the meta-learner was trained on after the base-model predictions (the
    /// feature count with <see cref="SuperLearnerOptions.IncludeOriginalFeatures"/>, otherwise zero).
    /// </summary>
    private int _metaOriginalFeatureCount;

    /// <summary>
    /// Configuration options.
    /// </summary>
    private readonly SuperLearnerOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Random number generator.
    /// </summary>
    private Random _random;

    /// <summary>
    /// Initializes a new instance of Super Learner.
    /// </summary>
    /// <param name="baseModels">Collection of base models to combine.</param>
    /// <param name="options">Configuration options.</param>
    /// <param name="regularization">Optional regularization.</param>
    public SuperLearner(
        IEnumerable<IFullModel<T, Matrix<T>, Vector<T>>> baseModels,
        SuperLearnerOptions? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(null, regularization)
    {
        _baseModels = baseModels.ToList();
        _options = options ?? new SuperLearnerOptions();
        _metaIntercept = NumOps.Zero;
        _random = _options.Seed.HasValue ? RandomHelper.CreateSeededRandom(_options.Seed.Value) : RandomHelper.CreateSecureRandom();

        if (_baseModels.Count == 0)
        {
            throw new ArgumentException("At least one base model is required.", nameof(baseModels));
        }
    }

    /// <summary>
    /// Adds a base model to the library.
    /// </summary>
    /// <param name="model">Model to add.</param>
    public void AddBaseModel(IFullModel<T, Matrix<T>, Vector<T>> model)
    {
        _baseModels.Add(model);
    }

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        RegressionTrainingRows.Validate(x, y);
        if (x.Rows < 2)
        {
            throw new ArgumentException("SuperLearner needs at least two rows: each fold is answered by models trained on the others.", nameof(x));
        }

        // Every fit starts its own stream from the seed in the options. Drawn once in the constructor, the stream missed the
        // seed a load restores and went on where the last fit stopped, so a loaded model trained differently from the original.
        _random = AiDotNet.Helpers.FitSeed.Start(_options.Seed, out int usedSeed);
        UsedSeed = usedSeed;
        _numFeatures = x.Columns;
        int n = x.Rows;
        int numModels = _baseModels.Count;

        if (_options.IncludeOriginalFeatures && !MetaLearnerFitsFeatureCoefficients)
        {
            throw new InvalidOperationException(
                $"IncludeOriginalFeatures needs a meta-learner that fits a coefficient per column (Ridge, LinearRegression "
                + $"or Lasso, as scikit-learn's StackingRegressor with passthrough=True); {_options.MetaLearnerType} "
                + "combines the base models with weights that sum to one and has no coefficient for a raw feature.");
        }

        if (_defaultModels) AiDotNet.Classification.Meta.DefaultMembers.PassSeed<T>(_baseModels, _options.Seed);

        // Generate cross-validation fold indices
        var foldIndices = GenerateFoldIndices(y);

        // Collect out-of-fold predictions for meta-training
        var metaFeatures = new Matrix<T>(n, numModels);
        var cvPerformance = new Vector<T>(numModels);

        // Train each fold and collect out-of-fold predictions
        for (int fold = 0; fold < FoldCount(n); fold++)
        {
            var (trainIdx, valIdx) = GetFoldSplit(foldIndices, fold);

            var xTrain = ExtractRows(x, trainIdx);
            var yTrain = ExtractValues(y, trainIdx);
            var xVal = ExtractRows(x, valIdx);

            var yVal = ExtractValues(y, valIdx);
            var foldColumns = new Tensor<T>[numModels];
            var foldErrors = new List<T>(numModels);

            // Train each base model on this fold
            for (int m = 0; m < numModels; m++)
            {
                // Clone model for this fold
                var model = CloneModel(_baseModels[m]);
                model.Train(xTrain, yTrain);

                // Get out-of-fold predictions
                var predictions = model.Predict(xVal);
                var outOfFold = predictions.Length == valIdx.Length
                    ? predictions
                    : predictions.GetSubVector(0, valIdx.Length);
                foldColumns[m] = outOfFold.AsTensor();

                // Accumulate CV error for performance weighting
                foldErrors.Add(RegressionEngineOps2.SumOfSquares(Engine.Subtract(yVal, outOfFold)));
            }

            if (numModels > 0 && valIdx.Length > 0)
            {
                // Scatter this fold's [validation rows, models] block into its rows of the meta features.
                var foldBlock = Engine.TensorStack(foldColumns, 1);
                metaFeatures = Engine.TensorIndexCopy(
                    Tensor<T>.FromMatrix(metaFeatures), 0, RegressionEngineOps2.IndexTensor(valIdx), foldBlock).ToMatrix();
            }

            if (numModels > 0)
            {
                cvPerformance = Engine.Add(cvPerformance, new Vector<T>(foldErrors));
            }
        }

        // Finalize CV performance (lower is better)
        T nT = NumOps.FromDouble(n);
        _cvPerformance = Engine.Divide(cvPerformance, nT);

        // Normalize base predictions if requested
        if (_options.NormalizeBasePredictions)
        {
            metaFeatures = NormalizeMetaFeatures(metaFeatures);
        }

        // With IncludeOriginalFeatures the meta-learner sees the original features after the base-model
        // predictions, as scikit-learn's StackingRegressor(passthrough=True) does.
        _metaOriginalFeatureCount = 0;
        if (_options.IncludeOriginalFeatures && x.Columns > 0)
        {
            metaFeatures = Engine.TensorConcatenate(
                new[] { Tensor<T>.FromMatrix(metaFeatures), Tensor<T>.FromMatrix(x) }, 1).ToMatrix();
            _metaOriginalFeatureCount = x.Columns;
        }

        // Train meta-learner
        TrainMetaLearner(metaFeatures, y);

        // Centering base predictions removes their location. Restore it with the least-squares
        // intercept for the fitted weights so normalization changes conditioning, not predictions.
        if (_options.NormalizeBasePredictions && _metaWeights is not null)
        {
            _metaIntercept = FitMetaIntercept(metaFeatures, y, _metaWeights);
        }

        // Retrain base models on full data if requested
        if (_options.RetrainOnFullData)
        {
            for (int m = 0; m < numModels; m++)
            {
                _baseModels[m].Train(x, y);
            }
        }
        else
        {
            // Train models on full data (they've only seen folds so far)
            for (int m = 0; m < numModels; m++)
            {
                _baseModels[m].Train(x, y);
            }
        }
    }

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_metaWeights == null)
        {
            throw new InvalidOperationException("Model must be trained before prediction.");
        }

        int n = input.Rows;
        int numModels = _baseModels.Count;

        // Get predictions from all base models
        if (numModels == 0 || n == 0)
        {
            return Engine.Fill(n, _metaIntercept);
        }

        var baseColumns = new Tensor<T>[numModels];
        for (int m = 0; m < numModels; m++)
        {
            var preds = _baseModels[m].Predict(input);
            baseColumns[m] = (preds.Length == n ? preds : preds.GetSubVector(0, n)).AsTensor();
        }

        var basePredictions = Engine.TensorStack(baseColumns, 1).ToMatrix();

        // Normalize if we normalized during training
        if (_options.NormalizeBasePredictions && _predMeans != null && _predStds != null)
        {
            basePredictions = NormalizeMetaFeaturesForPrediction(basePredictions);
        }

        if (_metaOriginalFeatureCount > 0)
        {
            if (input.Columns != _metaOriginalFeatureCount)
            {
                throw new ArgumentException(
                    $"The input has {input.Columns} features but the model was trained on {_metaOriginalFeatureCount}.",
                    nameof(input));
            }

            basePredictions = Engine.TensorConcatenate(
                new[] { Tensor<T>.FromMatrix(basePredictions), Tensor<T>.FromMatrix(input) }, 1).ToMatrix();
        }

        // Combine using meta-weights
        return RegressionEngineOps2.AddScalar(
            Engine.MatrixVectorMultiply(basePredictions, _metaWeights), _metaIntercept);
    }

    /// <summary>
    /// Gets the meta-learner weights for each base model.
    /// </summary>
    /// <returns>Array of weights (higher = more important).</returns>
    public Vector<T> GetMetaWeights()
    {
        return _metaWeights ?? new Vector<T>(0);
    }

    /// <summary>
    /// Gets the cross-validation performance (MSE) of each base model.
    /// </summary>
    /// <returns>Array of MSE values (lower is better).</returns>
    public Vector<T> GetCVPerformance()
    {
        return _cvPerformance ?? new Vector<T>(0);
    }

    /// <summary>
    /// Gets the contribution of each base model based on weights.
    /// </summary>
    /// <returns>Array of contribution percentages.</returns>
    public Vector<T> GetModelContributions()
    {
        if (_metaWeights == null)
        {
            return new Vector<T>(0);
        }

        // Only the base-model weights are contributions; coefficients on original features are not.
        int modelWeights = Math.Max(0, _metaWeights.Length - _metaOriginalFeatureCount);
        var baseWeights = modelWeights == _metaWeights.Length ? _metaWeights : _metaWeights.GetSubVector(0, modelWeights);
        var absWeights = Engine.Abs(baseWeights);
        T sum = baseWeights.Length == 0 ? NumOps.Zero : Engine.Sum(absWeights);

        T epsilon = NumOps.FromDouble(1e-10);
        if (NumOps.LessThan(sum, epsilon))
        {
            T equalWeight = NumOps.Divide(NumOps.One, NumOps.FromDouble(baseWeights.Length));
            return Engine.Fill(baseWeights.Length, equalWeight);
        }

        return Engine.Divide(absWeights, sum);
    }

    /// <summary>
    /// Whether the configured meta-learner fits a free coefficient per meta-feature column, so it can take the
    /// original features alongside the base-model predictions.
    /// </summary>
    private bool MetaLearnerFitsFeatureCoefficients => _options.MetaLearnerType is SuperLearnerMetaLearner.Ridge
        or SuperLearnerMetaLearner.LinearRegression or SuperLearnerMetaLearner.Lasso;

    /// <summary>With fewer rows than folds every row is its own fold (leave-one-out), so that no fold is empty.</summary>
    private int FoldCount(int rows) => Math.Min(_options.NumFolds, rows);

    /// <summary>
    /// Assigns every sample a cross-validation fold.
    /// </summary>
    /// <remarks>
    /// Without stratification the samples are shuffled and dealt round-robin into the folds. With
    /// <see cref="SuperLearnerOptions.UseStratifiedFolds"/> the folds are stratified on binned targets: the samples are
    /// ordered by target (ties in random order) and cut into consecutive bins of NumFolds samples, and each bin deals
    /// one sample to each fold in random order. That is scikit-learn's StratifiedKFold over the bin labels, so every
    /// fold spans the whole target range; for a target with a few repeated values (class labels) each fold gets each
    /// value in proportion.
    /// </remarks>
    internal int[] GenerateFoldIndices(Vector<T> y)
    {
        int n = y.Length;
        int numFolds = FoldCount(n);
        // K-fold cross-validation needs at least two folds (each fold trains on the others). Zero would also never
        // advance the stratified binning loop below.
        if (_options.NumFolds < 2)
            throw new InvalidOperationException($"SuperLearnerOptions.NumFolds must be at least 2; it is {_options.NumFolds}.");
        var indices = Enumerable.Range(0, n).ToArray();

        // Shuffle
        for (int i = n - 1; i > 0; i--)
        {
            int j = _random.Next(i + 1);
            (indices[i], indices[j]) = (indices[j], indices[i]);
        }

        var foldIndices = new int[n];
        if (!_options.UseStratifiedFolds)
        {
            for (int i = 0; i < n; i++)
            {
                foldIndices[indices[i]] = i % numFolds;
            }

            return foldIndices;
        }

        // Positions in the shuffled order, sorted by target; the stable sort keeps the shuffle as the tie order.
        var byTarget = RegressionEngineOps.StableAscendingOrder(RegressionEngineOps2.Gather(y, indices));
        var folds = new int[numFolds];
        for (int start = 0; start < n; start += numFolds)
        {
            for (int f = 0; f < numFolds; f++)
            {
                folds[f] = f;
            }

            for (int f = numFolds - 1; f > 0; f--)
            {
                int j = _random.Next(f + 1);
                (folds[f], folds[j]) = (folds[j], folds[f]);
            }

            int count = Math.Min(numFolds, n - start);
            for (int b = 0; b < count; b++)
            {
                foldIndices[indices[byTarget[start + b]]] = folds[b];
            }
        }

        return foldIndices;
    }

    /// <summary>
    /// Gets the train/validation split for a fold.
    /// </summary>
    private (int[] train, int[] val) GetFoldSplit(int[] foldIndices, int fold)
    {
        var train = new List<int>();
        var val = new List<int>();

        for (int i = 0; i < foldIndices.Length; i++)
        {
            if (foldIndices[i] == fold)
            {
                val.Add(i);
            }
            else
            {
                train.Add(i);
            }
        }

        return ([.. train], [.. val]);
    }

    /// <summary>
    /// Extracts rows from a matrix.
    /// </summary>
    private Matrix<T> ExtractRows(Matrix<T> x, int[] indices)
    {
        return RegressionEngineOps2.GatherRows(x, indices);
    }

    /// <summary>
    /// Extracts values from a vector.
    /// </summary>
    private Vector<T> ExtractValues(Vector<T> y, int[] indices)
    {
        return RegressionEngineOps2.Gather(y, indices);
    }

    /// <summary>
    /// Clones a model by creating a new instance.
    /// </summary>
    private IFullModel<T, Matrix<T>, Vector<T>> CloneModel(IFullModel<T, Matrix<T>, Vector<T>> model)
    {
        return model.Clone();
    }

    /// <summary>
    /// Normalizes meta-features (base model predictions).
    /// </summary>
    private Matrix<T> NormalizeMetaFeatures(Matrix<T> features)
    {
        T epsilon = NumOps.FromDouble(1e-10);
        if (features.Columns == 0)
        {
            _predMeans = new Vector<T>(0);
            _predStds = new Vector<T>(0);
            return features;
        }

        var (means, stds) = RegressionEngineOps2.ColumnStandardization(features, epsilon);
        _predMeans = means;
        _predStds = stds;
        return RegressionEngineOps2.Standardize(features, means, stds);
    }

    /// <summary>
    /// Normalizes meta-features using stored means/stds.
    /// </summary>
    private Matrix<T> NormalizeMetaFeaturesForPrediction(Matrix<T> features)
    {
        if (_predMeans is null || _predStds is null)
        {
            throw new InvalidOperationException("Normalization parameters not computed. Model must be trained first.");
        }

        if (features.Columns == 0 || features.Rows == 0)
        {
            return features;
        }

        int m = features.Columns;
        var means = _predMeans.Length == m ? _predMeans : _predMeans.GetSubVector(0, m);
        var stds = _predStds.Length == m ? _predStds : _predStds.GetSubVector(0, m);
        return RegressionEngineOps2.Standardize(features, means, stds);
    }

    /// <summary>
    /// Trains the meta-learner.
    /// </summary>
    private void TrainMetaLearner(Matrix<T> metaFeatures, Vector<T> y)
    {
        int n = metaFeatures.Rows;
        int m = metaFeatures.Columns;

        switch (_options.MetaLearnerType)
        {
            case SuperLearnerMetaLearner.SimpleAverage:
                TrainSimpleAverage(m);
                break;

            case SuperLearnerMetaLearner.PerformanceWeighted:
                TrainPerformanceWeighted(m);
                break;

            case SuperLearnerMetaLearner.NonNegativeLeastSquares:
                TrainNNLS(metaFeatures, y);
                break;

            case SuperLearnerMetaLearner.Ridge:
                TrainRidge(metaFeatures, y);
                break;

            case SuperLearnerMetaLearner.LinearRegression:
                TrainLinearRegression(metaFeatures, y);
                break;

            case SuperLearnerMetaLearner.Lasso:
                TrainLasso(metaFeatures, y);
                break;

            default:
                TrainNNLS(metaFeatures, y);
                break;
        }
    }

    /// <summary>
    /// Simple averaging (equal weights).
    /// </summary>
    private void TrainSimpleAverage(int numModels)
    {
        T weight = NumOps.Divide(NumOps.One, NumOps.FromDouble(numModels));
        _metaWeights = Engine.Fill(numModels, weight);
        _metaIntercept = NumOps.Zero;
    }

    /// <summary>
    /// Performance-weighted averaging.
    /// </summary>
    private void TrainPerformanceWeighted(int numModels)
    {
        if (_cvPerformance is null)
        {
            throw new InvalidOperationException("CV performance not computed. Train the model first.");
        }

        T epsilon = NumOps.FromDouble(1e-10);
        if (numModels == 0)
        {
            _metaWeights = new Vector<T>(0);
            _metaIntercept = NumOps.Zero;
            return;
        }

        // Convert MSE to weights (inverse of performance)
        var cv = _cvPerformance.Length == numModels ? _cvPerformance : _cvPerformance.GetSubVector(0, numModels);
        var invMse = Engine.Divide(Engine.Fill(numModels, NumOps.One), RegressionEngineOps2.AddScalar(cv, epsilon));
        T sum = Engine.Sum(invMse);

        _metaWeights = Engine.Divide(invMse, sum);
        _metaIntercept = NumOps.Zero;
    }

    /// <summary>
    /// Non-negative least squares.
    /// </summary>
    private void TrainNNLS(Matrix<T> X, Vector<T> y)
    {
        int n = X.Rows;
        int m = X.Columns;

        // The super learner combines its base models with a CONVEX combination — weights that are
        // non-negative and sum to one (van der Laan, Polley and Hubbard, 2007). Written out, that
        // is exactly a convex quadratic program:
        //
        //     minimize  ½·wᵀ(XᵀX)w − (Xᵀy)ᵀw     subject to  w ≥ 0,  Σw = 1
        //
        // which is ½‖Xw − y‖² expanded, dropping the constant ½‖y‖².
        //
        // This replaces a hand-rolled loop that described itself as an "active set method" but was
        // projected gradient descent with a hardcoded learning rate of 0.01, re-normalizing the
        // weights to sum to one after every step. That normalization silently changed the problem
        // being solved — the fixed point of project-then-rescale is not the constrained optimum —
        // and the gradient was computed with a triple-nested loop that recomputed the full
        // prediction for every (row, column) pair, costing O(iterations · n · m²) where O(n · m)
        // per iteration suffices.
        var xT = Engine.MatrixTranspose(X);
        var quadratic = Engine.MatrixMultiply(xT, X);
        var linear = Engine.Negate(Engine.MatrixVectorMultiply(xT, y));

        var simplexRow = Engine.TensorOnesLike(new Tensor<T>(new[] { 1, m })).ToMatrix();

        var simplexTotal = Engine.Fill(1, NumOps.One);

        var program = new AiDotNet.Solvers.QuadraticProgramming.QuadraticProgram<T>(
            quadratic,
            linear,
            equalityMatrix: simplexRow,
            equalityBounds: simplexTotal,
            lowerBounds: new Vector<T>(m));       // all zeros: w >= 0

        var solver = new AiDotNet.Solvers.QuadraticProgramming.ActiveSetQuadraticProgramSolver<T>(
            new ActiveSetQuadraticProgramSolverOptions
            {
                MaxIterations = _options.MetaLearnerMaxIterations,
                Tolerance = _options.MetaLearnerTolerance,
            });

        var solution = solver.Solve(program);

        if (solution.Status == AiDotNet.Solvers.LinearProgramming.LinearProgramStatus.Optimal &&
            solution.Solution is not null)
        {
            _metaWeights = solution.Solution;
        }
        else
        {
            // The simplex constraint always admits feasible points, so this is unreachable for a
            // well-formed meta-feature matrix; fall back to equal weights rather than leaving the
            // ensemble with no combination rule at all.
            T uniform = NumOps.Divide(NumOps.One, NumOps.FromDouble(m));
            _metaWeights = Engine.Fill(m, uniform);
        }

        _metaIntercept = NumOps.Zero;
    }

    /// <summary>
    /// Fits the unpenalized intercept for fixed meta-learner weights.
    /// </summary>
    private T FitMetaIntercept(Matrix<T> x, Vector<T> y, Vector<T> weights)
    {
        T residualSum = NumOps.Zero;
        if (x.Rows > 0)
        {
            var predictions = x.Columns == 0
                ? Engine.FillZero<T>(x.Rows)
                : Engine.MatrixVectorMultiply(x, weights.Length == x.Columns ? weights : weights.GetSubVector(0, x.Columns));
            residualSum = Engine.Sum(Engine.Subtract(y.Length == x.Rows ? y : y.GetSubVector(0, x.Rows), predictions));
        }

        return NumOps.Divide(residualSum, NumOps.FromDouble(x.Rows));
    }

    /// <summary>
    /// Ridge regression meta-learner.
    /// </summary>
    private void TrainRidge(Matrix<T> X, Vector<T> y)
    {
        int n = X.Rows;
        int m = X.Columns;
        T lambda = NumOps.FromDouble(_options.MetaLearnerRegularization);
        T nT = NumOps.FromDouble(n);

        // X'X + lambda*I
        var xT = Engine.MatrixTranspose(X);
        var XtX = Engine.MatrixMultiply(xT, X);
        var Xty = Engine.MatrixVectorMultiply(xT, y);

        // Add regularization
        XtX = RegressionEngineOps2.AddDiagonal(XtX, NumOps.Multiply(lambda, nT));

        // Solve (X'X + lambda*I)^(-1) * X'y
        var XtXinv = InvertMatrix(XtX);
        var weights = m == 0 ? new Vector<T>(0) : Engine.MatrixVectorMultiply(XtXinv, Xty);

        _metaWeights = new Vector<T>(weights);
        _metaIntercept = NumOps.Zero;
    }

    /// <summary>
    /// Linear regression meta-learner.
    /// </summary>
    private void TrainLinearRegression(Matrix<T> X, Vector<T> y)
    {
        int n = X.Rows;
        int m = X.Columns;

        // X'X
        var xT = Engine.MatrixTranspose(X);
        var XtX = Engine.MatrixMultiply(xT, X);
        var Xty = Engine.MatrixVectorMultiply(xT, y);

        // Solve (X'X)^(-1) * X'y with small regularization for stability
        T stabilityEpsilon = NumOps.FromDouble(1e-6);
        XtX = RegressionEngineOps2.AddDiagonal(XtX, stabilityEpsilon);

        var XtXinv = InvertMatrix(XtX);
        var weights = m == 0 ? new Vector<T>(0) : Engine.MatrixVectorMultiply(XtXinv, Xty);

        _metaWeights = new Vector<T>(weights);
        _metaIntercept = NumOps.Zero;
    }

    /// <summary>
    /// Lasso regression meta-learner (coordinate descent).
    /// </summary>
    private void TrainLasso(Matrix<T> X, Vector<T> y)
    {
        int n = X.Rows;
        int m = X.Columns;
        if (m == 0)
        {
            _metaWeights = new Vector<T>(0);
            _metaIntercept = NumOps.Zero;
            return;
        }

        double lambdaN = _options.MetaLearnerRegularization * n;
        double negLambdaN = -lambdaN;
        double tolerance = _options.MetaLearnerTolerance;

        var weights = new double[m];
        double initWeight = 1.0 / m;
        weights.AsSpan().Fill(initWeight);

        // Bound the Gram matrix allocation to <= 8 MB (1024 x 1024 doubles).
        // For wider meta-feature matrices (e.g., IncludeOriginalFeatures with thousands of columns),
        // fall back to a residual-based coordinate descent path using O(n + m) scratch memory.
        const int MaxGramColumns = 1024;
        if (m <= MaxGramColumns)
        {
            ReadOnlySpan<double> gramFlat;
            ReadOnlySpan<double> xty;
            Tensor<double>? gramTensor = null;
            Tensor<double>? xtyTensor = null;
            if (n == 0)
            {
                gramFlat = new double[m * m];
                xty = new double[m];
            }
            else
            {
                var xt = X.Transpose();
                var gram = Engine.MatrixMultiply(xt, X);
                var xtyVec = Engine.MatrixVectorMultiply(xt, y);
                gramTensor = Tensor<T>.FromMatrix(gram).Cast<double>();
                xtyTensor = Tensor<T>.FromVector(xtyVec).Cast<double>();
                gramFlat = gramTensor.AsSpan();
                xty = xtyTensor.AsSpan();
            }

            // Coordinate descent using precomputed Gram matrix G = X^T X and X^T y
            for (int iter = 0; iter < _options.MetaLearnerMaxIterations; iter++)
            {
                double maxChange = 0.0;

                for (int j = 0; j < m; j++)
                {
                    int rowOffset = j * m;
                    double dotOther = 0.0;
                    for (int k = 0; k < m; k++)
                    {
                        if (k != j)
                        {
                            dotOther += gramFlat[rowOffset + k] * weights[k];
                        }
                    }

                    double rho = xty[j] - dotOther;
                    double sumXjSq = gramFlat[rowOffset + j];

                    double newWeight;
                    if (sumXjSq == 0.0)
                    {
                        newWeight = 0.0;
                    }
                    else if (rho < negLambdaN)
                    {
                        newWeight = (rho + lambdaN) / sumXjSq;
                    }
                    else if (rho > lambdaN)
                    {
                        newWeight = (rho - lambdaN) / sumXjSq;
                    }
                    else
                    {
                        newWeight = 0.0;
                    }

                    double change = Math.Abs(newWeight - weights[j]);
                    if (change > maxChange)
                    {
                        maxChange = change;
                    }
                    weights[j] = newWeight;
                }

                if (maxChange < tolerance)
                {
                    break;
                }
            }
        }
        else if (n > 0)
        {
            // Residual-based coordinate descent: maintains r = y - Xw in O(n * m) input-proportional memory
            // rather than constructing an O(m^2) Gram matrix.
            var xDoubleTensor = Tensor<T>.FromMatrix(X).Cast<double>();
            var yDoubleTensor = Tensor<T>.FromVector(y).Cast<double>();
            var xSpan = xDoubleTensor.AsSpan();
            var ySpan = yDoubleTensor.AsSpan();
            var residual = new double[n];
            var colNormSq = new double[m];

            for (int i = 0; i < n; i++)
            {
                double pred = 0.0;
                int rowOffset = i * m;
                for (int j = 0; j < m; j++)
                {
                    double xij = xSpan[rowOffset + j];
                    pred += xij * weights[j];
                    colNormSq[j] += xij * xij;
                }
                residual[i] = ySpan[i] - pred;
            }

            for (int iter = 0; iter < _options.MetaLearnerMaxIterations; iter++)
            {
                double maxChange = 0.0;

                for (int j = 0; j < m; j++)
                {
                    double sumXjSq = colNormSq[j];
                    double oldWeight = weights[j];
                    double newWeight;
                    if (sumXjSq == 0.0)
                    {
                        newWeight = 0.0;
                    }
                    else
                    {
                        double dotResidual = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            dotResidual += xSpan[i * m + j] * residual[i];
                        }

                        double rho = dotResidual + sumXjSq * oldWeight;
                        if (rho < negLambdaN)
                        {
                            newWeight = (rho + lambdaN) / sumXjSq;
                        }
                        else if (rho > lambdaN)
                        {
                            newWeight = (rho - lambdaN) / sumXjSq;
                        }
                        else
                        {
                            newWeight = 0.0;
                        }
                    }

                    double delta = newWeight - oldWeight;
                    if (delta != 0.0)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            residual[i] -= delta * xSpan[i * m + j];
                        }
                        weights[j] = newWeight;
                    }

                    double change = Math.Abs(delta);
                    if (change > maxChange)
                    {
                        maxChange = change;
                    }
                }

                if (maxChange < tolerance)
                {
                    break;
                }
            }
        }

        _metaWeights = Vector<T>.Wrap(Array.ConvertAll(weights, NumOps.FromDouble));
        _metaIntercept = NumOps.Zero;
    }

    /// <summary>
    /// Simple matrix inversion using Gaussian elimination.
    /// </summary>
    private Matrix<T> InvertMatrix(Matrix<T> A)
    {
        T epsilon = NumOps.FromDouble(1e-10);
        return RegressionEngineOps2.GaussJordanInverse(A, epsilon);
    }

    /// <inheritdoc/>
    protected override T PredictSingle(Vector<T> input)
    {
        var matrix = RegressionEngineOps2.AsRowMatrix(input);

        var result = Predict(matrix);
        return result[0];
    }

    /// <inheritdoc/>
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y)
    {
        Train(x, y);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumBaseModels", _baseModels.Count },
                { "MetaLearnerType", _options.MetaLearnerType.ToString() },
                { "NumFolds", _options.NumFolds },
                { "NumFeatures", _numFeatures }
            }
        };
    }

    /// <summary>
    /// SuperLearner is an ensemble that doesn't support optimizer parameter injection.
    /// </summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector and anything pairing the two by
    /// length saw parameters the model claimed not to have.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    /// <summary>
    /// Returns all features since the ensemble uses sub-models on all features.
    /// </summary>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        return Enumerable.Range(0, _numFeatures > 0 ? _numFeatures : 0);
    }

    /// <inheritdoc/>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new SuperLearner<T>(_baseModels, _options, Regularization);
    }
}
