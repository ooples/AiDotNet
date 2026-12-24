using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Regression.MixedEffects;

namespace AiDotNet.Regression;

/// <summary>
/// Mixed-Effects (Hierarchical/Multilevel) Linear Model for clustered and hierarchical data.
/// </summary>
/// <remarks>
/// <para>
/// Mixed-effects models combine fixed effects (population-level patterns) with random effects
/// (group-level variations). They properly account for the correlation structure in hierarchical
/// data, providing correct inference when observations are not independent.
/// </para>
/// <para>
/// <b>For Beginners:</b> Use this model when your data has groups or clusters:
///
/// <b>Model structure:</b>
/// y_ij = X_ij * β + Z_ij * u_j + ε_ij
///
/// Where:
/// - y_ij: Outcome for observation i in group j
/// - X_ij * β: Fixed effects (same for everyone)
/// - Z_ij * u_j: Random effects (vary by group)
/// - ε_ij: Residual error
///
/// <b>Example - Student test scores:</b>
/// score = study_hours * β + (school_intercept + study_hours * school_slope) + error
///
/// Fixed effects tell you: "On average, each study hour adds β points"
/// Random effects tell you: "School 1 starts 5 points higher, School 2 has steeper study benefit"
///
/// <b>Key outputs:</b>
/// - Fixed effect coefficients and their standard errors
/// - Random effect predictions (BLUPs) for each group
/// - Variance components showing how much groups vary
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a mixed-effects model for hierarchical/clustered data
/// var options = new MixedEffectsModelOptions();
///
/// // Prepare training data: 6 samples with 2 fixed-effect features
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with fixed and random effects estimation
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new MixedEffectsModel&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Linear Mixed Models for Longitudinal Data", "https://doi.org/10.1007/b98969")]
public partial class MixedEffectsModel<T> : NonLinearRegressionBase<T>
{
    /// <summary>
    /// Fixed effect coefficients.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _fixedEffects;

    /// <summary>
    /// Random effect predictions (BLUPs) for each group.
    /// </summary>
    private Dictionary<int, Vector<T>>? _randomEffects;

    /// <summary>
    /// Variance of random effects.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _randomEffectVariance;

    /// <summary>
    /// Residual variance.
    /// </summary>
    private T _residualVariance;

    /// <summary>
    /// Standard errors of fixed effects.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _fixedEffectStdErrors;

    /// <summary>
    /// Group indices for training data.
    /// </summary>
    private int[]? _groupIndices;

    /// <summary>
    /// Feature means for centering.
    /// </summary>
    private Vector<T>? _featureMeans;

    /// <summary>
    /// Number of features.
    /// </summary>
    private int _numFeatures;

    /// <summary>
    /// Number of random effect dimensions.
    /// </summary>
    private int _numRandomEffects;

    /// <summary>
    /// Configuration options.
    /// </summary>
    private readonly MixedEffectsModelOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Random number generator.
    /// </summary>
    private readonly Random _random;

    /// <summary>
    /// Initializes a new instance of Mixed-Effects Model.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    /// <param name="regularization">
    /// The penalty on the fixed effects except the intercept, or null for none. The variance components are estimated
    /// without it. None, L1, L2 and Elastic Net are supported.
    /// </param>
    public MixedEffectsModel(MixedEffectsModelOptions? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(null, regularization)
    {
        _options = options ?? new MixedEffectsModelOptions();
        _residualVariance = NumOps.One;
        _random = _options.Seed.HasValue ? RandomHelper.CreateSeededRandom(_options.Seed.Value) : RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Trains the mixed-effects model with explicit group indicators.
    /// </summary>
    /// <param name="x">Feature matrix (fixed-effect columns only).</param>
    /// <param name="y">Target values.</param>
    /// <param name="groupIndices">Group indicator for each observation.</param>
    /// <remarks>
    /// Fits y_g = X_g beta + Z_g u_g + e_g by EM, maximizing the restricted likelihood (REML) or the likelihood (ML)
    /// per <see cref="MixedEffectsModelOptions.OptimizationMethod"/>; see <see cref="LinearMixedModelEm{T}"/> for the
    /// algorithm. Groups with fewer than <see cref="MixedEffectsModelOptions.MinObservationsPerGroup"/> rows enter the
    /// fixed-effects fit but get no random effect.
    /// </remarks>
    public void Train(Matrix<T> x, Vector<T> y, int[] groupIndices)
    {
        TrainCore(x, y, groupIndices);
    }

    private void TrainCore(Matrix<T> x, Vector<T> y, int[]? groupIndices)
    {
        if (groupIndices is not null && groupIndices.Length != x.Rows)
        {
            throw new ArgumentException($"groupIndices has {groupIndices.Length} entries for {x.Rows} rows.", nameof(groupIndices));
        }

        var (l1, l2) = RegressionBase<T>.PenaltyOf(Regularization, GetType().Name);
        _numFeatures = x.Columns;
        _groupIndices = groupIndices;

        // Center features if requested
        if (_options.CenterFeatures)
        {
            x = CenterFeatures(x);
        }

        // Without group memberships there is nothing to attach a random effect to: the model is its fixed part.
        _numRandomEffects = groupIndices is null ? 0 : _options.IncludeRandomIntercept ? 1 : 0;
        if (groupIndices is not null && _options.IncludeRandomSlopes)
        {
            var slopeFeatures = _options.RandomSlopeFeatures ?? Enumerable.Range(0, _numFeatures).ToArray();
            _numRandomEffects += slopeFeatures.Length;
        }

        int q = _numRandomEffects;
        var design = FixedDesign(x);
        var (blocks, uniqueGroups) = BuildGroupBlocks(x, y, groupIndices);

        // Start from least squares, its residual variance split evenly between the residual and the random effects
        // (EM never leaves a zero variance, so the start must be positive).
        var ols = new AiDotNet.DecompositionMethods.MatrixDecomposition.SvdDecomposition<T>(design).Solve(y);
        var olsResidual = Engine.Subtract(y, Engine.MatrixVectorMultiply(design, ols));
        T half = NumOps.Divide(Engine.DotProduct(olsResidual, olsResidual), NumOps.FromDouble(2.0 * Math.Max(1, x.Rows - design.Columns)));
        if (!NumOps.GreaterThan(half, NumOps.Zero))
        {
            half = NumOps.FromDouble(1e-8);
        }

        var startD = Matrix<T>.CreateDiagonal(Engine.Fill(q, NumOps.Divide(half, NumOps.FromDouble(Math.Max(1, q)))));
        var form = _options.CovarianceStructure switch
        {
            MixedEffectsCovarianceStructure.Identity => MixedModelCovarianceForm.Identity,
            MixedEffectsCovarianceStructure.Diagonal => MixedModelCovarianceForm.Diagonal,
            MixedEffectsCovarianceStructure.CompoundSymmetry => MixedModelCovarianceForm.CompoundSymmetry,
            _ => MixedModelCovarianceForm.Unstructured
        };

        var fit = LinearMixedModelEm<T>.Fit(
            blocks, design.Columns, q, _options.OptimizationMethod == MixedEffectsOptimization.REML, form,
            estimateSigma2: true, half, startD, _options.MaxIterations, _options.Tolerance);
        fit = LinearMixedModelEm<T>.Penalize(
            blocks, fit, _options.OptimizationMethod == MixedEffectsOptimization.REML, intercept: 0, l1, l2);

        // Store results
        _fixedEffects = fit.Beta;
        _residualVariance = fit.Sigma2;
        _randomEffectVariance = fit.D;
        _randomEffects = new Dictionary<int, Vector<T>>();
        for (int g = 0; g < uniqueGroups.Length; g++)
        {
            if (blocks[g].HasRandomEffects)
            {
                _randomEffects[uniqueGroups[g]] = fit.Blups[g];
            }
        }

        if (l1 > 0.0)
        {
            _fixedEffectStdErrors = null;
            return;
        }

        // Standard errors of the generalized-least-squares fixed effects. GetFixedEffects reports the intercept for the
        // caller's (uncentered) features, b0 - sum_j b_j mean_j = a' beta with a = [1, -mean_1, ..., -mean_p], so its
        // standard error is sqrt(a' C a); the slopes' are unchanged by centering.
        var covariance = fit.BetaCovariance;
        if (_options.UseRobustStandardErrors)
        {
            covariance = LinearMixedModelEm<T>.RobustCovariance(groupIndices is null ? SingleRows(design, y) : blocks, fit);
        }

        _fixedEffectStdErrors = Engine.Sqrt(covariance.Diagonal());
        if (_options.CenterFeatures && _featureMeans is not null && _numFeatures > 0
            && covariance.Rows == _numFeatures + 1 && _fixedEffectStdErrors.Length == _numFeatures + 1)
        {
            var a = Vector<T>.Concatenate(new[]
            {
                Vector<T>.CreateDefault(1, NumOps.One),
                Engine.Multiply(_featureMeans.GetSubVector(0, _numFeatures), NumOps.FromDouble(-1.0))
            });
            T interceptVariance = Engine.DotProduct(a, Engine.MatrixVectorMultiply(covariance, a));
            var standardErrors = new Vector<T>(_fixedEffectStdErrors);
            standardErrors[0] = NumOps.Sqrt(interceptVariance);
            _fixedEffectStdErrors = standardErrors;
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// With <see cref="MixedEffectsModelOptions.GroupColumnIndex"/> set, that column of <paramref name="x"/> holds each
    /// row's group and the other columns are the fixed effects. Without it the model has no group memberships, so it
    /// has no random effects and fits its fixed part alone.
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        var (features, groups) = SplitGroupColumn(x);
        TrainCore(features, y, groups);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// With <see cref="MixedEffectsModelOptions.GroupColumnIndex"/> set, each row's group is read from that column and
    /// its random effects are added (a group not seen in training gets none); otherwise the prediction is the fixed part.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        var (features, groups) = SplitGroupColumn(input);
        return Predict(features, groups);
    }

    /// <summary>
    /// Splits off the group column named by <see cref="MixedEffectsModelOptions.GroupColumnIndex"/>.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Reads one group label per row and converts it to an integer id; no arithmetic to vectorize.")]
    private (Matrix<T> Features, int[]? Groups) SplitGroupColumn(Matrix<T> x)
    {
        if (_options.GroupColumnIndex is not int column)
        {
            return (x, null);
        }

        if (column < 0 || column >= x.Columns)
        {
            throw new ArgumentException($"GroupColumnIndex {column} is outside the {x.Columns} input columns.");
        }

        var groups = new int[x.Rows];
        for (int i = 0; i < x.Rows; i++)
        {
            double label = NumOps.ToDouble(x[i, column]);
            if (label != Math.Round(label))
            {
                throw new ArgumentException($"Row {i} has group label {label}; group labels must be whole numbers.");
            }

            groups[i] = (int)label;
        }

        var keep = Enumerable.Range(0, x.Columns).Where(j => j != column).ToArray();
        var features = keep.Length == 0 || x.Rows == 0
            ? new Matrix<T>(x.Rows, keep.Length)
            : Engine.TensorConcatenate(
                keep.Select(j => new Tensor<T>(new[] { x.Rows, 1 }, Engine.GetColumn(x, j))).ToArray(), 1).ToMatrix();
        return (features, groups);
    }
    /// <summary>
    /// Predicts values for input samples with known group memberships.
    /// </summary>
    /// <param name="input">Input feature matrix.</param>
    /// <param name="groupIndices">Group indicator for each observation (null for population-level prediction).</param>
    /// <returns>Vector of predictions.</returns>
    public Vector<T> Predict(Matrix<T> input, int[]? groupIndices)
    {
        if (_fixedEffects == null)
        {
            throw new InvalidOperationException("Model must be trained before prediction.");
        }

        // Center features if we centered during training
        if (_options.CenterFeatures && _featureMeans != null)
        {
            input = CenterFeaturesForPrediction(input);
        }

        // Fixed effects prediction (intercept first), plus random effects where the group is known
        var result = FixedPredictions(input, _fixedEffects);
        if (groupIndices != null && _randomEffects != null)
        {
            result = Engine.Add(result, RandomEffectContributions(input, groupIndices, _randomEffects));
        }

        return result;
    }

    /// <summary>
    /// Gets the fixed effect coefficients.
    /// </summary>
    /// <returns>Array of fixed effect coefficients (intercept first), in the units of the caller's features.</returns>
    /// <remarks>
    /// With <see cref="MixedEffectsModelOptions.CenterFeatures"/> the model is fitted on centered features; the slopes are
    /// unchanged by centering and the intercept is mapped back to the caller's features, b0 - sum_j b_j mean_j, so it is
    /// the value statsmodels' MixedLM (and <c>LinearMixedModel</c>) report.
    /// </remarks>
    public Vector<T> GetFixedEffects()
    {
        if (_fixedEffects is null)
        {
            return new Vector<T>(0);
        }

        if (!_options.CenterFeatures || _featureMeans is null || _fixedEffects.Length < _numFeatures + 1 || _numFeatures == 0)
        {
            return _fixedEffects;
        }

        var slopes = _fixedEffects.GetSubVector(1, _numFeatures);
        T shift = Engine.DotProduct(slopes, _featureMeans.GetSubVector(0, _numFeatures));
        var result = new Vector<T>(_fixedEffects);
        result[0] = NumOps.Subtract(_fixedEffects[0], shift);
        return result;
    }

    /// <summary>
    /// Gets the standard errors of fixed effects.
    /// </summary>
    /// <returns>Vector of standard errors. With an L2 penalty they are those of the penalized estimates.</returns>
    /// <exception cref="InvalidOperationException">
    /// The model was trained with an L1 penalty. It sets coefficients to exactly zero, and estimates like that have no
    /// standard errors of this kind.
    /// </exception>
    public Vector<T> GetFixedEffectStandardErrors()
    {
        if (_fixedEffects is not null && _fixedEffectStdErrors is null)
        {
            throw new InvalidOperationException(
                "Fixed effects that were estimated with an L1 penalty have no standard errors. Train without it, or with L2.");
        }

        return _fixedEffectStdErrors ?? new Vector<T>(0);
    }

    /// <summary>
    /// Gets the random effects (BLUPs) for each group.
    /// </summary>
    /// <returns>Dictionary mapping group ID to random effect values.</returns>
    public Dictionary<int, Vector<T>> GetRandomEffects()
    {
        return _randomEffects ?? new Dictionary<int, Vector<T>>();
    }

    /// <summary>
    /// Gets the residual variance.
    /// </summary>
    public T ResidualVariance => _residualVariance;

    /// <summary>
    /// Gets the random effect variance-covariance matrix.
    /// </summary>
    /// <returns>Variance-covariance matrix of random effects.</returns>
    public Matrix<T>? GetRandomEffectVariance()
    {
        return _randomEffectVariance;
    }

    /// <summary>
    /// Computes the intraclass correlation coefficient (ICC).
    /// </summary>
    /// <returns>ICC value between 0 and 1.</returns>
    /// <remarks>
    /// ICC measures what proportion of total variance is attributable to between-group differences.
    /// Higher ICC means groups are more different from each other.
    /// </remarks>
    public T ComputeICC()
    {
        if (_randomEffectVariance == null || _randomEffectVariance.Rows == 0)
        {
            return NumOps.Zero;
        }

        // For simple random intercept model: ICC = var(intercept) / (var(intercept) + var(residual))
        T interceptVar = _randomEffectVariance[0, 0];
        return NumOps.Divide(interceptVar, NumOps.Add(interceptVar, _residualVariance));
    }

    /// <summary>
    /// Gets the log-likelihood of the model.
    /// </summary>
    /// <param name="x">Feature matrix.</param>
    /// <param name="y">Target values.</param>
    /// <param name="groupIndices">Group indicators.</param>
    /// <returns>Log-likelihood value.</returns>
    public T GetLogLikelihood(Matrix<T> x, Vector<T> y, int[] groupIndices)
    {
        if (_fixedEffects == null)
        {
            return NumOps.MinValue;
        }

        if (groupIndices is null || groupIndices.Length != x.Rows || y.Length != x.Rows)
        {
            throw new ArgumentException("x, y and groupIndices must describe the same rows.");
        }

        // The marginal likelihood p(y) = integral of p(y | u) p(u) du that REML / ML maximize (and AIC, BIC and
        // likelihood-ratio tests need): log N(y | X beta, Z D Z' + sigma2 I) per group, plus the REML term for the
        // integrated fixed effects, at the fitted variance components. On the training data it is the maximized
        // (restricted) log-likelihood, statsmodels MixedLM's llf. The conditional density p(y | u-hat) given the BLUPs,
        // returned before, omitted the random-effect density and the marginal covariance.
        var features = _options.CenterFeatures && _featureMeans != null ? CenterFeaturesForPrediction(x) : x;
        // A group that had a random effect in training keeps it however few of its rows are evaluated (the
        // MinObservationsPerGroup rule decides eligibility for fitting, not for evaluating the fitted model).
        var fittedGroups = _randomEffects is null ? null : new HashSet<int>(_randomEffects.Keys);
        var (blocks, _) = BuildGroupBlocks(features, y, groupIndices, fittedGroups);
        int q = _numRandomEffects;
        var d = _randomEffectVariance is not null && _randomEffectVariance.Rows == q
            ? _randomEffectVariance
            : new Matrix<T>(q, q);
        return LinearMixedModelEm<T>.LogLikelihood(blocks, _numFeatures + 1, q,
            _options.OptimizationMethod == MixedEffectsOptimization.REML, _residualVariance, d, _fixedEffects);
    }

    /// <summary>
    /// Centers features and stores means.
    /// </summary>
    private Matrix<T> CenterFeatures(Matrix<T> x)
    {
        if (x.Rows == 0 || x.Columns == 0)
        {
            _featureMeans = new Vector<T>(x.Columns);
            return new Matrix<T>(x.Rows, x.Columns);
        }

        var xTensor = Tensor<T>.FromMatrix(x);
        var meanRow = Engine.TensorDivideScalar(
            Engine.ReduceSum(xTensor, new[] { 0 }, keepDims: true), NumOps.FromDouble(x.Rows));
        _featureMeans = meanRow.Reshape(new[] { x.Columns }).ToVector();
        return Engine.TensorSubtract(xTensor, Engine.TensorBroadcastTo(meanRow, new[] { x.Rows, x.Columns })).ToMatrix();
    }

    /// <summary>
    /// Centers features using stored means.
    /// </summary>
    private Matrix<T> CenterFeaturesForPrediction(Matrix<T> x)
    {
        if (_featureMeans is null)
        {
            throw new InvalidOperationException("Feature means not computed. Model must be trained first.");
        }

        if (x.Rows == 0 || x.Columns == 0)
        {
            return new Matrix<T>(x.Rows, x.Columns);
        }

        var meanRow = new Tensor<T>(new[] { 1, x.Columns }, _featureMeans.GetSubVector(0, x.Columns));
        return Engine.TensorSubtract(
            Tensor<T>.FromMatrix(x), Engine.TensorBroadcastTo(meanRow, new[] { x.Rows, x.Columns })).ToMatrix();
    }

    /// <summary>
    /// The per-group blocks (fixed design, random design, targets) of the mixed model, in ascending group order. Without
    /// group memberships all rows form one block without random effects.
    /// </summary>
    private (List<MixedModelGroup<T>> Blocks, int[] Groups) BuildGroupBlocks(Matrix<T> x, Vector<T> y, int[]? groupIndices,
        ISet<int>? fittedGroups = null)
    {
        int q = _numRandomEffects;
        var design = FixedDesign(x);
        var uniqueGroups = groupIndices is null ? new[] { 0 } : groupIndices.Distinct().OrderBy(g => g).ToArray();
        var blocks = new List<MixedModelGroup<T>>(uniqueGroups.Length);
        foreach (var group in uniqueGroups)
        {
            int[] rows = groupIndices is null ? Enumerable.Range(0, x.Rows).ToArray() : GetGroupObservations(groupIndices, group);
            bool hasEffects = groupIndices is not null && q > 0
                && (rows.Length >= _options.MinObservationsPerGroup || (fittedGroups?.Contains(group) ?? false));
            var z = hasEffects ? BuildRandomEffectDesignMatrix(x, rows) : new Matrix<T>(rows.Length, q);
            blocks.Add(new MixedModelGroup<T>(design.GetRows(rows), z, RegressionEngineOps.Gather(y, rows), hasEffects));
        }

        return (blocks, uniqueGroups);
    }

    // Without groups the rows are the independent units of the robust standard errors.
    private static IEnumerable<MixedModelGroup<T>> SingleRows(Matrix<T> design, Vector<T> y)
    {
        for (int row = 0; row < design.Rows; row++)
        {
            yield return new MixedModelGroup<T>(design.GetRows(new[] { row }), new Matrix<T>(1, 0), y.GetSubVector(row, 1), hasRandomEffects: false);
        }
    }

    /// <summary>
    /// Builds the random effect design matrix for a group.
    /// </summary>
    private Matrix<T> BuildRandomEffectDesignMatrix(Matrix<T> xData, int[] groupObs)
    {
        int rows = groupObs.Length;
        var columns = new List<Vector<T>>(_numRandomEffects);
        var groupRows = xData.GetRows(groupObs);

        if (_options.IncludeRandomIntercept)
        {
            columns.Add(Engine.Fill(rows, NumOps.One));
        }

        if (_options.IncludeRandomSlopes)
        {
            var slopeFeatures = _options.RandomSlopeFeatures ?? Enumerable.Range(0, _numFeatures).ToArray();
            foreach (int f in slopeFeatures)
            {
                columns.Add(Engine.GetColumn(groupRows, f));
            }
        }

        // Any columns past the configured effects stay zero
        while (columns.Count < _numRandomEffects)
        {
            columns.Add(new Vector<T>(rows));
        }

        if (rows == 0 || columns.Count == 0)
        {
            return new Matrix<T>(rows, _numRandomEffects);
        }

        return Engine.TensorConcatenate(
            columns.Take(_numRandomEffects).Select(column => new Tensor<T>(new[] { rows, 1 }, column)).ToArray(), 1).ToMatrix();
    }

    /// <summary>
    /// The fixed-effects design: an intercept column of ones followed by the first numFeatures columns.
    /// </summary>
    private Matrix<T> FixedDesign(Matrix<T> xData)
    {
        var features = xData.Columns == _numFeatures ? xData : xData.GetSubMatrix(0, 0, xData.Rows, _numFeatures);
        return features.AddConstantColumn(NumOps.One);
    }

    /// <summary>
    /// beta[0] + x[i, :numFeatures] * beta[1..] for every row.
    /// </summary>
    private Vector<T> FixedPredictions(Matrix<T> xData, Vector<T> beta)
    {
        if (xData.Rows == 0)
        {
            return new Vector<T>(0);
        }

        return Engine.MatrixVectorMultiply(FixedDesign(xData), beta.GetSubVector(0, _numFeatures + 1));
    }

    /// <summary>
    /// Z_g u_g for every observation whose group has random effects in <paramref name="u"/> (0 elsewhere).
    /// </summary>
    private Vector<T> RandomEffectContributions(Matrix<T> xData, int[] groupIndices, Dictionary<int, Vector<T>> u)
    {
        int n = xData.Rows;
        var rowsByGroup = new Dictionary<int, List<int>>();
        for (int i = 0; i < n; i++)
        {
            int group = groupIndices[i];
            if (!u.ContainsKey(group))
            {
                continue;
            }

            if (!rowsByGroup.TryGetValue(group, out var rows))
            {
                rows = new List<int>();
                rowsByGroup[group] = rows;
            }

            rows.Add(i);
        }

        var allRows = new List<int>(n);
        var contributions = new List<Vector<T>>(rowsByGroup.Count);
        foreach (var entry in rowsByGroup)
        {
            int[] rows = entry.Value.ToArray();
            var Z = BuildRandomEffectDesignMatrix(xData, rows);
            contributions.Add(_numRandomEffects == 0
                ? new Vector<T>(rows.Length)
                : Engine.MatrixVectorMultiply(Z, u[entry.Key].GetSubVector(0, _numRandomEffects)));
            allRows.AddRange(rows);
        }

        var result = Engine.FillZero<T>(n);
        if (allRows.Count == 0)
        {
            return result;
        }

        return Engine.TensorScatterAdd(
            Tensor<T>.FromVector(result),
            new Tensor<int>(allRows.ToArray(), new[] { allRows.Count }),
            Tensor<T>.FromVector(Vector<T>.Concatenate(contributions)),
            0).ToVector();
    }

    /// <summary>
    /// Gets observation indices for a group.
    /// </summary>
    private int[] GetGroupObservations(int[] groupIndices, int group)
    {
        return Enumerable.Range(0, groupIndices.Length)
            .Where(i => groupIndices[i] == group)
            .ToArray();
    }

    /// <inheritdoc/>
    protected override T PredictSingle(Vector<T> input)
    {
        return Predict(new Tensor<T>(new[] { 1, input.Length }, input).ToMatrix())[0];
    }
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumFeatures", _numFeatures },
                { "NumRandomEffects", _numRandomEffects },
                { "IncludeRandomIntercept", _options.IncludeRandomIntercept },
                { "IncludeRandomSlopes", _options.IncludeRandomSlopes },
                { "OptimizationMethod", _options.OptimizationMethod.ToString() },
                { "ICC", (object)NumOps.ToDouble(ComputeICC()) }
            }
        };
    }

    /// <summary>
    /// MixedEffects doesn't support optimizer parameter injection.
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
    /// Returns all features used by the model.
    /// </summary>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        int columns = _numFeatures + (_options.GroupColumnIndex.HasValue ? 1 : 0);
        return Enumerable.Range(0, columns);
    }

    /// <inheritdoc/>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new MixedEffectsModel<T>(_options, Regularization);
    }

    /// <inheritdoc/>
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y)
    {
        Train(x, y);
    }
}
