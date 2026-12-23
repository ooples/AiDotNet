using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;

using AiDotNet.Models.Parameters;

namespace AiDotNet.CausalInference;

/// <summary>
/// Implements Propensity Score Matching for causal effect estimation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Propensity Score Matching (PSM) estimates treatment effects by matching treated individuals
/// to control individuals with similar propensity scores (probability of treatment).
/// </para>
/// <para>
/// <b>For Beginners:</b> PSM works by finding "twins" - pairs of people who were equally
/// likely to be treated but one actually was and one wasn't. By comparing these matched
/// pairs, we can estimate the causal effect of treatment.
///
/// How it works:
/// 1. Estimate propensity scores (probability of treatment for each person)
/// 2. For each treated person, find a control person with the most similar propensity score
/// 3. Compare outcomes between matched pairs
/// 4. Average the differences to get the treatment effect
///
/// The key insight: If two people have the same propensity score, the "assignment"
/// of treatment is essentially random between them. This mimics a randomized experiment.
///
/// Example - Job Training Study:
/// - Person A: propensity=0.7, treated=yes, salary=$50,000
/// - Person B: propensity=0.7, treated=no, salary=$45,000
/// - Estimated effect: $50,000 - $45,000 = $5,000
///
/// Advantages:
/// - Intuitive and easy to explain
/// - Creates a matched sample that looks like a mini experiment
/// - Can visually verify match quality
///
/// Limitations:
/// - Discards unmatched observations
/// - Sensitive to match quality
/// - Only adjusts for measured confounders
///
/// References:
/// - Rosenbaum &amp; Rubin (1983). "The Central Role of the Propensity Score"
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var covariates = new Matrix&lt;double&gt;(new double[,]
/// {
///     { 45, 1 }, { 52, 0 }, { 38, 1 }, { 61, 0 }, { 47, 1 }, { 55, 0 }
/// });
/// var treatment = new Vector&lt;int&gt;(new int[] { 0, 1, 0, 1, 0, 1 });   // who was treated
/// var outcome = new Vector&lt;double&gt;(new double[] { 3.1, 7.2, 2.8, 8.0, 3.4, 7.6 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new PropensityScoreMatching&lt;double&gt;())
///     .Build(covariates, treatment, outcome);
///
/// var (att, se) = result.EstimateATT(covariates, treatment, outcome);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("The Central Role of the Propensity Score in Observational Studies for Causal Effects", "https://doi.org/10.1093/biomet/70.1.41")]
public partial class PropensityScoreMatching<T> : CausalModelBase<T>
{

    /// <inheritdoc />
    /// <remarks>The propensity-score coefficients, and the same off-by-one fix as CausalForest.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VectorFieldParameterSource<T>(
            () => _propensityCoefficients,
            value =>
            {
                _propensityCoefficients = value;
                NumFeatures = value.Length - 1;
            }));
    }
    /// <summary>
    /// Stores the logistic regression coefficients for propensity score estimation.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _propensityCoefficients;

    /// <summary>
    /// The largest allowed difference of a match, in standard deviations of the logit of the propensity score; null allows any.
    /// </summary>
    private double? _caliper;

    /// <summary>
    /// Whether to use replacement in matching.
    /// </summary>
    private bool _withReplacement;

    /// <summary>
    /// Number of matches per treated individual.
    /// </summary>
    private int _matchRatio;

    /// <summary>
    /// Draws the order in which matching without replacement serves the units. Drawn once, so that every call matches alike.
    /// </summary>
    private int _orderSeed;

    /// <summary>
    /// Cached treatment vector from fitting.
    /// </summary>
    [Scratch]
    private Vector<int>? _cachedTreatment;

    /// <summary>
    /// Cached outcome vector from fitting.
    /// </summary>
    [Scratch]
    private Vector<T>? _cachedOutcome;

    /// <summary>
    /// Cached feature matrix from fitting.
    /// </summary>
    [Scratch]
    private Matrix<T>? _cachedFeatures;

    /// <summary>
    /// Gets the model type.
    /// </summary>

    /// <summary>
    /// Initializes a new instance of the PropensityScoreMatching class.
    /// </summary>
    /// <param name="caliper">
    /// The largest allowed difference between two matched units, in standard deviations of the logit of the propensity score
    /// (the root of the mean variance of the two groups); 0.2 is a common choice (Austin 2011). Units without a match that
    /// close are left out. Default is null, no limit, as in DoWhy.
    /// </param>
    /// <param name="withReplacement">Whether a control can be matched to multiple treated. Default is true.</param>
    /// <param name="matchRatio">Number of controls to match per treated. Default is 1.</param>
    /// <param name="seed">Random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Parameters control how strict matching is:
    ///
    /// - caliper: How similar propensity scores must be. Smaller = stricter matching.
    ///   If caliper=0.2, pairs further apart than a fifth of the usual spread don't match.
    ///
    /// - withReplacement: If true, one control can match multiple treated individuals.
    ///   Useful when treated outnumber controls, but reduces effective sample size.
    ///
    /// - matchRatio: Number of controls per treated. More matches = less variance but
    ///   potentially worse match quality.
    ///
    /// Usage:
    /// <code>
    /// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
    /// var outcome = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
    /// var treatment = new Vector&lt;int&gt;(new int[] { 0, 1, 0, 1 });   // who was treated
    /// var psm = new PropensityScoreMatching&lt;double&gt;(caliper: 0.2, matchRatio: 2);
    /// var (ate, se) = psm.EstimateATE(features, treatment, outcome);
    /// </code>
    /// </para>
    /// </remarks>
    public PropensityScoreMatching(
        double? caliper = null,
        bool withReplacement = true,
        int matchRatio = 1,
        int? seed = null)
        : base(seed)
    {
        if (caliper is { } width && !(width > 0))
        {
            throw new ArgumentOutOfRangeException(nameof(caliper),
                "Caliper must be positive. A negative caliper would prevent any matches.");
        }

        if (matchRatio < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(matchRatio),
                "Match ratio must be at least 1.");
        }

        _caliper = caliper;
        _withReplacement = withReplacement;
        _matchRatio = matchRatio;
        _orderSeed = seed ?? RandomHelper.CreateSecureRandom().Next();
    }

    /// <summary>
    /// Fits the propensity score model to the data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This step learns how to predict treatment assignment from covariates.
    /// The fitted model is then used to calculate propensity scores for matching.
    /// </para>
    /// </remarks>
    public void Fit(Matrix<T> x, Vector<int> treatment)
    {
        ValidateAssignment(x, treatment);
        NumFeatures = x.Columns;

        // Fit logistic regression for propensity scores
        _propensityCoefficients = FitLogisticRegression(x, treatment);

        // Cache data for later predictions
        _cachedFeatures = x;
        _cachedTreatment = treatment;
        _cachedOutcome = null; // Clear stale outcomes from prior fits

        IsFitted = true;
    }

    /// <summary>
    /// Fits the causal model using the ICausalModel interface signature.
    /// </summary>
    /// <param name="features">The feature matrix (covariates).</param>
    /// <param name="treatment">Treatment indicators as generic type (0 or 1).</param>
    /// <param name="outcome">The outcome variable.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method converts the generic treatment vector to integer format
    /// and fits the propensity score model. The outcome is cached for predictions.
    /// </para>
    /// </remarks>
    public override void Fit(Matrix<T> features, Vector<T> treatment, Vector<T> outcome)
    {
        // Convert treatment vector to int with validation
        var treatmentInt = RoundBinaryTreatment(treatment);

        // Validate outcome alignment before caching
        if (features.Rows != outcome.Length)
        {
            throw new ArgumentException(
                $"Number of samples in X ({features.Rows}) must match number of outcomes ({outcome.Length}).",
                nameof(outcome));
        }

        // Call the original fit method first (this clears _cachedOutcome for fresh fits)
        Fit(features, treatmentInt);

        // Cache outcome AFTER the base Fit call, since Fit(x, treatment) nulls _cachedOutcome
        _cachedOutcome = outcome;
    }

    /// <summary>
    /// Estimates treatment effects for individuals using matched pairs.
    /// </summary>
    /// <param name="features">The feature matrix for which to estimate effects.</param>
    /// <returns>A vector of estimated treatment effects.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Propensity Score Matching doesn't directly model heterogeneous effects.
    /// For each individual, we return the average treatment effect estimated from the training data.
    /// For personalized predictions, consider CausalForest or DoublyRobustEstimator.
    /// </para>
    /// </remarks>
    public override Vector<T> EstimateTreatmentEffect(Matrix<T> features)
    {
        EnsureFitted();

        if (_cachedFeatures is null || _cachedTreatment is null || _cachedOutcome is null)
        {
            throw new InvalidOperationException(
                "Model must be fitted with outcome data to estimate treatment effects. " +
                "Use Fit(features, treatment, outcome) instead of Fit(features, treatment).");
        }

        // PSM doesn't naturally produce heterogeneous effects
        // We return the estimated ATE for all individuals
        T ate = EstimateATEInternal(_cachedFeatures, _cachedTreatment, _cachedOutcome);
        return Constant(features.Rows, ate);
    }

    /// <summary>
    /// Predicts outcomes under treatment for the given features.
    /// </summary>
    /// <param name="features">The feature matrix.</param>
    /// <returns>Predicted outcomes if treated.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This estimates what the outcome would be if each individual received treatment.
    /// For PSM, we use the average outcome of treated individuals with similar propensity scores.
    /// </para>
    /// </remarks>
    public override Vector<T> PredictTreated(Matrix<T> features)
    {
        EnsureFitted();

        if (_cachedFeatures is null || _cachedTreatment is null || _cachedOutcome is null)
        {
            throw new InvalidOperationException("Model must be fitted with outcome data for treated predictions.");
        }

        return NearestOutcome(features, _cachedFeatures, _cachedTreatment, _cachedOutcome, 1, "treated");
    }

    /// <summary>
    /// Predicts outcomes under control for the given features.
    /// </summary>
    /// <param name="features">The feature matrix.</param>
    /// <returns>Predicted outcomes if not treated.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This estimates what the outcome would be if each individual did not receive treatment.
    /// For PSM, we use the average outcome of control individuals with similar propensity scores.
    /// </para>
    /// </remarks>
    public override Vector<T> PredictControl(Matrix<T> features)
    {
        EnsureFitted();

        if (_cachedFeatures is null || _cachedTreatment is null || _cachedOutcome is null)
        {
            throw new InvalidOperationException("Model must be fitted with outcome data for control predictions.");
        }

        return NearestOutcome(features, _cachedFeatures, _cachedTreatment, _cachedOutcome, 0, "control");
    }

    /// <summary>The mean outcome of the <c>matchRatio</c> rows of a group with the propensity nearest to each query's.</summary>
    private Vector<T> NearestOutcome(
        Matrix<T> features, Matrix<T> cachedFeatures, Vector<int> cachedTreatment, Vector<T> cachedOutcome,
        int group, string groupName)
    {
        var reference = Score(cachedFeatures, cachedTreatment);
        var query = Score(features, null);
        var groupRows = GroupIndices(cachedTreatment, group).ToArray();
        var (sources, targets) = MatchWithReplacement(
            query, Enumerable.Range(0, features.Rows).ToArray(), reference, groupRows, reference.Width);

        var sum = new T[features.Rows];
        var count = new int[features.Rows];
        for (int row = 0; row < sum.Length; row++) sum[row] = NumOps.Zero;
        for (int k = 0; k < sources.Length; k++)
        {
            count[sources[k]]++;

            // A running mean, which cannot overflow a narrow T.
            T difference = NumOps.Subtract(cachedOutcome[targets[k]], sum[sources[k]]);
            sum[sources[k]] = NumOps.Add(sum[sources[k]], NumOps.Divide(difference, NumOps.FromDouble(count[sources[k]])));
        }

        int unmatched = Array.IndexOf(count, 0);
        if (unmatched >= 0)
            throw new InvalidOperationException($"No {groupName} matches found within caliper {_caliper} for query at index {unmatched}.");
        return new Vector<T>(sum);
    }

    /// <summary>What the units are matched on.</summary>
    /// <param name="Propensity">The propensity scores, whose differences rank the matches.</param>
    /// <param name="Logit">Their logits, which the caliper limits. Taken before the sigmoid, so a score that rounds to 1 keeps its own.</param>
    /// <param name="Width">The largest allowed difference of the logits.</param>
    private readonly record struct Scores(double[] Propensity, double[] Logit, double Width);

    private Scores Score(Matrix<T> x, Vector<int>? treatment)
    {
        var coefficients = _propensityCoefficients ?? throw new InvalidOperationException("Model must be fitted first.");
        var propensity = Doubles(EstimatePropensityScores(x));
        var logit = Doubles(PredictLinear(x, coefficients.GetSubVector(1, x.Columns), coefficients[0]));
        if (_caliper is not { } caliper || treatment is null) return new Scores(propensity, logit, double.PositiveInfinity);

        double variance = 0;
        for (int group = 0; group < 2; group++)
        {
            var values = logit.Where((_, row) => treatment[row] == group).ToArray();
            double mean = values.Average();
            variance += values.Length > 1 ? values.Sum(v => (v - mean) * (v - mean)) / (values.Length - 1) / 2 : 0;
        }

        return new Scores(propensity, logit, caliper * Math.Sqrt(variance));

        double[] Doubles(Vector<T> values) => values.ToArray().Select(NumOps.ToDouble).ToArray();
    }

    /// <summary>
    /// Estimates propensity scores using the fitted model.
    /// </summary>
    protected override Vector<T> EstimatePropensityScoresCore(Matrix<T> x)
    {
        if (_propensityCoefficients is null)
        {
            throw new InvalidOperationException("Model must be fitted first.");
        }

        return PredictPropensityWithCoefficients(x, _propensityCoefficients);
    }

    /// <summary>
    /// Estimates the Average Treatment Effect using matched pairs.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ATE is estimated by:
    /// 1. Computing propensity scores
    /// 2. Matching treated to controls (the ATT) and controls to treated (the ATC) with similar scores
    /// 3. Averaging the two, weighted by how many individuals of each group found a match
    /// </para>
    /// <para>
    /// This is DoWhy's propensity-score matching estimator. Matching only from the treated side estimates the
    /// effect on the treated, which is what <see cref="EstimateATT"/> returns.
    /// </para>
    /// </remarks>
    public override (T estimate, T standardError) EstimateATE(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment);
        }

        ValidateCausalData(x, treatment, outcome);

        T ate = EstimateATEInternal(x, treatment, outcome);
        // Each resample refits the propensity model before matching (issue #2842)
        T se = RefitBootstrapStandardError<PropensityScoreMatching<T>>(
            (model, xB, tB, oB) => model.EstimateATEInternal(xB, tB, oB),
            x, treatment, outcome);

        return (ate, se);
    }

    private T EstimateATEInternal(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        var propensityScores = Score(x, treatment);

        // Treated matched to controls give the ATT, controls matched to treated the ATC; the ATE is their average
        // weighted by the matched units of each group (DoWhy's propensity-score matching estimator).
        var att = MatchedEffect(propensityScores, treatment, outcome, 1);
        var atc = MatchedEffect(propensityScores, treatment, outcome, 0);
        int matchedUnits = att.MatchedUnits + atc.MatchedUnits;
        if (matchedUnits == 0)
        {
            throw new InvalidOperationException(
                $"No matches found within caliper {_caliper}. ATE is undefined. " +
                "Consider relaxing the caliper or adjusting the match ratio.");
        }

        T weighted = NumOps.Add(
            NumOps.Multiply(att.Effect, NumOps.FromDouble(att.MatchedUnits)),
            NumOps.Multiply(atc.Effect, NumOps.FromDouble(atc.MatchedUnits)));
        return NumOps.Divide(weighted, NumOps.FromDouble(matchedUnits));
    }

    /// <summary>The ATT from matching each treated individual to controls.</summary>
    private T EstimateATTInternal(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        var att = MatchedEffect(Score(x, treatment), treatment, outcome, 1);
        if (att.MatchedUnits == 0)
        {
            throw new InvalidOperationException(
                $"No matches found within caliper {_caliper}. ATT is undefined. " +
                "Consider relaxing the caliper or adjusting the match ratio.");
        }

        return att.Effect;
    }

    /// <summary>
    /// Matches each individual of <paramref name="group"/> to the other group and averages, over the matched
    /// individuals, treated outcome minus control outcome (the matches' outcomes averaged first).
    /// </summary>
    private (T Effect, int MatchedUnits, Tensor<T> UnitEffect, Tensor<T> Matched) MatchedEffect(
        Scores propensityScores, Vector<int> treatment, Vector<T> outcome, int group)
    {
        int n = treatment.Length;
        var (sources, targets) = PerformMatching(propensityScores, treatment, group);

        var y = outcome.AsTensor();
        T scale = PeakMagnitude(y);
        var scaled = Engine.TensorDivideScalar(y, scale);
        var zeros = new Tensor<T>(new[] { n });
        var matchSum = Engine.TensorScatterAdd(zeros, sources, Engine.TensorIndexSelect(scaled, targets, 0), 0);
        var matchCount = Engine.TensorScatterAdd(new Tensor<T>(new[] { n }), sources, Engine.TensorOnesLike(Engine.TensorIndexSelect(scaled, targets, 0)), 0);
        var matched = Engine.TensorGreaterThan(matchCount, NumOps.Zero);
        int matchedUnits = Engine.TensorCountNonzero(matched);

        // Own outcome minus the mean matched outcome, signed treated − control
        var safeCount = Engine.TensorWhere(matched, matchCount, Engine.TensorOnesLike(matchCount));
        var difference = Engine.TensorSubtract(scaled, Engine.TensorDivide(matchSum, safeCount));
        if (group == 0)
            difference = Engine.TensorNegate(difference);
        var unitEffect = Engine.TensorMultiplyScalar(Engine.TensorMultiply(matched, difference), scale);

        T effect = matchedUnits == 0
            ? NumOps.Zero
            : NumOps.Divide(Engine.TensorSum(unitEffect), NumOps.FromDouble(matchedUnits));
        return (effect, matchedUnits, unitEffect, matched);
    }

    /// <summary>
    /// Estimates the Average Treatment Effect on the Treated.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each treated person is matched to controls with similar
    /// propensity scores; the ATT is the average, over the matched treated, of their
    /// outcome minus the mean outcome of their matches.
    /// </para>
    /// </remarks>
    public override (T estimate, T standardError) EstimateATT(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment);
        }

        ValidateCausalData(x, treatment, outcome);

        // Matching from treated to controls estimates the effect on the treated
        T att = EstimateATTInternal(x, treatment, outcome);
        T se = RefitBootstrapStandardError<PropensityScoreMatching<T>>(
            (model, xB, tB, oB) => model.EstimateATTInternal(xB, tB, oB),
            x, treatment, outcome);

        return (att, se);
    }

    /// <summary>
    /// Estimates individual treatment effects using matched pairs.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For each matched person, we estimate their individual
    /// effect as the difference between the treated and control outcomes of them and
    /// their match(es); unmatched people get the average effect.
    /// </para>
    /// </remarks>
    public override Vector<T> EstimateCATEPerIndividual(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment);
        }

        ValidateCausalData(x, treatment, outcome);

        var propensityScores = Score(x, treatment);
        var treatedSide = MatchedEffect(propensityScores, treatment, outcome, 1);
        var controlSide = MatchedEffect(propensityScores, treatment, outcome, 0);

        // Average effect for the unmatched
        T avgEffect = EstimateATEInternal(x, treatment, outcome);

        // Individual effects for the matched: each treated against its matched controls, each control against its
        // matched treated (a unit is a source in only one direction, so the two never overlap)
        var matched = Engine.TensorAdd(treatedSide.Matched, controlSide.Matched);
        var individual = Engine.TensorAdd(treatedSide.UnitEffect, controlSide.UnitEffect);
        return Engine.TensorWhere(matched, individual, Tensor<T>.CreateDefault(new[] { x.Rows }, avgEffect)).ToVector();
    }

    /// <summary>
    /// Predicts treatment effects for new individuals.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> PSM doesn't directly model heterogeneous effects, so this
    /// returns the overall ATE for all individuals. For personalized predictions,
    /// consider using CausalForest or DoublyRobustEstimator.
    /// </para>
    /// </remarks>
    public override Vector<T> PredictTreatmentEffect(Matrix<T> x)
    {
        EnsureFitted();

        if (_cachedFeatures is null || _cachedTreatment is null || _cachedOutcome is null)
        {
            throw new InvalidOperationException(
                "Model must be fitted with outcome data to predict treatment effects. " +
                "Use Fit(features, treatment, outcome) instead of Fit(features, treatment).");
        }

        // PSM doesn't model heterogeneous effects well
        // Return a constant effect (the ATE from training data)
        T ate = EstimateATEInternal(_cachedFeatures, _cachedTreatment, _cachedOutcome);
        return Constant(x.Rows, ate);
    }

    /// <summary>
    /// Performs the actual matching of treated to control individuals.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is where the "matching" happens:
    /// - For each person in the group, find people of the other group with similar propensity scores
    /// - Only keep matches within the caliper
    /// - If without replacement, each control can only be matched once
    /// </para>
    /// </remarks>
    private (Tensor<int> Sources, Tensor<int> Targets) PerformMatching(
        Scores scores, Vector<int> treatment, int group)
    {
        var sourceRows = GroupIndices(treatment, group).ToArray();
        var targetRows = GroupIndices(treatment, 1 - group).ToArray();
        var (sources, targets) = _withReplacement
            ? MatchWithReplacement(scores, sourceRows, scores, targetRows, scores.Width)
            : MatchWithoutReplacement(scores, sourceRows, targetRows);
        return (new Tensor<int>(sources, new[] { sources.Length }), new Tensor<int>(targets, new[] { targets.Length }));
    }

    /// <summary>
    /// The <c>matchRatio</c> targets nearest to each source, the first row on a tie. The targets are sorted once, and the search
    /// walks outward from the source's place among them.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("A walk outward from a binary search per source visits only the few targets it takes, instead of every pair.")]
    private (int[] Sources, int[] Targets) MatchWithReplacement(
        Scores source, int[] sourceRows, Scores target, int[] targetRows, double width)
    {
        var order = targetRows.OrderBy(row => target.Propensity[row]).ThenBy(row => row).ToArray();
        var keys = Array.ConvertAll(order, row => target.Propensity[row]);
        var sources = new List<int>();
        var targets = new List<int>();
        foreach (int row in sourceRows)
        {
            double score = source.Propensity[row], logit = source.Logit[row];
            int right = FirstAtLeast(keys, score);

            // Equal scores form a run that is walked from its first row, also on the way down.
            int runStart = right > 0 ? FirstAtLeast(keys, keys[right - 1]) : 0, runEnd = right, left = runStart;
            for (int pick = 0; pick < _matchRatio; pick++)
            {
                bool hasLeft = left < runEnd && Math.Abs(logit - target.Logit[order[left]]) <= width;
                bool hasRight = right < order.Length && Math.Abs(logit - target.Logit[order[right]]) <= width;
                if (!hasLeft && !hasRight) break;

                double below = hasLeft ? score - keys[left] : double.PositiveInfinity;
                double above = hasRight ? keys[right] - score : double.PositiveInfinity;
                bool takeLeft = hasLeft && (!hasRight || below < above || (below == above && order[left] < order[right]));
                sources.Add(row);
                targets.Add(order[takeLeft ? left : right]);
                if (!takeLeft)
                {
                    right++;
                    continue;
                }

                if (++left < runEnd) continue;
                runEnd = runStart;
                runStart = runEnd > 0 ? FirstAtLeast(keys, keys[runEnd - 1]) : 0;
                left = runStart;
            }
        }

        return (sources.ToArray(), targets.ToArray());

        static int FirstAtLeast(double[] sorted, double value)
        {
            int low = 0, high = sorted.Length;
            while (low < high)
            {
                int middle = (low + high) / 2;
                if (sorted[middle] < value) low = middle + 1;
                else high = middle;
            }

            return low;
        }
    }

    /// <summary>Greedy matching: in a random order, each source takes the nearest targets nobody has taken.</summary>
    [AiDotNet.Attributes.ScalarKernel("Greedy matching is sequential: each source's choice changes which targets the next one may take.")]
    private (int[] Sources, int[] Targets) MatchWithoutReplacement(Scores scores, int[] sourceRows, int[] targetRows)
    {
        var random = RandomHelper.CreateSeededRandom(_orderSeed);
        var available = targetRows.ToList();
        var sources = new List<int>();
        var targets = new List<int>();
        foreach (int row in sourceRows.OrderBy(_ => random.Next()).ToArray())
        {
            for (int pick = 0; pick < _matchRatio; pick++)
            {
                int best = -1;
                double bestDistance = double.PositiveInfinity;
                for (int k = 0; k < available.Count; k++)
                {
                    if (!(Math.Abs(scores.Logit[row] - scores.Logit[available[k]]) <= scores.Width)) continue;
                    double distance = Math.Abs(scores.Propensity[row] - scores.Propensity[available[k]]);
                    if (distance >= bestDistance) continue;
                    best = k;
                    bestDistance = distance;
                }

                if (best < 0) break;
                sources.Add(row);
                targets.Add(available[best]);
                available.RemoveAt(best);
            }
        }

        return (sources.ToArray(), targets.ToArray());
    }

    /// <summary>
    /// Standard prediction - returns propensity scores.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input)
    {
        EnsureFitted();

        // Accept both the augmented [N, p+1] form (column 0 = treatment indicator,
        // columns 1.. = covariates) that Train()/CausalModelBase consumes, and the
        // plain [N, p] covariate form. Strip the treatment column when present so
        // propensity-coefficient indexing stays in range — mirrors TLearner/SLearner.
        if (input.Columns == NumFeatures + 1)
        {
            return EstimatePropensityScores(DropLeadingColumn(input));
        }

        return EstimatePropensityScores(input);
    }

    #region IFullModel Implementation

    /// <summary>
    /// Creates a new instance with specified parameters.
    /// </summary>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = new PropensityScoreMatching<T>(_caliper, _withReplacement, _matchRatio, RandomSeed);
        newModel.SetParameters(parameters);
        return newModel;
    }

    /// <summary>
    /// Gets additional model data for serialization.
    /// </summary>
    protected override Dictionary<string, object> GetAdditionalModelData()
    {
        var data = new Dictionary<string, object>
        {
            { "Caliper", _caliper ?? (object)string.Empty },
            { "OrderSeed", _orderSeed },
            { "WithReplacement", _withReplacement },
            { "MatchRatio", _matchRatio },
            { "RandomSeed", RandomSeed.HasValue ? RandomSeed.Value : (object)string.Empty }
        };

        if (_propensityCoefficients is not null)
        {
            data["PropensityCoefficients"] = _propensityCoefficients.ToArray();
        }

        SaveTrainingRows(data, _cachedFeatures, _cachedTreatment, _cachedOutcome);
        return data;
    }

    /// <summary>
    /// Loads additional model data from deserialization.
    /// </summary>
    protected override void LoadAdditionalModelData(Newtonsoft.Json.Linq.JObject modelDataObj)
    {
        // Restore matching hyperparameters
        var caliperToken = modelDataObj["Caliper"];
        if (caliperToken is not null)
            _caliper = caliperToken.Type == Newtonsoft.Json.Linq.JTokenType.String ? null : caliperToken.ToObject<double>();

        var withReplacementToken = modelDataObj["WithReplacement"];
        if (withReplacementToken is not null)
            _withReplacement = withReplacementToken.ToObject<bool>();

        var matchRatioToken = modelDataObj["MatchRatio"];
        if (matchRatioToken is not null)
            _matchRatio = matchRatioToken.ToObject<int>();

        // The seed makes a standard error reproducible, so a round-tripped model keeps producing the same one.
        var seedToken = modelDataObj["RandomSeed"];
        int? restoredSeed = seedToken is not null
            && seedToken.Type == Newtonsoft.Json.Linq.JTokenType.Integer
                ? seedToken.ToObject<int>()
                : null;
        RestoreRandomSeed(restoredSeed);
        if (modelDataObj["OrderSeed"] is { } orderSeed) _orderSeed = orderSeed.ToObject<int>();

        (_cachedFeatures, _cachedTreatment, _cachedOutcome) = LoadTrainingRows(modelDataObj);

        var coeffsToken = modelDataObj["PropensityCoefficients"];
        if (coeffsToken is not null)
        {
            var coeffs = coeffsToken.ToObject<T[]>();
            if (coeffs is not null && coeffs.Length > 0)
            {
                _propensityCoefficients = new Vector<T>(coeffs);
                NumFeatures = coeffs.Length - 1; // -1 for intercept
            }
        }
    }

    #endregion

    /// <summary>
    /// Gets the number of matched pairs.
    /// </summary>
    /// <param name="x">Covariate matrix.</param>
    /// <param name="treatment">Treatment indicators.</param>
    /// <returns>Number of successful matches.</returns>
    public int GetNumberOfMatches(Matrix<T> x, Vector<int> treatment)
    {
        if (!IsFitted)
        {
            Fit(x, treatment);
        }

        var propensityScores = Score(x, treatment);
        return PerformMatching(propensityScores, treatment, 1).Sources.Length;
    }

    /// <summary>
    /// Gets match quality statistics (balance check).
    /// </summary>
    /// <param name="x">Covariate matrix.</param>
    /// <param name="treatment">Treatment indicators.</param>
    /// <returns>Standardized mean differences before and after matching.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Standardized mean difference (SMD) measures how different
    /// the treated and control groups are on each covariate. After matching, SMD should
    /// be close to 0 (typically &lt; 0.1) indicating good balance.
    /// </para>
    /// </remarks>
    public (Vector<T> beforeSMD, Vector<T> afterSMD) GetMatchQuality(Matrix<T> x, Vector<int> treatment)
    {
        if (!IsFitted)
        {
            Fit(x, treatment);
        }

        var propensityScores = Score(x, treatment);
        var (sources, targets) = PerformMatching(propensityScores, treatment, 1);
        int n = x.Rows;

        // SMD is scale-free, so the covariates are scaled into [-1, 1] per column first (nothing squared overflows)
        var features = Tensor<T>.FromMatrix(x);
        var peak = Engine.ReduceMax(Engine.TensorAbs(features), new[] { 0 }, true);
        var columnScale = Engine.TensorWhere(Engine.TensorEquals(peak, NumOps.Zero), Engine.TensorOnesLike(peak), peak);
        var scaled = Engine.TensorDivide(features, Engine.TensorBroadcastTo(columnScale, new[] { n, x.Columns }));

        // Both differences are divided by the spread before matching: matching also changes the spread, and a difference that
        // only looks smaller because its unit grew would pass for balance.
        var treated = Engine.TensorEquals(treatment.AsTensor(), 1).Cast<T>();
        var control = Engine.TensorSubtract(Engine.TensorOnesLike(treated), treated);
        var spread = PooledSpread(scaled, treated, control);
        var beforeSMD = StandardizedMeanDifference(scaled, treated, control, spread);

        // A matched treated unit counts once and shares that weight among its matches, so a control counts as often as the
        // effect uses it.
        var uses = new double[n];
        foreach (int source in sources.ToArray()) uses[source]++;
        var weights = new double[n];
        for (int k = 0; k < sources.Length; k++) weights[targets[k]] += 1 / uses[sources[k]];
        var matchedTreated = new Tensor<T>(uses.Select(u => u > 0 ? NumOps.One : NumOps.Zero).ToArray(), new[] { n });
        var matchedControls = new Tensor<T>(weights.Select(NumOps.FromDouble).ToArray(), new[] { n });
        var afterSMD = StandardizedMeanDifference(scaled, matchedTreated, matchedControls, spread);

        return (beforeSMD, afterSMD);
    }

    /// <summary>The difference of two groups' weighted means per covariate, in units of <paramref name="spread"/>; zero without a spread.</summary>
    private Vector<T> StandardizedMeanDifference(Tensor<T> features, Tensor<T> first, Tensor<T> second, Tensor<T> spread)
    {
        T firstWeight = Engine.TensorSum(first), secondWeight = Engine.TensorSum(second);

        // Guard against divide-by-zero when a group has zero samples
        if (!NumOps.GreaterThan(firstWeight, NumOps.Zero) || !NumOps.GreaterThan(secondWeight, NumOps.Zero))
            return new Vector<T>(features.Shape[1]);

        var hasSpread = Engine.TensorGreaterThan(spread, NumOps.Zero);
        var difference = Engine.TensorDivide(
            Engine.TensorSubtract(Mean(first, firstWeight), Mean(second, secondWeight)),
            Engine.TensorWhere(hasSpread, spread, Engine.TensorOnesLike(spread)));
        return Engine.TensorMultiply(hasSpread, difference).ToVector();

        Tensor<T> Mean(Tensor<T> weights, T total) => Engine.TensorDivideScalar(Engine.Reshape(
            Engine.TensorMatMul(Engine.Reshape(weights, new[] { 1, weights.Length }), features), new[] { features.Shape[1] }), total);
    }

    /// <summary>The root of the mean of the two groups' variances, per covariate.</summary>
    private Tensor<T> PooledSpread(Tensor<T> features, Tensor<T> treated, Tensor<T> control)
    {
        int n = features.Shape[0], p = features.Shape[1];
        var (_, first) = GroupMoments(features, treated, Engine.TensorCountNonzero(treated), n, p);
        var (_, second) = GroupMoments(features, control, Engine.TensorCountNonzero(control), n, p);
        return Engine.TensorSqrt(Engine.TensorMultiplyScalar(Engine.TensorAdd(first, second), NumOps.FromDouble(0.5)));
    }

    /// <summary>Column means and n − 1 sample variances (0 for one row) of the masked rows.</summary>
    private (Tensor<T> Mean, Tensor<T> Variance) GroupMoments(Tensor<T> features, Tensor<T> mask, int count, int n, int p)
    {
        var rowMask = Engine.TensorBroadcastTo(Engine.Reshape(mask, new[] { n, 1 }), new[] { n, p });
        var mean = Engine.TensorDivideScalar(
            Engine.ReduceSum(Engine.TensorMultiply(features, rowMask), new[] { 0 }, false), NumOps.FromDouble(count));
        if (count < 2)
            return (mean, new Tensor<T>(new[] { p }));

        var deviation = Engine.TensorMultiply(
            Engine.TensorSubtract(features, Engine.TensorBroadcastTo(Engine.Reshape(mean, new[] { 1, p }), new[] { n, p })), rowMask);
        var variance = Engine.TensorDivideScalar(
            Engine.ReduceSum(Engine.TensorSquare(deviation), new[] { 0 }, false), NumOps.FromDouble(count - 1));
        return (mean, variance);
    }
}
