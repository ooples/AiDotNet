namespace AiDotNet.FitnessCalculators;

/// <summary>
/// Scores survival models by Uno's concordance index: the concordance index of Uno et al. (2011), which does not depend on how many rows are censored.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <typeparam name="TInput">The type of the input data.</typeparam>
/// <typeparam name="TOutput">The type of the output data.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Survival data has rows whose true time is unknown, because the study ended first. This score only
/// uses what is known about them. It works with survival models only.
/// </para>
/// </remarks>
public class UnoConcordanceIndexFitnessCalculator<T, TInput, TOutput> : FitnessCalculatorBase<T, TInput, TOutput>
{
    /// <summary>
    /// Initializes a new instance of the UnoConcordanceIndexFitnessCalculator class.
    /// </summary>
    /// <param name="dataSetType">The rows to score (default is Validation).</param>
    public UnoConcordanceIndexFitnessCalculator(DataSetType dataSetType = DataSetType.Validation)
        : base(isHigherScoreBetter: true, dataSetType)
    {
    }

    private protected override bool AppliesToSurvival => true;

    /// <inheritdoc/>
    /// <exception cref="InvalidOperationException">The model is not a survival model, or the rows do not allow this score.</exception>
    protected override T GetFitnessScore(DataSetStats<T, TInput, TOutput> dataSet)
    {
        var survival = dataSet.SurvivalStats ?? throw new InvalidOperationException(
            "UnoConcordanceIndexFitnessCalculator scores survival models only, and these are not the results of one.");
        return _numOps.FromDouble(survival.Require(MetricType.UnoConcordanceIndex));
    }
}
