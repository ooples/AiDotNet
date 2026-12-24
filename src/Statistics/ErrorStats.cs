namespace AiDotNet.Statistics;

/// <summary>
/// Calculates and stores various error metrics for evaluating prediction model performance.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// This class provides a comprehensive set of error metrics to assess how well predicted values 
/// match actual values.
/// </para>
/// 
/// <para><b>For Beginners:</b>
/// When building AI or machine learning models, you need ways to measure how accurate your predictions are.
/// Think of these metrics like different ways to score a test:</para>
/// <list type="bullet">
/// <item>Some look at the average error (MAE, MSE)</item>
/// <item>Some look at percentage differences (MAPE, SMAPE)</item>
/// <item>Some help detect if your model is consistently overestimating or underestimating (MeanBiasError)</item>
/// <item>Some are specialized for specific types of predictions (AUCROC, AUCPR for classification)</item>
/// </list>
/// <para>The "T" in ErrorStats&lt;T&gt; means this class works with different number types like decimal,
/// double, or float without needing separate implementations for each.</para>
/// </remarks>
public class ErrorStats<T>
{
    /// <summary>
    /// Provides mathematical operations for the generic type T.
    /// </summary>
    /// <summary>The value every statistic holds until it is computed: zero, which is what <c>default</c> is for the numeric types.</summary>
    private static readonly T ZeroValue = MathHelper.GetNumericOperations<T>().Zero;

    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Mean Absolute Error - The average absolute difference between predicted and actual values.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// MAE measures the average size of errors without considering their direction (positive or negative).
    /// Lower values indicate better accuracy. If MAE = 5, your predictions are off by 5 units on average.</para>
    /// </remarks>
    private T _mAE = ZeroValue;
    public T MAE { get { EnsureFullStatsComputed(); return _mAE; } private set { _mAE = value; } }

    /// <summary>
    /// Mean Squared Error - The average of squared differences between predicted and actual values.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// MSE squares the errors before averaging them, which penalizes large errors more heavily than small ones.
    /// Lower values indicate better accuracy. Because of squaring, the value is not in the same units as your data.</para>
    /// </remarks>
    private T _mSE = ZeroValue;
    public T MSE { get { EnsureFullStatsComputed(); return _mSE; } private set { _mSE = value; } }

    /// <summary>
    /// Root Mean Squared Error - The square root of the Mean Squared Error.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// RMSE converts MSE back to the original units of your data by taking the square root.
    /// It's often preferred over MSE for interpretation because it's in the same units as your data.
    /// Like MAE, lower values indicate better accuracy.</para>
    /// </remarks>
    private T _rMSE = ZeroValue;
    public T RMSE { get { EnsureFullStatsComputed(); return _rMSE; } private set { _rMSE = value; } }

    /// <summary>
    /// Mean Absolute Percentage Error - The average percentage difference between predicted and actual values.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// MAPE expresses error as a percentage, which helps you understand the relative size of errors.
    /// MAPE = 10 means that, on average, your predictions are off by 10% from the actual values.
    /// Note: MAPE can be problematic when actual values are close to zero.</para>
    /// </remarks>
    private T _mAPE = ZeroValue;
    public T MAPE { get { EnsureFullStatsComputed(); return _mAPE; } private set { _mAPE = value; } }

    /// <summary>
    /// Mean Bias Error - The average of prediction errors (predicted - actual).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// MeanBiasError helps determine if your model tends to overestimate (positive value) or
    /// underestimate (negative value). Ideally, it should be close to zero, indicating no systematic bias.
    /// Unlike MAE, this doesn't take the absolute value, so positive and negative errors can cancel out.</para>
    /// </remarks>
    private T _meanBiasError = ZeroValue;
    public T MeanBiasError { get { EnsureFullStatsComputed(); return _meanBiasError; } private set { _meanBiasError = value; } }

    /// <summary>
    /// Median Absolute Error - The middle value of all absolute differences between predicted and actual values.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// Unlike MAE which uses the average, MedianAbsoluteError uses the middle value of all absolute errors.
    /// This makes it less sensitive to outliers (extreme errors) than MAE.
    /// For example, if you have errors of [1, 2, 100], the median is 2, while the mean would be 34.3.</para>
    /// </remarks>
    private T _medianAbsoluteError = ZeroValue;
    public T MedianAbsoluteError { get { EnsureFullStatsComputed(); return _medianAbsoluteError; } private set { _medianAbsoluteError = value; } }

    /// <summary>
    /// Maximum Error - The largest absolute difference between any predicted and actual value.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// MaxError tells you the worst-case error in your predictions.
    /// It can help you understand the potential maximum impact of prediction errors.</para>
    /// </remarks>
    private T _maxError = ZeroValue;
    public T MaxError { get { EnsureFullStatsComputed(); return _maxError; } private set { _maxError = value; } }

    /// <summary>
    /// Theil's U Statistic - A measure of forecast accuracy relative to a naive forecasting method.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// TheilUStatistic compares your model's accuracy to a simple "no-change" prediction.</para>
    /// <list type="bullet">
    /// <item>Values less than 1 mean your model is better than the naive approach.</item>
    /// <item>Values equal to 1 mean your model performs the same as the naive approach.</item>
    /// <item>Values greater than 1 mean your model performs worse than the naive approach.</item>
    /// </list>
    /// <para>This is especially useful for time series forecasting evaluation.</para>
    /// </remarks>
    private T _theilUStatistic = ZeroValue;
    public T TheilUStatistic { get { EnsureFullStatsComputed(); return _theilUStatistic; } private set { _theilUStatistic = value; } }

    /// <summary>
    /// Durbin-Watson Statistic - Detects autocorrelation in prediction errors.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// DurbinWatsonStatistic helps identify if there are patterns in your prediction errors over time.
    /// Values range from 0 to 4:</para>
    /// <list type="bullet">
    /// <item>Values near 2 suggest no autocorrelation (good)</item>
    /// <item>Values toward 0 suggest positive autocorrelation (errors tend to be followed by similar errors)</item>
    /// <item>Values toward 4 suggest negative autocorrelation (errors tend to be followed by opposite errors)</item>
    /// </list>
    /// <para>Autocorrelation in errors suggests your model might be missing important patterns in the data.</para>
    /// </remarks>
    private T _durbinWatsonStatistic = ZeroValue;
    public T DurbinWatsonStatistic { get { EnsureFullStatsComputed(); return _durbinWatsonStatistic; } private set { _durbinWatsonStatistic = value; } }

    /// <summary>
    /// Sample Standard Error - An estimate of the standard deviation of prediction errors, adjusted for model complexity.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// SampleStandardError estimates how much prediction errors typically vary, taking into account
    /// how many parameters (features) your model uses. It's useful for constructing confidence intervals
    /// around predictions and is adjusted downward based on the number of parameters in your model.</para>
    /// </remarks>
    private T _sampleStandardError = ZeroValue;
    public T SampleStandardError { get { EnsureFullStatsComputed(); return _sampleStandardError; } private set { _sampleStandardError = value; } }

    /// <summary>
    /// Population Standard Error - The standard deviation of prediction errors without adjustment for model complexity.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// PopulationStandardError measures how much prediction errors typically vary, but unlike
    /// SampleStandardError, it doesn't adjust for model complexity. It gives you an idea of the
    /// typical size of the errors your model makes.</para>
    /// </remarks>
    private T _populationStandardError = ZeroValue;
    public T PopulationStandardError { get { EnsureFullStatsComputed(); return _populationStandardError; } private set { _populationStandardError = value; } }

    /// <summary>
    /// Akaike Information Criterion - A measure that balances model accuracy and complexity.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// AIC helps you compare different models by considering both how well they fit the data
    /// and how complex they are. Lower values are better.</para>
    /// <para>Think of it like buying a car: You want good performance (accuracy) but don't want to
    /// pay too much (complexity). AIC helps you find the best balance.</para>
    /// </remarks>
    private T _aIC = ZeroValue;
    public T AIC { get { EnsureFullStatsComputed(); return _aIC; } private set { _aIC = value; } }

    /// <summary>
    /// Bayesian Information Criterion - Similar to AIC but penalizes model complexity more strongly.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// BIC is similar to AIC but tends to prefer simpler models. It helps you compare different
    /// models while avoiding overfitting (when a model memorizes training data instead of learning
    /// general patterns). Lower values are better.</para>
    /// <para>BIC is more cautious about adding complexity than AIC, like a budget-conscious car buyer.</para>
    /// </remarks>
    private T _bIC = ZeroValue;
    public T BIC { get { EnsureFullStatsComputed(); return _bIC; } private set { _bIC = value; } }

    /// <summary>
    /// Alternative Akaike Information Criterion - A variant of AIC with a different penalty term.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// AICAlt is another version of AIC that uses a slightly different approach to penalize
    /// model complexity. It's particularly useful when sample sizes are small.
    /// Like AIC and BIC, lower values are better.</para>
    /// </remarks>
    private T _aICAlt = ZeroValue;
    public T AICAlt { get { EnsureFullStatsComputed(); return _aICAlt; } private set { _aICAlt = value; } }

    /// <summary>
    /// Residual Sum of Squares - The sum of squared differences between predicted and actual values.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// RSS is the total squared error of your model. It's the basis for many other metrics like MSE
    /// (which is just RSS divided by the number of observations).
    /// Lower values indicate a better fit. It's used in calculating metrics like AIC and BIC.</para>
    /// </remarks>
    private T _rSS = ZeroValue;
    public T RSS { get { EnsureFullStatsComputed(); return _rSS; } private set { _rSS = value; } }

    /// <summary>
    /// List of individual prediction errors (residuals).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// ErrorList contains the difference between each predicted value and the corresponding actual value.
    /// This lets you examine individual errors, create visualizations like histograms,
    /// or perform additional analyses beyond summary statistics.</para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The statistics come from a file that was saved without the training data.
    /// </exception>
    [JsonIgnore]
    public List<T> ErrorList
    {
        get { EnsureFullStatsComputed(); return _errorList.Read(nameof(ErrorList)); }
        private set { _errorList = SavedRows<List<T>>.Of(value); }
    }
    private SavedRows<List<T>> _errorList = SavedRows<List<T>>.Of(new List<T>());

    // What a file holds for the list. The mark is written last, so that reading it follows reading the list.
    [JsonProperty(nameof(ErrorList))]
    private List<T> StoredErrorList
    {
        get { EnsureFullStatsComputed(); return _errorList.Stored; }
        set { _errorList = SavedRows<List<T>>.Of(value ?? new List<T>()); }
    }

    [JsonProperty(Order = 100, DefaultValueHandling = DefaultValueHandling.Ignore)]
    private bool ErrorListLeftOut
    {
        get { EnsureFullStatsComputed(); return _errorList.IsLeftOut; }
        set { if (value) _errorList = SavedRows<List<T>>.LeftOut(new List<T>()); }
    }

    /// <summary>A copy that keeps every statistic and leaves out the list with one error per data row.</summary>
    internal ErrorStats<T> WithoutRows()
    {
        EnsureFullStatsComputed();
        var copy = (ErrorStats<T>)MemberwiseClone();
        copy._errorList = _errorList.WithoutRows<T>(new List<T>());
        return copy;
    }

    /// <summary>
    /// Area Under the Precision-Recall Curve - Measures classification accuracy focusing on positive cases.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// AUCPR is especially useful for imbalanced classification problems (where one class is rare).
    /// It ranges from 0 to 1, with higher values indicating better performance.</para>
    /// <para>Precision measures how many of your positive predictions were correct.
    /// Recall measures what fraction of actual positives your model identified.
    /// AUCPR considers how these trade off across different threshold settings.</para>
    /// </remarks>
    private T _aUCPR = ZeroValue;
    public T AUCPR { get { EnsureFullStatsComputed(); return _aUCPR; } private set { _aUCPR = value; } }

    /// <summary>
    /// Area Under the Receiver Operating Characteristic Curve - Measures classification accuracy across thresholds.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// AUCROC is a common metric for classification models. It ranges from 0 to 1:</para>
    /// <list type="bullet">
    /// <item>0.5 means the model is no better than random guessing</item>
    /// <item>1.0 means perfect classification</item>
    /// <item>Values below 0.5 suggest the model is worse than random</item>
    /// </list>
    /// <para>It measures how well your model can distinguish between classes across different threshold settings.</para>
    /// </remarks>
    private T _aUCROC = ZeroValue;
    public T AUCROC { get { EnsureFullStatsComputed(); return _aUCROC; } private set { _aUCROC = value; } }

    /// <summary>
    /// Symmetric Mean Absolute Percentage Error - A variant of MAPE that handles zero or near-zero values better.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// SMAPE is similar to MAPE but uses a different formula that handles cases where actual values are zero
    /// or very small. It's bounded between 0% and 200%, with lower values indicating better performance.</para>
    /// <para>SMAPE treats positive and negative errors more symmetrically than MAPE,
    /// which can be important in some forecasting applications.</para>
    /// </remarks>
    private T _sMAPE = ZeroValue;
    public T SMAPE { get { EnsureFullStatsComputed(); return _sMAPE; } private set { _sMAPE = value; } }

    /// <summary>
    /// Mean Squared Logarithmic Error - Penalizes underestimates more than overestimates.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// MeanSquaredLogError is useful when you care more about relative errors than absolute ones.
    /// It's calculated by applying logarithms to actual and predicted values before computing MSE.</para>
    /// <para>MSLE penalizes underestimation (predicting too low) more heavily than overestimation.
    /// This is useful in scenarios where underestimating would be more problematic, like inventory forecasting.</para>
    /// </remarks>
    private T _meanSquaredLogError = ZeroValue;
    public T MeanSquaredLogError { get { EnsureFullStatsComputed(); return _meanSquaredLogError; } private set { _meanSquaredLogError = value; } }

    /// <summary>
    /// Continuous Ranked Probability Score - Evaluates probabilistic forecast accuracy.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// CRPS measures how well a probabilistic forecast matches reality. Unlike MAE which only looks
    /// at point predictions, CRPS considers the entire predicted probability distribution.</para>
    /// <para>For deterministic predictions (no uncertainty estimates), CRPS equals MAE.
    /// For probabilistic predictions, CRPS rewards well-calibrated uncertainty estimates.
    /// Lower values indicate better probabilistic forecasts.</para>
    /// <para>CRPS is especially important for evaluating time series models like DeepAR, TFT, and Chronos
    /// that provide uncertainty estimates along with their predictions.</para>
    /// </remarks>
    private T _cRPS = ZeroValue;
    public T CRPS { get { EnsureFullStatsComputed(); return _cRPS; } private set { _cRPS = value; } }

    /// <summary>
    /// Mean Absolute Error - Alias for MAE property.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This is an alternative name for the MAE property, providing the same value.
    /// Some frameworks and documentation prefer the full name "MeanAbsoluteError" while others use "MAE".
    /// Both refer to the average absolute difference between predicted and actual values.</para>
    /// </remarks>
    public T MeanAbsoluteError => MAE;

    /// <summary>
    /// Mean Squared Error - Alias for MSE property.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This is an alternative name for the MSE property, providing the same value.
    /// Some frameworks and documentation prefer the full name "MeanSquaredError" while others use "MSE".
    /// Both refer to the average of squared differences between predicted and actual values.</para>
    /// </remarks>
    public T MeanSquaredError => MSE;

    /// <summary>
    /// Root Mean Squared Error - Alias for RMSE property.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This is an alternative name for the RMSE property, providing the same value.
    /// Some frameworks and documentation prefer the full name "RootMeanSquaredError" while others use "RMSE".
    /// Both refer to the square root of the Mean Squared Error.</para>
    /// </remarks>
    public T RootMeanSquaredError => RMSE;

    /// <summary>
    /// Area Under the Curve (ROC) - Alias for AUCROC property.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This is an alternative name for the AUCROC property, providing the same value.
    /// In many contexts, "AUC" specifically refers to the area under the ROC curve.
    /// This metric is commonly used to evaluate classification models.</para>
    /// </remarks>
    public T AUC => AUCROC;

    /// <summary>
    /// Classification accuracy - The proportion of correct predictions (for classification tasks).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// Accuracy is a simple metric for classification problems. It's the percentage of predictions
    /// that match the actual values.</para>
    /// <para>For example, if your model correctly classifies 90 out of 100 samples, the accuracy is 0.9 or 90%.</para>
    /// <para>Note: This property is typically used for classification tasks. For regression tasks,
    /// other metrics like MAE, MSE, or R-squared (R2) are more appropriate.</para>
    /// <para>While intuitive, accuracy can be misleading for imbalanced classes. For example, if 95% of your
    /// data belongs to class A, a model that always predicts class A would have 95% accuracy
    /// despite being useless for class B.</para>
    /// </remarks>
    private T _accuracy = ZeroValue;
    public T Accuracy { get { EnsureFullStatsComputed(); return _accuracy; } private set { _accuracy = value; } }

    /// <summary>
    /// The proportion of positive predictions that were actually correct (for classification).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// Precision answers the question: "Of all the items labeled as positive, how many actually were positive?"</para>
    /// <para>It ranges from 0 to 1, with 1 being perfect.</para>
    /// <para>For example, if your model identifies 100 emails as spam, and 90 of them actually are spam,
    /// the precision is 0.9 or 90%.</para>
    /// <para>Precision is important when the cost of false positives is high. In the spam example,
    /// high precision means fewer important emails mistakenly marked as spam.</para>
    /// </remarks>
    private T _precision = ZeroValue;
    public T Precision { get { EnsureFullStatsComputed(); return _precision; } private set { _precision = value; } }

    /// <summary>
    /// The proportion of actual positive cases that were correctly identified (for classification).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// Recall answers the question: "Of all the actual positive items, how many did the model identify?"</para>
    /// <para>It ranges from 0 to 1, with 1 being perfect.</para>
    /// <para>For example, if there are 100 spam emails, and your model identifies 80 of them,
    /// the recall is 0.8 or 80%.</para>
    /// <para>Recall is important when the cost of false negatives is high. In a medical context,
    /// high recall means catching most cases of a disease, even if it means some false alarms.</para>
    /// </remarks>
    private T _recall = ZeroValue;
    public T Recall { get { EnsureFullStatsComputed(); return _recall; } private set { _recall = value; } }

    /// <summary>
    /// The harmonic mean of precision and recall (for classification).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// F1Score balances precision and recall in a single metric, which is helpful because
    /// there's often a trade-off between them.</para>
    /// <para>It ranges from 0 to 1, with 1 being perfect.</para>
    /// <para>F1Score is particularly useful when:</para>
    /// <list type="bullet">
    /// <item>You need a single metric to compare models</item>
    /// <item>Classes are imbalanced (one class is much more common than others)</item>
    /// <item>You care equally about false positives and false negatives</item>
    /// </list>
    /// <para>It's calculated as 2 * (precision * recall) / (precision + recall).</para>
    /// </remarks>
    private T _f1Score = ZeroValue;
    public T F1Score { get { EnsureFullStatsComputed(); return _f1Score; } private set { _f1Score = value; } }

    /// <summary>
    /// Creates a new ErrorStats instance and calculates all error metrics.
    /// </summary>
    /// <param name="inputs">The inputs containing actual and predicted values.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This constructor takes your actual values (ground truth) and predicted values,
    /// then calculates all the error metrics in one step.</para>
    /// </remarks>
    internal ErrorStats(ErrorStatsInputs<T> inputs)
    {
        _numOps = MathHelper.GetNumericOperations<T>();

        // Initialize all variables to zero
        MAE = _numOps.Zero;
        MSE = _numOps.Zero;
        RMSE = _numOps.Zero;
        MAPE = _numOps.Zero;
        MeanBiasError = _numOps.Zero;
        MedianAbsoluteError = _numOps.Zero;
        MeanSquaredLogError = _numOps.Zero;
        MaxError = _numOps.Zero;
        TheilUStatistic = _numOps.Zero;
        DurbinWatsonStatistic = _numOps.Zero;
        SampleStandardError = _numOps.Zero;
        PopulationStandardError = _numOps.Zero;
        AIC = _numOps.Zero;
        BIC = _numOps.Zero;
        AICAlt = _numOps.Zero;
        RSS = _numOps.Zero;
        AUCPR = _numOps.Zero;
        AUCROC = _numOps.Zero;
        SMAPE = _numOps.Zero;
        CRPS = _numOps.Zero;
        Accuracy = _numOps.Zero;
        Precision = _numOps.Zero;
        Recall = _numOps.Zero;
        F1Score = _numOps.Zero;

        ErrorList = new List<T>();

        // Defer computation — stats are computed lazily on first property access
        if (inputs.Actual.Length > 0 && inputs.Predicted.Length > 0)
        {
            _deferredInputs = inputs;
        }
    }

    private ErrorStatsInputs<T>? _deferredInputs;
    private bool _fullStatsComputed;

    private void EnsureFullStatsComputed()
    {
        if (_fullStatsComputed || _deferredInputs is null) return;

        // Run the heavy computation BEFORE marking computed, so a throw inside
        // CalculateErrorStats lets the next property access retry instead of leaving
        // the instance permanently stuck with default values.
        CalculateErrorStats(_deferredInputs.Actual, _deferredInputs.Predicted,
            _deferredInputs.FeatureCount, _deferredInputs.PredictionType);

        _fullStatsComputed = true;
        _deferredInputs = null;
    }

    /// <summary>
    /// Creates an empty ErrorStats instance with all metrics set to zero.
    /// </summary>
    /// <returns>An ErrorStats instance with all metrics initialized to zero.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This static method creates an ErrorStats object where all metrics are set to zero.
    /// It's useful when you need a placeholder or default instance, or when you want to
    /// compare against a baseline of "no errors."</para>
    /// </remarks>
    public static ErrorStats<T> Empty()
    {
        return new ErrorStats<T>(new());
    }

    /// <summary>
    /// Gets whether these scores mean anything for the model. They do not for survival models.
    /// </summary>
    /// <value>When false, every score is NaN and HasMetric returns false; see <see cref="SurvivalStats"/> instead.</value>
    public bool IsApplicable { get; private set; } = true;

    /// <summary>
    /// The scores of a model they do not apply to: every one is NaN, so that none reads as a real value.
    /// </summary>
    internal static ErrorStats<T> NotApplicable()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        T none;
        try
        {
            none = numOps.FromDouble(double.NaN);
        }
        catch (OverflowException)
        {
            // Types such as decimal have no NaN.
            none = numOps.Zero;
        }

        var stats = Empty();
        stats.IsApplicable = false;
        stats.MAE = none;
        stats.MSE = none;
        stats.RMSE = none;
        stats.MAPE = none;
        stats.MeanBiasError = none;
        stats.MedianAbsoluteError = none;
        stats.MaxError = none;
        stats.TheilUStatistic = none;
        stats.DurbinWatsonStatistic = none;
        stats.SampleStandardError = none;
        stats.PopulationStandardError = none;
        stats.AIC = none;
        stats.BIC = none;
        stats.AICAlt = none;
        stats.RSS = none;
        stats.AUCPR = none;
        stats.AUCROC = none;
        stats.SMAPE = none;
        stats.MeanSquaredLogError = none;
        stats.CRPS = none;
        stats.Accuracy = none;
        stats.Precision = none;
        stats.Recall = none;
        stats.F1Score = none;
        return stats;
    }

    /// <summary>
    /// Calculates all error metrics based on actual and predicted values.
    /// </summary>
    /// <param name="actual">Vector of actual values (ground truth).</param>
    /// <param name="predicted">Vector of predicted values from your model.</param>
    /// <param name="numberOfParameters">Number of features or parameters in your model.</param>
    /// <param name="predictionType">The type of prediction task (regression or classification).</param>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This private method does the actual work of calculating all the error metrics.</para>
    /// <list type="bullet">
    /// <item>actual: These are the true values you're trying to predict</item>
    /// <item>predicted: These are your model's predictions</item>
    /// <item>numberOfParameters: This is how many input features your model uses, which is needed
    ///   for metrics that account for model complexity (like AIC, BIC)</item>
    /// <item>predictionType: Whether this is a regression or classification task</item>
    /// </list>
    /// <para>The method calculates each error metric using specialized helper methods and
    /// stores the results in the corresponding properties.</para>
    /// </remarks>
    private void CalculateErrorStats(Vector<T> actual, Vector<T> predicted, int numberOfParameters, PredictionType predictionType = PredictionType.Regression)
    {
        // All intermediate values are held in locals and only assigned to the
        // observable properties at the very end. Earlier code called
        //   RMSE = _numOps.Sqrt(MSE);
        //   AIC = StatisticsHelper.CalculateAIC(n, numberOfParameters, RSS);
        // which read MSE/RSS through their property getters. Those getters call
        // EnsureFullStatsComputed, which is still running CalculateErrorStats —
        // so the property read re-enters CalculateErrorStats and recurses
        // without bound. The test host crashes with StackOverflowException
        // (Classification / Clustering / Regression / TimeSeries / Serving
        // host-crashes on PR #1154 and master).
        int n = actual.Length;

        T mae = StatisticsHelper<T>.CalculateMeanAbsoluteError(actual, predicted);
        T rss = StatisticsHelper<T>.CalculateResidualSumOfSquares(actual, predicted);
        T mse = StatisticsHelper<T>.CalculateMeanSquaredError(actual, predicted);
        T rmse = _numOps.Sqrt(mse);
        T mape = StatisticsHelper<T>.CalculateMeanAbsolutePercentageError(actual, predicted);
        T medAbs = StatisticsHelper<T>.CalculateMedianAbsoluteError(actual, predicted);
        T maxErr = StatisticsHelper<T>.CalculateMaxError(actual, predicted);
        T aucPR, aucROC;
        if (predictionType == PredictionType.BinaryClassification)
        {
            aucPR = StatisticsHelper<T>.CalculatePrecisionRecallAUC(actual, predicted);
            aucROC = StatisticsHelper<T>.CalculateROCAUC(actual, predicted);
        }
        else
        {
            aucPR = _numOps.Zero;
            aucROC = _numOps.Zero;
        }
        T smape = StatisticsHelper<T>.CalculateSymmetricMeanAbsolutePercentageError(actual, predicted);
        T msle = StatisticsHelper<T>.CalculateMeanSquaredLogError(actual, predicted);
        T crps = StatisticsHelper<T>.CalculateCRPS(actual, predicted);

        T sampleStd = StatisticsHelper<T>.CalculateSampleStandardError(actual, predicted, numberOfParameters);
        T popStd = StatisticsHelper<T>.CalculatePopulationStandardError(actual, predicted);

        T bias = StatisticsHelper<T>.CalculateMeanBiasError(actual, predicted);
        T theil = StatisticsHelper<T>.CalculateTheilUStatistic(actual, predicted);
        T dw = StatisticsHelper<T>.CalculateDurbinWatsonStatistic(actual, predicted);

        T aic = StatisticsHelper<T>.CalculateAIC(n, numberOfParameters, rss);
        T bic = StatisticsHelper<T>.CalculateBIC(n, numberOfParameters, rss);
        T aicAlt = StatisticsHelper<T>.CalculateAICAlternative(n, numberOfParameters, rss);

        T accuracy = StatisticsHelper<T>.CalculateAccuracy(actual, predicted, predictionType);
        var (precision, recall, f1) = StatisticsHelper<T>.CalculatePrecisionRecallF1(actual, predicted, predictionType);

        var residuals = new List<T>(StatisticsHelper<T>.CalculateResiduals(actual, predicted));

        // Assign to the observable properties only after every dependency is a
        // local — no re-entry possible now.
        MAE = mae;
        RSS = rss;
        MSE = mse;
        RMSE = rmse;
        MAPE = mape;
        MedianAbsoluteError = medAbs;
        MaxError = maxErr;
        AUCPR = aucPR;
        AUCROC = aucROC;
        SMAPE = smape;
        MeanSquaredLogError = msle;
        CRPS = crps;
        SampleStandardError = sampleStd;
        PopulationStandardError = popStd;
        MeanBiasError = bias;
        TheilUStatistic = theil;
        DurbinWatsonStatistic = dw;
        AIC = aic;
        BIC = bic;
        AICAlt = aicAlt;
        Accuracy = accuracy;
        Precision = precision;
        Recall = recall;
        F1Score = f1;
        ErrorList = residuals;
    }

    /// <summary>
    /// Retrieves the value of a specific error metric.
    /// </summary>
    /// <param name="metricType">The type of metric to retrieve.</param>
    /// <returns>The value of the requested metric.</returns>
    /// <remarks>
    /// <para>
    /// This method allows you to retrieve any of the calculated error metrics by specifying the desired metric type.
    /// It provides a flexible way to access individual metrics without needing to reference specific properties.
    /// </para>
    /// <para><b>For Beginners:</b> This method is like a vending machine for error metrics.
    /// 
    /// You tell it which error metric you want (using the MetricType), and it gives you the value.
    /// For example:
    /// - If you ask for MetricType.MAE, it gives you the Mean Absolute Error
    /// - If you ask for MetricType.RMSE, it gives you the Root Mean Squared Error
    /// 
    /// This is useful when you want to work with different error metrics in a flexible way,
    /// especially if you don't know in advance which metric you'll need.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown when an unsupported MetricType is provided.</exception>
    public T GetMetric(MetricType metricType)
    {
        if (!IsApplicable)
        {
            throw new ArgumentException($"Metric {metricType} does not apply to this model. See SurvivalStats.", nameof(metricType));
        }

        return metricType switch
        {
            MetricType.MAE => MAE,
            MetricType.MSE => MSE,
            MetricType.RMSE => RMSE,
            MetricType.MAPE => MAPE,
            MetricType.MeanBiasError => MeanBiasError,
            MetricType.MedianAbsoluteError => MedianAbsoluteError,
            MetricType.MaxError => MaxError,
            MetricType.TheilUStatistic => TheilUStatistic,
            MetricType.DurbinWatsonStatistic => DurbinWatsonStatistic,
            MetricType.SampleStandardError => SampleStandardError,
            MetricType.PopulationStandardError => PopulationStandardError,
            MetricType.AIC => AIC,
            MetricType.BIC => BIC,
            MetricType.AICAlt => AICAlt,
            MetricType.AUCPR => AUCPR,
            MetricType.AUCROC => AUCROC,
            MetricType.SMAPE => SMAPE,
            MetricType.MeanSquaredLogError => MeanSquaredLogError,
            MetricType.CRPS => CRPS,
            MetricType.MeanAbsoluteError => MeanAbsoluteError,
            MetricType.MeanSquaredError => MeanSquaredError,
            MetricType.RootMeanSquaredError => RootMeanSquaredError,
            MetricType.Accuracy => Accuracy,
            MetricType.Precision => Precision,
            MetricType.Recall => Recall,
            MetricType.F1Score => F1Score,
            _ => throw new ArgumentException($"Metric {metricType} is not available in ErrorStats.", nameof(metricType)),
        };
    }

    /// <summary>
    /// Checks if a specific metric is available in this ErrorStats instance.
    /// </summary>
    /// <param name="metricType">The type of metric to check for.</param>
    /// <returns>True if the metric is available, false otherwise.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b>
    /// This method allows you to check if a particular metric is available before trying to get its value.
    /// It's useful when you're not sure if a specific metric was calculated for this set of errors.</para>
    /// <para>For example:</para>
    /// <code>
    /// if (stats.HasMetric(MetricType.MAE))
    /// {
    ///     var maeValue = stats.GetMetric(MetricType.MAE);
    ///     // Use maeValue...
    /// }
    /// </code>
    /// <para>This prevents errors that might occur if you try to access a metric that wasn't calculated.</para>
    /// </remarks>
    public bool HasMetric(MetricType metricType)
    {
        return IsApplicable && metricType switch
        {
            MetricType.MAE => true,
            MetricType.MSE => true,
            MetricType.RMSE => true,
            MetricType.MAPE => true,
            MetricType.MeanBiasError => true,
            MetricType.MedianAbsoluteError => true,
            MetricType.MaxError => true,
            MetricType.TheilUStatistic => true,
            MetricType.DurbinWatsonStatistic => true,
            MetricType.SampleStandardError => true,
            MetricType.PopulationStandardError => true,
            MetricType.AIC => true,
            MetricType.BIC => true,
            MetricType.AICAlt => true,
            MetricType.AUCPR => true,
            MetricType.AUCROC => true,
            MetricType.SMAPE => true,
            MetricType.MeanSquaredLogError => true,
            MetricType.CRPS => true,
            MetricType.MeanAbsoluteError => true,
            MetricType.MeanSquaredError => true,
            MetricType.RootMeanSquaredError => true,
            MetricType.Accuracy => true,
            MetricType.Precision => true,
            MetricType.Recall => true,
            MetricType.F1Score => true,
            _ => false,
        };
    }
}
