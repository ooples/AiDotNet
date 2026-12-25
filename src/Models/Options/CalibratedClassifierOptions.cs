using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for calibrated classifiers.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Calibration improves the probability estimates from classifiers.
///
/// Choose your method based on your needs:
/// - <b>Platt Scaling</b>: Good for SVMs and linear models. Assumes S-shaped transformation.
/// - <b>Isotonic Regression</b>: Non-parametric, very flexible. Best with lots of data.
/// - <b>Beta Calibration</b>: More flexible than Platt, handles asymmetric distortions.
/// - <b>Temperature Scaling</b>: Simple and effective for neural networks.
///
/// Key settings:
/// - Use cross-validation (CrossValidationFolds > 1) for better calibration with less data
/// - More CV folds = better calibration but slower training
/// - Set Seed to repeat how the rows are split; the base classifier has a seed of its own
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class CalibratedClassifierOptions<T> : ClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the calibration method.
    /// </summary>
    /// <value>Default is PlattScaling.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b></para>
    /// <list type="bullet">
    /// <item><description>PlattScaling: Fits a sigmoid curve. Good default choice.</description></item>
    /// <item><description>IsotonicRegression: Non-parametric. Needs more data but very flexible.</description></item>
    /// <item><description>BetaCalibration: Like Platt but more flexible. Good for asymmetric distortions.</description></item>
    /// <item><description>TemperatureScaling: Single parameter. Best for neural networks.</description></item>
    /// </list>
    /// </remarks>
    public ProbabilityCalibrationMethod CalibrationMethod { get; set; } = ProbabilityCalibrationMethod.PlattScaling;

    /// <summary>
    /// Gets or sets the number of cross-validation folds.
    /// </summary>
    /// <value>Default is 5. Set to 1 to use holdout validation instead.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Cross-validation gives better calibration because it uses
    /// all data for both training and calibration (out-of-fold predictions). Every fold holds the classes in the
    /// same proportions. Set to 1
    /// only if you have a lot of data or need faster training.</para>
    /// </remarks>
    public int CrossValidationFolds { get; set; } = 5;

    /// <summary>
    /// Gets or sets whether to keep one calibrated model per fold and predict with their mean.
    /// </summary>
    /// <value>
    /// Default is <see cref="CalibrationEnsemble.Automatic"/>: on for isotonic regression, off for the other methods. This is
    /// <c>ensemble</c> in scikit-learn's CalibratedClassifierCV.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Averaging several models often gives better probabilities with isotonic regression, but
    /// predicting takes longer and the saved model is larger.</para>
    /// <para>
    /// The default rests on a comparison with 6 data sets (60 to 4000 training rows, 2 to 10 classes) and three classifiers
    /// (linear SVC, SVC, Gaussian naive Bayes), so 18 cases per method, with 5 folds. On against off:
    /// </para>
    /// <list type="bullet">
    /// <item><description>Isotonic regression: lower log loss in 14 cases (mean 0.447 against 0.607), lower Brier score in 13
    /// (0.224 against 0.237), lower calibration error in 3 (0.061 against 0.062).</description></item>
    /// <item><description>Platt scaling: lower log loss in 8 cases (mean 0.423 against 0.408), lower Brier score in 6 (0.234
    /// against 0.223), lower calibration error in 2 (0.094 against 0.062).</description></item>
    /// <item><description>Predicting took about 5 times as long. The saved model was typically 4.4 times as large with Platt
    /// scaling and 2.4 times with isotonic regression.</description></item>
    /// </list>
    /// <para>So the gain with isotonic regression is in log loss and Brier score, not in calibration error. Beta calibration
    /// and temperature scaling were not compared.</para>
    /// </remarks>
    public CalibrationEnsemble Ensemble { get; set; } = CalibrationEnsemble.Automatic;

    /// <summary>
    /// Gets or sets the fraction of data to use for calibration when not using cross-validation.
    /// </summary>
    /// <value>Default is 0.2 (20% holdout for calibration).</value>
    /// <remarks>
    /// Only used when CrossValidationFolds = 1.
    /// </remarks>
    public double CalibrationSetFraction { get; set; } = 0.2;
}
