namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Naive Bayes classifiers.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Naive Bayes classifiers are probabilistic classifiers based on Bayes' theorem with the
/// "naive" assumption of conditional independence between features given the class label.
/// Despite this simplifying assumption, Naive Bayes often performs well in practice.
/// </para>
/// <para><b>For Beginners:</b> Naive Bayes is one of the simplest and most effective classifiers.
///
/// How it works:
/// 1. During training, it learns the probability of each class and the probability of
///    each feature value given each class
/// 2. During prediction, it uses Bayes' theorem to calculate the probability of each class
///    given the observed features
/// 3. It returns the class with the highest probability
///
/// The "naive" assumption is that features are independent given the class. For example,
/// in spam detection, the words "free" and "win" might both indicate spam, but the model
/// assumes they contribute independently to that prediction.
///
/// Despite this unrealistic assumption, Naive Bayes often works surprisingly well!
/// </para>
/// </remarks>
public class NaiveBayesOptions<T> : ClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the smoothing parameter (alpha) for Laplace/additive smoothing.
    /// </summary>
    /// <value>
    /// A smoothing value of zero or more, defaulting to 1.0 (Laplace smoothing). GaussianNaiveBayes has no use for it.
    /// Set to 0.0 for no smoothing (not recommended).
    /// </value>
    /// <remarks>
    /// <para>
    /// Smoothing prevents zero probabilities when a feature value was not observed for a class
    /// in the training data. Laplace smoothing (alpha=1.0) is most common, but smaller values
    /// (like 0.1 or 0.01) may work better in some cases.
    /// </para>
    /// <para><b>For Beginners:</b> Smoothing solves the "zero probability" problem.
    ///
    /// Imagine training a spam classifier on emails. If the word "congratulations" never
    /// appeared in your spam training examples, without smoothing the model would say
    /// ANY email containing "congratulations" has ZERO probability of being spam.
    /// That's too extreme!
    ///
    /// Smoothing adds a small count to all feature values so nothing has zero probability:
    /// - Alpha = 1.0: Laplace smoothing (default, works well in most cases)
    /// - Alpha = 0.1-0.5: Lighter smoothing (can improve accuracy with enough data)
    /// - Alpha = 0.0: No smoothing (risky - avoid unless you're sure all features appear)
    ///
    /// For most applications, the default of 1.0 is a safe choice.
    /// </para>
    /// </remarks>
    public double Alpha { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets whether to fit class prior probabilities from the data.
    /// </summary>
    /// <value>
    /// True (default) to learn class priors from training data;
    /// false to use uniform priors (all classes equally likely a priori).
    /// </value>
    /// <remarks>
    /// <para>
    /// Class priors represent the probability of each class before seeing any features.
    /// When FitPriors is true, these are estimated from the training data frequencies.
    /// When false, all classes are assumed equally likely, which can be useful when
    /// the training data is not representative of the true class distribution.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how the model handles class imbalance.
    ///
    /// Example: In a medical dataset, 95% of samples are healthy, 5% have a disease.
    ///
    /// With FitPriors = true (default):
    /// - The model learns that healthy is much more common
    /// - It will be more likely to predict "healthy" by default
    /// - This reflects the real-world probability
    ///
    /// With FitPriors = false:
    /// - The model treats healthy and diseased as equally likely a priori
    /// - It focuses purely on the feature evidence
    /// - May be better if you want to catch more disease cases
    ///
    /// Use false when your training data doesn't reflect the true distribution,
    /// or when you want equal consideration for all classes regardless of frequency.
    /// </para>
    /// </remarks>
    public bool FitPriors { get; set; } = true;

    /// <summary>
    /// Gets or sets custom class prior probabilities.
    /// </summary>
    /// <value>
    /// An array of prior probabilities for each class, in the order of the sorted labels, or null to estimate from data.
    /// GaussianNaiveBayes requires that they sum to 1, as scikit-learn does; for the others only their ratios matter.
    /// </value>
    /// <remarks>
    /// <para>
    /// Custom priors allow you to specify the prior probability for each class explicitly.
    /// This is useful when you have domain knowledge about the true class distribution
    /// that differs from the training data distribution.
    /// </para>
    /// <para><b>For Beginners:</b> This lets you tell the model how common each class is.
    ///
    /// Example: You're building a fraud detector with training data that has equal fraud/legitimate.
    /// But in reality, only 1% of transactions are fraudulent.
    ///
    /// You can set: ClassPriors = [0.99, 0.01]
    ///
    /// This tells the model that even before looking at features:
    /// - A transaction has 99% chance of being legitimate
    /// - A transaction has 1% chance of being fraudulent
    ///
    /// Leave this as null (default) to learn priors from your training data.
    /// </para>
    /// </remarks>
    public double[]? ClassPriors { get; set; }

    /// <summary>
    /// Gets or sets a smoothing value for each feature, in place of <see cref="Alpha"/>.
    /// </summary>
    /// <value>
    /// Null (the default) smooths every feature by Alpha, else one value of zero or more per feature. It is scikit-learn's
    /// alpha given as an array. GaussianNaiveBayes has no use for it.
    /// </value>
    public double[]? FeatureAlphas { get; set; }

    /// <summary>
    /// Gets or sets how much of the largest variance of any feature is added to every variance, for GaussianNaiveBayes.
    /// </summary>
    /// <value>Default is 1e-9, as scikit-learn's var_smoothing.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A feature that never changes within a class has a variance of zero, which nothing can be
    /// divided by. Adding a tiny amount to every variance prevents that. A larger value, such as 0.01, makes the model less
    /// sure of itself, which can help with little data.</para>
    /// </remarks>
    public double VarianceSmoothing { get; set; } = 1e-9;

    /// <summary>
    /// Gets or sets the least number of categories of the features, for CategoricalNaiveBayes.
    /// </summary>
    /// <value>
    /// Null (the default) takes the categories the training rows contain. Otherwise one number for all features, or one per
    /// feature.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A category that training never saw is an error at prediction. If you know that a feature
    /// can take the values 0 to 6, set 7 here, and a missing one gets a small probability instead.</para>
    /// </remarks>
    public int[]? MinCategories { get; set; }

    /// <summary>
    /// Checks that the options are usable.
    /// </summary>
    /// <exception cref="InvalidOperationException">An option is out of range.</exception>
    public void Validate()
    {
        if (!Usable(Alpha)) throw new InvalidOperationException($"Alpha must be finite and zero or more, but is {Alpha}.");
        if (FeatureAlphas is { } alphas && !alphas.All(Usable))
            throw new InvalidOperationException("FeatureAlphas must be finite and zero or more.");
        if (ClassPriors is { } priors && (!priors.All(Usable) || !priors.Any(p => p > 0.0)))
            throw new InvalidOperationException("ClassPriors must be finite and zero or more, with at least one above zero.");
        if (!Usable(VarianceSmoothing))
            throw new InvalidOperationException($"VarianceSmoothing must be finite and zero or more, but is {VarianceSmoothing}.");
        if (MinCategories is { } categories && (categories.Length == 0 || categories.Any(n => n < 1)))
            throw new InvalidOperationException("MinCategories must hold numbers of at least 1.");
    }

    internal double AlphaOf(int feature) => FeatureAlphas is { } alphas ? alphas[feature] : Alpha;

    private static bool Usable(double value) => value >= 0.0 && !double.IsInfinity(value);
}
