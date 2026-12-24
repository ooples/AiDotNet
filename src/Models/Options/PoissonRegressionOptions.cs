namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Poisson Regression, a specialized form of regression analysis used for modeling
/// count data and contingency tables where the dependent variable consists of non-negative integers.
/// </summary>
/// <remarks>
/// <para>
/// Poisson Regression is particularly suited for analyzing count data where the response variable represents
/// the number of occurrences of an event within a fixed period or space. Unlike linear regression, which assumes
/// a normal distribution of errors, Poisson regression assumes the response variable follows a Poisson distribution.
/// This makes it appropriate for cases where data is discrete, non-negative, and often skewed. The model uses a 
/// logarithmic link function to ensure predictions are always positive. Poisson regression is widely used in fields
/// such as epidemiology, insurance (claim counts), ecology (species counts), and marketing (number of purchases).
/// </para>
/// <para><b>For Beginners:</b> Poisson Regression is a technique specially designed for predicting counts of things.
/// 
/// Imagine you want to predict:
/// - How many customers will visit a store each hour
/// - How many calls a support center will receive each day
/// - How many defects will appear in manufactured products
/// 
/// When working with counts:
/// - You never have negative numbers (you can't have -3 customers)
/// - You often have small whole numbers (0, 1, 2, 3, etc.)
/// - The data often clusters near zero with a "long tail" of occasional higher values
/// 
/// Regular regression methods can give nonsensical results for this kind of data (like predicting -2.5 customers).
/// Poisson regression specifically handles count data by:
/// - Always predicting non-negative values
/// - Understanding the special patterns common in count data
/// - Properly handling the case when counts are zero
/// 
/// This class lets you configure how the algorithm searches for the best model to fit your count data.
/// </para>
/// </remarks>
public class PoissonRegressionOptions<T> : RegressionOptions<T>
{
    /// <summary>Initializes the default settings.</summary>
    public PoissonRegressionOptions()
    {
    }

    /// <summary>Copies the regression settings and model-specific options.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public PoissonRegressionOptions(PoissonRegressionOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Seed = other.Seed;
        DecompositionMethod = other.DecompositionMethod;
        UseIntercept = other.UseIntercept;
        MaxIterations = other.MaxIterations;
        Tolerance = other.Tolerance;
        DecompositionType = other.DecompositionType;
    }

    /// <summary>
    /// Gets or sets the maximum number of iterations allowed in the model fitting process.
    /// </summary>
    /// <value>The maximum number of iterations, defaulting to 100.</value>
    /// <remarks>
    /// <para>
    /// This parameter controls how many times the algorithm will attempt to refine the model coefficients during
    /// the fitting process. Poisson regression typically uses iterative methods like Iteratively Reweighted Least
    /// Squares (IRLS) to maximize the likelihood function. The algorithm iteratively updates the model parameters
    /// until convergence is reached or the maximum number of iterations is exceeded. Setting this value too low
    /// might prevent the model from converging to an optimal solution, while setting it too high might waste
    /// computational resources if the model has already converged.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how many attempts the algorithm makes to find the best model.
    /// 
    /// The default value of 100 means:
    /// - The algorithm will try up to 100 times to improve its predictions
    /// - It stops earlier if it finds a solution that's good enough (based on the Tolerance setting)
    /// - It stops after 100 attempts even if it hasn't found an ideal solution
    /// 
    /// Think of it like finding the lowest point in a valley while blindfolded:
    /// - You take a step in what seems like the downward direction
    /// - You check if you're lower than before
    /// - You repeat this process, gradually getting closer to the bottom
    /// - MaxIterations is like saying "I'll take at most 100 steps, then stop wherever I am"
    /// 
    /// You might want more iterations (like 500 or 1000):
    /// - For complex datasets where finding the best model is difficult
    /// - When high precision is critical for your application
    /// - If you notice the model isn't converging with the default setting
    /// 
    /// You might want fewer iterations (like 50 or 20):
    /// - For simpler datasets where solutions are found quickly
    /// - When you need faster training times
    /// - In exploratory analysis where approximate solutions are acceptable
    /// </para>
    /// </remarks>
    public int MaxIterations { get; set; } = 100;

    /// <summary>
    /// Gets or sets the convergence tolerance threshold for the model fitting process.
    /// </summary>
    /// <value>The convergence tolerance, defaulting to 1e-6 (0.000001).</value>
    /// <remarks>
    /// <para>
    /// Training stops when a step changes the linear predictor by less than this, relative to its own size (for the log
    /// link: in absolute terms, which is a relative change of the predicted mean).
    /// </para>
    /// <para><b>For Beginners:</b> A smaller value gives more exact coefficients and needs a few more steps. The default
    /// of one millionth is exact enough for almost every use.
    /// </para>
    /// </remarks>
    public double Tolerance { get; set; } = 1e-6;

    /// <summary>
    /// Gets or sets the matrix decomposition type to use when solving the weighted least squares problem.
    /// </summary>
    /// <value>The matrix decomposition type, defaulting to QR decomposition.</value>
    /// <remarks>
    /// <para>
    /// QR, the default, factorizes the weighted features themselves, which keeps the most digits. Every other choice
    /// factorizes the normal equations, which is faster on many rows but squares the condition number. With an L2 penalty
    /// QR stands for the Cholesky solver of ridge regression, and an L1 penalty is solved by coordinate descent whatever
    /// is set here.
    /// </para>
    /// <para><b>For Beginners:</b> This is the mathematical method that solves the equations of each step. The default works
    /// well; you rarely need to change it.
    /// </para>
    /// </remarks>
    public MatrixDecompositionType DecompositionType { get; set; } = MatrixDecompositionType.Qr;
}
