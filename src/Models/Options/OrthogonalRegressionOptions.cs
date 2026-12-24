namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Orthogonal Regression (also known as Total Least Squares), which minimizes 
/// the perpendicular distances from data points to the fitted model, accounting for errors in both 
/// dependent and independent variables.
/// </summary>
/// <remarks>
/// <para>
/// Orthogonal Regression differs from standard regression techniques by considering measurement errors 
/// in both the predictor (independent) and response (dependent) variables. While ordinary least squares 
/// regression minimizes vertical distances from points to the regression line, orthogonal regression 
/// minimizes perpendicular distances, making it more appropriate when both variables contain measurement 
/// error or uncertainty. This approach is particularly valuable in fields like physics, chemistry, and 
/// engineering where measurement instruments may introduce errors in all variables. The algorithm typically 
/// employs singular value decomposition or iterative methods to find the optimal solution.
/// </para>
/// <para><b>For Beginners:</b> Orthogonal Regression is a special type of regression that treats all variables fairly when finding patterns.
/// 
/// In standard regression:
/// - We assume that only the y-variable (what we're predicting) contains errors
/// - We minimize the vertical distances from points to the line
/// 
/// Imagine measuring the heights and weights of people:
/// - Standard regression assumes heights are measured perfectly, only weights have errors
/// - Orthogonal regression recognizes that both height AND weight measurements have errors
/// 
/// This matters because:
/// - When both variables have measurement errors, standard regression can give biased results
/// - Orthogonal regression fits a line that's "fair" to both variables
/// - The line minimizes the perpendicular distance from points to the line, not just vertical distance
/// 
/// This technique is especially useful in scientific applications where:
/// - All measurements come from instruments with known error rates
/// - We're looking for true physical relationships rather than just predictions
/// - The variables play symmetrical roles rather than strictly "input" and "output"
/// 
/// This class lets you configure how the orthogonal regression algorithm works, controlling
/// its precision, computational limits, and data preprocessing.
/// </para>
/// </remarks>
public class OrthogonalRegressionOptions<T> : RegressionOptions<T>
{
    /// <summary>
    /// Gets or sets how exactly the fit with an L2 penalty determines its solution.
    /// </summary>
    /// <value>The relative precision, defaulting to 1e-14.</value>
    /// <remarks>
    /// <para>
    /// With a penalty the coefficients depend on one number, the shift of the diagonal of X'X. It is found by halving an
    /// interval until its relative width is below this value. Without a penalty the solution is computed directly, and this
    /// setting has no effect.
    /// </para>
    /// <para><b>For Beginners:</b> Smaller values give more correct digits. The default gives almost all digits a double can
    /// hold and still takes no noticeable time, so there is rarely a reason to change it.
    /// </para>
    /// </remarks>
    public double Tolerance
    {
        get => _tolerance;
        set => _tolerance = value > 0.0 && !double.IsInfinity(value)
            ? value
            : throw new ArgumentOutOfRangeException(nameof(Tolerance), "Tolerance must be a positive number.");
    }

    private double _tolerance = 1e-14;

    /// <summary>
    /// Gets or sets how often the fit with an L2 penalty may halve its interval.
    /// </summary>
    /// <value>The maximum number of halvings, defaulting to 100.</value>
    /// <remarks>
    /// <para>
    /// About fifty reach the default <see cref="Tolerance"/>. Without a penalty the solution is computed directly, and this
    /// setting has no effect.
    /// </para>
    /// <para><b>For Beginners:</b> Every step doubles the precision of the solution. The fit stops when it is precise enough
    /// or after this many steps.
    /// </para>
    /// </remarks>
    public int MaxIterations
    {
        get => _maxIterations;
        set => _maxIterations = value > 0
            ? value
            : throw new ArgumentOutOfRangeException(nameof(MaxIterations), "MaxIterations must be positive.");
    }

    private int _maxIterations = 100;

    /// <summary>
    /// Gets or sets whether to standardize variables before fitting the model.
    /// </summary>
    /// <value>Whether to scale variables, defaulting to true.</value>
    /// <remarks>
    /// <para>
    /// This parameter determines whether the input variables should be standardized (scaled to have
    /// zero mean and unit variance) before fitting the orthogonal regression model. Standardization
    /// is particularly important for orthogonal regression because the method minimizes perpendicular
    /// distances, which are directly affected by the scale of each variable. Without standardization,
    /// variables with larger scales would dominate the optimization. By default, this is set to true,
    /// which ensures that variables with different units or scales contribute equally to the model fit.
    /// The standardization is reversed when making predictions, so outputs are returned in the original scale.
    /// </para>
    /// <para><b>For Beginners:</b> This setting determines whether the algorithm should
    /// adjust all variables to a similar scale before finding the best fit.
    /// 
    /// The default value of true means:
    /// - Before fitting, all variables are rescaled to have similar ranges
    /// - This ensures that no variable dominates just because it uses larger numbers
    /// 
    /// For example, if you're relating:
    /// - Age (typically 0-100 years) and
    /// - Income (typically thousands or tens of thousands of dollars)
    /// 
    /// Without scaling:
    /// - Income would dominate the calculations because its numbers are much larger
    /// - The resulting line might fit the income well but ignore patterns in age
    /// 
    /// With scaling (the default):
    /// - Both variables are adjusted to similar ranges (typically mean 0, variance 1)
    /// - The resulting line treats both variables fairly
    /// 
    /// You might want to set this to false if:
    /// - Your variables are already on the same scale
    /// - You specifically want variables with larger values to have more influence
    /// - You have domain-specific reasons to preserve the original scales
    /// 
    /// In most cases, leaving this set to true is recommended, especially when
    /// variables have different units or widely different numerical ranges.
    /// </para>
    /// </remarks>
    public bool ScaleVariables { get; set; } = true;

    /// <summary>
    /// Gets or sets the matrix decomposition that finds the solution.
    /// </summary>
    /// <value>The matrix decomposition type, defaulting to SVD decomposition.</value>
    /// <remarks>
    /// <para>
    /// <see cref="MatrixDecompositionType.Svd"/> uses the singular vectors of the data. <see
    /// cref="MatrixDecompositionType.Eigen"/> uses the eigenvectors of the matrix of cross-products instead, which is faster
    /// for many rows and few features but loses about half of the digits when features are almost collinear. Training refuses
    /// the other types, which give neither.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls the mathematical method behind the fit. Keep the default unless you
    /// have a very large number of rows.
    /// </para>
    /// </remarks>
    public MatrixDecompositionType DecompositionType { get; set; } = MatrixDecompositionType.Svd;
}
