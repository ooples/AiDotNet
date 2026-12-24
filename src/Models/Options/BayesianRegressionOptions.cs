using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Bayesian regression algorithms.
/// </summary>
/// <typeparam name="T">The data type used by the regression model.</typeparam>
/// <remarks>
/// <para>
/// Bayesian regression is a statistical approach that applies Bayes' theorem to regression analysis.
/// Unlike traditional regression which produces point estimates, Bayesian regression provides probability
/// distributions for the model parameters, allowing for uncertainty quantification in predictions.
/// </para>
/// <para><b>For Beginners:</b> Bayesian regression is like traditional regression (finding relationships between 
/// variables) but with an added layer of confidence information. Instead of just saying "we think y = 2x + 3," 
/// Bayesian regression says "we think y = 2x + 3, and we're 90% confident that the 2 is between 1.8 and 2.2." 
/// This approach is especially useful when you have limited data or want to incorporate prior knowledge about 
/// what the relationship might be. It helps you understand not just what the relationship is, but also how certain 
/// you can be about that relationship.</para>
/// </remarks>
public class BayesianRegressionOptions<T> : RegressionOptions<T>
{
    /// <summary>
    /// Gets or sets the precision (one over the variance) of the coefficients' prior, or null to estimate it from the data.
    /// </summary>
    /// <value>The prior precision, defaulting to null: estimated.</value>
    /// <remarks>
    /// <para>
    /// The estimate maximizes the evidence, as in Bishop (2006, Sec. 3.5), MacKay (1992) and Tipping (2001), and equals <c>lambda_</c> of
    /// scikit-learn's <c>BayesianRidge</c>. The intercept is not part of the prior.
    /// </para>
    /// <para><b>For Beginners:</b> This is how strongly you believe that the coefficients are close to zero before seeing
    /// any data. Leave it empty and the model finds the value that explains your data best. Set it only when you know it.</para>
    /// </remarks>
    public double? Alpha { get; set; }

    /// <summary>
    /// Gets or sets the precision (one over the variance) of the noise in the targets, or null to estimate it from the data.
    /// </summary>
    /// <value>The noise precision, defaulting to null: estimated.</value>
    /// <remarks>
    /// <para>The estimate equals <c>alpha_</c> of scikit-learn's <c>BayesianRidge</c>.</para>
    /// <para><b>For Beginners:</b> This is how much you trust your measurements. If you know that your targets are off by
    /// about 0.5, the precision is 1 / (0.5 * 0.5) = 4. Leave it empty and the model works the noise out itself.</para>
    /// </remarks>
    public double? Beta { get; set; }

    /// <summary>
    /// Gets or sets how many times the estimates of <see cref="Alpha"/> and <see cref="Beta"/> are updated at most.
    /// </summary>
    /// <value>The iteration limit, defaulting to 300 as in scikit-learn.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The model improves its two estimates step by step. It usually needs fewer than 20
    /// steps; this is the safety limit.</para>
    /// </remarks>
    public int MaxIterations { get; set; } = 300;

    /// <summary>
    /// Gets or sets how small the change of the coefficients (the sum of absolute differences) between two updates must be
    /// to stop.
    /// </summary>
    /// <value>The tolerance, defaulting to 0.001 as in scikit-learn.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When another step hardly changes the coefficients, the model stops. The value is in
    /// the units of the coefficients, so use a smaller one when your targets are very small numbers.</para>
    /// </remarks>
    public double Tolerance { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets the type of kernel function to use in the regression model.
    /// </summary>
    /// <value>The kernel type, defaulting to Linear.</value>
    /// <remarks>
    /// <para>
    /// The kernel function determines how the algorithm measures similarity between data points,
    /// which affects how it generalizes from observed data points to make predictions.
    /// </para>
    /// <para><b>For Beginners:</b> The kernel type determines what kind of relationship the model can find between 
    /// your variables. The default Linear kernel looks for straight-line relationships (like y = mx + b). Other options include:
    /// <list type="bullet">
    ///   <item>RBF (Radial Basis Function): Can find complex, curvy relationships</item>
    ///   <item>Polynomial: Can find relationships with curves like y = x² + 2x + 1</item>
    ///   <item>Sigmoid: Useful for S-shaped relationships</item>
    /// </list>
    /// If you're not sure which to use, start with Linear for simplicity, then try RBF if you suspect the relationship 
    /// might be more complex than a straight line.</para>
    /// </remarks>
    [PaperDefault(KernelType.Linear, Source = "Bishop 2006, Sec. 3.3: Bayesian linear regression")]
    public KernelType KernelType { get; set; } = KernelType.Linear;

    /// <summary>
    /// Gets or sets the gamma parameter used in RBF, Polynomial, and Sigmoid kernels.
    /// </summary>
    /// <value>The gamma value, defaulting to 1.0.</value>
    /// <remarks>
    /// <para>
    /// Gamma defines how far the influence of a single training example reaches, with low values meaning 'far'
    /// and high values meaning 'close'. It can be seen as the inverse of the radius of influence of samples
    /// selected by the model as support vectors.
    /// </para>
    /// <para><b>For Beginners:</b> Gamma controls how much influence each data point has on its surroundings. 
    /// Think of it like the radius of influence around each point. A high gamma value means each point only influences 
    /// predictions very close to it (creating a more complex, potentially wiggly model). A low gamma means each point 
    /// influences a wider area (creating a smoother model). This parameter only matters when using non-linear kernels 
    /// like RBF, Polynomial, or Sigmoid. The default value of 1.0 is a good starting point, but you might need to 
    /// adjust it based on your specific data.</para>
    /// </remarks>
    public double Gamma { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the independent term (coef0) in Polynomial and Sigmoid kernels.
    /// </summary>
    /// <value>The coef0 value, defaulting to 0.0.</value>
    /// <remarks>
    /// <para>
    /// This parameter is only significant for Polynomial and Sigmoid kernels. For the Polynomial kernel,
    /// it controls the degree of homogeneity. For the Sigmoid kernel, it defines the vertical shift.
    /// </para>
    /// <para><b>For Beginners:</b> This is an additional parameter that affects how Polynomial and Sigmoid kernels work. 
    /// For Polynomial kernels, it adds a constant term to the equation (like the "+c" in "y = x² + x + c"). 
    /// For Sigmoid kernels, it shifts the S-curve up or down. The default value of 0.0 works well in most cases. 
    /// You can safely ignore this parameter if you're using the Linear or RBF kernel types.</para>
    /// </remarks>
    public double Coef0 { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets the degree of the Polynomial kernel.
    /// </summary>
    /// <value>The polynomial degree, defaulting to 3.</value>
    /// <remarks>
    /// <para>
    /// This parameter is only used when the KernelType is set to Polynomial. It determines the highest
    /// power in the polynomial equation.
    /// </para>
    /// <para><b>For Beginners:</b> If you're using the Polynomial kernel, this sets the highest power in your equation. 
    /// For example, a value of 3 (the default) allows the model to find relationships up to cubic terms (like y = ax³ + bx² + cx + d). 
    /// A higher degree can capture more complex relationships but risks overfitting to your training data. A value of 1 would 
    /// be equivalent to a linear model, while 2 would allow quadratic relationships. This parameter is ignored if you're not 
    /// using the Polynomial kernel type.</para>
    /// </remarks>
    public int PolynomialDegree { get; set; } = 3;

    /// <summary>
    /// Gets or sets the matrix decomposition method used for solving linear systems.
    /// </summary>
    /// <value>The decomposition type, defaulting to Lu.</value>
    /// <remarks>
    /// <para>
    /// Matrix decomposition is a numerical method used to solve the linear algebra problems that arise
    /// during Bayesian regression. Different decomposition methods offer trade-offs between
    /// numerical stability, computational efficiency, and applicability to different types of matrices.
    /// </para>
    /// <para><b>For Beginners:</b> This is a technical setting about how the math is solved behind the scenes. 
    /// The default LU decomposition works well for most problems. Other options include:
    /// <list type="bullet">
    ///   <item>Cholesky: Faster but requires positive definite matrices</item>
    ///   <item>QR: More stable for ill-conditioned problems</item>
    ///   <item>SVD: Most stable but slowest option</item>
    /// </list>
    /// Unless you're experiencing numerical issues or working with very large datasets, you can leave this at the default value.</para>
    /// </remarks>
    public MatrixDecompositionType DecompositionType { get; set; } = MatrixDecompositionType.Lu;

    /// <summary>
    /// Gets or sets the gamma parameter for the Laplacian kernel.
    /// </summary>
    /// <value>The Laplacian gamma value, defaulting to 1.0.</value>
    /// <remarks>
    /// <para>
    /// This parameter is only used when the KernelType is set to Laplacian. It controls the
    /// width of the exponential function in the Laplacian kernel.
    /// </para>
    /// <para><b>For Beginners:</b> This is similar to the regular Gamma parameter, but specifically for the Laplacian kernel 
    /// (if you choose to use it). The Laplacian kernel is less commonly used than RBF but can be better for certain types of data. 
    /// A higher value creates a more complex model that fits training data more closely, while a lower value creates a smoother model. 
    /// The default value of 1.0 is a good starting point if you decide to use the Laplacian kernel. This parameter is ignored if 
    /// you're using any other kernel type.</para>
    /// </remarks>
    public double LaplacianGamma { get; set; } = 1.0;
}
