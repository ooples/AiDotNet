namespace AiDotNet.Enums.AlgorithmTypes;

/// <summary>
/// Represents different algorithm types for LU decomposition of matrices.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> LU decomposition is a way to break down a matrix into two simpler parts that make 
/// calculations much easier and faster.
/// 
/// Imagine you have a complex math problem (the matrix) that you need to solve. LU decomposition breaks this problem 
/// into two simpler pieces:
/// 
/// 1. L - A lower triangular matrix (has values only on and below the diagonal)
/// 2. U - An upper triangular matrix (has values only on and above the diagonal)
/// 
/// So instead of solving one complex problem, you can solve two simpler ones in sequence.
/// 
/// Why is this important in AI and machine learning?
/// 
/// 1. Solving Linear Systems: Many AI algorithms need to solve equations like Ax = b. LU decomposition makes 
///    this much faster.
/// 
/// 2. Matrix Inversion: Finding the inverse of a matrix becomes much easier with LU decomposition.
/// 
/// 3. Determinant Calculation: The determinant (a special number associated with a matrix) can be easily 
///    calculated from the LU decomposition.
/// 
/// 4. Efficient Repeated Solving: If you need to solve multiple problems with the same matrix but different 
///    right-hand sides, LU decomposition lets you do the hard work just once.
/// 
/// 5. Feature Transformation: In machine learning, LU decomposition can help transform features to make 
///    algorithms work better.
/// 
/// This enum specifies which specific algorithm to use for performing the LU decomposition, as different 
/// methods have different performance characteristics depending on the matrix properties.
/// </para>
/// </remarks>
public enum LuAlgorithmType
{

    /// <summary>
    /// Uses LU decomposition with partial pivoting for improved numerical stability.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Partial pivoting is a technique that makes LU decomposition more reliable by rearranging 
    /// the rows of the matrix during the calculation.
    /// 
    /// Imagine you're cooking a complex recipe. Partial pivoting is like making sure you always use the 
    /// strongest ingredient available at each step to avoid the recipe failing.
    /// 
    /// Without pivoting, if a very small number (close to zero) appears in a critical position, it can cause 
    /// large calculation errors. Partial pivoting prevents this by swapping rows to get larger numbers in 
    /// these critical positions.
    /// 
    /// The Partial Pivoting method:
    /// 
    /// 1. Is much more numerically stable than basic Doolittle or Crout
    /// 
    /// 2. Works well for general matrices, even those that would cause problems for basic methods
    /// 
    /// 3. Keeps track of row permutations using a permutation matrix or vector
    /// 
    /// 4. Is the standard choice for most practical applications
    /// 
    /// In machine learning, this stability is crucial when working with real-world data that might be 
    /// ill-conditioned or when high precision is required, such as in complex optimization problems or 
    /// when working with features that have very different scales.
    /// </para>
    /// </remarks>
    PartialPivoting,

    /// <summary>
    /// Uses LU decomposition with complete pivoting for maximum numerical stability.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Complete pivoting takes the stability idea from partial pivoting even further by 
    /// rearranging both rows AND columns during the calculation.
    /// 
    /// Extending our cooking analogy, complete pivoting is like reorganizing both your ingredients (rows) 
    /// AND your cooking steps (columns) to ensure the best possible outcome.
    /// 
    /// Complete pivoting looks for the largest element in the entire remaining submatrix at each step, not 
    /// just in a single column.
    /// 
    /// The Complete Pivoting method:
    /// 
    /// 1. Provides the best possible numerical stability
    /// 
    /// 2. Is useful for very ill-conditioned matrices (matrices that are almost singular)
    /// 
    /// 3. Requires more computation than partial pivoting
    /// 
    /// 4. Keeps track of both row and column permutations
    /// 
    /// This method is the most robust choice when working with extremely challenging matrices where even 
    /// partial pivoting might not be sufficient.
    /// 
    /// In machine learning, complete pivoting might be necessary when working with highly correlated features, 
    /// in sensitive numerical optimization problems, or when implementing algorithms that require extremely 
    /// high precision.
    /// </para>
    /// </remarks>
    CompletePivoting
}
