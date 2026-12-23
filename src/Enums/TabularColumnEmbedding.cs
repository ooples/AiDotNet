namespace AiDotNet.Enums;

/// <summary>
/// How a tabular network marks which column a category belongs to.
/// </summary>
/// <remarks>
/// <para>Huang et al. 2020, "TabTransformer", appendix A, compares the three.</para>
/// <para><b>For Beginners:</b> A 2 in the column "color" means something else than a 2 in the column "city". Besides its
/// own vector, each category can carry a vector shared by its whole column, which makes that difference easy to learn.</para>
/// </remarks>
public enum TabularColumnEmbedding
{
    /// <summary>No vector for the column.</summary>
    None,

    /// <summary>A part of each category's vector is the same for the whole column.</summary>
    Concatenate,

    /// <summary>A full-width vector of the column is added to the vector of the category.</summary>
    Add,
}
