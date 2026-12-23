namespace AiDotNet.Enums;

/// <summary>
/// What the cells of a table look at in SAINT's attention.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Attention between columns finds out how the values of one row belong together. Attention between rows
/// compares a row with the others that are passed in together, so similar rows can help each other.
/// </para>
/// </remarks>
public enum TabularAttention
{
    /// <summary>The other columns of the same row: the paper's SAINT-s.</summary>
    Columns,

    /// <summary>The other rows of the batch: the paper's SAINT-i.</summary>
    Rows,

    /// <summary>Both in turn: the paper's SAINT.</summary>
    ColumnsAndRows,
}
