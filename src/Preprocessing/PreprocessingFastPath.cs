using System.Buffers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing;

/// <summary>
/// Guards shared by the direct CPU fast paths of the preprocessing transformers.
/// </summary>
internal static class PreprocessingFastPath
{
    /// <summary>
    /// True when <paramref name="selected"/> covers every one of the <paramref name="columns"/> columns, so a fast
    /// path may skip its membership mask. Decided by membership, not by length: explicit selections may repeat an
    /// index (for example <c>[0, 0]</c> on two columns selects only column 0), which a length test would treat as
    /// selecting every column.
    /// </summary>
    internal static bool CoversAllColumns(int[] selected, int columns)
    {
        if (selected.Length != columns)
        {
            return false;
        }

        // The default selection is 0..columns-1, which needs no scratch.
        bool identity = true;
        for (int i = 0; i < columns; i++)
        {
            if (selected[i] != i)
            {
                identity = false;
                break;
            }
        }

        if (identity)
        {
            return true;
        }

        bool[] seen = ArrayPool<bool>.Shared.Rent(columns);
        try
        {
            Array.Clear(seen, 0, columns);
            for (int i = 0; i < columns; i++)
            {
                int c = selected[i];
                if ((uint)c >= (uint)columns || seen[c])
                {
                    return false;
                }

                seen[c] = true;
            }

            return true;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(seen);
        }
    }

    /// <summary>
    /// Rejects a fitted per-column parameter whose width differs from the data's column count before a fast path
    /// reads it unchecked (same exception as the reference path's ScalerTensorOps parameter check), so corrupt or
    /// edited persisted state raises a managed error instead of reading out of bounds.
    /// </summary>
    internal static void EnsureParameterWidth<T>(Vector<T> parameter, int columns, string name)
    {
        if (parameter.Length != columns)
        {
            throw new ArgumentException(
                $"Parameter has {parameter.Length} entries, but the data has {columns} columns.", name);
        }
    }
}
