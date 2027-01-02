using AiDotNet.Helpers;

namespace AiDotNet.Regression;

/// <summary>
/// Walks a regression model's numeric weight tensors, vectors, and scalars in a single canonical
/// order for <c>ParameterCount</c>, <c>GetParameters</c>, and <c>SetParameters</c>, so count,
/// read, and write surfaces cannot drift apart.
/// </summary>
internal sealed class RegressionParameterVisitor<T>
{
    private enum Mode
    {
        Count,
        Read,
        Write
    }

    private readonly Mode _mode;
    private readonly Vector<T>? _buffer;
    private long _count;
    private int _offset;

    private RegressionParameterVisitor(Mode mode, Vector<T>? buffer)
    {
        _mode = mode;
        _buffer = buffer;
    }

    public static RegressionParameterVisitor<T> ForCount() => new(Mode.Count, null);

    public static RegressionParameterVisitor<T> ForRead(long parameterCount)
        => new(Mode.Read, new Vector<T>(ParameterCountHelper.ToFlatVectorSize(parameterCount)));

    public static RegressionParameterVisitor<T> ForWrite(Vector<T> source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        return new(Mode.Write, source);
    }

    public long Count => _count;

    public Vector<T> Result => _buffer ?? new Vector<T>(0);

    public void Scalar(ref T value)
    {
        switch (_mode)
        {
            case Mode.Count:
                _count = checked(_count + 1);
                break;
            case Mode.Read:
                if (_buffer is not null)
                {
                    _buffer[_offset++] = value;
                }
                break;
            case Mode.Write:
                if (_buffer is not null)
                {
                    value = _buffer[_offset++];
                }
                break;
        }
    }

    public void Vector(Vector<T>? value)
    {
        if (value is null || value.Length == 0)
        {
            return;
        }

        int length = value.Length;
        switch (_mode)
        {
            case Mode.Count:
                _count = checked(_count + length);
                break;
            case Mode.Read:
                if (_buffer is not null)
                {
                    value.AsSpan().CopyTo(_buffer.AsWritableSpan().Slice(_offset, length));
                    _offset += length;
                }
                break;
            case Mode.Write:
                if (_buffer is not null)
                {
                    _buffer.AsSpan().Slice(_offset, length).CopyTo(value.AsWritableSpan());
                    _offset += length;
                }
                break;
        }
    }

    public void Matrix(Matrix<T>? value)
    {
        if (value is null || value.Rows == 0 || value.Columns == 0)
        {
            return;
        }

        int length = checked(value.Rows * value.Columns);
        switch (_mode)
        {
            case Mode.Count:
                _count = checked(_count + length);
                break;
            case Mode.Read:
                if (_buffer is not null)
                {
                    value.AsSpan().CopyTo(_buffer.AsWritableSpan().Slice(_offset, length));
                    _offset += length;
                }
                break;
            case Mode.Write:
                if (_buffer is not null)
                {
                    _buffer.AsSpan().Slice(_offset, length).CopyTo(value.AsWritableSpan());
                    _offset += length;
                }
                break;
        }
    }

    public void Vectors(IReadOnlyList<Vector<T>>? values)
    {
        if (values is null)
        {
            return;
        }

        for (int i = 0; i < values.Count; i++)
        {
            Vector(values[i]);
        }
    }

    public void Matrices(IReadOnlyList<Matrix<T>>? values)
    {
        if (values is null)
        {
            return;
        }

        for (int i = 0; i < values.Count; i++)
        {
            Matrix(values[i]);
        }
    }
}
