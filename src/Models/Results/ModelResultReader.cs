using System;
using System.IO;
using System.Text;
using Newtonsoft.Json;

namespace AiDotNet.Models.Results;

/// <summary>Reads result envelopes without making a second, UTF-16 copy of the entire file.</summary>
internal static class ModelResultReader
{
    internal static JsonTextReader Open(byte[] data)
    {
        var input = new MemoryStream(data, writable: false);
        var text = new StreamReader(input, new UTF8Encoding(false), detectEncodingFromByteOrderMarks: false, bufferSize: 32768);
        var reader = new JsonTextReader(text) { CloseInput = true };
        if (data.Length >= 1048576)
            reader.ArrayPool = new SnapshotBuffer(LongestLiteral(data));
        return reader;
    }

    // The quoted base64 payload can also be present in the metadata. Estimate
    // the largest contiguous literal for sizing only. Json.NET still owns parsing,
    // escaped strings, validation, conversions and all allocations beyond the hint.
    private static int LongestLiteral(byte[] data)
    {
        int largest = 0;
        for (int start = 0; start < data.Length;)
        {
            int end = Array.IndexOf(data, (byte)'"', start);
            if (end < 0) break;
            largest = Math.Max(largest, end - start);
            start = end + 1;
        }
        return (int)Math.Min(data.Length, largest + 65536L);
    }

    // Json.NET's base64 reader can double its scratch array repeatedly. Only the
    // first long token receives a size hint. The buffer is released with the reader.
    private sealed class SnapshotBuffer(int length) : IArrayPool<char>
    {
        private bool _allocated;

        public char[] Rent(int minimumLength)
        {
            if (!_allocated && minimumLength >= 1048576 && minimumLength <= length)
            {
                _allocated = true;
                return new char[length];
            }
            return new char[minimumLength];
        }

        public void Return(char[]? array)
        {
        }
    }
}
