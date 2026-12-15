using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.RetrievalAugmentedGeneration.ChunkingStrategies;

/// <summary>
/// Splits structured documents based on header tags (H1, H2, H3, etc.).
/// </summary>
/// <remarks>
/// Ideal for Markdown and HTML documents where headers provide natural semantic boundaries.
/// Preserves document structure and hierarchy.
/// </remarks>
[ComponentType(ComponentType.Chunker)]
[PipelineStage(PipelineStage.DataIngestion)]
public class HeaderBasedTextSplitter : ChunkingStrategyBase
{
    private readonly bool _combineSmallChunks;
    private readonly int _minChunkSize;

    /// <summary>
    /// Initializes a new instance of the <see cref="HeaderBasedTextSplitter"/> class.
    /// </summary>
    /// <param name="chunkSize">Maximum size of each chunk in characters.</param>
    /// <param name="chunkOverlap">The number of characters that should overlap between consecutive chunks.</param>
    /// <param name="minChunkSize">Minimum size for chunk combination.</param>
    /// <param name="combineSmallChunks">Whether to combine small chunks.</param>
    public HeaderBasedTextSplitter(
        int chunkSize,
        int chunkOverlap = 0,
        int minChunkSize = 100,
        bool combineSmallChunks = true)
        : base(chunkSize, chunkOverlap)
    {
        if (minChunkSize < 0)
            throw new ArgumentOutOfRangeException(nameof(minChunkSize), "Min chunk size cannot be negative");

        if (minChunkSize > chunkSize)
            throw new ArgumentOutOfRangeException(nameof(minChunkSize), "Min chunk size cannot exceed max chunk size");

        _minChunkSize = minChunkSize;
        _combineSmallChunks = combineSmallChunks;
    }

    /// <summary>
    /// Core chunking logic that splits text based on header hierarchy.
    /// </summary>
    /// <remarks>
    /// Every header line starts a new chunk; within a section, whole lines are packed while the chunk stays within
    /// <see cref="ChunkingStrategyBase.ChunkSize"/>, and the next chunk starts with the trailing lines of the previous
    /// one that fit in <see cref="ChunkingStrategyBase.ChunkOverlap"/>. A chunk is a range of the source, so its text is
    /// exactly <c>text.Substring(start, end - start)</c> with the original line endings, and a chunk always contains
    /// at least one line not already in the previous chunk. A single line longer than the chunk size is split into
    /// chunk-size pieces.
    /// </remarks>
    protected override IEnumerable<(string Chunk, int StartPosition, int EndPosition)> ChunkCore(string text)
    {
        var lines = LineRanges(text);
        var ranges = new List<(int Start, int End)>();
        var current = new List<int>();
        int fresh = 0;

        void Emit()
        {
            int start = lines[current[0]].Start, end = lines[current[current.Count - 1]].End;
            AddRange(text, start, end, ranges);

            // The trailing lines that fit in the overlap start the next chunk.
            int keep = current.Count;
            while (keep > 0 && end - lines[current[keep - 1]].Start <= ChunkOverlap) keep--;
            current.RemoveRange(0, keep);
            fresh = 0;
        }

        for (int i = 0; i < lines.Count; i++)
        {
            var (lineStart, lineEnd) = lines[i];
            if (IsHeader(text.Substring(lineStart, lineEnd - lineStart)) && fresh > 0)
                Emit();

            if (current.Count > 0 && lineEnd - lines[current[0]].Start > ChunkSize && fresh > 0)
                Emit();

            // Drop carried-over lines until this line fits after them.
            while (current.Count > 0 && lineEnd - lines[current[0]].Start > ChunkSize)
                current.RemoveAt(0);

            if (lineEnd - lineStart > ChunkSize)
            {
                // A line longer than a chunk: chunk-size pieces, consecutive ones overlapping by ChunkOverlap.
                for (int pieceStart = lineStart; ; pieceStart += ChunkSize - ChunkOverlap)
                {
                    int pieceEnd = Math.Min(lineEnd, pieceStart + ChunkSize);
                    AddRange(text, pieceStart, pieceEnd, ranges);
                    if (pieceEnd >= lineEnd) break;
                }

                current.Clear();
                fresh = 0;
                continue;
            }

            current.Add(i);
            fresh++;
        }

        if (fresh > 0)
            Emit();

        if (_combineSmallChunks && ranges.Count > 1)
            ranges = CombineSmallChunks(ranges);

        var chunks = new List<(string, int, int)>(ranges.Count);
        foreach (var (start, end) in ranges)
            chunks.Add((text.Substring(start, end - start), start, end));
        return chunks;
    }

    /// <summary>The source range of each line, without its terminator (\r\n, \r or \n).</summary>
    private static List<(int Start, int End)> LineRanges(string text)
    {
        var lines = new List<(int Start, int End)>();
        int start = 0;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (c != '\n' && c != '\r') continue;
            lines.Add((start, i));
            if (c == '\r' && i + 1 < text.Length && text[i + 1] == '\n') i++;
            start = i + 1;
        }

        lines.Add((start, text.Length));
        return lines;
    }

    /// <summary>Adds a chunk range unless it holds only whitespace.</summary>
    private static void AddRange(string text, int start, int end, List<(int Start, int End)> ranges)
    {
        for (int i = start; i < end; i++)
        {
            if (!char.IsWhiteSpace(text[i]))
            {
                ranges.Add((start, end));
                return;
            }
        }
    }

    private bool IsHeader(string line)
    {
        if (string.IsNullOrWhiteSpace(line))
            return false;

        var trimmed = line.TrimStart();

        // Markdown headers (# ## ### etc.)
        if (trimmed.StartsWith("#"))
            return true;

        // HTML headers (<h1> <h2> etc.)
        if (trimmed.StartsWith("<h", StringComparison.OrdinalIgnoreCase) &&
            trimmed.Length > 2 &&
            char.IsDigit(trimmed[2]))
            return true;

        return false;
    }

    /// <summary>
    /// Merges a chunk shorter than the minimum chunk size with the chunks after it, as one source range, while the
    /// merged range stays within the chunk size.
    /// </summary>
    private List<(int Start, int End)> CombineSmallChunks(List<(int Start, int End)> chunks)
    {
        var result = new List<(int Start, int End)>();
        var i = 0;

        while (i < chunks.Count)
        {
            var (start, end) = chunks[i];
            var j = i + 1;
            while (end - start < _minChunkSize && j < chunks.Count && chunks[j].End - start <= ChunkSize)
            {
                end = chunks[j].End;
                j++;
            }

            result.Add((start, end));
            i = j;
        }

        return result;
    }
}
