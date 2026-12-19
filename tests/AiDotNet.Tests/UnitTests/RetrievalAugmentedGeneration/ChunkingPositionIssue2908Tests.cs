using System.Text;
using AiDotNet.RetrievalAugmentedGeneration.ChunkingStrategies;
using Xunit;

namespace AiDotNet.Tests.UnitTests.RetrievalAugmentedGeneration;

/// <summary>
/// Issue #2908: the recursive, Markdown and header-based splitters must report positions that index the source
/// (<c>text.Substring(start, end - start) == chunk</c>), keep every chunk within the chunk size (overlap included),
/// and never emit duplicate or overlap-only chunks.
/// </summary>
public class ChunkingPositionIssue2908Tests
{
    private const int ChunkSize = 120;
    private const int ChunkOverlap = 30;

    /// <summary>Four paragraphs of lowercase words ending sentences with ". " or "? ", separated by blank lines.</summary>
    private static string Paragraphs()
    {
        var words = new[] { "alpha", "beta", "gamma", "delta", "epsilon", "eta", "theta", "iota" };
        var random = new Random(7);
        var paragraphs = new List<string>();
        for (int p = 0; p < 4; p++)
        {
            var builder = new StringBuilder();
            int sentences = 4 + p;
            for (int s = 0; s < sentences; s++)
            {
                int count = 5 + random.Next(6);
                for (int w = 0; w < count; w++)
                {
                    if (w > 0) builder.Append(' ');
                    builder.Append(words[random.Next(words.Length)]);
                }

                builder.Append(s % 3 == 2 ? "?" : ".");
                if (s < sentences - 1) builder.Append(' ');
            }

            paragraphs.Add(builder.ToString());
        }

        return string.Join("\n\n", paragraphs);
    }

    private static void AssertWellFormed(string text, IReadOnlyList<(string Chunk, int Start, int End)> chunks)
    {
        Assert.NotEmpty(chunks);
        foreach (var (chunk, start, end) in chunks)
        {
            Assert.InRange(start, 0, text.Length);
            Assert.InRange(end, start, text.Length);
            Assert.Equal(text.Substring(start, end - start), chunk);
            Assert.True(chunk.Length <= ChunkSize, $"chunk [{start},{end}) has {chunk.Length} characters");
        }

        // Every non-whitespace character of the source lies in some chunk.
        var covered = new bool[text.Length];
        foreach (var (_, start, end) in chunks)
            for (int i = start; i < end; i++) covered[i] = true;
        for (int i = 0; i < text.Length; i++)
            Assert.True(covered[i] || char.IsWhiteSpace(text[i]), $"character {i} ('{text[i]}') is in no chunk");

        // Each chunk adds text past the previous one, and overlaps it by at most the overlap.
        for (int k = 1; k < chunks.Count; k++)
        {
            Assert.True(chunks[k].End > chunks[k - 1].End, $"chunk {k} adds nothing past chunk {k - 1}");
            Assert.True(chunks[k - 1].End - chunks[k].Start <= ChunkOverlap,
                $"chunks {k - 1} and {k} overlap by {chunks[k - 1].End - chunks[k].Start} > {ChunkOverlap}");
        }
    }

    [Fact]
    public void RecursiveCharacterChunkingStrategy_PositionsIndexTheSourceAndOverlapIsReal()
    {
        var text = Paragraphs();
        var chunks = new RecursiveCharacterChunkingStrategy(ChunkSize, ChunkOverlap).ChunkWithPositions(text).ToList();

        AssertWellFormed(text, chunks);
    }

    [Fact]
    public void RecursiveCharacterChunkingStrategy_CarriesTheTrailingWordIntoTheNextChunk()
    {
        // "aa bb cc dd" with size 8 and overlap 3: the first chunk is "aa bb cc" and the trailing " cc" piece (3
        // characters) is carried, so the second chunk "cc dd" starts inside the first.
        const string text = "aa bb cc dd";
        var chunks = new RecursiveCharacterChunkingStrategy(8, 3).ChunkWithPositions(text).ToList();

        Assert.Equal(new[] { ("aa bb cc", 0, 8), ("cc dd", 6, 11) },
            chunks.Select(c => (c.Chunk, c.StartPosition, c.EndPosition)).ToArray());
    }

    [Fact]
    public void RecursiveCharacterTextSplitter_PieceTooLongForEverySeparator_FallsBackToCharacters()
    {
        // ChunkSize is a maximum even when the configured separators cannot split a piece.
        var chunks = new RecursiveCharacterTextSplitter(4, 1, new[] { " " }).ChunkWithPositions("abcdef").ToList();

        Assert.Equal(new[] { ("abcd", 0, 4), ("def", 3, 6) },
            chunks.Select(c => (c.Chunk, c.StartPosition, c.EndPosition)).ToArray());
    }

    [Fact]
    public void RecursiveCharacterTextSplitter_NullSeparator_IsTheCharacterFallback()
    {
#pragma warning disable CS8625 // a null entry in a caller's separator list is the case under test
        var separators = new string[] { null };
#pragma warning restore CS8625
        var chunks = new RecursiveCharacterTextSplitter(4, 1, separators).ChunkWithPositions("abcdef").ToList();

        Assert.Equal(new[] { ("abcd", 0, 4), ("def", 3, 6) },
            chunks.Select(c => (c.Chunk, c.StartPosition, c.EndPosition)).ToArray());
    }

    [Fact]
    public void HeaderBasedTextSplitter_LongLineOverlapCarriesIntoTheNextLine()
    {
        // Size 5, overlap 2: "abcdef" is split into "abcde" and "def", and the last piece's "ef" carries into "ef\nxy".
        var chunks = new HeaderBasedTextSplitter(5, 2, minChunkSize: 0, combineSmallChunks: false)
            .ChunkWithPositions("abcdef\nxy").ToList();

        Assert.Equal(new[] { ("abcde", 0, 5), ("def", 3, 6), ("ef\nxy", 4, 9) },
            chunks.Select(c => (c.Chunk, c.StartPosition, c.EndPosition)).ToArray());
    }

    [Theory]
    [InlineData(8, "abcde\nxy\n   ", "abcde\nxy")]
    [InlineData(6, "abcdex   ", "abcdex")]
    public void HeaderBasedTextSplitter_OverlapPlusWhitespace_IsNotAChunk(int size, string text, string only)
    {
        // The carried overlap followed by whitespace adds no content, for packed lines and for long-line pieces.
        var chunks = new HeaderBasedTextSplitter(size, 2, minChunkSize: 0, combineSmallChunks: false)
            .ChunkWithPositions(text).Select(c => c.Chunk).ToList();

        Assert.Equal(new[] { only }, chunks);
    }

    [Fact]
    public void RecursiveCharacterTextSplitter_DropsAChunkThatAddsNoNewText()
    {
        // Size 5, overlap 4: after "a b", the carried range strips to "b", which the first chunk already ends with.
        var chunks = new RecursiveCharacterTextSplitter(5, 4).ChunkWithPositions("a b   ").ToList();

        Assert.Equal(new[] { ("a b", 0, 3) }, chunks.Select(c => (c.Chunk, c.StartPosition, c.EndPosition)).ToArray());
    }

    [Fact]
    public void RecursiveCharacterTextSplitter_ReSplitsOversizedParagraphs()
    {
        var text = Paragraphs();
        var chunks = new RecursiveCharacterTextSplitter(ChunkSize, ChunkOverlap).ChunkWithPositions(text).ToList();

        AssertWellFormed(text, chunks);
        Assert.True(chunks.Count > 4, $"expected the paragraphs to be re-split, got {chunks.Count} chunks");
    }

    [Fact]
    public void MarkdownTextSplitter_WithoutHeaders_DoesNotReturnTheDocumentTwice()
    {
        var text = Paragraphs();
        var chunks = new MarkdownTextSplitter(ChunkSize, ChunkOverlap).ChunkWithPositions(text).ToList();

        AssertWellFormed(text, chunks);
        Assert.DoesNotContain(chunks, c => c.Chunk == text);
    }

    [Fact]
    public void MarkdownTextSplitter_SplitsAtHeaders()
    {
        var text = "# Title\n\nIntro line.\n## First\n" + string.Join(" ", Enumerable.Repeat("word", 30))
            + "\n## Second\nShort section.";
        var chunks = new MarkdownTextSplitter(ChunkSize, ChunkOverlap).ChunkWithPositions(text).ToList();

        AssertWellFormed(text, chunks);
        Assert.Contains(chunks, c => c.Chunk.StartsWith("## Second", StringComparison.Ordinal));
    }

    [Fact]
    public void HeaderBasedTextSplitter_KeepsSourceLineEndings_AndNeverEmitsOverlapOnlyChunks()
    {
        foreach (var newline in new[] { "\n", "\r\n" })
        {
            var lines = new List<string>();
            for (int s = 1; s <= 3; s++)
            {
                lines.Add($"## Section {s}");
                for (int k = 1; k <= 6; k++) lines.Add($"Line {s}.{k} has some words in it.");
            }

            string text = string.Join(newline, lines);
            var chunks = new HeaderBasedTextSplitter(ChunkSize, ChunkOverlap, minChunkSize: 10).ChunkWithPositions(text).ToList();

            AssertWellFormed(text, chunks);
            foreach (var header in new[] { "## Section 1", "## Section 2", "## Section 3" })
                Assert.Contains(chunks, c => c.Chunk.Contains(header));
        }
    }
}
