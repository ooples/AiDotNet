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
        // Splitting inside paragraphs carries trailing words into the next chunk.
        Assert.Contains(Enumerable.Range(1, chunks.Count - 1), k => chunks[k - 1].EndPosition > chunks[k].StartPosition);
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
