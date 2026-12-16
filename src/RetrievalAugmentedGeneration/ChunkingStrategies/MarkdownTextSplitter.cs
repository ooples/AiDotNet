using System;
using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.RetrievalAugmentedGeneration.ChunkingStrategies
{
    /// <summary>
    /// Markdown-aware text splitter that respects markdown structure.
    /// </summary>
    [ComponentType(ComponentType.Chunker)]
    [PipelineStage(PipelineStage.DataIngestion)]
    public class MarkdownTextSplitter : ChunkingStrategyBase
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="MarkdownTextSplitter"/> class.
        /// </summary>
        /// <param name="chunkSize">The maximum size of each chunk.</param>
        /// <param name="chunkOverlap">The overlap between consecutive chunks.</param>
        public MarkdownTextSplitter(int chunkSize = 1000, int chunkOverlap = 200)
            : base(chunkSize, chunkOverlap)
        {
        }

        /// <summary>
        /// Chunks markdown text while preserving structure.
        /// </summary>
        /// <param name="text">The markdown text to chunk.</param>
        /// <returns>A collection of markdown chunks with positions.</returns>
        protected override IEnumerable<(string Chunk, int StartPosition, int EndPosition)> ChunkCore(string text)
            => SplitRecursivelyWithPositions(text, MarkdownSeparators);

        // Headers from the outermost level down, then paragraphs, lines, sentences, words and, last, characters, so
        // no chunk exceeds the chunk size.
        private static readonly string[] MarkdownSeparators = { "\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", "" };
    }
}
