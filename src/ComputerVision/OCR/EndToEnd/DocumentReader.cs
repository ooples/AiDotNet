using AiDotNet.Attributes;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.ComputerVision.OCR.Recognition;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ComputerVision.OCR.EndToEnd;

/// <summary>
/// Document reader for OCR with layout analysis.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> DocumentReader is optimized for reading structured documents
/// like scanned papers, forms, and PDFs. Unlike scene text, documents have regular layouts
/// with clear reading order. This reader analyzes the document structure and extracts
/// text in logical reading order.</para>
///
/// <para>Key features:
/// - Layout analysis for document structure understanding
/// - Reading order detection
/// - Paragraph and line grouping
/// - Handles multi-column layouts
/// - Optimized for clean text on uniform backgrounds
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("LayoutLMv3: Pre-training for Document AI", "https://arxiv.org/abs/2204.08387")]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
public partial class DocumentReader<T> : ModelBase<T, Tensor<T>, Tensor<T>>
{
    private readonly TextDetectorBase<T> _detector;
    private readonly OCRBase<T> _recognizer;
    private readonly OCROptions<T> _options;

    /// <summary>
    /// Name of this document reader.
    /// </summary>
    public string Name => $"DocumentReader-{_recognizer.Name}";

    /// <summary>
    /// Creates a new document reader.
    /// </summary>
    public DocumentReader(OCROptions<T> options)
    {
        _options = options;

        // Use DBNet for document text detection (works well with clean documents)
        var detectionOptions = new TextDetectionOptions<T>
        {
            Architecture = TextDetectionArchitecture.DBNet,
            ConfidenceThreshold = NumOps.FromDouble(0.3), // Lower threshold for documents
            RandomSeed = options.RandomSeed
        };

        _detector = new DBNet<T>(detectionOptions);

        // Initialize recognizer
        _recognizer = options.RecognitionModel switch
        {
            TextRecognitionModel.TrOCR => new TrOCR<T>(options),
            _ => new CRNN<T>(options)
        };
    }

    /// <summary>
    /// Reads a document image and returns structured text.
    /// </summary>
    /// <param name="image">Document image tensor [batch, channels, height, width].</param>
    /// <returns>Document OCR result with layout information.</returns>
    public DocumentOCRResult<T> ReadDocument(Tensor<T> image)
    {
        var startTime = DateTime.UtcNow;

        int imageWidth = image.Shape[3];
        int imageHeight = image.Shape[2];

        // Preprocess for document (enhance contrast, binarize if needed)
        var preprocessed = PreprocessDocument(image);

        // Detect text regions
        var detectionResult = _detector.Detect(preprocessed);

        // Analyze layout
        var layout = AnalyzeLayout(detectionResult.TextRegions, imageWidth, imageHeight);

        // Recognize text in each region
        var blocks = new List<DocumentBlock<T>>();

        foreach (var layoutBlock in layout.Blocks)
        {
            var lines = new List<DocumentLine<T>>();

            foreach (var lineRegions in layoutBlock.Lines)
            {
                var lineTexts = new List<RecognizedText<T>>();

                foreach (var region in lineRegions)
                {
                    var crop = CropRegion(preprocessed, region);
                    var (text, confidence) = _recognizer.RecognizeText(crop);

                    if (!string.IsNullOrWhiteSpace(text))
                    {
                        lineTexts.Add(new RecognizedText<T>(text, confidence)
                        {
                            Box = region.Box,
                            Polygon = region.Polygon
                        });
                    }
                }

                if (lineTexts.Count > 0)
                {
                    lines.Add(new DocumentLine<T>
                    {
                        Words = lineTexts,
                        Text = string.Join(" ", lineTexts.Select(t => t.Text))
                    });
                }
            }

            if (lines.Count > 0)
            {
                blocks.Add(new DocumentBlock<T>
                {
                    BlockType = layoutBlock.Type,
                    Lines = lines,
                    Text = string.Join("\n", lines.Select(l => l.Text))
                });
            }
        }

        string fullText = string.Join("\n\n", blocks.Select(b => b.Text));

        return new DocumentOCRResult<T>
        {
            Blocks = blocks,
            FullText = fullText,
            InferenceTime = DateTime.UtcNow - startTime,
            ImageWidth = imageWidth,
            ImageHeight = imageHeight,
            PageCount = 1
        };
    }

    private Tensor<T> PreprocessDocument(Tensor<T> image)
    {
        // Decide the pixel convention ([0, 1] or 0-255) from the whole page, not from a sample: the first
        // values of a page are its top margin, often dark, and a 0-255 page read as [0, 1] had every
        // brighter pixel clipped to 1.
        double maxVal = image.Length == 0 ? 0.0 : NumOps.ToDouble(Engine.TensorMaxValue(Engine.TensorAbs(image)));
        bool isNormalized = maxVal <= 1.0;
        double midpoint = isNormalized ? 0.5 : 128.0;
        double rangeMax = isNormalized ? 1.0 : 255.0;

        // Simple contrast enhancement (works with both [0,1] and [0,255] ranges):
        // (v - midpoint) * 1.2 + midpoint = 1.2 v - 0.2 midpoint, clamped to the range.
        const double gain = 1.2;
        var stretched = Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(image, NumOps.FromDouble(gain)),
            NumOps.FromDouble(midpoint * (1.0 - gain)));
        return Engine.TensorClamp(stretched, NumOps.Zero, NumOps.FromDouble(rangeMax));
    }

    private DocumentLayout<T> AnalyzeLayout(
        List<TextRegion<T>> regions,
        int imageWidth,
        int imageHeight)
    {
        var layout = new DocumentLayout<T>();

        if (regions.Count == 0)
            return layout;

        // Sort regions by vertical position
        int n = regions.Count;
        var y1T = new T[n];
        for (int i = 0; i < n; i++) y1T[i] = regions[i].Box.Y1;
        var y1s = ConversionsHelper.ToDoubles<T>(y1T);
        var order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Array.Sort(y1s, order, 0, n);
        var sortedRegions = new List<TextRegion<T>>(n);
        for (int i = 0; i < n; i++) sortedRegions.Add(regions[order[i]]);

        // Group into lines based on Y-overlap
        var lines = GroupIntoLines(sortedRegions);

        // Detect columns (for multi-column documents)
        var columns = DetectColumns(lines, imageWidth);

        // Create layout blocks
        foreach (var column in columns)
        {
            var block = new LayoutBlock<T>
            {
                Type = DocumentBlockType.Paragraph,
                Lines = column
            };

            layout.Blocks.Add(block);
        }

        return layout;
    }

    private List<List<TextRegion<T>>> GroupIntoLines(List<TextRegion<T>> regions)
    {
        int n = regions.Count;
        if (n == 0)
            return new List<List<TextRegion<T>>>();

        var coordsT = new T[n * 3];
        for (int i = 0; i < n; i++)
        {
            var box = regions[i].Box;
            coordsT[i * 3] = box.X1;
            coordsT[i * 3 + 1] = box.Y1;
            coordsT[i * 3 + 2] = box.Y2;
        }
        var coords = ConversionsHelper.ToDoubles<T>(coordsT);

        var lineIndices = new List<List<int>>();
        var lineTops = new List<double>();
        var lineBottoms = new List<double>();

        for (int i = 0; i < n; i++)
        {
            bool addedToLine = false;
            double regionTop = coords[i * 3 + 1];
            double regionBottom = coords[i * 3 + 2];
            double regionHeight = regionBottom - regionTop;

            // Skip degenerate regions with zero height
            if (regionHeight <= 0)
            {
                continue;
            }

            for (int l = 0; l < lineIndices.Count; l++)
            {
                double lineTop = lineTops[l];
                double lineBottom = lineBottoms[l];

                // Check vertical overlap
                double overlap = Math.Min(regionBottom, lineBottom) - Math.Max(regionTop, lineTop);
                double overlapRatio = overlap / regionHeight;

                if (overlapRatio > 0.5)
                {
                    lineIndices[l].Add(i);
                    if (regionTop < lineTops[l]) lineTops[l] = regionTop;
                    if (regionBottom > lineBottoms[l]) lineBottoms[l] = regionBottom;
                    addedToLine = true;
                    break;
                }
            }

            if (!addedToLine)
            {
                lineIndices.Add(new List<int> { i });
                lineTops.Add(regionTop);
                lineBottoms.Add(regionBottom);
            }
        }

        // Sort each line left-to-right
        var lines = new List<List<TextRegion<T>>>(lineIndices.Count);
        for (int l = 0; l < lineIndices.Count; l++)
        {
            var idxList = lineIndices[l];
            idxList.Sort((a, b) => coords[a * 3].CompareTo(coords[b * 3]));
            var line = new List<TextRegion<T>>(idxList.Count);
            for (int k = 0; k < idxList.Count; k++)
                line.Add(regions[idxList[k]]);
            lines.Add(line);
        }

        return lines;
    }

    private List<List<List<TextRegion<T>>>> DetectColumns(
        List<List<TextRegion<T>>> lines,
        int imageWidth)
    {
        // Simple column detection: check if there's a consistent vertical gap
        var columns = new List<List<List<TextRegion<T>>>>();

        int total = 0;
        for (int l = 0; l < lines.Count; l++) total += lines[l].Count;
        var xsT = new T[total * 2];
        int pos = 0;
        for (int l = 0; l < lines.Count; l++)
        {
            var line = lines[l];
            for (int i = 0; i < line.Count; i++)
            {
                xsT[pos++] = line[i].Box.X1;
                xsT[pos++] = line[i].Box.X2;
            }
        }
        var xs = ConversionsHelper.ToDoubles<T>(xsT);

        double midPoint = imageWidth / 2.0;
        bool hasLeftColumn = false;
        bool hasRightColumn = false;

        for (int i = 0; i < total; i++)
        {
            double x1 = xs[i * 2];
            double x2 = xs[i * 2 + 1];

            if (x2 < midPoint - imageWidth * 0.1)
                hasLeftColumn = true;
            if (x1 > midPoint + imageWidth * 0.1)
                hasRightColumn = true;
        }

        if (hasLeftColumn && hasRightColumn)
        {
            // Two-column layout
            var leftLines = new List<List<TextRegion<T>>>();
            var rightLines = new List<List<TextRegion<T>>>();

            int offset = 0;
            foreach (var line in lines)
            {
                var leftRegions = new List<TextRegion<T>>();
                var rightRegions = new List<TextRegion<T>>();

                for (int i = 0; i < line.Count; i++)
                {
                    double centerX = (xs[offset] + xs[offset + 1]) / 2.0;
                    offset += 2;
                    if (centerX < midPoint)
                        leftRegions.Add(line[i]);
                    else
                        rightRegions.Add(line[i]);
                }

                if (leftRegions.Count > 0)
                    leftLines.Add(leftRegions);
                if (rightRegions.Count > 0)
                    rightLines.Add(rightRegions);
            }

            if (leftLines.Count > 0)
                columns.Add(leftLines);
            if (rightLines.Count > 0)
                columns.Add(rightLines);
        }
        else
        {
            // Single column layout
            columns.Add(lines);
        }

        return columns;
    }

    private Tensor<T> CropRegion(Tensor<T> image, TextRegion<T> region)
    {
        int batch = image.Shape[0];
        int channels = image.Shape[1];
        int height = image.Shape[2];
        int width = image.Shape[3];

        int x1 = Math.Max(0, (int)NumOps.ToDouble(region.Box.X1));
        int y1 = Math.Max(0, (int)NumOps.ToDouble(region.Box.Y1));
        int x2 = Math.Min(width, (int)NumOps.ToDouble(region.Box.X2));
        int y2 = Math.Min(height, (int)NumOps.ToDouble(region.Box.Y2));

        int cropW = Math.Max(1, x2 - x1);
        int cropH = Math.Max(1, y2 - y1);

        return Engine.TensorSlice(image, new[] { 0, 0, y1, x1 }, new[] { batch, channels, cropH, cropW });
    }

    /// <summary>
    /// Gets the total parameter count.
    /// </summary>
    public long GetParameterCount()
    {
        return _detector.GetParameterCount() + _recognizer.GetParameterCount();
    }

    #region ModelBase Overrides

    /// <summary>
    /// Runs the full document pipeline (<see cref="ReadDocument"/>) and returns one row per recognized word,
    /// <c>[words, 6]</c>: confidence, text length, x1, y1, x2, y2 (the layout of <c>SceneTextReader.Predict</c>).
    /// </summary>
    public override Tensor<T> Predict(Tensor<T> input)
    {
        var words = ReadDocument(input).Blocks
            .SelectMany(block => block.Lines)
            .SelectMany(line => line.Words)
            .ToList();
        if (words.Count == 0)
            return new Tensor<T>([0, 6]);

        // Text lengths convert to T in one pass; the rest are already T and are laid out row-major.
        var lengths = new Tensor<double>(words.Select(w => (double)w.Text.Length).ToArray(), [words.Count])
            .Cast<T>().ToArray();
        var rows = new T[words.Count * 6];
        for (int i = 0; i < words.Count; i++)
        {
            var word = words[i];
            int row = i * 6;
            rows[row] = word.Confidence;
            rows[row + 1] = lengths[i];
            if (word.Box is not null)
            {
                rows[row + 2] = word.Box.X1;
                rows[row + 3] = word.Box.Y1;
                rows[row + 4] = word.Box.X2;
                rows[row + 5] = word.Box.Y2;
            }
        }

        return new Tensor<T>(rows, [words.Count, 6]);
    }

    /// <summary>
    /// Not supported: the detector and the recognizer need different targets (text maps and character
    /// sequences), which a single expected-output tensor cannot carry. Train each component on its own data.
    /// </summary>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
        => throw new NotSupportedException(
            "DocumentReader is an inference pipeline: train its text detector and recognizer separately (they need "
            + "text-map and character-sequence targets), then compose them.");

    /// <inheritdoc />
    public override ILossFunction<T> DefaultLossFunction => new MeanSquaredErrorLoss<T>();

    /// <inheritdoc />
    public override IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Vector<T> parameters)
    {
        var copy = DeepCopy();
        InterfaceGuard.Parameterizable(copy).SetParameters(parameters);
        return copy;
    }

    #endregion
}

/// <summary>
/// Result of document OCR.
/// </summary>
public class DocumentOCRResult<T>
{
    /// <summary>Document blocks (paragraphs, headers, etc.).</summary>
    public List<DocumentBlock<T>> Blocks { get; set; } = new();

    /// <summary>Full text of the document.</summary>
    public string FullText { get; set; } = string.Empty;

    /// <summary>Inference time.</summary>
    public TimeSpan InferenceTime { get; set; }

    /// <summary>Image width.</summary>
    public int ImageWidth { get; set; }

    /// <summary>Image height.</summary>
    public int ImageHeight { get; set; }

    /// <summary>Number of pages (for multi-page documents).</summary>
    public int PageCount { get; set; } = 1;
}

/// <summary>
/// A block of text in a document (paragraph, header, etc.).
/// </summary>
public class DocumentBlock<T>
{
    /// <summary>Type of block.</summary>
    public DocumentBlockType BlockType { get; set; }

    /// <summary>Lines in this block.</summary>
    public List<DocumentLine<T>> Lines { get; set; } = new();

    /// <summary>Full text of this block.</summary>
    public string Text { get; set; } = string.Empty;
}

/// <summary>
/// A line of text in a document.
/// </summary>
public class DocumentLine<T>
{
    /// <summary>Words/regions in this line.</summary>
    public List<RecognizedText<T>> Words { get; set; } = new();

    /// <summary>Full text of this line.</summary>
    public string Text { get; set; } = string.Empty;
}

/// <summary>
/// Type of document block.
/// </summary>
public enum DocumentBlockType
{
    /// <summary>Regular paragraph.</summary>
    Paragraph,
    /// <summary>Header/title.</summary>
    Header,
    /// <summary>Table.</summary>
    Table,
    /// <summary>List item.</summary>
    ListItem,
    /// <summary>Caption.</summary>
    Caption,
    /// <summary>Footer.</summary>
    Footer
}

/// <summary>
/// Layout analysis result.
/// </summary>
internal class DocumentLayout<T>
{
    public List<LayoutBlock<T>> Blocks { get; set; } = new();
}

/// <summary>
/// A layout block before text recognition.
/// </summary>
internal class LayoutBlock<T>
{
    public DocumentBlockType Type { get; set; }
    public List<List<TextRegion<T>>> Lines { get; set; } = new();
}
