using AiDotNet.Attributes;
using AiDotNet.Document.Interfaces;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// MatCha (Liu et al. 2023): Pix2Struct trained further on writing the data table behind a chart and on arithmetic, so that it
/// answers questions about charts.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The network is <see cref="Pix2Struct{T}"/>'s Base size. DePlot, which writes the table of a chart, is a further checkpoint of the
/// same network and loads here too.
/// </para>
/// <para><b>For Beginners:</b> Download a checkpoint such as <c>google/matcha-chartqa</c>, then ask it about a chart:
/// <code>
/// var model = new MATCHA&lt;float&gt;(architecture, new MATCHAOptions { PretrainedModelPath = "checkpoints/matcha-chartqa" });
/// var answer = model.AnswerQuestion(chart, "What is the highest value?");
/// </code>
/// </para>
/// <para><b>Reference:</b> "MatCha: Enhancing Visual Language Pretraining with Math Reasoning and Chart Derendering" (ACL 2023),
/// https://arxiv.org/abs/2212.09662</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.TextGeneration)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MatCha: Enhancing Visual Language Pretraining with Math Reasoning and Chart Derendering", "https://doi.org/10.48550/arXiv.2212.09662", Year = 2023, Authors = "Fangyu Liu, Francesco Piccinno, Syrine Krichene, Chenxi Pang, Kenton Lee, Mandar Joshi, Yasemin Altun, Nigel Collier, Julian Martin Eisenschlos")]
public partial class MATCHA<T> : Pix2StructModelBase<T>, ITableExtractor<T>
{
    private readonly MATCHAOptions _options;
    private readonly bool _useNativeMode;
    private readonly string? _onnxModelPath;
    private readonly ITokenizer? _tokenizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    private protected override Pix2StructFamilyOptions Settings => _options;

    private protected override bool RunsLayers => _useNativeMode;

    private protected override ITokenizer? TextTokenizer => _tokenizer;

    /// <summary>Runs an exported MatCha model.</summary>
    /// <param name="architecture">The architecture; its layers are not used.</param>
    /// <param name="onnxModelPath">An ONNX graph that takes <c>flattened_patches</c>, <c>attention_mask</c> and
    /// <c>decoder_input_ids</c>, or a folder with Optimum's <c>encoder_model.onnx</c> and <c>decoder_model.onnx</c>.</param>
    /// <param name="tokenizer">Tokenizer of the exported model; without one the text methods do not work.</param>
    /// <param name="options">Sizes of the exported model.</param>
    /// <exception cref="FileNotFoundException">There is no graph at the path.</exception>
    public MATCHA(NeuralNetworkArchitecture<T> architecture, string onnxModelPath, ITokenizer? tokenizer = null, MATCHAOptions? options = null)
        : base(architecture, null, 0)
    {
        _options = options ?? new MATCHAOptions();
        Options = _options;
        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        StartOnnx(onnxModelPath);
        _options.Validate();
        _tokenizer = ResolveTokenizer(tokenizer);
    }

    /// <summary>Creates a MatCha model that can be trained.</summary>
    /// <param name="architecture">The architecture. Layers given in it replace the network of the paper.</param>
    /// <param name="options">Sizes, checkpoint folder and training settings; null uses the published MatCha size.</param>
    /// <param name="tokenizer">Tokenizer for questions and answers; null uses the one in
    /// <see cref="Pix2StructFamilyOptions.PretrainedModelPath"/>. Without one the text methods do not work.</param>
    /// <param name="optimizer">Optimizer; null uses the authors' Adafactor.</param>
    /// <param name="lossFunction">Loss over the scores <c>[word pieces, vocabulary]</c> and the ids, where -100 does not count; null
    /// uses the cross-entropy with <see cref="Pix2StructFamilyOptions.ZLoss"/>.</param>
    public MATCHA(
        NeuralNetworkArchitecture<T> architecture,
        MATCHAOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction, (options ?? new MATCHAOptions()).MaxGradNorm)
    {
        _options = options ?? new MATCHAOptions();
        _options.Validate();
        Options = _options;
        _useNativeMode = true;
        _tokenizer = ResolveTokenizer(tokenizer);
        _optimizer = optimizer ?? CreateDefaultOptimizer();
        StartNative();
    }

    /// <inheritdoc/>
    public bool SupportsBorderedTables => true;

    /// <inheritdoc/>
    public bool SupportsBorderlessTables => true;

    /// <inheritdoc/>
    /// <remarks>The text form of a table that the model writes has no merged cells.</remarks>
    public bool SupportsMergedCells => false;

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always: the model writes text about a whole image and never says where something
    /// is.</exception>
    public IEnumerable<TableRegion<T>> DetectTables(Tensor<T> documentImage) => throw new NotSupportedException(
        "MATCHA writes the table of a whole chart image; it does not find where tables are. Crop the chart, or use a table detector, then call RecognizeStructure.");

    /// <summary>Writes the data table behind a chart.</summary>
    /// <param name="tableImage">An image <c>[C, H, W]</c> or <c>[1, C, H, W]</c> of one chart or table.</param>
    /// <returns>The table. Its confidence, and that of each cell, is the mean probability of the word pieces of the whole table.</returns>
    /// <remarks>Needs a checkpoint that was trained to write tables, such as DePlot. Rows are separated by line breaks (which the
    /// published vocabulary writes as <c>&lt;0x0A&gt;</c>) and cells by <c>|</c>; a first row <c>TITLE | ...</c> is kept as a row and is
    /// not the header.</remarks>
    public TableStructureResult<T> RecognizeStructure(Tensor<T> tableImage)
    {
        if (tableImage is null) throw new ArgumentNullException(nameof(tableImage));
        var (text, confidence) = Write(_options.TablePrompt is { Length: > 0 } prompt ? AddQuestionHeader(tableImage, prompt) : tableImage,
            Array.Empty<int>(), MaxSequenceLength, 0.0);
        return ParseTable(text, confidence);
    }

    internal static TableStructureResult<T> ParseTable(string text, T confidence)
    {
        var rows = text.Replace("<0x0A>", "\n").Split('\n').Where(line => line.Trim().Length > 0)
            .Select(line => line.Trim().Trim('|').Split('|').Select(cell => cell.Trim()).ToArray()).ToArray();
        int header = rows.Length > 1 && rows[0].Length <= 2 && rows[0][0].Equals("TITLE", StringComparison.OrdinalIgnoreCase) ? 1 : 0;
        return new TableStructureResult<T>
        {
            NumRows = rows.Length,
            NumColumns = rows.Length == 0 ? 0 : rows.Max(row => row.Length),
            HeaderRows = rows.Length == 0 ? Array.Empty<int>() : new[] { header },
            Cells = rows.SelectMany((row, r) => row.Select((cell, c) => new TableCell<T>
            {
                Row = r,
                Column = c,
                Text = cell,
                IsHeader = r == header,
                Confidence = confidence,
            })).ToList(),
            Confidence = confidence,
        };
    }

    /// <inheritdoc/>
    /// <remarks>The image is read as one chart, so there is one table, or none if the model wrote nothing.</remarks>
    public IEnumerable<List<List<string>>> ExtractTableContent(Tensor<T> documentImage)
    {
        var table = RecognizeStructure(documentImage);
        if (table.NumRows > 0) yield return table.ToStringGrid();
    }

    /// <inheritdoc/>
    /// <remarks>The image is read as one chart. Excel gives a SpreadsheetML 2003 workbook.</remarks>
    public string ExportTables(Tensor<T> documentImage, TableExportFormat format) => Export(RecognizeStructure(documentImage), format);

    internal static string Export(TableStructureResult<T> table, TableExportFormat format)
    {
        if (table.NumRows == 0) return string.Empty;
        var grid = table.ToStringGrid();
        int header = table.HeaderRows.Count > 0 ? table.HeaderRows[0] : -1;
        switch (format)
        {
            case TableExportFormat.CSV:
                return Lines(grid.Select(row => string.Join(",", row.Select(cell =>
                    cell.IndexOfAny(new[] { ',', '"', '\n', '\r' }) < 0 ? cell : $"\"{cell.Replace("\"", "\"\"")}\""))));
            case TableExportFormat.JSON:
                var names = new List<string>();
                for (int c = 0; c < table.NumColumns; c++)
                {
                    string name = header >= 0 && grid[header][c].Length > 0 ? grid[header][c] : $"Column{c + 1}", unique = name;
                    for (int copy = 2; names.Contains(unique); copy++) unique = $"{name} ({copy})";
                    names.Add(unique);
                }
                return System.Text.Json.JsonSerializer.Serialize(grid.Skip(header + 1)
                    .Select(row => names.Select((name, c) => (name, cell: row[c])).ToDictionary(pair => pair.name, pair => pair.cell)).ToList());
            case TableExportFormat.HTML:
                return Lines(new[] { "<table>" }.Concat(grid.Select((row, r) =>
                {
                    string tag = r == header ? "th" : "td";
                    return $"<tr>{string.Concat(row.Select(cell => $"<{tag}>{System.Net.WebUtility.HtmlEncode(cell)}</{tag}>"))}</tr>";
                })).Append("</table>"));
            case TableExportFormat.Markdown:
                // Markdown needs its header first; a title row goes above the table.
                var above = grid.Take(Math.Max(header, 0)).Select(row => string.Join(" ", row.Where(cell => cell.Length > 0)) + Environment.NewLine);
                var body = grid.Skip(Math.Max(header, 0)).Select(row => $"| {string.Join(" | ", row.Select(cell => cell.Replace("|", "\\|")))} |").ToList();
                body.Insert(1, $"| {string.Join(" | ", Enumerable.Repeat("---", table.NumColumns))} |");
                return Lines(above.Concat(body));
            case TableExportFormat.Excel:
                System.Xml.Linq.XNamespace sheet = "urn:schemas-microsoft-com:office:spreadsheet";
                return "<?xml version=\"1.0\"?>" + Environment.NewLine + "<?mso-application progid=\"Excel.Sheet\"?>" + Environment.NewLine
                    + new System.Xml.Linq.XElement(sheet + "Workbook",
                        new System.Xml.Linq.XAttribute(System.Xml.Linq.XNamespace.Xmlns + "ss", sheet.NamespaceName),
                        new System.Xml.Linq.XElement(sheet + "Worksheet", new System.Xml.Linq.XAttribute(sheet + "Name", "Table"),
                            new System.Xml.Linq.XElement(sheet + "Table", grid.Select(row => new System.Xml.Linq.XElement(sheet + "Row",
                                row.Select(cell => new System.Xml.Linq.XElement(sheet + "Cell", new System.Xml.Linq.XElement(sheet + "Data",
                                    new System.Xml.Linq.XAttribute(sheet + "Type",
                                        double.TryParse(cell, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double number)
                                        && !double.IsNaN(number) && !double.IsInfinity(number) ? "Number" : "String"),
                                    cell))))))));
            default:
                throw new ArgumentOutOfRangeException(nameof(format), format, "Unknown export format.");
        }

        static string Lines(IEnumerable<string> lines) => string.Concat(lines.Select(line => line + Environment.NewLine));
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => Describe("MATCHA", "MatCha, chart question answering and chart-to-table (ACL 2023)");
}
